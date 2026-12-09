"""Top-level multi-agent runtime coordinator implementing `OrchestratorProtocol`."""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

from chain_of_command.agents.auditors import BlindAuditors
from chain_of_command.agents.constitution import EPISTEMIC_CONSTITUTION, META_SKILLS
from chain_of_command.agents.det_gate import DeterministicGate
from chain_of_command.agents.lead import LeadArchitect
from chain_of_command.agents.specialist import SpecialistRunner
from chain_of_command.agents.synthesizer import Synthesizer
from chain_of_command.config import RuntimeConfig
from chain_of_command.contracts import (
    LLMClientProtocol,
    ProgressCallback,
    RunStoreProtocol,
    WebToolsProtocol,
)
from chain_of_command.graph.models import (
    GraphDelta,
    PromptFactNode,
    RunResult,
    RunState,
    RunStatus,
    TaskStatus,
)
from chain_of_command.graph.projector import PromptProjector
from chain_of_command.graph.scadg import SCADGEngine
from chain_of_command.llm.client import LLMClient
from chain_of_command.messaging.bus import MessageBus
from chain_of_command.scheduler.budget import BudgetGovernor
from chain_of_command.scheduler.dag import DAGScheduler, _emit_progress
from chain_of_command.scheduler.loop_control import LoopController
from chain_of_command.tools.sandbox import PythonSandbox
from chain_of_command.tools.web_search import WebTools
from chain_of_command.tools.workspace import WorkspaceTools


class RunOrchestrator:
    """Top-level per-run lifecycle coordinator satisfying frozen `OrchestratorProtocol`."""

    def __init__(
        self,
        config: RuntimeConfig,
        store: RunStoreProtocol,
        *,
        llm_client: LLMClientProtocol | None = None,
        web_tools: WebToolsProtocol | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._injected_llm = llm_client
        self._injected_web = web_tools

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        workspace_path: Path | None = None,
        apply_patches: bool = True,
        blind_output: bool = True,
        progress_cb: ProgressCallback | None = None,
    ) -> RunResult:
        """Execute the full Chain of Command pipeline for `prompt` cleanly under `run_id`."""
        rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
        scadg = SCADGEngine(rid, store=self._store)

        # Validate workspace path jail upfront before inserting RunStore rows.
        intake_ws = WorkspaceTools(
            jail_root=workspace_path,
            scadg=scadg,
            owner_globs=None,
            run_id=rid,
            server_workspace_root=self._config.workspace_root,
            default_agent_id="lead",
        )
        workspace_listing: list[str] | None = (
            await asyncio.to_thread(intake_ws.list_files)
            if intake_ws.jail_root is not None
            else None
        )

        started_at = datetime.now(UTC)
        status = RunStatus(
            run_id=rid,
            run_type="team",
            state=RunState.PLANNING,
            profile=self._config.profile.name,
            model=self._config.endpoint.model,
            progress=0.05,
            phase="planning",
            started_at=started_at,
        )
        if await asyncio.to_thread(self._store.get_run_status, rid) is None:
            await asyncio.to_thread(self._store.create_run, status, prompt)
        else:
            await asyncio.to_thread(self._store.update_run_status, status)
        await asyncio.to_thread(
            self._store.append_event,
            rid,
            "run_started",
            {
                "run_type": "team",
                "model": self._config.endpoint.model,
                "profile": self._config.profile.name,
            },
        )
        await _emit_progress(progress_cb, 0.05, "planning")

        sandbox = PythonSandbox.from_profile(
            self._config.profile,
            timeout_sec=self._config.sandbox_timeout_sec,
        )
        owns_llm = self._injected_llm is None
        llm: LLMClientProtocol = (
            self._injected_llm
            if self._injected_llm is not None
            else LLMClient(self._config.endpoint)
        )
        role_clients: dict[str, LLMClient] = {}

        def _pick_role_llm(role: str) -> LLMClientProtocol:
            if not owns_llm:
                return llm
            model_override = (
                os.environ.get(f"COC_MODEL_{role.upper()}")
                or os.environ.get("COC_MODEL_FAST")
                or ""
            ).strip()
            if not model_override or model_override == self._config.endpoint.model:
                return llm
            if model_override not in role_clients:
                role_clients[model_override] = LLMClient(
                    self._config.endpoint.model_copy(update={"model": model_override})
                )
            return role_clients[model_override]

        web: WebToolsProtocol = (
            self._injected_web
            if self._injected_web is not None
            else WebTools(
                enabled=self._config.enable_web_search,
                provider=self._config.web_search_provider,
                agent_id="team_web",
            )
        )
        active_ws = intake_ws
        main_failed = False
        terminal_state = False
        status_lock = asyncio.Lock()
        budget = BudgetGovernor(self._config.profile)

        try:
            projector = PromptProjector(EPISTEMIC_CONSTITUTION, META_SKILLS)
            lead = LeadArchitect(llm, projector, budget, self._config.profile)
            await asyncio.to_thread(
                self._store.append_event,
                rid,
                "planning_started",
                {
                    "mode": (
                        "3-way MAKER consensus"
                        if budget.allow_voting()
                        else "single-pass Lead Architect"
                    ),
                    "workspace_files": len(workspace_listing or ()),
                    "detail": "Extracting @P prompt facts, hard invariants, and DAG decomposability gate.",
                },
            )

            plan, static_prefix = await lead.plan_run(
                prompt,
                run_id=rid,
                workspace_listing=workspace_listing,
            )
            verification_mode = lead.last_verification_mode
            intake_prompt_facts = list(plan.prompt_facts)
            if prompt.strip() and not any(pf.id == "P0" for pf in intake_prompt_facts):
                intake_prompt_facts.insert(
                    0,
                    PromptFactNode(
                        id="P0",
                        quote=prompt,
                        span_start=0,
                        span_end=len(prompt),
                    ),
                )
            await scadg.commit_delta(
                GraphDelta(
                    agent_id="lead",
                    task_id="intake",
                    prompt_facts=intake_prompt_facts,
                    constraints=plan.constraints,
                )
            )
            await scadg.sync_tasks(plan.tasks)
            await asyncio.to_thread(
                self._store.append_event,
                rid,
                "plan_compiled",
                {
                    "decomposable": plan.decomposable,
                    "verification_mode": verification_mode,
                    "task_count": len(plan.tasks),
                    "invariants": len(plan.global_invariants),
                    "rationale": plan.decomposability_rationale,
                    "tasks": [
                        f"{t.task_id}: {t.title}"
                        + (f" [after {','.join(t.depends_on)}]" if t.depends_on else "")
                        for t in plan.tasks
                    ],
                },
            )

            any_globs = any(bool(t.owner_globs) for t in plan.tasks)
            owner_globs = (
                {t.assigned_agent: list(t.owner_globs) for t in plan.tasks} if any_globs else None
            )
            active_ws = WorkspaceTools(
                jail_root=intake_ws.jail_root,
                scadg=scadg,
                owner_globs=owner_globs,
                run_id=rid,
                server_workspace_root=self._config.workspace_root,
                default_agent_id="team",
            )

            bus = MessageBus(
                rid,
                self._store,
                scadg=scadg,
                query_timeout_sec=self._config.query_timeout_sec,
                max_hops=self._config.max_hops,
                max_pair_exchanges=self._config.max_pair_exchanges,
                enable_query_peer=(
                    self._config.profile.enable_query_peer and self._config.profile.concurrency > 1
                ),
            )
            spec_llm = _pick_role_llm("build") if verification_mode == "build" else llm
            auditor_llm = _pick_role_llm("auditor")
            synth_llm = _pick_role_llm("synth")

            det_gate = DeterministicGate(sandbox, workspace=active_ws)
            auditors = BlindAuditors(auditor_llm, projector, sandbox, budget, scadg=scadg)
            loop_controller = LoopController(
                r_max=self._config.r_max,
                c_max=self._config.c_max,
                budget=budget,
            )
            specialist = SpecialistRunner(
                llm=spec_llm,
                scadg=scadg,
                bus=bus,
                workspace=active_ws,
                sandbox=sandbox,
                web=web,
                budget=budget,
                profile=self._config.profile,
                run_id=rid,
                workspace_enabled=active_ws.jail_root is not None,
                web_enabled=self._config.enable_web_search,
            )

            async with status_lock:
                status = status.model_copy(
                    update={
                        "state": RunState.RUNNING,
                        "progress": 0.15,
                        "phase": "executing_dag",
                        "llm_calls": budget.calls_used,
                        "input_tokens": budget.tokens_in,
                        "output_tokens": budget.tokens_out,
                    }
                )
                await asyncio.to_thread(self._store.update_run_status, status)
            await _emit_progress(progress_cb, 0.15, "executing_dag")

            scheduler = DAGScheduler(
                scadg=scadg,
                store=self._store,
                bus=bus,
                specialist_runner=specialist,
                det_gate=det_gate,
                auditors=auditors,
                loop_controller=loop_controller,
                projector=projector,
                budget=budget,
                llm=llm,
                sandbox=sandbox,
                workspace=active_ws,
                profile=self._config.profile,
                run_id=rid,
                verification_mode=verification_mode,
            )

            async def _on_dag_progress(prog: float, phase: str) -> None:
                nonlocal status
                async with status_lock:
                    if terminal_state:
                        return
                    status = status.model_copy(
                        update={
                            "state": RunState.AUDITING
                            if phase.endswith(":auditing")
                            else RunState.RUNNING,
                            "progress": max(status.progress, prog),
                            "phase": phase,
                            "llm_calls": budget.calls_used,
                            "input_tokens": budget.tokens_in,
                            "output_tokens": budget.tokens_out,
                        }
                    )
                    snap_status = status
                    await asyncio.to_thread(self._store.update_run_status, snap_status)
                await _emit_progress(progress_cb, prog, phase)

            final_tasks = await scheduler.run(plan, static_prefix, progress_cb=_on_dag_progress)

            verified_agents = {
                t.assigned_agent for t in final_tasks if t.status == TaskStatus.VERIFIED
            }
            unverified_patch_agents = {
                p.agent_id for p in active_ws.staged_patches if p.agent_id not in verified_agents
            }
            dropped_unverified_patches = 0
            if unverified_patch_agents:
                dropped_unverified_patches = sum(
                    1 for p in active_ws.staged_patches if p.agent_id in unverified_patch_agents
                )
                for agent_id in unverified_patch_agents:
                    active_ws.restore_agent_staged_patches(agent_id, [])
                await scadg.sync_patches(active_ws.staged_patches)

            async with status_lock:
                status = status.model_copy(
                    update={
                        "state": RunState.SYNTHESIZING,
                        "progress": 0.85,
                        "phase": "synthesizing",
                        "llm_calls": budget.calls_used,
                        "input_tokens": budget.tokens_in,
                        "output_tokens": budget.tokens_out,
                    }
                )
                await asyncio.to_thread(self._store.update_run_status, status)
            await _emit_progress(progress_cb, 0.85, "synthesizing")

            synthesizer = Synthesizer(synth_llm, projector, det_gate, budget, self._config.profile)
            final_snap = scadg.get_snapshot()
            synth_snap = (
                final_snap if apply_patches else final_snap.model_copy(update={"patches": []})
            )
            verified_tasks = [t for t in final_tasks if t.status == TaskStatus.VERIFIED]
            verified_single_draft = (
                scheduler.verified_drafts.get(verified_tasks[0].task_id)
                if len(final_tasks) == 1 and len(verified_tasks) == 1
                else None
            )
            final_answer, _post_tickets = await synthesizer.compile_final_answer(
                static_prefix,
                synth_snap,
                blind_output=blind_output,
                user_prompt=prompt,
                verification_mode=verification_mode,
                verified_draft=verified_single_draft,
            )
            await asyncio.to_thread(
                self._store.append_event,
                rid,
                "synthesis_completed",
                {"final_answer": final_answer, "length": len(final_answer)},
            )

            applied_patches: list[str] = []
            if apply_patches and active_ws.staged_patches:
                applied_patches = await active_ws.apply_run_patches(
                    rid, self._store, strict_cas=True
                )
                await scadg.sync_patches(active_ws.staged_patches)
                await _emit_progress(progress_cb, 0.92, "patches_applied")

            unapplied_workspace_tasks = (
                apply_patches
                and active_ws.jail_root is not None
                and not applied_patches
                and (
                    dropped_unverified_patches > 0
                    or any(t.owner_globs and t.status != TaskStatus.VERIFIED for t in final_tasks)
                )
            )
            if unapplied_workspace_tasks and "KNOWLEDGE_GAP" not in final_answer:
                final_answer = (
                    f"{final_answer.rstrip()}\n\n"
                    "[KNOWLEDGE_GAP] Workspace edits were not applied to disk "
                    "(applied_patches=[] because file verification backed off or no verified patch was staged)."
                ).strip()

            async with status_lock:
                terminal_state = True
                final_status = status.model_copy(
                    update={
                        "state": RunState.COMPLETED,
                        "progress": 1.0,
                        "phase": "completed",
                        "llm_calls": budget.calls_used,
                        "input_tokens": budget.tokens_in,
                        "output_tokens": budget.tokens_out,
                        "finished_at": datetime.now(UTC),
                    }
                )
                await asyncio.to_thread(self._store.update_run_status, final_status)
            await asyncio.to_thread(
                self._store.append_event,
                rid,
                "run_completed",
                {
                    "run_type": "team",
                    "prompt": prompt,
                    "final_answer": final_answer,
                    "applied_patches": applied_patches,
                    "degraded_mode": budget.is_degraded_mode(),
                },
            )
            await _emit_progress(progress_cb, 1.0, "completed")
            return RunResult(
                run_id=rid,
                status=final_status,
                final_answer=final_answer,
                snapshot=scadg.get_snapshot(),
                applied_patches=applied_patches,
                blind_output=blind_output,
                degraded_mode=budget.is_degraded_mode(),
            )
        except asyncio.CancelledError:
            main_failed = True

            async def _persist_cancelled() -> None:
                nonlocal terminal_state
                async with status_lock:
                    terminal_state = True
                    await asyncio.to_thread(
                        self._store.update_run_status,
                        status.model_copy(
                            update={
                                "state": RunState.CANCELLED,
                                "phase": "cancelled",
                                "llm_calls": budget.calls_used,
                                "input_tokens": budget.tokens_in,
                                "output_tokens": budget.tokens_out,
                                "finished_at": datetime.now(UTC),
                                "error": "Run cancelled",
                            }
                        ),
                    )
                await asyncio.to_thread(
                    self._store.append_event, rid, "run_cancelled", {"run_id": rid}
                )

            try:
                await asyncio.shield(_persist_cancelled())
            except BaseException:
                pass
            raise
        except Exception as exc:
            main_failed = True
            async with status_lock:
                terminal_state = True
                await asyncio.to_thread(
                    self._store.update_run_status,
                    status.model_copy(
                        update={
                            "state": RunState.FAILED,
                            "phase": "failed",
                            "llm_calls": budget.calls_used,
                            "input_tokens": budget.tokens_in,
                            "output_tokens": budget.tokens_out,
                            "finished_at": datetime.now(UTC),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    ),
                )
            await asyncio.to_thread(
                self._store.append_event,
                rid,
                "run_failed",
                {"error": f"{type(exc).__name__}: {exc}"},
            )
            raise
        finally:
            cleanup_exc: BaseException | None = None
            try:
                await asyncio.shield(active_ws.flush_pending_commits())
            except BaseException as exc:
                cleanup_exc = exc
            await asyncio.to_thread(active_ws.cleanup_overlays)
            await asyncio.to_thread(sandbox.cleanup_all)
            if owns_llm and isinstance(llm, LLMClient):
                try:
                    await asyncio.shield(llm.aclose())
                except BaseException as exc:
                    if cleanup_exc is None:
                        cleanup_exc = exc
            for extra_client in role_clients.values():
                try:
                    await asyncio.shield(extra_client.aclose())
                except BaseException as exc:
                    if cleanup_exc is None:
                        cleanup_exc = exc
            await asyncio.to_thread(self._store.flush_and_evict, rid)
            if cleanup_exc is not None and not main_failed:
                raise cleanup_exc


__all__ = ["RunOrchestrator"]
