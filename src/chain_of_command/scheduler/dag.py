"""Event-driven async DAG scheduler with verification barriers, wave audit, and ATMS re-runs."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Iterable
from typing import Any

from chain_of_command.agents.specialist import SpecialistResult, SpecialistRunner
from chain_of_command.config import ProfileSettings
from chain_of_command.contracts import (
    BlindAuditorsProtocol,
    BudgetGovernorProtocol,
    DeterministicGateProtocol,
    LLMClientProtocol,
    MessageBusProtocol,
    ProgressCallback,
    PromptProjectorProtocol,
    RunStoreProtocol,
    SandboxProtocol,
    WorkspaceToolsProtocol,
)
from chain_of_command.graph.models import (
    CollisionRecord,
    DefectClass,
    ExecutionPlan,
    GraphDelta,
    GraphSnapshot,
    LoopActionType,
    MessageIntent,
    NodeStatus,
    PeerEnvelope,
    RejectionTicket,
    StagedPatch,
    TaskNode,
    TaskStatus,
)
from chain_of_command.graph.scadg import SCADGEngine, iter_snapshot_nodes
from chain_of_command.scheduler.loop_control import LoopController

_TERMINAL_TASK_STATUSES = frozenset({TaskStatus.VERIFIED, TaskStatus.BACKED_OFF, TaskStatus.FAILED})
_PENDING_TASK_STATUSES = frozenset(
    {TaskStatus.PENDING, TaskStatus.READY, TaskStatus.REWORK, TaskStatus.STALE}
)
_NON_PROMOTABLE_STATUSES = frozenset(
    {NodeStatus.REJECTED, NodeStatus.DISPUTED, NodeStatus.STALE, NodeStatus.SUPERSEDED}
)


async def _emit_progress(cb: ProgressCallback | None, progress: float, phase: str) -> None:
    if cb is None:
        return
    res = cb(progress, phase)
    if inspect.isawaitable(res):
        await res


def _delta_node_ids(delta: GraphDelta) -> list[str]:
    ids: list[str] = []
    for coll in (
        delta.figures,
        delta.assumptions,
        delta.claims,
        delta.decisions,
        delta.constraints,
    ):
        ids.extend(item.id for item in coll)
    return ids


def _owners_with_status(snapshot: GraphSnapshot, target_status: NodeStatus) -> set[str]:
    owners: set[str] = set()
    for coll in (
        snapshot.figures,
        snapshot.assumptions,
        snapshot.claims,
        snapshot.decisions,
        snapshot.constraints,
    ):
        for node in coll:
            if node.status == target_status and node.owner_agent:
                owners.add(node.owner_agent)
    return owners


def _owner_map(snapshot: GraphSnapshot) -> dict[str, str]:
    owners: dict[str, str] = {}
    for node in iter_snapshot_nodes(snapshot):
        nid = getattr(node, "id", None)
        owner = getattr(node, "owner_agent", None)
        if isinstance(nid, str) and isinstance(owner, str) and owner:
            owners[nid] = owner
    return owners


def _mode_kwargs(fn: Any, verification_mode: str) -> dict[str, Any]:
    if verification_mode != "epistemic" and "verification_mode" in inspect.signature(fn).parameters:
        return {"verification_mode": verification_mode}
    return {}


class DAGScheduler:
    """Executes `ExecutionPlan` waves concurrently with Stage 3A/3B barriers and ATMS recovery."""

    def __init__(
        self,
        *,
        scadg: SCADGEngine,
        store: RunStoreProtocol,
        bus: MessageBusProtocol,
        specialist_runner: SpecialistRunner,
        det_gate: DeterministicGateProtocol,
        auditors: BlindAuditorsProtocol,
        loop_controller: LoopController,
        projector: PromptProjectorProtocol,
        budget: BudgetGovernorProtocol,
        llm: LLMClientProtocol,
        sandbox: SandboxProtocol,
        workspace: WorkspaceToolsProtocol,
        profile: ProfileSettings,
        run_id: str,
        verification_mode: str = "epistemic",
    ) -> None:
        self._scadg = scadg
        self._store = store
        self._bus = bus
        self._specialist = specialist_runner
        self._det_gate = det_gate
        self._auditors = auditors
        self._loop = loop_controller
        self._projector = projector
        self._budget = budget
        self._llm = llm
        self._sandbox = sandbox
        self._ws = workspace
        self._profile = profile
        self._run_id = run_id
        self._verification_mode = verification_mode
        self._sem = asyncio.Semaphore(max(1, profile.concurrency))
        self._seen_collisions: set[tuple[str, str]] = set()
        self.verified_drafts: dict[str, str] = {}

    async def _sync_state(self, tasks: Iterable[TaskNode]) -> None:
        await self._scadg.sync_tasks(list(tasks))

    async def _restore_staged_patches(
        self,
        agent_id: str,
        prior: list[StagedPatch],
        *,
        sync: bool = True,
    ) -> None:
        restore_fn = getattr(self._ws, "restore_agent_staged_patches", None)
        if callable(restore_fn):
            restore_fn(agent_id, prior)
            if sync:
                staged = getattr(self._ws, "staged_patches", None)
                if isinstance(staged, list):
                    await self._scadg.sync_patches(staged)

    async def _notify_collisions(
        self, res_collisions: list[CollisionRecord], sender_agent: str
    ) -> None:
        for col in res_collisions:
            pair = (min(col.node_a, col.node_b), max(col.node_a, col.node_b))
            if pair in self._seen_collisions:
                continue
            self._seen_collisions.add(pair)
            owners = _owner_map(self._scadg.get_snapshot())
            targets = {owners.get(col.node_a, ""), owners.get(col.node_b, "")} - {"", "lead"}
            for target in targets:
                await self._bus.send(
                    PeerEnvelope(
                        msg_id=f"col_{col.node_a}_{col.node_b}_{target}",
                        run_id=self._run_id,
                        from_agent=sender_agent,
                        to_agent=target,
                        intent=MessageIntent.FLAG_CONFLICT,
                        priority=2,
                        ref_node_ids=[col.node_a, col.node_b],
                        payload=col.reason,
                    )
                )

    async def _run_task_lifecycle(
        self,
        task: TaskNode,
        all_tasks: list[TaskNode],
        static_prefix: str,
        progress_cb: ProgressCallback | None = None,
    ) -> list[str]:
        """Run one specialist through bounded rework, Stage 3A/3B gates, and Conformal Back-Off."""
        async with self._sem:
            if self._budget.exhausted():
                calls_used = getattr(self._budget, "calls_used", None)
                reason = (
                    f"Skipped due to exhausted LLM budget ({calls_used} calls)."
                    if isinstance(calls_used, int)
                    else "Skipped due to exhausted wall-clock/LLM budget."
                )
                task.status = TaskStatus.FAILED
                self._bus.mark_exited(task.assigned_agent)
                await self._sync_state(all_tasks)
                await asyncio.to_thread(
                    self._store.append_event,
                    self._run_id,
                    "task_failed",
                    {
                        "task_id": task.task_id,
                        "reason": reason,
                        "depends_on": list(task.depends_on),
                    },
                )
                return []

            occ_retries = 0
            draft_ids_to_clean: set[str] = set()
            clean_prior_ids: set[str] = set()
            rejected_ever_ids: set[str] = set()
            audited_3b_ids: set[str] = set()
            snap_init = self._scadg.get_snapshot()
            prior_invalidated_ids: set[str] = {
                n.id
                for n in iter_snapshot_nodes(snap_init)
                if getattr(n, "owner_agent", None) == task.assigned_agent
                and getattr(n, "status", None) in {NodeStatus.STALE, NodeStatus.DISPUTED}
            }

            while True:
                if task.status != TaskStatus.REWORK:
                    task.status = TaskStatus.RUNNING
                await self._sync_state(all_tasks)
                self._bus.register(task.assigned_agent)

                snapshot_before = self._scadg.get_snapshot()
                start_version = snapshot_before.version
                brief_fn: Any = self._projector.compile_worker_brief
                brief = brief_fn(
                    snapshot_before,
                    task,
                    self._profile.suffix_budget_tokens,
                    **_mode_kwargs(brief_fn, self._verification_mode),
                )

                staged_raw = getattr(self._ws, "staged_patches", None)
                agent_staged_before = (
                    [
                        p.model_copy(deep=True)
                        for p in staged_raw
                        if getattr(p, "agent_id", None) == task.assigned_agent
                    ]
                    if isinstance(staged_raw, list)
                    else []
                )

                spec_res: SpecialistResult = await self._specialist.execute_task(
                    task,
                    static_prefix,
                    brief,
                )

                commit_res = await self._scadg.commit_delta(
                    spec_res.delta,
                    expected_version=start_version,
                )
                if not commit_res.accepted:
                    occ_retries += 1
                    if occ_retries <= 2 and not self._budget.exhausted():
                        await self._restore_staged_patches(
                            task.assigned_agent, agent_staged_before, sync=False
                        )
                        continue
                    # Fall back to un-versioned merge on final OCC retry
                    commit_res = await self._scadg.commit_delta(spec_res.delta)

                staged = getattr(self._ws, "staged_patches", None)
                staged_delta_patch = False
                if isinstance(staged, list):
                    await self._scadg.sync_patches(staged)
                    staged_delta_patch = sum(
                        1 for p in staged if getattr(p, "agent_id", None) == task.assigned_agent
                    ) > len(agent_staged_before)

                if commit_res.collisions:
                    await self._notify_collisions(commit_res.collisions, task.assigned_agent)

                submitted_ids = _delta_node_ids(spec_res.delta)
                submitted_set = set(submitted_ids)
                draft_ids_to_clean.update(submitted_ids)

                # Stage 3A Deterministic Gate (0 LLM calls, always runs)
                snap_now = self._scadg.get_snapshot()
                gate_fn: Any = self._det_gate.audit_submission
                stage3a_tickets = await gate_fn(
                    snap_now,
                    spec_res.delta,
                    spec_res.draft_text,
                    task.assigned_agent,
                    thinking=spec_res.thinking,
                    logprobs=spec_res.logprobs,
                    **_mode_kwargs(gate_fn, self._verification_mode),
                )
                existing_3a_targets = {t.target_node_id for t in stage3a_tickets}
                for col in commit_res.collisions:
                    target_col_id: str | None = None
                    other_col_id: str | None = None
                    if col.losing_node_id and col.losing_node_id in submitted_set:
                        target_col_id = col.losing_node_id
                        other_col_id = col.winning_node_id or (
                            col.node_a if col.losing_node_id == col.node_b else col.node_b
                        )
                    elif col.losing_node_id is None:
                        if col.node_b in submitted_set:
                            target_col_id = col.node_b
                            other_col_id = col.node_a
                        elif col.node_a in submitted_set:
                            target_col_id = col.node_a
                            other_col_id = col.node_b
                    if target_col_id and target_col_id not in existing_3a_targets:
                        stage3a_tickets.append(
                            RejectionTicket(
                                ticket_id=(
                                    f"col_{task.task_id}_{task.rework_count}_{target_col_id}"
                                ),
                                target_node_id=target_col_id,
                                defect_class=DefectClass.CONTRADICTION,
                                auditor_name="scadg",
                                concrete_evidence=(
                                    col.reason
                                    or f"Figure {target_col_id} conflicted with {other_col_id}."
                                ),
                                required_fix=(
                                    f"Reconcile {target_col_id} with conflicting figure {other_col_id}."
                                ),
                                severity="hard",
                            )
                        )
                        existing_3a_targets.add(target_col_id)
                if (
                    not stage3a_tickets
                    and not submitted_ids
                    and not spec_res.draft_text.strip()
                    and not staged_delta_patch
                ):
                    stage3a_tickets.append(
                        RejectionTicket(
                            ticket_id=f"empty_{task.task_id}_{task.rework_count}",
                            target_node_id=task.task_id,
                            defect_class=DefectClass.UNSUPPORTED_CLAIM,
                            auditor_name="det_gate",
                            concrete_evidence=(
                                f"Task '{task.task_id}' submitted an empty GraphDelta with no figures, "
                                "claims, assumptions, decisions, prose, or staged patches."
                            ),
                            required_fix=(
                                "Emit a populated JSON GraphDelta with grounded figures, claims, "
                                "assumptions, or knowledge gaps."
                            ),
                            severity="hard",
                        )
                    )

                promoted_param_ids: set[str] = set()
                stage3b_tickets: list[RejectionTicket] = []
                snap_now_status = {
                    getattr(n, "id", ""): getattr(n, "status", None)
                    for n in iter_snapshot_nodes(snap_now)
                    if getattr(n, "id", None)
                }
                audit_ids = [
                    nid
                    for nid in dict.fromkeys(
                        [
                            *submitted_ids,
                            *sorted(clean_prior_ids - audited_3b_ids - rejected_ever_ids),
                        ]
                    )
                    if snap_now_status.get(nid) not in _NON_PROMOTABLE_STATUSES
                ]
                stage3b_skipped_budget = False
                if not stage3a_tickets and audit_ids:
                    if not self._budget.exhausted():
                        task.status = TaskStatus.AUDITING
                        await self._sync_state(all_tasks)
                        await self._emit_task_progress(all_tasks, task, progress_cb)
                        merged_flag = (
                            self._profile.merged_blind_audit or self._budget.is_degraded_mode()
                        )
                        auditor_fn: Any = self._auditors.audit_specialist
                        verdict = await auditor_fn(
                            snap_now,
                            task.task_id,
                            audit_ids,
                            merged=merged_flag,
                            **_mode_kwargs(auditor_fn, self._verification_mode),
                        )
                        ticketed_3b = {t.target_node_id for t in verdict.tickets}
                        audited_3b_ids.update(set(audit_ids) - ticketed_3b)
                        promoted_param_ids.update(set(verdict.promoted_node_ids) - ticketed_3b)
                        stage3b_tickets.extend(verdict.tickets)
                        if promoted_param_ids:
                            await self._scadg.set_node_statuses(
                                {nid: NodeStatus.VERIFIED for nid in promoted_param_ids},
                                parametric_verified_ids=promoted_param_ids,
                            )
                    else:
                        stage3b_skipped_budget = True

                all_tickets = [*stage3a_tickets, *stage3b_tickets]
                valid_tickets = [
                    t for t in all_tickets if self._loop.validate_rejection_contract(t)
                ]
                decision = self._loop.evaluate_rework(
                    task.task_id,
                    valid_tickets,
                    self._scadg.get_snapshot(),
                )

                if decision.action == LoopActionType.ACCEPT and stage3b_skipped_budget:
                    task.status = TaskStatus.BACKED_OFF
                    self._bus.mark_exited(task.assigned_agent)
                    await self._sync_state(all_tasks)
                    await self._emit_task_progress(all_tasks, task, progress_cb)
                    return []

                if decision.action == LoopActionType.ACCEPT:
                    current_set = set(submitted_ids)
                    snap_accept = self._scadg.get_snapshot()
                    status_by_id = {
                        getattr(n, "id", ""): getattr(n, "status", None)
                        for n in iter_snapshot_nodes(snap_accept)
                        if getattr(n, "id", None)
                    }
                    promote_ids = {
                        nid
                        for nid in (current_set | (clean_prior_ids - rejected_ever_ids))
                        if status_by_id.get(nid) not in _NON_PROMOTABLE_STATUSES
                    }
                    status_updates: dict[str, NodeStatus] = {
                        nid: NodeStatus.VERIFIED for nid in promote_ids
                    }
                    # Reject/supersede leftover draft nodes from earlier attempts.
                    for stale_draft in draft_ids_to_clean - promote_ids:
                        st_cur = status_by_id.get(stale_draft)
                        if st_cur not in _NON_PROMOTABLE_STATUSES:
                            status_updates[stale_draft] = NodeStatus.REJECTED
                        elif st_cur == NodeStatus.STALE:
                            status_updates[stale_draft] = NodeStatus.SUPERSEDED
                    for stale_prior in prior_invalidated_ids - promote_ids - draft_ids_to_clean:
                        if status_by_id.get(stale_prior) in {NodeStatus.STALE, NodeStatus.DISPUTED}:
                            status_updates[stale_prior] = NodeStatus.SUPERSEDED
                    await self._scadg.set_node_statuses(
                        status_updates,
                        parametric_verified_ids=promoted_param_ids & promote_ids,
                    )
                    task.status = TaskStatus.VERIFIED
                    self.verified_drafts[task.task_id] = spec_res.draft_text
                    self._bus.mark_exited(task.assigned_agent)
                    await self._sync_state(all_tasks)
                    await self._emit_task_progress(all_tasks, task, progress_cb)
                    await asyncio.to_thread(
                        self._store.append_event,
                        self._run_id,
                        "node_committed",
                        {"task_id": task.task_id, "node_ids": sorted(promote_ids)},
                    )
                    return []

                if decision.action == LoopActionType.REWORK and not self._budget.exhausted():
                    await self._restore_staged_patches(task.assigned_agent, agent_staged_before)
                    await self._scadg.record_rejections(valid_tickets)
                    candidate_set = submitted_set | set(audit_ids)
                    failed_targets = {
                        t.target_node_id for t in valid_tickets if t.target_node_id in candidate_set
                    }
                    if failed_targets:
                        changed = True
                        while changed:
                            changed = False
                            for claim in (*spec_res.delta.claims, *snap_now.claims):
                                if (
                                    claim.id not in failed_targets
                                    and getattr(claim, "owner_agent", None) == task.assigned_agent
                                    and any(sid in failed_targets for sid in claim.supported_by)
                                ):
                                    failed_targets.add(claim.id)
                                    changed = True
                            for dec in (*spec_res.delta.decisions, *snap_now.decisions):
                                if (
                                    dec.id not in failed_targets
                                    and getattr(dec, "owner_agent", None) == task.assigned_agent
                                    and any(
                                        sid in failed_targets
                                        for sid in (
                                            *dec.rationale_ids,
                                            *dec.depends_on,
                                            *dec.conditional_on,
                                        )
                                    )
                                ):
                                    failed_targets.add(dec.id)
                                    changed = True
                        newly_clean = candidate_set - failed_targets
                        rejected_ever_ids -= newly_clean
                        rejected_ever_ids.update(failed_targets)
                        clean_prior_ids -= failed_targets
                        clean_prior_ids.update(newly_clean)
                        audited_3b_ids -= failed_targets
                        await self._scadg.set_node_statuses(
                            {nid: NodeStatus.REJECTED for nid in failed_targets}
                        )
                    elif submitted_ids:
                        rejected_ever_ids.update(submitted_set)
                        clean_prior_ids -= submitted_set
                        audited_3b_ids -= submitted_set
                        await self._scadg.set_node_statuses(
                            {nid: NodeStatus.REJECTED for nid in submitted_ids}
                        )
                    task.status = TaskStatus.REWORK
                    task.rework_count += 1
                    await self._sync_state(all_tasks)
                    await self._emit_task_progress(all_tasks, task, progress_cb)
                    await asyncio.to_thread(
                        self._store.append_event,
                        self._run_id,
                        "rework_dispatched",
                        {
                            "task_id": task.task_id,
                            "rework_count": task.rework_count,
                            "ticket_count": len(valid_tickets),
                        },
                    )
                    continue

                # Bounded Conformal Back-Off (ROLLBACK_AND_BACKOFF / CONFORMAL_BACKOFF / BRANCH_CONDITIONAL / exhausted)
                await self._restore_staged_patches(task.assigned_agent, agent_staged_before)
                await self._scadg.record_rejections(valid_tickets)
                backed_targets = await self._loop.apply_conformal_backoff(
                    self._scadg,
                    self._llm,
                    self._det_gate,
                    self._sandbox,
                    valid_tickets,
                )
                del backed_targets
                # Ensure rejected offending draft nodes of this task are not left active PROPOSED.
                snap_post_bo = self._scadg.get_snapshot()
                bo_status_by_id = {
                    getattr(n, "id", ""): getattr(n, "status", None)
                    for n in iter_snapshot_nodes(snap_post_bo)
                    if getattr(n, "id", None)
                }
                active_ids = {
                    nid: NodeStatus.REJECTED
                    for nid in draft_ids_to_clean
                    if bo_status_by_id.get(nid) == NodeStatus.PROPOSED
                }
                if active_ids:
                    await self._scadg.set_node_statuses(active_ids)

                task.status = TaskStatus.BACKED_OFF
                self._bus.mark_exited(task.assigned_agent)
                await self._sync_state(all_tasks)
                await self._emit_task_progress(all_tasks, task, progress_cb)
                return []

    @staticmethod
    async def _emit_task_progress(
        all_tasks: list[TaskNode],
        task: TaskNode,
        progress_cb: ProgressCallback | None,
    ) -> None:
        done_count = sum(1 for t in all_tasks if t.status in _TERMINAL_TASK_STATUSES)
        prog = round(min(0.75, 0.15 + 0.60 * (done_count / max(1, len(all_tasks)))), 3)
        await _emit_progress(progress_cb, prog, f"{task.task_id}:{task.status.value.lower()}")

    async def run(
        self,
        plan: ExecutionPlan,
        static_prefix: str,
        *,
        progress_cb: ProgressCallback | None = None,
    ) -> list[TaskNode]:
        """Execute DAG waves with verification barriers, wave audit, ATMS re-runs & cancellation."""
        tasks = [t.model_copy(deep=True) for t in plan.tasks]
        for t in tasks:
            self._bus.register(t.assigned_agent)
        await self._sync_state(tasks)

        wave_idx = 0
        total_tasks = max(1, len(tasks))
        active_children: list[asyncio.Task[list[str]]] = []

        try:
            while True:
                completed_ids = {
                    t.task_id
                    for t in tasks
                    if t.status in {TaskStatus.VERIFIED, TaskStatus.BACKED_OFF}
                }
                if len(completed_ids) >= len(tasks):
                    break

                ready_wave = [
                    t
                    for t in tasks
                    if t.status in _PENDING_TASK_STATUSES
                    and all(dep in completed_ids for dep in t.depends_on)
                ]
                if not ready_wave or self._budget.exhausted():
                    break

                wave_idx += 1
                for t in ready_wave:
                    t.status = TaskStatus.READY
                await self._sync_state(tasks)
                prog = round(min(0.75, 0.15 + 0.60 * (len(completed_ids) / total_tasks)), 3)
                await _emit_progress(progress_cb, prog, f"wave_{wave_idx}")

                active_children = [
                    asyncio.create_task(
                        self._run_task_lifecycle(t, tasks, static_prefix, progress_cb=progress_cb),
                        name=f"coc-{self._run_id}-{t.task_id}",
                    )
                    for t in ready_wave
                ]
                await asyncio.gather(*active_children)
                active_children = []

                # Per-wave Cross-Specialist Consistency Barrier before downstream waves unlock
                snap_wave = self._scadg.get_snapshot()
                cross_tickets: list[RejectionTicket] = []
                inactive_wave = {
                    NodeStatus.REJECTED,
                    NodeStatus.SUPERSEDED,
                    NodeStatus.STALE,
                    NodeStatus.DISPUTED,
                    NodeStatus.BACKED_OFF,
                }
                active_wave_owners = {
                    n.owner_agent
                    for coll in (
                        snap_wave.figures,
                        snap_wave.assumptions,
                        snap_wave.claims,
                        snap_wave.decisions,
                        snap_wave.constraints,
                    )
                    for n in coll
                    if n.owner_agent
                    and n.owner_agent not in {"lead", "system"}
                    and n.status not in inactive_wave
                }
                if len(tasks) > 1 and len(active_wave_owners) >= 2 and not self._budget.exhausted():
                    cross_tickets = await self._auditors.audit_cross_step(snap_wave)
                    cross_tickets = [
                        tk for tk in cross_tickets if self._loop.validate_rejection_contract(tk)
                    ]
                    if cross_tickets:
                        await self._scadg.record_rejections(cross_tickets)

                # Detect ATMS STALE/DISPUTED invalidations or cross-wave conflicts hitting completed tasks
                stale_agents = _owners_with_status(snap_wave, NodeStatus.STALE)
                disputed_agents = _owners_with_status(snap_wave, NodeStatus.DISPUTED)
                owners_map = _owner_map(snap_wave)
                conflict_agents = {
                    owners_map[tk.target_node_id]
                    for tk in cross_tickets
                    if tk.target_node_id in owners_map
                }
                affected_tasks = [
                    t
                    for t in tasks
                    if t.status == TaskStatus.VERIFIED
                    and (
                        t.assigned_agent in stale_agents
                        or t.assigned_agent in disputed_agents
                        or t.assigned_agent in conflict_agents
                    )
                ]

                if affected_tasks:
                    if self._loop.record_cascade_wave() and not self._budget.exhausted():
                        affected_ids = [t.task_id for t in affected_tasks]
                        affected_agents = {t.assigned_agent for t in affected_tasks}
                        protected_wave_ids = {
                            n.id
                            for n in (
                                *snap_wave.constraints,
                                *snap_wave.prompt_facts,
                                *snap_wave.evidence,
                            )
                        }
                        retire_cross_ids = {
                            tk.target_node_id: NodeStatus.REJECTED
                            for tk in cross_tickets
                            if tk.target_node_id in owners_map
                            and owners_map[tk.target_node_id] in affected_agents
                            and tk.target_node_id not in protected_wave_ids
                        }
                        if retire_cross_ids:
                            await self._scadg.set_node_statuses(retire_cross_ids)
                        for t in affected_tasks:
                            self.verified_drafts.pop(t.task_id, None)
                            await self._restore_staged_patches(t.assigned_agent, [], sync=True)
                            self._loop.reset_task(t.task_id)
                            t.status = TaskStatus.STALE
                            self._bus.register(t.assigned_agent)
                        await self._sync_state(tasks)
                        await asyncio.to_thread(
                            self._store.append_event,
                            self._run_id,
                            "atms_invalidation",
                            {"affected_tasks": affected_ids, "wave": wave_idx},
                        )
                    else:
                        if cross_tickets:
                            await self._loop.apply_conformal_backoff(
                                self._scadg,
                                self._llm,
                                self._det_gate,
                                self._sandbox,
                                cross_tickets,
                            )
                        for t in affected_tasks:
                            self.verified_drafts.pop(t.task_id, None)
                            t.status = TaskStatus.BACKED_OFF
                            self._bus.mark_exited(t.assigned_agent)
                        await self._sync_state(tasks)
                elif cross_tickets:
                    await self._loop.apply_conformal_backoff(
                        self._scadg,
                        self._llm,
                        self._det_gate,
                        self._sandbox,
                        cross_tickets,
                    )

                reset_fn = getattr(self._bus, "reset_phase_budgets", None)
                if callable(reset_fn):
                    reset_fn()

            # Mark any tasks skipped due to exhaustion or unresolved cycles as FAILED cleanly
            final_completed = {
                t.task_id for t in tasks if t.status in {TaskStatus.VERIFIED, TaskStatus.BACKED_OFF}
            }
            for task in tasks:
                if task.status not in _TERMINAL_TASK_STATUSES:
                    missing_deps = [d for d in task.depends_on if d not in final_completed]
                    if self._budget.exhausted():
                        calls_used = getattr(self._budget, "calls_used", None)
                        elapsed_fn = getattr(self._budget, "elapsed_sec", None)
                        elapsed = elapsed_fn() if callable(elapsed_fn) else None
                        if (
                            isinstance(calls_used, int)
                            and calls_used >= self._profile.max_llm_calls
                        ):
                            reason = (
                                f"Skipped before wave started: LLM call budget exhausted "
                                f"({calls_used}/{self._profile.max_llm_calls} calls)."
                            )
                        elif isinstance(elapsed, int | float):
                            reason = (
                                f"Skipped before wave started: wall-clock time budget exhausted "
                                f"({elapsed:.1f}s / {self._profile.time_budget_sec}s)."
                            )
                        else:
                            reason = "Skipped before wave started: run budget exhausted."
                    elif missing_deps:
                        reason = f"Blocked: upstream dependency {', '.join(missing_deps)} did not complete."
                    else:
                        reason = "Skipped: task could not be scheduled before DAG termination."
                    task.status = TaskStatus.FAILED
                    self._bus.mark_exited(task.assigned_agent)
                    await asyncio.to_thread(
                        self._store.append_event,
                        self._run_id,
                        "task_failed",
                        {
                            "task_id": task.task_id,
                            "reason": reason,
                            "depends_on": list(task.depends_on),
                        },
                    )
            await self._sync_state(tasks)
            return tasks
        finally:
            for child in active_children:
                if not child.done():
                    child.cancel()
            if active_children:
                await asyncio.gather(*active_children, return_exceptions=True)


__all__ = ["DAGScheduler"]
