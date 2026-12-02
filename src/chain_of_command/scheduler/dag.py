"""Event-driven async DAG scheduler with verification barriers, wave audit, and ATMS re-runs."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable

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
    ExecutionPlan,
    GraphDelta,
    GraphSnapshot,
    LoopActionType,
    MessageIntent,
    NodeStatus,
    PeerEnvelope,
    RejectionTicket,
    TaskNode,
    TaskStatus,
)
from chain_of_command.graph.scadg import SCADGEngine, iter_snapshot_nodes
from chain_of_command.scheduler.loop_control import LoopController

_TERMINAL_TASK_STATUSES = frozenset({TaskStatus.VERIFIED, TaskStatus.BACKED_OFF, TaskStatus.FAILED})
_PENDING_TASK_STATUSES = frozenset(
    {TaskStatus.PENDING, TaskStatus.READY, TaskStatus.REWORK, TaskStatus.STALE}
)


async def _emit_progress(cb: ProgressCallback | None, progress: float, phase: str) -> None:
    if cb is None:
        return
    res = cb(progress, phase)
    if asyncio.iscoroutine(res):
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
        self._sem = asyncio.Semaphore(max(1, profile.concurrency))
        self._seen_collisions: set[tuple[str, str]] = set()

    async def _sync_state(self, tasks: Iterable[TaskNode]) -> None:
        await self._scadg.sync_tasks(list(tasks))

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
    ) -> list[str]:
        """Run one specialist through bounded rework, Stage 3A/3B gates, and Conformal Back-Off."""
        async with self._sem:
            stale_triggered_nodes: list[str] = []
            occ_retries = 0
            draft_ids_to_clean: set[str] = set()

            while True:
                if task.status != TaskStatus.REWORK:
                    task.status = TaskStatus.RUNNING
                await self._sync_state(all_tasks)
                self._bus.register(task.assigned_agent)

                snapshot_before = self._scadg.get_snapshot()
                start_version = snapshot_before.version
                brief = self._projector.compile_worker_brief(
                    snapshot_before,
                    task,
                    self._profile.suffix_budget_tokens,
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
                        restore_fn = getattr(self._ws, "restore_agent_staged_patches", None)
                        if callable(restore_fn):
                            restore_fn(task.assigned_agent, agent_staged_before)
                        continue
                    # Fall back to un-versioned merge on final OCC retry
                    commit_res = await self._scadg.commit_delta(spec_res.delta)

                staged = getattr(self._ws, "staged_patches", None)
                if isinstance(staged, list):
                    await self._scadg.sync_patches(staged)

                stale_triggered_nodes.extend(commit_res.stale_node_ids)
                if commit_res.collisions:
                    await self._notify_collisions(commit_res.collisions, task.assigned_agent)

                submitted_ids = _delta_node_ids(spec_res.delta)
                draft_ids_to_clean.update(submitted_ids)

                # Stage 3A Deterministic Gate (0 LLM calls, always runs)
                snap_now = self._scadg.get_snapshot()
                stage3a_tickets = await self._det_gate.audit_submission(
                    snap_now,
                    spec_res.delta,
                    spec_res.draft_text,
                    task.assigned_agent,
                    thinking=spec_res.thinking,
                    logprobs=spec_res.logprobs,
                )

                promoted_param_ids: set[str] = set()
                stage3b_tickets: list[RejectionTicket] = []
                if not stage3a_tickets and submitted_ids and not self._budget.exhausted():
                    task.status = TaskStatus.AUDITING
                    await self._sync_state(all_tasks)
                    verdict = await self._auditors.audit_specialist(
                        snap_now,
                        task.task_id,
                        submitted_ids,
                        merged=self._profile.merged_blind_audit,
                    )
                    promoted_param_ids.update(verdict.promoted_node_ids)
                    stage3b_tickets.extend(verdict.tickets)
                    if promoted_param_ids:
                        await self._scadg.set_node_statuses(
                            {nid: NodeStatus.VERIFIED for nid in promoted_param_ids},
                            parametric_verified_ids=promoted_param_ids,
                        )

                all_tickets = [*stage3a_tickets, *stage3b_tickets]
                valid_tickets = [
                    t for t in all_tickets if self._loop.validate_rejection_contract(t)
                ]
                decision = self._loop.evaluate_rework(
                    task.task_id,
                    valid_tickets,
                    self._scadg.get_snapshot(),
                )

                if decision.action == LoopActionType.ACCEPT:
                    current_set = set(submitted_ids)
                    status_updates: dict[str, NodeStatus] = {
                        nid: NodeStatus.VERIFIED for nid in submitted_ids
                    }
                    # Reject abandoned draft nodes from earlier failed attempts of this task
                    for stale_draft in draft_ids_to_clean - current_set:
                        status_updates[stale_draft] = NodeStatus.REJECTED
                    stale_from_cleanup = await self._scadg.set_node_statuses(
                        status_updates,
                        parametric_verified_ids=promoted_param_ids,
                    )
                    stale_triggered_nodes.extend(stale_from_cleanup)
                    task.status = TaskStatus.VERIFIED
                    self._bus.mark_exited(task.assigned_agent)
                    await self._sync_state(all_tasks)
                    await asyncio.to_thread(
                        self._store.append_event,
                        self._run_id,
                        "node_committed",
                        {"task_id": task.task_id, "node_ids": submitted_ids},
                    )
                    return stale_triggered_nodes

                if decision.action == LoopActionType.REWORK and not self._budget.exhausted():
                    await self._scadg.record_rejections(valid_tickets)
                    # Reject failed draft nodes so unverified prose/figures cannot leak downstream.
                    if submitted_ids:
                        await self._scadg.set_node_statuses(
                            {nid: NodeStatus.REJECTED for nid in submitted_ids}
                        )
                    task.status = TaskStatus.REWORK
                    task.rework_count += 1
                    await self._sync_state(all_tasks)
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
                await self._scadg.record_rejections(valid_tickets)
                backed_targets = await self._loop.apply_conformal_backoff(
                    self._scadg,
                    self._llm,
                    self._det_gate,
                    self._sandbox,
                    valid_tickets,
                )
                # Ensure rejected offending nodes are not left in active PROPOSED status.
                snap_post_bo = self._scadg.get_snapshot()
                active_ids = {
                    nid: NodeStatus.REJECTED
                    for nid in set(backed_targets) | set(submitted_ids)
                    if any(
                        getattr(n, "id", None) == nid
                        and getattr(n, "status", None) == NodeStatus.PROPOSED
                        for n in iter_snapshot_nodes(snap_post_bo)
                    )
                }
                if active_ids:
                    await self._scadg.set_node_statuses(active_ids)

                task.status = TaskStatus.BACKED_OFF
                self._bus.mark_exited(task.assigned_agent)
                await self._sync_state(all_tasks)
                return stale_triggered_nodes

    async def run(
        self,
        plan: ExecutionPlan,
        static_prefix: str,
        *,
        progress_cb: ProgressCallback | None = None,
    ) -> list[TaskNode]:
        """Execute DAG waves with verification barriers, wave audit, ATMS re-runs & cancellation."""
        tasks = [t.model_copy(deep=True) for t in plan.tasks]
        task_by_id = {t.task_id: t for t in tasks}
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
                        self._run_task_lifecycle(t, tasks, static_prefix),
                        name=f"coc-{self._run_id}-{t.task_id}",
                    )
                    for t in ready_wave
                ]
                await asyncio.gather(*active_children)
                active_children = []

                # Per-wave Cross-Specialist Consistency Barrier before downstream waves unlock
                snap_wave = self._scadg.get_snapshot()
                cross_tickets: list[RejectionTicket] = []
                if len(tasks) > 1 and not self._budget.exhausted():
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
                    if t.status in {TaskStatus.VERIFIED, TaskStatus.BACKED_OFF}
                    and (
                        t.assigned_agent in stale_agents
                        or t.assigned_agent in disputed_agents
                        or t.assigned_agent in conflict_agents
                    )
                ]

                if affected_tasks:
                    if self._loop.record_cascade_wave() and not self._budget.exhausted():
                        affected_ids = [t.task_id for t in affected_tasks]
                        for t in affected_tasks:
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
                        disputed_tasks = [
                            t
                            for t in affected_tasks
                            if t.assigned_agent in disputed_agents
                            and t.status == TaskStatus.VERIFIED
                        ]
                        if disputed_tasks:
                            for t in disputed_tasks:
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
            for tid, task in task_by_id.items():
                if task.status not in _TERMINAL_TASK_STATUSES:
                    task.status = TaskStatus.FAILED
                    self._bus.mark_exited(task.assigned_agent)
                    _ = tid
            await self._sync_state(tasks)
            return tasks
        except asyncio.CancelledError:
            for child in active_children:
                if not child.done():
                    child.cancel()
            if active_children:
                await asyncio.gather(*active_children, return_exceptions=True)
            raise


__all__ = ["DAGScheduler"]
