"""Monotonic defect latching, best-so-far rollback, cascade cap, and bounded Conformal Back-Off.

Owned by Lane 2 (Kabir). Implements `LoopControllerProtocol` from `contracts.py`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from chain_of_command.agents.det_gate import NumericMatcher, _TransientSCADG, strip_unbacked_tokens
from chain_of_command.contracts import (
    BudgetGovernorProtocol,
    DeterministicGateProtocol,
    LLMClientProtocol,
    SandboxProtocol,
    SCADGProtocol,
)
from chain_of_command.graph.models import (
    AssumptionNode,
    ClaimNode,
    DefectClass,
    EdgeType,
    EpistemicTier,
    EvidenceNode,
    GraphDelta,
    GraphEdge,
    GraphSnapshot,
    LoopActionType,
    LoopDecision,
    NodeStatus,
    RejectionTicket,
)

logger = logging.getLogger(__name__)

_STYLE_ONLY_RE = re.compile(
    r"\b(?:tone|style|stylistic|phrasing|wording|formatting|readability|verbose|wordy|"
    r"polish|prose\s+flow|writing\s+flow|narrative\s+flow|clarity|could be clearer|"
    r"sounds?\s+better|nicer|rephrase)\b",
    re.IGNORECASE,
)

_CONCRETE_SIGNAL_RE = re.compile(
    r"(?:\d|https?://|@[PEFACDK]|unsat|contradict|mismatch|missing|constraint|assert|"
    r"denominator|unit|evse|hesitation|forged|unverified|unsourced|unsupported|failed|source_ids|"
    r"supported_by|collision|false|invalid|absent)",
    re.IGNORECASE,
)

_UNSOURCED_DEFECTS: frozenset[DefectClass] = frozenset(
    {
        DefectClass.UNSOURCED_FIGURE,
        DefectClass.CITATION_FORGERY,
        DefectClass.UNIT_MISMATCH,
    }
)
_CONTRADICTION_DEFECTS: frozenset[DefectClass] = frozenset(
    {
        DefectClass.CONTRADICTION,
        DefectClass.CONSTRAINT_VIOLATION,
    }
)
_UNSUPPORTED_DEFECTS: frozenset[DefectClass] = frozenset(
    {
        DefectClass.UNSUPPORTED_CLAIM,
        DefectClass.HESITATION_FLAG,
    }
)


@dataclass
class _TaskLoopState:
    attempts: int = 0
    rework_cycles: int = 0
    best_defect_sum: int = 10**9
    best_version: int = 0
    prev_defect_sum: int | None = None
    prev_failing_nodes: set[str] = field(default_factory=set)
    cleared_nodes: set[str] = field(default_factory=set)


def compute_defect_vector(tickets: list[RejectionTicket]) -> tuple[int, int, int]:
    """Compute `(unsourced_figures, contradictions, unsupported_claims)` defect vector."""
    unsourced = sum(1 for t in tickets if t.defect_class in _UNSOURCED_DEFECTS)
    contradictions = sum(1 for t in tickets if t.defect_class in _CONTRADICTION_DEFECTS)
    unsupported = sum(1 for t in tickets if t.defect_class in _UNSUPPORTED_DEFECTS)
    return (unsourced, contradictions, unsupported)


def validate_ticket_contract(ticket: RejectionTicket) -> bool:
    """Enforce falsification-proof rejection contract, dropping vague/style-only tickets."""
    target = ticket.target_node_id.strip()
    evidence = ticket.concrete_evidence.strip()
    fix = ticket.required_fix.strip()

    if not target or not evidence or not fix:
        return False
    if len(evidence) < 8 or len(fix) < 5:
        return False
    if not isinstance(ticket.defect_class, DefectClass):
        return False

    # Drop purely stylistic/nitpick complaints that carry zero concrete factual/structural signal
    if _STYLE_ONLY_RE.search(evidence) and not _CONCRETE_SIGNAL_RE.search(evidence):
        return False
    return True


class LoopController:
    """Monotonic defect-latching loop controller with best-so-far rollback and bounded back-off."""

    def __init__(
        self,
        r_max: int = 2,
        c_max: int = 2,
        budget: BudgetGovernorProtocol | None = None,
    ) -> None:
        self.r_max = max(0, r_max)
        self.c_max = max(0, c_max)
        self._budget = budget
        self._tasks: dict[str, _TaskLoopState] = {}
        self.cascade_waves_used: int = 0

    def reset_task(self, task_id: str) -> None:
        """Reset monotonic loop state for ``task_id`` before an ATMS STALE re-execution."""
        self._tasks.pop(task_id, None)

    @staticmethod
    def _task_output_node_ids(
        snapshot: GraphSnapshot,
        task_id: str,
        failing_set: set[str],
    ) -> set[str]:
        """Return active output node IDs scoped to ``task_id`` (excluding global/inactive nodes)."""
        inactive = {
            NodeStatus.REJECTED,
            NodeStatus.SUPERSEDED,
            NodeStatus.STALE,
            NodeStatus.DISPUTED,
        }
        task_owners = {t.assigned_agent for t in snapshot.tasks if t.task_id == task_id}
        output_nodes = (
            *snapshot.figures,
            *snapshot.assumptions,
            *snapshot.claims,
            *snapshot.decisions,
        )
        active_nodes = [n for n in output_nodes if n.status not in inactive]
        if not task_owners and failing_set:
            task_owners = {n.owner_agent for n in output_nodes if n.id in failing_set}
        if task_owners:
            return {n.id for n in active_nodes if n.owner_agent in task_owners}
        return {n.id for n in active_nodes}

    def can_cascade(self) -> bool:
        """Return True if another ATMS cascade wave is allowed under global `c_max`."""
        return self.cascade_waves_used < self.c_max

    def record_cascade_wave(self) -> bool:
        """Consume one ATMS cascade wave slot; return False if global `c_max` is exhausted."""
        if self.cascade_waves_used >= self.c_max:
            return False
        self.cascade_waves_used += 1
        return True

    def validate_rejection_contract(self, ticket: RejectionTicket) -> bool:
        """Validate falsification-proof rejection contract (drops DEFECTBED style false alarms)."""
        return validate_ticket_contract(ticket)

    def evaluate_rework(
        self,
        task_id: str,
        new_tickets: list[RejectionTicket],
        snapshot: GraphSnapshot,
    ) -> LoopDecision:
        """Latch monotonic defect reduction, detect regressions, and bound rework strictly by r_max."""
        valid_tickets = [t for t in new_tickets if self.validate_rejection_contract(t)]
        defect_vec = compute_defect_vector(valid_tickets)
        total_defects = sum(defect_vec)
        failing_nodes = sorted({t.target_node_id for t in valid_tickets})
        failing_set = set(failing_nodes)

        state = self._tasks.setdefault(task_id, _TaskLoopState())
        # A call arriving after a prior ACCEPT indicates an ATMS STALE re-run; start a fresh cycle.
        if state.attempts > 0 and state.prev_defect_sum == 0:
            state = _TaskLoopState()
            self._tasks[task_id] = state
        scoped_nodes = self._task_output_node_ids(snapshot, task_id, failing_set)

        if total_defects == 0:
            state.cleared_nodes.update(state.prev_failing_nodes)
            state.cleared_nodes.update(scoped_nodes)
            state.best_defect_sum = 0
            state.best_version = snapshot.version
            state.prev_defect_sum = 0
            state.prev_failing_nodes = set()
            state.attempts += 1
            return LoopDecision(
                action=LoopActionType.ACCEPT,
                reason="Zero valid defects remaining; submission accepted.",
                defect_vector=defect_vec,
                target_node_ids=[],
            )

        # Detect regression on any previously cleared node (either cleared from a prior defect or
        # clean in an earlier snapshot for this task).
        if state.attempts > 0:
            regressed_nodes = sorted(failing_set & state.cleared_nodes)
            if regressed_nodes:
                return LoopDecision(
                    action=LoopActionType.ROLLBACK_AND_BACKOFF,
                    reason=(
                        f"Regression detected on previously cleared node(s) {regressed_nodes}; "
                        f"rolling back to version {state.best_version} and invoking bounded Conformal Back-Off."
                    ),
                    defect_vector=defect_vec,
                    target_node_ids=failing_nodes,
                    rollback_version=state.best_version,
                )

            if state.prev_defect_sum is not None and total_defects >= state.prev_defect_sum:
                return LoopDecision(
                    action=LoopActionType.ROLLBACK_AND_BACKOFF,
                    reason=(
                        f"Non-monotonic rework cycle (defects {total_defects} >= previous "
                        f"{state.prev_defect_sum}); rolling back to version {state.best_version} "
                        "and invoking bounded Conformal Back-Off."
                    ),
                    defect_vector=defect_vec,
                    target_node_ids=failing_nodes,
                    rollback_version=state.best_version,
                )

        # Update cleared nodes & best-so-far latch
        if state.attempts == 0:
            # Output nodes owned by this task that passed without defects are latched as clean
            state.cleared_nodes.update(scoped_nodes - failing_set)
        else:
            newly_cleared = state.prev_failing_nodes - failing_set
            state.cleared_nodes.update(newly_cleared)

        if total_defects < state.best_defect_sum:
            state.best_defect_sum = total_defects
            state.best_version = snapshot.version

        state.attempts += 1
        state.prev_defect_sum = total_defects
        state.prev_failing_nodes = failing_set

        if state.rework_cycles >= self.r_max:
            all_contradictions = all(
                t.defect_class == DefectClass.CONTRADICTION for t in valid_tickets
            )
            if all_contradictions:
                return LoopDecision(
                    action=LoopActionType.BRANCH_CONDITIONAL,
                    reason=(
                        f"Reached r_max={self.r_max} with unresolved contradiction(s); "
                        "preserving competing positions transparently via CONDITIONAL_ON."
                    ),
                    defect_vector=defect_vec,
                    target_node_ids=failing_nodes,
                )
            return LoopDecision(
                action=LoopActionType.CONFORMAL_BACKOFF,
                reason=(
                    f"Reached r_max={self.r_max} rework cycles with {total_defects} defect(s); "
                    "invoking bounded Conformal Back-Off."
                ),
                defect_vector=defect_vec,
                target_node_ids=failing_nodes,
            )

        state.rework_cycles += 1
        return LoopDecision(
            action=LoopActionType.REWORK,
            reason=(
                f"Dispatching surgical rework cycle {state.rework_cycles}/{self.r_max} "
                f"for defect vector {defect_vec}."
            ),
            defect_vector=defect_vec,
            target_node_ids=failing_nodes,
        )

    async def apply_conformal_backoff(
        self,
        scadg: SCADGProtocol,
        llm: LLMClientProtocol,
        det_gate: DeterministicGateProtocol,
        sandbox: SandboxProtocol,
        tickets: list[RejectionTicket],
    ) -> list[str]:
        """Run bounded Conformal Back-Off: AT MOST 1 LLM micro-call + pure-deterministic safety net."""
        valid_tickets = [t for t in tickets if self.validate_rejection_contract(t)]
        if not valid_tickets:
            return []

        snapshot = scadg.get_snapshot()
        task_node_ids = {t.task_id for t in snapshot.tasks}
        node_tickets = [t for t in valid_tickets if t.target_node_id not in task_node_ids]
        if node_tickets:
            valid_tickets = node_tickets

        target_ids = sorted({t.target_node_id for t in valid_tickets})
        target_id_set = set(target_ids)
        tickets_by_node: dict[str, list[RejectionTicket]] = {}
        for t in valid_tickets:
            tickets_by_node.setdefault(t.target_node_id, []).append(t)

        claim_by_id = {c.id: c for c in snapshot.claims}
        matcher = NumericMatcher()
        inactive_statuses = {
            NodeStatus.REJECTED,
            NodeStatus.SUPERSEDED,
            NodeStatus.STALE,
            NodeStatus.DISPUTED,
        }
        snapshot_node_ids = snapshot.all_node_ids()
        protected_ids = {
            n.id for n in (*snapshot.constraints, *snapshot.prompt_facts, *snapshot.evidence)
        }
        disputed_ids = {
            n.id
            for n in (
                *snapshot.figures,
                *snapshot.assumptions,
                *snapshot.claims,
                *snapshot.decisions,
            )
            if n.status == NodeStatus.DISPUTED
        }
        supersedable_ids = snapshot_node_ids - protected_ids - disputed_ids - task_node_ids
        used_backoff_ids = set(snapshot_node_ids)

        def _unique_backoff_id(prefix: str) -> str:
            cand = prefix
            idx = 2
            while cand in used_backoff_ids:
                cand = f"{prefix}_{idx}"
                idx += 1
            used_backoff_ids.add(cand)
            return cand

        active_cond_targets = {
            n.id
            for n in (
                *snapshot.figures,
                *snapshot.assumptions,
                *snapshot.claims,
                *snapshot.decisions,
            )
            if n.status not in inactive_statuses and n.id not in target_id_set
        } | {n.id for n in (*snapshot.constraints, *snapshot.prompt_facts)}

        # --- Attempt 1 (and ONLY 1) targeted LLM micro-call with thinking_mode="off" ---
        ticket_brief = "\n".join(
            f"- node={t.target_node_id} class={t.defect_class.value} evidence={t.concrete_evidence}"
            for t in valid_tickets
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You execute bounded Conformal Back-Off. Return ONLY valid JSON with key "
                    "'actions': list of {node_id, strategy, revised_text, parameter_name, "
                    "assumed_value_or_range, sensitivity_threshold, python_check, conditional_on}. "
                    "revised_text MUST be a non-empty plain-English string (never null). "
                    "Allowed strategies: STRIP_PRECISION, PROMOTE_ASSUMPTION_WITH_THRESHOLD, "
                    "MARK_KNOWLEDGE_GAP, BRANCH_CONDITIONAL. Never introduce any new unbacked numbers or URLs."
                ),
            },
            {
                "role": "user",
                "content": f"Resolve these stubborn defects via Conformal Back-Off:\n{ticket_brief}",
            },
        ]

        candidate_delta: GraphDelta | None = None
        draft_parts: list[str] = []
        handled_ids: set[str] = set()

        if self._budget is None or not self._budget.exhausted():
            try:
                resp, parsed = await llm.complete_json_with_repair(
                    messages,
                    max_tokens=512,
                    thinking_mode="off",
                )
                if self._budget is not None:
                    self._budget.record_call(resp.input_tokens, resp.output_tokens)
                    for _ in range(int(getattr(llm, "last_repair_calls", 0) or 0)):
                        self._budget.record_call(0, 0)
                payload = (
                    parsed.payload if parsed.payload and isinstance(parsed.payload, dict) else None
                )
                raw_actions: list[dict[str, Any]] = (
                    payload.get("actions", [])
                    if payload and isinstance(payload.get("actions"), list)
                    else []
                )
                if raw_actions:
                    new_evidence: list[EvidenceNode] = []
                    new_claims: list[ClaimNode] = []
                    new_assumptions: list[AssumptionNode] = []
                    new_edges: list[GraphEdge] = []
                    transient_scadg = _TransientSCADG(snapshot)
                    for item in raw_actions:
                        if not isinstance(item, dict):
                            continue
                        nid = str(item.get("node_id", "")).strip()
                        strategy = str(item.get("strategy", "")).strip().upper()
                        raw_rev = item.get("revised_text")
                        revised_text = str(raw_rev).strip() if raw_rev is not None else ""
                        if (
                            not nid
                            or nid not in target_id_set
                            or nid in handled_ids
                            or not revised_text
                            or revised_text.lower() in {"none", "null"}
                        ):
                            continue

                        if strategy == "PROMOTE_ASSUMPTION_WITH_THRESHOLD":
                            param = str(item.get("parameter_name") or nid).strip()
                            val_range = str(item.get("assumed_value_or_range") or "").strip()
                            threshold = str(item.get("sensitivity_threshold") or "").strip()
                            py_check = str(item.get("python_check") or "").strip()
                            py_ev: EvidenceNode | None = None
                            if py_check:
                                ev, sbx_res = await sandbox.execute(
                                    py_check, transient_scadg, "conformal_backoff"
                                )
                                if not sbx_res.ok:
                                    continue
                                if sbx_res.stdout.strip():
                                    threshold = sbx_res.stdout.strip()[:200]
                                    py_ev = ev
                            if not val_range or not threshold:
                                continue
                            if py_ev is not None:
                                new_evidence.append(py_ev)
                            handled_ids.add(nid)
                            draft_parts.append(revised_text)
                            a_id = _unique_backoff_id(f"A_backoff_{nid}")
                            c_id = _unique_backoff_id(f"{nid}_backed_off")
                            new_assumptions.append(
                                AssumptionNode(
                                    id=a_id,
                                    statement=revised_text,
                                    parameter_name=param,
                                    assumed_value_or_range=val_range,
                                    sensitivity_threshold=threshold,
                                    owner_agent="conformal_backoff",
                                    status=NodeStatus.BACKED_OFF,
                                )
                            )
                            new_claims.append(
                                ClaimNode(
                                    id=c_id,
                                    text=revised_text,
                                    epistemic_tier=EpistemicTier.EXPLICIT_ASSUMPTION,
                                    supported_by=[a_id],
                                    owner_agent="conformal_backoff",
                                    status=NodeStatus.BACKED_OFF,
                                )
                            )
                            if nid in supersedable_ids:
                                new_edges.append(
                                    GraphEdge(
                                        source_id=c_id,
                                        target_id=nid,
                                        edge_type=EdgeType.SUPERSEDES,
                                        reason="Conformal back-off promoted to explicit assumption",
                                    )
                                )
                        elif strategy == "BRANCH_CONDITIONAL":
                            if not any(
                                t.defect_class == DefectClass.CONTRADICTION
                                for t in tickets_by_node.get(nid, ())
                            ):
                                continue
                            cond_target = str(item.get("conditional_on") or "").strip()
                            handled_ids.add(nid)
                            draft_parts.append(revised_text)
                            cond_id = _unique_backoff_id(f"{nid}_conditional")
                            new_claims.append(
                                ClaimNode(
                                    id=cond_id,
                                    text=revised_text,
                                    epistemic_tier=EpistemicTier.KNOWLEDGE_GAP,
                                    supported_by=[],
                                    owner_agent="conformal_backoff",
                                    status=NodeStatus.BACKED_OFF,
                                )
                            )
                            if nid in supersedable_ids:
                                new_edges.append(
                                    GraphEdge(
                                        source_id=cond_id,
                                        target_id=nid,
                                        edge_type=EdgeType.SUPERSEDES,
                                        reason="Conformal back-off replaced conflicting claim with conditional branch",
                                    )
                                )
                            if cond_target in active_cond_targets and cond_target != nid:
                                new_edges.append(
                                    GraphEdge(
                                        source_id=cond_id,
                                        target_id=cond_target,
                                        edge_type=EdgeType.CONDITIONAL_ON,
                                        reason="Preserved unresolved contradiction as conditional branch",
                                    )
                                )
                        else:
                            # STRIP_PRECISION or MARK_KNOWLEDGE_GAP
                            handled_ids.add(nid)
                            draft_parts.append(revised_text)
                            tier = EpistemicTier.KNOWLEDGE_GAP
                            bo_id = _unique_backoff_id(f"{nid}_backed_off")
                            new_claims.append(
                                ClaimNode(
                                    id=bo_id,
                                    text=revised_text,
                                    epistemic_tier=tier,
                                    supported_by=[],
                                    owner_agent="conformal_backoff",
                                    status=NodeStatus.BACKED_OFF,
                                )
                            )
                            if nid in supersedable_ids:
                                new_edges.append(
                                    GraphEdge(
                                        source_id=bo_id,
                                        target_id=nid,
                                        edge_type=EdgeType.SUPERSEDES,
                                        reason=f"Conformal back-off ({strategy or 'MARK_KNOWLEDGE_GAP'})",
                                    )
                                )

                    if handled_ids >= set(target_ids):
                        candidate_delta = GraphDelta(
                            agent_id="conformal_backoff",
                            task_id="conformal_backoff",
                            evidence=new_evidence,
                            assumptions=new_assumptions,
                            claims=new_claims,
                            edges=new_edges,
                        )
            except Exception as exc:
                logger.warning(
                    "Conformal back-off micro-call failed; using deterministic fallback: %s", exc
                )
                candidate_delta = None

        # Verify the 1-shot LLM micro-call strictly through Stage 3A DeterministicGate
        if candidate_delta is not None:
            recheck_tickets = await det_gate.audit_submission(
                snapshot,
                candidate_delta,
                "\n".join(draft_parts),
                "conformal_backoff",
            )
            if not recheck_tickets:
                await scadg.commit_delta(candidate_delta)
                return target_ids

        # --- Pure-Deterministic Safety Net (guaranteed termination, 0 extra LLM calls) ---
        fallback_claims: list[ClaimNode] = []
        fallback_edges: list[GraphEdge] = []

        for nid in target_ids:
            node_tickets = tickets_by_node[nid]
            orig_claim = claim_by_id.get(nid)
            all_contra = all(t.defect_class == DefectClass.CONTRADICTION for t in node_tickets)

            if all_contra:
                safe_text = (
                    strip_unbacked_tokens(orig_claim.text, matcher)
                    if orig_claim
                    else f"Conditional position for {nid} pending conflict resolution."
                )
                cond_det_id = _unique_backoff_id(f"{nid}_conditional")
                fallback_claims.append(
                    ClaimNode(
                        id=cond_det_id,
                        text=f"[CONDITIONAL_BRANCH] {safe_text}",
                        epistemic_tier=EpistemicTier.KNOWLEDGE_GAP,
                        supported_by=[],
                        owner_agent="conformal_backoff_det",
                        status=NodeStatus.BACKED_OFF,
                    )
                )
                if nid in supersedable_ids:
                    fallback_edges.append(
                        GraphEdge(
                            source_id=cond_det_id,
                            target_id=nid,
                            edge_type=EdgeType.SUPERSEDES,
                            reason="Deterministic fallback preserving unresolved contradiction transparently.",
                        )
                    )
                cond_partner = next(iter(sorted(active_cond_targets - {nid})), None)
                if cond_partner is not None:
                    fallback_edges.append(
                        GraphEdge(
                            source_id=cond_det_id,
                            target_id=cond_partner,
                            edge_type=EdgeType.CONDITIONAL_ON,
                            reason="Preserved unresolved contradiction as conditional branch",
                        )
                    )
            else:
                stripped = (
                    strip_unbacked_tokens(orig_claim.text, matcher)
                    if orig_claim
                    else "Unverified finding requires direct primary-source verification."
                )
                reason_labels = {
                    DefectClass.UNSOURCED_FIGURE.value: "missing primary-source backing",
                    DefectClass.CONTRADICTION.value: "unresolved contradiction",
                    DefectClass.UNSUPPORTED_CLAIM.value: "missing supporting evidence",
                    DefectClass.CONSTRAINT_VIOLATION.value: "failed constraint check",
                    DefectClass.HESITATION_FLAG.value: "uncertain reasoning",
                    DefectClass.CITATION_FORGERY.value: "unverified URL or citation",
                    DefectClass.UNIT_MISMATCH.value: "unit or scale mismatch",
                }
                reasons = ", ".join(
                    sorted(
                        {
                            reason_labels.get(
                                t.defect_class.value, t.defect_class.value.lower().replace("_", " ")
                            )
                            for t in node_tickets
                        }
                    )
                )
                gap_id = _unique_backoff_id(f"{nid}_gap")
                fallback_claims.append(
                    ClaimNode(
                        id=gap_id,
                        text=(
                            f"[KNOWLEDGE_GAP] {stripped} "
                            f"(Requires direct primary-source verification: {reasons}.)"
                        ),
                        epistemic_tier=EpistemicTier.KNOWLEDGE_GAP,
                        supported_by=[],
                        owner_agent="conformal_backoff_det",
                        status=NodeStatus.BACKED_OFF,
                    )
                )
                if nid in supersedable_ids:
                    fallback_edges.append(
                        GraphEdge(
                            source_id=gap_id,
                            target_id=nid,
                            edge_type=EdgeType.SUPERSEDES,
                            reason="Deterministic Conformal Back-Off safety net.",
                        )
                    )

        fallback_delta = GraphDelta(
            agent_id="conformal_backoff_det",
            task_id="conformal_backoff",
            claims=fallback_claims,
            edges=fallback_edges,
        )
        await scadg.commit_delta(fallback_delta)
        return target_ids


__all__ = ["LoopController", "compute_defect_vector", "validate_ticket_contract"]
