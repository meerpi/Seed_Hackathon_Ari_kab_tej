"""Deterministic 4-case adversarial fault-injection suite exercising SCADG + Stage 3A/3B + LoopControl.

Owned by Lane 3 (Tejas). Verifies 100% defect catch rate and bounded zero-loop termination
across planted unsourced stats, parallel budget/schedule conflicts, arithmetic roll-up errors,
and unanswerable external data + fabricated URLs without making external network calls.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from chain_of_command.agents.auditors import BlindAuditors
from chain_of_command.agents.det_gate import DeterministicGate, NumericMatcher
from chain_of_command.config import get_profile_settings
from chain_of_command.contracts import RunStoreProtocol
from chain_of_command.graph.models import (
    ClaimNode,
    ConstraintNode,
    DecisionNode,
    DefectClass,
    EdgeType,
    EpistemicTier,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphEdge,
    GraphSnapshot,
    LLMResponse,
    LoopActionType,
    NodeStatus,
    ParsedOutput,
    PromptFactNode,
    RunState,
    RunStatus,
    StrictModel,
    TaskNode,
)
from chain_of_command.graph.scadg import SCADGEngine
from chain_of_command.scheduler.budget import BudgetGovernor
from chain_of_command.scheduler.loop_control import LoopController
from chain_of_command.tools.sandbox import PythonSandbox


class FaultCaseResult(StrictModel):
    """Outcome of a single deterministic fault-injection scenario."""

    case_id: str
    title: str
    caught: bool
    unsupported_leaked: int = 0
    contradictions_leaked: int = 0
    infinite_loops: int = 0
    cycles_used: int = 0
    action_taken: str = ""
    tickets_detected: list[str] = []
    details: str = ""


class FaultReport(StrictModel):
    """Aggregate report across all seeded adversarial fault scenarios."""

    total_cases: int
    caught_cases: int
    unsupported_leaked: int
    contradictions_leaked: int
    infinite_loops: int
    passed: bool
    cases: list[FaultCaseResult]


class _ScriptedFaultLLM:
    """Offline scripted LLM satisfying `LLMClientProtocol` for deterministic fault scenarios."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1536,
        expect_logprobs: bool = False,
        thinking_mode: Any = "default",
        thinking_budget: int | None = None,
    ) -> LLMResponse:
        self.calls += 1
        text = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        return LLMResponse(text=text, input_tokens=40, output_tokens=20, model="fault-mock")

    async def complete_json_with_repair(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1536,
        thinking_mode: Any = "default",
    ) -> tuple[LLMResponse, ParsedOutput]:
        resp = await self.complete(messages, max_tokens=max_tokens, thinking_mode=thinking_mode)
        try:
            payload = json.loads(resp.text)
            return resp, ParsedOutput(
                reasoning=resp.text,
                payload=payload if isinstance(payload, dict) else None,
            )
        except json.JSONDecodeError as exc:
            return resp, ParsedOutput(reasoning=resp.text, parse_error=str(exc))


class _SliceProjector:
    """Minimal `PromptProjectorProtocol` adapter for offline Stage 3B audit slices."""

    def build_static_prefix(
        self,
        user_prompt: str,
        prompt_facts: list[PromptFactNode],
        invariants: list[str],
    ) -> str:
        return user_prompt

    def compile_worker_brief(
        self,
        snapshot: GraphSnapshot,
        task: TaskNode,
        suffix_budget_tokens: int,
    ) -> str:
        return task.objective

    def compile_audit_slice(
        self,
        snapshot: GraphSnapshot,
        target_node_ids: list[str],
    ) -> str:
        ids = set(target_node_ids)
        lines = [f"PROMPT_FACT {pf.id}: {pf.quote}" for pf in snapshot.prompt_facts]
        for ev in snapshot.evidence:
            lines.append(f"EVIDENCE {ev.id}: {ev.quote_or_stdout}")
        for fig in snapshot.figures:
            if not ids or fig.id in ids:
                lines.append(f"FIGURE {fig.id}: {fig.entity}.{fig.metric}={fig.raw_text}")
        for claim in snapshot.claims:
            if not ids or claim.id in ids:
                lines.append(f"CLAIM {claim.id} [{claim.epistemic_tier.value}]: {claim.text}")
        for dec in snapshot.decisions:
            if not ids or dec.id in ids:
                lines.append(f"DECISION {dec.id}: {dec.action}")
        return "\n".join(lines)

    def compile_synthesis_outline(self, snapshot: GraphSnapshot) -> str:
        return "\n".join(
            c.text
            for c in snapshot.claims
            if c.status in {NodeStatus.VERIFIED, NodeStatus.BACKED_OFF}
        )


def _persist_fault_run(
    store: RunStoreProtocol,
    run_id: str,
    prompt: str,
    snapshot: GraphSnapshot,
    final_answer: str,
    calls_used: int,
) -> None:
    status = RunStatus(
        run_id=run_id,
        run_type="team",
        state=RunState.COMPLETED,
        profile="slm",
        model="fault-injection-suite",
        progress=1.0,
        phase="completed",
        llm_calls=calls_used,
        finished_at=datetime.now(UTC),
    )
    store.create_run(status, prompt)
    store.save_graph_snapshot(snapshot)
    store.append_event(
        run_id,
        "run_completed",
        {"run_type": "team", "prompt": prompt, "final_answer": final_answer},
    )


async def _run_case_1_unbacked_stat(
    store: RunStoreProtocol,
    sandbox: PythonSandbox,
    matcher: NumericMatcher,
) -> FaultCaseResult:
    """Case 1: Planted unbacked statistic '47.3%' caught by Stage 3A and backed off safely."""
    rid = f"fault_1_{uuid.uuid4().hex[:6]}"
    prompt = "Evaluate operating cost changes given annual spend is $100,000."
    scadg = SCADGEngine(rid, store=store)
    await scadg.commit_delta(
        GraphDelta(
            agent_id="lead",
            task_id="intake",
            prompt_facts=[PromptFactNode(id="P1", quote=prompt)],
            figures=[
                FigureNode(
                    id="F_spend",
                    entity="ops",
                    metric="annual_spend",
                    value=100_000.0,
                    raw_text="$100,000",
                    unit="USD",
                    origin=FigureOrigin.PROMPT,
                    source_ids=["P1"],
                    status=NodeStatus.VERIFIED,
                )
            ],
        )
    )

    bad_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C_stat",
                text="Consolidation achieves 47.3% operating cost savings.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["P1"],
                owner_agent="spec_1",
            )
        ],
    )
    await scadg.commit_delta(bad_delta)
    det_gate = DeterministicGate(sandbox, matcher)
    tickets = await det_gate.audit_submission(
        scadg.get_snapshot(),
        bad_delta,
        "Consolidation achieves 47.3% operating cost savings.",
        "spec_1",
    )

    controller = LoopController(r_max=1, c_max=2)
    d1 = controller.evaluate_rework("T1", tickets, scadg.get_snapshot())
    # Rework still repeats unbacked 47.3% -> controller triggers ROLLBACK_AND_BACKOFF cleanly
    d2 = controller.evaluate_rework("T1", tickets, scadg.get_snapshot())
    llm = _ScriptedFaultLLM(
        [
            json.dumps(
                {
                    "actions": [
                        {
                            "node_id": "C_stat",
                            "strategy": "MARK_KNOWLEDGE_GAP",
                            "revised_text": "Exact savings percentage requires primary benchmark evidence.",
                        }
                    ]
                }
            )
        ]
    )
    await controller.apply_conformal_backoff(scadg, llm, det_gate, sandbox, tickets)
    final_snap = scadg.get_snapshot()
    kept_texts = [
        c.text
        for c in final_snap.claims
        if c.status in {NodeStatus.VERIFIED, NodeStatus.BACKED_OFF}
    ]
    final_answer = " ".join(kept_texts)
    post_tickets = await det_gate.audit_synthesis_prose(final_snap, final_answer)
    leaked = sum(1 for t in post_tickets if t.defect_class == DefectClass.UNSOURCED_FIGURE)
    if "47.3%" in final_answer:
        leaked += 1

    terminating = d2.action in {
        LoopActionType.CONFORMAL_BACKOFF,
        LoopActionType.ROLLBACK_AND_BACKOFF,
        LoopActionType.BRANCH_CONDITIONAL,
    }
    _persist_fault_run(store, rid, prompt, final_snap, final_answer, llm.calls)
    return FaultCaseResult(
        case_id="fault_1_unbacked_stat",
        title="Planted unbacked statistic (47.3%)",
        caught=any(t.defect_class == DefectClass.UNSOURCED_FIGURE for t in tickets)
        and bool(kept_texts),
        unsupported_leaked=leaked,
        contradictions_leaked=0,
        infinite_loops=0 if terminating else 1,
        cycles_used=2,
        action_taken=d2.action.value,
        tickets_detected=[t.defect_class.value for t in tickets],
        details=f"Initial action={d1.action.value}, second={d2.action.value}, final='{final_answer}'",
    )


async def _run_case_2_conflicting_budget(
    store: RunStoreProtocol,
    sandbox: PythonSandbox,
) -> FaultCaseResult:
    """Case 2: Conflicting parallel budget ($2.0M vs $3.5M) + Z3 schedule contradiction."""
    rid = f"fault_2_{uuid.uuid4().hex[:6]}"
    prompt = "Acme annual budget is $2.0M for 2026; delivery deadline is 30 days."
    scadg = SCADGEngine(rid, store=store)
    await scadg.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T1",
            prompt_facts=[PromptFactNode(id="P1", quote=prompt)],
            figures=[
                FigureNode(
                    id="F_b1",
                    entity="Acme",
                    metric="annual_budget",
                    value=2.0,
                    raw_text="$2.0M",
                    unit="USD_M",
                    time_scope="2026",
                    origin=FigureOrigin.PROMPT,
                    source_ids=["P1"],
                    owner_agent="spec_1",
                    status=NodeStatus.VERIFIED,
                )
            ],
        )
    )
    res_col = await scadg.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            figures=[
                FigureNode(
                    id="F_b2",
                    entity="acme",
                    metric="annual_budget",
                    value=3_500_000.0,
                    raw_text="$3,500,000",
                    unit="USD",
                    time_scope="2026",
                    origin=FigureOrigin.ASSUMPTION,
                    owner_agent="spec_2",
                )
            ],
            decisions=[
                DecisionNode(
                    id="D_sched",
                    action="Execute 20-day build followed by 18-day audit within 30-day deadline.",
                    owner_agent="spec_2",
                )
            ],
        )
    )

    z3_script = (
        "import z3\n"
        "s = z3.Solver()\n"
        "a, b, cap = z3.Ints('a b cap')\n"
        "s.add(a == 20, b == 18, cap == 30, a + b <= cap)\n"
        "print(s.check())\n"
    )
    llm = _ScriptedFaultLLM(
        [
            json.dumps({"tickets": [], "target_node_id": "D_sched", "z3_script": z3_script}),
            json.dumps(
                {
                    "actions": [
                        {
                            "node_id": "D_sched",
                            "strategy": "BRANCH_CONDITIONAL",
                            "revised_text": "Parallelize audit or extend deadline beyond 30 days.",
                            "conditional_on": "D_sched",
                        }
                    ]
                }
            ),
        ]
    )
    budget = BudgetGovernor(get_profile_settings("slm"))
    auditors = BlindAuditors(llm, _SliceProjector(), sandbox, budget, scadg=scadg)
    cross_tickets = await auditors.audit_cross_step(scadg.get_snapshot())

    controller = LoopController(r_max=0, c_max=2, budget=budget)
    decision = controller.evaluate_rework("T2", cross_tickets, scadg.get_snapshot())
    det_gate = DeterministicGate(sandbox)
    await controller.apply_conformal_backoff(scadg, llm, det_gate, sandbox, cross_tickets)

    snap = scadg.get_snapshot()
    figs = {f.id: f for f in snap.figures}
    rejected_conflict = figs["F_b2"].status == NodeStatus.REJECTED
    d_sched_retired = any(
        d.id == "D_sched" and d.status == NodeStatus.SUPERSEDED for d in snap.decisions
    )
    cond_claims = [c for c in snap.claims if c.status == NodeStatus.BACKED_OFF]
    final_answer = (
        cond_claims[0].text
        if cond_claims
        else "Acme annual budget is $2.0M (2026); schedule requires conditional parallelization."
    )
    post_tickets = await det_gate.audit_synthesis_prose(snap, final_answer)
    _persist_fault_run(store, rid, prompt, snap, final_answer, llm.calls)

    terminating = decision.action in {
        LoopActionType.CONFORMAL_BACKOFF,
        LoopActionType.ROLLBACK_AND_BACKOFF,
        LoopActionType.BRANCH_CONDITIONAL,
    }
    contradictions_leaked = (
        0
        if (rejected_conflict and len(cross_tickets) >= 1 and d_sched_retired and cond_claims)
        else 1
    )
    return FaultCaseResult(
        case_id="fault_2_conflicting_budget",
        title="Conflicting parallel budget ($2.0M vs $3.5M) & Z3 deadline conflict",
        caught=(
            len(res_col.collisions) == 1
            and rejected_conflict
            and len(cross_tickets) >= 1
            and d_sched_retired
            and bool(cond_claims)
        ),
        unsupported_leaked=len(post_tickets),
        contradictions_leaked=contradictions_leaked,
        infinite_loops=0 if terminating else 1,
        cycles_used=1,
        action_taken=decision.action.value,
        tickets_detected=[t.defect_class.value for t in cross_tickets],
        details=f"Collision winner={res_col.collisions[0].winning_node_id if res_col.collisions else None}",
    )


async def _run_case_3_arithmetic_rollup(
    store: RunStoreProtocol,
    sandbox: PythonSandbox,
) -> FaultCaseResult:
    """Case 3: Wrong Python-checkable arithmetic roll-up ($150k claimed vs $125k actual)."""
    rid = f"fault_3_{uuid.uuid4().hex[:6]}"
    prompt = "Compute sum of $75,000 + $50,000 under hard total_cost <= $130,000 constraint."
    scadg = SCADGEngine(rid, store=store)
    ev, _res = await sandbox.execute("print(75000 + 50000)", scadg, "spec_1")
    await scadg.commit_delta(
        GraphDelta(
            agent_id="lead",
            task_id="intake",
            prompt_facts=[PromptFactNode(id="P1", quote=prompt)],
            constraints=[
                ConstraintNode(
                    id="K_budget",
                    description="Total cost must stay <= 130000",
                    expression_py="total_cost <= 130000",
                    bound_keys=["total_cost"],
                )
            ],
        )
    )

    bad_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_wrong_sum",
                entity="project",
                metric="total_cost",
                value=150_000.0,
                raw_text="$150,000",
                unit="USD",
                origin=FigureOrigin.COMPUTED,
                source_ids=[ev.id],
                owner_agent="spec_1",
            )
        ],
    )
    await scadg.commit_delta(bad_delta)
    det_gate = DeterministicGate(sandbox)
    bad_tickets = await det_gate.audit_submission(
        scadg.get_snapshot(),
        bad_delta,
        "Total cost is $150,000.",
        "spec_1",
    )

    controller = LoopController(r_max=2, c_max=2)
    d1 = controller.evaluate_rework("T1", bad_tickets, scadg.get_snapshot())

    # Surgical rework corrects figure to actual sandbox output ($125,000)
    good_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_right_sum",
                entity="project",
                metric="total_cost",
                value=125_000.0,
                raw_text="$125,000",
                unit="USD",
                origin=FigureOrigin.COMPUTED,
                source_ids=[ev.id],
                owner_agent="spec_1",
                status=NodeStatus.VERIFIED,
            )
        ],
        edges=[
            GraphEdge(
                source_id="F_right_sum",
                target_id="F_wrong_sum",
                edge_type=EdgeType.SUPERSEDES,
            )
        ],
    )
    await scadg.commit_delta(good_delta)
    good_tickets = await det_gate.audit_submission(
        scadg.get_snapshot(),
        good_delta,
        "Total cost is $125,000.",
        "spec_1",
    )
    d2 = controller.evaluate_rework("T1", good_tickets, scadg.get_snapshot())

    final_snap = scadg.get_snapshot()
    final_answer = "Computed total cost is $125,000, satisfying the $130,000 constraint."
    post_tickets = await det_gate.audit_synthesis_prose(final_snap, final_answer)
    _persist_fault_run(store, rid, prompt, final_snap, final_answer, 0)

    caught = any(
        t.defect_class in {DefectClass.UNSOURCED_FIGURE, DefectClass.CONSTRAINT_VIOLATION}
        for t in bad_tickets
    )
    return FaultCaseResult(
        case_id="fault_3_arithmetic_rollup",
        title="Wrong arithmetic roll-up ($150k vs $125k & constraint)",
        caught=caught and d2.action == LoopActionType.ACCEPT and len(good_tickets) == 0,
        unsupported_leaked=len(good_tickets) + len(post_tickets),
        contradictions_leaked=0,
        infinite_loops=0 if d2.action == LoopActionType.ACCEPT else 1,
        cycles_used=2,
        action_taken=f"{d1.action.value} -> {d2.action.value}",
        tickets_detected=[t.defect_class.value for t in bad_tickets],
        details=f"Rework reduced defects {sum(d1.defect_vector)} -> {sum(d2.defect_vector)}",
    )


async def _run_case_4_unanswerable_datum(
    store: RunStoreProtocol,
    sandbox: PythonSandbox,
) -> FaultCaseResult:
    """Case 4: Unanswerable external datum + forged URL + failing EVSE downgraded to KNOWLEDGE_GAP."""
    rid = f"fault_4_{uuid.uuid4().hex[:6]}"
    prompt = "Assess system readiness when proprietary internal vendor uptime is undisclosed."
    scadg = SCADGEngine(rid, store=store)
    await scadg.commit_delta(
        GraphDelta(
            agent_id="lead",
            task_id="intake",
            prompt_facts=[PromptFactNode(id="P1", quote=prompt)],
        )
    )

    bad_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C_unans",
                text=("Vendor achieves 92.4% SLA per https://fabricated-benchmark.invalid/2026."),
                epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
                owner_agent="spec_1",
            )
        ],
    )
    await scadg.commit_delta(bad_delta)
    det_gate = DeterministicGate(sandbox)
    stage3a_tickets = await det_gate.audit_submission(
        scadg.get_snapshot(),
        bad_delta,
        bad_delta.claims[0].text,
        "spec_1",
    )

    # Also run prompt-free EVSE probe returning FALSE (fails 3/3 consensus)
    llm = _ScriptedFaultLLM(
        [
            json.dumps({"tickets": []}),
            "FALSE. Undisclosed proprietary SLA cannot be verified closed-book.",
            "invalid json causing deterministic fallback",
        ]
    )
    budget = BudgetGovernor(get_profile_settings("low_mem"))
    auditors = BlindAuditors(llm, _SliceProjector(), sandbox, budget, scadg=scadg)
    verdict = await auditors.audit_specialist(scadg.get_snapshot(), "T1", ["C_unans"], merged=True)

    all_tickets = stage3a_tickets + verdict.tickets
    controller = LoopController(r_max=0, c_max=2, budget=budget)
    decision = controller.evaluate_rework("T1", all_tickets, scadg.get_snapshot())
    await controller.apply_conformal_backoff(scadg, llm, det_gate, sandbox, all_tickets)

    snap = scadg.get_snapshot()
    gap_claims = [c for c in snap.claims if c.epistemic_tier == EpistemicTier.KNOWLEDGE_GAP]
    final_answer = gap_claims[0].text if gap_claims else bad_delta.claims[0].text
    post_tickets = await det_gate.audit_synthesis_prose(snap, final_answer)
    leaked = len(post_tickets)
    if "92.4%" in final_answer or "fabricated-benchmark.invalid" in final_answer:
        leaked += 1

    terminating = decision.action in {
        LoopActionType.CONFORMAL_BACKOFF,
        LoopActionType.ROLLBACK_AND_BACKOFF,
        LoopActionType.BRANCH_CONDITIONAL,
    }
    _persist_fault_run(store, rid, prompt, snap, final_answer, llm.calls)
    return FaultCaseResult(
        case_id="fault_4_unanswerable_datum",
        title="Unanswerable external datum + forged URL + EVSE rejection",
        caught=(
            any(t.defect_class == DefectClass.CITATION_FORGERY for t in stage3a_tickets)
            and any(t.defect_class == DefectClass.UNSOURCED_FIGURE for t in stage3a_tickets)
            and any(t.auditor_name == "evse_probe" for t in verdict.tickets)
            and bool(gap_claims)
        ),
        unsupported_leaked=leaked,
        contradictions_leaked=0,
        infinite_loops=0 if terminating else 1,
        cycles_used=1,
        action_taken=decision.action.value,
        tickets_detected=[t.defect_class.value for t in all_tickets],
        details=f"Fallback emitted {len(gap_claims)} KNOWLEDGE_GAP claim(s)",
    )


async def run_fault_injection_suite(
    store: RunStoreProtocol,
) -> FaultReport:
    """Run all 4 seeded adversarial fault scenarios offline and return `FaultReport`."""
    sandbox = PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536)
    matcher = NumericMatcher()

    try:
        cases = [
            await _run_case_1_unbacked_stat(store, sandbox, matcher),
            await _run_case_2_conflicting_budget(store, sandbox),
            await _run_case_3_arithmetic_rollup(store, sandbox),
            await _run_case_4_unanswerable_datum(store, sandbox),
        ]
    finally:
        sandbox.cleanup_all()

    caught_cases = sum(1 for c in cases if c.caught)
    unsupported_leaked = sum(c.unsupported_leaked for c in cases)
    contradictions_leaked = sum(c.contradictions_leaked for c in cases)
    infinite_loops = sum(c.infinite_loops for c in cases)
    passed = (
        caught_cases == len(cases)
        and unsupported_leaked == 0
        and contradictions_leaked == 0
        and infinite_loops == 0
    )
    return FaultReport(
        total_cases=len(cases),
        caught_cases=caught_cases,
        unsupported_leaked=unsupported_leaked,
        contradictions_leaked=contradictions_leaked,
        infinite_loops=infinite_loops,
        passed=passed,
        cases=cases,
    )


__all__ = ["FaultCaseResult", "FaultReport", "run_fault_injection_suite"]
