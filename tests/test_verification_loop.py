"""Tests for Task 8: Blind MARCH auditors, prompt-free EVSE, Z3 contradiction check, monotonic loop control, and budget governor."""

from __future__ import annotations

import json
import sys

import pytest

from chain_of_command.agents.auditors import BlindAuditors
from chain_of_command.agents.det_gate import DeterministicGate
from chain_of_command.config import get_profile_settings
from chain_of_command.contracts import (
    BlindAuditorsProtocol,
    BudgetGovernorProtocol,
    LoopControllerProtocol,
    PromptProjectorProtocol,
)
from chain_of_command.graph.models import (
    ClaimNode,
    DecisionNode,
    DefectClass,
    EpistemicTier,
    FigureNode,
    FigureOrigin,
    GraphSnapshot,
    LoopActionType,
    NodeStatus,
    PromptFactNode,
    RejectionTicket,
    TaskNode,
)
from chain_of_command.scheduler.budget import BudgetGovernor
from chain_of_command.scheduler.loop_control import LoopController
from chain_of_command.tools.sandbox import PythonSandbox
from tests.fakes import FakeLLMClient, FakeSandbox, FakeSCADG


class _StubProjector:
    """Minimal PromptProjectorProtocol implementation for Lane 2 unit testing."""

    def build_static_prefix(
        self,
        user_prompt: str,
        prompt_facts: list[PromptFactNode],
        invariants: list[str],
    ) -> str:
        return f"[STATIC PREFIX B]\n{user_prompt}"

    def compile_worker_brief(
        self,
        snapshot: GraphSnapshot,
        task: TaskNode,
        suffix_budget_tokens: int,
    ) -> str:
        return f"Task {task.task_id}: {task.objective}"

    def compile_audit_slice(
        self,
        snapshot: GraphSnapshot,
        target_node_ids: list[str],
    ) -> str:
        ids = set(target_node_ids)
        lines: list[str] = ["AUDIT SLICE"]
        for pf in snapshot.prompt_facts:
            lines.append(f"PROMPT_FACT {pf.id}: {pf.quote}")
        for claim in snapshot.claims:
            if claim.id in ids:
                # Deliberately include owner_agent once to verify defense-in-depth scrubbing
                lines.append(
                    f"CLAIM {claim.id} ({claim.owner_agent}) [{claim.epistemic_tier.value}]: {claim.text}"
                )
        for fig in snapshot.figures:
            if fig.id in ids:
                lines.append(f"FIGURE {fig.id}: {fig.entity}.{fig.metric}={fig.raw_text}")
        return "\n".join(lines)

    def compile_synthesis_outline(self, snapshot: GraphSnapshot) -> str:
        return "OUTLINE"


def test_task8_classes_satisfy_frozen_protocols() -> None:
    budget = BudgetGovernor(get_profile_settings("slm"))
    projector = _StubProjector()
    auditors = BlindAuditors(FakeLLMClient(), projector, FakeSandbox(), budget)
    controller = LoopController()

    assert isinstance(projector, PromptProjectorProtocol)
    assert isinstance(budget, BudgetGovernorProtocol)
    assert isinstance(auditors, BlindAuditorsProtocol)
    assert isinstance(controller, LoopControllerProtocol)


def test_validate_rejection_contract_drops_vague_and_style_only_tickets() -> None:
    controller = LoopController()

    # Valid falsification-proof ticket passes
    valid = RejectionTicket(
        ticket_id="t1",
        target_node_id="C1",
        defect_class=DefectClass.UNSOURCED_FIGURE,
        auditor_name="source_numeric_auditor",
        concrete_evidence="Figure 42% in C1 is absent from cited @E1.",
        required_fix="Compute or remove 42%.",
    )
    assert controller.validate_rejection_contract(valid) is True

    # Missing target_node_id dropped
    missing_target = RejectionTicket(
        ticket_id="t2",
        target_node_id="   ",
        defect_class=DefectClass.UNSUPPORTED_CLAIM,
        auditor_name="source_numeric_auditor",
        concrete_evidence="Claim lacks evidence link.",
        required_fix="Add @E1.",
    )
    assert controller.validate_rejection_contract(missing_target) is False

    # Missing concrete_evidence dropped
    missing_ev = RejectionTicket(
        ticket_id="t3",
        target_node_id="C1",
        defect_class=DefectClass.UNSUPPORTED_CLAIM,
        auditor_name="source_numeric_auditor",
        concrete_evidence="",
        required_fix="Fix it.",
    )
    assert controller.validate_rejection_contract(missing_ev) is False

    # Pure style/tone nitpick dropped (prevents DEFECTBED false alarms)
    style_only = RejectionTicket(
        ticket_id="t4",
        target_node_id="C1",
        defect_class=DefectClass.UNSUPPORTED_CLAIM,
        auditor_name="epistemic_falsifier",
        concrete_evidence="The tone and phrasing could be clearer and less verbose.",
        required_fix="Polish wording for better flow.",
    )
    assert controller.validate_rejection_contract(style_only) is False


@pytest.mark.asyncio
async def test_audit_specialist_blind_slice_and_merged_vs_parallel_modes() -> None:
    snapshot = GraphSnapshot(
        run_id="run_aud",
        prompt_facts=[PromptFactNode(id="P1", quote="System SLA requires 99.9% uptime.")],
        claims=[
            ClaimNode(
                id="C1",
                text="System SLA requires 99.9% uptime.",
                epistemic_tier=EpistemicTier.PROMPT_FACT,
                supported_by=["P1"],
                owner_agent="spec_1",
            )
        ],
    )
    projector = _StubProjector()

    # 1. Merged LOW_MEM mode -> exactly 1 LLM call, worker identity scrubbed
    llm_merged = FakeLLMClient([json.dumps({"tickets": []})])
    budget_low = BudgetGovernor(get_profile_settings("low_mem"))
    aud_low = BlindAuditors(llm_merged, projector, FakeSandbox(), budget_low)
    verdict_low = await aud_low.audit_specialist(snapshot, "T1", ["C1"], merged=True)

    assert verdict_low.passed is True
    assert verdict_low.auditor_calls_used == 1
    assert len(llm_merged.calls) == 1
    sent_content = llm_merged.calls[0]["messages"][1]["content"]
    assert "spec_1" not in sent_content
    assert "[REDACTED_OWNER]" in sent_content

    # 2. Non-merged SLM/STANDARD mode -> 3 concurrent orthogonal auditors
    llm_full = FakeLLMClient(
        [
            json.dumps({"tickets": []}),
            json.dumps({"tickets": []}),
            json.dumps({"tickets": []}),
        ]
    )
    budget_slm = BudgetGovernor(get_profile_settings("slm"))
    aud_slm = BlindAuditors(llm_full, projector, FakeSandbox(), budget_slm)
    verdict_slm = await aud_slm.audit_specialist(snapshot, "T1", ["C1"], merged=False)

    assert verdict_slm.passed is True
    assert verdict_slm.auditor_calls_used == 3
    assert len(llm_full.calls) == 3
    for call in llm_full.calls:
        assert "spec_1" not in call["messages"][1]["content"]


@pytest.mark.asyncio
async def test_evse_probe_prompt_free_promotion_and_rejection() -> None:
    claim_good = ClaimNode(
        id="C_p1",
        text="Adding redundant power supplies reduces single-point power failure risk.",
        epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
        owner_agent="spec_1",
        centrality=0.9,
    )
    claim_iffy = ClaimNode(
        id="C_p2",
        text="All proprietary databases guarantee zero packet loss under network partitions.",
        epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
        owner_agent="spec_1",
        centrality=0.8,
    )
    snapshot = GraphSnapshot(
        run_id="run_evse",
        prompt_facts=[PromptFactNode(id="P1", quote="SECRET_USER_PROMPT_TOKEN_XYZ")],
        claims=[claim_good, claim_iffy],
    )
    projector = _StubProjector()

    # 3/3 consistent -> promoted; 2/3 conflicting -> rejected with UNSUPPORTED_CLAIM
    llm = FakeLLMClient(
        [
            json.dumps({"tickets": []}),  # merged audit call
            # 3 samples for C_p1 (all TRUE)
            "TRUE. Redundant power paths remove single-point power failures.",
            "TRUE. Established engineering principle.",
            "TRUE. Standard fault-tolerance practice.",
            # 3 samples for C_p2 (2 TRUE, 1 FALSE -> fails 3/3 consensus)
            "TRUE. Often claimed.",
            "FALSE. Network partitions can still drop packets per CAP theorem.",
            "TRUE. Under ideal conditions.",
        ]
    )
    budget = BudgetGovernor(get_profile_settings("low_mem"))
    auditors = BlindAuditors(llm, projector, FakeSandbox(), budget)
    verdict = await auditors.audit_specialist(snapshot, "T1", ["C_p1", "C_p2"], merged=True)

    assert verdict.promoted_node_ids == ["C_p1"]
    evse_tickets = [t for t in verdict.tickets if t.auditor_name == "evse_probe"]
    assert len(evse_tickets) == 1
    assert evse_tickets[0].target_node_id == "C_p2"
    assert evse_tickets[0].defect_class == DefectClass.UNSUPPORTED_CLAIM

    # Verify EVSE purity & short-circuiting:
    # C_p1 took 3 calls (TRUE, TRUE, TRUE); C_p2 short-circuited on call #2 (TRUE, FALSE) -> 5 calls!
    evse_calls = llm.calls[1:]
    assert len(evse_calls) == 5
    assert verdict.auditor_calls_used == 6
    for call in evse_calls:
        assert call["thinking_mode"] == "off"
        assert call["max_tokens"] == 128
        full_prompt = " ".join(m["content"] for m in call["messages"])
        assert "SECRET_USER_PROMPT_TOKEN_XYZ" not in full_prompt
        assert "[STATIC PREFIX B]" not in full_prompt


@pytest.mark.asyncio
async def test_contradiction_auditor_executes_real_z3_script_catching_unsat() -> None:
    snapshot = GraphSnapshot(
        run_id="run_z3",
        figures=[
            FigureNode(
                id="F_t1",
                entity="schedule",
                metric="phase_a_days",
                value=20.0,
                raw_text="20 days",
                unit="days",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
            FigureNode(
                id="F_t2",
                entity="schedule",
                metric="phase_b_days",
                value=18.0,
                raw_text="18 days",
                unit="days",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
        ],
        decisions=[
            DecisionNode(
                id="D1",
                action="Run Phase A (20 days) followed sequentially by Phase B (18 days) within a 30-day hard deadline.",
                owner_agent="spec_2",
            )
        ],
    )
    z3_script = (
        "import z3\n"
        "s = z3.Solver()\n"
        "a, b, deadline = z3.Ints('a b deadline')\n"
        "s.add(a == 20, b == 18, deadline == 30, a + b <= deadline)\n"
        "print(s.check())\n"
    )
    llm = FakeLLMClient(
        [
            json.dumps(
                {
                    "tickets": [],
                    "target_node_id": "D1",
                    "z3_script": z3_script,
                }
            )
        ]
    )
    scadg = FakeSCADG("run_z3")
    sbx = PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536)
    budget = BudgetGovernor(get_profile_settings("slm"))
    auditors = BlindAuditors(llm, _StubProjector(), sbx, budget, scadg=scadg)

    tickets = await auditors.audit_cross_step(snapshot)
    assert len(tickets) == 1
    assert tickets[0].defect_class == DefectClass.CONTRADICTION
    assert tickets[0].target_node_id == "D1"
    assert "unsat" in tickets[0].concrete_evidence.lower()
    # Host still must never import z3
    assert "z3" not in sys.modules


@pytest.mark.asyncio
async def test_monotonic_latching_rollback_and_bounded_conformal_backoff() -> None:
    controller = LoopController(r_max=2, c_max=2)

    # Cascade budget cap
    assert controller.can_cascade() is True
    assert controller.record_cascade_wave() is True
    assert controller.record_cascade_wave() is True
    assert controller.can_cascade() is False
    assert controller.record_cascade_wave() is False

    # Cycle 1: C_clean passes cleanly, C_bad1 and C_bad2 fail -> REWORK
    snap_v1 = GraphSnapshot(
        run_id="run_loop",
        version=1,
        claims=[
            ClaimNode(
                id="C_clean",
                text="Baseline budget is verified.",
                epistemic_tier=EpistemicTier.PROMPT_FACT,
                supported_by=["P1"],
                owner_agent="spec_1",
            ),
            ClaimNode(
                id="C_bad1",
                text="Latency drops by 47%.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["P1"],
                owner_agent="spec_1",
            ),
            ClaimNode(
                id="C_bad2",
                text="Throughput doubles by 91%.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["P1"],
                owner_agent="spec_1",
            ),
        ],
    )
    t_bad1 = RejectionTicket(
        ticket_id="t1",
        target_node_id="C_bad1",
        defect_class=DefectClass.UNSOURCED_FIGURE,
        auditor_name="det_gate",
        concrete_evidence="Figure 47% has no registered source FIGURE.",
        required_fix="Compute or remove 47%.",
    )
    t_bad2 = RejectionTicket(
        ticket_id="t2",
        target_node_id="C_bad2",
        defect_class=DefectClass.UNSOURCED_FIGURE,
        auditor_name="det_gate",
        concrete_evidence="Figure 91% has no registered source FIGURE.",
        required_fix="Compute or remove 91%.",
    )
    d1 = controller.evaluate_rework("T1", [t_bad1, t_bad2], snap_v1)
    assert d1.action == LoopActionType.REWORK
    assert d1.defect_vector == (2, 0, 0)

    # Cycle 2: fixes C_bad2 (so sum drops 2 -> 1), BUT regresses previously cleared C_clean -> ROLLBACK_AND_BACKOFF!
    snap_v2 = snap_v1.model_copy(update={"version": 2})
    t_regressed = RejectionTicket(
        ticket_id="t3",
        target_node_id="C_clean",
        defect_class=DefectClass.UNSUPPORTED_CLAIM,
        auditor_name="det_gate",
        concrete_evidence="C_clean lost its supported_by link to @P1.",
        required_fix="Restore @P1 citation.",
    )
    d2 = controller.evaluate_rework("T1", [t_regressed], snap_v2)
    assert d2.action == LoopActionType.ROLLBACK_AND_BACKOFF
    assert d2.rollback_version == 1

    # Bounded Conformal Back-Off: LLM micro-call STILL hallucinates "88.5%", fails real Stage 3A,
    # triggering pure-deterministic safety net with AT MOST 1 LLM call total!
    scadg = FakeSCADG("run_loop")
    scadg._snapshot = snap_v1.model_copy(deep=True)
    bad_llm = FakeLLMClient(
        [
            json.dumps(
                {
                    "actions": [
                        {
                            "node_id": "C_bad1",
                            "strategy": "STRIP_PRECISION",
                            "revised_text": "Latency still improves by 88.5% without evidence.",
                        }
                    ]
                }
            )
        ]
    )
    det_gate = DeterministicGate(FakeSandbox())
    backed_off_ids = await controller.apply_conformal_backoff(
        scadg, bad_llm, det_gate, FakeSandbox(), [t_bad1]
    )
    assert backed_off_ids == ["C_bad1"]
    assert len(bad_llm.calls) == 1
    assert bad_llm.calls[0]["thinking_mode"] == "off"

    # Deterministic fallback committed a clean KNOWLEDGE_GAP node with zero unbacked figures!
    final_snap = scadg.get_snapshot()
    gap_claims = [c for c in final_snap.claims if c.id == "C_bad1_gap"]
    assert len(gap_claims) == 1
    assert gap_claims[0].epistemic_tier == EpistemicTier.KNOWLEDGE_GAP
    assert gap_claims[0].status == NodeStatus.BACKED_OFF
    assert "47%" not in gap_claims[0].text
    assert "88.5%" not in gap_claims[0].text


def test_budget_governor_degraded_mode_at_80_percent_and_exhaustion() -> None:
    now = [0.0]
    profile = get_profile_settings(
        "slm"
    )  # max_llm_calls=80, time_budget_sec=300, enable_voting=True, evse_top_k=8
    gov = BudgetGovernor(profile, clock=lambda: now[0])

    assert gov.is_degraded_mode() is False
    assert gov.allow_voting() is True
    assert gov.allow_evse() is True
    assert gov.exhausted() is False

    # 63 calls (< 80% of 80 = 64) -> still healthy
    for _ in range(63):
        gov.record_call(100, 50)
    assert gov.is_degraded_mode() is False
    assert gov.allow_voting() is True

    # 64th call hits 80% -> flips degraded mode, disables optional voting & EVSE
    gov.record_call(100, 50)
    assert gov.is_degraded_mode() is True
    assert gov.allow_voting() is False
    assert gov.allow_evse() is False
    assert gov.exhausted() is False

    # Time-based 80% check on fresh governor
    now_t = [0.0]
    gov_time = BudgetGovernor(profile, clock=lambda: now_t[0])
    now_t[0] = 240.0  # 80% of 300s
    assert gov_time.is_degraded_mode() is True
    assert gov_time.has_time_remaining() is True
    now_t[0] = 301.0
    assert gov_time.has_time_remaining() is False
    assert gov_time.exhausted() is True


@pytest.mark.asyncio
async def test_direct_evse_probe_branch_conditional_and_assumption_backoff() -> None:
    # 1. Direct run_evse_probe call
    claim = ClaimNode(
        id="C_direct",
        text="TCP uses a three-way handshake to establish connections.",
        epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
        owner_agent="spec_1",
    )
    llm_ok = FakeLLMClient(["TRUE.", "TRUE. Established protocol.", "YES."])
    budget = BudgetGovernor(get_profile_settings("standard"))
    auditors = BlindAuditors(llm_ok, _StubProjector(), FakeSandbox(), budget)
    assert await auditors.run_evse_probe(claim) is True
    assert len(llm_ok.calls) == 3

    # 2. Unresolved equal-tier contradiction at r_max -> BRANCH_CONDITIONAL
    controller = LoopController(r_max=1, c_max=2)
    snap = GraphSnapshot(run_id="run_branch", version=1)
    c_t1 = RejectionTicket(
        ticket_id="c1",
        target_node_id="D1",
        defect_class=DefectClass.CONTRADICTION,
        auditor_name="contradiction_auditor",
        concrete_evidence="D1 and D2 propose mutually exclusive rollout timings.",
        required_fix="Reconcile rollout order or branch conditionally.",
    )
    c_t2 = RejectionTicket(
        ticket_id="c2",
        target_node_id="D2",
        defect_class=DefectClass.CONTRADICTION,
        auditor_name="contradiction_auditor",
        concrete_evidence="D2 conflicts with D1 budget allocation.",
        required_fix="Reconcile allocation or branch conditionally.",
    )
    first = controller.evaluate_rework("T_branch", [c_t1, c_t2], snap)
    assert first.action == LoopActionType.REWORK
    second = controller.evaluate_rework("T_branch", [c_t1], snap.model_copy(update={"version": 2}))
    assert second.action == LoopActionType.BRANCH_CONDITIONAL

    # 3. 1-shot LLM Conformal Back-Off succeeding with PROMOTE_ASSUMPTION_WITH_THRESHOLD + sandbox
    scadg = FakeSCADG("run_assume")
    llm_assume = FakeLLMClient(
        [
            json.dumps(
                {
                    "actions": [
                        {
                            "node_id": "C_est",
                            "strategy": "PROMOTE_ASSUMPTION_WITH_THRESHOLD",
                            "revised_text": "Assuming peak load stays near 500 req/s.",
                            "parameter_name": "peak_rps",
                            "assumed_value_or_range": "500 req/s",
                            "sensitivity_threshold": "flips above 800 req/s",
                            "python_check": "print('threshold > 800 req/s')",
                        }
                    ]
                }
            )
        ]
    )
    ticket_est = RejectionTicket(
        ticket_id="te1",
        target_node_id="C_est",
        defect_class=DefectClass.UNSOURCED_FIGURE,
        auditor_name="det_gate",
        concrete_evidence="Unsourced figure 500 req/s in C_est.",
        required_fix="Promote to EXPLICIT_ASSUMPTION with sensitivity threshold.",
    )
    backed = await controller.apply_conformal_backoff(
        scadg,
        llm_assume,
        DeterministicGate(FakeSandbox()),
        PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536),
        [ticket_est],
    )
    assert backed == ["C_est"]
    assert len(llm_assume.calls) == 1
    assert any(
        a.id == "A_backoff_C_est" and "800 req/s" in a.sensitivity_threshold
        for a in scadg.get_snapshot().assumptions
    )


@pytest.mark.asyncio
async def test_broken_auditor_z3_script_does_not_emit_false_contradiction_and_stale_excluded() -> (
    None
):
    """PR #6 Must-Fix #3, #4 & Should-Fix #1: broken Z3 script ignored, STALE omitted, EVSE budget check."""
    snapshot = GraphSnapshot(
        run_id="run_broken_z3",
        figures=[
            FigureNode(
                id="F_stale_x",
                entity="plan",
                metric="stale_days",
                value=99.0,
                raw_text="99 days",
                unit="days",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                status=NodeStatus.STALE,
            ),
            FigureNode(
                id="F_live_x",
                entity="plan",
                metric="live_days",
                value=10.0,
                raw_text="10 days",
                unit="days",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                status=NodeStatus.VERIFIED,
            ),
        ],
    )
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)

    # 1. SyntaxError / NameError in auditor script must NOT emit a false CONTRADICTION ticket
    llm_syntax = FakeLLMClient(
        [
            json.dumps(
                {
                    "tickets": [],
                    "target_node_id": "F_live_x",
                    "z3_script": "def broken(:\n    pass",
                }
            ),
            json.dumps(
                {
                    "tickets": [],
                    "target_node_id": "F_live_x",
                    "z3_script": "print(undefined_variable_xyz)",
                }
            ),
            json.dumps(
                {
                    "tickets": [],
                    "target_node_id": "F_live_x",
                    "z3_script": "assert 10 + 20 <= 25, 'schedule overflow'",
                }
            ),
        ]
    )
    budget = BudgetGovernor(get_profile_settings("slm"))
    auditors = BlindAuditors(llm_syntax, _StubProjector(), sbx, budget)

    assert await auditors.audit_cross_step(snapshot) == []
    # Verify STALE figure was omitted from cross-step audit slice while VERIFIED figure stayed
    slice_sent = llm_syntax.calls[0]["messages"][1]["content"]
    assert "F_stale_x" not in slice_sent
    assert "F_live_x" in slice_sent

    assert await auditors.audit_cross_step(snapshot) == []

    # Explicit AssertionError IS a genuine formal check failure -> emits CONTRADICTION
    assertion_tickets = await auditors.audit_cross_step(snapshot)
    assert len(assertion_tickets) == 1
    assert assertion_tickets[0].defect_class == DefectClass.CONTRADICTION
    assert "schedule overflow" in assertion_tickets[0].concrete_evidence

    # 2. EVSE short-circuits on sample #1 FALSE (1 call) and respects exhausted budget (0 calls)
    claim = ClaimNode(
        id="C_sc",
        text="Unverified claim.",
        epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
        owner_agent="spec_1",
    )
    llm_sc = FakeLLMClient(["FALSE. Not established.", "TRUE.", "TRUE."])
    budget_sc = BudgetGovernor(get_profile_settings("low_mem"))
    aud_sc = BlindAuditors(llm_sc, _StubProjector(), FakeSandbox(), budget_sc)
    assert await aud_sc.run_evse_probe(claim) is False
    assert len(llm_sc.calls) == 1

    # Exhausted budget prevents any EVSE LLM calls
    while not budget_sc.exhausted():
        budget_sc.record_call(10, 10)
    calls_before = len(llm_sc.calls)
    assert await aud_sc.run_evse_probe(claim) is False
    assert len(llm_sc.calls) == calls_before


@pytest.mark.asyncio
async def test_audit_hardening_evse_negation_z3_verdicts_loop_stale_reset_and_backoff_budget() -> (
    None
):
    # #7: EVSE must NOT promote negated prose replies like "This statement is not true."
    for negated in (
        "This statement is not true.",
        "This claim is not verified.",
        "Cannot be supported from established facts.",
    ):
        assert BlindAuditors._is_affirmative_sample(negated) is False

    # #8: Z3 stdout "no contradiction found" / "not unsat" must NOT emit a false CONTRADICTION,
    # and missing target_node_id must NOT emit a fake "cross_step" placeholder when a node exists.
    snap_z3 = GraphSnapshot(
        run_id="run_z3_guard",
        decisions=[DecisionNode(id="D_real", action="Deploy in Q2", owner_agent="finance_lead")],
    )
    llm_z3 = FakeLLMClient(
        [
            json.dumps(
                {
                    "tickets": [],
                    "target_node_id": "",
                    "z3_script": "print('no contradiction found; not unsat')",
                }
            ),
            json.dumps(
                {
                    "tickets": [],
                    "target_node_id": "",
                    "z3_script": "print('unsat')",
                }
            ),
        ]
    )
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    budget = BudgetGovernor(get_profile_settings("slm"))
    auditors = BlindAuditors(llm_z3, _StubProjector(), sbx, budget)

    assert await auditors.audit_cross_step(snap_z3) == []
    real_unsat_tickets = await auditors.audit_cross_step(snap_z3)
    assert len(real_unsat_tickets) == 1
    assert real_unsat_tickets[0].target_node_id == "D_real"

    # #10: LoopController must allow rework on an ATMS STALE re-run after prior ACCEPT,
    # and ignore global ConstraintNode / other-task nodes when checking regressions.
    lc = LoopController(r_max=2, c_max=2, budget=budget)
    snap_ok = GraphSnapshot(
        run_id="run_stale_lc",
        version=1,
        claims=[
            ClaimNode(
                id="C_t1",
                text="Initial valid claim.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["P1"],
                owner_agent="spec_1",
            )
        ],
    )
    assert lc.evaluate_rework("T1", [], snap_ok).action == LoopActionType.ACCEPT
    t_fresh = RejectionTicket(
        ticket_id="tf1",
        target_node_id="C_t1_new",
        defect_class=DefectClass.UNSOURCED_FIGURE,
        auditor_name="det_gate",
        concrete_evidence="Figure 99% in C_t1_new lacks source.",
        required_fix="Cite verified source.",
    )
    d_rerun = lc.evaluate_rework("T1", [t_fresh], snap_ok.model_copy(update={"version": 2}))
    assert d_rerun.action == LoopActionType.REWORK

    # #16: Conformal Back-Off rejects incomplete assumption promotion without placeholder strings
    # ("unspecified" / "requires verification") and records LLM call in BudgetGovernor.
    scadg = FakeSCADG("run_backoff_strict")
    scadg._snapshot = snap_ok.model_copy(deep=True)
    llm_incomplete = FakeLLMClient(
        [
            json.dumps(
                {
                    "actions": [
                        {
                            "node_id": "C_t1",
                            "strategy": "PROMOTE_ASSUMPTION_WITH_THRESHOLD",
                            "revised_text": "Assuming demand stays stable.",
                            "parameter_name": "demand",
                            "assumed_value_or_range": "",
                            "sensitivity_threshold": "",
                        }
                    ]
                }
            )
        ]
    )
    calls_before = budget.calls_used
    t_inc = RejectionTicket(
        ticket_id="ti1",
        target_node_id="C_t1",
        defect_class=DefectClass.UNSUPPORTED_CLAIM,
        auditor_name="det_gate",
        concrete_evidence="Claim C_t1 lacks primary evidence.",
        required_fix="Promote with threshold or mark knowledge gap.",
    )
    await lc.apply_conformal_backoff(
        scadg, llm_incomplete, DeterministicGate(FakeSandbox()), FakeSandbox(), [t_inc]
    )
    assert budget.calls_used == calls_before + 1
    # Must NOT have committed placeholder assumption strings; fell back cleanly to KNOWLEDGE_GAP
    assert not any(
        a.assumed_value_or_range == "unspecified" for a in scadg.get_snapshot().assumptions
    )
    assert any(c.id == "C_t1_gap" for c in scadg.get_snapshot().claims)


@pytest.mark.asyncio
async def test_auditors_markdown_evse_unsat_lines_and_loop_control_hardening() -> None:
    from chain_of_command.agents.auditors import _stdout_proves_unsat

    # Markdown/quoted EVSE verdict tokens parse cleanly
    assert BlindAuditors._is_affirmative_sample("**TRUE**: No single point of failure.") is True
    assert BlindAuditors._is_affirmative_sample("`YES` - verified principle.") is True
    assert BlindAuditors._is_affirmative_sample('("TRUE") confirmed.') is True
    assert BlindAuditors._is_affirmative_sample("[FALSE]: True only in ideal networks.") is False

    # Standalone \bunsat\b on any non-negated line matches; trailing negations excluded
    assert _stdout_proves_unsat("Result: unsat") is True
    assert _stdout_proves_unsat("step 1: sat\nstep 2 -> unsat") is True
    for benign in (
        "contradiction: none",
        "contradiction = False",
        "contradiction: no",
        "contradiction: 0",
        "contradiction: absent",
        "unsat: false",
    ):
        assert _stdout_proves_unsat(benign) is False

    # Dead best_snapshot removed; domain "flow" tickets kept while "prose flow" nitpicks dropped
    budget = BudgetGovernor(get_profile_settings("low_mem"))
    lc = LoopController(r_max=1, c_max=1, budget=budget)
    assert not hasattr(lc, "get_best_snapshot")

    domain_flow = RejectionTicket(
        ticket_id="tf_dom",
        target_node_id="C1",
        defect_class=DefectClass.UNSUPPORTED_CLAIM,
        auditor_name="source_numeric_auditor",
        concrete_evidence="Cash flow projection assumes unstated revenue growth.",
        required_fix="Ground cash flow premise in evidence.",
    )
    prose_flow = RejectionTicket(
        ticket_id="tf_prose",
        target_node_id="C1",
        defect_class=DefectClass.UNSUPPORTED_CLAIM,
        auditor_name="epistemic_falsifier",
        concrete_evidence="The prose flow feels slightly clunky here.",
        required_fix="Improve writing flow.",
    )
    assert lc.validate_rejection_contract(domain_flow) is True
    assert lc.validate_rejection_contract(prose_flow) is False

    # py_check runs against _TransientSCADG so failed backoff does not pollute real scadg
    scadg_fail = FakeSCADG("run_transient_py")
    llm_bad_py = FakeLLMClient(
        [
            json.dumps(
                {
                    "actions": [
                        {
                            "node_id": "C1",
                            "strategy": "PROMOTE_ASSUMPTION_WITH_THRESHOLD",
                            "revised_text": "See https://forged.example.invalid/spec for assumption.",
                            "parameter_name": "p",
                            "assumed_value_or_range": "10-20",
                            "sensitivity_threshold": "15",
                            "python_check": "print('threshold > 15')",
                        }
                    ]
                }
            )
        ]
    )
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    await lc.apply_conformal_backoff(
        scadg_fail, llm_bad_py, DeterministicGate(FakeSandbox()), sbx, [domain_flow]
    )
    assert scadg_fail.get_snapshot().evidence == []
    assert any(c.id == "C1_gap" for c in scadg_fail.get_snapshot().claims)

    # Exhausted budget skips LLM micro-call in apply_conformal_backoff
    while not budget.exhausted():
        budget.record_call(10, 10)
    scadg_ex = FakeSCADG("run_exhausted_backoff")
    llm_never = FakeLLMClient([json.dumps({"actions": []})])
    await lc.apply_conformal_backoff(
        scadg_ex, llm_never, DeterministicGate(FakeSandbox()), FakeSandbox(), [domain_flow]
    )
    assert llm_never.calls == []
    assert any(c.id == "C1_gap" for c in scadg_ex.get_snapshot().claims)


@pytest.mark.asyncio
async def test_loop_control_stale_exclusion_and_backoff_guards() -> None:
    """_task_output_node_ids excludes INACTIVE nodes, while backoff protects globals and validates actions."""
    from chain_of_command.graph.models import ConstraintNode, EdgeType, GraphDelta
    from chain_of_command.graph.scadg import SCADGEngine

    lc = LoopController(r_max=2, c_max=1)
    snap_atms = GraphSnapshot(
        run_id="run_stale_guard",
        version=1,
        tasks=[
            TaskNode(
                task_id="T_r",
                title="Rerun",
                objective="Re-verify",
                meta_skill="constraint_verifier",
                assigned_agent="spec_1",
            )
        ],
        claims=[
            ClaimNode(
                id="C_old_stale",
                text="Prior wave claim.",
                epistemic_tier=EpistemicTier.DERIVED,
                owner_agent="spec_1",
                status=NodeStatus.STALE,
            ),
            ClaimNode(
                id="C_bad",
                text="Bad claim.",
                epistemic_tier=EpistemicTier.DERIVED,
                owner_agent="spec_1",
                status=NodeStatus.PROPOSED,
            ),
        ],
    )
    d_rework = lc.evaluate_rework(
        "T_r",
        [
            RejectionTicket(
                ticket_id="tk1",
                target_node_id="C_bad",
                defect_class=DefectClass.UNSUPPORTED_CLAIM,
                auditor_name="det_gate",
                concrete_evidence="C_bad lacks support.",
                required_fix="Cite source.",
            )
        ],
        snap_atms,
    )
    assert d_rework.action == LoopActionType.REWORK
    # Prior-wave STALE node was never latched into cleared_nodes, so a follow-up ticket on C_old_stale must not spuriously rollback.
    d_second = lc.evaluate_rework(
        "T_r",
        [
            RejectionTicket(
                ticket_id="tk2",
                target_node_id="C_old_stale",
                defect_class=DefectClass.UNSUPPORTED_CLAIM,
                auditor_name="det_gate",
                concrete_evidence="Stale ref.",
                required_fix="Refresh ref.",
            )
        ],
        snap_atms,
    )
    assert d_second.action in {LoopActionType.REWORK, LoopActionType.ROLLBACK_AND_BACKOFF}
    assert "Regression detected on previously cleared node" not in d_second.reason

    # Backoff must protect ConstraintNode K1 from SUPERSEDES, drop task_id when real targets exist,
    # and reject unknown LLM node_ids or BRANCH_CONDITIONAL on non-CONTRADICTION tickets.
    scadg = SCADGEngine("run_backoff_guards")
    await scadg.sync_tasks(
        [
            TaskNode(
                task_id="T_g",
                title="Guard test",
                objective="Test backoff",
                meta_skill="constraint_verifier",
                assigned_agent="spec_1",
            )
        ]
    )
    await scadg.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T_g",
            constraints=[
                ConstraintNode(id="K1", description="Global rule", expression_py="1 <= 2")
            ],
            claims=[
                ClaimNode(
                    id="C_uns",
                    text="Unsupported 44%.",
                    epistemic_tier=EpistemicTier.DERIVED,
                    owner_agent="spec_1",
                )
            ],
        )
    )
    llm_tricky = FakeLLMClient(
        [
            json.dumps(
                {
                    "actions": [
                        {
                            "node_id": "BOGUS_HALLUCINATED_ID",
                            "strategy": "STRIP_PRECISION",
                            "revised_text": "Should never commit.",
                        },
                        {
                            "node_id": "C_uns",
                            "strategy": "BRANCH_CONDITIONAL",
                            "revised_text": "Sneak around verification without contradiction.",
                        },
                    ]
                }
            )
        ]
    )
    tickets = [
        RejectionTicket(
            ticket_id="tg_node",
            target_node_id="C_uns",
            defect_class=DefectClass.UNSOURCED_FIGURE,
            auditor_name="det_gate",
            concrete_evidence="44% has no source.",
            required_fix="Ground or drop.",
        ),
        RejectionTicket(
            ticket_id="tg_task",
            target_node_id="T_g",
            defect_class=DefectClass.UNSUPPORTED_CLAIM,
            auditor_name="det_gate",
            concrete_evidence="Task draft empty check.",
            required_fix="Fix node.",
        ),
        RejectionTicket(
            ticket_id="tg_k1",
            target_node_id="K1",
            defect_class=DefectClass.CONSTRAINT_VIOLATION,
            auditor_name="det_gate",
            concrete_evidence="Constraint K1 violated by submission.",
            required_fix="Respect K1.",
        ),
    ]
    backed = await lc.apply_conformal_backoff(
        scadg, llm_tricky, DeterministicGate(FakeSandbox()), FakeSandbox(), tickets
    )
    assert "T_g" not in backed
    snap_post = scadg.get_snapshot()
    claim_ids = {c.id for c in snap_post.claims}
    assert "BOGUS_HALLUCINATED_ID_backed_off" not in claim_ids
    assert "C_uns_gap" in claim_ids
    assert "T_g_gap" not in claim_ids
    k1 = next(k for k in snap_post.constraints if k.id == "K1")
    assert k1.status != NodeStatus.SUPERSEDED
    assert not any(
        e.edge_type == EdgeType.SUPERSEDES and e.target_id == "K1" for e in snap_post.edges
    )


@pytest.mark.asyncio
async def test_auditors_build_mode_injects_design_default_guidance() -> None:
    """BlindAuditors includes BUILD MODE tolerance clause only when verification_mode='build'."""
    from chain_of_command.agents.auditors import BlindAuditors
    from chain_of_command.config import resolve_config
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.scheduler.budget import BudgetGovernor
    from tests.fakes import FakeSandbox

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    snap = GraphSnapshot(
        run_id="run_aud_build",
        claims=[
            ClaimNode(
                id="C1",
                text="Uses 150ms tick interval [DESIGN_DEFAULT].",
                epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
                owner_agent="spec_1",
            )
        ],
    )
    llm = FakeLLMClient([json.dumps({"tickets": []}), json.dumps({"tickets": []})])
    aud = BlindAuditors(
        llm,
        PromptProjector("CONST"),
        FakeSandbox(),
        BudgetGovernor(cfg.profile),
    )
    await aud.audit_specialist(snap, "T1", ["C1"], merged=True, verification_mode="build")
    assert "BUILD MODE:" in llm.calls[0]["messages"][0]["content"]
    await aud.audit_specialist(snap, "T1", ["C1"], merged=True, verification_mode="epistemic")
    assert "BUILD MODE:" not in llm.calls[1]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_stage3a_3b_confirmation_filter_slice_isolation_and_dimension_matching() -> None:
    """Auditors drop 'No fix'/NONE confirmations; audit slices isolate sibling patches; DetGate matches 20x20 & verbatim FILE/patch constants."""
    from chain_of_command.agents.auditors import BlindAuditors
    from chain_of_command.config import resolve_config
    from chain_of_command.graph.models import GraphDelta, StagedPatch
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.numeric import NumericMatcher
    from chain_of_command.scheduler.budget import BudgetGovernor
    from tests.fakes import FakeSandbox

    # 1. NumericMatcher extracts NxM dimensions (20x20) without misparsing 0x100 hex literals.
    matcher = NumericMatcher()
    dim_vals = [q.value for q in matcher.extract_quantities("Grid: 20x20 cells, mask 0x100")]
    assert dim_vals.count(20.0) == 2
    assert 100.0 not in dim_vals

    # 2. compile_audit_slice scopes STAGED_PATCH to audited agent (never leaking sibling parallel patches).
    patch_auth = StagedPatch(
        patch_id="patch_auth_1",
        run_id="run_iso",
        agent_id="spec_1",
        relative_path="auth.py",
        original_sha256="a",
        new_content="TOKEN_TTL = 900\n",
    )
    patch_billing = StagedPatch(
        patch_id="patch_bill_1",
        run_id="run_iso",
        agent_id="spec_2",
        relative_path="billing.py",
        original_sha256="b",
        new_content="LATE_FEE_PCT = 5\n",
    )
    snap = GraphSnapshot(
        run_id="run_iso",
        claims=[
            ClaimNode(
                id="C_T1_1",
                text="Patched auth.py TOKEN_TTL=900.",
                epistemic_tier=EpistemicTier.SOURCE_VERIFIED,
                supported_by=["patch_auth_1"],
                owner_agent="spec_1",
            )
        ],
        patches=[patch_auth, patch_billing],
    )
    proj = PromptProjector("CONST")
    slice_t1 = proj.compile_audit_slice(snap, ["C_T1_1"])
    assert "patch_auth_1" in slice_t1
    assert "patch_bill_1" not in slice_t1

    # 3. BlindAuditors ignores non-defect confirmation entries ("No fix; valid" / defect_class="NONE").
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    confirm_llm = FakeLLMClient(
        [
            json.dumps(
                {
                    "tickets": [
                        {
                            "target_node_id": "C_T1_1",
                            "defect_class": "UNSUPPORTED_CLAIM",
                            "concrete_evidence": "STAGED_PATCH confirms TOKEN_TTL=900",
                            "required_fix": "No fix; claim valid",
                        },
                        {
                            "target_node_id": "C_T1_1",
                            "defect_class": "NONE",
                            "concrete_evidence": "Valid",
                            "required_fix": "Re-verify nothing",
                        },
                    ],
                    "z3_script": "",
                }
            )
        ]
    )
    aud = BlindAuditors(confirm_llm, proj, FakeSandbox(), BudgetGovernor(cfg.profile))
    verdict = await aud.audit_specialist(snap, "T1", ["C_T1_1"], merged=True)
    assert verdict.passed and verdict.tickets == []

    # 4. DetGate accepts a COMPUTED-labeled figure verbatim present in a cited StagedPatch without false rework.
    gate = DeterministicGate(FakeSandbox())
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_T1_1",
                entity="auth",
                metric="token_ttl",
                value=900.0,
                raw_text="TOKEN_TTL = 900",
                origin=FigureOrigin.COMPUTED,
                source_ids=["patch_auth_1"],
                owner_agent="spec_1",
            )
        ],
    )
    tickets = await gate.audit_submission(snap, delta, "Patched auth.py TOKEN_TTL=900.", "spec_1")
    assert tickets == []
