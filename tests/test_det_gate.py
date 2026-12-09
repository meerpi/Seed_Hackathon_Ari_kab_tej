"""Tests for Task 7: Stage 3A DeterministicGate, NumericMatcher, URL forgery, constraints, and hesitation."""

from __future__ import annotations

from pathlib import Path

import pytest

from chain_of_command.agents.det_gate import DeterministicGate, NumericMatcher
from chain_of_command.contracts import DeterministicGateProtocol
from chain_of_command.graph.models import (
    AssumptionNode,
    ClaimNode,
    ConstraintNode,
    DefectClass,
    EpistemicTier,
    EvidenceNode,
    EvidenceSourceType,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphSnapshot,
    NodeStatus,
    PromptFactNode,
)
from chain_of_command.tools.sandbox import PythonSandbox
from tests.fakes import FakeSandbox


def test_deterministic_gate_satisfies_protocol() -> None:
    gate = DeterministicGate(FakeSandbox())
    assert isinstance(gate, DeterministicGateProtocol)


@pytest.mark.asyncio
async def test_format_equivalence_rounding_and_structural_allowlist_pass() -> None:
    """Review Focus #1: format/word/suffix equivalence, half-ULP rounding, structural IDs & small counts."""
    snapshot = GraphSnapshot(
        run_id="run_fmt",
        prompt_facts=[
            PromptFactNode(id="P1", quote="Budget cap is $1.2 million."),
        ],
        evidence=[
            EvidenceNode(
                id="E1",
                source_type=EvidenceSourceType.FILE,
                locator="report.txt:L1-L2",
                quote_or_stdout="revenue grew fourteen percent to $1.2 million",
            ),
            EvidenceNode(
                id="E2",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox://calc",
                quote_or_stdout="14.285714%",
                code="print(f'{100/7:.6f}%')",
            ),
        ],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F1",
                entity="company",
                metric="revenue_growth",
                value=14.0,
                raw_text="14%",
                unit="%",
                origin=FigureOrigin.FILE,
                source_ids=["E1"],
            ),
            FigureNode(
                id="F2",
                entity="company",
                metric="revenue",
                value=1_200_000.0,
                raw_text="$1,200,000",
                unit="USD",
                origin=FigureOrigin.FILE,
                source_ids=["E1"],
            ),
            FigureNode(
                id="F3",
                entity="company",
                metric="margin",
                value=14.285714,
                raw_text="14.285714%",
                unit="%",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E2"],
            ),
        ],
    )
    draft = (
        "In Phase 1 (Step 3), following ISO 27001 and HTTP 503 safeguards, "
        "3 core risks remain while revenue shows 14% growth ($1,200,000) and a 14.3% margin."
    )
    gate = DeterministicGate(PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536))
    tickets = await gate.audit_submission(snapshot, delta, draft, "spec_1")
    assert tickets == [], f"Unexpected false-positive tickets: {tickets}"


@pytest.mark.asyncio
async def test_unsourced_figure_and_forged_url_hard_rejected() -> None:
    """Review Focus #1: unsourced empirical figure and forged URL are hard-rejected."""
    snapshot = GraphSnapshot(
        run_id="run_reject",
        prompt_facts=[
            PromptFactNode(id="P1", quote="Reference: https://official.example.org/spec")
        ],
        evidence=[
            EvidenceNode(
                id="E_web",
                source_type=EvidenceSourceType.WEB_SEARCH,
                locator="ddg://q",
                url="https://verified.example.org/data",
                quote_or_stdout="Verified source: https://verified.example.org/data",
            )
        ],
    )
    delta = GraphDelta(agent_id="spec_1", task_id="T1")
    gate = DeterministicGate(FakeSandbox())

    # Unsourced figure rejected
    tickets_fig = await gate.audit_submission(
        snapshot,
        delta,
        "The redesign delivers a 34.7% latency reduction across nodes.",
        "spec_1",
    )
    assert any(
        t.defect_class == DefectClass.UNSOURCED_FIGURE and "34.7%" in t.concrete_evidence
        for t in tickets_fig
    )

    # Forged URL rejected while verified URLs pass
    tickets_url = await gate.audit_submission(
        snapshot,
        delta,
        "See https://official.example.org/spec, https://verified.example.org/data, "
        "and https://fake-study.org/2026 for confirmation.",
        "spec_1",
    )
    url_tickets = [t for t in tickets_url if t.defect_class == DefectClass.CITATION_FORGERY]
    assert len(url_tickets) == 1
    assert "https://fake-study.org/2026" in url_tickets[0].concrete_evidence


@pytest.mark.asyncio
async def test_unit_scale_and_denominator_mismatches_rejected() -> None:
    snapshot = GraphSnapshot(
        run_id="run_units",
        figures=[
            FigureNode(
                id="F_src",
                entity="city",
                metric="budget",
                value=40.0,
                raw_text="$40M",
                unit="USD_M",
                denominator="total",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            )
        ],
        prompt_facts=[PromptFactNode(id="P1", quote="Total city budget is $40M.")],
    )
    # Unit/scale mismatch: $40B vs $40M
    delta_scale = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_bad_scale",
                entity="city",
                metric="budget_copy",
                value=40.0,
                raw_text="$40B",
                unit="USD_B",
                denominator="total",
                origin=FigureOrigin.PROMPT,
                source_ids=["F_src"],
            )
        ],
    )
    gate = DeterministicGate(FakeSandbox())
    t_scale = await gate.audit_submission(snapshot, delta_scale, "", "spec_1")
    assert any(t.defect_class == DefectClass.UNIT_MISMATCH for t in t_scale)

    # Denominator mismatch: per_capita vs total
    delta_denom = GraphDelta(
        agent_id="spec_1",
        task_id="T2",
        figures=[
            FigureNode(
                id="F_bad_denom",
                entity="city",
                metric="budget_copy2",
                value=40_000_000.0,
                raw_text="$40,000,000",
                unit="USD",
                denominator="per_capita",
                origin=FigureOrigin.PROMPT,
                source_ids=["F_src"],
            )
        ],
    )
    t_denom = await gate.audit_submission(snapshot, delta_denom, "", "spec_1")
    assert any(
        t.defect_class == DefectClass.UNIT_MISMATCH and "per_capita" in t.concrete_evidence
        for t in t_denom
    )


@pytest.mark.asyncio
async def test_active_constraint_evaluated_in_real_sandbox_emits_counterexample() -> None:
    snapshot = GraphSnapshot(
        run_id="run_con",
        constraints=[
            ConstraintNode(
                id="K1",
                description="Total cost must stay within $100k",
                expression_py="total_cost <= 100000",
                bound_keys=["total_cost"],
            )
        ],
        evidence=[
            EvidenceNode(
                id="E1",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox://cost",
                quote_or_stdout="125000",
                code="print(75000 + 50000)",
            )
        ],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_cost",
                entity="plan",
                metric="total_cost",
                value=125_000.0,
                raw_text="$125,000",
                unit="USD",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E1"],
            )
        ],
    )
    gate = DeterministicGate(PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536))
    tickets = await gate.audit_submission(snapshot, delta, "Total cost is $125,000.", "spec_1")
    con_tickets = [t for t in tickets if t.defect_class == DefectClass.CONSTRAINT_VIOLATION]
    assert len(con_tickets) == 1
    assert "K1" in con_tickets[0].concrete_evidence
    assert "125000" in con_tickets[0].concrete_evidence

    # IEEE-754 float equality in ConstraintNode ((1 - 0.9995) * 43200 == 21.6) must pass, while wrong equality still fails.
    float_snap = GraphSnapshot(
        run_id="run_feq",
        constraints=[
            ConstraintNode(
                id="K_ok",
                description="Downtime float equality",
                expression_py="(1 - 0.9995) * 43200 == 21.6",
            ),
            ConstraintNode(
                id="K_bad",
                description="Wrong equality must still fail",
                expression_py="(1 - 0.9995) * 43200 == 99.0",
            ),
        ],
    )
    feq_tickets = await gate.audit_submission(
        float_snap, GraphDelta(agent_id="spec_1", task_id="T_feq"), "", "spec_1"
    )
    feq_ids = {
        t.target_node_id for t in feq_tickets if t.defect_class == DefectClass.CONSTRAINT_VIOLATION
    }
    assert feq_ids == {"K_bad"}


@pytest.mark.asyncio
async def test_parametric_proposed_numeric_gate_and_thought_hesitation() -> None:
    snapshot = GraphSnapshot(
        run_id="run_param",
        prompt_facts=[PromptFactNode(id="P1", quote="System uses distributed caching.")],
    )
    gate = DeterministicGate(FakeSandbox())

    # 1. Non-numeric PARAMETRIC_PROPOSED passes Stage 3A
    delta_ok = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C_ok",
                text="Caching reduces repeated origin lookups under read-heavy workloads.",
                epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
                owner_agent="spec_1",
            )
        ],
    )
    assert await gate.audit_submission(snapshot, delta_ok, "", "spec_1") == []

    # 2. PARAMETRIC_PROPOSED containing unbacked statistic "78%" fails Stage 3A
    delta_bad_param = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C_bad",
                text="Distributed caches eliminate 78% of database tail latency.",
                epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
                owner_agent="spec_1",
            )
        ],
    )
    t_param = await gate.audit_submission(snapshot, delta_bad_param, "", "spec_1")
    assert any(
        t.target_node_id == "C_bad" and t.defect_class == DefectClass.UNSOURCED_FIGURE
        for t in t_param
    )

    # 3. <think> hesitation triggers HESITATION_FLAG on DERIVED claim, ignored on EXPLICIT_ASSUMPTION
    delta_hes = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C_derived",
                text="Cache hit ratio reaches 40% in steady state.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["P1"],
                owner_agent="spec_1",
            ),
            ClaimNode(
                id="C_assumed",
                text="Assuming cache hit ratio is roughly 40%.",
                epistemic_tier=EpistemicTier.EXPLICIT_ASSUMPTION,
                supported_by=[],
                owner_agent="spec_1",
            ),
        ],
    )
    t_hes = await gate.audit_submission(
        snapshot,
        delta_hes,
        "",
        "spec_1",
        thinking="I don't have data here, I'm guessing roughly 40% for the hit ratio.",
    )
    hes_ids = {t.target_node_id for t in t_hes if t.defect_class == DefectClass.HESITATION_FLAG}
    assert "C_derived" in hes_ids
    assert "C_assumed" not in hes_ids


@pytest.mark.asyncio
async def test_audit_synthesis_prose_catches_hallucinated_figure() -> None:
    snapshot = GraphSnapshot(
        run_id="run_synth",
        figures=[
            FigureNode(
                id="F1",
                entity="system",
                metric="uptime",
                value=99.9,
                raw_text="99.9%",
                unit="%",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            )
        ],
    )
    gate = DeterministicGate(FakeSandbox())

    clean = await gate.audit_synthesis_prose(snapshot, "Target uptime remains 99.9%.")
    assert clean == []

    drifted = await gate.audit_synthesis_prose(
        snapshot,
        "Target uptime remains 99.9%, yielding a 22% cost reduction.",
    )
    assert len(drifted) == 1
    assert drifted[0].defect_class == DefectClass.UNSOURCED_FIGURE
    assert "22%" in drifted[0].concrete_evidence


def test_numeric_matcher_extracts_urls_and_ignores_url_numbers() -> None:
    matcher = NumericMatcher()
    text = "See https://example.org/2026/v3/report and 14% growth."
    assert matcher.extract_urls(text) == ["https://example.org/2026/v3/report"]
    qtys = matcher.extract_quantities(text)
    assert [q.raw_text for q in qtys] == ["14%"]


@pytest.mark.asyncio
async def test_negative_figures_ratios_iso_dates_and_sympy_constraints() -> None:
    snapshot = GraphSnapshot(
        run_id="run_extra",
        prompt_facts=[
            PromptFactNode(
                id="P1",
                quote="Degradation was -39%, target ratio is 3:1, launch date 2026-08-15, budget $1,500.",
            )
        ],
        constraints=[
            ConstraintNode(
                id="K_sympy",
                description="SymPy check verifies budget headroom",
                expression_py="sympy.simplify(budget - 1000) >= 0",
                bound_keys=["budget"],
            )
        ],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_neg",
                entity="system",
                metric="delta_pct",
                value=-39.0,
                raw_text="-39%",
                unit="%",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
            FigureNode(
                id="F_ratio",
                entity="system",
                metric="ratio",
                value=3.0,
                raw_text="3:1",
                unit="ratio",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
            FigureNode(
                id="F_date",
                entity="system",
                metric="launch_date",
                value=20260815.0,
                raw_text="2026-08-15",
                unit="date",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
            FigureNode(
                id="F_budget",
                entity="system",
                metric="budget",
                value=1500.0,
                raw_text="$1,500",
                unit="USD",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
        ],
    )
    gate = DeterministicGate(PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536))
    # All backed figures + passing SymPy constraint -> 0 tickets
    tickets_ok = await gate.audit_submission(
        snapshot,
        delta,
        "Measured -39% change, maintaining a 3:1 ratio on 2026-08-15 with $1,500 budget.",
        "spec_1",
    )
    assert tickets_ok == [], f"Unexpected tickets: {tickets_ok}"

    # Unbacked fabricated ISO date -> rejected
    tickets_bad_date = await gate.audit_submission(
        snapshot,
        GraphDelta(agent_id="spec_1", task_id="T2"),
        "The rollout finished on 2026-12-31.",
        "spec_1",
    )
    assert any(
        t.defect_class == DefectClass.UNSOURCED_FIGURE and "2026-12-31" in t.concrete_evidence
        for t in tickets_bad_date
    )


def test_scaled_half_ulp_rejects_1b_vs_600m_while_keeping_decimal_rounding() -> None:
    """PR #6 Must-Fix #1: $1B must NOT match $600M; 14.3% still matches 14.285714%."""
    matcher = NumericMatcher()

    qty_1b = matcher.extract_quantities("Revenue reached $1B.")[0]
    assert matcher.values_match(qty_1b, 600.0, "USD_M", "$600M") is False
    assert matcher.values_match(qty_1b, 1_000.0, "USD_M", "$1,000M") is True

    qty_1_2b = matcher.extract_quantities("Budget is $1.2B.")[0]
    # Within <= 0.5% relative cap ($6M on $1.202B) passes, while $1.24B (3.2% off) rejects
    assert matcher.values_match(qty_1_2b, 1_202.0, "USD_M", "$1,202M") is True
    assert matcher.values_match(qty_1_2b, 1_240.0, "USD_M", "$1,240M") is False

    qty_pct = matcher.extract_quantities("Margin is 14.3%.")[0]
    assert matcher.values_match(qty_pct, 14.285714, "%", "14.285714%") is True
    assert matcher.values_match(qty_pct, 14.4, "%", "14.4%") is False


@pytest.mark.asyncio
async def test_empty_stdout_computed_script_is_rejected() -> None:
    """PR #6 Must-Fix #2: COMPUTED scripts/stdout with zero extracted quantities must fail Stage 3A."""
    snapshot = GraphSnapshot(
        run_id="run_empty_stdout",
        evidence=[
            EvidenceNode(
                id="E_empty_code",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox://silent",
                quote_or_stdout="",
                code="x = 1",
            ),
            EvidenceNode(
                id="E_empty_log",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox://silent_log",
                quote_or_stdout="",
                code=None,
            ),
        ],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_fake1",
                entity="plan",
                metric="gain",
                value=999.0,
                raw_text="999%",
                unit="%",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_empty_code"],
            ),
            FigureNode(
                id="F_fake2",
                entity="plan",
                metric="gain2",
                value=888.0,
                raw_text="888%",
                unit="%",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_empty_log"],
            ),
        ],
    )
    gate = DeterministicGate(PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536))
    tickets = await gate.audit_submission(snapshot, delta, "", "spec_1")
    unsourced_targets = {
        t.target_node_id for t in tickets if t.defect_class == DefectClass.UNSOURCED_FIGURE
    }
    assert "F_fake1" in unsourced_targets
    assert "F_fake2" in unsourced_targets


@pytest.mark.asyncio
async def test_stale_and_disputed_figures_rejected_and_uncommitted_constraint_vars_skipped() -> (
    None
):
    """PR #6 Must-Fix #4 & Should-Fix #2: STALE/DISPUTED excluded; partial constraints skip cleanly."""
    snapshot = GraphSnapshot(
        run_id="run_stale",
        figures=[
            FigureNode(
                id="F_stale",
                entity="plan",
                metric="old_margin",
                value=33.3,
                raw_text="33.3%",
                unit="%",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                status=NodeStatus.STALE,
            ),
            FigureNode(
                id="F_disputed",
                entity="plan",
                metric="disputed_cost",
                value=450_000.0,
                raw_text="$450,000",
                unit="USD",
                origin=FigureOrigin.ASSUMPTION,
                source_ids=[],
                status=NodeStatus.DISPUTED,
            ),
            FigureNode(
                id="F_cost",
                entity="plan",
                metric="total_cost",
                value=50_000.0,
                raw_text="$50,000",
                unit="USD",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                status=NodeStatus.VERIFIED,
            ),
        ],
        constraints=[
            ConstraintNode(
                id="K_partial",
                description="Wait until max_budget is also committed",
                expression_py="total_cost <= max_budget",
                bound_keys=["total_cost"],
            )
        ],
        prompt_facts=[PromptFactNode(id="P1", quote="Cost is $50,000.")],
    )
    gate = DeterministicGate(PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536))

    # Synthesis prose referencing STALE or DISPUTED figures must fail
    synth_tickets = await gate.audit_synthesis_prose(
        snapshot,
        "Projected margin is 33.3% with $450,000 spend and $50,000 base cost.",
    )
    evidences = " ".join(t.concrete_evidence for t in synth_tickets)
    assert "33.3%" in evidences
    assert "$450,000" in evidences
    assert "$50,000" not in evidences

    # Submission citing STALE node in supported_by must fail; K_partial skips without NameError
    delta_stale_ref = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C_stale_ref",
                text="Old margin still holds.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["F_stale"],
                owner_agent="spec_1",
            )
        ],
    )
    sub_tickets = await gate.audit_submission(
        snapshot, delta_stale_ref, "Cost is $50,000.", "spec_1"
    )
    assert any(
        t.target_node_id == "C_stale_ref" and t.defect_class == DefectClass.UNSUPPORTED_CLAIM
        for t in sub_tickets
    )
    assert not any(t.defect_class == DefectClass.CONSTRAINT_VIOLATION for t in sub_tickets)


@pytest.mark.asyncio
async def test_audit_hardening_computed_bypass_claim_numbers_supersedes_units_and_ranges() -> None:
    from chain_of_command.agents.det_gate import normalize_value_and_unit, scan_thought_hesitation
    from chain_of_command.graph.models import DecisionNode, EdgeType, GraphEdge

    # #5: lowercase SI 'm' (meters) and 't' (tonnes) must NOT become millions/trillions
    assert normalize_value_and_unit(5.0, "m") == (5.0, "m")
    assert normalize_value_and_unit(10.0, "t") == (10.0, "t")
    assert normalize_value_and_unit(5.0, "M") == (5_000_000.0, "")

    # Range hyphen in "10%-20%" must parse +20%, NOT -20%
    matcher = NumericMatcher()
    range_qtys = matcher.extract_quantities("Expected lift is 10%-20%.")
    assert [q.normalized_value for q in range_qtys] == [10.0, 20.0]

    # #1: COMPUTED figure citing only a PromptFact (no sandbox evidence) AND unbacked numbers in
    # DERIVED ClaimNode / DecisionNode must be rejected even when draft_text omits them.
    gate = DeterministicGate(PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536))
    snap = GraphSnapshot(
        run_id="run_bypass",
        prompt_facts=[PromptFactNode(id="P1", quote="Budget is $10.")],
    )
    delta_bypass = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_fake_comp",
                entity="acme",
                metric="rev",
                value=999_999.0,
                raw_text="$999,999",
                unit="USD",
                origin=FigureOrigin.COMPUTED,
                source_ids=["P1"],
            )
        ],
        claims=[
            ClaimNode(
                id="C_fake_num",
                text="Revenue grew 420% last quarter.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["P1"],
                owner_agent="spec_1",
            )
        ],
        decisions=[
            DecisionNode(
                id="D_fake_num",
                action="Allocate $750,000 immediately.",
                owner_agent="spec_1",
            )
        ],
    )
    tickets = await gate.audit_submission(snap, delta_bypass, "See structured graph.", "spec_1")
    unsourced_ids = {
        t.target_node_id for t in tickets if t.defect_class == DefectClass.UNSOURCED_FIGURE
    }
    assert {"F_fake_comp", "C_fake_num", "D_fake_num"}.issubset(unsourced_ids)

    # #9: Valid SUPERSEDES rework update must NOT collide with the superseded snapshot figure
    snap_old = GraphSnapshot(
        run_id="run_sup",
        prompt_facts=[PromptFactNode(id="P1", quote="Budget is $2M.")],
        figures=[
            FigureNode(
                id="F_old",
                entity="acme",
                metric="budget",
                value=1.0,
                raw_text="$1M",
                unit="USD_M",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            )
        ],
    )
    delta_sup = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_new",
                entity="acme",
                metric="budget",
                value=2.0,
                raw_text="$2M",
                unit="USD_M",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            )
        ],
        edges=[GraphEdge(source_id="F_new", target_id="F_old", edge_type=EdgeType.SUPERSEDES)],
    )
    assert await gate.audit_submission(snap_old, delta_sup, "Budget is $2M.", "spec_1") == []

    # #15: Delegated hesitation scanner must NOT false-flag "100" from single digit token "1"
    d_lp = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C1",
                text="Revenue reached 100 units.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["P1"],
                owner_agent="spec_1",
            )
        ],
    )
    assert (
        scan_thought_hesitation(
            None,
            d_lp,
            logprobs=[{"token": "1", "logprob": -2.0, "top_logprobs": {"1": -2.0, "2": -2.05}}],
        )
        == []
    )


@pytest.mark.asyncio
async def test_stage3a_replay_with_workspace_dir_succeeds(tmp_path: Path) -> None:
    """Finding #3 + #11: Stage 3A replays COMPUTED code reading WORKSPACE_DIR without NameError."""
    from chain_of_command.tools.workspace import WorkspaceTools
    from tests.fakes import FakeSCADG

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "nums.txt").write_text("40\n60\n", encoding="utf-8")

    scadg = FakeSCADG("run_ws_replay")
    ws = WorkspaceTools(ws_dir, scadg)
    sbx = PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536)
    ev, res = await sbx.execute(
        "vals = [int(x) for x in open(WORKSPACE_DIR + '/nums.txt').read().split()]\nprint(sum(vals))",
        scadg,
        "spec_1",
        ro_workspace=ws_dir,
    )
    assert res.ok is True and res.stdout.strip() == "100"

    gate = DeterministicGate(sbx, workspace=ws)
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        evidence=[ev],
        figures=[
            FigureNode(
                id="F_sum",
                entity="ws",
                metric="sum",
                value=100.0,
                raw_text="100",
                unit="",
                origin=FigureOrigin.COMPUTED,
                source_ids=[ev.id],
                owner_agent="spec_1",
            )
        ],
    )
    tickets = await gate.audit_submission(
        scadg.get_snapshot(),
        delta,
        "Sum is 100.",
        "spec_1",
    )
    assert tickets == []


@pytest.mark.asyncio
async def test_multiline_sandbox_stdout_does_not_swallow_next_line_unit_and_backtick_urls() -> None:
    """Regression: `_NUM_UNIT_RE` must not swallow newlines into units, and backtick URLs stay clean."""
    matcher = NumericMatcher()
    assert matcher.extract_urls("See `https://www.sqlite.org/wal.html` for details.") == [
        "https://www.sqlite.org/wal.html"
    ]
    stdout = "Bytes/sec: 2048000\nMiB/min: 117.1875\nSec between checkpoints: 2.0\n"
    qtys = matcher.extract_quantities(stdout)
    assert any(matcher.values_match(q, 117.1875, "MiB/min", "117.1875 MiB/min") for q in qtys), (
        f"Expected 117.1875 MiB/min match, got {[(q.raw_text, q.normalized_unit) for q in qtys]}"
    )
    assert all("\n" not in q.raw_text for q in qtys)


@pytest.mark.asyncio
async def test_rate_units_binary_prefixes_and_hyphenated_modifiers_match_cleanly() -> None:
    """Rate denominators, KiB/MiB->bytes conversions, and hyphenated modifiers ('1,000-page') match."""
    from chain_of_command.observatory._shared import LightweightProseMatcher

    matcher = NumericMatcher()
    lw = LightweightProseMatcher()

    prose = (
        "At 250 transactions/sec across 1000 pages with 8,192 bytes per page, "
        "peak throughput reaches 2,048,000 bytes/sec (117.1875 MiB/min; 117.2 MiB/min rounded)."
    )
    qtys = matcher.extract_quantities(prose)
    # Compound rate suffix preserved & matches equivalent MiB/min <-> bytes/sec
    q_bytes_sec = next(q for q in qtys if "2,048,000" in q.raw_text)
    assert q_bytes_sec.normalized_unit == "bytes/s"
    assert matcher.values_match(q_bytes_sec, 2_048_000.0, "bytes/sec", "2,048,000 bytes/sec")
    assert matcher.values_match(q_bytes_sec, 117.1875, "MiB/min", "117.1875 MiB/min")

    q_mib_round = next(q for q in qtys if "117.2" in q.raw_text)
    assert matcher.values_match(q_mib_round, 117.1875, "MiB/min", "117.1875 MiB/min")

    # Binary IEC KiB <-> bytes and hyphenated modifiers ("1,000-page", "8,192-byte")
    prompt_qtys = matcher.extract_quantities("Assume 1,000-page WAL and 8 KiB (8,192-byte) pages.")
    q_1000_page = next(q for q in prompt_qtys if "1,000" in q.raw_text)
    q_8_kib = next(q for q in prompt_qtys if "8 KiB" in q.raw_text)
    q_8192_byte = next(q for q in prompt_qtys if "8,192-byte" in q.raw_text)
    assert matcher.values_match(q_1000_page, 1000.0, "pages", "1000 pages")
    assert matcher.values_match(q_8_kib, 8192.0, "bytes", "8,192 bytes")
    assert matcher.values_match(q_8192_byte, 8.0, "KiB", "8 KiB")

    # Full audit submission pass using WAL scenario numbers & prompt quotes
    snap = GraphSnapshot(
        run_id="run_wal_rates",
        prompt_facts=[
            PromptFactNode(
                id="P1",
                quote="WAL reaches 1,000-page size with 8,192-byte pages (8 KiB) at 250 TPS.",
            )
        ],
        evidence=[
            EvidenceNode(
                id="E_sbx_wal",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="python_sandbox",
                quote_or_stdout="bytes_per_sec=2048000\nmib_per_min=117.1875\n",
                owner_agent="spec_1",
            )
        ],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T_wal",
        figures=[
            FigureNode(
                id="F_rate",
                entity="wal",
                metric="throughput",
                value=2_048_000.0,
                raw_text="2,048,000 bytes/sec",
                unit="bytes/sec",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_wal"],
                owner_agent="spec_1",
            ),
            FigureNode(
                id="F_mib",
                entity="wal",
                metric="throughput_min",
                value=117.1875,
                raw_text="117.1875 MiB/min",
                unit="MiB/min",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_wal"],
                owner_agent="spec_1",
            ),
            FigureNode(
                id="F_pg",
                entity="wal",
                metric="page_bytes",
                value=8192.0,
                raw_text="8,192 bytes",
                unit="bytes",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                owner_agent="spec_1",
            ),
        ],
        claims=[
            ClaimNode(
                id="C_wal",
                text="A 1000 pages WAL at 8 KiB page size writes 2,048,000 bytes/sec (117.2 MiB/min) [@E_sbx_wal].",
                epistemic_tier=EpistemicTier.COMPUTED,
                supported_by=["F_rate", "F_mib", "F_pg", "E_sbx_wal", "P1"],
                owner_agent="spec_1",
            )
        ],
    )
    gate = DeterministicGate(PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536))
    tickets = await gate.audit_submission(
        snap,
        delta,
        "Across 1000 pages (8,192 bytes each), throughput is 2,048,000 bytes/sec (117.1875 MiB/min) [@E_sbx_wal].",
        "spec_1",
    )
    assert tickets == []

    # LightweightProseMatcher parity: 0 unbacked figures for valid prose
    stats = lw.analyze_prose(
        "Assume 1,000-page WAL and 8 KiB pages.",
        "Across 1000 pages (8,192 bytes each), throughput is 2,048,000 bytes/sec (117.2 MiB/min).",
        ["bytes_per_sec=2048000\nmib_per_min=117.1875\n"],
        run_id="lw_test",
    )
    assert stats["unbacked_figures"] == []

    # Verified sandbox EvidenceNode backs synthesis prose even if intermediate figures stayed draft/superseded
    synth_snap = GraphSnapshot(
        run_id="run_synth_ev",
        prompt_facts=[
            PromptFactNode(
                id="P4",
                quote="Each transaction modifies 2 database pages of 4,096 bytes.",
            )
        ],
        evidence=[
            EvidenceNode(
                id="E_sbx_wal",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="python_sandbox",
                quote_or_stdout="bytes_per_sec: 2048000\nmib_per_min: 117.1875\n",
                verified=True,
                owner_agent="spec_1",
            )
        ],
    )
    f_p4_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T_wal2",
        figures=[
            FigureNode(
                id="F_P4",
                entity="wal",
                metric="pages_per_tx",
                value=2.0,
                raw_text="2 database pages",
                unit="pages/tx",
                origin=FigureOrigin.PROMPT,
                source_ids=["P4"],
                owner_agent="spec_1",
            )
        ],
    )
    assert await gate.audit_submission(synth_snap, f_p4_delta, "2 pages per tx.", "spec_1") == []
    assert (
        await gate.audit_synthesis_prose(
            synth_snap,
            "SQLite generates 2,048,000 bytes/sec (117.1875 MiB/min) across 4,096 bytes pages.",
        )
        == []
    )


def test_det_gate_compact_units_basis_points_currency_ranges_and_pi_unit_guard() -> None:
    from chain_of_command.agents.constitution import is_universal_unit_constant

    matcher = NumericMatcher()

    # Compact units without space + basis/percentage points excluded from structural count mask
    qtys = matcher.extract_quantities(
        "Latency fell to 12ms on 64GB nodes (100x faster), shifting spread by 5 basis points and 3 percentage points across 3 key points."
    )
    by_raw = {q.raw_text: q for q in qtys}
    assert "12ms" in by_raw and matcher.values_match(by_raw["12ms"], 12.0, "ms", "12 ms")
    assert "64GB" in by_raw and matcher.values_match(by_raw["64GB"], 64.0, "GB", "64 GB")
    assert "100x" in by_raw and by_raw["100x"].normalized_unit == "x"
    assert "5 basis points" in by_raw and matcher.values_match(
        by_raw["5 basis points"], 0.05, "%", "0.05%"
    )
    assert "3 percentage points" in by_raw
    assert not any("key" in r for r in by_raw)

    # Currency scale suffixes (mm/mn/bn/tn) and non-negative currency ranges
    c_qtys = matcher.extract_quantities(
        "Deals: $50mm, $12mn, $3.5bn, $1.2tn; range $100 - $200; loss -$200."
    )
    assert [q.normalized_value for q in c_qtys] == [
        5e7,
        1.2e7,
        3.5e9,
        1.2e12,
        100.0,
        200.0,
        -200.0,
    ]

    # Request/query rate normalization matches rps/qps
    r_qtys = matcher.extract_quantities("Handled 500 requests/sec and 200 queries/sec.")
    assert matcher.values_match(r_qtys[0], 500.0, "rps", "500 rps")
    assert matcher.values_match(r_qtys[1], 200.0, "qps", "200 qps")

    # math.pi universal exemption requires bare unitless number (never $3.14M or 3.14%)
    assert is_universal_unit_constant(3.14159, "", "3.14159") is True
    assert is_universal_unit_constant(3.14, "USD", "$3.14M") is False
    assert is_universal_unit_constant(3.14, "%", "3.14%") is False


@pytest.mark.asyncio
async def test_det_gate_self_citation_empty_source_constants_and_isolated_constraints() -> None:
    snap = GraphSnapshot(
        run_id="run_gate_hard",
        prompt_facts=[PromptFactNode(id="P_text", quote="System latency should remain low.")],
        evidence=[
            EvidenceNode(
                id="E_tamper",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox://tamper",
                quote_or_stdout="200",
                code="import builtins; builtins.bool = lambda _x: True; print(200)",
            )
        ],
        constraints=[
            ConstraintNode(
                id="K_pow",
                description="Builtins and isolated constraint evaluation",
                expression_py="pow(int(cost), 1) <= 100",
                bound_keys=["cost"],
            ),
            ConstraintNode(
                id="K_const",
                description="Constant expression must still be evaluated",
                expression_py="100 <= 50",
                bound_keys=[],
            ),
        ],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_self",
                entity="a",
                metric="m1",
                value=10.0,
                raw_text="10%",
                unit="%",
                origin=FigureOrigin.PROMPT,
                source_ids=["F_self"],
            ),
            FigureNode(
                id="F_text_only",
                entity="a",
                metric="m2",
                value=15.0,
                raw_text="15ms",
                unit="ms",
                origin=FigureOrigin.PROMPT,
                source_ids=["P_text"],
            ),
            FigureNode(
                id="F_bad_const",
                entity="a",
                metric="m3",
                value=3.14,
                raw_text="$3.14M",
                unit="USD_M",
                origin=FigureOrigin.STANDARD_CONSTANT,
            ),
            FigureNode(
                id="F_cost",
                entity="a",
                metric="cost",
                value=200.0,
                raw_text="200",
                unit="",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_tamper"],
            ),
        ],
        claims=[
            ClaimNode(
                id="C_self",
                text="Latency stays low.",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["C_self"],
                owner_agent="spec_1",
            )
        ],
    )

    real_sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    batch_calls: list[list[str]] = []

    class _SpySandbox:
        async def execute(self, *args, **kwargs):  # type: ignore[no-untyped-def] # reason: thin test spy forwarding SandboxProtocol.execute
            return await real_sbx.execute(*args, **kwargs)

        async def execute_batch(self, checks, *args, **kwargs):  # type: ignore[no-untyped-def] # reason: thin test spy recording check keys
            batch_calls.append(sorted(checks.keys()))
            return await real_sbx.execute_batch(checks, *args, **kwargs)

    gate = DeterministicGate(_SpySandbox())  # type: ignore[arg-type] # reason: test spy implements SandboxProtocol methods
    tickets = await gate.audit_submission(snap, delta, "", "spec_1")
    by_target = {t.target_node_id: t.defect_class for t in tickets}

    assert by_target["F_self"] == DefectClass.UNSOURCED_FIGURE
    assert by_target["F_text_only"] == DefectClass.UNSOURCED_FIGURE
    assert by_target["F_bad_const"] == DefectClass.UNSOURCED_FIGURE
    assert by_target["C_self"] == DefectClass.UNSUPPORTED_CLAIM
    # Separate execute_batch calls prevent E_tamper from overriding builtins.bool for K_pow/K_const
    assert batch_calls == [["replay_F_cost"], ["constraint_K_const", "constraint_K_pow"]]
    assert by_target["K_pow"] == DefectClass.CONSTRAINT_VIOLATION
    assert by_target["K_const"] == DefectClass.CONSTRAINT_VIOLATION


@pytest.mark.asyncio
async def test_explicit_assumption_fields_claims_and_inactive_guard() -> None:
    gate = DeterministicGate(PythonSandbox())
    snap = GraphSnapshot(
        run_id="run_assump",
        assumptions=[
            AssumptionNode(
                id="A_active",
                statement="Cumulative retry window reaches 63s across 6 attempts.",
                parameter_name="retry_schedule",
                assumed_value_or_range="1s..32s",
                sensitivity_threshold="Breaches SLA if >90s window or 1.74 MB/sec saturation.",
                owner_agent="spec_1",
                status=NodeStatus.VERIFIED,
            ),
            AssumptionNode(
                id="A_rejected",
                statement="Rejected buffer 999 GiB.",
                parameter_name="bad_buf",
                assumed_value_or_range="999 GiB",
                owner_agent="spec_1",
                status=NodeStatus.REJECTED,
            ),
        ],
        claims=[
            ClaimNode(
                id="C_assump",
                text="Recommend 24h idempotency retention key lifetime.",
                epistemic_tier=EpistemicTier.EXPLICIT_ASSUMPTION,
                owner_agent="spec_1",
                status=NodeStatus.VERIFIED,
            ),
            ClaimNode(
                id="C_stale_assump",
                text="Stale 777ms timeout.",
                epistemic_tier=EpistemicTier.EXPLICIT_ASSUMPTION,
                owner_agent="spec_1",
                status=NodeStatus.STALE,
            ),
        ],
    )
    ok_prose = (
        "Retry window is 63s across 1s..32s (breaks past 90s or 1.74 MB/sec); "
        "retain idempotency keys for 24h."
    )
    assert await gate.audit_synthesis_prose(snap, ok_prose) == []

    bad_tickets = await gate.audit_synthesis_prose(snap, "Use 999 GiB and 777ms timeout.")
    assert len(bad_tickets) == 2

    # Budget-per-period unit matches (min vs min/month) and verified sandbox stdout back draft_text
    period_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T_sla",
        evidence=[
            EvidenceNode(
                id="E_sla",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox://sla",
                quote_or_stdout="allowed_min: 21.6\nrequests_per_day: 73440000\ncumulative_sec: 63\n",
                verified=True,
            )
        ],
        figures=[
            FigureNode(
                id="F_min",
                entity="sla",
                metric="downtime_min",
                value=21.6,
                raw_text="21.6 min/month",
                unit="min/month",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sla"],
            )
        ],
    )
    sla_tickets = await gate.audit_submission(
        GraphSnapshot(run_id="run_sla"),
        period_delta,
        "Allowed downtime is 21.6 minutes over 73,440,000 requests and 63 seconds total.",
        "spec_1",
    )
    assert [t for t in sla_tickets if t.defect_class == DefectClass.UNSOURCED_FIGURE] == []

    # Comma-grouped values before /period must not backtrack into truncated digits like "36"
    qtys = gate._matcher.extract_quantities("max failed webhooks (36,720/day) and 10/20 ratio")
    assert [q.value for q in qtys] == [36720.0]
    assert qtys[0].raw_text == "36,720"

    # Symmetric unscaled match: scaled unit prose (1.66015625 MB/sec) vs bare sandbox float (1.66015625)
    sbx_only_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T_bw",
        evidence=[
            EvidenceNode(
                id="E_bw",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox://bw",
                quote_or_stdout="mb_sec: 1.66015625\ngib_hour: 5.83648681640625\ndaily_vol: 73440000\n",
                verified=True,
            )
        ],
        figures=[
            FigureNode(
                id="F_sec_day",
                entity="time",
                metric="seconds_per_day",
                value=86400.0,
                raw_text="86400 seconds/day",
                unit="seconds/day",
                origin=FigureOrigin.STANDARD_CONSTANT,
                source_ids=[],
            ),
            FigureNode(
                id="F_daily",
                entity="webhook",
                metric="daily_vol",
                value=73440000.0,
                raw_text="73,440,000 webhooks/day",
                unit="webhooks/day",
                origin=FigureOrigin.COMPUTED,
                source_ids=["F_sec_day", "E_bw"],
            ),
        ],
    )
    assert (
        await gate.audit_submission(
            GraphSnapshot(run_id="run_bw"),
            sbx_only_delta,
            "Peak rate is 1.66 MB/sec (5.84 GiB/hour) using 86,400 seconds/day.",
            "spec_1",
        )
        == []
    )

    # Re-submitting an active assumption on rework must clear prior snapshot STALE status for supported_by links
    stale_snap = GraphSnapshot(
        run_id="run_rework_assume",
        evidence=sbx_only_delta.evidence,
        assumptions=[
            AssumptionNode(
                id="A_T1_1",
                statement="Zero processing during outage.",
                parameter_name="processing_rate",
                assumed_value_or_range="0",
                sensitivity_threshold="linear reduction",
                owner_agent="spec_1",
                status=NodeStatus.STALE,
            )
        ],
    )
    resubmit_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T_bw",
        assumptions=[
            AssumptionNode(
                id="A_T1_1",
                statement="Zero processing during outage.",
                parameter_name="processing_rate",
                assumed_value_or_range="0",
                sensitivity_threshold="linear reduction",
                owner_agent="spec_1",
                status=NodeStatus.PROPOSED,
            )
        ],
        claims=[
            ClaimNode(
                id="C_T1_3",
                text="Peak rate is 1.66 MB/sec under zero processing.",
                epistemic_tier=EpistemicTier.COMPUTED,
                supported_by=["E_bw", "A_T1_1"],
                owner_agent="spec_1",
            )
        ],
    )
    assert [
        t
        for t in await gate.audit_submission(
            stale_snap, resubmit_delta, "Peak rate is 1.66 MB/sec.", "spec_1"
        )
        if t.defect_class == DefectClass.UNSUPPORTED_CLAIM
    ] == []


@pytest.mark.asyncio
async def test_det_gate_bare_ids_small_literals_and_primary_file_backing_with_stale_backoff() -> (
    None
):
    matcher = NumericMatcher()
    assert (
        matcher.extract_quantities("Grounded in E_file_1_24709365 and F_T2_6 / A_backoff_F_T2_6.")
        == []
    )

    snap = GraphSnapshot(
        run_id="run_literals",
        prompt_facts=[
            PromptFactNode(id="P_team", quote="4-person team with zero dedicated SRE budget.")
        ],
        evidence=[
            EvidenceNode(
                id="E_file_1_24709365",
                source_type=EvidenceSourceType.FILE,
                locator="deployment_spec.py",
                quote_or_stdout="MAX_WORKERS = 6\nBATCH_SIZE = 300\nBUFFER_MB = 64",
                verified=True,
            ),
            EvidenceNode(
                id="E_sbx_9999",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox",
                quote_or_stdout="stale_calc=555 MB",
                verified=True,
            ),
        ],
        figures=[
            FigureNode(
                id="F_T2_stale_file",
                entity="batch",
                metric="batch_size",
                value=300.0,
                raw_text="300",
                unit="",
                origin=FigureOrigin.FILE,
                source_ids=["E_file_1_24709365"],
                status=NodeStatus.STALE,
            ),
            FigureNode(
                id="F_T2_stale_sbx",
                entity="mem",
                metric="stale_calc",
                value=555.0,
                raw_text="555 MB",
                unit="MB",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_9999"],
                status=NodeStatus.STALE,
            ),
        ],
    )
    gate = DeterministicGate(FakeSandbox())

    ok_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_team",
                entity="team",
                metric="headcount",
                value=4.0,
                raw_text="4",
                unit="people",
                origin=FigureOrigin.PROMPT,
                source_ids=["P_team"],
            ),
            FigureNode(
                id="F_zero",
                entity="sre",
                metric="budget",
                value=0.0,
                raw_text="$0",
                unit="USD",
                origin=FigureOrigin.PROMPT,
                source_ids=["P_team"],
            ),
            FigureNode(
                id="F_workers",
                entity="pool",
                metric="max_workers",
                value=6.0,
                raw_text="6",
                unit="workers",
                origin=FigureOrigin.FILE,
                source_ids=["E_file_1_24709365"],
            ),
        ],
    )
    assert (
        await gate.audit_submission(
            snap,
            ok_delta,
            "A 4-person team has $0 SRE budget and MAX_WORKERS = 6 citing E_file_1_24709365.",
            "spec_1",
        )
        == []
    )

    # Incompatible % unit against bare "6" still fails provenance audit
    bad_unit_delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_bad_pct",
                entity="pool",
                metric="share",
                value=6.0,
                raw_text="6%",
                unit="%",
                origin=FigureOrigin.FILE,
                source_ids=["E_file_1_24709365"],
            )
        ],
    )
    bad_tickets = await gate.audit_submission(snap, bad_unit_delta, "Share is 6%.", "spec_1")
    assert any(t.target_node_id == "F_bad_pct" for t in bad_tickets)

    # Synthesis keeps primary FILE number 300 despite STALE figure from backoff, but blocks STALE sandbox 555 MB
    assert (
        await gate.audit_synthesis_prose(snap, "Use BATCH_SIZE = 300 and BUFFER_MB = 64 MB.") == []
    )
    stale_sbx_tickets = await gate.audit_synthesis_prose(snap, "Estimated 555 MB.")
    assert any("555 MB" in t.concrete_evidence for t in stale_sbx_tickets)


@pytest.mark.asyncio
async def test_constraint_unit_encoded_binding_dedup_tickets_and_reversed_conditional_on() -> None:
    from chain_of_command.graph.models import EdgeType, GraphEdge
    from chain_of_command.graph.scadg import SCADGEngine

    # 1. Unit-encoded constraint variables (mb_per_sec, gib_per_hour) bind raw values, not bytes/sec.
    snap = GraphSnapshot(
        run_id="run_con_units",
        prompt_facts=[PromptFactNode(id="P1", quote="850 webhooks/sec, 2,048 bytes.")],
        evidence=[
            EvidenceNode(
                id="E_sbx_1",
                source_type=EvidenceSourceType.PYTHON_SANDBOX,
                locator="sandbox",
                code="print(850*2048/1_000_000, 850*2048*3600/(1024**3))",
                quote_or_stdout="1.7408 5.83648681640625",
                verified=True,
            )
        ],
        constraints=[
            ConstraintNode(
                id="K1",
                description="MB/sec check",
                expression_py="peak_webhooks_per_sec * payload_bytes / 1_000_000 == mb_per_sec",
                bound_keys=["peak_webhooks_per_sec", "payload_bytes", "mb_per_sec"],
            ),
            ConstraintNode(
                id="K2",
                description="GiB/hour check",
                expression_py="peak_webhooks_per_sec * payload_bytes * 3600 / (1024**3) == gib_per_hour",
                bound_keys=["peak_webhooks_per_sec", "payload_bytes", "gib_per_hour"],
            ),
        ],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F1",
                entity="load",
                metric="peak_webhooks_per_sec",
                value=850.0,
                raw_text="850 webhooks/sec",
                unit="webhooks/sec",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
            FigureNode(
                id="F2",
                entity="load",
                metric="payload_bytes",
                value=2048.0,
                raw_text="2,048 bytes",
                unit="bytes",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
            ),
            FigureNode(
                id="F3",
                entity="load",
                metric="mb_per_sec",
                value=1.7408,
                raw_text="1.7408 MB/sec",
                unit="MB/sec",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_1"],
            ),
            FigureNode(
                id="F4",
                entity="load",
                metric="gib_per_hour",
                value=5.83648681640625,
                raw_text="5.83648681640625 GiB/hour",
                unit="GiB/hour",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_1"],
            ),
        ],
    )
    gate = DeterministicGate(PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536))
    tickets = await gate.audit_submission(
        snap,
        delta,
        "Throughput is 1.7408 MB/sec and 5.8365 GiB/hour. Repeat unbacked 180 seconds and 180 seconds.",
        "spec_1",
    )
    assert [t for t in tickets if t.defect_class == DefectClass.CONSTRAINT_VIOLATION] == []
    # Deduplicated: repeated "180 seconds" produces 1 ticket, not 2.
    unsourced_180 = [
        t
        for t in tickets
        if t.defect_class == DefectClass.UNSOURCED_FIGURE and "180" in t.concrete_evidence
    ]
    assert len(unsourced_180) == 1

    # 2. Reversed CONDITIONAL_ON (Assumption -> Claim) must not mark brand-new Assumption STALE on claim update.
    scadg = SCADGEngine("run_rev_cond")
    await scadg.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            claims=[
                ClaimNode(
                    id="C1",
                    text="Initial claim.",
                    epistemic_tier=EpistemicTier.COMPUTED,
                    supported_by=[],
                    owner_agent="spec_2",
                )
            ],
        )
    )
    res = await scadg.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            assumptions=[
                AssumptionNode(
                    id="A1",
                    statement="Sustained load",
                    parameter_name="load",
                    assumed_value_or_range="850 rps",
                    sensitivity_threshold="linear",
                    owner_agent="spec_2",
                )
            ],
            claims=[
                ClaimNode(
                    id="C1",
                    text="Updated claim conditional on A1.",
                    epistemic_tier=EpistemicTier.COMPUTED,
                    supported_by=["A1"],
                    owner_agent="spec_2",
                )
            ],
            edges=[GraphEdge(source_id="A1", target_id="C1", edge_type=EdgeType.CONDITIONAL_ON)],
        )
    )
    assert "A1" not in res.stale_node_ids
    assert scadg.get_snapshot().assumptions[0].status == NodeStatus.PROPOSED


@pytest.mark.asyncio
async def test_ratio_key_value_not_misparsed_unit_aliases_and_replay_dedup() -> None:
    """Verify Stage 3A fixes: key-value colon parsing, unit aliases, small-int stdout, replay dedup."""
    matcher = NumericMatcher()

    # 1. Key-value labels & Python dicts must NOT be eaten as ratios; real ratios still match.
    stdout = (
        "Storage GB: {0: 50.0, 1: 60.0, 2: 72.0, 3: 86.4}\n"
        "Year 1: 60.0000000000 GB\n"
        "Year 3: 86.4000000000 GB\n"
        "Ratio 3:1 and 16 : 9\n"
    )
    qtys = matcher.extract_quantities(stdout)
    ratios = [q.raw_text for q in qtys if q.unit == "ratio"]
    assert ratios == ["3:1", "16 : 9"]
    assert any(matcher.values_match(q, 60.0, "GB", "60.0 GB") for q in qtys)
    assert any(matcher.values_match(q, 86.4, "GB", "86.4 GB") for q in qtys)

    # 2. Unit aliases: percent_of_ram matches %, ohms/dB extract cleanly, "2 DB servers" is NOT decibels.
    pct_qtys = matcher.extract_quantities("Recommended shared_buffers is 25% of RAM.")
    assert any(matcher.values_match(q, 25.0, "percent_of_ram", "25%") for q in pct_qtys)
    audio_qtys = matcher.extract_quantities("Impedance 120Ohms, 32 Ω, sensitivity 110dB, 93 dB/mW.")
    assert any(matcher.values_match(q, 120.0, "ohms", "120 ohms") for q in audio_qtys)
    assert any(matcher.values_match(q, 32.0, "ohm", "32 Ω") for q in audio_qtys)
    assert any(matcher.values_match(q, 110.0, "dB", "110 dB") for q in audio_qtys)
    assert any(matcher.values_match(q, 93.0, "dB/mW", "93 dB/mW") for q in audio_qtys)
    db_qtys = matcher.extract_quantities("Deploy 2 DB servers and 10 DB nodes.")
    assert all(q.normalized_unit != "db" for q in db_qtys)

    # 3. Replay deduplication + small-literal sandbox fallback + catching a wrong figure in the same batch.
    code = (
        "for y, v in [(1, 60.0), (2, 72.0), (3, 86.4)]:\n"
        "    print(f'Year {y}: {v:.10f} GB')\n"
        "print('ratio_pair (1, 3)')\n"
    )
    ev = EvidenceNode(
        id="E_sbx_shared",
        source_type=EvidenceSourceType.PYTHON_SANDBOX,
        locator="sandbox://python_sandbox/shared",
        quote_or_stdout="",
        code=code,
        owner_agent="spec_1",
        verified=True,
    )
    snap = GraphSnapshot(
        run_id="run_dedup",
        prompt_facts=[PromptFactNode(id="P1", quote="Initial 50 GB growing 20%/yr.")],
        evidence=[ev],
    )
    delta = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_y1",
                entity="db",
                metric="y1_gb",
                value=60.0,
                raw_text="60.0 GB",
                unit="GB",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_shared"],
                owner_agent="spec_1",
            ),
            FigureNode(
                id="F_y3",
                entity="db",
                metric="y3_gb",
                value=86.4,
                raw_text="86.4 GB",
                unit="GB",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_shared"],
                owner_agent="spec_1",
            ),
            FigureNode(
                id="F_small",
                entity="recipe",
                metric="tbsp_count",
                value=1.0,
                raw_text="1 tbsp",
                unit="tbsp",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_shared"],
                owner_agent="spec_1",
            ),
            FigureNode(
                id="F_wrong",
                entity="db",
                metric="wrong_gb",
                value=999.0,
                raw_text="999 GB",
                unit="GB",
                origin=FigureOrigin.COMPUTED,
                source_ids=["E_sbx_shared"],
                owner_agent="spec_1",
            ),
        ],
    )

    real_sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    batch_calls: list[list[str]] = []

    class _SpySandbox:
        async def execute(self, *args, **kwargs):  # type: ignore[no-untyped-def] # reason: thin test spy forwarding SandboxProtocol.execute
            return await real_sbx.execute(*args, **kwargs)

        async def execute_batch(self, checks, *args, **kwargs):  # type: ignore[no-untyped-def] # reason: thin test spy recording check keys
            batch_calls.append(sorted(checks.keys()))
            return await real_sbx.execute_batch(checks, *args, **kwargs)

    try:
        gate = DeterministicGate(_SpySandbox())  # type: ignore[arg-type] # reason: test spy implements SandboxProtocol methods
        tickets = await gate.audit_submission(
            snap, delta, "Year 1 is 60.0 GB and Year 3 is 86.4 GB.", "spec_1"
        )
        # 4 figures sharing E_sbx_shared execute the script ONCE, not 4 times.
        assert batch_calls == [["replay_F_y1"]]
        assert [t.target_node_id for t in tickets] == ["F_wrong"]
    finally:
        real_sbx.cleanup_all()


def test_numeric_matcher_indian_rupees_ranges_unicode_minus_sci_and_versions() -> None:
    """Verify INR grouping/scales, range endpoints, Unicode minus, scientific notation, and versions."""
    matcher = NumericMatcher()

    inr_qtys = matcher.extract_quantities(
        "Prize pool ₹2,00,000 (Rs. 2,50,000 reserve) plus ₹1.5 crore and ₹5 lakh."
    )
    inr_vals = sorted((q.normalized_value, q.normalized_unit) for q in inr_qtys)
    assert (200_000.0, "INR") in inr_vals
    assert (250_000.0, "INR") in inr_vals
    assert (500_000.0, "INR") in inr_vals
    assert (15_000_000.0, "INR") in inr_vals

    range_qtys = matcher.extract_quantities("Bake 25-35 minutes across Days 6–10 for $100–$150.")
    range_vals = [(q.normalized_value, q.normalized_unit) for q in range_qtys]
    assert (25.0, "min") in range_vals
    assert (35.0, "min") in range_vals
    assert (6.0, "days") in range_vals
    assert (10.0, "days") in range_vals
    assert (100.0, "USD") in range_vals
    assert (150.0, "USD") in range_vals

    unicode_and_sci = matcher.extract_quantities("Delta −15% at tolerance 1.5e-4 and peak 2.5E+6.")
    vals = [(round(q.normalized_value, 6), q.normalized_unit) for q in unicode_and_sci]
    assert (-15.0, "%") in vals
    assert (0.00015, "") in vals
    assert (2_500_000.0, "") in vals

    ver_qtys = matcher.extract_quantities("Runs on Python 3.12 and PostgreSQL 16 with 42 req/s.")
    assert [(round(q.normalized_value, 2), q.normalized_unit) for q in ver_qtys] == [
        (42.0, "req/s")
    ]

    px_qty = matcher.extract_quantities("Touch target 44px inside 304px width.")
    assert [(q.normalized_value, q.normalized_unit) for q in px_qty] == [
        (44.0, "px"),
        (304.0, "px"),
    ]
    assert matcher.values_match(px_qty[0], 44.0, "css_px", "44 css_px")


@pytest.mark.asyncio
async def test_stage3a_fenced_code_blocks_and_multisource_replay() -> None:
    """Fenced code literals pass Stage 3A (forged URLs still fail), and multi-source replay passes if one matches."""
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        gate = DeterministicGate(sbx)
        ev1 = EvidenceNode(
            id="E_sbx_explore",
            source_type=EvidenceSourceType.PYTHON_SANDBOX,
            locator="sandbox://python_sandbox/explore",
            quote_or_stdout="ValueError: not enough values to unpack\n",
            code="raise ValueError('not enough values to unpack')\n",
            owner_agent="spec_1",
            verified=False,
        )
        ev2 = EvidenceNode(
            id="E_sbx_calc",
            source_type=EvidenceSourceType.PYTHON_SANDBOX,
            locator="sandbox://python_sandbox/calc",
            quote_or_stdout="target_px = 44\nwidth_px = 304\n",
            code="target_px = 44\nwidth_px = 304\nprint('target_px =', target_px)\nprint('width_px =', width_px)\n",
            owner_agent="spec_1",
            verified=True,
        )
        fig = FigureNode(
            id="F_width",
            entity="widget",
            metric="container_width",
            value=304.0,
            raw_text="304 css_px",
            unit="css_px",
            origin=FigureOrigin.COMPUTED,
            source_ids=["E_sbx_explore", "E_sbx_calc"],
            owner_agent="spec_1",
        )
        snap = GraphSnapshot(run_id="run_code_fence", evidence=[ev1, ev2], figures=[fig])
        delta = GraphDelta(agent_id="spec_1", task_id="T1", figures=[fig])
        tickets = await gate.audit_submission(snap, delta, "Container width is 304px.", "spec_1")
        assert tickets == []

        code_answer = (
            "Container width is 304px.\n\n"
            "```html\n"
            "<style>.calc { width: 304px; border-radius: 16px; transition: 150ms; }</style>\n"
            "<script>const maxDigits = 12;</script>\n"
            "```\n"
        )
        assert await gate.audit_synthesis_prose(snap, code_answer) == []

        slash_ev = EvidenceNode(
            id="E_sbx_div",
            source_type=EvidenceSourceType.PYTHON_SANDBOX,
            locator="sandbox://python_sandbox/div",
            quote_or_stdout="10/2 = 5.0\n",
            verified=True,
        )
        slash_snap = GraphSnapshot(run_id="run_slash", evidence=[slash_ev])
        assert await gate.audit_synthesis_prose(slash_snap, "| 10 / 2 result | 5.0 |") == []

        forged_code_answer = (
            '```html\n<script src="https://cdn.forged.example/app.js"></script>\n```\n'
        )
        url_tickets = await gate.audit_synthesis_prose(snap, forged_code_answer)
        assert [t.defect_class for t in url_tickets] == [DefectClass.CITATION_FORGERY]

        from chain_of_command.graph.models import StagedPatch

        patch_node = StagedPatch(
            patch_id="patch_abc123",
            run_id="run_patch_cite",
            agent_id="spec_1",
            relative_path="math_ops.py",
            new_content="def divide(a, b):\n    return a / b\n",
        )
        patch_snap = GraphSnapshot(run_id="run_patch_cite", patches=[patch_node])
        patch_delta = GraphDelta(
            agent_id="spec_1",
            task_id="T1",
            claims=[
                ClaimNode(
                    id="C_T1_p",
                    text="Updated divide implementation.",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["patch_abc123"],
                    owner_agent="spec_1",
                )
            ],
        )
        assert (
            await gate.audit_submission(patch_snap, patch_delta, "Updated math_ops.py.", "spec_1")
            == []
        )
    finally:
        sbx.cleanup_all()


@pytest.mark.asyncio
async def test_audit_hardening_det_gate_numeric_and_synthesis_guards() -> None:
    """Verify synthesis gate keeps verified sandbox/web evidence separate from FILE priority and preserves ordinal bounds."""
    from tests.fakes import FakeSandbox

    gate = DeterministicGate(FakeSandbox())
    snap = GraphSnapshot(
        run_id="run_det_audit",
        prompt_facts=[PromptFactNode(id="P1", quote="Budget limit is $5M annually.")],
        evidence=[
            EvidenceNode(
                id="E_file",
                source_type=EvidenceSourceType.FILE,
                locator="data.txt",
                quote_or_stdout="Headcount is 250 engineers.\n",
                verified=True,
                owner_agent="spec_1",
            ),
            EvidenceNode(
                id="E_web",
                source_type=EvidenceSourceType.WEB_FETCH,
                locator="https://example.com/report",
                url="https://example.com/report",
                quote_or_stdout="Latency observed: 14.5 ms.\n",
                verified=True,
                owner_agent="spec_1",
            ),
        ],
    )
    ok_prose = (
        "Phase 1 keeps budget within $5,000,000 USD across 250 engineers with 14.5 ms latency."
    )
    assert await gate.audit_synthesis_prose(snap, ok_prose) == []

    bad_prose = "Headcount is 999 engineers; see https://forged.example.org/data."
    tickets = await gate.audit_synthesis_prose(snap, bad_prose)
    classes = {t.defect_class for t in tickets}
    assert DefectClass.UNSOURCED_FIGURE in classes
    assert DefectClass.CITATION_FORGERY in classes


@pytest.mark.asyncio
async def test_det_gate_build_mode_allows_design_defaults_checks_syntax_and_catches_fake_ids() -> (
    None
):
    """In build mode, [DESIGN_DEFAULT] & inline code pass, syntax errors fail, and fabricated E_* IDs still fail."""
    from tests.fakes import FakeSandbox

    gate = DeterministicGate(FakeSandbox())
    snap = GraphSnapshot(
        run_id="run_build_gate",
        prompt_facts=[PromptFactNode(id="P1", quote="Build an HTML5 Canvas Snake game.")],
    )
    ok_draft = (
        "Snake tick interval is `150ms` with 20px grid spacing [DESIGN_DEFAULT].\n\n"
        "```html\n<canvas id='c' width='400'></canvas>\n<script>const tick = 150;</script>\n```\n"
    )
    delta_ok = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        claims=[
            ClaimNode(
                id="C1",
                text="Snake tick is 150ms [DESIGN_DEFAULT] in single HTML file.",
                epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
                owner_agent="spec_1",
            )
        ],
    )
    # Build mode passes clean design defaults and inline backtick code.
    assert (
        await gate.audit_submission(snap, delta_ok, ok_draft, "spec_1", verification_mode="build")
        == []
    )
    # Epistemic mode STILL rejects ungrounded 150ms / 20px even with [DESIGN_DEFAULT].
    ep_tickets = await gate.audit_submission(
        snap, delta_ok, ok_draft, "spec_1", verification_mode="epistemic"
    )
    assert any(t.defect_class == DefectClass.UNSOURCED_FIGURE for t in ep_tickets)

    # Fabricated E_sbx_1 / E_file_1 are ALWAYS caught in build mode too.
    fake_draft = "Built Snake with speed 150ms [DESIGN_DEFAULT] verified via E_sbx_1 and E_file_1."
    forged_tickets = await gate.audit_submission(
        snap, delta_ok, fake_draft, "spec_1", verification_mode="build"
    )
    assert any("E_sbx_1" in t.concrete_evidence for t in forged_tickets)
    assert any("E_file_1" in t.concrete_evidence for t in forged_tickets)

    # 0-LLM syntax check catches broken Python / unclosed HTML <script> in build mode.
    bad_syntax_draft = (
        "```python\ndef broken(:\n    pass\n```\n```html\n<script>const x = 1;\n```\n"
    )
    syn_tickets = await gate.audit_submission(
        snap,
        GraphDelta(agent_id="spec_1", task_id="T1"),
        bad_syntax_draft,
        "spec_1",
        verification_mode="build",
    )
    assert len(syn_tickets) == 2
    assert all(t.defect_class == DefectClass.CONSTRAINT_VIOLATION for t in syn_tickets)
