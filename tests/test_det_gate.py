"""Tests for Task 7: Stage 3A DeterministicGate, NumericMatcher, URL forgery, constraints, and hesitation."""

from __future__ import annotations

from pathlib import Path

import pytest

from chain_of_command.agents.det_gate import DeterministicGate, NumericMatcher
from chain_of_command.contracts import DeterministicGateProtocol
from chain_of_command.graph.models import (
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
