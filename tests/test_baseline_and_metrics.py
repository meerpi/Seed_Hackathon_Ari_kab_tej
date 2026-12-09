"""Tests for Task 10: Fair SingleAgentBaseline and SymmetricComparator (`eval/metrics.py`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal

import pytest

from chain_of_command.agents.baseline import SingleAgentBaseline
from chain_of_command.config import resolve_config
from chain_of_command.contracts import BaselineRunnerProtocol, ComparatorProtocol
from chain_of_command.eval.metrics import SymmetricComparator
from chain_of_command.graph.models import (
    ClaimNode,
    EpistemicTier,
    EvidenceNode,
    EvidenceSourceType,
    FigureNode,
    FigureOrigin,
    GraphSnapshot,
    RunState,
    RunStatus,
)
from chain_of_command.graph.store import RunStore
from tests.fakes import FakeLLMClient


def test_task10_classes_satisfy_frozen_protocols(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "proto.db")
    try:
        baseline = SingleAgentBaseline(cfg, store)
        comparator = SymmetricComparator()
        assert isinstance(baseline, BaselineRunnerProtocol)
        assert isinstance(comparator, ComparatorProtocol)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_single_agent_baseline_react_tools_sandbox_and_patch_apply(tmp_path: Path) -> None:
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    data_file = ws_dir / "budget.txt"
    data_file.write_text("base_cost=75000\nextra_cost=50000\n", encoding="utf-8")

    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "COC_LLM_MODEL": "gpt-4.1-mini",
            "OPENAI_API_KEY": "sk-test",
        }
    )
    store = RunStore(tmp_path / "baseline.db")
    try:
        llm = FakeLLMClient(
            [
                json.dumps({"tool": "list_files", "args": {}}),
                json.dumps(
                    {
                        "tool": "read_file",
                        "args": {"path": "budget.txt", "start_line": 1, "end_line": 10},
                    }
                ),
                json.dumps({"tool": "python_sandbox", "args": {"code": "print(75000 + 50000)"}}),
                json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {
                            "path": "summary.txt",
                            "new_content": "total=125000\n",
                        },
                    }
                ),
                json.dumps(
                    {
                        "final_answer": (
                            "Total cost is $125,000 from base $75,000 plus $50,000. "
                            "[KNOWLEDGE_GAP] Future tax rates are not provided."
                        )
                    }
                ),
            ]
        )
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=8)
        result = await baseline.run(
            "Read budget.txt, compute total cost, and write summary.txt.",
            run_id="base_run_1",
            workspace_path=ws_dir,
            apply_patches=True,
        )

        assert result.run_id == "base_run_1"
        assert result.status.run_type == "baseline"
        assert result.status.state == RunState.COMPLETED
        assert result.status.llm_calls == 5
        assert "$125,000" in result.final_answer
        assert result.applied_patches == ["summary.txt"]
        assert (ws_dir / "summary.txt").read_text(encoding="utf-8") == "total=125000\n"

        source_types = {e.source_type for e in result.evidence}
        assert EvidenceSourceType.FILE in source_types
        assert EvidenceSourceType.PYTHON_SANDBOX in source_types

        stored_status = store.get_run_status("base_run_1")
        assert stored_status is not None
        assert stored_status.run_type == "baseline"
        assert stored_status.state == RunState.COMPLETED

        # apply_patches=False leaves workspace disk untouched
        llm_stage_only = FakeLLMClient(
            [
                json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "summary.txt", "new_content": "SHOULD_NOT_APPLY\n"},
                    }
                ),
                json.dumps({"final_answer": "Staged only."}),
            ]
        )
        b2 = SingleAgentBaseline(cfg, store, llm_client=llm_stage_only)
        res2 = await b2.run(
            "Stage update without applying.",
            run_id="base_stage_only",
            workspace_path=ws_dir,
            apply_patches=False,
        )
        assert res2.applied_patches == []
        assert (ws_dir / "summary.txt").read_text(encoding="utf-8") == "total=125000\n"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_baseline_cancellation_persists_cancelled_status(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "cancel.db")

    class _SlowLLM(FakeLLMClient):
        async def complete(self, messages, **kwargs):  # type: ignore[override] # reason: test stub
            await asyncio.sleep(5)
            return await super().complete(messages, **kwargs)

    try:
        baseline = SingleAgentBaseline(cfg, store, llm_client=_SlowLLM())
        task = asyncio.create_task(baseline.run("Slow prompt", run_id="base_cancel"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        st = store.get_run_status("base_cancel")
        assert st is not None
        assert st.state == RunState.CANCELLED
    finally:
        store.close()


@pytest.mark.asyncio
async def test_symmetric_comparator_avoids_scadg_privilege_and_maps_blind_judge(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "compare.db")
    try:
        prompt = "Revenue grew fourteen percent to $1.2 million. External benchmark is unknown."
        # Team run has internal SCADG FigureNode(88%) that is NOT backed by prompt or EvidenceNode!
        # SymmetricComparator MUST inspect BOTH outputs strictly against prompt + EvidenceNodes only.
        store.create_run(
            RunStatus(
                run_id="team_1",
                run_type="team",
                state=RunState.COMPLETED,
                profile="slm",
                model="Qwen/Qwen3-8B",
                llm_calls=4,
                input_tokens=200,
                output_tokens=80,
            ),
            prompt,
        )
        store.save_graph_snapshot(
            GraphSnapshot(
                run_id="team_1",
                evidence=[
                    EvidenceNode(
                        id="E1",
                        source_type=EvidenceSourceType.PYTHON_SANDBOX,
                        locator="sandbox://1",
                        quote_or_stdout="14.285714%",
                    )
                ],
                figures=[
                    FigureNode(
                        id="F_internal_only",
                        entity="x",
                        metric="secret_gain",
                        value=88.0,
                        raw_text="88%",
                        unit="%",
                        origin=FigureOrigin.COMPUTED,
                        source_ids=["E_missing"],
                    )
                ],
                claims=[
                    ClaimNode(
                        id="C_internal",
                        text="Internal claim",
                        epistemic_tier=EpistemicTier.COMPUTED,
                        owner_agent="spec_1",
                    )
                ],
            )
        )
        store.append_event(
            "team_1",
            "run_completed",
            {
                "final_answer": (
                    "Revenue reached $1,200,000 (14% growth, 14.3% margin), with an unbacked 88% claim. "
                    "[KNOWLEDGE_GAP] External benchmark missing."
                )
            },
        )

        store.create_run(
            RunStatus(
                run_id="base_1",
                run_type="baseline",
                state=RunState.COMPLETED,
                profile="slm",
                model="Qwen/Qwen3-8B",
                llm_calls=2,
                input_tokens=120,
                output_tokens=60,
            ),
            prompt,
        )
        store.save_graph_snapshot(
            GraphSnapshot(
                run_id="base_1",
                evidence=[
                    EvidenceNode(
                        id="E_b1",
                        source_type=EvidenceSourceType.WEB_SEARCH,
                        locator="ddg://q",
                        url="https://verified.example.org/doc",
                        quote_or_stdout="Verified URL https://verified.example.org/doc",
                    )
                ],
            )
        )
        store.append_event(
            "base_1",
            "run_completed",
            {
                "final_answer": (
                    "Revenue reached $1,200,000 (14% growth). "
                    "See https://forged.example.invalid/report and 34.7% lift."
                )
            },
        )

        comp = SymmetricComparator()
        report = comp.compare_runs("team_1", "base_1", store)

        # Team's $1,200,000, 14%, and 14.3% (half-ULP of 14.285714%) match; ONLY 88% is unbacked!
        assert report.team.unbacked_figures == ["88%"]
        assert report.team.unbacked_figures_count == 1
        assert report.team.gap_markers >= 1

        # Baseline's 34.7% is unbacked AND forged URL is flagged
        assert report.baseline.unbacked_figures == ["34.7%"]
        assert report.baseline.unverified_urls_count == 1
        assert report.baseline.gap_markers == 0

        # Test blind_judge seed randomization & mapping back to team / baseline / tie
        seeds = [
            (s, comp.build_anonymized_pair("TeamText", "BaseText", seed=s)[0]) for s in range(20)
        ]
        seed_team_first = next(s for s, m in seeds if m["A"] == "team")
        seed_base_first = next(s for s, m in seeds if m["A"] == "baseline")

        # When Response A == team and judge picks "A" -> winner is "team"
        judge_pick_a = FakeLLMClient([json.dumps({"winner": "A", "rationale": "Better grounded."})])
        winner1, rat1 = await comp.blind_judge(
            prompt, "TeamText spec_1", "BaseText", judge_pick_a, seed=seed_team_first
        )
        assert winner1 == "team"
        assert "Better grounded" in rat1
        # Verify worker identity scrubbed before sending to judge
        assert "spec_1" not in judge_pick_a.calls[0]["messages"][1]["content"]

        # When Response A == baseline and judge picks "A" -> winner is "baseline"
        judge_pick_a2 = FakeLLMClient([json.dumps({"winner": "A", "rationale": "Clearer."})])
        winner2, _ = await comp.blind_judge(
            prompt, "TeamText", "BaseText", judge_pick_a2, seed=seed_base_first
        )
        assert winner2 == "baseline"

        # Tie verdict
        judge_tie = FakeLLMClient([json.dumps({"winner": "TIE", "rationale": "Equivalent."})])
        winner3, _ = await comp.blind_judge(prompt, "TeamText", "BaseText", judge_tie, seed=42)
        assert winner3 == "tie"

        # Dual-order position-bias check: bias toward Response A in both orders cancels to "tie"
        biased_judge = FakeLLMClient(
            [
                json.dumps({"winner": "A", "rationale": "First shown is better."}),
                json.dumps({"winner": "A", "rationale": "First shown is better."}),
            ]
        )
        winner_biased, rationale_biased = await comp.blind_judge(
            prompt, "TeamText", "BaseText", biased_judge, seed=seed_team_first, dual_order=True
        )
        assert winner_biased == "tie"
        assert "Pass1" in rationale_biased and "Pass2" in rationale_biased

        # Dual-order agreement when Team wins in both flipped orders
        consistent_judge = FakeLLMClient(
            [
                json.dumps({"winner": "A", "rationale": "Team grounded."}),
                json.dumps({"winner": "B", "rationale": "Team still grounded when swapped."}),
            ]
        )
        winner_team, _ = await comp.blind_judge(
            prompt, "TeamText", "BaseText", consistent_judge, seed=seed_team_first, dual_order=True
        )
        assert winner_team == "team"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_baseline_offline_web_rejection_and_staged_patch_no_apply(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws_stage"
    ws_dir.mkdir()
    target = ws_dir / "config.json"
    target.write_text('{"timeout_ms": 500}\n', encoding="utf-8")

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    assert cfg.enable_web_search is False
    store = RunStore(tmp_path / "base_stage.db")
    try:
        llm = FakeLLMClient(
            [
                json.dumps({"tool": "search_files", "args": {"pattern": "timeout_ms"}}),
                json.dumps({"tool": "web_search", "args": {"query": "live docs"}}),
                json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "config.json", "new_content": '{"timeout_ms": 1500}\n'},
                    }
                ),
                json.dumps({"final_answer": "Found timeout_ms=500; staged 1500ms patch only."}),
            ]
        )
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=6)
        res = await baseline.run(
            "Inspect timeout_ms and propose patch without applying.",
            run_id="base_no_apply",
            workspace_path=ws_dir,
            apply_patches=False,
        )
        assert res.applied_patches == []
        # Disk remains untouched when apply_patches=False
        assert target.read_text(encoding="utf-8") == '{"timeout_ms": 500}\n'
        snap = store.load_graph_snapshot("base_no_apply")
        assert snap is not None and len(snap.patches) == 1 and snap.patches[0].applied is False
        # Confirm offline web_search produced Tool error in observed message history
        tool_msgs = [m["content"] for m in llm.calls[2]["messages"] if "Tool error" in m["content"]]
        assert len(tool_msgs) == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_baseline_max_turns_never_exceeds_budget(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "max_turns.db")
    try:
        # Even if model emits a tool request on final turn, llm_calls must stay <= max_turns.
        llm = FakeLLMClient(
            [
                json.dumps({"tool": "python_sandbox", "args": {"code": "print(42)"}}),
                json.dumps({"final_answer": "Should never execute a second LLM call."}),
            ]
        )
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=1)
        res = await baseline.run("Compute something cleanly.", run_id="base_turn1")
        assert len(llm.calls) == 1
        assert res.status.llm_calls == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_blind_judge_regex_fallback_negation_and_dual_mention_safe() -> None:
    from chain_of_command.eval.metrics import _parse_judge_payload

    negated = "Response A is less accurate than Response B. Therefore Response B is superior."
    choice, _rationale = _parse_judge_payload(negated, None)
    assert choice == "TIE"

    explicit = "Both were reviewed.\nFinal Winner: B\nMore concise."
    choice_b, _ = _parse_judge_payload(explicit, None)
    assert choice_b == "B"

    comp = SymmetricComparator()
    judge = FakeLLMClient([negated])
    seeds = [(s, comp.build_anonymized_pair("T", "B", seed=s)[0]) for s in range(20)]
    seed_team_first = next(s for s, m in seeds if m["A"] == "team")
    winner, _ = await comp.blind_judge("Prompt", "Team", "Base", judge, seed=seed_team_first)
    assert winner == "tie"


@pytest.mark.asyncio
async def test_baseline_retries_empty_response_and_handles_tool_calls_batch(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "retry_batch.db")
    try:
        llm = FakeLLMClient(
            [
                "",
                json.dumps(
                    {
                        "tool_calls": [
                            {"name": "python_sandbox", "arguments": {"code": "print(6 * 7)"}},
                            {"tool": "python_sandbox", "args": {"code": "print(100 + 23)"}},
                        ]
                    }
                ),
                json.dumps({"final_answer": "Computed 42 and 123."}),
            ]
        )
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=5)
        res = await baseline.run("Compute 6*7 and 100+23.", run_id="base_retry_batch")
        assert res.status.state == RunState.COMPLETED
        assert res.status.llm_calls == 3
        assert "42" in res.final_answer and "123" in res.final_answer
        assert (
            len([e for e in res.evidence if e.source_type == EvidenceSourceType.PYTHON_SANDBOX])
            == 2
        )
    finally:
        store.close()


def test_scrub_blind_output_and_unscaled_non_currency_table_matching() -> None:
    import chain_of_command.eval as eval_pkg
    import chain_of_command.eval.metrics as metrics_mod
    from chain_of_command.observatory._shared import scrub_blind_output

    assert not hasattr(eval_pkg, "load_run_final_answer")
    assert not hasattr(metrics_mod, "load_run_final_answer")

    raw = (
        "agent_1 confirmed 117.1875 MiB/min [SOURCE_VERIFIED] (E_sbx_9f2a, F_T1_1), "
        "C_T1_2, E_file_1_ab12, E_web_77, D_1, K_budget. "
        "[PARAMETRIC_VERIFIED] [PARAMETRIC_PROPOSED] [CONDITIONAL_ON A_1] [CONDITIONAL_BRANCH]"
    )
    scrubbed = scrub_blind_output(raw)
    assert "117.1875 MiB/min" in scrubbed
    for leaked in (
        "agent_1",
        "E_sbx_9f2a",
        "F_T1_1",
        "C_T1_2",
        "E_file_1_ab12",
        "E_web_77",
        "D_1",
        "K_budget",
        "SOURCE_VERIFIED",
        "PARAMETRIC_VERIFIED",
        "PARAMETRIC_PROPOSED",
        "CONDITIONAL_ON",
        "CONDITIONAL_BRANCH",
        ",.",
    ):
        assert leaked not in scrubbed

    comp = SymmetricComparator()
    prompt = "WAL throughput is 117.1875 MiB/min under a $1.2M budget."
    ok_metrics = comp.analyze_prose(
        prompt,
        "| Metric | Value |\n|---|---|\n| WAL (MiB/min) | 117.1875 |\n",
        [],
        run_id="t_tbl",
    )
    assert ok_metrics.unbacked_figures_count == 0

    bad_currency = comp.analyze_prose(prompt, "Budget is $1.2 total.", [], run_id="t_cur")
    assert bad_currency.unbacked_figures == ["$1.2"]


@pytest.mark.asyncio
async def test_baseline_extract_tool_calls_whitelist_nested_json_args_and_empty_turn_cap(
    tmp_path: Path,
) -> None:
    # Whitelist rejects non-tool JSON objects with "name", unwraps nested function + JSON string args
    assert SingleAgentBaseline._extract_tool_calls({"name": "Project Alpha", "score": 9}) == []
    assert SingleAgentBaseline._extract_tool_calls({"tool": "rm_rf", "args": {}}) == []
    nested = {
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "python_sandbox",
                    "arguments": '{"code": "print(3 * 3)"}',
                },
            }
        ]
    }
    assert SingleAgentBaseline._extract_tool_calls(nested) == [
        ("python_sandbox", {"code": "print(3 * 3)"})
    ]

    # Empty retries count against turn so llm_calls never exceeds max_turns
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "empty_cap.db")
    try:
        llm = FakeLLMClient(["", "", "", ""])
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=2)
        res = await baseline.run("Empty response stress test", run_id="base_empty_cap")
        assert res.status.llm_calls == 2
        assert len(llm.calls) == 2
    finally:
        store.close()


@pytest.mark.asyncio
async def test_baseline_retries_malformed_tool_json_and_synthesizer_dedupes_repeat(
    tmp_path: Path,
) -> None:
    from chain_of_command.agents.synthesizer import _dedupe_repeated_pass

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "malformed_retry.db")
    try:
        malformed = '{"tool": "python_sandbox", "args": {"code": "print(\n1+1)"}}'
        llm = FakeLLMClient([malformed, '{"final_answer": "Verified summary complete."}'])
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=4)
        res = await baseline.run("Evaluate worker config", run_id="base_malformed_retry")
        assert res.final_answer == "Verified summary complete."
        assert res.status.llm_calls == 2
    finally:
        store.close()

    duplicated = (
        "## Worker Configuration Evaluation\n\n"
        "The configured pool handles steady load cleanly across four active workers "
        "once memory stays bounded and assumptions remain inferred.## Worker Configuration Evaluation\n\n"
        "The configured pool handles steady load cleanly across four active workers..."
    )
    deduped = _dedupe_repeated_pass(duplicated)
    assert deduped.count("## Worker Configuration Evaluation") == 1
    assert deduped.endswith("assumptions remain inferred.")


def test_symmetric_comparator_excludes_sandbox_urls_from_allowed_urls(tmp_path: Path) -> None:
    """compare_runs counts sandbox stdout numeric facts as backed, but excludes sandbox stdout URLs."""
    store = RunStore(tmp_path / "sbx_url.db")
    prompt = "Verify throughput benchmark."
    try:
        for rid, rtype in (
            ("team_sbx", "team"),
            ("base_sbx", "baseline"),
        ):
            run_kind: Literal["team", "baseline"] = "team" if rtype == "team" else "baseline"
            store.create_run(
                RunStatus(
                    run_id=rid,
                    run_type=run_kind,
                    state=RunState.COMPLETED,
                    profile="slm",
                    model="Qwen/Qwen3-8B",
                ),
                prompt,
            )
        store.save_graph_snapshot(
            GraphSnapshot(
                run_id="team_sbx",
                evidence=[
                    EvidenceNode(
                        id="E_sbx",
                        source_type=EvidenceSourceType.PYTHON_SANDBOX,
                        locator="sandbox://1",
                        quote_or_stdout="Printed https://sandbox-printed.invalid/report and 42 req/s.",
                    ),
                    EvidenceNode(
                        id="E_web",
                        source_type=EvidenceSourceType.WEB_SEARCH,
                        locator="ddg://q",
                        url="https://verified.example.org/spec",
                        quote_or_stdout="Spec URL",
                    ),
                ],
            )
        )
        store.append_event(
            "team_sbx",
            "run_completed",
            {
                "final_answer": (
                    "Measured 42 req/s per https://verified.example.org/spec; "
                    "ignoring https://sandbox-printed.invalid/report."
                )
            },
        )
        store.append_event(
            "base_sbx",
            "run_completed",
            {"final_answer": "[KNOWLEDGE_GAP] Insufficient verified data."},
        )

        report = SymmetricComparator().compare_runs("team_sbx", "base_sbx", store)
        assert report.team.unbacked_figures_count == 0
        assert report.team.unverified_urls_count == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_baseline_pseudo_tool_unwrap_continuation_and_blind_scrub(tmp_path: Path) -> None:
    """Verify baseline unwrapping, length continuation, GAP_MARKER_RE plural, and leak scrubbing."""
    from typing import Any

    from chain_of_command.agents.baseline import SingleAgentBaseline
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.synthesizer import Synthesizer
    from chain_of_command.config import get_profile_settings, resolve_config
    from chain_of_command.graph.models import LLMResponse
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.observatory._shared import GAP_MARKER_RE, scrub_blind_output
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox
    from tests.fakes import FakeLLMClient

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})

    class _SeqResponseLLM(FakeLLMClient):
        def __init__(self, items: list[LLMResponse]) -> None:
            super().__init__(["ok"])
            self._items = list(items)

        async def complete(  # type: ignore[override] # reason: return scripted LLMResponse objects with finish_reason
            self,
            messages: list[dict[str, str]],
            **kwargs: Any,
        ) -> LLMResponse:
            self.calls.append({"messages": messages, **kwargs})
            return self._items.pop(0) if len(self._items) > 1 else self._items[0]

    store = RunStore(tmp_path / "unwrap.db")
    try:
        wrapped = (
            'I now have all evidence.\n{"tool": "final_answer", '
            '"args": {"content": "Verified result is 42 req/s."}}'
        )
        b1 = SingleAgentBaseline(
            cfg,
            store,  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
            llm_client=FakeLLMClient([wrapped]),
            max_turns=3,
        )
        r1 = await b1.run("Report rate.", run_id="base_wrap_test")
        assert r1.final_answer == "Verified result is 42 req/s."

        trunc_llm = _SeqResponseLLM(
            [
                LLMResponse(text="Part 1 confirmed", finish_reason="length"),
                LLMResponse(text="and Part 2 finished.", finish_reason="stop"),
            ]
        )
        b2 = SingleAgentBaseline(
            cfg,
            store,  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
            llm_client=trunc_llm,
            max_turns=4,
        )
        r2 = await b2.run("Summarize plan.", run_id="base_cont_test")
        assert "Part 1 confirmed" in r2.final_answer and "and Part 2 finished." in r2.final_answer

        # Synthesizer continuation on finish_reason=length
        profile = get_profile_settings("standard")
        synth_llm = _SeqResponseLLM(
            [
                LLMResponse(text="First paragraph complete", finish_reason="length"),
                LLMResponse(text="Second paragraph concludes cleanly.", finish_reason="stop"),
            ]
        )
        sbx = PythonSandbox()
        try:
            synth = Synthesizer(
                synth_llm,
                PromptProjector("System"),
                DeterministicGate(sbx),
                BudgetGovernor(profile),
                profile,
            )
            ans, tickets = await synth.compile_final_answer(
                "System", GraphSnapshot(run_id="s_cont")
            )
            assert tickets == []
            assert (
                "First paragraph complete" in ans and "Second paragraph concludes cleanly." in ans
            )
        finally:
            sbx.cleanup_all()
    finally:
        store.close()

    assert GAP_MARKER_RE.search("## Knowledge Gaps\nRequires verification.") is not None
    dirty = (
        "Workstream 1 found throughput 42 req/s via peer-specialist tools (share_evidence, query_peer) "
        "(Evidence @E_sbx_1) (evidence ID ``) stored in SCADG."
    )
    scrubbed = scrub_blind_output(dirty)
    assert "42 req/s" in scrubbed
    for leak in ("Workstream", "share_evidence", "query_peer", "Evidence", "SCADG", "@E_sbx_1"):
        assert leak.lower() not in scrubbed.lower()

    trunc_wrapped = (
        'I have all {results} now.\n\n{"tool": "final_answer", "args": {"content": '
        '"# Executive Brief\\n\\nCritical threshold is 42 req/s under WAL ('
    )
    scrubbed_trunc = scrub_blind_output(trunc_wrapped)
    assert scrubbed_trunc.startswith("# Executive Brief\n\nCritical threshold is 42 req/s")
    assert '"tool"' not in scrubbed_trunc and '"final_answer"' not in scrubbed_trunc


@pytest.mark.asyncio
async def test_baseline_stage_file_edit_guards_missing_content_and_accepts_alias(
    tmp_path: Path,
) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "stage_guard.db")
    ws_dir = tmp_path / "ws_guard"
    ws_dir.mkdir()
    target = ws_dir / "keep.txt"
    target.write_text("PRESERVE_ME\n", encoding="utf-8")

    try:
        llm = FakeLLMClient(
            [
                # Omitted new_content must NOT silently overwrite keep.txt with ""
                json.dumps({"tool": "stage_file_edit", "args": {"path": "keep.txt"}}),
                # Empty python_sandbox code must return clear Tool error
                json.dumps({"tool": "python_sandbox", "args": {"code": "   "}}),
                # Common "content" alias should succeed cleanly
                json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "keep.txt", "content": "SAFE_ALIAS_EDIT\n"},
                    }
                ),
                json.dumps({"final_answer": "Updated keep.txt safely."}),
            ]
        )
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=6)
        res = await baseline.run(
            "Update keep.txt carefully.",
            run_id="base_stage_guard",
            workspace_path=ws_dir,
            apply_patches=True,
        )
        assert res.applied_patches == ["keep.txt"]
        assert target.read_text(encoding="utf-8") == "SAFE_ALIAS_EDIT\n"
    finally:
        store.close()


def test_synthesizer_dedupe_handles_glued_prose_restarts() -> None:
    from chain_of_command.agents.synthesizer import _dedupe_repeated_pass

    prose = (
        "The data pipeline processes 12,500 events per minute per shard across 4 shards. "
        "Multiplying yields 3,000,000 events per hour.\n\n"
        "**Knowledge gaps**\n"
        "- Peak memory retention limits require direct primary-source verification."
    )
    glued = (
        f"{prose}"
        "The data pipeline processes 12,500 events per minute per shard across 4 shards. "
        "Multiplying yields 3,000,000 events per hour.\n\n"
        "**Knowledge gaps**\n\n"
        "- Peak memory retention limits require direct primary-source verification."
    )
    assert _dedupe_repeated_pass(glued) == prose


def test_synthesizer_dedupe_strips_varied_title_on_repeated_section_and_includes_request() -> None:
    from chain_of_command.agents.synthesizer import _dedupe_repeated_pass

    body = (
        "## Layout Specifications\n\n"
        "Use a 4x5 grid with 70px touch targets, 8px spacing gaps, and 304px container width.\n"
        "Expose aria-label accessibility attributes for every control."
    )
    duplicated = f"# Widget Design\n\n{body}\n\n# Widget\n\n{body}"
    assert _dedupe_repeated_pass(duplicated) == f"# Widget Design\n\n{body}"


@pytest.mark.asyncio
async def test_synthesizer_receives_user_request_for_code_prompt(tmp_path: Path) -> None:
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.synthesizer import Synthesizer
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox

    seen_prompts: list[str] = []

    class _CaptureLLM(FakeLLMClient):
        async def complete(self, messages, **kwargs):  # type: ignore[override] # reason: thin test spy capturing prompt text
            seen_prompts.append("\n".join(str(m.get("content", "")) for m in messages))
            return await super().complete(messages, **kwargs)

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        synth = Synthesizer(
            _CaptureLLM(
                ['Deliverable ready:\n\n```html\n<button aria-label="1">1</button>\n```\n']
            ),
            PromptProjector("System"),
            DeterministicGate(sbx),
            BudgetGovernor(cfg.profile),
            cfg.profile,
        )
        ans, tickets = await synth.compile_final_answer(
            "System",
            GraphSnapshot(run_id="s_req"),
            user_prompt="Create an interactive HTML widget.",
        )
        assert tickets == []
        assert "```html" in ans
        assert (
            seen_prompts and "USER_REQUEST:\nCreate an interactive HTML widget." in seen_prompts[0]
        )
    finally:
        sbx.cleanup_all()


@pytest.mark.asyncio
async def test_search_files_commits_evidence_on_empty_workspace_match(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "srch_ev.db")
    ws_dir = tmp_path / "ws_srch"
    ws_dir.mkdir()
    (ws_dir / "costs.txt").write_text("base=100\n", encoding="utf-8")
    try:
        llm = FakeLLMClient(
            [
                json.dumps({"tool": "search_files", "args": {"pattern": "q1_2027_rebate"}}),
                json.dumps({"final_answer": "No Q1 2027 rebate found in workspace."}),
            ]
        )
        baseline = SingleAgentBaseline(cfg, store, llm_client=llm, max_turns=4)
        res = await baseline.run(
            "Check for any Q1 2027 rebate in workspace.",
            run_id="base_srch_ev",
            workspace_path=ws_dir,
        )
        assert any(
            e.id.startswith("E_search_") and "0 matches" in e.quote_or_stdout for e in res.evidence
        )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_synthesizer_preserves_code_indentation_and_continuation_boundary() -> None:
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.synthesizer import Synthesizer, _scrub_agent_identities
    from chain_of_command.contracts import LLMResponse
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.numeric import NumericMatcher
    from chain_of_command.observatory._shared import compute_prose_stats
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox

    class _SplitLLM(FakeLLMClient):
        async def complete(self, messages, **kwargs):  # type: ignore[override] # reason: thin test fake testing length continuation
            idx = len(self.calls)
            await super().complete(messages, **kwargs)
            if idx == 0:
                return LLMResponse(
                    text="```html\n<style>\n  body { margin: 0; }\n  .calculator {\n    padding: 16px;\n  }\n</style>\n<script>\n  if (a) run();\n  else",
                    finish_reason="length",
                    input_tokens=10,
                    output_tokens=10,
                )
            if idx == 1:
                return LLMResponse(
                    text="else if (b) stop();\n",
                    finish_reason="stop",
                    input_tokens=5,
                    output_tokens=5,
                )
            return LLMResponse(
                text="</script>\n```",
                finish_reason="stop",
                input_tokens=5,
                output_tokens=5,
            )

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        synth = Synthesizer(
            _SplitLLM([]),
            PromptProjector("System"),
            DeterministicGate(sbx),
            BudgetGovernor(cfg.profile),
            cfg.profile,
        )
        ans, tickets = await synth.compile_final_answer(
            "System",
            GraphSnapshot(run_id="s_code_indent"),
            blind_output=True,
            user_prompt="Create an HTML widget.",
        )
        assert tickets == []
        assert "}\n  .calculator {" in ans
        assert "    padding: 16px;" in ans
        assert "else if (b) stop();" in ans
        assert "else\nelse if" not in ans
        stats = compute_prose_stats(
            NumericMatcher(), "Create widget", ans, [], run_id="s_code_indent"
        )
        assert stats["unbacked_figures_count"] == 0
        # Also ensure prose scrubbing keeps prose clean outside code blocks.
        scrubbed = _scrub_agent_identities(
            "spec_1 built it.\n\n```css\n  .box { margin: 8px; }\n```", GraphSnapshot(run_id="s")
        )
        assert "  .box { margin: 8px; }" in scrubbed
        from chain_of_command.observatory._shared import scrub_blind_output

        blind_code = scrub_blind_output(
            "spec_1 verified it.\n\n```html\n<style>\n  .calc { width: 304px; }\n</style>\n```"
        )
        assert "```html\n<style>\n  .calc { width: 304px; }\n</style>\n```" in blind_code
    finally:
        sbx.cleanup_all()


@pytest.mark.asyncio
async def test_specialist_unwraps_double_brace_expr_in_compute_hydration() -> None:
    from chain_of_command.agents.specialist import SpecialistRunner
    from chain_of_command.graph.models import TaskNode
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox
    from chain_of_command.tools.web_search import WebTools
    from chain_of_command.tools.workspace import WorkspaceTools
    from tests.fakes import FakeMessageBus, FakeSCADG

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    scadg = FakeSCADG("run_expr_unwrap")
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        spec = SpecialistRunner(
            FakeLLMClient([]),
            scadg,
            FakeMessageBus(),
            WorkspaceTools(None, scadg),
            sbx,
            WebTools(),
            BudgetGovernor(cfg.profile),
            cfg.profile,
            run_id="run_expr_unwrap",
        )
        task = TaskNode(
            task_id="T1",
            title="Count",
            objective="Count buttons",
            meta_skill="quantitative_modeler",
            assigned_agent="spec_1",
        )
        hydrated, err = await spec._hydrate_computed_payload(
            {
                "compute": {"digit_count": "10", "op_count": "7"},
                "delta": {
                    "figures": [
                        {
                            "id": "F_T1_1",
                            "entity": "calc",
                            "metric": "digits",
                            "value": 10.0,
                            "expr": "{{digit_count}}",
                        }
                    ]
                },
            },
            task,
            allow_retry=True,
        )
        assert err is None
        fig = hydrated["delta"]["figures"][0]
        assert fig["value"] == 10.0
        assert any(s.startswith("E_sbx_") for s in fig["source_ids"])
    finally:
        sbx.cleanup_all()


@pytest.mark.asyncio
async def test_audit_hardening_baseline_unknown_tool_continuation_and_rolled_back_metrics(
    tmp_path: Path,
) -> None:
    """Verify rolled-back patches report 0 applied, unknown tool JSON retries cleanly, and split continuation re-parses."""
    from datetime import UTC, datetime

    from chain_of_command.graph.models import RunState, RunStatus

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "base_audit.db")
    try:
        # 1. Unknown tool JSON on non-final turn triggers corrective retry instead of leaking raw JSON.
        llm_unknown = FakeLLMClient(
            [
                json.dumps({"tool": "made_up_tool", "args": {}}),
                json.dumps({"final_answer": "Clean final synthesis."}),
            ]
        )
        base_unknown = SingleAgentBaseline(cfg, store, llm_client=llm_unknown, max_turns=3)
        res_u = await base_unknown.run("Summarize safely.", run_id="base_unk_1")
        assert res_u.final_answer == "Clean final synthesis."
        assert len(llm_unknown.calls) == 2

        # 2. Final-turn raw tool JSON never leaks raw JSON and obeys max_turns=1.
        llm_final = FakeLLMClient(
            [json.dumps({"tool": "python_sandbox", "args": {"code": "print(1)"}})]
        )
        base_final = SingleAgentBaseline(cfg, store, llm_client=llm_final, max_turns=1)
        res_f = await base_final.run("Compute.", run_id="base_fin_1")
        assert '"tool"' not in res_f.final_answer
        assert len(llm_final.calls) == 1

        # 3. Rolled-back patches report applied_patches_count == 0 even if patch_backups rows remain.
        rid = "run_rolled_back_metrics"
        st = RunStatus(
            run_id=rid,
            run_type="team",
            state=RunState.COMPLETED,
            profile=cfg.profile.name,
            model=cfg.endpoint.model,
            progress=1.0,
            finished_at=datetime.now(UTC),
        )
        store.create_run(st, "Test prompt")
        from chain_of_command.eval.metrics import extract_run_artifacts
        from chain_of_command.graph.models import PatchBackup

        store.save_patch_backups(
            [
                PatchBackup(
                    run_id=rid, relative_path="a.py", existed_before=True, previous_content="orig"
                )
            ]
        )
        store.append_event(
            rid,
            "run_completed",
            {"run_type": "team", "final_answer": "Done.", "applied_patches": []},
        )
        store.append_event(rid, "patches_rolled_back", {"paths": ["a.py"]})
        _p, _a, _e, meta = extract_run_artifacts(rid, store)
        assert meta.applied_patches_count == 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_synthesizer_build_mode_passthrough_skips_llm_redecode() -> None:
    """Single-task verified build code passes Stage 3A directly with zero redundant LLM synthesis calls."""
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.synthesizer import Synthesizer
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        llm = FakeLLMClient(["Should never be called."])
        synth = Synthesizer(
            llm,
            PromptProjector("CONST"),
            DeterministicGate(sbx),
            BudgetGovernor(cfg.profile),
            cfg.profile,
        )
        verified_snake = (
            "Loop speed is 150ms [DESIGN_DEFAULT].\n\n"
            "```html\n<canvas id='g' width='400' height='400'></canvas>"
            "<script>const tickMs = 150;</script>\n```"
        )
        ans, tickets = await synth.compile_final_answer(
            "[STATIC PREFIX A]\nCONST\n\n[STATIC PREFIX B]\nUSER_PROMPT: Snake",
            GraphSnapshot(run_id="run_snake_pt"),
            user_prompt="Create a Snake game.",
            verification_mode="build",
            verified_draft=verified_snake,
        )
        assert tickets == []
        assert llm.calls == []
        assert "<canvas id='g'" in ans
    finally:
        sbx.cleanup_all()
