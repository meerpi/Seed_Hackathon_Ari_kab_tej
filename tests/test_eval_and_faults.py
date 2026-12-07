"""Tests for Task 13: Colab Pro vLLM notebook, fault-injection suite, and 5-world eval runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from chain_of_command import cli
from chain_of_command.config import RuntimeConfig, resolve_config
from chain_of_command.graph.models import (
    BaselineResult,
    EvidenceNode,
    EvidenceSourceType,
    GraphSnapshot,
    RunResult,
    RunState,
    RunStatus,
)
from chain_of_command.graph.store import RunStore
from eval.fault_injection.suite import run_fault_injection_suite
from eval.runner import (
    DEFAULT_FIXTURES_DIR,
    load_world_specs,
    run_5_world_eval,
)
from tests.fakes import FakeLLMClient


def _dir_checksums(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


@pytest.mark.asyncio
async def test_fault_injection_suite_catches_all_four_cases_zero_loops(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "faults.db")
    try:
        report = await run_fault_injection_suite(store)
        assert report.total_cases == 4
        assert report.caught_cases == 4
        assert report.unsupported_leaked == 0
        assert report.contradictions_leaked == 0
        assert report.infinite_loops == 0
        assert report.passed is True
        assert len(store.list_runs()) == 4
    finally:
        store.close()


def test_five_unrelated_worlds_and_colab_notebook() -> None:
    worlds = load_world_specs()
    assert len(worlds) == 5
    domains = {w.domain for w in worlds}
    assert len(domains) == 5
    world_ids = {w.world_id for w in worlds}
    assert world_ids == {
        "world1_clinical",
        "world2_municipal",
        "world3_outage",
        "world4_contract",
        "world5_supply_chain",
    }
    assert (DEFAULT_FIXTURES_DIR / "world3_outage" / "incident.log").exists()
    assert (DEFAULT_FIXTURES_DIR / "world4_contract" / "policy_rules.json").exists()

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_vllm_server.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    nb_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "--enable-prefix-caching" in nb_source
    assert "cloudflared" in nb_source
    assert "configure_model" in nb_source


class _MutatingTeamStub:
    """Stub team runner that mutates its cloned workspace to prove fixture isolation."""

    def __init__(self, cfg: RuntimeConfig, store: RunStore) -> None:
        self._cfg = cfg
        self._store = store

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        workspace_path: Path | None = None,
        apply_patches: bool = True,
        blind_output: bool = True,
        progress_cb: Any = None,
    ) -> RunResult:
        rid = run_id or "team_eval"
        if workspace_path is not None and apply_patches:
            (workspace_path / "team_mutation.txt").write_text("mutated-by-team\n", encoding="utf-8")

        return RunResult(
            run_id=rid,
            status=RunStatus(
                run_id=rid,
                run_type="team",
                state=RunState.COMPLETED,
                profile=self._cfg.profile.name,
                model=self._cfg.endpoint.model,
                progress=1.0,
                phase="completed",
                llm_calls=4,
                input_tokens=100,
                output_tokens=60,
            ),
            final_answer="[KNOWLEDGE_GAP] Grounded strictly in prompt and workspace evidence.",
            snapshot=GraphSnapshot(
                run_id=rid,
                evidence=[
                    EvidenceNode(
                        id="E1",
                        source_type=EvidenceSourceType.FILE,
                        locator="workspace",
                        quote_or_stdout="verified",
                    )
                ],
            ),
            blind_output=blind_output,
        )


class _MutatingBaselineStub:
    """Stub baseline runner verifying workspace isolation from Team & committed fixtures."""

    def __init__(self, cfg: RuntimeConfig, store: RunStore) -> None:
        self._cfg = cfg
        self._store = store

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        workspace_path: Path | None = None,
        apply_patches: bool = True,
    ) -> BaselineResult:
        rid = run_id or "base_eval"
        if workspace_path is not None:
            # Baseline MUST NOT see team_mutation.txt from Team's isolated clone!
            assert not (workspace_path / "team_mutation.txt").exists()
            (workspace_path / "base_mutation.txt").write_text("mutated-by-base\n", encoding="utf-8")

        return BaselineResult(
            run_id=rid,
            status=RunStatus(
                run_id=rid,
                run_type="baseline",
                state=RunState.COMPLETED,
                profile=self._cfg.profile.name,
                model=self._cfg.endpoint.model,
                progress=1.0,
                phase="completed",
                llm_calls=2,
                input_tokens=80,
                output_tokens=40,
            ),
            final_answer="Baseline summary with unbacked 91.5% estimate.",
            evidence=[],
        )


@pytest.mark.asyncio
async def test_5_world_eval_clones_fixtures_without_mutation_and_writes_reports(
    tmp_path: Path,
) -> None:
    before_hashes = _dir_checksums(DEFAULT_FIXTURES_DIR)
    store = RunStore(tmp_path / "eval.db")
    out_dir = tmp_path / "reports"
    team_cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "vllm",
            "COC_LLM_MODEL": "Qwen/Qwen3-8B",
            "COC_LLM_BASE_URL": "https://demo.trycloudflare.com/v1",
        }
    )
    goliath_cfg = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "COC_LLM_MODEL": "gpt-4.1", "OPENAI_API_KEY": "sk-test"}
    )
    judge_llm = FakeLLMClient([json.dumps({"winner": "A", "rationale": "Better grounded."})] * 10)

    try:
        summary = await run_5_world_eval(
            store,
            team_config=team_cfg,
            goliath_config=goliath_cfg,
            judge_llm=judge_llm,
            orchestrator_factory=lambda c, s: _MutatingTeamStub(c, s),  # type: ignore[arg-type,return-value] # reason: RunStore satisfies RunStoreProtocol
            baseline_factory=lambda c, s: _MutatingBaselineStub(c, s),  # type: ignore[arg-type,return-value] # reason: RunStore satisfies RunStoreProtocol
            output_dir=out_dir,
            seed=42,
        )

        assert summary.worlds_count == 5
        assert summary.judged_worlds == 5
        assert summary.team_model == "Qwen/Qwen3-8B"
        assert summary.baseline_model == "gpt-4.1"
        assert summary.team_unsupported_rate == 0.0
        assert summary.baseline_unsupported_rate > 0.0
        assert summary.team_gap_rate == 1.0
        assert (out_dir / "eval_summary.json").exists()
        assert (out_dir / "eval_summary.md").exists()

        # Committed fixtures must remain 100% clean and untouched
        assert _dir_checksums(DEFAULT_FIXTURES_DIR) == before_hashes
    finally:
        store.close()


def test_cli_eval_fault_injection_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(
        ["eval", "--fault-injection", "--json", "--data-dir", str(tmp_path / "cli_coc")]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fault_injection"]["passed"] is True
    assert payload["fault_injection"]["caught_cases"] == 4


@pytest.mark.asyncio
async def test_eval_real_baseline_succeeds_when_team_config_has_workspace_root(
    tmp_path: Path,
) -> None:
    from chain_of_command.agents.baseline import SingleAgentBaseline

    other_root = tmp_path / "configured_server_root"
    other_root.mkdir()
    cfg = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"},
        tool_args={"workspace_root": str(other_root)},
    )
    store = RunStore(tmp_path / "real_eval.db")
    base_llm = FakeLLMClient(
        [
            json.dumps(
                {
                    "tool": "read_file",
                    "args": {"path": "incident.log", "start_line": 1, "end_line": 20},
                }
            ),
            json.dumps(
                {"final_answer": "[KNOWLEDGE_GAP] Inspected incident.log in cloned fixture."}
            ),
        ]
    )
    try:
        summary = await run_5_world_eval(
            store,
            team_config=cfg,
            orchestrator_factory=lambda c, s: _MutatingTeamStub(c, s),  # type: ignore[arg-type,return-value] # reason: RunStore satisfies RunStoreProtocol
            baseline_factory=lambda c, s: SingleAgentBaseline(c, s, llm_client=base_llm),
            world_ids=["world3_outage"],
        )
        assert summary.worlds_count == 1
        assert summary.baseline_contradiction_rate is None
        assert len(base_llm.calls) == 2
        base_status = store.get_run_status(summary.results[0].baseline_run_id)
        base_snap = store.load_graph_snapshot(summary.results[0].baseline_run_id)
        assert base_status is not None and base_status.state == RunState.COMPLETED
        assert base_snap is not None and len(base_snap.evidence) >= 1
        assert summary.results[0].baseline_metrics.gap_markers >= 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_eval_runner_sets_per_world_workspace_root_none_for_fixtureless_worlds(
    tmp_path: Path,
) -> None:
    cfg = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"},
        tool_args={"workspace_root": str(tmp_path)},
    )
    store = RunStore(tmp_path / "per_world_ws.db")
    recorded_roots: list[tuple[str, Path | None]] = []

    def _team_factory(c: RuntimeConfig, s: Any) -> _MutatingTeamStub:
        recorded_roots.append(("team", c.workspace_root))
        return _MutatingTeamStub(c, s)

    def _base_factory(c: RuntimeConfig, s: Any) -> _MutatingBaselineStub:
        recorded_roots.append(("base", c.workspace_root))
        return _MutatingBaselineStub(c, s)

    try:
        summary = await run_5_world_eval(
            store,
            team_config=cfg,
            orchestrator_factory=_team_factory,  # type: ignore[arg-type] # reason: stub satisfies OrchestratorProtocol
            baseline_factory=_base_factory,  # type: ignore[arg-type] # reason: stub satisfies BaselineRunnerProtocol
            world_ids=["world1_clinical", "world3_outage"],
        )
        assert summary.worlds_count == 2
        # world1_clinical has no fixture -> both team & baseline receive workspace_root=None
        assert recorded_roots[0] == ("team", None)
        assert recorded_roots[1] == ("base", None)
        # world3_outage has fixture -> team & baseline receive distinct cloned workspace_roots
        team_w3 = recorded_roots[2][1]
        base_w3 = recorded_roots[3][1]
        assert team_w3 is not None and base_w3 is not None
        assert team_w3 != base_w3
    finally:
        store.close()


@pytest.mark.asyncio
async def test_eval_runner_active_contradictions_and_custom_baseline_evidence(
    tmp_path: Path,
) -> None:
    """Resolved CONTRADICTS edges are excluded from team_contradictions and custom BaselineResult.evidence persists."""
    from chain_of_command.graph.models import (
        ClaimNode,
        EdgeType,
        EpistemicTier,
        GraphEdge,
        NodeStatus,
    )

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "eval_active_edges.db")

    class _EdgeTeamStub(_MutatingTeamStub):
        async def run(
            self,
            prompt: str,
            *,
            run_id: str | None = None,
            workspace_path: Path | None = None,
            apply_patches: bool = True,
            blind_output: bool = True,
            progress_cb: Any = None,
        ) -> RunResult:
            res = await super().run(
                prompt,
                run_id=run_id,
                workspace_path=workspace_path,
                apply_patches=apply_patches,
                blind_output=blind_output,
                progress_cb=progress_cb,
            )
            snap = GraphSnapshot(
                run_id=res.run_id,
                claims=[
                    ClaimNode(
                        id="C_win",
                        text="Active verified claim.",
                        epistemic_tier=EpistemicTier.DERIVED,
                        owner_agent="spec_1",
                        status=NodeStatus.VERIFIED,
                    ),
                    ClaimNode(
                        id="C_old",
                        text="Rejected claim.",
                        epistemic_tier=EpistemicTier.DERIVED,
                        owner_agent="spec_2",
                        status=NodeStatus.REJECTED,
                    ),
                    ClaimNode(
                        id="C_act1",
                        text="Open conflict 1.",
                        epistemic_tier=EpistemicTier.DERIVED,
                        owner_agent="spec_1",
                        status=NodeStatus.DISPUTED,
                    ),
                    ClaimNode(
                        id="C_act2",
                        text="Open conflict 2.",
                        epistemic_tier=EpistemicTier.DERIVED,
                        owner_agent="spec_2",
                        status=NodeStatus.DISPUTED,
                    ),
                ],
                edges=[
                    GraphEdge(
                        source_id="C_win",
                        target_id="C_old",
                        edge_type=EdgeType.CONTRADICTS,
                        reason="Resolved in favor of C_win.",
                    ),
                    GraphEdge(
                        source_id="C_act1",
                        target_id="C_act2",
                        edge_type=EdgeType.CONTRADICTS,
                        reason="Still active contradiction.",
                    ),
                ],
            )
            return res.model_copy(update={"snapshot": snap})

    class _EvBaseStub(_MutatingBaselineStub):
        async def run(
            self,
            prompt: str,
            *,
            run_id: str | None = None,
            workspace_path: Path | None = None,
            apply_patches: bool = True,
        ) -> BaselineResult:
            res = await super().run(
                prompt,
                run_id=run_id,
                workspace_path=workspace_path,
                apply_patches=apply_patches,
            )
            return res.model_copy(
                update={
                    "final_answer": "Verified metric is 77 req/s.",
                    "evidence": [
                        EvidenceNode(
                            id="E_custom_base",
                            source_type=EvidenceSourceType.FILE,
                            locator="custom.txt",
                            quote_or_stdout="Benchmark: 77 req/s.",
                        )
                    ],
                }
            )

    try:
        summary = await run_5_world_eval(
            store,
            team_config=cfg,
            orchestrator_factory=lambda c, s: _EdgeTeamStub(c, s),  # type: ignore[arg-type,return-value] # reason: RunStore satisfies RunStoreProtocol
            baseline_factory=lambda c, s: _EvBaseStub(c, s),  # type: ignore[arg-type,return-value] # reason: RunStore satisfies RunStoreProtocol
            world_ids=["world1_clinical"],
        )
        assert summary.worlds_count == 1
        assert summary.results[0].team_contradictions == 1
        assert summary.results[0].baseline_metrics.unbacked_figures_count == 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_run_5_world_eval_rejects_unknown_world_id(tmp_path: Path) -> None:
    """Filtering --world by an unknown world ID must fail loudly instead of returning 0 worlds."""
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "bad_world.db")
    try:
        with pytest.raises(ValueError, match="Unknown --world id"):
            await run_5_world_eval(
                store,
                team_config=cfg,
                world_ids=["nonexistent_world"],
            )
    finally:
        store.close()
