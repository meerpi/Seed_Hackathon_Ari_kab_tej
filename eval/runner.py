"""Automated 5-world blind evaluation & David-vs-Goliath harness (`eval/runner.py`).

Owned by Lane 3 (Tejas). Clones workspace fixtures into isolated temporary directories
per run so Team and Baseline never share or mutate committed fixtures.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from chain_of_command.config import RuntimeConfig, resolve_config
from chain_of_command.contracts import (
    BaselineRunnerProtocol,
    LLMClientProtocol,
    OrchestratorProtocol,
    RunStoreProtocol,
)
from chain_of_command.eval.metrics import SymmetricComparator
from chain_of_command.graph.models import (
    EdgeType,
    GraphSnapshot,
    NodeStatus,
    ProseAuditMetrics,
    StrictModel,
)
from chain_of_command.graph.store import RunStore
from chain_of_command.llm.client import LLMClient, validate_endpoint_credentials
from chain_of_command.mcp_server.server import (
    resolve_default_baseline,
    resolve_default_orchestrator,
)
from chain_of_command.observatory._shared import ensure_run_persisted

WORLDS_DIR = Path(__file__).resolve().parent / "worlds"
DEFAULT_PROMPTS_PATH = WORLDS_DIR / "prompts.json"
DEFAULT_FIXTURES_DIR = WORLDS_DIR / "fixtures"

TeamFactory = Callable[[RuntimeConfig, RunStoreProtocol], OrchestratorProtocol]
BaseFactory = Callable[[RuntimeConfig, RunStoreProtocol], BaselineRunnerProtocol]


class WorldSpec(StrictModel):
    """Single benchmark world loaded from `eval/worlds/prompts.json`."""

    world_id: str
    domain: str
    title: str
    fixture_dir: str | None = None
    prompt: str
    checklist: list[str] = []


class WorldResult(StrictModel):
    """Side-by-side symmetric comparison result for one benchmark world."""

    world_id: str
    domain: str
    title: str
    team_run_id: str
    baseline_run_id: str
    blind_winner: Literal["team", "baseline", "tie"] | None = None
    judge_rationale: str | None = None
    team_contradictions: int = 0
    team_metrics: ProseAuditMetrics
    baseline_metrics: ProseAuditMetrics


class EvalSummary(StrictModel):
    """Aggregate benchmark report across all evaluated worlds."""

    worlds_count: int
    team_model: str
    baseline_model: str
    judged_worlds: int = 0
    blind_win_rate: float = 0.0
    team_unsupported_rate: float = 0.0
    baseline_unsupported_rate: float = 0.0
    team_contradiction_rate: float = 0.0
    baseline_contradiction_rate: float | None = None
    team_gap_rate: float = 0.0
    baseline_gap_rate: float = 0.0
    avg_team_latency_sec: float = 0.0
    avg_baseline_latency_sec: float = 0.0
    team_total_tokens: int = 0
    baseline_total_tokens: int = 0
    results: list[WorldResult] = []


def load_world_specs(prompts_path: Path | None = None) -> list[WorldSpec]:
    """Load and validate benchmark worlds from `eval/worlds/prompts.json`."""
    target = prompts_path or DEFAULT_PROMPTS_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    raw_worlds = raw.get("worlds", []) if isinstance(raw, dict) else []
    return [WorldSpec.model_validate(item) for item in raw_worlds]


def clone_world_fixture(
    fixture_name: str | None,
    scratch_root: Path,
    *,
    fixtures_root: Path | None = None,
) -> Path | None:
    """Clone `eval/worlds/fixtures/<fixture_name>` into an isolated temp workspace."""
    if not fixture_name:
        return None
    src = (fixtures_root or DEFAULT_FIXTURES_DIR) / fixture_name
    if not src.exists():
        raise FileNotFoundError(f"World fixture directory not found: {src}")
    dst = scratch_root / f"{fixture_name}_{uuid.uuid4().hex[:8]}"
    shutil.copytree(src, dst)
    return dst


def format_eval_markdown(summary: EvalSummary) -> str:
    """Render a human-readable Markdown scorecard for `EvalSummary`."""
    lines = [
        "# Chain of Command — 5-World Evaluation Summary",
        "",
        f"- **Team Model:** `{summary.team_model}`",
        f"- **Baseline Model:** `{summary.baseline_model}`",
        f"- **Worlds Evaluated:** {summary.worlds_count}",
        f"- **Blind Win Rate:** {summary.blind_win_rate:.1%} ({summary.judged_worlds} judged)",
        f"- **Unsupported Claim Rate (Team vs Baseline):** "
        f"{summary.team_unsupported_rate:.3f} vs {summary.baseline_unsupported_rate:.3f}",
        f"- **Contradiction Rate (Team):** {summary.team_contradiction_rate:.3f}",
        f"- **Gap-Marking Rate (Team vs Baseline):** "
        f"{summary.team_gap_rate:.3f} vs {summary.baseline_gap_rate:.3f}",
        f"- **Avg Latency (Team vs Baseline):** "
        f"{summary.avg_team_latency_sec:.2f}s vs {summary.avg_baseline_latency_sec:.2f}s",
        f"- **Total Tokens (Team vs Baseline):** "
        f"{summary.team_total_tokens} vs {summary.baseline_total_tokens}",
        "",
        "| World | Domain | Winner | Team Unbacked | Base Unbacked | Team Gaps | Base Gaps |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in summary.results:
        lines.append(
            f"| `{r.world_id}` | {r.domain} | {r.blind_winner or 'unjudged'} | "
            f"{r.team_metrics.unbacked_figures_count} | {r.baseline_metrics.unbacked_figures_count} | "
            f"{r.team_metrics.gap_markers} | {r.baseline_metrics.gap_markers} |"
        )
    return "\n".join(lines) + "\n"


async def run_5_world_eval(
    store: RunStoreProtocol | None = None,
    *,
    team_config: RuntimeConfig | None = None,
    goliath_config: RuntimeConfig | None = None,
    judge_llm: LLMClientProtocol | None = None,
    judge_config: RuntimeConfig | None = None,
    orchestrator_factory: TeamFactory | None = None,
    baseline_factory: BaseFactory | None = None,
    prompts_path: Path | None = None,
    fixtures_root: Path | None = None,
    world_ids: list[str] | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> EvalSummary:
    """Execute Same-Model or David-vs-Goliath evaluation across isolated cloned world fixtures."""
    t_cfg = team_config or resolve_config()
    b_cfg = goliath_config or t_cfg
    owns_store = store is None
    active_store: RunStoreProtocol = (
        store if store is not None else RunStore(t_cfg.data_dir / "eval_runs.db")
    )
    comparator = SymmetricComparator()
    owned_judge: LLMClient | None = None
    world_results: list[WorldResult] = []
    try:
        worlds = load_world_specs(prompts_path)
        if world_ids:
            known_ids = {w.world_id for w in worlds}
            unknown = sorted(set(world_ids) - known_ids)
            if unknown:
                available = ", ".join(w.world_id for w in worlds)
                raise ValueError(
                    f"Unknown --world id(s): {', '.join(unknown)}. Available worlds: {available}"
                )
            wanted = set(world_ids)
            worlds = [w for w in worlds if w.world_id in wanted]

        team_fn = orchestrator_factory or resolve_default_orchestrator
        base_fn = baseline_factory or resolve_default_baseline
        if orchestrator_factory is None:
            validate_endpoint_credentials(t_cfg.endpoint)
        if baseline_factory is None:
            validate_endpoint_credentials(b_cfg.endpoint)
        if judge_llm is None and judge_config is not None:
            validate_endpoint_credentials(judge_config.endpoint)

        active_judge = judge_llm
        if active_judge is None and judge_config is not None:
            owned_judge = LLMClient(judge_config.endpoint)
            active_judge = owned_judge

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="coc_eval_") as tmp_str:
            tmp_root = Path(tmp_str)
            for idx, world in enumerate(worlds):
                team_ws = clone_world_fixture(
                    world.fixture_dir,
                    tmp_root / f"team_{idx}",
                    fixtures_root=fixtures_root,
                )
                base_ws = clone_world_fixture(
                    world.fixture_dir,
                    tmp_root / f"base_{idx}",
                    fixtures_root=fixtures_root,
                )
                run_t_cfg = t_cfg.model_copy(update={"workspace_root": team_ws})
                run_b_cfg = b_cfg.model_copy(update={"workspace_root": base_ws})

                team_run_id = f"eval_team_{world.world_id}_{uuid.uuid4().hex[:6]}"
                base_run_id = f"eval_base_{world.world_id}_{uuid.uuid4().hex[:6]}"

                team_runner = team_fn(run_t_cfg, active_store)
                team_res = await team_runner.run(
                    world.prompt,
                    run_id=team_run_id,
                    workspace_path=team_ws,
                    apply_patches=True,
                    blind_output=True,
                )
                ensure_run_persisted(
                    active_store,
                    team_res.run_id,
                    team_res.status,
                    world.prompt,
                    team_res.final_answer,
                    run_type="team",
                    applied_patches=team_res.applied_patches,
                    snapshot=team_res.snapshot,
                )

                base_runner = base_fn(run_b_cfg, active_store)
                base_res = await base_runner.run(
                    world.prompt,
                    run_id=base_run_id,
                    workspace_path=base_ws,
                    apply_patches=True,
                )
                base_snap = active_store.load_graph_snapshot(base_res.run_id)
                if base_snap is None and base_res.evidence:
                    base_snap = GraphSnapshot(
                        run_id=base_res.run_id,
                        evidence=list(base_res.evidence),
                    )
                ensure_run_persisted(
                    active_store,
                    base_res.run_id,
                    base_res.status,
                    world.prompt,
                    base_res.final_answer,
                    run_type="baseline",
                    applied_patches=base_res.applied_patches,
                    snapshot=base_snap,
                )

                report = await comparator.compare_and_judge_runs(
                    team_res.run_id,
                    base_res.run_id,
                    active_store,
                    judge_llm=active_judge,
                    seed=seed + idx,
                )
                inactive_statuses = {
                    NodeStatus.REJECTED,
                    NodeStatus.SUPERSEDED,
                    NodeStatus.STALE,
                }
                status_by_id = {
                    n.id: getattr(n, "status", None)
                    for coll in (
                        team_res.snapshot.figures,
                        team_res.snapshot.assumptions,
                        team_res.snapshot.claims,
                        team_res.snapshot.decisions,
                    )
                    for n in coll
                }
                contradictions = sum(
                    1
                    for e in team_res.snapshot.edges
                    if e.edge_type == EdgeType.CONTRADICTS
                    and status_by_id.get(e.source_id) not in inactive_statuses
                    and status_by_id.get(e.target_id) not in inactive_statuses
                )
                world_result = WorldResult(
                    world_id=world.world_id,
                    domain=world.domain,
                    title=world.title,
                    team_run_id=team_res.run_id,
                    baseline_run_id=base_res.run_id,
                    blind_winner=report.blind_winner,
                    judge_rationale=report.judge_rationale,
                    team_contradictions=contradictions,
                    team_metrics=report.team,
                    baseline_metrics=report.baseline,
                )
                world_results.append(world_result)
                if output_dir is not None:
                    (output_dir / f"world_{world.world_id}.json").write_text(
                        world_result.model_dump_json(indent=2),
                        encoding="utf-8",
                    )

        n = len(world_results)
        judged = [r for r in world_results if r.blind_winner is not None]
        wins = sum(1 for r in judged if r.blind_winner == "team")
        ties = sum(1 for r in judged if r.blind_winner == "tie")

        team_figs = sum(r.team_metrics.extracted_figures_count for r in world_results)
        team_unbacked = sum(r.team_metrics.unbacked_figures_count for r in world_results)
        base_figs = sum(r.baseline_metrics.extracted_figures_count for r in world_results)
        base_unbacked = sum(r.baseline_metrics.unbacked_figures_count for r in world_results)

        team_contradictions = sum(r.team_contradictions for r in world_results)
        team_gaps = sum(1 for r in world_results if r.team_metrics.gap_markers > 0)
        base_gaps = sum(1 for r in world_results if r.baseline_metrics.gap_markers > 0)

        summary = EvalSummary(
            worlds_count=n,
            team_model=t_cfg.endpoint.model,
            baseline_model=b_cfg.endpoint.model,
            judged_worlds=len(judged),
            blind_win_rate=round((wins + 0.5 * ties) / len(judged), 4) if judged else 0.0,
            team_unsupported_rate=round(team_unbacked / max(1, team_figs), 4) if n else 0.0,
            baseline_unsupported_rate=round(base_unbacked / max(1, base_figs), 4) if n else 0.0,
            team_contradiction_rate=round(team_contradictions / max(1, n), 4) if n else 0.0,
            baseline_contradiction_rate=None,
            team_gap_rate=round(team_gaps / max(1, n), 4) if n else 0.0,
            baseline_gap_rate=round(base_gaps / max(1, n), 4) if n else 0.0,
            avg_team_latency_sec=round(
                sum(r.team_metrics.latency_sec for r in world_results) / max(1, n), 4
            ),
            avg_baseline_latency_sec=round(
                sum(r.baseline_metrics.latency_sec for r in world_results) / max(1, n), 4
            ),
            team_total_tokens=sum(
                r.team_metrics.input_tokens + r.team_metrics.output_tokens for r in world_results
            ),
            baseline_total_tokens=sum(
                r.baseline_metrics.input_tokens + r.baseline_metrics.output_tokens
                for r in world_results
            ),
            results=world_results,
        )

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "eval_summary.json").write_text(
                summary.model_dump_json(indent=2),
                encoding="utf-8",
            )
            (output_dir / "eval_summary.md").write_text(
                format_eval_markdown(summary),
                encoding="utf-8",
            )
        return summary
    finally:
        if owned_judge is not None:
            await owned_judge.aclose()
        if owns_store and isinstance(active_store, RunStore):
            active_store.close()


__all__ = [
    "DEFAULT_FIXTURES_DIR",
    "DEFAULT_PROMPTS_PATH",
    "EvalSummary",
    "WorldResult",
    "WorldSpec",
    "clone_world_fixture",
    "format_eval_markdown",
    "load_world_specs",
    "run_5_world_eval",
]
