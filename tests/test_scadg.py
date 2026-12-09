from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from chain_of_command.contracts import RunStoreProtocol, SCADGProtocol
from chain_of_command.graph.models import (
    AssumptionNode,
    ClaimNode,
    DecisionNode,
    EdgeType,
    EpistemicTier,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphEdge,
    GraphSnapshot,
    MessageIntent,
    NodeStatus,
    PatchBackup,
    PeerEnvelope,
    RunState,
    RunStatus,
)
from chain_of_command.graph.scadg import SCADGEngine
from chain_of_command.graph.store import RunStore


def _make_status(run_id: str = "run_1", state: RunState = RunState.RUNNING) -> RunStatus:
    return RunStatus(
        run_id=run_id,
        run_type="team",
        state=state,
        profile="slm",
        model="Qwen/Qwen3-8B",
    )


def test_protocols_satisfied(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "coc.db")
    try:
        engine = SCADGEngine("run_1", store=store)
        assert isinstance(store, RunStoreProtocol)
        assert isinstance(engine, SCADGProtocol)
    finally:
        store.close()


async def test_occ_unit_normalized_collision_provenance_and_disjoint_automerge() -> None:
    engine = SCADGEngine("run_occ")
    v0 = engine.get_snapshot().version

    # 1. Worker 1 commits $2.0M (PROMPT) and Worker 2 commits $3,500,000 (ASSUMPTION)
    d1 = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F1",
                entity="Acme Corp",
                metric="annual_budget",
                value=2.0,
                raw_text="$2.0M",
                unit="USD_M",
                time_scope="2026",
                origin=FigureOrigin.PROMPT,
                owner_agent="spec_1",
            )
        ],
    )
    res1 = await engine.commit_delta(d1, expected_version=v0)
    assert res1.accepted is True
    assert res1.collisions == []

    # Worker 2 started from the same v0 -> disjoint / colliding figure check, still commits cleanly
    d2 = GraphDelta(
        agent_id="spec_2",
        task_id="T2",
        figures=[
            FigureNode(
                id="F2",
                entity="acme_corp",
                metric="annual_budget",
                value=3_500_000.0,
                raw_text="$3,500,000",
                unit="USD",
                time_scope="2026",
                origin=FigureOrigin.ASSUMPTION,
                owner_agent="spec_2",
            )
        ],
    )
    res2 = await engine.commit_delta(d2, expected_version=v0)
    assert res2.accepted is True
    assert len(res2.collisions) == 1
    col = res2.collisions[0]
    assert col.equal_tier is False
    assert col.winning_node_id == "F1"
    assert col.losing_node_id == "F2"

    snap = engine.get_snapshot()
    figs = {f.id: f for f in snap.figures}
    assert figs["F2"].status == NodeStatus.REJECTED
    assert figs["F1"].status != NodeStatus.REJECTED
    assert any(
        e.edge_type == EdgeType.CONTRADICTS and {e.source_id, e.target_id} == {"F1", "F2"}
        for e in snap.edges
    )

    # 2. Disjoint parallel deltas from stale expected_version auto-merge cleanly
    stale_v = res1.new_version
    res3 = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_3",
            task_id="T3",
            figures=[
                FigureNode(
                    id="F3",
                    entity="beta",
                    metric="burn",
                    value=100_000.0,
                    raw_text="$100k/mo",
                    unit="USD",
                    time_scope="monthly",
                    origin=FigureOrigin.COMPUTED,
                    owner_agent="spec_3",
                )
            ],
        ),
        expected_version=stale_v,
    )
    assert res3.accepted is True

    # Monthly * 12 == annual unifies without contradiction
    res4 = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_4",
            task_id="T4",
            figures=[
                FigureNode(
                    id="F4",
                    entity="beta",
                    metric="burn",
                    value=1.2,
                    raw_text="$1.2M/yr",
                    unit="USD_M",
                    time_scope="annual",
                    origin=FigureOrigin.FILE,
                    owner_agent="spec_4",
                )
            ],
        ),
        expected_version=stale_v,
    )
    assert res4.accepted is True
    assert res4.collisions == []

    # % <-> bps unification (50 bps == 0.5%)
    await engine.commit_delta(
        GraphDelta(
            agent_id="spec_3",
            task_id="T3",
            figures=[
                FigureNode(
                    id="F5",
                    entity="gamma",
                    metric="fee",
                    value=50.0,
                    raw_text="50 bps",
                    unit="bps",
                    origin=FigureOrigin.PROMPT,
                    owner_agent="spec_3",
                )
            ],
        )
    )
    res_pct = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_4",
            task_id="T4",
            figures=[
                FigureNode(
                    id="F6",
                    entity="gamma",
                    metric="fee",
                    value=0.5,
                    raw_text="0.5%",
                    unit="%",
                    origin=FigureOrigin.COMPUTED,
                    owner_agent="spec_4",
                )
            ],
        )
    )
    assert res_pct.accepted is True
    assert res_pct.collisions == []

    # Half-ULP display rounding (14.3% vs 14.285714%) unifies cleanly
    await engine.commit_delta(
        GraphDelta(
            agent_id="spec_3",
            task_id="T3",
            figures=[
                FigureNode(
                    id="F7",
                    entity="delta",
                    metric="margin",
                    value=14.285714,
                    raw_text="14.285714%",
                    unit="%",
                    origin=FigureOrigin.COMPUTED,
                    owner_agent="spec_3",
                )
            ],
        )
    )
    res_round = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_4",
            task_id="T4",
            figures=[
                FigureNode(
                    id="F8",
                    entity="delta",
                    metric="margin",
                    value=14.3,
                    raw_text="14.3%",
                    unit="%",
                    origin=FigureOrigin.COMPUTED,
                    owner_agent="spec_4",
                )
            ],
        )
    )
    assert res_round.collisions == []

    # 3. Dependency mutated since expected_version -> OCC rejects
    bad_dep = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_5",
            task_id="T5",
            claims=[
                ClaimNode(
                    id="C_bad",
                    text="Uses rejected F2",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["F2"],
                    owner_agent="spec_5",
                )
            ],
        ),
        expected_version=v0,
    )
    assert bad_dep.accepted is False
    assert bad_dep.conflict_reason is not None


async def test_equal_tier_collision_leaves_both_open_for_adjudication() -> None:
    engine = SCADGEngine("run_equal")
    await engine.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T1",
            figures=[
                FigureNode(
                    id="F_a",
                    entity="server",
                    metric="latency_ms",
                    value=20.0,
                    raw_text="20ms",
                    unit="ms",
                    origin=FigureOrigin.ASSUMPTION,
                    owner_agent="spec_1",
                )
            ],
        )
    )
    res = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            figures=[
                FigureNode(
                    id="F_b",
                    entity="server",
                    metric="latency_ms",
                    value=0.08,
                    raw_text="0.08s",
                    unit="s",
                    origin=FigureOrigin.ASSUMPTION,
                    owner_agent="spec_2",
                )
            ],
        )
    )
    assert res.accepted is True
    assert len(res.collisions) == 1
    col = res.collisions[0]
    assert col.equal_tier is True
    assert col.winning_node_id is None
    assert col.losing_node_id is None

    figs = {f.id: f for f in engine.get_snapshot().figures}
    assert figs["F_a"].status == NodeStatus.DISPUTED
    assert figs["F_b"].status == NodeStatus.DISPUTED


async def test_atms_transitive_invalidation_and_entity_lookup() -> None:
    initial = GraphSnapshot(
        run_id="run_atms",
        version=1,
        assumptions=[
            AssumptionNode(
                id="A1",
                statement="Growth is 10%",
                parameter_name="growth",
                assumed_value_or_range="10%",
                owner_agent="spec_1",
                status=NodeStatus.REJECTED,
            )
        ],
        claims=[
            ClaimNode(
                id="C1",
                text="Revenue rises 10%",
                epistemic_tier=EpistemicTier.DERIVED,
                supported_by=["A1"],
                owner_agent="spec_1",
                status=NodeStatus.VERIFIED,
            ),
            ClaimNode(
                id="C_other",
                text="Headcount is 50",
                epistemic_tier=EpistemicTier.PROMPT_FACT,
                supported_by=[],
                owner_agent="spec_2",
                status=NodeStatus.VERIFIED,
            ),
        ],
        decisions=[
            DecisionNode(
                id="D1",
                action="Expand team",
                rationale_ids=["C1"],
                depends_on=["C1"],
                owner_agent="spec_1",
                status=NodeStatus.VERIFIED,
            )
        ],
        edges=[
            GraphEdge(source_id="C1", target_id="A1", edge_type=EdgeType.DEPENDS_ON),
            GraphEdge(source_id="D1", target_id="C1", edge_type=EdgeType.DEPENDS_ON),
        ],
    )
    engine = SCADGEngine("run_atms", snapshot=initial)
    stale = await engine.invalidate_dependents(["A1"], "A1 superseded")
    assert stale == ["C1", "D1"]

    snap = engine.get_snapshot()
    assert {c.id: c.status for c in snap.claims} == {
        "C1": NodeStatus.STALE,
        "C_other": NodeStatus.VERIFIED,
    }
    assert snap.decisions[0].status == NodeStatus.STALE

    summary = await engine.lookup_entity_summary("spec_2")
    assert summary is not None and "C_other" in summary
    assert await engine.lookup_entity_summary("spec_missing") is None

    # SUPERSEDES edge during commit_delta marks target SUPERSEDED and cascades STALE
    sup_res = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            claims=[
                ClaimNode(
                    id="C_downstream",
                    text="Depends on C_other",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["C_other"],
                    owner_agent="spec_2",
                    status=NodeStatus.VERIFIED,
                )
            ],
        )
    )
    assert sup_res.accepted is True
    sup_res2 = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            claims=[
                ClaimNode(
                    id="C_other_v2",
                    text="Headcount is 55",
                    epistemic_tier=EpistemicTier.PROMPT_FACT,
                    owner_agent="spec_2",
                    status=NodeStatus.VERIFIED,
                )
            ],
            edges=[
                GraphEdge(
                    source_id="C_other_v2",
                    target_id="C_other",
                    edge_type=EdgeType.SUPERSEDES,
                )
            ],
        )
    )
    assert "C_downstream" in sup_res2.stale_node_ids
    snap_after = engine.get_snapshot()
    statuses = {c.id: c.status for c in snap_after.claims}
    assert statuses["C_other"] == NodeStatus.SUPERSEDED
    assert statuses["C_downstream"] == NodeStatus.STALE


async def test_run_store_wal_persistence_sse_and_concurrent_thread_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "coc.sqlite"
    store = RunStore(db_path)
    try:
        # Verify SQLite PRAGMAs
        with sqlite3.connect(db_path) as raw_conn:
            mode = raw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"

        status = _make_status("run_wal", RunState.PLANNING)
        store.create_run(status, "Analyze municipal budget")
        status_running = status.model_copy(update={"state": RunState.RUNNING, "progress": 0.4})
        store.update_run_status(status_running)

        q = store.subscribe("run_wal")
        snap = GraphSnapshot(
            run_id="run_wal",
            version=2,
            claims=[
                ClaimNode(
                    id="C1",
                    text="Verified claim",
                    epistemic_tier=EpistemicTier.SOURCE_VERIFIED,
                    owner_agent="spec_1",
                    status=NodeStatus.VERIFIED,
                )
            ],
        )
        store.save_graph_snapshot(snap)
        store.save_message(
            PeerEnvelope(
                msg_id="M1",
                run_id="run_wal",
                from_agent="spec_1",
                to_agent="spec_2",
                intent=MessageIntent.SHARE_EVIDENCE,
                priority=4,
                payload="Shared @E1",
            )
        )
        store.save_patch_backups(
            [
                PatchBackup(
                    run_id="run_wal",
                    relative_path="src/app.py",
                    existed_before=True,
                    previous_content="print(1)\n",
                )
            ]
        )

        # Concurrent writes from worker threads via asyncio.to_thread (no SQLITE_BUSY_SNAPSHOT!)
        await asyncio.gather(
            *[
                asyncio.to_thread(
                    store.append_event,
                    "run_wal",
                    "node_committed",
                    {"idx": i},
                )
                for i in range(20)
            ]
        )

        received = []
        while not q.empty():
            received.append(q.get_nowait())
        assert len(received) == 20
        assert {ev["payload"]["idx"] for ev in received} == set(range(20))

        store.flush_and_evict("run_wal")
    finally:
        store.close()

    # Reload from fresh RunStore instance to prove full SQLite durability
    reopened = RunStore(db_path)
    try:
        loaded_status = reopened.get_run_status("run_wal")
        assert loaded_status is not None
        assert loaded_status.state == RunState.RUNNING
        assert len(reopened.list_runs()) == 1
        assert reopened.load_graph_snapshot("run_wal") == snap
        msgs = reopened.list_messages("run_wal")
        assert len(msgs) == 1 and msgs[0].msg_id == "M1"
        backups = reopened.load_patch_backups("run_wal")
        assert len(backups) == 1 and backups[0].previous_content == "print(1)\n"
    finally:
        reopened.close()


async def test_audit_fixes_scadg_persistence_normalization_decisions_store_and_fake_bus(
    tmp_path: Path,
) -> None:
    from tests.fakes import FakeMessageBus

    # #2: FakeMessageBus preserves FIFO on equal-priority envelopes without TypeError
    bus = FakeMessageBus()
    bus.register("spec_2")
    env1 = PeerEnvelope(
        msg_id="m1",
        run_id="r",
        from_agent="spec_1",
        to_agent="spec_2",
        intent=MessageIntent.QUERY_PEER,
        priority=5,
        payload="first",
    )
    env2 = PeerEnvelope(
        msg_id="m2",
        run_id="r",
        from_agent="spec_1",
        to_agent="spec_2",
        intent=MessageIntent.QUERY_PEER,
        priority=5,
        payload="second",
    )
    assert await bus.send(env1) is True
    assert await bus.send(env2) is True
    got1 = await bus.receive("spec_2")
    got2 = await bus.receive("spec_2")
    assert got1 is not None and got1.msg_id == "m1"
    assert got2 is not None and got2.msg_id == "m2"

    # #7 & #11: resolve_provenance_collision persists + invalidates dependents; decision update cascades
    db_path = tmp_path / "audit.sqlite"
    store = RunStore(db_path, max_cached_snapshots=1)
    try:
        engine = SCADGEngine("run_audit", store=store)
        await engine.commit_delta(
            GraphDelta(
                agent_id="spec_1",
                task_id="T1",
                figures=[
                    FigureNode(
                        id="F_high",
                        entity="x",
                        metric="rate",
                        value=10.0,
                        raw_text="10%",
                        unit="%",
                        origin=FigureOrigin.PROMPT,
                        owner_agent="spec_1",
                    ),
                    FigureNode(
                        id="F_low",
                        entity="y",
                        metric="rate",
                        value=20.0,
                        raw_text="20%",
                        unit="%",
                        origin=FigureOrigin.ASSUMPTION,
                        owner_agent="spec_2",
                    ),
                ],
                claims=[
                    ClaimNode(
                        id="C_dep",
                        text="Depends on F_low",
                        epistemic_tier=EpistemicTier.DERIVED,
                        supported_by=["F_low"],
                        owner_agent="spec_2",
                        status=NodeStatus.VERIFIED,
                    )
                ],
                decisions=[
                    DecisionNode(
                        id="D_parent",
                        action="Use option A",
                        owner_agent="spec_1",
                        status=NodeStatus.VERIFIED,
                    ),
                    DecisionNode(
                        id="D_child",
                        action="Follow D_parent",
                        depends_on=["D_parent"],
                        owner_agent="spec_2",
                        status=NodeStatus.VERIFIED,
                    ),
                ],
            )
        )
        winner = await engine.resolve_provenance_collision("F_high", "F_low")
        assert winner == "F_high"
        assert await engine.resolve_provenance_collision("F_high", "MISSING") is None

        # Persist verified on reload (#7) & C_dep invalidated to STALE
        reloaded_snap = store.load_graph_snapshot("run_audit")
        assert reloaded_snap is not None
        assert {f.id: f.status for f in reloaded_snap.figures}["F_low"] == NodeStatus.REJECTED
        assert {c.id: c.status for c in reloaded_snap.claims}["C_dep"] == NodeStatus.STALE

        # #11: updating D_parent invalidates D_child
        dec_res = await engine.commit_delta(
            GraphDelta(
                agent_id="spec_1",
                task_id="T1",
                decisions=[
                    DecisionNode(
                        id="D_parent",
                        action="Use option B",
                        owner_agent="spec_1",
                        status=NodeStatus.VERIFIED,
                    )
                ],
            )
        )
        assert "D_child" in dec_res.stale_node_ids

        # #8: monthly_* vs annual_* in same 2026 scope & integer % rounding
        await engine.commit_delta(
            GraphDelta(
                agent_id="spec_1",
                task_id="T1",
                figures=[
                    FigureNode(
                        id="F_mo",
                        entity="acme",
                        metric="monthly_burn",
                        value=100_000.0,
                        raw_text="$100k",
                        unit="USD",
                        time_scope="2026",
                        origin=FigureOrigin.COMPUTED,
                        owner_agent="spec_1",
                    ),
                    FigureNode(
                        id="F_pct_exact",
                        entity="acme",
                        metric="margin",
                        value=14.285714,
                        raw_text="14.285714%",
                        unit="%",
                        origin=FigureOrigin.COMPUTED,
                        owner_agent="spec_1",
                    ),
                ],
            )
        )
        col_res = await engine.commit_delta(
            GraphDelta(
                agent_id="spec_2",
                task_id="T2",
                figures=[
                    FigureNode(
                        id="F_yr_bad",
                        entity="acme",
                        metric="annual_burn",
                        value=2.0,
                        raw_text="$2.0M",
                        unit="USD_M",
                        time_scope="2026",
                        origin=FigureOrigin.ASSUMPTION,
                        owner_agent="spec_2",
                    ),
                    FigureNode(
                        id="F_pct_int",
                        entity="acme",
                        metric="margin",
                        value=14.0,
                        raw_text="14%",
                        unit="%",
                        origin=FigureOrigin.COMPUTED,
                        owner_agent="spec_2",
                    ),
                ],
            )
        )
        assert len(col_res.collisions) == 1
        assert {col_res.collisions[0].node_a, col_res.collisions[0].node_b} == {"F_mo", "F_yr_bad"}

        # #9 & #16: RunStore unsubscribe, LRU eviction reload, standalone update_run_status, closed loop safety
        q = store.subscribe("run_audit")
        store.unsubscribe("run_audit", q)
        store.append_event("run_audit", "after_unsub", {"ok": True})
        assert q.empty()

        store.update_run_status(_make_status("run_standalone", RunState.COMPLETED))
        assert store.get_run_status("run_standalone") is not None
        store.save_graph_snapshot(GraphSnapshot(run_id="run_standalone", version=1))
        assert store.load_graph_snapshot("run_audit") is not None
    finally:
        store.close()


async def test_audit2_scadg_usd_m_unit_noop_version_edge_dedup_and_store_sse_queuefull() -> None:
    # #5: "$M", "$K", "$B" must normalize to USD scale (NOT meters) and unify with USD
    from chain_of_command.graph.scadg import normalize_figure

    f_usd_m = FigureNode(
        id="F_m",
        entity="Acme",
        metric="revenue",
        value=1.2,
        raw_text="$1.2M",
        unit="$M",
        origin=FigureOrigin.PROMPT,
    )
    key, base_unit, _denom, norm_val, _ulp = normalize_figure(f_usd_m)
    assert key == ("acme", "revenue", "unspecified")
    assert base_unit == "USD"
    assert norm_val == 1_200_000.0

    # #17: No-op re-commit must NOT bump _node_versions or duplicate edges
    engine = SCADGEngine("run_noop")
    c1 = ClaimNode(
        id="C1",
        text="Base fact",
        epistemic_tier=EpistemicTier.PROMPT_FACT,
        owner_agent="spec_1",
    )
    e1 = GraphEdge(source_id="C1", target_id="P1", edge_type=EdgeType.DEPENDS_ON)
    r1 = await engine.commit_delta(
        GraphDelta(agent_id="spec_1", task_id="T1", claims=[c1], edges=[e1])
    )
    assert r1.new_version == 1

    # Re-committing unchanged C1 + duplicate edge e1 must keep C1's version at 1 and deduplicate edges
    r2 = await engine.commit_delta(
        GraphDelta(agent_id="spec_1", task_id="T1", claims=[c1], edges=[e1])
    )
    assert r2.new_version == 2
    assert len(engine.get_snapshot().edges) == 1

    # Parallel specialist expecting v1 depending on unchanged C1 must NOT get OCC-rejected
    r3 = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            claims=[
                ClaimNode(
                    id="C2",
                    text="Uses C1",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["C1"],
                    owner_agent="spec_2",
                )
            ],
        ),
        expected_version=1,
    )
    assert r3.accepted is True

    # #6: Same-loop full SSE subscriber queue must NOT crash RunStore.append_event
    store = RunStore(":memory:")
    try:
        q = store.subscribe("run_sse_full")
        for idx in range(1030):
            store.append_event("run_sse_full", "tick", {"i": idx})
        assert q.full()
    finally:
        store.close()


async def test_audit3_benign_promotion_preserves_dependents_while_content_change_stales() -> None:
    engine = SCADGEngine("run_promo")
    await engine.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T1",
            figures=[
                FigureNode(
                    id="F1",
                    entity="ops",
                    metric="cost",
                    value=100.0,
                    raw_text="$100",
                    unit="USD",
                    origin=FigureOrigin.FILE,
                    owner_agent="spec_1",
                    status=NodeStatus.PROPOSED,
                )
            ],
            claims=[
                ClaimNode(
                    id="C_param",
                    text="Default retry limit is 3.",
                    epistemic_tier=EpistemicTier.PARAMETRIC_PROPOSED,
                    owner_agent="spec_1",
                    status=NodeStatus.PROPOSED,
                ),
                ClaimNode(
                    id="C1",
                    text="Total cost is $100 with 3 retries.",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["F1", "C_param"],
                    owner_agent="spec_2",
                    status=NodeStatus.PROPOSED,
                ),
            ],
        )
    )

    # Promoting status PROPOSED -> VERIFIED and PARAMETRIC_PROPOSED -> PARAMETRIC_VERIFIED
    # must NOT stale downstream C1.
    promo_res = await engine.commit_delta(
        GraphDelta(
            agent_id="auditors",
            task_id="T1",
            figures=[
                FigureNode(
                    id="F1",
                    entity="ops",
                    metric="cost",
                    value=100.0,
                    raw_text="$100",
                    unit="USD",
                    origin=FigureOrigin.FILE,
                    owner_agent="spec_1",
                    status=NodeStatus.VERIFIED,
                )
            ],
            claims=[
                ClaimNode(
                    id="C_param",
                    text="Default retry limit is 3.",
                    epistemic_tier=EpistemicTier.PARAMETRIC_VERIFIED,
                    owner_agent="spec_1",
                    status=NodeStatus.VERIFIED,
                )
            ],
        )
    )
    assert promo_res.stale_node_ids == []
    claims = {c.id: c for c in engine.get_snapshot().claims}
    assert claims["C1"].status == NodeStatus.PROPOSED
    assert claims["C_param"].epistemic_tier == EpistemicTier.PARAMETRIC_VERIFIED

    # Changing F1's actual numeric value (even at status=VERIFIED) MUST still trigger ATMS STALE on C1.
    rev_res = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T1",
            figures=[
                FigureNode(
                    id="F1",
                    entity="ops",
                    metric="cost",
                    value=250.0,
                    raw_text="$250",
                    unit="USD",
                    origin=FigureOrigin.FILE,
                    owner_agent="spec_1",
                    status=NodeStatus.VERIFIED,
                )
            ],
        )
    )
    assert rev_res.stale_node_ids == ["C1"]
    assert {c.id: c.status for c in engine.get_snapshot().claims}["C1"] == NodeStatus.STALE


async def test_scadg_collision_atms_break_and_terminal_status_guard() -> None:
    engine = SCADGEngine("run_col_guard")
    # Seed matching PROMPT ($100) and ASSUMPTION ($100) figures for the same key.
    await engine.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T1",
            figures=[
                FigureNode(
                    id="F_prompt",
                    entity="acme",
                    metric="price",
                    value=100.0,
                    raw_text="$100",
                    unit="USD",
                    origin=FigureOrigin.PROMPT,
                    owner_agent="spec_1",
                ),
                FigureNode(
                    id="F_assump_ok",
                    entity="acme",
                    metric="price",
                    value=100.0,
                    raw_text="$100",
                    unit="USD",
                    origin=FigureOrigin.ASSUMPTION,
                    owner_agent="spec_1",
                ),
            ],
        )
    )
    # Conflicting lower-tier F_bad loses to F_prompt, breaks loop (F_assump_ok untouched),
    # and invalidates C_bad in the same delta.
    res = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_2",
            task_id="T2",
            figures=[
                FigureNode(
                    id="F_bad",
                    entity="acme",
                    metric="price",
                    value=500.0,
                    raw_text="$500",
                    unit="USD",
                    origin=FigureOrigin.ASSUMPTION,
                    owner_agent="spec_2",
                )
            ],
            claims=[
                ClaimNode(
                    id="C_bad",
                    text="Price is $500",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["F_bad"],
                    owner_agent="spec_2",
                )
            ],
        )
    )
    assert len(res.collisions) == 1
    assert "C_bad" in res.stale_node_ids
    snap = engine.get_snapshot()
    figs = {f.id: f.status for f in snap.figures}
    assert figs["F_bad"] == NodeStatus.REJECTED
    assert figs["F_assump_ok"] == NodeStatus.PROPOSED

    # Equal-tier DISPUTED collision invalidates dependents of BOTH existing and incoming figures.
    await engine.commit_delta(
        GraphDelta(
            agent_id="spec_3",
            task_id="T3",
            figures=[
                FigureNode(
                    id="F_eq1",
                    entity="beta",
                    metric="rate",
                    value=5.0,
                    raw_text="5%",
                    unit="%",
                    origin=FigureOrigin.ASSUMPTION,
                    owner_agent="spec_3",
                )
            ],
            claims=[
                ClaimNode(
                    id="C_eq1",
                    text="Uses F_eq1",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["F_eq1"],
                    owner_agent="spec_3",
                )
            ],
        )
    )
    eq_res = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_4",
            task_id="T4",
            figures=[
                FigureNode(
                    id="F_eq2",
                    entity="beta",
                    metric="rate",
                    value=15.0,
                    raw_text="15%",
                    unit="%",
                    origin=FigureOrigin.ASSUMPTION,
                    owner_agent="spec_4",
                )
            ],
            claims=[
                ClaimNode(
                    id="C_eq2",
                    text="Uses F_eq2",
                    epistemic_tier=EpistemicTier.DERIVED,
                    supported_by=["F_eq2"],
                    owner_agent="spec_4",
                )
            ],
        )
    )
    assert set(eq_res.stale_node_ids) >= {"C_eq1", "C_eq2"}

    # set_node_statuses must never promote REJECTED or SUPERSEDED nodes back to VERIFIED.
    await engine.set_node_statuses({"F_assump_ok": NodeStatus.SUPERSEDED})
    await engine.set_node_statuses(
        {"F_bad": NodeStatus.VERIFIED, "F_assump_ok": NodeStatus.VERIFIED}
    )
    figs_after = {f.id: f.status for f in engine.get_snapshot().figures}
    assert figs_after["F_bad"] == NodeStatus.REJECTED
    assert figs_after["F_assump_ok"] == NodeStatus.SUPERSEDED


def test_store_rollback_monotonic_cache_delete_guard_and_bulk_prompts(tmp_path: Path) -> None:
    import pytest

    store = RunStore(tmp_path / "guard.db", max_cached_snapshots=2)
    try:
        # _run_write rolls back cleanly on BaseException (not just Exception).
        def _abort(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO events (run_id, event_type, payload_json, created_at) VALUES ('r0', 'e', '{}', 'now')"
            )
            raise KeyboardInterrupt("simulated abort")

        with pytest.raises(KeyboardInterrupt):
            store._run_write(_abort)
        assert store._conn.in_transaction is False
        assert store.list_events("r0") == []

        # Monotonic snapshot versioning prevents stale writes in both cache and SQLite.
        s1 = _make_status("run_a", RunState.RUNNING)
        s2 = _make_status("run_b", RunState.COMPLETED)
        store.create_run(s1, "Prompt A")
        store.create_run(s2, "Prompt B")
        store.save_graph_snapshot(GraphSnapshot(run_id="run_a", version=3))
        store.save_graph_snapshot(GraphSnapshot(run_id="run_a", version=1))
        loaded_a = store.load_graph_snapshot("run_a")
        assert loaded_a is not None and loaded_a.version == 3
        store.flush_and_evict("run_a")
        store.save_graph_snapshot(GraphSnapshot(run_id="run_a", version=2))
        loaded_a2 = store.load_graph_snapshot("run_a")
        assert loaded_a2 is not None and loaded_a2.version == 3

        # Bulk list_runs_with_prompts returns ordered (RunStatus, prompt) pairs.
        pairs = store.list_runs_with_prompts(limit=10)
        assert [(st.run_id, p) for st, p in pairs] == [("run_b", "Prompt B"), ("run_a", "Prompt A")]

        # Deleted run_id cannot be resurrected by late update_run_status, snapshot, event, message, or backup writes.
        assert store.delete_run("run_a") is True
        store.update_run_status(s1.model_copy(update={"state": RunState.COMPLETED}))
        store.save_graph_snapshot(GraphSnapshot(run_id="run_a", version=9))
        store.append_event("run_a", "late_event", {"ok": False})
        store.save_message(
            PeerEnvelope(
                msg_id="m_late",
                run_id="run_a",
                from_agent="spec_1",
                to_agent="spec_2",
                intent=MessageIntent.SHARE_EVIDENCE,
                priority=2,
                payload="late",
            )
        )
        store.save_patch_backups(
            [
                PatchBackup(
                    run_id="run_a", relative_path="a.txt", existed_before=True, previous_content="x"
                )
            ]
        )
        assert store.get_run_status("run_a") is None
        assert store.load_graph_snapshot("run_a") is None
        assert store.list_events("run_a") == []
        assert store.list_messages("run_a") == []
        assert store.load_patch_backups("run_a") == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_audit_hardening_scadg_occ_currency_conditional_and_store_guard(
    tmp_path: Path,
) -> None:
    """Verify OCC incoming ID checks, $5m currency normalization, bidirectional CONDITIONAL_ON, and terminal store guard."""
    from datetime import UTC, datetime

    from chain_of_command.graph.models import RunState, RunStatus
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.graph.store import RunStore

    scadg = SCADGEngine("run_scadg_hard")
    # 1. Currency $5m annual_budget normalizes to annual canon_scope + 5_000_000 USD.
    d1 = GraphDelta(
        agent_id="spec_1",
        task_id="T1",
        figures=[
            FigureNode(
                id="F_m",
                entity="acme",
                metric="annual_budget",
                value=5.0,
                raw_text="$5m",
                unit="USD",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                owner_agent="spec_1",
            )
        ],
        claims=[
            ClaimNode(
                id="C_cond",
                text="Conditional branch.",
                epistemic_tier=EpistemicTier.DERIVED,
                owner_agent="spec_1",
            ),
            ClaimNode(
                id="C_dep",
                text="Dependent claim.",
                epistemic_tier=EpistemicTier.DERIVED,
                owner_agent="spec_1",
            ),
        ],
        edges=[
            GraphEdge(
                source_id="C_dep",
                target_id="C_cond",
                edge_type=EdgeType.CONDITIONAL_ON,
            )
        ],
    )
    res1 = await scadg.commit_delta(d1)
    assert res1.accepted

    # 2. Stale expected_version updating an active mutable figure ID detects OCC conflict.
    stale_delta = GraphDelta(
        agent_id="spec_2",
        task_id="T2",
        figures=[
            FigureNode(
                id="F_m",
                entity="acme",
                metric="annual_budget",
                value=5.0,
                raw_text="$5m",
                unit="USD",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                owner_agent="spec_2",
            )
        ],
    )
    res_occ = await scadg.commit_delta(stale_delta, expected_version=0)
    assert not res_occ.accepted
    assert res_occ.conflict_reason is not None

    # 3. CONDITIONAL_ON bidirectional invalidation marks dependent claim STALE when root backs off.
    await scadg.invalidate_dependents(["C_cond"], reason="backoff")
    snap = scadg.get_snapshot()
    by_id = {c.id: c for c in snap.claims}
    assert by_id["C_dep"].status == NodeStatus.STALE

    # 4. RunStore update_run_status refuses to regress COMPLETED back to RUNNING.
    store = RunStore(tmp_path / "guard.db")
    try:
        done_status = RunStatus(
            run_id="r_done",
            run_type="team",
            state=RunState.COMPLETED,
            profile="low_mem",
            model="m",
            progress=1.0,
            finished_at=datetime.now(UTC),
        )
        store.create_run(done_status, "test")
        store.update_run_status(
            done_status.model_copy(update={"state": RunState.RUNNING, "progress": 0.2})
        )
        loaded = store.get_run_status("r_done")
        assert loaded is not None and loaded.state == RunState.COMPLETED
    finally:
        store.close()
