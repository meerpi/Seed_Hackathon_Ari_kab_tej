"""Tests for Task 12: Read-only Starlette/SSE Observatory backend and 5-view web UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from chain_of_command.eval.metrics import SymmetricComparator
from chain_of_command.graph.models import (
    ClaimNode,
    DefectClass,
    EdgeType,
    EpistemicTier,
    EvidenceNode,
    EvidenceSourceType,
    FigureNode,
    FigureOrigin,
    GraphEdge,
    GraphSnapshot,
    MessageIntent,
    NodeStatus,
    PatchBackup,
    PeerEnvelope,
    PromptFactNode,
    RejectionTicket,
    RunState,
    RunStatus,
    StagedPatch,
    TaskNode,
    TaskStatus,
)
from chain_of_command.graph.store import RunStore
from chain_of_command.observatory.app import create_observatory_app


def _seed_store(store: RunStore) -> None:
    store.create_run(
        RunStatus(
            run_id="run_team_obs",
            run_type="team",
            state=RunState.COMPLETED,
            profile="slm",
            model="Qwen/Qwen3-8B",
            progress=1.0,
            phase="completed",
            llm_calls=6,
            input_tokens=300,
            output_tokens=150,
        ),
        "Analyze latency and $1.2M cap.",
    )
    store.save_graph_snapshot(
        GraphSnapshot(
            run_id="run_team_obs",
            version=3,
            prompt_facts=[PromptFactNode(id="P1", quote="Budget cap is $1.2M.")],
            evidence=[
                EvidenceNode(
                    id="E1",
                    source_type=EvidenceSourceType.PYTHON_SANDBOX,
                    locator="sandbox://1",
                    quote_or_stdout="1200000",
                )
            ],
            figures=[
                FigureNode(
                    id="F1",
                    entity="ops",
                    metric="budget",
                    value=1.2,
                    raw_text="$1.2M",
                    unit="USD_M",
                    origin=FigureOrigin.PROMPT,
                    source_ids=["P1"],
                    status=NodeStatus.VERIFIED,
                )
            ],
            claims=[
                ClaimNode(
                    id="C1",
                    text="Budget cap is $1.2M.",
                    epistemic_tier=EpistemicTier.PROMPT_FACT,
                    supported_by=["P1"],
                    owner_agent="spec_1",
                    status=NodeStatus.VERIFIED,
                )
            ],
            edges=[GraphEdge(source_id="C1", target_id="P1", edge_type=EdgeType.DEPENDS_ON)],
            tasks=[
                TaskNode(
                    task_id="T1",
                    title="Budget Model",
                    objective="Verify $1.2M cap",
                    meta_skill="quantitative_modeler",
                    assigned_agent="spec_1",
                    status=TaskStatus.VERIFIED,
                )
            ],
            rejections=[
                RejectionTicket(
                    ticket_id="tk1",
                    target_node_id="C_old",
                    defect_class=DefectClass.UNSOURCED_FIGURE,
                    auditor_name="det_gate",
                    concrete_evidence="Removed unbacked 40%.",
                    required_fix="Compute or drop.",
                )
            ],
            patches=[
                StagedPatch(
                    patch_id="p1",
                    run_id="run_team_obs",
                    agent_id="spec_1",
                    relative_path="cfg.json",
                    new_content='{"cap": 1200000}\n',
                    applied=True,
                )
            ],
        )
    )
    store.save_message(
        PeerEnvelope(
            msg_id="msg_1",
            run_id="run_team_obs",
            from_agent="spec_1",
            to_agent="lead",
            intent=MessageIntent.SHARE_EVIDENCE,
            priority=4,
            payload="Shared @E1.",
        )
    )
    store.append_event(
        "run_team_obs",
        "run_completed",
        {"final_answer": "Budget cap remains $1.2M."},
    )

    store.create_run(
        RunStatus(
            run_id="run_base_obs",
            run_type="baseline",
            state=RunState.COMPLETED,
            profile="slm",
            model="Qwen/Qwen3-8B",
            progress=1.0,
            phase="completed",
            llm_calls=2,
            input_tokens=150,
            output_tokens=90,
        ),
        "Analyze latency and $1.2M cap.",
    )
    store.save_graph_snapshot(GraphSnapshot(run_id="run_base_obs", version=1))
    store.append_event(
        "run_base_obs",
        "run_completed",
        {"final_answer": "Budget cap is $1.2M with 35% estimated overhead."},
    )


def test_observatory_html_runs_compare_and_404(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "obs.db")
    try:
        _seed_store(store)
        app = create_observatory_app(store, comparator=SymmetricComparator())

        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            html = home.text
            for view_id in ("view-dag", "view-scadg", "view-comms", "view-rework", "view-compare"):
                assert view_id in html

            assert client.get("/static/styles.css").status_code == 200
            assert client.get("/static/app.js").status_code == 200

            detail = client.get("/api/runs/run_team_obs")
            assert detail.status_code == 200
            body = detail.json()
            assert body["snapshot"]["version"] == 3
            assert len(body["snapshot"]["tasks"]) == 1
            assert len(body["messages"]) == 1
            assert len(body["snapshot"]["rejections"]) == 1
            assert len(body["snapshot"]["patches"]) == 1

            missing = client.get("/api/runs/does_not_exist")
            assert missing.status_code == 404

            cmp_res = client.get("/api/compare?team=run_team_obs&baseline=run_base_obs&seed=7")
            assert cmp_res.status_code == 200
            cmp_data = cmp_res.json()
            assert set(cmp_data["label_mapping"].keys()) == {"A", "B"}
            assert set(cmp_data["label_mapping"].values()) == {"team", "baseline"}
            assert cmp_data["report"]["team"]["unbacked_figures_count"] == 0
            assert cmp_data["report"]["baseline"]["unbacked_figures_count"] == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_observatory_sse_streams_live_events(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "sse.db")
    try:
        _seed_store(store)
        app = create_observatory_app(store)

        async def _emit_later() -> None:
            await asyncio.sleep(0.05)
            store.append_event("run_team_obs", "node_committed", {"node_id": "C_live"})

        emitter = asyncio.create_task(_emit_later())
        chunks: list[str] = []
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1",
        ) as client:
            async with client.stream(
                "GET",
                "/api/runs/run_team_obs/stream?max_events=1",
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line:
                        chunks.append(line)

        await emitter
        joined = "\n".join(chunks)
        assert "event: snapshot_sync" in joined
        assert "event: node_committed" in joined
        assert "C_live" in joined
        assert (
            json.loads([c[6:] for c in chunks if c.startswith("data: ") and "C_live" in c][0])[
                "payload"
            ]["node_id"]
            == "C_live"
        )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_fallback_comparator_matches_symmetric_and_streams_peer_message(
    tmp_path: Path,
) -> None:
    from chain_of_command.messaging.bus import MessageBus

    store = RunStore(tmp_path / "obs_fallback.db")
    try:
        prompt = "Growth was 14.2857% to $1200000."
        store.create_run(
            RunStatus(
                run_id="t_fb",
                run_type="team",
                state=RunState.COMPLETED,
                profile="slm",
                model="Qwen/Qwen3-8B",
            ),
            prompt,
        )
        store.save_graph_snapshot(
            GraphSnapshot(
                run_id="t_fb",
                evidence=[
                    EvidenceNode(
                        id="E_url",
                        source_type=EvidenceSourceType.WEB_FETCH,
                        locator="fetch://q4",
                        url="https://example.com/q4",
                        quote_or_stdout="Q4 release archive",
                    )
                ],
            )
        )
        store.append_event(
            "t_fb",
            "run_completed",
            {
                "final_answer": (
                    "Revenue rose 14.3% to $1.2M across 3 regions; see https://example.com/q4."
                )
            },
        )
        store.create_run(
            RunStatus(
                run_id="b_fb",
                run_type="baseline",
                state=RunState.COMPLETED,
                profile="slm",
                model="Qwen/Qwen3-8B",
            ),
            prompt,
        )
        store.append_event("b_fb", "run_completed", {"final_answer": "Growth was 14.3%."})

        # Fallback comparator (comparator=None) matches SymmetricComparator cleanly!
        app_fallback = create_observatory_app(store, comparator=None)
        app_sym = create_observatory_app(store, comparator=SymmetricComparator())
        with TestClient(app_fallback) as tc_fb, TestClient(app_sym) as tc_sym:
            fb_json = tc_fb.get("/api/compare?team=t_fb&baseline=b_fb&seed=5").json()
            sym_json = tc_sym.get("/api/compare?team=t_fb&baseline=b_fb&seed=5").json()
            assert fb_json["report"]["team"]["unbacked_figures_count"] == 0
            assert fb_json["report"]["team"]["unverified_urls_count"] == 0
            assert (
                fb_json["report"]["team"]["unbacked_figures_count"]
                == sym_json["report"]["team"]["unbacked_figures_count"]
            )
            assert (
                fb_json["report"]["team"]["unverified_urls_count"]
                == sym_json["report"]["team"]["unverified_urls_count"]
            )

            app_js = tc_fb.get("/static/app.js").text
            assert """.replaceAll('"', "&quot;")""" in app_js
            assert """.replaceAll("'", "&#39;")""" in app_js
            assert "setTimeout(" in app_js
            assert '"peer_message"' in app_js
            assert '"run_queued"' in app_js
            assert '"run_started"' in app_js
            assert '"baseline_tool_call"' in app_js

        # Verify real MessageBus `peer_message` event streams cleanly over Observatory SSE!
        bus = MessageBus("t_fb", store)
        bus.register("lead")

        async def _send_peer() -> None:
            await asyncio.sleep(0.05)
            await bus.send(
                PeerEnvelope(
                    msg_id="m_live",
                    run_id="t_fb",
                    from_agent="spec_1",
                    to_agent="lead",
                    intent=MessageIntent.SHARE_EVIDENCE,
                    priority=4,
                    payload="Live bus update",
                )
            )

        sender = asyncio.create_task(_send_peer())
        sse_lines: list[str] = []
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_fallback),
            base_url="http://127.0.0.1",
        ) as client:
            async with client.stream("GET", "/api/runs/t_fb/stream?max_events=1") as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line:
                        sse_lines.append(line)
        await sender
        assert "event: peer_message" in "\n".join(sse_lines)
    finally:
        store.close()


def test_observatory_launch_cancel_diffs_blind_scrub_and_offline_fonts(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "obs_controls.db")
    try:
        _seed_store(store)
        store.save_patch_backups(
            [
                PatchBackup(
                    run_id="run_team_obs",
                    relative_path="cfg.json",
                    existed_before=True,
                    previous_content='{"cap": 900000}\n',
                )
            ]
        )
        store.append_event(
            "run_team_obs",
            "run_completed",
            {"final_answer": "Budget cap remains $1.2M [@F1] # [COMPUTED] per spec_1."},
        )

        # 1. Read-only mode reports capabilities=False and returns 501 on launch/cancel
        ro_app = create_observatory_app(store, comparator=SymmetricComparator())
        with TestClient(ro_app) as ro_client:
            assert ro_client.get("/favicon.ico").status_code == 200
            assert ro_client.get("/static/fonts/barlow-700.woff2").status_code == 200
            assert ro_client.get("/static/fonts/jetbrains-mono-500.woff2").status_code == 200
            assert ro_client.get("/api/capabilities").json()["can_launch"] is False
            assert ro_client.post("/api/runs/launch", json={"prompt": "test"}).status_code == 501
            assert ro_client.post("/api/runs/run_team_obs/cancel").status_code == 501

            runs_payload = ro_client.get("/api/runs").json()["runs"]
            assert any(r["prompt_preview"] for r in runs_payload)
            assert any(r["prompt_hash"] for r in runs_payload)

            detail = ro_client.get("/api/runs/run_team_obs").json()
            assert "view-verdict" in ro_client.get("/").text
            assert detail["prose_audit"]["unbacked_figures_count"] == 0
            p1_diff = detail["patch_diffs"]["p1"]
            assert p1_diff["has_backup"] is True
            assert p1_diff["additions"] == 1
            assert p1_diff["deletions"] == 1

            # Blind comparison scrubs @F1, # [COMPUTED], and spec_1 while keeping $1.2M intact
            cmp_data = ro_client.get("/api/compare?team=run_team_obs&baseline=run_base_obs").json()
            assert cmp_data["prompt_match"] is True
            team_col = "A" if cmp_data["label_mapping"]["A"] == "team" else "B"
            team_blind = cmp_data["responses"][team_col]
            assert "$1.2M" in team_blind
            assert "@F1" not in team_blind
            assert "[COMPUTED]" not in team_blind
            assert "spec_1" not in team_blind

        # 2. Wired launch/cancel callbacks work cleanly while preserving import isolation
        launched_payloads: list[dict[str, object]] = []
        cancelled_ids: list[str] = []

        async def _fake_launcher(payload: dict[str, object]) -> dict[str, object]:
            if payload.get("workspace_path") == "/etc":
                raise PermissionError("Escapes workspace_root")
            launched_payloads.append(payload)
            return {
                "mode": payload["mode"],
                "run_ids": ["run_new_123"],
                "primary_run_id": "run_new_123",
            }

        async def _fake_canceller(run_id: str) -> dict[str, object]:
            cancelled_ids.append(run_id)
            return {"run_id": run_id, "cancelled": True, "state": "CANCELLED"}

        live_app = create_observatory_app(
            store,
            comparator=SymmetricComparator(),
            run_launcher=_fake_launcher,
            run_canceller=_fake_canceller,
            runtime_defaults={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
        )
        with TestClient(live_app) as client:
            caps = client.get("/api/capabilities").json()
            assert caps["can_launch"] is True
            assert caps["can_cancel"] is True

            assert client.post("/api/runs/launch", json={"prompt": "   "}).status_code == 400
            assert (
                client.post(
                    "/api/runs/launch",
                    json={"prompt": "hello", "mode": "invalid"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/runs/launch",
                    json={"prompt": "hello", "workspace_path": "/etc"},
                ).status_code
                == 403
            )

            ok = client.post(
                "/api/runs/launch",
                json={"prompt": "Verify 2+2", "mode": "ab_pair"},
            )
            assert ok.status_code == 202
            assert ok.json()["primary_run_id"] == "run_new_123"
            assert launched_payloads[0]["mode"] == "ab_pair"

            cancel_ok = client.post("/api/runs/run_team_obs/cancel")
            assert cancel_ok.status_code == 200
            assert cancel_ok.json()["cancelled"] is True
            assert cancelled_ids == ["run_team_obs"]

            del_ok = client.delete("/api/runs/run_base_obs")
            assert del_ok.status_code == 200
            assert del_ok.json() == {"run_id": "run_base_obs", "deleted": True}
            assert client.get("/api/runs/run_base_obs").status_code == 404
            assert client.delete("/api/runs/run_base_obs").status_code == 404
            assert client.post("/api/runs/missing_id/cancel").status_code == 404
    finally:
        store.close()


@pytest.mark.asyncio
async def test_observatory_security_guards_bulk_list_delete_409_and_terminal_sse(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "obs_hardening.db")
    try:
        _seed_store(store)
        store.create_run(
            RunStatus(
                run_id="run_active_stuck",
                run_type="team",
                state=RunState.RUNNING,
                profile="slm",
                model="Qwen/Qwen3-8B",
                progress=0.4,
                phase="running",
            ),
            "Active run that refuses cancel",
        )

        async def _launcher(payload: dict[str, object]) -> dict[str, object]:
            return {"mode": payload["mode"], "run_ids": ["r1"], "primary_run_id": "r1"}

        async def _stuck_canceller(run_id: str) -> dict[str, object]:
            return {"run_id": run_id, "cancelled": False, "state": "RUNNING"}

        app = create_observatory_app(
            store,
            run_launcher=_launcher,
            run_canceller=_stuck_canceller,
        )

        with TestClient(app) as client:
            # 1. Content-Type enforcement (415) on /api/runs/launch
            bad_ct = client.post(
                "/api/runs/launch",
                content='{"prompt":"hi"}',
                headers={"Content-Type": "text/plain"},
            )
            assert bad_ct.status_code == 415

            # 2. Same-origin / loopback Host + Origin guards (403) on POST & DELETE
            assert (
                client.post(
                    "/api/runs/launch",
                    json={"prompt": "hi"},
                    headers={"Host": "127.0.0.1:8765", "Origin": "http://evil.example"},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/runs/run_team_obs/cancel",
                    headers={"Host": "evil.example:8765"},
                ).status_code
                == 403
            )
            assert (
                client.delete(
                    "/api/runs/run_base_obs",
                    headers={"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "cross-site"},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/runs/launch",
                    json={"prompt": "ok"},
                    headers={
                        "Host": "127.0.0.1:8765",
                        "Origin": "http://127.0.0.1:8765",
                    },
                ).status_code
                == 202
            )

            # 3. delete_run returns 409 when canceller reports cancelled=False on still-active run
            stuck_del = client.delete("/api/runs/run_active_stuck")
            assert stuck_del.status_code == 409
            assert store.get_run_status("run_active_stuck") is not None

            # 4. UI static HTML/JS sanity (cache-bust, dead symbol cleanup, canonical schema fields)
            html = client.get("/").text
            assert "/static/app.js?v=6" in html
            for dead_sym in (
                "ic-chevron-down",
                "ic-arrow-left",
                "ic-eye-off",
                "aircAruvnKk",
                "Gemini Ready",
                "web-share",
            ):
                assert dead_sym not in html
            assert "btn-scadg-fit" in html
            assert "demo-offline-poster" in html
            app_js = client.get("/static/app.js").text
            assert "rationale_ids" in app_js
            assert "expression_py" in app_js
            assert "created_at" in app_js
            assert "snapshot_sync" in app_js
            assert "formatCallCount" in app_js
            assert "formatMetricWithUnit" in app_js
            assert "shortenRunTitle" in app_js
            assert "computation_code" not in app_js

        # 5. Terminal SSE exits immediately after snapshot_sync when max_events is omitted
        chunks: list[str] = []
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1",
        ) as aclient:
            async with aclient.stream("GET", "/api/runs/run_team_obs/stream") as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line:
                        chunks.append(line)
        assert "event: snapshot_sync" in "\n".join(chunks)

        # 6. list_runs uses bulk list_runs_with_prompts when available
        class _BulkStoreProxy:
            def __init__(self, inner: RunStore) -> None:
                self._inner = inner
                self.bulk_calls = 0

            def list_runs_with_prompts(self, limit: int = 50) -> list[tuple[RunStatus, str]]:
                self.bulk_calls += 1
                return [
                    (r, self._inner.get_run_prompt(r.run_id) or "")
                    for r in self._inner.list_runs(limit=limit)
                ]

            def get_run_prompt(self, _run_id: str) -> str:
                raise AssertionError(
                    "Per-row get_run_prompt should not run when bulk method exists"
                )

            def __getattr__(self, name: str) -> object:
                return getattr(self._inner, name)

        proxy = _BulkStoreProxy(store)
        bulk_app = create_observatory_app(proxy)  # type: ignore[arg-type] # reason: proxy wraps RunStore for bulk list test
        with TestClient(bulk_app) as tc:
            runs_resp = tc.get("/api/runs")
            assert runs_resp.status_code == 200
            assert proxy.bulk_calls == 1
            assert any(r["prompt_preview"] for r in runs_resp.json()["runs"])
    finally:
        store.close()


def test_fallback_comparator_syncs_unscaled_table_zero_pct_usd_m_and_markers() -> None:
    from chain_of_command.observatory._shared import _normalize_value_and_unit
    from chain_of_command.observatory.app import _ReadOnlyFallbackComparator

    assert _normalize_value_and_unit(1.2, "USD_M") == (1_200_000.0, "USD")

    comp = _ReadOnlyFallbackComparator()
    sym = SymmetricComparator()
    prompt = "WAL rate is 117.1875 MiB/min and budget is $1.2M."
    prose = (
        "| Metric | Value |\n|---|---|\n| WAL (MiB/min) | 117.1875 |\n"
        "Overhead is 0% under $1,200,000 cap. Decision flips if traffic doubles; insufficient data for Q4."
    )
    fb_metrics = comp.analyze_prose(prompt, prose, [], run_id="r_fb")
    sym_metrics = sym.analyze_prose(prompt, prose, [], run_id="r_fb")
    assert fb_metrics.unbacked_figures_count == 0
    assert fb_metrics.unbacked_figures_count == sym_metrics.unbacked_figures_count
    assert fb_metrics.assumption_markers == sym_metrics.assumption_markers >= 1
    assert fb_metrics.gap_markers == sym_metrics.gap_markers >= 1
    assert comp.analyze_prose(prompt, "Speedup 2x.", [], run_id="r_fb").unbacked_figures == ["2x"]
    # Verify Observatory fallback comparator shares Stage 3A ratio/unit fixes (zero drift).
    sync_ev = ["Storage GB: {1: 60.0}\nYear 1: 60.0000000000 GB\nImpedance 120Ohms, 110dB."]
    sync_prose = "Year 1 requires 60.0 GB; headphones measure 120 ohms and 110 dB."
    assert (
        comp.analyze_prose("Check specs.", sync_prose, sync_ev, run_id="r_sync").unbacked_figures
        == []
    )


def test_scrub_blind_output_drops_empty_source_cols_and_leaks() -> None:
    from chain_of_command.observatory._shared import scrub_blind_output

    raw = (
        "## Audit\n\n"
        "Throughput is verified (satisfying @E_sbx_1234) under GLOBAL_INVARIANTS and @A_backoff_F_T2_6.\n\n"
        "| Metric | Value | Source |\n"
        "|---|---|---|\n"
        "| Throughput | 1.74 MB/sec | @E_sbx_1234 |\n"
        "| Queue | 76,500 webhooks | E_file_1_24709365, @F_T1_2 |\n"
    )
    cleaned = scrub_blind_output(raw)
    assert "GLOBAL_INVARIANTS" not in cleaned
    assert "A_backoff" not in cleaned
    assert "E_file_1_24709365" not in cleaned
    assert "(satisfying" not in cleaned
    assert "| Source |" not in cleaned
    assert "| 1.74 MB/sec |" in cleaned
    assert "| Queue | 76,500 webhooks |" in cleaned


def test_observatory_no_account_gate_and_host_origin_validation() -> None:
    store = RunStore(":memory:")
    try:
        _seed_store(store)
        seen_payloads: list[dict[str, object]] = []
        counter = {"n": 0}

        async def _launcher(payload: dict[str, object]) -> dict[str, object]:
            seen_payloads.append(dict(payload))
            counter["n"] += 1
            run_id = f"run_direct_{counter['n']}"
            store.create_run(
                RunStatus(
                    run_id=run_id,
                    run_type="baseline" if payload.get("mode") == "baseline" else "team",
                    state=RunState.COMPLETED,
                    profile="standard",
                    model="gemini-3.5-flash-lite",
                    progress=1.0,
                    phase="completed",
                ),
                str(payload.get("prompt", "")),
            )
            return {
                "mode": payload.get("mode", "team"),
                "primary_run_id": run_id,
                "run_ids": [run_id],
            }

        app = create_observatory_app(
            store,
            run_launcher=_launcher,
            allowed_hosts=["demo.trycloudflare.com"],
        )
        with TestClient(app) as client:
            # Auth endpoints and account chrome are removed completely.
            assert client.get("/api/auth/me").status_code == 404
            assert client.post("/api/auth/login", json={}).status_code == 404
            assert client.post("/api/auth/register", json={}).status_code == 404

            # Direct launch strips any stale owner_profile and works without login.
            launch_res = client.post(
                "/api/runs/launch",
                json={"prompt": "Direct budget audit", "owner_profile": "stale@example.com"},
            )
            assert launch_res.status_code == 202
            assert "owner_profile" not in seen_payloads[0]

            all_ids = {r["run_id"] for r in client.get("/api/runs").json()["runs"]}
            assert {"run_team_obs", "run_direct_1"} <= all_ids

            html = client.get("/").text
            for removed_marker in (
                'id="page-auth"',
                'id="profile-popover"',
                "Switch Account",
                "evaluator@chainofcommand.local",
                "btn-theme-light",
                "btn-theme-dark",
                "youtube-nocookie.com",
                "tejas@chainofcommand.local",
            ):
                assert removed_marker not in html
            assert 'src="about:blank"' in html

        # Allowlisted host works without session cookie while unlisted hosts / cross-origin remain 403.
        tunnel_headers = {
            "Host": "demo.trycloudflare.com",
            "Origin": "https://demo.trycloudflare.com",
            "X-Forwarded-Proto": "https",
        }

        async def _verify_host_guards() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
                base_url="http://127.0.0.1",
            ) as aclient:
                assert (await aclient.get("/api/runs", headers=tunnel_headers)).status_code == 200
                assert (
                    await aclient.get("/api/runs", headers={"Host": "evil.example"})
                ).status_code == 403
                assert (
                    await aclient.post(
                        "/api/runs/launch",
                        json={"prompt": "Bad host launch"},
                        headers={"Host": "evil.example", "Origin": "https://evil.example"},
                    )
                ).status_code == 403
                assert (
                    await aclient.post(
                        "/api/runs/launch",
                        json={"prompt": "Bad origin launch"},
                        headers={
                            "Host": "demo.trycloudflare.com",
                            "Origin": "https://evil.example",
                            "X-Forwarded-Proto": "https",
                        },
                    )
                ).status_code == 403
                ok_launch = await aclient.post(
                    "/api/runs/launch",
                    json={"prompt": "Allowlisted launch"},
                    headers=tunnel_headers,
                )
                assert ok_launch.status_code == 202

        import asyncio

        asyncio.run(_verify_host_guards())

        # Reverse proxy inside private Docker/PaaS bridge trusts X-Forwarded-Proto, public IP does not,
        # oversized prompts fail 400, and OverflowError maps cleanly to 429.
        async def _overflow_launcher(payload: dict[str, object]) -> dict[str, object]:
            if payload.get("prompt") == "overflow":
                raise OverflowError("queue full")
            return {"mode": "team", "primary_run_id": "run_proxy_ok", "run_ids": ["run_proxy_ok"]}

        proxy_app = create_observatory_app(
            store,
            run_launcher=_overflow_launcher,
            allowed_hosts=["coc.onrender.com"],
        )

        async def _check_paas_and_limits() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_app, client=("172.18.0.2", 41234)),
                base_url="http://coc.onrender.com",
            ) as pclient:
                r_ok = await pclient.post(
                    "/api/runs/launch",
                    json={"prompt": "PaaS launch"},
                    headers={
                        "Host": "coc.onrender.com",
                        "Origin": "https://coc.onrender.com",
                        "X-Forwarded-Proto": "https",
                    },
                )
                assert r_ok.status_code == 202
                r_big = await pclient.post(
                    "/api/runs/launch",
                    json={"prompt": "x" * 100_001},
                    headers={
                        "Host": "coc.onrender.com",
                        "Origin": "https://coc.onrender.com",
                        "X-Forwarded-Proto": "https",
                    },
                )
                assert r_big.status_code == 400
                r_ovf = await pclient.post(
                    "/api/runs/launch",
                    json={"prompt": "overflow"},
                    headers={
                        "Host": "coc.onrender.com",
                        "Origin": "https://coc.onrender.com",
                        "X-Forwarded-Proto": "https",
                    },
                )
                assert r_ovf.status_code == 429

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_app, client=("93.184.216.34", 41234)),
                base_url="http://coc.onrender.com",
            ) as pub_client:
                r_pub = await pub_client.post(
                    "/api/runs/launch",
                    json={"prompt": "Spoofed proto"},
                    headers={
                        "Host": "coc.onrender.com",
                        "Origin": "https://coc.onrender.com",
                        "X-Forwarded-Proto": "https",
                    },
                )
                assert r_pub.status_code == 403

        asyncio.run(_check_paas_and_limits())

        from pathlib import Path

        from chain_of_command.observatory._shared import scrub_blind_output

        assert "@T1_gap" not in scrub_blind_output("Open item - @T1_gap: missing doc (@T2).")
        app_js = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "chain_of_command"
            / "observatory"
            / "static"
            / "app.js"
        ).read_text(encoding="utf-8")
        assert "closeProfilePopover" not in app_js
        assert "fetchRuns({ autoSelect: true, skipUrlSync: true })" in app_js
    finally:
        store.close()


@pytest.mark.asyncio
async def test_audit_hardening_observatory_auth_delete_fence_and_math_ids(
    tmp_path: Path,
) -> None:
    """Verify bearer auth, allow_delete guard, fenced final_answer unwrap skip, and ML symbol preservation."""
    from chain_of_command.observatory._shared import (
        _unwrap_legacy_final_answer,
        scrub_blind_output,
    )
    from chain_of_command.observatory.app import create_observatory_app

    store = RunStore(tmp_path / "obs_auth.db")
    try:
        app = create_observatory_app(
            store,
            bearer_token="secret-token",
            allow_delete=False,
        )
        client = TestClient(app)
        # Unauthenticated /api/* blocked.
        r_unauth = client.get("/api/capabilities")
        assert r_unauth.status_code == 401

        # Authenticated /api/capabilities works; DELETE blocked by allow_delete=False.
        headers = {"Authorization": "Bearer secret-token"}
        r_ok = client.get("/api/capabilities", headers=headers)
        assert r_ok.status_code == 200
        r_del = client.delete("/api/runs/missing", headers=headers)
        assert r_del.status_code == 403
    finally:
        store.close()

    # Code blocks containing JSON {"final_answer": ...} are not unwrapped from outer prose.
    prose_with_fence = 'Example JSON:\n```json\n{"final_answer": "inner"}\n```\nDone.'
    assert _unwrap_legacy_final_answer(prose_with_fence) == prose_with_fence

    # ML notation F_1 and D_KL stay intact while internal SCADG IDs D_1 / K_budget / F_cost are scrubbed.
    cleaned = scrub_blind_output(
        "Model F_1 score and D_KL divergence with D_1 and K_budget and F_cost."
    )
    assert "F_1" in cleaned
    assert "D_KL" in cleaned
    assert "D_1" not in cleaned
    assert "K_budget" not in cleaned
    assert "F_cost" not in cleaned


def test_observatory_ui_nvidia_provider_and_header_byok_api_key(tmp_path: Path) -> None:
    """Observatory UI exposes nvidia provider & BYOK API key field and passes X-LLM-API-Key safely."""
    from chain_of_command.observatory.app import create_observatory_app

    store = RunStore(tmp_path / "obs_nvidia.db")
    captured: list[dict[str, object]] = []

    async def _capture_launcher(payload: dict[str, object]) -> dict[str, object]:
        captured.append(payload)
        return {"mode": payload["mode"], "run_ids": ["run_nv_1"], "primary_run_id": "run_nv_1"}

    try:
        app = create_observatory_app(
            store,
            run_launcher=_capture_launcher,
            runtime_defaults={
                "provider": "nvidia",
                "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "configured_providers": ["nvidia"],
                "has_credentials": True,
            },
        )
        with TestClient(app) as client:
            html = client.get("/").text
            assert '<option value="nvidia">' in html
            assert 'id="user-api-key"' in html
            assert 'id="launch-api-key"' in html

            # Header X-LLM-API-Key becomes byok_api_key; raw body api_key/base_url/byok_api_key are stripped.
            res = client.post(
                "/api/runs/launch",
                headers={"X-LLM-API-Key": "nvapi-from-ui-header"},
                json={
                    "prompt": "Verify budget with Nemotron",
                    "mode": "team",
                    "provider": "nvidia",
                    "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                    "api_key": "injected-body-key",
                    "base_url": "https://evil.example/v1",
                    "byok_api_key": "injected-internal-key",
                },
            )
            assert res.status_code == 202
            assert len(captured) == 1
            assert captured[0]["provider"] == "nvidia"
            assert captured[0]["byok_api_key"] == "nvapi-from-ui-header"
            assert "api_key" not in captured[0]
            assert "base_url" not in captured[0]

            # Without header, body-injected byok_api_key is still stripped.
            res2 = client.post(
                "/api/runs/launch",
                json={
                    "prompt": "Verify without header",
                    "mode": "team",
                    "provider": "nvidia",
                    "byok_api_key": "smuggled-key",
                },
            )
            assert res2.status_code == 202
            assert "byok_api_key" not in captured[1]
    finally:
        store.close()
