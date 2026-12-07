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
            assert "/static/app.js?v=4" in html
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


def test_observatory_profile_auth_session_and_run_isolation() -> None:
    store = RunStore(":memory:")
    try:
        _seed_store(store)
        seen_payloads: list[dict[str, object]] = []
        counter = {"n": 0}

        async def _launcher(payload: dict[str, object]) -> dict[str, object]:
            seen_payloads.append(dict(payload))
            counter["n"] += 1
            run_id = f"run_user_{counter['n']}"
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

        app = create_observatory_app(store, run_launcher=_launcher)
        with TestClient(app) as client:
            reg_a = client.post(
                "/api/auth/register",
                json={"name": "Alice", "email": "alice@example.com", "password": "secret123"},
            )
            assert reg_a.status_code == 201
            assert "coc_session" in reg_a.cookies
            assert client.get("/api/auth/me").json()["profile"]["email"] == "alice@example.com"

            assert (
                client.post(
                    "/api/auth/register",
                    json={"name": "Alice2", "email": "alice@example.com", "password": "secret123"},
                ).status_code
                == 409
            )

            assert (
                client.post(
                    "/api/auth/login",
                    json={"email": "alice@example.com", "password": "wrong"},
                ).status_code
                == 401
            )
            assert (
                client.post(
                    "/api/auth/login",
                    json={"email": "alice@example.com", "password": "secret123"},
                ).status_code
                == 200
            )
            assert client.post("/api/auth/logout").status_code == 200
            assert client.get("/api/auth/me").json()["profile"] is None

            # Seeded Evaluator demo account signs in cleanly.
            eval_login = client.post(
                "/api/auth/login",
                json={"email": "evaluator@chainofcommand.local", "password": "demo2026"},
            )
            assert eval_login.status_code == 200
            assert eval_login.json()["profile"]["name"] == "Evaluator"

            assert (
                client.post(
                    "/api/auth/register",
                    json={"name": "Bob", "email": "bob@example.com", "password": "secret456"},
                ).status_code
                == 201
            )

            assert (
                client.post(
                    "/api/runs/launch",
                    json={"prompt": "Alice budget audit", "owner_profile": "alice@example.com"},
                ).status_code
                == 202
            )
            assert (
                client.post(
                    "/api/runs/launch",
                    json={"prompt": "Bob SLA check", "owner_profile": "bob@example.com"},
                ).status_code
                == 202
            )
            assert "owner_profile" not in seen_payloads[0]

            # Profile isolation hides other users' runs while keeping unowned MCP/CLI runs visible.
            alice_ids = {
                r["run_id"]
                for r in client.get("/api/runs?profile=alice@example.com").json()["runs"]
            }
            bob_ids = {
                r["run_id"] for r in client.get("/api/runs?profile=bob@example.com").json()["runs"]
            }
            assert "run_user_1" in alice_ids
            assert "run_team_obs" in alice_ids
            assert "run_user_2" not in alice_ids

            assert "run_user_2" in bob_ids
            assert "run_team_obs" in bob_ids
            assert "run_user_1" not in bob_ids

            all_ids = {r["run_id"] for r in client.get("/api/runs").json()["runs"]}
            assert {"run_team_obs", "run_user_1", "run_user_2"} <= all_ids

            html = client.get("/").text
            assert 'id="profile-popover"' in html
            assert "btn-theme-light" not in html
            assert "btn-theme-dark" not in html
            assert "youtube-nocookie.com" not in html
            assert 'src="about:blank"' in html
            assert "tejas@chainofcommand.local" not in html
    finally:
        store.close()


@pytest.mark.asyncio
async def test_observatory_tunnel_allowed_hosts_enforces_session_auth() -> None:
    store = RunStore(":memory:")
    try:
        counter = {"n": 0}

        async def _launcher(payload: dict[str, object]) -> dict[str, object]:
            counter["n"] += 1
            run_id = f"run_tunnel_{counter['n']}"
            store.create_run(
                RunStatus(
                    run_id=run_id,
                    run_type="team",
                    state=RunState.COMPLETED,
                    profile="standard",
                    model="gemini-3.5-flash-lite",
                    progress=1.0,
                    phase="completed",
                ),
                str(payload.get("prompt", "")),
            )
            return {"mode": "team", "primary_run_id": run_id, "run_ids": [run_id]}

        app = create_observatory_app(
            store,
            run_launcher=_launcher,
            allowed_hosts=["demo.trycloudflare.com"],
        )
        tunnel_headers = {
            "Host": "demo.trycloudflare.com",
            "Origin": "https://demo.trycloudflare.com",
            "X-Forwarded-Proto": "https",
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
            base_url="http://127.0.0.1",
        ) as aclient:
            # Unauthenticated tunnel access to runs/launch is blocked (401).
            assert (await aclient.get("/api/runs", headers=tunnel_headers)).status_code == 401
            assert (
                await aclient.post(
                    "/api/runs/launch",
                    json={"prompt": "Unauth launch"},
                    headers=tunnel_headers,
                )
            ).status_code == 401

            # Host and Origin validation reject unlisted hosts / mismatched origins (403).
            assert (
                await aclient.post(
                    "/api/auth/login",
                    json={"email": "friend@example.com", "password": "secret123"},
                    headers={"Host": "evil.example", "Origin": "https://evil.example"},
                )
            ).status_code == 403
            assert (
                await aclient.post(
                    "/api/auth/login",
                    json={"email": "friend@example.com", "password": "secret123"},
                    headers={
                        "Host": "demo.trycloudflare.com",
                        "Origin": "https://evil.example",
                        "X-Forwarded-Proto": "https",
                    },
                )
            ).status_code == 403

            # Register as Friend A over tunnel -> receives HttpOnly Secure session cookie.
            ok_reg = await aclient.post(
                "/api/auth/register",
                json={"name": "Friend A", "email": "frienda@example.com", "password": "secret123"},
                headers=tunnel_headers,
            )
            assert ok_reg.status_code == 201
            assert "coc_session" in ok_reg.cookies
            set_cookie = ok_reg.headers.get("set-cookie", "").lower()
            assert "httponly" in set_cookie
            assert "secure" in set_cookie
            headers_a = {**tunnel_headers, "Cookie": f"coc_session={ok_reg.cookies['coc_session']}"}

            # Launch over tunnel ignores spoofed owner_profile and binds to verified session.
            launch_resp = await aclient.post(
                "/api/runs/launch",
                json={"prompt": "Private tunnel run", "owner_profile": "spoof@example.com"},
                headers=headers_a,
            )
            assert launch_resp.status_code == 202
            runs_a = (await aclient.get("/api/runs", headers=headers_a)).json()["runs"]
            assert [r["run_id"] for r in runs_a] == ["run_tunnel_1"]
            assert runs_a[0]["owner_profile"] == "frienda@example.com"

            # Logout revokes session -> 401 again even if old cookie is replayed.
            assert (await aclient.post("/api/auth/logout", headers=headers_a)).status_code == 200
            assert (await aclient.get("/api/runs", headers=headers_a)).status_code == 401

            # Register as Friend B -> cannot read or delete Friend A's private run.
            reg_b = await aclient.post(
                "/api/auth/register",
                json={"name": "Friend B", "email": "friendb@example.com", "password": "secret456"},
                headers=tunnel_headers,
            )
            assert reg_b.status_code == 201
            headers_b = {**tunnel_headers, "Cookie": f"coc_session={reg_b.cookies['coc_session']}"}
            spoof_list = await aclient.get(
                "/api/runs?profile=frienda@example.com",
                headers=headers_b,
            )
            assert spoof_list.status_code == 200
            assert spoof_list.json()["runs"] == []
            assert (
                await aclient.get("/api/runs/run_tunnel_1", headers=headers_b)
            ).status_code == 403
            assert (
                await aclient.delete("/api/runs/run_tunnel_1", headers=headers_b)
            ).status_code == 403
    finally:
        store.close()
