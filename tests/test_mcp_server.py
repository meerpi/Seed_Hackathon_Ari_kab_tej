"""Tests for Task 11: MCPServer (in-memory + Streamable HTTP + BYOK + Async Tasks + Resources) & CLI."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal

import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from chain_of_command import cli
from chain_of_command.config import RuntimeConfig, resolve_config
from chain_of_command.contracts import RunStoreProtocol
from chain_of_command.graph.models import (
    DefectClass,
    EvidenceNode,
    EvidenceSourceType,
    GraphSnapshot,
    MessageIntent,
    PeerEnvelope,
    RejectionTicket,
    RunResult,
    RunState,
    RunStatus,
)
from chain_of_command.graph.store import RunStore
from chain_of_command.mcp_server.server import create_mcp_server, create_streamable_http_app
from chain_of_command.tools.workspace import WorkspaceTools
from tests.fakes import FakeSCADG


def _get_process_rss_mb() -> float:
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        handle = ctypes.windll.kernel32.GetCurrentProcess()
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


class _RecordingOrchestrator:
    """Deterministic `OrchestratorProtocol` recording resolved config, progress, and cancellation."""

    def __init__(
        self,
        config: RuntimeConfig,
        store: RunStoreProtocol,
        seen_configs: list[RuntimeConfig],
        *,
        delay_sec: float = 0.0,
    ) -> None:
        self._config = config
        self._store = store
        self._seen = seen_configs
        self._delay_sec = delay_sec
        self._seen.append(config)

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
        rid = run_id or "run_mcp_1"
        if progress_cb is not None:
            res = progress_cb(0.25, "planning")
            if asyncio.iscoroutine(res):
                await res

        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)

        if progress_cb is not None:
            res = progress_cb(1.0, "completed")
            if asyncio.iscoroutine(res):
                await res

        status = RunStatus(
            run_id=rid,
            run_type="team",
            state=RunState.COMPLETED,
            profile=self._config.profile.name,
            model=self._config.endpoint.model,
            progress=1.0,
            phase="completed",
            llm_calls=3,
            input_tokens=90,
            output_tokens=45,
        )
        snapshot = GraphSnapshot(
            run_id=rid,
            version=2,
            evidence=[
                EvidenceNode(
                    id="E1",
                    source_type=EvidenceSourceType.PYTHON_SANDBOX,
                    locator="sandbox://calc",
                    quote_or_stdout="42",
                )
            ],
            rejections=[
                RejectionTicket(
                    ticket_id="t_1",
                    target_node_id="C1",
                    defect_class=DefectClass.UNSOURCED_FIGURE,
                    auditor_name="det_gate",
                    concrete_evidence="Caught 99% before rework.",
                    required_fix="Remove 99%.",
                )
            ],
        )
        self._store.save_message(
            PeerEnvelope(
                msg_id="m_1",
                run_id=rid,
                from_agent="spec_1",
                to_agent="lead",
                intent=MessageIntent.SHARE_EVIDENCE,
                priority=4,
                payload="Verified answer 42.",
            )
        )
        return RunResult(
            run_id=rid,
            status=status,
            final_answer=f"Verified answer for '{prompt}' is 42. spec_1",
            snapshot=snapshot,
            applied_patches=[],
            blind_output=blind_output,
        )


@pytest.mark.asyncio
async def test_mcp_tools_resources_progress_configure_and_host_rss(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-env"})
    store = RunStore(tmp_path / "mcp.db")
    seen_configs: list[RuntimeConfig] = []

    try:
        mcp, _state = create_mcp_server(
            cfg,
            store,
            orchestrator_factory=lambda c, s: _RecordingOrchestrator(c, s, seen_configs),  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
        )

        # Host RSS & lazy-import check
        assert "sympy" not in sys.modules
        assert "z3" not in sys.modules
        rss_mb = _get_process_rss_mb()
        if rss_mb > 0:
            assert rss_mb < 150.0, f"Host RSS {rss_mb:.1f} MB exceeded 150 MB cap"

        async with Client(mcp, mode="auto") as client:
            tools_res = await client.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert tool_names == {
                "solve_task",
                "start_task",
                "get_task_status",
                "get_task_result",
                "cancel_task",
                "rollback_patches",
                "configure_model",
                "run_baseline",
                "compare_runs",
            }

            resources_res = await client.list_resources()
            templates_res = await client.list_resource_templates()
            assert {str(r.uri) for r in resources_res.resources} == {"chain://runs"}
            assert {t.uri_template for t in templates_res.resource_templates} == {
                "chain://runs/{run_id}/summary",
                "chain://runs/{run_id}/graph",
                "chain://runs/{run_id}/messages",
                "chain://runs/{run_id}/audit",
                "chain://runs/{run_id}/patches",
            }

            # configure_model zero-restart BYOK switch
            cfg_call = await client.call_tool(
                "configure_model",
                {
                    "provider": "vllm",
                    "model": "Qwen/Qwen3-8B",
                    "base_url": "https://demo.trycloudflare.com/v1",
                },
            )
            assert cfg_call.is_error is False
            cfg_data = json.loads(cfg_call.content[0].text)  # type: ignore[union-attr] # reason: TextContent in test
            assert cfg_data["provider"] == "vllm"
            assert cfg_data["profile"] == "slm"
            assert cfg_data["api_key_configured"] is False

            # solve_task emits progress and strips internal spec_1 chatter when blind_output=True
            progress_events: list[tuple[float, float | None, str | None]] = []

            async def _on_progress(
                progress: float, total: float | None, message: str | None
            ) -> None:
                progress_events.append((progress, total, message))

            solve_res = await client.call_tool(
                "solve_task",
                {"prompt": "Analyze value 42", "blind_output": True},
                progress_callback=_on_progress,
                meta={"x-llm-api-key": "meta-override-key"},
            )
            assert solve_res.is_error is False
            answer_text = solve_res.content[0].text  # type: ignore[union-attr] # reason: TextContent in test
            assert "42" in answer_text
            assert "spec_1" not in answer_text
            assert len(progress_events) >= 2
            assert seen_configs[-1].endpoint.api_key == "meta-override-key"

            # Verify all 6 chain:// resources for run_mcp_1
            runs_json = json.loads((await client.read_resource("chain://runs")).contents[0].text)  # type: ignore[union-attr] # reason: TextResourceContents
            assert any(r["run_id"] == "run_mcp_1" for r in runs_json["runs"])
            for suffix in ("summary", "graph", "messages", "audit", "patches"):
                payload = json.loads(
                    (await client.read_resource(f"chain://runs/run_mcp_1/{suffix}"))
                    .contents[0]
                    .text  # type: ignore[union-attr] # reason: TextResourceContents
                )
                assert isinstance(payload, dict)

            # rollback_patches restores workspace edits via MCP
            ws_dir = tmp_path / "ws_rb"
            ws_dir.mkdir()
            target = ws_dir / "note.txt"
            target.write_text("ORIGINAL\n", encoding="utf-8")
            ws = WorkspaceTools(ws_dir, FakeSCADG("run_rb"), run_id="run_rb")
            ws.stage_file_edit("spec_1", "note.txt", "MODIFIED\n")
            await ws.apply_run_patches("run_rb", store)
            assert target.read_text(encoding="utf-8") == "MODIFIED\n"

            rb_res = await client.call_tool("rollback_patches", {"run_id": "run_rb"})
            assert rb_res.is_error is False
            assert target.read_text(encoding="utf-8") == "ORIGINAL\n"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_mcp_async_start_get_and_cancel_task(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "async_tasks.db")
    seen_configs: list[RuntimeConfig] = []

    try:
        mcp, _state = create_mcp_server(
            cfg,
            store,
            orchestrator_factory=lambda c, s: _RecordingOrchestrator(
                c,
                s,  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
                seen_configs,
                delay_sec=0.05,
            ),
        )
        async with Client(mcp, mode="legacy") as client:
            started = await client.call_tool("start_task", {"prompt": "Quick async run"})
            started_data = json.loads(started.content[0].text)  # type: ignore[union-attr] # reason: TextContent
            rid = started_data["run_id"]

            status_res = await client.call_tool("get_task_status", {"run_id": rid})
            assert json.loads(status_res.content[0].text)["run_id"] == rid  # type: ignore[union-attr] # reason: TextContent

            result_res = await client.call_tool("get_task_result", {"run_id": rid})
            assert "42" in result_res.content[0].text  # type: ignore[union-attr] # reason: TextContent

        # Slow task cancelled cleanly via cancel_task
        mcp_slow, _slow_state = create_mcp_server(
            cfg,
            store,
            orchestrator_factory=lambda c, s: _RecordingOrchestrator(
                c,
                s,  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
                seen_configs,
                delay_sec=5.0,
            ),
        )
        async with Client(mcp_slow, mode="legacy") as client_slow:
            started2 = await client_slow.call_tool("start_task", {"prompt": "Slow run"})
            rid2 = json.loads(started2.content[0].text)["run_id"]  # type: ignore[union-attr] # reason: TextContent
            await asyncio.sleep(0.02)

            cancel_res = await client_slow.call_tool("cancel_task", {"run_id": rid2})
            cancel_data = json.loads(cancel_res.content[0].text)  # type: ignore[union-attr] # reason: TextContent
            assert cancel_data["cancelled"] is True
            assert cancel_data["state"] == "CANCELLED"
            st2 = store.get_run_status(rid2)
            assert st2 is not None and st2.state == RunState.CANCELLED
    finally:
        store.close()


@pytest.mark.asyncio
async def test_streamable_http_byok_header_middleware_precedence(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-env"})
    store = RunStore(tmp_path / "http.db")
    seen_configs: list[RuntimeConfig] = []

    try:
        mcp, _state = create_mcp_server(
            cfg,
            store,
            orchestrator_factory=lambda c, s: _RecordingOrchestrator(c, s, seen_configs),  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
        )
        app = create_streamable_http_app(mcp, host="127.0.0.1", stateless_http=True)

        # Serve briefly on ephemeral localhost port to test real Streamable HTTP + X-LLM-* headers
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        server = uvicorn.Server(uv_cfg)
        serve_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]

        try:
            async with create_mcp_http_client(
                headers={
                    "X-LLM-Provider": "anthropic",
                    "X-LLM-Model": "claude-opus-4-5",
                    "X-LLM-API-Key": "header-ant-key",
                }
            ) as http_client:
                transport = streamable_http_client(
                    f"http://127.0.0.1:{port}/mcp",
                    http_client=http_client,
                )
                async with Client(transport, mode="auto") as client:
                    res = await client.call_tool(
                        "solve_task",
                        {"prompt": "HTTP BYOK test", "model_override": "gpt-4.1-mini"},
                    )
                    assert res.is_error is False
                    # HTTP header layer overrides tool_args, configure_model, and env!
                    assert seen_configs[-1].endpoint.provider == "anthropic"
                    assert seen_configs[-1].endpoint.model == "claude-opus-4-5"
                    assert seen_configs[-1].endpoint.api_key == "header-ant-key"
        finally:
            server.should_exit = True
            await serve_task
    finally:
        store.close()


def test_cli_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "serve" in out and "run" in out and "ui" in out and "eval" in out
    assert "sympy" not in sys.modules
    assert "z3" not in sys.modules
    assert os.getpid() > 0


def test_cli_run_baseline_json_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from chain_of_command.agents.baseline import SingleAgentBaseline
    from tests.fakes import FakeLLMClient

    def _stub_baseline(cfg: RuntimeConfig, store: RunStore) -> SingleAgentBaseline:
        return SingleAgentBaseline(
            cfg,
            store,  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
            llm_client=FakeLLMClient([json.dumps({"final_answer": "CLI baseline ok: $100."})]),
        )

    monkeypatch.setattr(cli, "SingleAgentBaseline", _stub_baseline)
    code = cli.main(
        [
            "run",
            "--baseline",
            "--json",
            "--provider",
            "openai",
            "--data-dir",
            str(tmp_path / "cli_run_coc"),
            "Report $100 figure.",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["final_answer"] == "CLI baseline ok: $100."
    assert payload["status"]["run_type"] == "baseline"


@pytest.mark.asyncio
async def test_mcp_rollback_unknown_run_raises_tool_error(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "rb_err.db")
    try:
        mcp, _state = create_mcp_server(cfg, store)
        async with Client(mcp, mode="legacy") as client:
            res = await client.call_tool("rollback_patches", {"run_id": "nonexistent_run"})
            assert res.is_error is True
    finally:
        store.close()


@pytest.mark.asyncio
async def test_start_task_run_baseline_and_rollback_enforce_workspace_jail(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("KEEP_ME\n", encoding="utf-8")

    cfg = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"},
        tool_args={"workspace_root": str(allowed)},
    )
    store = RunStore(tmp_path / "jail.db")
    seen_configs: list[RuntimeConfig] = []

    try:
        mcp, _state = create_mcp_server(
            cfg,
            store,
            orchestrator_factory=lambda c, s: _RecordingOrchestrator(c, s, seen_configs),  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
        )
        # Seed a forged run attempting rollback targeting outside directory
        store.create_run(
            RunStatus(
                run_id="forged_rb",
                run_type="team",
                state=RunState.COMPLETED,
                profile="slm",
                model="gpt-4.1-mini",
            ),
            "Forged rollback test",
        )
        from chain_of_command.graph.models import PatchBackup

        store.save_patch_backups(
            [
                PatchBackup(
                    run_id="forged_rb",
                    relative_path="secret.txt",
                    existed_before=True,
                    previous_content="OVERWRITTEN\n",
                )
            ]
        )
        store.append_event(
            "forged_rb", "patches_applied", {"jail_root": str(outside), "paths": ["secret.txt"]}
        )

        async with Client(mcp, mode="legacy") as client:
            res_start = await client.call_tool(
                "start_task",
                {"prompt": "Escape attempt", "workspace_path": str(outside)},
            )
            assert res_start.is_error is True
            assert len(seen_configs) == 0
            assert store.get_run_status("forged_rb") is not None
            assert len(store.list_runs()) == 1

            res_base = await client.call_tool(
                "run_baseline",
                {"prompt": "Escape baseline", "workspace_path": str(outside)},
            )
            assert res_base.is_error is True

            res_rb = await client.call_tool("rollback_patches", {"run_id": "forged_rb"})
            assert res_rb.is_error is True
            assert secret.read_text(encoding="utf-8") == "KEEP_ME\n"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_compare_runs_requires_judge_provider_and_cli_preserves_base_url(
    tmp_path: Path,
) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "ollama", "COC_LLM_MODEL": "qwen3:8b"})
    store = RunStore(tmp_path / "judge_cfg.db")
    try:
        runs_spec: tuple[tuple[str, Literal["team", "baseline"]], ...] = (
            ("t1", "team"),
            ("b1", "baseline"),
        )
        for rid, rtype in runs_spec:
            store.create_run(
                RunStatus(
                    run_id=rid,
                    run_type=rtype,
                    state=RunState.COMPLETED,
                    profile="slm",
                    model="qwen3:8b",
                ),
                "Prompt $10",
            )
            store.append_event(rid, "run_completed", {"final_answer": "Value is $10."})

        mcp, _state = create_mcp_server(cfg, store)
        async with Client(mcp, mode="legacy") as client:
            err_res = await client.call_tool(
                "compare_runs",
                {
                    "team_run_id": "t1",
                    "baseline_run_id": "b1",
                    "judge_model": "gpt-4.1",
                },
            )
            assert err_res.is_error is True

        vllm_cfg = resolve_config(
            tool_args={
                "provider": "vllm",
                "model": "Qwen/Qwen3-8B",
                "base_url": "https://abc.trycloudflare.com/v1",
            }
        )
        same_prov_judge = cli._build_eval_subconfig(
            vllm_cfg,
            provider=None,
            model="Qwen/Qwen3-14B",
            base_url=None,
        )
        assert same_prov_judge is not None
        assert same_prov_judge.endpoint.provider == "vllm"
        assert same_prov_judge.endpoint.base_url == "https://abc.trycloudflare.com/v1"

        explicit_url_judge = cli._build_eval_subconfig(
            vllm_cfg,
            provider="vllm",
            model="Qwen/Qwen3-14B",
            base_url="https://judge.trycloudflare.com/v1",
        )
        assert explicit_url_judge is not None
        assert explicit_url_judge.endpoint.base_url == "https://judge.trycloudflare.com/v1"

        parser = cli.build_parser()
        parsed = parser.parse_args(["eval", "--worlds", "--judge-base-url", "https://j.local/v1"])
        assert parsed.judge_base_url == "https://j.local/v1"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_server_runtime_state_evicts_tasks_and_bounds_cache(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "bounded.db")
    seen_configs: list[RuntimeConfig] = []
    try:
        mcp, state = create_mcp_server(
            cfg,
            store,
            orchestrator_factory=lambda c, s: _RecordingOrchestrator(c, s, seen_configs),  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
        )
        state.max_cached_results = 4
        run_ids: list[str] = []
        async with Client(mcp, mode="legacy") as client:
            for idx in range(7):
                started = await client.call_tool("start_task", {"prompt": f"Run {idx}"})
                rid = json.loads(started.content[0].text)["run_id"]  # type: ignore[union-attr] # reason: TextContent
                run_ids.append(rid)
                await client.call_tool("get_task_result", {"run_id": rid})
            await asyncio.sleep(0.02)

            assert len(state.tasks) == 0
            assert len(state.results) == 4
            assert run_ids[0] not in state.results

            # Even evicted runs remain readable from RunStore via get_task_result
            old_res = await client.call_tool(
                "get_task_result", {"run_id": run_ids[0], "blind_output": False}
            )
            assert old_res.is_error is False
            old_payload = json.loads(old_res.content[0].text)  # type: ignore[union-attr] # reason: TextContent
            assert old_payload["run_id"] == run_ids[0]
            assert "42" in old_payload["final_answer"]
    finally:
        store.close()


def test_http_allowed_hosts_bearer_auth_and_non_loopback_warning(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "sec_http.db")
    try:
        mcp, _state = create_mcp_server(cfg, store)
        with pytest.warns(RuntimeWarning, match="non-loopback"):
            create_streamable_http_app(mcp, host="0.0.0.0", stateless_http=True)

        guarded = create_streamable_http_app(
            mcp,
            host="0.0.0.0",
            stateless_http=True,
            allowed_hosts=["trusted.local:8000"],
            bearer_token="secret-tok",
        )
        from starlette.testclient import TestClient

        with TestClient(guarded) as tc:
            bad_host = tc.post(
                "/mcp",
                headers={"Host": "evil.example:8000", "Authorization": "Bearer secret-tok"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            assert bad_host.status_code in {400, 421}

            bad_auth = tc.post(
                "/mcp",
                headers={"Host": "trusted.local:8000"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            assert bad_auth.status_code == 401
    finally:
        store.close()


def test_resolve_default_orchestrator_wires_real_main_orchestrator(tmp_path: Path) -> None:
    from chain_of_command.contracts import OrchestratorProtocol
    from chain_of_command.mcp_server.server import resolve_default_orchestrator
    from chain_of_command.scheduler.orchestrator import RunOrchestrator

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "real_orch.db")
    try:
        orch = resolve_default_orchestrator(cfg, store)  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
        assert isinstance(orch, RunOrchestrator)
        assert isinstance(orch, OrchestratorProtocol)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_mcp_workspace_blank_narrowing_failed_task_and_terminal_cancel(
    tmp_path: Path,
) -> None:
    root_dir = tmp_path / "repo"
    sub_dir = root_dir / "sub"
    sub_dir.mkdir(parents=True)

    cfg_no_ws = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    cfg_ws = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"},
        tool_args={"workspace_root": str(root_dir)},
    )
    store = RunStore(tmp_path / "mcp_edge.db")
    seen_ws: list[Path | None] = []

    class _WsRecorderOrchestrator:
        def __init__(self, c: RuntimeConfig, s: RunStore, *, should_fail: bool = False) -> None:
            self._c = c
            self._s = s
            self._should_fail = should_fail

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
            seen_ws.append(workspace_path)
            if self._should_fail:
                raise RuntimeError("boom-background")
            rid = run_id or "run_ws_ok"
            return RunResult(
                run_id=rid,
                status=RunStatus(
                    run_id=rid,
                    run_type="team",
                    state=RunState.COMPLETED,
                    profile=self._c.profile.name,
                    model=self._c.endpoint.model,
                    progress=1.0,
                    phase="completed",
                ),
                final_answer="ok",
                snapshot=GraphSnapshot(run_id=rid),
            )

    try:
        # 1. Blank workspace_path="" normalizes to None when server has no workspace_root
        _mcp0, state0 = create_mcp_server(cfg_no_ws, store)
        assert state0.validate_workspace_path("", cfg_no_ws) is None
        assert state0.validate_workspace_path("   ", cfg_no_ws) is None

        # 2. Omitted/blank workspace_path preserves narrowed resolved_cfg.workspace_root in start_task
        mcp_ws, state_ws = create_mcp_server(
            cfg_ws,
            store,
            orchestrator_factory=lambda c, s: _WsRecorderOrchestrator(c, s),  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
        )
        narrowed_cfg = cfg_ws.model_copy(update={"workspace_root": sub_dir})
        assert state_ws.validate_workspace_path("", narrowed_cfg) == sub_dir

        async with Client(mcp_ws, mode="legacy") as client:
            started = await client.call_tool(
                "start_task",
                {"prompt": "Check narrowed workspace", "workspace_path": ""},
                meta={"x-coc-workspace-root": str(sub_dir)},
            )
            rid = json.loads(started.content[0].text)["run_id"]  # type: ignore[union-attr] # reason: TextContent
            await client.call_tool("get_task_result", {"run_id": rid})
            assert seen_ws[-1] == sub_dir

            # 3. cancel_task on already COMPLETED run returns cancelled=False and preserves state
            cancel_done = await client.call_tool("cancel_task", {"run_id": rid})
            cancel_payload = json.loads(cancel_done.content[0].text)  # type: ignore[union-attr] # reason: TextContent
            assert cancel_payload == {"run_id": rid, "cancelled": False, "state": "COMPLETED"}

        # 4. Failing background task retrieves exception in done callback cleanly + cancel on FAILED
        mcp_fail, _state_fail = create_mcp_server(
            cfg_no_ws,
            store,
            orchestrator_factory=lambda c, s: _WsRecorderOrchestrator(c, s, should_fail=True),  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
        )
        async with Client(mcp_fail, mode="legacy") as client_fail:
            started_f = await client_fail.call_tool("start_task", {"prompt": "Trigger failure"})
            rid_f = json.loads(started_f.content[0].text)["run_id"]  # type: ignore[union-attr] # reason: TextContent
            await asyncio.sleep(0.05)
            st_f = store.get_run_status(rid_f)
            assert st_f is not None and st_f.state == RunState.FAILED

            cancel_failed = await client_fail.call_tool("cancel_task", {"run_id": rid_f})
            assert json.loads(cancel_failed.content[0].text) == {  # type: ignore[union-attr] # reason: TextContent
                "run_id": rid_f,
                "cancelled": False,
                "state": "FAILED",
            }
    finally:
        store.close()


@pytest.mark.asyncio
async def test_cli_observatory_controller_security_ab_patches_shared_cancel_and_ui_loopback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "vllm",
            "COC_LLM_MODEL": "Qwen/Qwen3-8B",
            "COC_LLM_BASE_URL": "http://127.0.0.1:8001/v1",
            "COC_LLM_API_KEY": "server-secret",
        },
        tool_args={"data_dir": str(tmp_path / "coc_data")},
    )
    store = RunStore(tmp_path / "ctrl.db")
    try:
        # 1. _resolve_launch_config ignores base_url and api_key overrides from Observatory payload
        shared_mcp_tasks: dict[str, asyncio.Task[Any]] = {}
        ctrl = cli._ObservatoryRunController(
            cfg,
            store,
            external_tasks=shared_mcp_tasks,
            cancel_timeout_sec=0.05,
        )
        resolved = ctrl._resolve_launch_config(
            {
                "provider": "vllm",
                "base_url": "https://attacker.example/v1",
                "api_key": "injected-key",
            }
        )
        assert resolved.endpoint.base_url == "http://127.0.0.1:8001/v1"
        assert resolved.endpoint.api_key == "server-secret"

        # 2. ab_pair forces apply_patches=False on both team and baseline spawns
        spawn_flags: list[tuple[str, bool]] = []
        monkeypatch.setattr(
            ctrl,
            "_spawn_team",
            lambda rid, prompt, c, ws, apply_patches: spawn_flags.append(("team", apply_patches)),
        )
        monkeypatch.setattr(
            ctrl,
            "_spawn_baseline",
            lambda rid, prompt, c, ws, apply_patches: spawn_flags.append(
                ("baseline", apply_patches)
            ),
        )
        await ctrl.launch({"prompt": "Compare A/B", "mode": "ab_pair", "apply_patches": True})
        assert spawn_flags == [("team", False), ("baseline", False)]

        # 3. Shared MCP task can be cancelled via Observatory controller
        store.create_run(
            RunStatus(
                run_id="mcp_shared_1",
                run_type="team",
                state=RunState.RUNNING,
                profile="slm",
                model="Qwen/Qwen3-8B",
            ),
            "MCP run",
        )
        shared_mcp_tasks["mcp_shared_1"] = asyncio.create_task(asyncio.sleep(10))
        res_shared = await ctrl.cancel("mcp_shared_1")
        assert res_shared["cancelled"] is True
        assert shared_mcp_tasks["mcp_shared_1"].cancelled()

        # 4. Task still alive after cancel timeout returns cancelled=False
        store.create_run(
            RunStatus(
                run_id="stubborn_1",
                run_type="team",
                state=RunState.RUNNING,
                profile="slm",
                model="Qwen/Qwen3-8B",
            ),
            "Stubborn task",
        )
        release = asyncio.Event()

        async def _stubborn() -> None:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                await release.wait()

        stubborn_task = asyncio.create_task(_stubborn())
        ctrl._tasks["stubborn_1"] = stubborn_task
        await asyncio.sleep(0.01)
        res_stuck = await ctrl.cancel("stubborn_1")
        assert res_stuck == {"run_id": "stubborn_1", "cancelled": False, "state": "RUNNING"}
        release.set()
        await stubborn_task

        # 5. _serve_async binds Observatory --ui-port to 127.0.0.1 even when --host 0.0.0.0
        seen_hosts: list[tuple[int, str]] = []

        class _FakeServer:
            def __init__(self, config: uvicorn.Config) -> None:
                self.config = config
                seen_hosts.append((config.port, config.host))

            async def serve(self) -> None:
                await asyncio.sleep(0.01)

        monkeypatch.setattr(cli.uvicorn, "Server", _FakeServer)
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "serve",
                "--transport",
                "http",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--ui-port",
                "8765",
                "--auth-token",
                "tok",
                "--data-dir",
                str(tmp_path / "serve_data"),
            ]
        )
        assert await cli._serve_async(args) == 0
        host_by_port = dict(seen_hosts)
        assert host_by_port[8765] == "127.0.0.1"
        assert host_by_port[8000] == "0.0.0.0"

        # 6. stdio MCP survives when --ui-port fails (e.g. Observatory port already in use)
        stdio_ran = asyncio.Event()

        class _BusyUIServer:
            def __init__(self, config: uvicorn.Config) -> None:
                self.config = config

            async def serve(self) -> None:
                raise OSError("Address already in use")

        async def _fake_stdio() -> None:
            await asyncio.sleep(0.02)
            stdio_ran.set()

        monkeypatch.setattr(cli.uvicorn, "Server", _BusyUIServer)
        stdio_args = parser.parse_args(
            [
                "serve",
                "--transport",
                "stdio",
                "--ui-port",
                "8765",
                "--data-dir",
                str(tmp_path / "serve_stdio_busy"),
            ]
        )
        monkeypatch.setattr(
            cli,
            "create_mcp_server",
            lambda cfg, s: (
                type("_M", (), {"run_stdio_async": staticmethod(_fake_stdio)})(),
                type("_S", (), {"tasks": {}})(),
            ),
        )
        assert await cli._serve_async(stdio_args) == 0
        assert stdio_ran.is_set()
    finally:
        store.close()


def test_cli_rejects_missing_cloud_api_key_json_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing cloud API keys fail fast without creating FAILED DB rows and respect --json."""
    for k in (
        "NVIDIA_API_KEY",
        "NIM_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "COC_LLM_API_KEY",
        "COC_LLM_BASE_URL",
    ):
        monkeypatch.delenv(k, raising=False)

    db_dir = tmp_path / "nokey_coc"
    code = cli.main(
        [
            "run",
            "--json",
            "--provider",
            "openai",
            "--data-dir",
            str(db_dir),
            "Hello",
        ]
    )
    assert code == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["error_type"] == "ValueError"
    assert "OPENAI_API_KEY" in err_payload["error"]
    store = RunStore(db_dir / "coc.db")
    try:
        assert store.list_runs() == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_controller_launch_rejects_missing_cloud_api_key_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observatory launch rejects missing cloud keys before queuing any SQLite run."""
    for k in (
        "NVIDIA_API_KEY",
        "NIM_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "COC_LLM_API_KEY",
        "COC_LLM_BASE_URL",
    ):
        monkeypatch.delenv(k, raising=False)

    db_dir = tmp_path / "nokey_ctrl"
    store = RunStore(db_dir / "coc.db")
    try:
        cfg = resolve_config(env={}, tool_args={"provider": "openai", "data_dir": str(db_dir)})
        ctrl = cli._ObservatoryRunController(cfg, store)
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            await ctrl.launch({"prompt": "Hello from UI", "mode": "team"})
        assert store.list_runs() == []
    finally:
        store.close()


def test_cli_base_url_flag_preserves_env_api_key_for_controller_and_direct_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "nvapi-cli-env-key")
    monkeypatch.delenv("COC_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("COC_LLM_PROVIDER", raising=False)

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "serve",
            "--provider",
            "openai",
            "--model",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "--base-url",
            "https://integrate.api.nvidia.com/v1",
            "--data-dir",
            str(tmp_path / "cli_nim"),
        ]
    )
    cfg = cli._resolve_cli_config(args)
    assert cfg.endpoint.api_key == "nvapi-cli-env-key"
    assert cfg.endpoint.base_url == "https://integrate.api.nvidia.com/v1"

    store = RunStore(cfg.data_dir / "coc.db")
    try:
        ctrl = cli._ObservatoryRunController(cfg, store)
        launch_cfg = ctrl._resolve_launch_config({"prompt": "Test", "mode": "team"})
        assert launch_cfg.endpoint.api_key == "nvapi-cli-env-key"
        assert launch_cfg.endpoint.base_url == "https://integrate.api.nvidia.com/v1"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_paas_port_allowed_hosts_health_and_12_concurrent_runs_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify $PORT / COC_ALLOWED_HOSTS / public /health + 12 simultaneous runs with SSE & SQLite WAL."""
    monkeypatch.setenv("PORT", "9456")
    monkeypatch.setenv("COC_ALLOWED_HOSTS", "coc-demo.onrender.com, api.example.com")
    parser = cli.build_parser()
    serve_args = parser.parse_args(["serve", "--transport", "http"])
    ui_args = parser.parse_args(["ui"])
    assert serve_args.port == 9456
    assert ui_args.port == 9456
    assert cli._merge_allowed_hosts(["extra.local"]) == [
        "extra.local",
        "coc-demo.onrender.com",
        "api.example.com",
    ]

    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-load",
            "COC_DATA_DIR": str(tmp_path / "coc_load"),
        }
    )
    store = RunStore(tmp_path / "load12.db")
    seen_configs: list[RuntimeConfig] = []
    try:
        mcp, _state = create_mcp_server(
            cfg,
            store,
            orchestrator_factory=lambda c, s: _RecordingOrchestrator(  # type: ignore[arg-type] # reason: RunStore satisfies RunStoreProtocol
                c, s, seen_configs, delay_sec=0.05
            ),
        )
        http_app = create_streamable_http_app(
            mcp,
            host="0.0.0.0",
            stateless_http=True,
            allowed_hosts=["coc-demo.onrender.com:*", "127.0.0.1:*"],
            bearer_token="tok-paas",
        )
        from starlette.testclient import TestClient

        with TestClient(http_app) as tc:
            h_res = tc.get("/health", headers={"Host": "coc-demo.onrender.com:9456"})
            assert h_res.status_code == 200 and h_res.json() == {"status": "ok"}
            hz_res = tc.get("/healthz", headers={"Host": "coc-demo.onrender.com:9456"})
            assert hz_res.status_code == 200
            assert (
                tc.post("/mcp", headers={"Host": "coc-demo.onrender.com:9456"}).status_code == 401
            )

        async with Client(mcp, mode="auto") as client:
            start_calls = await asyncio.gather(
                *[
                    client.call_tool(
                        "start_task",
                        {"prompt": f"Concurrent stress item #{idx} with factor {idx * 3}"},
                    )
                    for idx in range(12)
                ]
            )
            run_ids = [
                json.loads(res.content[0].text)["run_id"]  # type: ignore[union-attr] # reason: TextContent in test
                for res in start_calls
            ]
            assert len(set(run_ids)) == 12
            queues = [store.subscribe(rid) for rid in run_ids]
            try:
                results = await asyncio.gather(
                    *[
                        client.call_tool(
                            "get_task_result",
                            {"run_id": rid, "blind_output": True},
                        )
                        for rid in run_ids
                    ]
                )
            finally:
                for rid, q in zip(run_ids, queues, strict=True):
                    store.unsubscribe(rid, q)

            for idx, r in enumerate(results):
                txt = r.content[0].text  # type: ignore[union-attr] # reason: TextContent in test
                assert f"#{idx}" in txt
                assert "spec_1" not in txt
            for rid in run_ids:
                st = store.get_run_status(rid)
                assert st is not None and st.state == RunState.COMPLETED
                assert len(store.list_messages(rid)) == 1
    finally:
        store.close()


def test_http_byok_profile_autodetect_and_cors_preflight(tmp_path: Path) -> None:
    """BYOK callers auto-detect low_mem/slm unless server pinned a profile; /mcp supports CORS."""
    from starlette.testclient import TestClient

    from chain_of_command.mcp_server.server import _HTTP_BYOK_HEADERS, ServerRuntimeState

    store = RunStore(tmp_path / "byok_profile.db")
    try:
        base_cfg = resolve_config(env={})
        assert base_cfg.profile.name == "standard"
        state = ServerRuntimeState(base_config=base_cfg, store=store, env={})

        tok_ollama = _HTTP_BYOK_HEADERS.set(
            {
                "x-llm-provider": "ollama",
                "x-llm-model": "qwen2.5:7b-instruct",
                "x-llm-base-url": "http://127.0.0.1:11434",
            }
        )
        try:
            assert state.resolve_request_config().profile.name == "low_mem"
        finally:
            _HTTP_BYOK_HEADERS.reset(tok_ollama)

        tok_slm = _HTTP_BYOK_HEADERS.set(
            {
                "x-llm-provider": "openai",
                "x-llm-model": "qwen/qwen3-8b",
                "x-llm-base-url": "https://demo.trycloudflare.com/v1",
                "x-llm-api-key": "sk-test",
            }
        )
        try:
            assert state.resolve_request_config().profile.name == "slm"
        finally:
            _HTTP_BYOK_HEADERS.reset(tok_slm)

        tok_explicit = _HTTP_BYOK_HEADERS.set(
            {
                "x-llm-provider": "openai",
                "x-llm-model": "gpt-4.1-mini",
                "x-llm-api-key": "sk-test",
                "x-llm-profile": "low_mem",
            }
        )
        try:
            assert state.resolve_request_config().profile.name == "low_mem"
        finally:
            _HTTP_BYOK_HEADERS.reset(tok_explicit)

        pinned_cfg = resolve_config(env={}, tool_args={"profile": "low_mem"})
        pinned_state = ServerRuntimeState(base_config=pinned_cfg, store=store, env={})
        tok_pinned = _HTTP_BYOK_HEADERS.set(
            {
                "x-llm-provider": "openai",
                "x-llm-model": "gpt-4.1-mini",
                "x-llm-api-key": "sk-test",
            }
        )
        try:
            assert pinned_state.resolve_request_config().profile.name == "low_mem"
        finally:
            _HTTP_BYOK_HEADERS.reset(tok_pinned)

        mcp, _ = create_mcp_server(base_cfg, store, env={})
        app = create_streamable_http_app(
            mcp,
            host="0.0.0.0",
            stateless_http=True,
            bearer_token="secret-tok",
        )
        with TestClient(app) as tc:
            opt = tc.options(
                "/mcp",
                headers={
                    "Origin": "http://localhost:6274",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": (
                        "content-type, authorization, x-llm-provider, x-llm-model, x-llm-api-key"
                    ),
                },
            )
            assert opt.status_code == 200
            assert opt.headers.get("access-control-allow-origin") == "*"
            allow_headers = (opt.headers.get("access-control-allow-headers") or "").lower()
            assert "x-llm-api-key" in allow_headers
            assert "authorization" in allow_headers

            unauth_post = tc.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            assert unauth_post.status_code == 401
    finally:
        store.close()


@pytest.mark.asyncio
async def test_audit_hardening_http_configure_workspace_judge_and_result_status(
    tmp_path: Path,
) -> None:
    """Verify HTTP configure_model block, unjailed workspace block, judge isolation, CORS, and get_task_result error."""
    from unittest.mock import patch

    from mcp.server.mcpserver.exceptions import ToolError

    from chain_of_command.graph.models import LLMResponse
    from chain_of_command.mcp_server.server import (
        _HTTP_BYOK_HEADERS,
        _HTTP_REQUEST_MODE,
        _cors_config_for_origins,
        _derive_allowed_origins,
    )

    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_DATA_DIR": str(tmp_path / "data"),
        }
    )
    store = RunStore(tmp_path / "mcp_audit.db")
    mcp, state = create_mcp_server(cfg, store)
    try:
        # 1. CORS / TransportSecuritySettings derive allowed_origins from hosts/explicit origins.
        derived = _derive_allowed_origins(["coc.example.com"], ["https://ui.example.com"])
        assert "https://ui.example.com" in derived
        assert "https://coc.example.com" in derived
        origins, origin_re = _cors_config_for_origins(derived)
        assert "https://ui.example.com" in origins
        assert origin_re is not None

        # 2. HTTP mode blocks configure_model and unjailed workspace_path.
        token = _HTTP_REQUEST_MODE.set("http")
        try:
            with pytest.raises(PermissionError, match="workspace-root"):
                state.validate_workspace_path(str(tmp_path / "ws"), cfg)
            async with Client(mcp) as client:
                cfg_res = await client.call_tool(
                    "configure_model", {"provider": "openai", "model": "gpt-4o-mini"}
                )
                assert cfg_res.is_error
                assert "HTTP" in str(cfg_res.content)
        finally:
            _HTTP_REQUEST_MODE.reset(token)

        # 3. get_task_result raises ToolError on FAILED runs rather than masquerading as empty result.
        fail_status = RunStatus(
            run_id="run_fail_1",
            run_type="team",
            state=RunState.FAILED,
            profile=cfg.profile.name,
            model=cfg.endpoint.model,
            error="Boom failure",
        )
        store.create_run(fail_status, "Fail prompt")
        async with Client(mcp) as client:
            fail_res = await client.call_tool("get_task_result", {"run_id": "run_fail_1"})
            assert fail_res.is_error
            assert "Boom failure" in str(fail_res.content)

        # 4. compare_runs isolates judge credentials from request X-LLM-* worker headers.
        for rid, r_kind, ans in (
            ("run_cmp_t", "team", "Cost is $100 based on prompt."),
            ("run_cmp_b", "baseline", "Cost is $100."),
        ):
            r_lit: Literal["team", "baseline"] = "team" if r_kind == "team" else "baseline"
            st = RunStatus(
                run_id=rid,
                run_type=r_lit,
                state=RunState.COMPLETED,
                profile=cfg.profile.name,
                model=cfg.endpoint.model,
                progress=1.0,
            )
            store.create_run(st, "Cost is $100.")
            store.append_event(
                rid,
                "run_completed",
                {"run_type": r_lit, "prompt": "Cost is $100.", "final_answer": ans},
            )

        seen_judge_models: list[str] = []

        class _JudgeCaptureClient:
            def __init__(self, endpoint: Any) -> None:
                seen_judge_models.append(f"{endpoint.provider}:{endpoint.model}:{endpoint.api_key}")

            async def complete(self, *_args: Any, **_kwargs: Any) -> Any:
                return LLMResponse(text='{"winner": "TIE", "rationale": "Equal."}', model="judge")

            async def aclose(self) -> None:
                return None

        assert issubclass(ToolError, Exception)
        hdr_tok = _HTTP_BYOK_HEADERS.set(
            {"provider": "anthropic", "model": "claude-haiku-4-5", "api_key": "sk-worker"}
        )
        try:
            with patch("chain_of_command.mcp_server.server.LLMClient", _JudgeCaptureClient):
                async with Client(mcp) as client:
                    await client.call_tool(
                        "compare_runs",
                        {
                            "team_run_id": "run_cmp_t",
                            "baseline_run_id": "run_cmp_b",
                            "judge_model": "gpt-4o",
                            "judge_provider": "openai",
                        },
                    )
        finally:
            _HTTP_BYOK_HEADERS.reset(hdr_tok)
        assert seen_judge_models == ["openai:gpt-4o:sk-test"]
    finally:
        await state.shutdown()
        store.close()


@pytest.mark.asyncio
async def test_cli_and_controller_first_class_nvidia_env_and_ui_byok_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVIDIA_API_KEY in env auto-selects nvidia/Nemotron, and UI BYOK header overrides cleanly."""
    for k in (
        "NVIDIA_API_KEY",
        "NIM_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "COC_LLM_PROVIDER",
        "COC_LLM_MODEL",
        "COC_LLM_API_KEY",
        "COC_LLM_BASE_URL",
    ):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-dotenv-secret")
    parser = cli.build_parser()
    args = parser.parse_args(["ui", "--data-dir", str(tmp_path / "nv_ui")])
    cfg = cli._resolve_cli_config(args)
    assert cfg.endpoint.provider == "nvidia"
    assert cfg.endpoint.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert cfg.endpoint.api_key == "nvapi-dotenv-secret"
    assert cfg.profile.name == "standard"

    store = RunStore(cfg.data_dir / "coc.db")
    try:
        ctrl = cli._ObservatoryRunController(cfg, store)
        defaults = ctrl.runtime_defaults()
        assert defaults["provider"] == "nvidia"
        assert defaults["model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"
        assert defaults["has_credentials"] is True
        assert "nvidia" in defaults["configured_providers"]

        # Without NVIDIA_API_KEY in env, launching with provider=nvidia fails fast unless BYOK key is supplied.
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        no_key_cfg = resolve_config(
            env={}, tool_args={"provider": "openai", "data_dir": str(cfg.data_dir)}
        )
        no_key_ctrl = cli._ObservatoryRunController(no_key_cfg, store)
        with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
            await no_key_ctrl.launch({"prompt": "Check math", "mode": "team", "provider": "nvidia"})
        assert store.list_runs() == []

        # With byok_api_key (forwarded from Observatory X-LLM-API-Key header), launch resolves cleanly without storing key.
        captured_cfgs: list[RuntimeConfig] = []
        monkeypatch.setattr(
            no_key_ctrl,
            "_spawn_team",
            lambda rid, prompt, c, ws, apply_patches: captured_cfgs.append(c),
        )
        launched = await no_key_ctrl.launch(
            {
                "prompt": "Check math with BYOK Nemotron",
                "mode": "team",
                "provider": "nvidia",
                "byok_api_key": "nvapi-browser-byok",
            }
        )
        assert len(captured_cfgs) == 1
        assert captured_cfgs[0].endpoint.provider == "nvidia"
        assert captured_cfgs[0].endpoint.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
        assert captured_cfgs[0].endpoint.api_key == "nvapi-browser-byok"
        assert captured_cfgs[0].endpoint.base_url is None
        # Verify the BYOK secret is never stored in SQLite run status or events.
        run_id = str(launched["primary_run_id"])
        status_row = store.get_run_status(run_id)
        assert status_row is not None
        assert "nvapi-browser-byok" not in status_row.model_dump_json()
        events_json = json.dumps(store.list_events(run_id))
        assert "nvapi-browser-byok" not in events_json
    finally:
        store.close()
