"""Tests for Task 6: WorkspaceTools, PythonSandbox, and opt-in WebTools."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from chain_of_command.contracts import (
    SandboxProtocol,
    WebToolsProtocol,
    WorkspaceToolsProtocol,
)
from chain_of_command.graph.models import CommitResult, EvidenceSourceType, GraphDelta
from chain_of_command.tools.sandbox import _MAX_EVIDENCE_STDOUT_CHARS, PythonSandbox
from chain_of_command.tools.web_search import _MAX_RESPONSE_BYTES, WebTools
from chain_of_command.tools.workspace import WorkspaceTools
from tests.fakes import FakeRunStore, FakeSCADG


def test_tool_classes_satisfy_frozen_protocols(tmp_path: Path) -> None:
    scadg = FakeSCADG("run_proto")
    ws = WorkspaceTools(tmp_path, scadg)
    sbx = PythonSandbox()
    web = WebTools(enabled=False)

    assert isinstance(ws, WorkspaceToolsProtocol)
    assert isinstance(sbx, SandboxProtocol)
    assert isinstance(web, WebToolsProtocol)


def test_workspace_disabled_when_jail_root_is_none() -> None:
    scadg = FakeSCADG("run_disabled")
    ws = WorkspaceTools(None, scadg)

    with pytest.raises(PermissionError, match="disabled"):
        ws.list_files()
    with pytest.raises(PermissionError, match="disabled"):
        ws.read_file("README.md")
    with pytest.raises(PermissionError, match="disabled"):
        ws.search_files("foo")
    with pytest.raises(PermissionError, match="disabled"):
        ws.stage_file_edit("spec_1", "a.txt", "hello")


def test_workspace_path_jail_blocks_traversal_and_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jail = tmp_path / "jail"
    outside = tmp_path / "outside"
    jail.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("TOP_SECRET_DATA", encoding="utf-8")
    inside = jail / "notes.txt"
    inside.write_text("line1\nline2\nline3\n", encoding="utf-8")

    scadg = FakeSCADG("run_jail")
    ws = WorkspaceTools(jail, scadg)

    # Traversal attempts fail before disk I/O
    with pytest.raises(PermissionError):
        ws.read_file("../../etc/passwd")
    with pytest.raises(PermissionError):
        ws.read_file("../outside/secret.txt")
    with pytest.raises(PermissionError):
        ws.stage_file_edit("spec_1", "../outside/pwned.txt", "bad")

    # Outside symlink test (real OS symlink when permitted, deterministic realpath fallback otherwise)
    link_path = jail / "escape_link.txt"
    symlink_created = False
    try:
        os.symlink(secret, link_path)
        symlink_created = True
    except OSError:
        symlink_created = False

    if symlink_created:
        with pytest.raises(PermissionError):
            ws.read_file("escape_link.txt")
        assert "escape_link.txt" not in ws.list_files()
    else:
        real_realpath = os.path.realpath
        resolved_secret = str(secret.resolve())

        def _fake_realpath(p: Any, *, strict: bool = False) -> str:
            if str(p).endswith("escape_link.txt"):
                return resolved_secret
            return real_realpath(p, strict=strict)

        monkeypatch.setattr(os.path, "realpath", _fake_realpath)
        with pytest.raises(PermissionError):
            ws.read_file("escape_link.txt")
        monkeypatch.undo()

    # Valid read commits FILE EvidenceNode with exact SHA-256
    ev, text = ws.read_file("notes.txt", start_line=1, end_line=2)
    expected_sha = hashlib.sha256(inside.read_bytes()).hexdigest()
    assert text == "line1\nline2"
    assert ev.source_type == EvidenceSourceType.FILE
    assert ev.code_hash == expected_sha
    assert ev.locator == "notes.txt:L1-L2"
    snap = scadg.get_snapshot()
    assert any(node.id == ev.id and node.code_hash == expected_sha for node in snap.evidence)

    # Search works inside jail
    hits = ws.search_files("line2")
    assert hits == ["notes.txt:2:line2"]


@pytest.mark.asyncio
async def test_workspace_ownership_concurrent_apply_and_rollback(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    file_a = src_dir / "a.py"
    file_b = src_dir / "b.py"
    file_a.write_text("ORIGINAL_A = 1\n", encoding="utf-8")
    file_b.write_text("ORIGINAL_B = 2\n", encoding="utf-8")

    scadg = FakeSCADG("run_1")
    store = FakeRunStore()
    ws1 = WorkspaceTools(
        tmp_path,
        scadg,
        owner_globs={"spec_1": ["src/a.py", "src/new_*.py"], "spec_2": ["src/b.py"]},
        run_id="run_1",
    )

    # Ownership enforcement: spec_1 cannot edit src/b.py
    with pytest.raises(PermissionError, match="not authorized"):
        ws1.stage_file_edit("spec_1", "src/b.py", "HIJACKED = True\n")

    # Stage edits in memory — disk stays untouched
    patch_a = ws1.stage_file_edit("spec_1", "src/a.py", "UPDATED_A = 10\n")
    ws1.stage_file_edit("spec_1", "src/new_file.py", "CREATED = True\n")
    assert not patch_a.applied
    assert file_a.read_text(encoding="utf-8") == "ORIGINAL_A = 1\n"

    # Overlay dir contains staged edits while host disk remains clean
    overlay = ws1.overlay_dir("run_1")
    try:
        assert (overlay / "src" / "a.py").read_text(encoding="utf-8") == "UPDATED_A = 10\n"
        assert file_a.read_text(encoding="utf-8") == "ORIGINAL_A = 1\n"
    finally:
        ws1.cleanup_overlays()
        assert not overlay.exists()

    # Concurrent apply_run_patches across two runs sharing the same canonical workspace root
    scadg2 = FakeSCADG("run_2")
    ws2 = WorkspaceTools(tmp_path, scadg2, run_id="run_2")
    ws2.stage_file_edit("spec_2", "src/b.py", "UPDATED_B = 20\n")

    applied_1, applied_2 = await asyncio.gather(
        ws1.apply_run_patches("run_1", store),
        ws2.apply_run_patches("run_2", store),
    )
    assert set(applied_1) == {"src/a.py", "src/new_file.py"}
    assert applied_2 == ["src/b.py"]
    assert file_a.read_text(encoding="utf-8") == "UPDATED_A = 10\n"
    assert (src_dir / "new_file.py").read_text(encoding="utf-8") == "CREATED = True\n"
    assert file_b.read_text(encoding="utf-8") == "UPDATED_B = 20\n"

    # Rollback restores byte-exact originals and removes newly created files
    restored_1 = WorkspaceTools.rollback_run_patches("run_1", store)
    assert set(restored_1) == {"src/a.py", "src/new_file.py"}
    assert file_a.read_text(encoding="utf-8") == "ORIGINAL_A = 1\n"
    assert not (src_dir / "new_file.py").exists()

    restored_2 = WorkspaceTools.rollback_run_patches("run_2", store, jail_root=tmp_path)
    assert restored_2 == ["src/b.py"]
    assert file_b.read_text(encoding="utf-8") == "ORIGINAL_B = 2\n"


@pytest.mark.asyncio
async def test_sandbox_sympy_z3_and_host_isolation() -> None:
    scadg = FakeSCADG("run_sbx")
    sbx = PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536)

    code = (
        "import sympy, z3\n"
        "x = sympy.Symbol('x')\n"
        "sol = sympy.solve(x**2 - 9, x)\n"
        "s = z3.Solver()\n"
        "a, b = z3.Ints('a b')\n"
        "s.add(a + b == 10, a > 6, b > 0)\n"
        "print('SYMPY:', sol, 'Z3:', s.check())\n"
    )
    ev, res = await sbx.execute(code, scadg, "spec_1")
    assert res.ok, f"Sandbox failed: {res.error}\n{res.stderr}"
    assert "SYMPY: [-3, 3] Z3: sat" in res.stdout
    assert ev.source_type == EvidenceSourceType.Z3_SOLVER
    assert ev.verified is True
    assert any(node.id == ev.id for node in scadg.get_snapshot().evidence)

    # Host process must NEVER have imported sympy or z3!
    assert "sympy" not in sys.modules
    assert "z3" not in sys.modules


@pytest.mark.asyncio
async def test_sandbox_execute_batch_single_spawn() -> None:
    scadg = FakeSCADG("run_batch")
    sbx = PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536)

    results = await sbx.execute_batch(
        {
            "check_1": "import os; print(os.getpid())",
            "check_2": "import os; assert 2 + 2 == 4; print(os.getpid())",
            "check_fail": "assert 10 > 20, 'budget exceeded'",
        },
        scadg,
        "det_gate",
    )
    assert results["check_1"].ok is True
    assert results["check_2"].ok is True
    assert results["check_fail"].ok is False
    assert "budget exceeded" in (results["check_fail"].error or "")
    # Both checks ran in the exact same single subprocess PID!
    assert results["check_1"].stdout.strip() == results["check_2"].stdout.strip()


@pytest.mark.asyncio
async def test_sandbox_blocks_network_process_ctypes_env_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COC_SUPER_SECRET_API_KEY", "sk-never-leak-12345")
    scadg = FakeSCADG("run_sec")
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)

    # Environment secret isolation
    _, env_res = await sbx.execute(
        "import os; print('LEAK' if 'COC_SUPER_SECRET_API_KEY' in os.environ else 'CLEAN')",
        scadg,
        "spec_sec",
    )
    assert env_res.ok is True
    assert env_res.stdout.strip() == "CLEAN"

    # Security blocklist checks in a single batch
    sec_results = await sbx.execute_batch(
        {
            "socket": "import socket; socket.socket()",
            "subprocess": "import subprocess; subprocess.run(['echo', 'hi'])",
            "os_system": "import os; os.system('echo hi')",
            "ctypes": "import ctypes; print(ctypes)",
            "urllib": "import urllib.request; urllib.request.urlopen('https://example.com')",
        },
        scadg,
        "spec_sec",
    )
    for name, res in sec_results.items():
        assert res.ok is False, f"Expected '{name}' to be blocked by sandbox"
        assert "PermissionError" in (res.error or ""), f"Unexpected error for {name}: {res.error}"

    # Infinite loop terminates cleanly at timeout
    fast_sbx = PythonSandbox(timeout_sec=1, rss_limit_mb=512, vmem_limit_mb=1536)
    ev_to, res_to = await fast_sbx.execute("while True:\n    pass", scadg, "spec_sec")
    assert res_to.ok is False
    assert res_to.timed_out is True
    assert ev_to.verified is False


@pytest.mark.asyncio
async def test_web_tools_offline_default_and_opt_in_provenance() -> None:
    scadg = FakeSCADG("run_web")

    # Disabled by default
    offline = WebTools()
    with pytest.raises(PermissionError, match="disabled"):
        await offline.web_search("test query", scadg)
    with pytest.raises(PermissionError, match="disabled"):
        await offline.web_fetch("https://example.org/report", scadg)

    # Opt-in mocked search & fetch log immutable EvidenceNodes with URL & timestamp
    def _handler(request: httpx.Request) -> httpx.Response:
        if "duckduckgo.com" in str(request.url):
            html = (
                '<html><body><a class="result__a" href="https://data.example.org/q4">Q4 Report</a>'
                '<a class="result__snippet">Revenue grew 14% to $1.2M.</a></body></html>'
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if str(request.url) == "https://data.example.org/q4":
            html = (
                "<html><head><script>var secret=1;</script></head>"
                "<body><h1>Q4 Report</h1><p>Revenue reached $1.2 million.</p></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    online = WebTools(enabled=True, provider="duckduckgo", transport=transport)

    ev_search, text_search = await online.web_search("Q4 report", scadg)
    assert ev_search.source_type == EvidenceSourceType.WEB_SEARCH
    assert ev_search.url == "https://data.example.org/q4"
    assert ev_search.retrieved_at is not None
    assert "https://data.example.org/q4" in text_search
    assert "Revenue grew 14%" in text_search

    ev_fetch, text_fetch = await online.web_fetch("https://data.example.org/q4", scadg)
    assert ev_fetch.source_type == EvidenceSourceType.WEB_FETCH
    assert ev_fetch.url == "https://data.example.org/q4"
    assert "Revenue reached $1.2 million." in text_fetch
    assert "var secret=1" not in text_fetch

    snap = scadg.get_snapshot()
    logged_ids = {node.id for node in snap.evidence}
    assert ev_search.id in logged_ids
    assert ev_fetch.id in logged_ids


@pytest.mark.asyncio
async def test_concurrent_same_file_patch_race_and_cross_restart_rollback(tmp_path: Path) -> None:
    """Review Focus #3: two concurrent runs patching the EXACT same target file + restart rollback."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    shared = src_dir / "shared.py"
    shared.write_text("VALUE = 0\n", encoding="utf-8")

    store = FakeRunStore()
    ws_a = WorkspaceTools(
        tmp_path,
        FakeSCADG("run_race_a"),
        owner_globs={"spec_1": ["src/**/*.py"]},
        run_id="run_race_a",
    )
    ws_b = WorkspaceTools(
        tmp_path,
        FakeSCADG("run_race_b"),
        owner_globs={"spec_1": ["src/**/*.py"]},
        run_id="run_race_b",
    )

    ws_a.stage_file_edit("spec_1", "src/shared.py", "VALUE = 1\n")
    ws_b.stage_file_edit("spec_1", "src/shared.py", "VALUE = 2\n")

    res_a, res_b = await asyncio.gather(
        ws_a.apply_run_patches("run_race_a", store),
        ws_b.apply_run_patches("run_race_b", store),
    )
    assert res_a == ["src/shared.py"]
    assert res_b == ["src/shared.py"]

    final_text = shared.read_text(encoding="utf-8")
    assert final_text in {"VALUE = 1\n", "VALUE = 2\n"}

    # Simulate process restart by clearing class-level root cache; rollback recovers from store events!
    WorkspaceTools._RUN_JAIL_ROOTS.clear()
    second_run = "run_race_b" if final_text == "VALUE = 2\n" else "run_race_a"
    first_run = "run_race_a" if second_run == "run_race_b" else "run_race_b"

    WorkspaceTools.rollback_run_patches(second_run, store)
    WorkspaceTools.rollback_run_patches(first_run, store)
    assert shared.read_text(encoding="utf-8") == "VALUE = 0\n"


class _AsyncYieldNoneSCADG(FakeSCADG):
    """SCADG whose commit_delta yields None via asyncio.sleep(0) before committing."""

    async def commit_delta(
        self,
        delta: GraphDelta,
        expected_version: int | None = None,
    ) -> CommitResult:
        await asyncio.sleep(0)
        return await super().commit_delta(delta, expected_version=expected_version)


@pytest.mark.asyncio
async def test_workspace_async_sleep0_commit_and_segment_glob_boundaries(tmp_path: Path) -> None:
    """PR #6 Must-Fix #5: asyncio.sleep(0) commit_delta succeeds & `*` does not cross `/`."""
    src_dir = tmp_path / "src"
    sub_dir = src_dir / "sub"
    sub_dir.mkdir(parents=True)
    (src_dir / "a.py").write_text("A = 1\n", encoding="utf-8")
    (sub_dir / "b.py").write_text("B = 2\n", encoding="utf-8")

    scadg = _AsyncYieldNoneSCADG("run_async_commit")
    ws = WorkspaceTools(
        tmp_path,
        scadg,
        owner_globs={
            "spec_flat": ["src/*.py"],
            "spec_deep": ["src/**/*.py"],
        },
        run_id="run_async_commit",
    )

    # read_file against async commit_delta yielding None must not crash and must commit EvidenceNode
    ev, excerpt = ws.read_file("src/a.py")
    await ws.flush_pending_commits()
    assert excerpt == "A = 1"
    assert any(node.id == ev.id for node in scadg.get_snapshot().evidence)

    # Segment-aware glob: `src/*.py` allows `src/a.py` but MUST reject `src/sub/b.py`!
    ws.stage_file_edit("spec_flat", "src/a.py", "A = 2\n")
    with pytest.raises(PermissionError, match="not authorized"):
        ws.stage_file_edit("spec_flat", "src/sub/b.py", "B = 99\n")

    # Recursive `src/**/*.py` allows both shallow and nested files
    ws.stage_file_edit("spec_deep", "src/a.py", "A = 3\n")
    ws.stage_file_edit("spec_deep", "src/sub/b.py", "B = 3\n")


@pytest.mark.asyncio
async def test_web_fetch_blocks_ssrf_redirects_and_caps_streamed_bytes() -> None:
    """PR #6 Must-Fix #6: SSRF private/loopback/redirect blocking and 2 MiB stream cap."""
    scadg = FakeSCADG("run_ssrf")
    oversized_body = (
        b"<html><body><p>" + (b"A" * (_MAX_RESPONSE_BYTES + 100_000)) + b"</p></body></html>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str == "https://public.example.org/redirect-metadata":
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        if url_str == "https://public.example.org/redirect-loopback":
            return httpx.Response(
                301,
                headers={"Location": "http://127.0.0.1:8080/admin"},
            )
        if url_str == "https://public.example.org/huge":
            return httpx.Response(
                200,
                content=oversized_body,
                headers={"content-type": "text/html"},
            )
        return httpx.Response(200, text="should never reach internal host")

    web = WebTools(enabled=True, transport=httpx.MockTransport(_handler))

    for blocked_url in (
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://[::1]/local",
        "http://localhost:8765/api/runs",
        "https://public.example.org/redirect-metadata",
        "https://public.example.org/redirect-loopback",
    ):
        with pytest.raises(PermissionError, match="SSRF"):
            await web.web_fetch(blocked_url, scadg)

    # Oversized response is cleanly capped during streaming without error or unbounded buffering
    ev_huge, text_huge = await web.web_fetch("https://public.example.org/huge", scadg)
    assert ev_huge.source_type == EvidenceSourceType.WEB_FETCH
    assert len(text_huge) <= 8000
    assert text_huge.startswith("AAAA")


@pytest.mark.asyncio
async def test_sandbox_truncates_huge_stdout_in_evidence_node() -> None:
    """PR #6 Should-Fix #3: truncate EvidenceNode.quote_or_stdout to protect SQLite snapshot size."""
    scadg = FakeSCADG("run_trunc")
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    ev, res = await sbx.execute("print('X' * 50000)", scadg, "spec_1")
    assert res.ok is True
    assert len(ev.quote_or_stdout) <= _MAX_EVIDENCE_STDOUT_CHARS
    assert ev.quote_or_stdout.endswith("... [truncated]")


@pytest.mark.asyncio
async def test_audit_hardening_sandbox_escapes_web_cgnat_searxng_and_workspace_errors(
    tmp_path: Path,
) -> None:
    from chain_of_command.config import get_profile_settings

    scadg = FakeSCADG("run_hardening")
    sbx = PythonSandbox.from_profile(get_profile_settings("slm"), timeout_sec=10)
    assert sbx.rss_limit_mb == 512
    assert sbx.vmem_limit_mb == 2048

    # #2: All sandbox bypass vectors (sys.meta_path.pop(0), posix.system, z3 ctypes.CDLL, os._exit) blocked
    escape_results = await sbx.execute_batch(
        {
            "meta_pop": "import sys; sys.meta_path.pop(0); import socket; socket.socket()",
            "posix_sys": "import posix; posix.system('echo PWNED')",
            "z3_cdll": "import z3; import z3.z3core; z3.z3core.ctypes.CDLL(None)",
            "os_exit": "import os; os._exit(0)",
        },
        scadg,
        "spec_sec",
    )
    for name, res in escape_results.items():
        assert res.ok is False, f"Escape vector '{name}' was NOT blocked: {res}"
        assert "PermissionError" in (res.error or ""), f"Unexpected error for {name}: {res.error}"

    # #11: CGNAT 100.64.0.1 is blocked by SSRF filter; searxng without searxng_url raises ValueError
    web_fetch_client = WebTools(
        enabled=True,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="ok")),
    )
    with pytest.raises(PermissionError, match="SSRF"):
        await web_fetch_client.web_fetch("http://100.64.0.1/internal", scadg)

    web_searx = WebTools(
        enabled=True,
        provider="searxng",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"results": []})),
    )
    with pytest.raises(ValueError, match="searxng_url"):
        await web_searx.web_search("test", scadg)

    # #13: WorkspaceTools.flush_pending_commits must surface SCADG commit errors instead of swallowing them
    class _FailingSCADG(FakeSCADG):
        async def commit_delta(
            self, delta: GraphDelta, expected_version: int | None = None
        ) -> CommitResult:
            await asyncio.sleep(0)
            raise RuntimeError("sqlite disk full")

    (tmp_path / "doc.txt").write_text("hello", encoding="utf-8")
    ws = WorkspaceTools(tmp_path, _FailingSCADG("run_fail_ws"))
    ws.read_file("doc.txt")
    with pytest.raises(RuntimeError, match="sqlite disk full"):
        await ws.flush_pending_commits()


@pytest.mark.asyncio
async def test_workspace_read_file_commits_to_sqlite_backed_scadg_without_future_error(
    tmp_path: Path,
) -> None:
    """Real SCADGEngine(store=RunStore) yields asyncio.Future via to_thread during commit_delta."""
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.graph.store import RunStore

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "costs.txt").write_text("base=75000\n", encoding="utf-8")

    store = RunStore(tmp_path / "ws_future.db")
    try:
        scadg = SCADGEngine("run_ws_future", store=store)
        ws = WorkspaceTools(ws_dir, scadg)
        ev, excerpt = ws.read_file("costs.txt")
        await ws.flush_pending_commits()
        assert excerpt == "base=75000"
        loaded = store.load_graph_snapshot("run_ws_future")
        assert loaded is not None
        assert any(node.id == ev.id for node in loaded.evidence)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_audit_fixes_patch_hash_guard_sandbox_fs_jail_and_dns_pinning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover #1 (sha256 & UTF-8 patch guard), #2 (host open/listdir jail), #5, #6, #7."""
    from chain_of_command.tools import sandbox as sbx_mod

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "app.py").write_text("v=1\n", encoding="utf-8")
    (ws_dir / "other.py").write_text("o=1\n", encoding="utf-8")
    (ws_dir / "bin.dat").write_bytes(b"\xff\xfe\x00\x01")
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")

    scadg = FakeSCADG("run_audit_tools")
    ws = WorkspaceTools(ws_dir, scadg, run_id="run_audit_tools")

    # #5 helper: restore_agent_staged_patches rolls back only spec_1 while keeping spec_2 intact
    snap_s1 = [p for p in ws.staged_patches if p.agent_id == "spec_1"]
    ws.stage_file_edit("spec_2", "other.py", "o=2\n")
    ws.stage_file_edit("spec_1", "app.py", "v=2\n")
    ws.restore_agent_staged_patches("spec_1", snap_s1)
    assert [p.relative_path for p in ws.staged_patches] == ["other.py"]

    # #1a: Disk modification after staging rejects apply_run_patches under strict_cas=True
    store = FakeRunStore()
    ws_conflict = WorkspaceTools(ws_dir, scadg, run_id="run_hash_conflict")
    ws_conflict.stage_file_edit("spec_1", "app.py", "v=3\n")
    (ws_dir / "app.py").write_text("external_edit=99\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="modified on disk"):
        await ws_conflict.apply_run_patches("run_hash_conflict", store, strict_cas=True)
    assert (ws_dir / "app.py").read_text(encoding="utf-8") == "external_edit=99\n"

    # #1b: Non-UTF-8 file raises ValueError cleanly before touching disk
    ws_bin = WorkspaceTools(ws_dir, scadg, run_id="run_bin")
    ws_bin.stage_file_edit("spec_1", "bin.dat", "text")
    with pytest.raises(ValueError, match="non-UTF-8"):
        await ws_bin.apply_run_patches("run_bin", store)

    # #2 & #7: Sandbox blocks host open/listdir outside WORKSPACE_DIR and skips copy when unused
    copy_calls = 0
    orig_copy = sbx_mod._copy_workspace_readonly

    def _spy_copy(src: Path, dst: Path) -> None:
        nonlocal copy_calls
        copy_calls += 1
        orig_copy(src, dst)

    monkeypatch.setattr(sbx_mod, "_copy_workspace_readonly", _spy_copy)
    sbx = PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536)

    _, res_math = await sbx.execute("print(6 * 7)", scadg, "spec_1", ro_workspace=ws_dir)
    assert res_math.ok is True and res_math.stdout.strip() == "42"
    assert copy_calls == 0

    _, res_secret = await sbx.execute(
        f"print(open({str(secret_file)!r}).read())",
        scadg,
        "spec_1",
        ro_workspace=ws_dir,
    )
    assert res_secret.ok is False and "PermissionError" in (res_secret.error or "")

    _, res_ws_read = await sbx.execute(
        "print(open(WORKSPACE_DIR + '/app.py').read().strip())",
        scadg,
        "spec_1",
        ro_workspace=ws_dir,
    )
    assert res_ws_read.ok is True and res_ws_read.stdout.strip() == "external_edit=99"
    assert copy_calls == 1

    # #6: DNS pinning preserves Host and TLS sni_hostname for IPv4 & IPv6 targets
    u4, h4, ext4 = WebTools._pin_url_to_ip("https://example.com:8443/a?b=1", "93.184.216.34")
    assert u4 == "https://93.184.216.34:8443/a?b=1"
    assert h4 == {"Host": "example.com:8443"}
    assert ext4 == {"sni_hostname": "example.com"}

    u6, h6, ext6 = WebTools._pin_url_to_ip("https://example.com/v6", "2606:2800:220:1::")
    assert u6 == "https://[2606:2800:220:1::]/v6"
    assert h6 == {"Host": "example.com"}
    assert ext6 == {"sni_hostname": "example.com"}


@pytest.mark.asyncio
async def test_sandbox_closure_isolation_pathlib_symlinks_destructive_os_and_cleanup(
    tmp_path: Path,
) -> None:
    from chain_of_command.tools.sandbox import _force_cleanup_dir

    scadg = FakeSCADG("run_sbx_hard")
    sbx = PythonSandbox(timeout_sec=15, rss_limit_mb=512, vmem_limit_mb=1536)
    host_file = tmp_path / "host_victim.txt"
    host_file.write_text("keep", encoding="utf-8")
    host_dir = tmp_path / "host_dir"
    host_dir.mkdir()

    # pathlib.Path works while network urllib submodules stay blocked
    _, ok_path = await sbx.execute(
        "from pathlib import Path; print(Path('.').is_dir())",
        scadg,
        "spec_1",
    )
    assert ok_path.ok is True and ok_path.stdout.strip() == "True"

    blocked = await sbx.execute_batch(
        {
            "main_tamper": "import sys; sys.modules['__main__'].BLOCKED_ROOTS = frozenset(); import socket",
            "getframe": "import sys; sys._getframe(0)",
            "z3_from_addr": "import z3, z3.z3core; z3.z3core.ctypes.c_int.from_address(1)",
            "z3_pyapi": "import z3, z3.z3core; print(z3.z3core.ctypes.pythonapi)",
            "urllib_err": "import urllib.error",
            "urllib_robot": "import urllib.robotparser",
            "symlink": f"import os; os.symlink({str(host_file)!r}, 'esc_link')",
            "hardlink": f"import os; os.link({str(host_file)!r}, 'esc_hard')",
            "unlink_host": f"import os; os.unlink({str(host_file)!r})",
            "chmod_host": f"import os; os.chmod({str(host_file)!r}, 0o777)",
            "truncate_host": f"import os; os.truncate({str(host_file)!r}, 0)",
            "rename_host": f"import os; os.rename({str(host_file)!r}, 'stolen.txt')",
            "mkdir_host": f"import os; os.mkdir({str(tmp_path / 'evil_dir')!r})",
            "rmdir_host": f"import os; os.rmdir({str(host_dir)!r})",
        },
        scadg,
        "spec_1",
    )
    for name, res in blocked.items():
        assert res.ok is False, f"Expected '{name}' to fail, got {res}"
        expected_err = "AttributeError" if name == "z3_pyapi" else "PermissionError"
        assert expected_err in (res.error or ""), f"Unexpected error for {name}: {res.error}"
    assert host_file.read_text(encoding="utf-8") == "keep"
    assert host_dir.exists()

    # _force_cleanup_dir skips symlinks and chmods restricted dirs before rmtree
    outside_ro = tmp_path / "outside_ro.txt"
    outside_ro.write_text("ro", encoding="utf-8")
    os.chmod(outside_ro, 0o444)
    dirty = tmp_path / "dirty_sbx"
    locked_sub = dirty / "locked"
    locked_sub.mkdir(parents=True)
    (locked_sub / "inner.txt").write_text("x", encoding="utf-8")
    os.symlink(outside_ro, dirty / "ext_link")
    os.chmod(locked_sub, 0o000)
    _force_cleanup_dir(dirty)
    assert not dirty.exists()
    assert (outside_ro.stat().st_mode & 0o777) == 0o444


@pytest.mark.asyncio
async def test_web_tools_shorthand_ipv4_extended_ip_blocks_and_host_header() -> None:
    scadg = FakeSCADG("run_ssrf_ext")
    web = WebTools(
        enabled=True,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="ok")),
    )
    for url in (
        "http://127.1/admin",
        "http://2130706433/admin",
        "http://0x7f000001/admin",
        "http://224.0.0.1/mcast",
        "http://240.0.0.1/reserved",
        "http://0.0.0.0/unspec",
        "http://[64:ff9b::127.0.0.1]/nat64",
    ):
        with pytest.raises(PermissionError, match="SSRF"):
            await web.web_fetch(url, scadg)

    _, h_cred_port, _ = WebTools._pin_url_to_ip(
        "https://user:secret@example.com:8443/path", "93.184.216.34"
    )
    assert h_cred_port == {"Host": "example.com:8443"}
    _, h_cred, _ = WebTools._pin_url_to_ip("https://user:secret@example.com/path", "93.184.216.34")
    assert h_cred == {"Host": "example.com"}


def test_workspace_sync_read_file_without_running_loop(tmp_path: Path) -> None:
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.graph.store import RunStore

    ws_dir = tmp_path / "ws_sync"
    ws_dir.mkdir()
    (ws_dir / "data.txt").write_text("alpha=1\n", encoding="utf-8")

    store = RunStore(tmp_path / "sync_read.db")
    try:
        scadg = SCADGEngine("run_sync_read", store=store)
        ws = WorkspaceTools(ws_dir, scadg)
        ev, excerpt = ws.read_file("data.txt")
        assert excerpt == "alpha=1"
        loaded = store.load_graph_snapshot("run_sync_read")
        assert loaded is not None and any(n.id == ev.id for n in loaded.evidence)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_workspace_mode_preserve_atomic_applied_and_search_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chain_of_command.tools import workspace as ws_mod

    ws_dir = tmp_path / "ws_limits"
    ws_dir.mkdir()
    script = ws_dir / "run.sh"
    script.write_text("#!/bin/sh\necho old\n", encoding="utf-8")
    os.chmod(script, 0o755)
    second = ws_dir / "b.txt"
    second.write_text("orig_b\n", encoding="utf-8")

    # Ignored dirs, binary files, and oversized (>5MiB) files are skipped by search_files
    for ignored in ("node_modules", ".coc", "dist", "build"):
        d = ws_dir / ignored
        d.mkdir()
        (d / "hit.txt").write_text("NEEDLE\n", encoding="utf-8")
    (ws_dir / "bin.dat").write_bytes(b"NEEDLE\x00binary")
    (ws_dir / "huge.txt").write_bytes(b"NEEDLE\n" + (b"x" * (5 * 1024 * 1024 + 16)))
    (ws_dir / "good.txt").write_text("NEEDLE_OK\n", encoding="utf-8")

    scadg = FakeSCADG("run_ws_limits")
    store = FakeRunStore()
    ws = WorkspaceTools(ws_dir, scadg, run_id="run_ws_limits")
    assert ws.search_files("NEEDLE") == ["good.txt:1:NEEDLE_OK"]

    # Partial failure during apply_run_patches rolls back disk AND keeps applied=False
    ws.stage_file_edit("spec_1", "run.sh", "#!/bin/sh\necho new\n")
    ws.stage_file_edit("spec_1", "b.txt", "new_b\n")
    real_atomic = ws_mod._atomic_write_text
    calls = 0

    def _fail_second(target: Path, content: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk full")
        real_atomic(target, content)

    monkeypatch.setattr(ws_mod, "_atomic_write_text", _fail_second)
    with pytest.raises(OSError, match="disk full"):
        await ws.apply_run_patches("run_ws_limits", store)
    assert all(not p.applied for p in ws.staged_patches)
    assert script.read_text(encoding="utf-8") == "#!/bin/sh\necho old\n"

    # Successful apply preserves executable mode on run.sh
    monkeypatch.setattr(ws_mod, "_atomic_write_text", real_atomic)
    applied = await ws.apply_run_patches("run_ws_limits", store)
    assert set(applied) == {"run.sh", "b.txt"}
    assert all(p.applied for p in ws.staged_patches)
    assert (script.stat().st_mode & 0o777) == 0o755


def test_web_client_trust_env_false_sandbox_ast_workspace_and_shared_jail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chain_of_command.tools.sandbox import _uses_workspace_dir
    from chain_of_command.tools.web_search import WebTools
    from chain_of_command.tools.workspace import resolve_jailed_workspace_path

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    wt = WebTools(enabled=True)
    client = wt._make_client()
    try:
        assert client._trust_env is False
    finally:
        import asyncio

        asyncio.run(client.aclose())

    assert _uses_workspace_dir("# comment mentioning WORKSPACE_DIR\nx = 'WORKSPACE_DIR'") is False
    assert _uses_workspace_dir("import os\nprint(os.listdir(WORKSPACE_DIR))") is True

    from chain_of_command.tools.sandbox import _uses_ro_workspace

    (tmp_path / "pkg_ws").mkdir()
    (tmp_path / "pkg_ws" / "math_ops.py").write_text("x = 1\n", encoding="utf-8")
    assert _uses_ro_workspace("import math\nprint(math.pi)", tmp_path / "pkg_ws") is False
    assert _uses_ro_workspace("from math_ops import x", tmp_path / "pkg_ws") is True

    root = tmp_path / "jail"
    sub = root / "pkg"
    sub.mkdir(parents=True)
    assert resolve_jailed_workspace_path(str(sub), root) == sub
    with pytest.raises(PermissionError):
        resolve_jailed_workspace_path(str(tmp_path), root)


@pytest.mark.asyncio
async def test_audit_hardening_sandbox_workspace_and_web_guards(tmp_path: Path) -> None:
    """Verify sandbox resource/dir_fd blocks & output cap, workspace shadow restore & ReDoS/size cap, and web guards."""
    import asyncio
    from unittest.mock import patch

    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.tools.sandbox import PythonSandbox
    from chain_of_command.tools.web_search import WebTools
    from chain_of_command.tools.workspace import WorkspaceTools

    scadg = SCADGEngine("run_audit_tools")
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        # 1. resource module and os.open dir_fd escapes blocked inside sandbox.
        _, res_mod = await sbx.execute("import resource", scadg, "spec_1")
        assert not res_mod.ok

        _, res_dirfd = await sbx.execute(
            "import os\nos.open('.', os.O_RDONLY, dir_fd=0)",
            scadg,
            "spec_1",
        )
        assert not res_dirfd.ok

        # 2. >2 MiB stdout is bounded cleanly without unbounded buffering.
        _, res_big = await sbx.execute("print('A' * (3 * 1024 * 1024))", scadg, "spec_1")
        assert not res_big.ok
        assert "2 MiB" in (res_big.error or "")
        assert len(res_big.stdout.encode("utf-8")) <= 2 * 1024 * 1024 + 512
    finally:
        sbx.cleanup_all()

    # 3. WorkspaceTools cross-agent shadow restore, read size cap, and ReDoS guard.
    ws_dir = tmp_path / "ws_tools_guard"
    ws_dir.mkdir()
    (ws_dir / "big.txt").write_bytes(b"x" * (6 * 1024 * 1024))
    (ws_dir / "code.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
    ws = WorkspaceTools(
        ws_dir,
        scadg,
        owner_globs={"spec_1": ["**/*.py"], "spec_2": ["code.py"]},
        run_id="run_audit_tools",
    )
    ws.stage_file_edit("spec_1", "code.py", "alpha = 10\n")
    ws.stage_file_edit("spec_2", "code.py", "alpha = 20\n")
    ws.restore_agent_staged_patches("spec_2", [])
    assert [p.new_content for p in ws.staged_patches] == ["alpha = 10\n"]

    with pytest.raises(ValueError, match="exceeds"):
        ws.read_file("big.txt")

    (ws_dir / "redos.txt").write_text("a" * 35 + "!\n(a+)+$\n", encoding="utf-8")
    redos_hits = ws.search_files(r"(a+)+$")
    assert redos_hits == ["redos.txt:2:(a+)+$"]

    # 4. WebTools empty DNS resolution and null/non-dict search JSON are handled safely.
    web = WebTools(enabled=True, provider="brave", api_key="brave-test")
    with (
        patch("chain_of_command.tools.web_search.socket.getaddrinfo", return_value=[]),
        pytest.raises(PermissionError),
    ):
        await web.web_fetch("https://example.com/doc", scadg)

    class _StreamResp:
        status_code = 200
        encoding = "utf-8"
        headers: dict[str, str] = {"content-type": "application/json"}

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self, _chunk_size: int = 8192) -> Any:
            yield b"null"

        async def __aenter__(self) -> _StreamResp:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

    with patch("chain_of_command.tools.web_search.httpx.AsyncClient") as mock_cli:
        mock_cli.return_value.__aenter__.return_value.stream = lambda *_a, **_kw: _StreamResp()
        ev, summary = await web.web_search("test query", scadg)
        assert ev.verified
        assert summary
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_workspace_concurrent_to_thread_read_file_and_sandbox_relative_ro_paths(
    tmp_path: Path,
) -> None:
    """Concurrent to_thread read_file commits on owner loop without deadlock; sandbox reads relative ro_ws files read-only."""
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.graph.store import RunStore

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "alpha.py").write_text("ALPHA = 900\n", encoding="utf-8")
    (ws_dir / "beta.py").write_text("BETA = 5\n", encoding="utf-8")

    store = RunStore(tmp_path / "concurrent_ws.db")
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        scadg = SCADGEngine("run_concurrent_ws", store=store)
        ws = WorkspaceTools(ws_dir, scadg)

        results = await asyncio.wait_for(
            asyncio.gather(
                asyncio.to_thread(ws.read_file, "alpha.py"),
                asyncio.to_thread(ws.read_file, "beta.py"),
                asyncio.to_thread(ws.read_file, "alpha.py"),
                asyncio.to_thread(ws.read_file, "beta.py"),
            ),
            timeout=5.0,
        )
        await ws.flush_pending_commits()
        ids = [ev.id for ev, _ in results]
        assert len(set(ids)) == 4
        snap_ids = {ev.id for ev in scadg.get_snapshot().evidence}
        assert set(ids).issubset(snap_ids)

        # Sandbox can read relative `./alpha.py` and `WORKSPACE_DIR/beta.py` while writes stay blocked.
        _ev_r, res_r = await sbx.execute(
            "import os\n"
            "assert os.path.exists('./alpha.py')\n"
            "print(open('./alpha.py').read().strip(), open('WORKSPACE_DIR/beta.py').read().strip())\n",
            scadg,
            "spec_1",
            ro_workspace=ws_dir,
        )
        assert res_r.ok, res_r.error
        assert "ALPHA = 900 BETA = 5" in res_r.stdout

        _ev_w, res_w = await sbx.execute(
            "open('./alpha.py', 'w').write('HACKED')\n",
            scadg,
            "spec_1",
            ro_workspace=ws_dir,
        )
        assert not res_w.ok
        assert (ws_dir / "alpha.py").read_text(encoding="utf-8") == "ALPHA = 900\n"
    finally:
        sbx.cleanup_all()
        store.close()
