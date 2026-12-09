"""Hardened subprocess Python/SymPy/Z3 sandbox runner.

Owned by Lane 2 (Kabir). Implements `SandboxProtocol` from `contracts.py`.

NON-NEGOTIABLE INVARIANT:
This module NEVER imports `sympy`, `z3`, `torch`, or `transformers` in the host process.
Those libraries are lazy-imported strictly inside the isolated `python -I` child script
ONLY when the user snippet references them.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from chain_of_command.config import ProfileSettings
from chain_of_command.contracts import SCADGProtocol
from chain_of_command.graph.models import (
    EvidenceNode,
    EvidenceSourceType,
    GraphDelta,
    SandboxResult,
)

_USES_Z3_RE = re.compile(r"\bz3\b")
_MAX_EVIDENCE_STDOUT_CHARS = 32_000
_MAX_RO_WORKSPACE_BYTES = 50 * 1024 * 1024  # 50 MiB cap for copied read-only workspace inputs


def _uses_workspace_dir(code: str) -> bool:
    """Return True only when snippet references identifier `WORKSPACE_DIR`, not comments/strings."""
    if "WORKSPACE_DIR" not in code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    return any(isinstance(node, ast.Name) and node.id == "WORKSPACE_DIR" for node in ast.walk(tree))


def _uses_ro_workspace(code: str, ro_workspace: Path | None) -> bool:
    """Return True if snippet references `WORKSPACE_DIR`, imports a workspace module, or reads a relative file."""
    if _uses_workspace_dir(code):
        return True
    if ro_workspace is None or not ro_workspace.exists():
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".", 1)[0]
                if (ro_workspace / f"{mod}.py").is_file() or (
                    ro_workspace / mod / "__init__.py"
                ).is_file():
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module.split(".", 1)[0]
            if (ro_workspace / f"{mod}.py").is_file() or (
                ro_workspace / mod / "__init__.py"
            ).is_file():
                return True
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value
            and node.value not in {".", ".."}
            and not node.value.startswith(("/", "\\"))
            and (
                (ro_workspace / node.value).exists()
                or (
                    node.value.startswith("WORKSPACE_DIR/")
                    and (ro_workspace / node.value.removeprefix("WORKSPACE_DIR/")).exists()
                )
            )
        ):
            return True
    return False


def _truncate_evidence_output(text: str) -> str:
    """Cap EvidenceNode.quote_or_stdout size so large prints never bloat SQLite snapshots."""
    if len(text) <= _MAX_EVIDENCE_STDOUT_CHARS:
        return text
    suffix = "\n... [truncated]"
    return text[: _MAX_EVIDENCE_STDOUT_CHARS - len(suffix)] + suffix


# Child script executed inside `sys.executable -I` with stripped `env={}`.
# Uses dynamic `importlib.import_module` for lazy sympy/z3 loading before activating
# the import blocker so `z3` can load `libz3` while user code cannot import `ctypes`.
_CHILD_RUNNER_SCRIPT = r"""
import contextlib
import importlib
import io
import json
import os
import re
import stat
import sys
import time
import traceback

try:
    import resource
except ImportError:
    resource = None

def _apply_rlimits(timeout_sec: int, vmem_limit_mb: int) -> None:
    if resource is None:
        return
    if hasattr(resource, "RLIMIT_CPU"):
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            target_cpu = max(1, int(timeout_sec) + 2)
            if hard != resource.RLIM_INFINITY:
                target_cpu = min(target_cpu, hard)
            resource.setrlimit(resource.RLIMIT_CPU, (target_cpu, target_cpu))
        except (OSError, ValueError):
            pass
    if hasattr(resource, "RLIMIT_AS"):
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            target_vmem = max(512, int(vmem_limit_mb)) * 1024 * 1024
            if hard != resource.RLIM_INFINITY:
                target_vmem = min(target_vmem, hard)
            resource.setrlimit(resource.RLIMIT_AS, (target_vmem, target_vmem))
        except (OSError, ValueError):
            pass


def _install_security_barrier(
    scratch_real: str,
    ws_real: str | None,
    allowed_read_roots: tuple[str, ...],
    z3_preloaded: bool,
) -> None:
    blocked_roots = frozenset({
        "socket",
        "_socket",
        "urllib3",
        "http",
        "httpx",
        "requests",
        "subprocess",
        "_posixsubprocess",
        "ctypes",
        "_ctypes",
        "pty",
        "multiprocessing",
        "webbrowser",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "ssl",
        "_ssl",
        "resource",
    })
    blocked_fullnames = frozenset({
        "http.client",
        "asyncio.subprocess",
        "urllib.request",
        "urllib.error",
        "urllib.robotparser",
    })
    blocked_audit_events = frozenset({
        "os.system",
        "os.posix_spawn",
        "os.exec",
        "os.fork",
        "os.forkpty",
        "os.kill",
        "os.spawn",
        "os.symlink",
        "os.link",
        "subprocess.Popen",
        "sys._getframe",
    })
    _lstat = os.lstat
    _readlink = os.readlink
    _getcwd = os.getcwd
    _s_islnk = stat.S_ISLNK
    _fsdecode = os.fsdecode
    _raw_os_open = os.open
    _raw_posix = sys.modules.get("posix")
    _raw_posix_open = getattr(_raw_posix, "open", None) if _raw_posix is not None else None
    write_open_flags = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 64)
        | getattr(os, "O_APPEND", 1024)
        | getattr(os, "O_TRUNC", 512)
    )

    def _private_realpath(raw_path):
        path_str = _fsdecode(raw_path)
        if not path_str:
            path_str = _getcwd()
        elif not path_str.startswith("/"):
            cwd = _getcwd()
            path_str = (cwd.rstrip("/") or "") + "/" + path_str
        stack = [part for part in path_str.split("/") if part and part != "."]
        stack.reverse()
        resolved = ""
        seen = {}
        while stack:
            part = stack.pop()
            if part == "..":
                if resolved:
                    idx = resolved.rfind("/")
                    resolved = resolved[:idx] if idx > 0 else ""
                continue
            candidate = resolved + "/" + part
            if candidate in seen:
                if seen[candidate] is None:
                    resolved = candidate
                    continue
                resolved = seen[candidate]
                continue
            try:
                st = _lstat(candidate)
            except OSError:
                resolved = candidate
                continue
            if _s_islnk(st.st_mode):
                seen[candidate] = None
                try:
                    link_target = _readlink(candidate)
                except OSError:
                    resolved = candidate
                    continue
                if link_target.startswith("/"):
                    resolved = ""
                link_parts = [p for p in link_target.split("/") if p and p != "."]
                link_parts.reverse()
                stack.extend(link_parts)
                if len(seen) > 128:
                    return candidate
            else:
                resolved = candidate
        return resolved or "/"

    def _under_root(path_val, root):
        if not root:
            return False
        norm_root = root.rstrip("/") or "/"
        norm_path = path_val.rstrip("/") or "/"
        if norm_root == "/":
            return norm_path.startswith("/")
        return norm_path == norm_root or norm_path.startswith(norm_root + "/")

    def _check_scratch_write(raw_path, event_name):
        if not isinstance(raw_path, (str, bytes)):
            raise PermissionError(f"Sandbox blocked {event_name} on non-path descriptor")
        target = _private_realpath(raw_path)
        if (
            not _under_root(target, scratch_real)
            or _under_root(target, ws_real)
            or target == scratch_real
        ):
            raise PermissionError(f"Sandbox blocked {event_name} outside scratch dir: '{target}'")

    class _SandboxImportBlocker:
        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split(".", 1)[0]
            if root in blocked_roots or fullname in blocked_fullnames:
                raise PermissionError(f"Sandbox blocked import of '{fullname}'")
            return None

    def _sandbox_audit_hook(event, args):
        if event == "import":
            name = str(args[0])
            root = name.split(".", 1)[0]
            if root in blocked_roots or name in blocked_fullnames:
                raise PermissionError(f"Sandbox blocked import of '{name}'")
        elif event in blocked_audit_events or event.startswith("socket."):
            raise PermissionError(f"Sandbox blocked operation '{event}'")
        elif event.startswith("ctypes.") and not (z3_preloaded and event == "ctypes.cdata/buffer"):
            raise PermissionError(f"Sandbox blocked operation '{event}'")
        elif event == "os.chdir":
            raise PermissionError("Sandbox blocked os.chdir outside scratch dir")
        elif event in ("os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
            target = _private_realpath(args[0])
            if not any(_under_root(target, root) for root in allowed_read_roots):
                raise PermissionError(
                    f"Sandbox blocked directory read outside allowed roots: '{target}'"
                )
        elif event in ("os.remove", "os.unlink", "os.rmdir"):
            if len(args) > 1 and isinstance(args[1], int) and args[1] >= 0:
                raise PermissionError(f"Sandbox blocked {event} with dir_fd")
            if args:
                _check_scratch_write(args[0], event)
        elif event in ("os.chmod", "os.mkdir"):
            if len(args) > 2 and isinstance(args[2], int) and args[2] >= 0:
                raise PermissionError(f"Sandbox blocked {event} with dir_fd")
            if args:
                _check_scratch_write(args[0], event)
        elif event == "os.truncate":
            if args:
                _check_scratch_write(args[0], event)
        elif event in ("os.rename", "os.replace"):
            if any(isinstance(fd, int) and fd >= 0 for fd in args[2:4]):
                raise PermissionError(f"Sandbox blocked {event} with dir_fd")
            if len(args) >= 2:
                _check_scratch_write(args[0], event)
                _check_scratch_write(args[1], event)
        elif event == "open" and args and isinstance(args[0], (str, bytes)):
            target = _private_realpath(args[0])
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            is_write = (
                isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+"))
            ) or bool(int(flags or 0) & write_open_flags)
            if is_write:
                if not _under_root(target, scratch_real) or _under_root(target, ws_real):
                    raise PermissionError(
                        f"Sandbox blocked file write outside scratch dir: '{target}'"
                    )
            elif not any(_under_root(target, root) for root in allowed_read_roots):
                raise PermissionError(
                    f"Sandbox blocked file read outside allowed roots: '{target}'"
                )

    def _safe_os_open(path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is not None:
            raise PermissionError("Sandbox blocked os.open with dir_fd")
        return _raw_os_open(path, flags, mode)

    os.open = _safe_os_open
    if _raw_posix is not None and _raw_posix_open is not None:
        _raw_posix.open = _safe_os_open

    os.environ.clear()

    def _blocked_os_call(*_args, **_kwargs):
        raise PermissionError("Sandbox blocked OS process execution call")

    targets = [os]
    for mod_key in ("posix", "nt"):
        mod_obj = sys.modules.get(mod_key)
        if mod_obj is not None:
            targets.append(mod_obj)

    for target in targets:
        for name in (
            "system",
            "popen",
            "fork",
            "forkpty",
            "kill",
            "killpg",
            "startfile",
            "_exit",
            "symlink",
            "link",
        ):
            if hasattr(target, name):
                setattr(target, name, _blocked_os_call)

        for attr in list(dir(target)):
            if attr.startswith(("spawn", "exec", "posix_spawn")):
                setattr(target, attr, _blocked_os_call)

    if z3_preloaded:
        z3_core = sys.modules.get("z3.z3core")
        z3_ctypes = getattr(z3_core, "ctypes", None) if z3_core is not None else None
        if z3_ctypes is not None and hasattr(z3_ctypes, "pythonapi"):
            try:
                delattr(z3_ctypes, "pythonapi")
            except (AttributeError, TypeError):
                pass

    for mod_name in list(sys.modules.keys()):
        root = mod_name.split(".", 1)[0]
        if root in blocked_roots or mod_name in blocked_fullnames:
            sys.modules.pop(mod_name, None)

    sys.meta_path.insert(0, _SandboxImportBlocker())
    # Irreversible CPython audit hook blocks sys.meta_path tampering, posix.system, sys._getframe, and ctypes.
    sys.addaudithook(_sandbox_audit_hook)


def main() -> int:
    payload_path = sys.argv[1]
    with open(payload_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    try:
        os.unlink(payload_path)
    except OSError:
        pass

    timeout_sec = int(payload["timeout_sec"])
    vmem_limit_mb = int(payload["vmem_limit_mb"])
    checks = payload["checks"]
    workspace_dir = payload.get("workspace_dir")
    result_sentinel = str(payload["result_sentinel"])
    sys.argv[:] = ["<sandbox>"]

    _apply_rlimits(timeout_sec, vmem_limit_mb)

    combined_source = "\n".join(checks.values())
    preloaded = {}
    if re.search(r"\bsympy\b", combined_source):
        preloaded["sympy"] = importlib.import_module("sympy")
    if re.search(r"\bz3\b", combined_source):
        preloaded["z3"] = importlib.import_module("z3")

    scratch_real = os.path.realpath(os.getcwd())
    ws_real = os.path.realpath(workspace_dir) if workspace_dir else None
    read_roots = []
    for candidate in (
        scratch_real,
        ws_real,
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
    ):
        if candidate:
            try:
                rc = os.path.realpath(candidate)
                if rc not in read_roots:
                    read_roots.append(rc)
            except OSError:
                pass

    _sys = sys
    _io = io
    _json = json
    _time = time
    _contextlib = contextlib
    _traceback = traceback
    _mod_type = type(sys)

    _install_security_barrier(
        scratch_real,
        ws_real,
        tuple(read_roots),
        "z3" in preloaded,
    )
    old_main = _sys.modules.get("__main__")
    if old_main is not None:
        for _k in list(old_main.__dict__):
            if _k != "__builtins__":
                old_main.__dict__.pop(_k, None)
    real_stdout = _sys.stdout
    real_sys_stdout = _sys.__stdout__
    real_sys_stderr = _sys.__stderr__

    results = {}
    for check_id, code in checks.items():
        _sys.modules["__main__"] = _mod_type("__main__")
        stdout_buf = _io.StringIO()
        stderr_buf = _io.StringIO()
        start = _time.perf_counter()
        ok = True
        error = None
        exec_globals = {"__name__": "__main__", **preloaded}
        if workspace_dir:
            exec_globals["WORKSPACE_DIR"] = workspace_dir
            if workspace_dir not in _sys.path:
                _sys.path.insert(0, workspace_dir)
        try:
            _sys.__stdout__ = stdout_buf
            _sys.__stderr__ = stderr_buf
            with _contextlib.redirect_stdout(stdout_buf), _contextlib.redirect_stderr(stderr_buf):
                compiled = compile(code, f"<sandbox:{check_id}>", "exec")
                exec(compiled, exec_globals, exec_globals)
        except BaseException as exc:
            ok = False
            error = f"{type(exc).__name__}: {exc}"
            stderr_buf.write(_traceback.format_exc())
        finally:
            _sys.__stdout__ = real_sys_stdout
            _sys.__stderr__ = real_sys_stderr
        duration_ms = (_time.perf_counter() - start) * 1000.0
        results[check_id] = {
            "ok": ok,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "exit_code": 0 if ok else 1,
            "duration_ms": round(duration_ms, 2),
            "error": error,
        }

    real_stdout.write(f"\n{result_sentinel}\n{_json.dumps(results)}\n{result_sentinel}\n")
    real_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _read_process_rss_mb(pid: int) -> float:
    """Read current resident set size (MB) of child process (Linux /proc, Windows API fallback)."""
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.exists():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
        except OSError:
            return 0.0
        return 0.0

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

            process_query_limited = 0x1000
            process_vm_read = 0x0010
            handle = ctypes.windll.kernel32.OpenProcess(
                process_query_limited | process_vm_read, False, pid
            )
            if not handle:
                return 0.0
            try:
                counters = _PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(counters)
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb
                ):
                    return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return 0.0
    return 0.0


def _copy_workspace_readonly(src: Path, dst: Path) -> None:
    """Copy a workspace snapshot into scratch dir as read-only inputs with a hard byte cap."""
    skip = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".coc",
        "node_modules",
        "dist",
        "build",
    }
    copied_bytes = 0
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in skip]
        rel_dir = Path(dirpath).relative_to(src)
        target_dir = dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            src_file = Path(dirpath) / fname
            dst_file = target_dir / fname
            if src_file.is_file() and not src_file.is_symlink():
                size = src_file.stat().st_size
                if copied_bytes + size > _MAX_RO_WORKSPACE_BYTES:
                    continue
                shutil.copy2(src_file, dst_file)
                copied_bytes += size
                try:
                    os.chmod(dst_file, 0o444)
                except OSError:
                    pass


def _force_cleanup_dir(path: Path) -> None:
    """Delete temp directory even when read-only workspace files were copied inside."""
    if not path.exists() and not path.is_symlink():
        return
    if not path.is_symlink():
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    for root, dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for dname in dirs:
            dpath = root_path / dname
            if not dpath.is_symlink():
                try:
                    os.chmod(dpath, 0o700)
                except OSError:
                    pass
        for fname in files:
            fpath = root_path / fname
            if not fpath.is_symlink():
                try:
                    os.chmod(fpath, 0o666)
                except OSError:
                    pass
    shutil.rmtree(path, ignore_errors=True)


class PythonSandbox:
    """Isolated `python -I` subprocess executor for Python, SymPy, and Z3 checks."""

    def __init__(
        self,
        timeout_sec: int = 15,
        rss_limit_mb: int = 256,
        vmem_limit_mb: int = 1536,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.rss_limit_mb = rss_limit_mb
        self.vmem_limit_mb = vmem_limit_mb
        self._active_temp_dirs: set[Path] = set()

    @classmethod
    def from_profile(cls, profile: ProfileSettings, *, timeout_sec: int = 15) -> PythonSandbox:
        """Build a sandbox sized directly from a resolved hardware `ProfileSettings`."""
        return cls(
            timeout_sec=timeout_sec,
            rss_limit_mb=profile.sandbox_rss_limit_mb,
            vmem_limit_mb=profile.sandbox_vmem_limit_mb,
        )

    def cleanup_all(self) -> None:
        """Best-effort cleanup of any active sandbox temp dirs (e.g., on cancellation)."""
        for tmp in list(self._active_temp_dirs):
            _force_cleanup_dir(tmp)
            self._active_temp_dirs.discard(tmp)

    async def _run_subprocess_checks(
        self,
        checks: dict[str, str],
        *,
        ro_workspace: Path | None = None,
    ) -> dict[str, SandboxResult]:
        if not checks:
            return {}

        scratch_dir = Path(tempfile.mkdtemp(prefix="coc_sbx_"))
        self._active_temp_dirs.add(scratch_dir)
        started = time.perf_counter()
        proc: asyncio.subprocess.Process | None = None

        try:
            runner_path = scratch_dir / "_coc_runner.py"
            payload_path = scratch_dir / "_coc_payload.json"
            result_sentinel = f"__COC_RESULT_{secrets.token_hex(16)}__"
            runner_path.write_text(_CHILD_RUNNER_SCRIPT, encoding="utf-8")

            ro_copy_dir: Path | None = None
            uses_workspace = any(_uses_ro_workspace(code, ro_workspace) for code in checks.values())
            if uses_workspace and ro_workspace is not None and ro_workspace.exists():
                ro_copy_dir = scratch_dir / "workspace"
                await asyncio.to_thread(
                    _copy_workspace_readonly, ro_workspace.resolve(), ro_copy_dir
                )
                # Expose read-only workspace entries via relative symlinks in scratch_dir so
                # `open("foo.py")`, `open("./foo.py")`, and `open("WORKSPACE_DIR/foo.py")` work
                # while _sandbox_audit_hook resolves realpath into ws_real and blocks all writes.
                reserved = {"_coc_runner.py", "_coc_payload.json", "workspace", "WORKSPACE_DIR"}
                try:
                    os.symlink(ro_copy_dir, scratch_dir / "WORKSPACE_DIR")
                except OSError:
                    pass
                for entry in ro_copy_dir.iterdir():
                    if entry.name in reserved:
                        continue
                    link_path = scratch_dir / entry.name
                    if not link_path.exists() and not link_path.is_symlink():
                        try:
                            os.symlink(entry, link_path)
                        except OSError:
                            pass

            payload_data: dict[str, Any] = {
                "timeout_sec": self.timeout_sec,
                "vmem_limit_mb": self.vmem_limit_mb,
                "checks": checks,
                "workspace_dir": str(ro_copy_dir) if ro_copy_dir is not None else None,
                "result_sentinel": result_sentinel,
            }
            payload_path.write_text(json.dumps(payload_data), encoding="utf-8")

            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                str(runner_path),
                str(payload_path),
                cwd=str(scratch_dir),
                env={},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            peak_rss_mb = 0.0
            rss_exceeded = False
            stop_monitor = asyncio.Event()

            async def _monitor_rss() -> None:
                nonlocal peak_rss_mb, rss_exceeded
                assert proc is not None
                pid = proc.pid
                while not stop_monitor.is_set() and proc.returncode is None:
                    rss = _read_process_rss_mb(pid)
                    if rss > peak_rss_mb:
                        peak_rss_mb = rss
                    if rss > self.rss_limit_mb:
                        rss_exceeded = True
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                        return
                    await asyncio.sleep(0.05)

            monitor_task = asyncio.create_task(_monitor_rss())
            timed_out = False
            pipe_exceeded = False
            raw_stdout = b""
            raw_stderr = b""
            max_pipe_bytes = 2 * 1024 * 1024

            async def _read_bounded(
                stream: asyncio.StreamReader | None,
            ) -> tuple[bytes, bool]:
                if stream is None:
                    return b"", False
                chunks: list[bytes] = []
                total = 0
                exceeded = False
                while True:
                    chunk = await stream.read(65536)
                    if not chunk:
                        break
                    if not exceeded:
                        remain = max_pipe_bytes - total
                        if len(chunk) > remain:
                            if remain > 0:
                                chunks.append(chunk[:remain])
                            total = max_pipe_bytes
                            exceeded = True
                            try:
                                assert proc is not None
                                proc.kill()
                            except ProcessLookupError:
                                pass
                        else:
                            chunks.append(chunk)
                            total += len(chunk)
                return b"".join(chunks), exceeded

            try:
                (raw_stdout, out_over), (raw_stderr, err_over), _rc = await asyncio.wait_for(
                    asyncio.gather(
                        _read_bounded(proc.stdout),
                        _read_bounded(proc.stderr),
                        proc.wait(),
                    ),
                    timeout=float(self.timeout_sec),
                )
                pipe_exceeded = out_over or err_over
            except TimeoutError:
                timed_out = True
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            except asyncio.CancelledError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
                raise
            finally:
                stop_monitor.set()
                await asyncio.gather(monitor_task, return_exceptions=True)

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            stderr_text = raw_stderr.decode("utf-8", errors="replace")
            stdout_text = raw_stdout.decode("utf-8", errors="replace")

            if pipe_exceeded:
                return {
                    cid: SandboxResult(
                        ok=False,
                        stdout=stdout_text[:_MAX_EVIDENCE_STDOUT_CHARS],
                        stderr=stderr_text[:_MAX_EVIDENCE_STDOUT_CHARS],
                        exit_code=proc.returncode if proc.returncode is not None else -1,
                        duration_ms=elapsed_ms,
                        peak_rss_mb=round(peak_rss_mb, 2),
                        timed_out=False,
                        error="Sandbox output exceeded 2 MiB pipe limit",
                    )
                    for cid in checks
                }

            if timed_out:
                return {
                    cid: SandboxResult(
                        ok=False,
                        stdout=stdout_text,
                        stderr=stderr_text,
                        exit_code=-1,
                        duration_ms=elapsed_ms,
                        peak_rss_mb=round(peak_rss_mb, 2),
                        timed_out=True,
                        error=f"Sandbox execution timed out after {self.timeout_sec}s",
                    )
                    for cid in checks
                }

            if rss_exceeded:
                return {
                    cid: SandboxResult(
                        ok=False,
                        stdout=stdout_text,
                        stderr=stderr_text,
                        exit_code=-9,
                        duration_ms=elapsed_ms,
                        peak_rss_mb=round(peak_rss_mb, 2),
                        timed_out=False,
                        error=(
                            f"Sandbox RSS limit exceeded: {peak_rss_mb:.1f} MB > "
                            f"{self.rss_limit_mb} MB"
                        ),
                    )
                    for cid in checks
                }

            parsed: dict[str, dict[str, Any]] | None = None
            parts = stdout_text.split(result_sentinel)
            if len(parts) >= 3:
                try:
                    loaded = json.loads(parts[-2].strip())
                    if isinstance(loaded, dict):
                        parsed = loaded
                except (ValueError, json.JSONDecodeError):
                    parsed = None

            if parsed is not None:
                out: dict[str, SandboxResult] = {}
                for cid in checks:
                    item = parsed.get(cid)
                    if item is None:
                        out[cid] = SandboxResult(
                            ok=False,
                            stderr=stderr_text,
                            exit_code=proc.returncode or 1,
                            duration_ms=elapsed_ms,
                            peak_rss_mb=round(peak_rss_mb, 2),
                            error="Sandbox check produced no result",
                        )
                    else:
                        out[cid] = SandboxResult(
                            ok=bool(item.get("ok", False)),
                            stdout=str(item.get("stdout", "")),
                            stderr=str(item.get("stderr", "")),
                            exit_code=int(item.get("exit_code", 0 if item.get("ok") else 1)),
                            duration_ms=float(item.get("duration_ms", elapsed_ms)),
                            peak_rss_mb=round(peak_rss_mb, 2),
                            timed_out=False,
                            error=item.get("error"),
                        )
                return out

            return {
                cid: SandboxResult(
                    ok=False,
                    stdout=stdout_text,
                    stderr=stderr_text,
                    exit_code=proc.returncode if proc.returncode is not None else 1,
                    duration_ms=elapsed_ms,
                    peak_rss_mb=round(peak_rss_mb, 2),
                    error=stderr_text.strip() or f"Sandbox exited with code {proc.returncode}",
                )
                for cid in checks
            }
        finally:
            self._active_temp_dirs.discard(scratch_dir)
            await asyncio.to_thread(_force_cleanup_dir, scratch_dir)

    async def execute(
        self,
        code: str,
        scadg: SCADGProtocol,
        agent_id: str,
        ro_workspace: Path | None = None,
    ) -> tuple[EvidenceNode, SandboxResult]:
        """Run a Python/SymPy/Z3 snippet in an isolated subprocess and commit EvidenceNode."""
        batch = await self._run_subprocess_checks({"main": code}, ro_workspace=ro_workspace)
        result = batch["main"]

        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        source_type = (
            EvidenceSourceType.Z3_SOLVER
            if _USES_Z3_RE.search(code)
            else EvidenceSourceType.PYTHON_SANDBOX
        )
        output_text = _truncate_evidence_output(
            result.stdout if result.ok else (result.error or result.stderr or result.stdout)
        )
        node = EvidenceNode(
            id=f"E_sbx_{uuid.uuid4().hex[:8]}",
            source_type=source_type,
            locator=f"sandbox://{source_type.value.lower()}/{code_hash[:12]}",
            quote_or_stdout=output_text,
            code=code,
            code_hash=code_hash,
            owner_agent=agent_id,
            verified=result.ok,
        )
        await scadg.commit_delta(GraphDelta(agent_id=agent_id, task_id="sandbox", evidence=[node]))
        return node, result

    async def execute_batch(
        self,
        checks: dict[str, str],
        scadg: SCADGProtocol,
        agent_id: str,
        ro_workspace: Path | None = None,
    ) -> dict[str, SandboxResult]:
        """Run multiple verification checks in a SINGLE isolated subprocess spawn."""
        if not checks:
            return {}
        results = await self._run_subprocess_checks(checks, ro_workspace=ro_workspace)

        combined_code = "\n\n".join(f"# --- {k} ---\n{v}" for k, v in checks.items())
        code_hash = hashlib.sha256(combined_code.encode("utf-8")).hexdigest()
        summary_lines = [
            f"{cid}: {'OK' if res.ok else 'FAIL'} | {(res.stdout.strip() or res.error or '')[:200]}"
            for cid, res in results.items()
        ]
        source_type = (
            EvidenceSourceType.Z3_SOLVER
            if _USES_Z3_RE.search(combined_code)
            else EvidenceSourceType.PYTHON_SANDBOX
        )
        node = EvidenceNode(
            id=f"E_batch_{uuid.uuid4().hex[:8]}",
            source_type=source_type,
            locator=f"sandbox://batch/{code_hash[:12]}",
            quote_or_stdout=_truncate_evidence_output("\n".join(summary_lines)),
            code=combined_code,
            code_hash=code_hash,
            owner_agent=agent_id,
            verified=all(res.ok for res in results.values()),
        )
        await scadg.commit_delta(
            GraphDelta(agent_id=agent_id, task_id="sandbox_batch", evidence=[node])
        )
        return results


__all__ = ["PythonSandbox"]
