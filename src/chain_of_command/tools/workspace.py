"""Path-jailed workspace read/search, ownership-locked staged editing, and atomic apply/rollback.

Owned by Lane 2 (Kabir). Implements `WorkspaceToolsProtocol` from `contracts.py`.
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import os
import re
import shutil
import stat
import tempfile
import threading
import uuid
import weakref
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, ClassVar

from chain_of_command.contracts import RunStoreProtocol, SCADGProtocol
from chain_of_command.graph.models import (
    EvidenceNode,
    EvidenceSourceType,
    GraphDelta,
    PatchBackup,
    StagedPatch,
)

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "node_modules",
        ".coc",
        "dist",
        "build",
    }
)
_MAX_SEARCH_FILE_BYTES = 5 * 1024 * 1024
_MAX_READ_FILE_BYTES = 5 * 1024 * 1024
_MAX_EVIDENCE_EXCERPT_CHARS = 32_000
_MAX_OVERLAY_BYTES = 50 * 1024 * 1024
_REDOS_NESTED_QUANT_RE = re.compile(r"\([^)]*[+*][^)]*\)[+*{]")
_WORKSPACE_LOCKS: weakref.WeakValueDictionary[Path, asyncio.Lock] = weakref.WeakValueDictionary()
_WORKSPACE_SYNC_LOCKS: weakref.WeakValueDictionary[Path, threading.RLock] = (
    weakref.WeakValueDictionary()
)
_SYNC_LOCK_GUARD = threading.Lock()
_MAX_CACHED_RUN_ROOTS = 128


def _get_canonical_lock(resolved_root: Path) -> asyncio.Lock:
    lock = _WORKSPACE_LOCKS.get(resolved_root)
    if lock is None:
        lock = asyncio.Lock()
        _WORKSPACE_LOCKS[resolved_root] = lock
    return lock


def _get_canonical_sync_lock(resolved_root: Path) -> threading.RLock:
    with _SYNC_LOCK_GUARD:
        lock = _WORKSPACE_SYNC_LOCKS.get(resolved_root)
        if lock is None:
            lock = threading.RLock()
            _WORKSPACE_SYNC_LOCKS[resolved_root] = lock
        return lock


async def _await_yielded(value: Any) -> Any:
    """Safely await a coroutine yield value, including bare None and Futures from asyncio.to_thread."""
    if value is None:
        await asyncio.sleep(0)
        return None
    if isinstance(value, asyncio.Future):
        value._asyncio_future_blocking = False  # type: ignore[attr-defined] # reason: clear CPython Future blocking flag before re-awaiting yielded coroutine Future
    return await value


async def _resume_started_coro(first_yield: Any, coro: Coroutine[Any, Any, Any]) -> Any:
    """Finish driving a coroutine that already yielded once."""
    try:
        sent = await _await_yielded(first_yield)
        while True:
            try:
                nxt = coro.send(sent)
            except StopIteration as stop:
                return stop.value
            try:
                sent = await _await_yielded(nxt)
            except BaseException as exc:
                try:
                    nxt = coro.throw(exc)
                except StopIteration as stop:
                    return stop.value
                sent = await _await_yielded(nxt)
    except BaseException:
        coro.close()
        raise


def _glob_match_posix(rel_posix: str, pattern: str) -> bool:
    """Segment-aware POSIX glob matcher where `*` never crosses `/` and `**` matches 0+ segments."""
    norm_path = rel_posix.strip("/")
    norm_pat = pattern.replace("\\", "/").strip("/")
    while norm_pat.startswith("./"):
        norm_pat = norm_pat[2:]
    while norm_path.startswith("./"):
        norm_path = norm_path[2:]

    path_parts = [p for p in norm_path.split("/") if p]
    pat_parts = [p for p in norm_pat.split("/") if p]

    memo: dict[tuple[int, int], bool] = {}

    def _match(pi: int, qi: int) -> bool:
        key = (pi, qi)
        if key in memo:
            return memo[key]
        if pi == len(pat_parts) and qi == len(path_parts):
            res = True
        elif pi == len(pat_parts):
            res = False
        elif pat_parts[pi] == "**":
            res = _match(pi + 1, qi) or (qi < len(path_parts) and _match(pi, qi + 1))
        elif qi == len(path_parts):
            res = False
        else:
            res = fnmatch.fnmatchcase(path_parts[qi], pat_parts[pi]) and _match(pi + 1, qi + 1)
        memo[key] = res
        return res

    return _match(0, 0)


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file in same directory + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    fd, tmp_name = tempfile.mkstemp(prefix=".coc_patch_", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        if existing_mode is not None:
            os.chmod(tmp_path, existing_mode)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class WorkspaceTools:
    """Path-jailed workspace reader and ownership-locked staged patch manager."""

    _RUN_JAIL_ROOTS: ClassVar[dict[str, Path]] = {}

    def __init__(
        self,
        jail_root: Path | None,
        scadg: SCADGProtocol,
        owner_globs: dict[str, list[str]] | None = None,
        *,
        run_id: str | None = None,
        server_workspace_root: Path | None = None,
        default_agent_id: str = "workspace",
    ) -> None:
        self._scadg = scadg
        self._owner_globs = owner_globs
        self._run_id = run_id or scadg.get_snapshot().run_id
        self._default_agent_id = default_agent_id
        self._staged: dict[str, StagedPatch] = {}
        self._shadowed_staged: dict[str, list[StagedPatch]] = {}
        self._overlays: list[Path] = []
        self._overlay_cache: dict[tuple[str, str], Path] = {}
        self._evidence_counter = 0
        self._evidence_counter_lock = threading.Lock()
        self._pending_commits: set[asyncio.Task[Any]] = set()
        self._commit_errors: list[BaseException] = []
        self._sync_commit_lock = threading.Lock()
        try:
            self._owner_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._owner_loop = None

        effective_root: Path | None = None
        if server_workspace_root is not None:
            resolved_server = server_workspace_root.resolve()
            if jail_root is None:
                effective_root = resolved_server
            else:
                resolved_req = jail_root.resolve()
                if not self._is_within(resolved_req, resolved_server):
                    raise PermissionError(
                        f"Requested workspace_path '{jail_root}' escapes server workspace_root "
                        f"'{server_workspace_root}'."
                    )
                effective_root = resolved_req
        elif jail_root is not None:
            effective_root = jail_root.resolve()

        self._jail_root: Path | None = effective_root

    @property
    def jail_root(self) -> Path | None:
        return self._jail_root

    @property
    def staged_patches(self) -> list[StagedPatch]:
        return list(self._staged.values())

    @staticmethod
    def _is_within(candidate: Path, root: Path) -> bool:
        try:
            common = Path(os.path.commonpath([str(root), str(candidate)]))
        except ValueError:
            return False
        return common == root and candidate.is_relative_to(root)

    def _require_jail(self) -> Path:
        if self._jail_root is None:
            raise PermissionError(
                "Workspace file tools are disabled because neither --workspace-root "
                "nor workspace_path was configured for this run."
            )
        return self._jail_root

    def _resolve_in_jail(self, raw_path: str, *, allow_missing: bool = False) -> tuple[Path, str]:
        jail = self._require_jail()
        if not raw_path or "\x00" in raw_path:
            raise PermissionError(f"Invalid workspace path: {raw_path!r}")

        path_obj = Path(raw_path)
        candidate = path_obj if path_obj.is_absolute() else jail / path_obj

        # Resolve symlinks and '..' segments BEFORE any disk read/write.
        resolved = Path(os.path.realpath(str(candidate)))
        if not self._is_within(resolved, jail):
            raise PermissionError(f"Path '{raw_path}' escapes workspace jail '{jail}'.")

        # Also check every existing intermediate component for symlink escape.
        if not path_obj.is_absolute():
            probe = jail
            for part in path_obj.parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    probe = probe.parent
                    if not self._is_within(Path(os.path.realpath(str(probe))), jail):
                        raise PermissionError(f"Path '{raw_path}' escapes workspace jail '{jail}'.")
                    continue
                probe = probe / part
                if probe.is_symlink():
                    link_target = Path(os.path.realpath(str(probe)))
                    if not self._is_within(link_target, jail):
                        raise PermissionError(
                            f"Symlink component in '{raw_path}' points outside workspace jail."
                        )

        if not allow_missing and not resolved.exists():
            raise FileNotFoundError(f"Workspace file not found: {raw_path}")

        rel_posix = resolved.relative_to(jail).as_posix()
        return resolved, rel_posix

    def _commit_evidence_sync(self, node: EvidenceNode) -> None:
        delta = GraphDelta(
            agent_id=self._default_agent_id,
            task_id="workspace",
            evidence=[node],
        )
        coro = self._scadg.commit_delta(delta)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            owner = self._owner_loop
            if owner is not None and owner.is_running():
                # Run SCADG commit on owner event loop so concurrent to_thread calls never contend on asyncio.Lock cross-loop.
                asyncio.run_coroutine_threadsafe(coro, owner).result()
                return
            with self._sync_commit_lock:
                asyncio.run(coro)
            return
        self._owner_loop = loop
        try:
            first_yield = coro.send(None)
        except StopIteration:
            return
        task = loop.create_task(_resume_started_coro(first_yield, coro))
        self._pending_commits.add(task)

        def _on_commit_done(done_task: asyncio.Task[Any]) -> None:
            self._pending_commits.discard(done_task)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    self._commit_errors.append(exc)

        task.add_done_callback(_on_commit_done)

    async def flush_pending_commits(self) -> None:
        """Await any background evidence commits scheduled from sync calls and surface errors."""
        if self._owner_loop is None:
            self._owner_loop = asyncio.get_running_loop()
        if self._pending_commits:
            results = await asyncio.gather(*list(self._pending_commits), return_exceptions=True)
            for res in results:
                if isinstance(res, BaseException):
                    self._commit_errors.append(res)
        if self._commit_errors:
            err = self._commit_errors.pop(0)
            self._commit_errors.clear()
            raise err

    def list_files(self) -> list[str]:
        """List all regular files strictly inside the workspace jail as sorted POSIX paths."""
        jail = self._require_jail()
        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(jail, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            base = Path(dirpath)
            for fname in sorted(filenames):
                full = base / fname
                resolved = Path(os.path.realpath(str(full)))
                if not self._is_within(resolved, jail):
                    continue
                if resolved.is_file():
                    results.append(full.relative_to(jail).as_posix())
        return sorted(results)

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int = 200,
    ) -> tuple[EvidenceNode, str]:
        """Read a line range inside the jail and automatically commit a FILE EvidenceNode."""
        resolved, rel_posix = self._resolve_in_jail(path, allow_missing=False)
        if not resolved.is_file():
            raise IsADirectoryError(f"Path is not a file: {path}")
        if resolved.stat().st_size > _MAX_READ_FILE_BYTES:
            raise ValueError(
                f"Workspace file '{rel_posix}' exceeds {_MAX_READ_FILE_BYTES // (1024 * 1024)} MiB read cap."
            )

        raw_bytes = resolved.read_bytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()

        start_idx = max(1, start_line)
        end_idx = max(start_idx, end_line)
        selected = lines[start_idx - 1 : end_idx]
        actual_end = max(start_idx, min(len(lines), end_idx)) if selected else start_idx
        excerpt = "\n".join(selected)
        evidence_excerpt = (
            excerpt[: _MAX_EVIDENCE_EXCERPT_CHARS - 16] + "\n... [truncated]"
            if len(excerpt) > _MAX_EVIDENCE_EXCERPT_CHARS
            else excerpt
        )

        with self._evidence_counter_lock:
            self._evidence_counter += 1
            ev_seq = self._evidence_counter
        node = EvidenceNode(
            id=f"E_file_{ev_seq}_{sha256_hex[:8]}",
            source_type=EvidenceSourceType.FILE,
            locator=f"{rel_posix}:L{start_idx}-L{actual_end}",
            quote_or_stdout=evidence_excerpt,
            code_hash=sha256_hex,
            owner_agent=self._default_agent_id,
            verified=True,
        )
        self._commit_evidence_sync(node)
        return node, excerpt

    def search_files(self, pattern: str) -> list[str]:
        """Search files strictly inside the workspace jail for regex or literal matches."""
        jail = self._require_jail()
        if _REDOS_NESTED_QUANT_RE.search(pattern):
            regex = re.compile(re.escape(pattern))
        else:
            try:
                regex = re.compile(pattern)
            except re.error:
                regex = re.compile(re.escape(pattern))

        matches: list[str] = []
        for rel_posix in self.list_files():
            full = jail / rel_posix
            try:
                if full.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                    continue
                raw = full.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:8192]:
                continue
            content = raw.decode("utf-8", errors="ignore")
            for idx, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel_posix}:{idx}:{line.strip()}")
                    if len(matches) >= 200:
                        return matches
        return matches

    def _check_ownership(self, agent_id: str, rel_posix: str) -> None:
        if self._owner_globs is None:
            return
        allowed_globs = self._owner_globs.get(agent_id, [])
        matched = any(_glob_match_posix(rel_posix, pat) for pat in allowed_globs)
        if not matched:
            raise PermissionError(
                f"Agent '{agent_id}' is not authorized to edit '{rel_posix}'. "
                f"Allowed globs: {allowed_globs}"
            )

    def stage_file_edit(
        self,
        agent_id: str,
        path: str,
        new_content: str,
    ) -> StagedPatch:
        """Stage a file modification in memory without touching disk until apply_run_patches."""
        resolved, rel_posix = self._resolve_in_jail(path, allow_missing=True)
        self._check_ownership(agent_id, rel_posix)
        existing_patch = self._staged.get(rel_posix)
        if existing_patch is not None and existing_patch.agent_id != agent_id:
            self._shadowed_staged.setdefault(rel_posix, []).append(existing_patch)

        original_sha256: str | None = None
        if resolved.exists() and resolved.is_file():
            original_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()

        patch = StagedPatch(
            patch_id=f"patch_{uuid.uuid4().hex[:10]}",
            run_id=self._run_id,
            agent_id=agent_id,
            relative_path=rel_posix,
            new_content=new_content,
            original_sha256=original_sha256,
            applied=False,
        )
        self._staged[rel_posix] = patch
        self._overlay_cache.clear()
        return patch

    def restore_agent_staged_patches(
        self,
        agent_id: str,
        prior_patches: list[StagedPatch],
    ) -> None:
        """Roll back an agent's uncommitted edits from a discarded OCC retry without touching siblings."""
        for rel_path in [k for k, v in self._staged.items() if v.agent_id == agent_id]:
            self._staged.pop(rel_path, None)
            shadowed = self._shadowed_staged.get(rel_path)
            if shadowed:
                self._staged[rel_path] = shadowed.pop()
                if not shadowed:
                    self._shadowed_staged.pop(rel_path, None)
        for patch in prior_patches:
            self._staged[patch.relative_path] = patch.model_copy(deep=True)
        self._overlay_cache.clear()

    def overlay_dir(self, run_id: str) -> Path:
        """Create (or reuse cached) temporary workspace copy with staged patches for ``run_id`` applied."""
        jail = self._require_jail()
        run_patches = sorted(
            (p for p in self._staged.values() if p.run_id == run_id),
            key=lambda p: p.relative_path,
        )
        digest_h = hashlib.sha256()
        for patch in run_patches:
            digest_h.update(patch.relative_path.encode("utf-8"))
            digest_h.update(b"\x00")
            digest_h.update(patch.new_content.encode("utf-8"))
            digest_h.update(b"\x00")
        cache_key = (run_id, digest_h.hexdigest())
        cached = self._overlay_cache.get(cache_key)
        if cached is not None and cached.exists():
            return cached

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"coc_overlay_{run_id}_"))
        self._overlays.append(tmp_dir)

        total_copied = 0
        for rel_posix in self.list_files():
            src = jail / rel_posix
            try:
                fsize = src.stat().st_size
            except OSError:
                continue
            total_copied += fsize
            if total_copied > _MAX_OVERLAY_BYTES:
                raise ValueError(
                    f"Workspace overlay exceeds {_MAX_OVERLAY_BYTES // (1024 * 1024)} MiB copy limit."
                )
            dst = tmp_dir / rel_posix
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        for patch in run_patches:
            dst = tmp_dir / patch.relative_path
            _atomic_write_text(dst, patch.new_content)

        self._overlay_cache[cache_key] = tmp_dir
        return tmp_dir

    def cleanup_overlays(self) -> None:
        """Remove any temporary overlay directories created by this workspace tool instance."""
        for overlay in self._overlays:
            shutil.rmtree(overlay, ignore_errors=True)
        self._overlays.clear()
        self._overlay_cache.clear()

    async def apply_run_patches(
        self,
        run_id: str,
        store: RunStoreProtocol,
        *,
        strict_cas: bool = False,
    ) -> list[str]:
        """Atomically apply staged patches for ``run_id`` behind the canonical workspace mutex."""
        jail = self._require_jail()
        await self.flush_pending_commits()

        patches = [p for p in self._staged.values() if p.run_id == run_id and not p.applied]
        if not patches:
            return []

        lock = _get_canonical_lock(jail)
        sync_lock = _get_canonical_sync_lock(jail)
        async with lock:
            with sync_lock:
                backups: list[PatchBackup] = []
                resolved_targets: list[tuple[StagedPatch, Path]] = []

                for patch in patches:
                    target, rel_posix = self._resolve_in_jail(
                        patch.relative_path, allow_missing=True
                    )
                    if target.exists() and not target.is_file():
                        raise IsADirectoryError(
                            f"Patch target is not a regular file: '{rel_posix}'."
                        )
                    existed = target.exists() and target.is_file()
                    if existed:
                        raw_bytes = target.read_bytes()
                        if strict_cas:
                            disk_sha = hashlib.sha256(raw_bytes).hexdigest()
                            if patch.original_sha256 is None:
                                raise RuntimeError(
                                    f"Workspace conflict: '{rel_posix}' was created on disk since patch was staged."
                                )
                            if disk_sha != patch.original_sha256:
                                raise RuntimeError(
                                    f"Workspace conflict: '{rel_posix}' was modified on disk since patch was staged."
                                )
                        try:
                            prev_content: str | None = raw_bytes.decode("utf-8")
                        except UnicodeDecodeError as exc:
                            raise ValueError(
                                f"Cannot safely backup/patch non-UTF-8 file '{rel_posix}'."
                            ) from exc
                    else:
                        if strict_cas and patch.original_sha256 is not None:
                            raise RuntimeError(
                                f"Workspace conflict: '{rel_posix}' was deleted on disk since patch was staged."
                            )
                        prev_content = None
                    backups.append(
                        PatchBackup(
                            run_id=run_id,
                            relative_path=rel_posix,
                            existed_before=existed,
                            previous_content=prev_content,
                        )
                    )
                    resolved_targets.append((patch, target))

                self._RUN_JAIL_ROOTS[run_id] = jail
                while len(self._RUN_JAIL_ROOTS) > _MAX_CACHED_RUN_ROOTS:
                    self._RUN_JAIL_ROOTS.pop(next(iter(self._RUN_JAIL_ROOTS)))
                store.save_patch_backups(backups)

                applied_paths: list[str] = []
                written_backups: list[PatchBackup] = []
                try:
                    for (patch, target), backup in zip(resolved_targets, backups, strict=True):
                        _atomic_write_text(target, patch.new_content)
                        written_backups.append(backup)
                        applied_paths.append(patch.relative_path)
                except BaseException:
                    # Roll back any files already written in this batch.
                    for backup in reversed(written_backups):
                        target = jail / backup.relative_path
                        if backup.existed_before:
                            _atomic_write_text(target, backup.previous_content or "")
                        else:
                            target.unlink(missing_ok=True)
                    raise

                for patch, _target in resolved_targets:
                    self._staged[patch.relative_path] = patch.model_copy(update={"applied": True})

                store.append_event(
                    run_id,
                    "patches_applied",
                    {"jail_root": str(jail), "paths": applied_paths},
                )
                return applied_paths

    @classmethod
    def rollback_run_patches(
        cls,
        run_id: str,
        store: RunStoreProtocol,
        jail_root: Path | None = None,
    ) -> list[str]:
        """Restore pre-edit backups from ``store`` so closed runs roll back cleanly."""
        backups = store.load_patch_backups(run_id)
        if not backups:
            return []

        resolved_jail = (
            jail_root.resolve() if jail_root is not None else cls._RUN_JAIL_ROOTS.get(run_id)
        )
        if resolved_jail is None:
            # Cross-restart recovery: check store event log if exposed by RunStore
            events: list[dict[str, Any]] = []
            list_events_fn = getattr(store, "list_events", None)
            if callable(list_events_fn):
                raw_events = list_events_fn(run_id)
                if isinstance(raw_events, list):
                    events = raw_events
            else:
                raw_map = getattr(store, "events", None)
                if isinstance(raw_map, dict):
                    maybe_list = raw_map.get(run_id, [])
                    if isinstance(maybe_list, list):
                        events = maybe_list
            for evt in reversed(events):
                if isinstance(evt, dict) and evt.get("type") == "patches_applied":
                    payload = evt.get("payload")
                    if isinstance(payload, dict) and payload.get("jail_root"):
                        resolved_jail = Path(str(payload["jail_root"])).resolve()
                        break

        if resolved_jail is None:
            raise ValueError(
                f"Cannot determine workspace jail root for rollback of run '{run_id}'. "
                "Pass jail_root explicitly if rolling back after a process restart."
            )

        restored: list[str] = []
        sync_lock = _get_canonical_sync_lock(resolved_jail)
        with sync_lock:
            # Restore in reverse order so multi-write backups settle to the earliest pre-edit state.
            for backup in reversed(backups):
                target = Path(os.path.realpath(str(resolved_jail / backup.relative_path)))
                if not cls._is_within(target, resolved_jail):
                    raise PermissionError(
                        f"Backup path '{backup.relative_path}' escapes workspace jail '{resolved_jail}'."
                    )
                if backup.existed_before:
                    _atomic_write_text(target, backup.previous_content or "")
                else:
                    target.unlink(missing_ok=True)
                restored.append(backup.relative_path)

            store.append_event(
                run_id,
                "patches_rolled_back",
                {"jail_root": str(resolved_jail), "paths": restored},
            )
            cls._RUN_JAIL_ROOTS.pop(run_id, None)
            return restored


def resolve_jailed_workspace_path(
    workspace_path: str | Path | None,
    *bound_roots: Path | None,
) -> Path | None:
    """Validate optional caller `workspace_path` against server/config workspace bounds."""
    active_roots = [r for r in bound_roots if r is not None]
    ws_str = str(workspace_path or "").strip()
    if not ws_str:
        if len(active_roots) >= 2:
            server_root = active_roots[0].resolve()
            for req_root in active_roots[1:]:
                resolved_req = req_root.resolve()
                if not resolved_req.is_relative_to(server_root):
                    raise PermissionError(
                        f"workspace_path '{resolved_req}' escapes server workspace_root '{server_root}'."
                    )
        return active_roots[-1] if active_roots else None
    candidate = Path(ws_str)
    resolved_ws = candidate.resolve()
    for root in active_roots:
        resolved_root = root.resolve()
        if not resolved_ws.is_relative_to(resolved_root):
            raise PermissionError(
                f"workspace_path '{ws_str}' escapes server workspace_root '{resolved_root}'."
            )
    return candidate


__all__ = ["WorkspaceTools", "resolve_jailed_workspace_path"]
