"""SQLite WAL RunStore with explicit BEGIN IMMEDIATE locking, LRU eviction, and thread-safe SSE."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from chain_of_command.graph.models import GraphSnapshot, PatchBackup, PeerEnvelope, RunStatus

_T = TypeVar("_T")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    run_type TEXT NOT NULL,
    state TEXT NOT NULL,
    prompt TEXT NOT NULL,
    status_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    run_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    snapshot_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_run_seq ON events(run_id, seq);

CREATE TABLE IF NOT EXISTS messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    msg_id TEXT NOT NULL,
    envelope_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_run_seq ON messages(run_id, seq);

CREATE TABLE IF NOT EXISTS patch_backups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    existed_before INTEGER NOT NULL,
    previous_content TEXT
);
CREATE INDEX IF NOT EXISTS idx_backups_run_id ON patch_backups(run_id);
"""


_MAX_DELETED_RUN_TOMBSTONES = 4096


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class RunStore:
    """Thread-safe SQLite WAL persistence store implementing `RunStoreProtocol`."""

    def __init__(self, db_path: Path | str, *, max_cached_snapshots: int = 32) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else Path(":memory:")
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._max_cached = max(1, max_cached_snapshots)
        self._lock = threading.RLock()
        self._sub_lock = threading.Lock()
        self._snapshot_cache: OrderedDict[str, tuple[GraphSnapshot, str]] = OrderedDict()
        self._deleted_runs: OrderedDict[str, None] = OrderedDict()
        self._subscribers: dict[
            str, list[tuple[asyncio.AbstractEventLoop | None, int, asyncio.Queue[dict[str, Any]]]]
        ] = defaultdict(list)

        self._conn = sqlite3.connect(
            str(db_path),
            isolation_level=None,  # Explicit BEGIN IMMEDIATE prevents DEFERRED SQLITE_BUSY_SNAPSHOT.
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA cache_size=-16000;")
            self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        """Close the SQLite connection and clear cached state."""
        with self._lock:
            self._snapshot_cache.clear()
            self._deleted_runs.clear()
            self._conn.close()
        with self._sub_lock:
            self._subscribers.clear()

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _run_write(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                result = fn(self._conn)
                self._conn.execute("COMMIT;")
                return result
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def create_run(self, status: RunStatus, prompt: str) -> None:
        """Persist a new run status and prompt."""
        now = _now_iso()
        status_json = status.model_dump_json()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO runs (run_id, run_type, state, prompt, status_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (status.run_id, status.run_type, status.state, prompt, status_json, now, now),
            )

        with self._lock:
            self._run_write(_op)
            self._deleted_runs.pop(status.run_id, None)

    def update_run_status(self, status: RunStatus) -> None:
        """Update run status metadata cleanly in SQLite."""
        with self._lock:
            if status.run_id in self._deleted_runs:
                return
            now = _now_iso()
            status_json = status.model_dump_json()

            def _op(conn: sqlite3.Connection) -> None:
                conn.execute(
                    """
                    INSERT INTO runs (run_id, run_type, state, prompt, status_json, created_at, updated_at)
                    VALUES (?, ?, ?, '', ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        run_type = excluded.run_type,
                        state = excluded.state,
                        status_json = excluded.status_json,
                        updated_at = excluded.updated_at
                    WHERE runs.state NOT IN ('COMPLETED', 'FAILED', 'CANCELLED')
                    """,
                    (status.run_id, status.run_type, status.state, status_json, now, now),
                )

            self._run_write(_op)

    def get_run_status(self, run_id: str) -> RunStatus | None:
        """Return stored `RunStatus` for `run_id`, or `None` if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return RunStatus.model_validate_json(row["status_json"])

    def get_run_prompt(self, run_id: str) -> str | None:
        """Return the original user prompt for `run_id`, or `None` if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT prompt FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return str(row["prompt"]) if row is not None else None

    def list_runs(self, limit: int = 50) -> list[RunStatus]:
        """Return most recent runs up to `limit`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status_json FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RunStatus.model_validate_json(r["status_json"]) for r in rows]

    def list_runs_with_prompts(self, limit: int = 100) -> list[tuple[RunStatus, str]]:
        """Return most recent `(RunStatus, prompt)` pairs in a single query."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status_json, prompt FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [(RunStatus.model_validate_json(r["status_json"]), str(r["prompt"])) for r in rows]

    def append_event(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        """Append an immutable run event to SQLite and broadcast thread-safely to SSE queues."""
        now = _now_iso()
        payload_json = json.dumps(payload)

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO events (run_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (run_id, event_type, payload_json, now),
            )

        with self._lock:
            if run_id in self._deleted_runs:
                return
            self._run_write(_op)
        event = {"type": event_type, "payload": payload, "created_at": now}
        self._broadcast(run_id, event)

    def list_events(self, run_id: str) -> list[dict[str, Any]]:
        """Return all ordered events logged for `run_id`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_type, payload_json, created_at FROM events WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
        return [
            {
                "type": str(r["event_type"]),
                "payload": json.loads(r["payload_json"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def save_graph_snapshot(self, snapshot: GraphSnapshot) -> None:
        """Persist `GraphSnapshot` to SQLite and keep bounded LRU RAM cache."""
        now = _now_iso()
        snap_json = snapshot.model_dump_json()

        with self._lock:
            if snapshot.run_id in self._deleted_runs:
                return
            existing = self._snapshot_cache.get(snapshot.run_id)
            if existing is not None and existing[0].version > snapshot.version:
                return

            def _op(conn: sqlite3.Connection) -> bool:
                cur = conn.execute(
                    """
                    INSERT INTO snapshots (run_id, version, snapshot_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        version = excluded.version,
                        snapshot_json = excluded.snapshot_json,
                        updated_at = excluded.updated_at
                    WHERE excluded.version >= snapshots.version
                    """,
                    (snapshot.run_id, snapshot.version, snap_json, now),
                )
                return cur.rowcount > 0

            if self._run_write(_op):
                self._snapshot_cache[snapshot.run_id] = (snapshot.model_copy(deep=True), now)
                self._snapshot_cache.move_to_end(snapshot.run_id)
                while len(self._snapshot_cache) > self._max_cached:
                    self._snapshot_cache.popitem(last=False)

    def load_graph_snapshot(self, run_id: str) -> GraphSnapshot | None:
        """Load `GraphSnapshot` from bounded cache or SQLite (invalidating on newer DB versions)."""
        with self._lock:
            cached_entry = self._snapshot_cache.get(run_id)
            if cached_entry is not None:
                cached_snap, cached_updated_at = cached_entry
                ver_row = self._conn.execute(
                    "SELECT version, updated_at FROM snapshots WHERE run_id = ?", (run_id,)
                ).fetchone()
                if (
                    ver_row is not None
                    and int(ver_row["version"]) == cached_snap.version
                    and str(ver_row["updated_at"]) == cached_updated_at
                ):
                    self._snapshot_cache.move_to_end(run_id)
                    return cached_snap.model_copy(deep=True)
                self._snapshot_cache.pop(run_id, None)
            row = self._conn.execute(
                "SELECT snapshot_json, updated_at FROM snapshots WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            loaded = GraphSnapshot.model_validate_json(row["snapshot_json"])
            self._snapshot_cache[run_id] = (loaded.model_copy(deep=True), str(row["updated_at"]))
            self._snapshot_cache.move_to_end(run_id)
            while len(self._snapshot_cache) > self._max_cached:
                self._snapshot_cache.popitem(last=False)
            return loaded

    def save_message(self, envelope: PeerEnvelope) -> None:
        """Persist an actor `PeerEnvelope` message to SQLite."""
        now = _now_iso()
        env_json = envelope.model_dump_json()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO messages (run_id, msg_id, envelope_json, created_at) VALUES (?, ?, ?, ?)",
                (envelope.run_id, envelope.msg_id, env_json, now),
            )

        with self._lock:
            if envelope.run_id in self._deleted_runs:
                return
            self._run_write(_op)

    def list_messages(self, run_id: str) -> list[PeerEnvelope]:
        """Return all persisted P2P messages for `run_id` in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT envelope_json FROM messages WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
        return [PeerEnvelope.model_validate_json(r["envelope_json"]) for r in rows]

    def save_patch_backups(self, backups: list[PatchBackup]) -> None:
        """Persist pre-edit workspace backups atomically for rollback across restarts."""
        if not backups:
            return

        with self._lock:
            active_backups = [b for b in backups if b.run_id not in self._deleted_runs]
            if not active_backups:
                return

            def _op(conn: sqlite3.Connection) -> None:
                conn.executemany(
                    """
                    INSERT INTO patch_backups (run_id, relative_path, existed_before, previous_content)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            b.run_id,
                            b.relative_path,
                            1 if b.existed_before else 0,
                            b.previous_content,
                        )
                        for b in active_backups
                    ],
                )

            self._run_write(_op)

    def load_patch_backups(self, run_id: str) -> list[PatchBackup]:
        """Load persisted pre-edit backups for `run_id`."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, relative_path, existed_before, previous_content
                FROM patch_backups WHERE run_id = ? ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            PatchBackup(
                run_id=str(r["run_id"]),
                relative_path=str(r["relative_path"]),
                existed_before=bool(r["existed_before"]),
                previous_content=r["previous_content"],
            )
            for r in rows
        ]

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        """Register an SSE subscriber queue for `run_id`."""
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1024)
        tid = threading.get_ident()
        with self._sub_lock:
            self._subscribers[run_id].append((loop, tid, queue))
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a closed SSE subscriber queue so disconnected clients don't leak RAM."""
        with self._sub_lock:
            subs = self._subscribers.get(run_id)
            if not subs:
                return
            kept = [(loop, tid, q) for loop, tid, q in subs if q is not queue]
            if kept:
                self._subscribers[run_id] = kept
            else:
                self._subscribers.pop(run_id, None)

    def flush_and_evict(self, run_id: str) -> None:
        """Evict `run_id` from in-memory caches and drop live SSE subscribers."""
        with self._lock:
            self._snapshot_cache.pop(run_id, None)
        with self._sub_lock:
            self._subscribers.pop(run_id, None)

    def delete_run(self, run_id: str) -> bool:
        """Delete a recorded run and all associated snapshots, events, messages, and backups."""
        with self._lock:

            def _op(conn: sqlite3.Connection) -> bool:
                for table in ("patch_backups", "messages", "events", "snapshots"):
                    conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
                cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
                return cur.rowcount > 0

            deleted = self._run_write(_op)
            self._deleted_runs.pop(run_id, None)
            self._deleted_runs[run_id] = None
            while len(self._deleted_runs) > _MAX_DELETED_RUN_TOMBSTONES:
                self._deleted_runs.popitem(last=False)
            self._snapshot_cache.pop(run_id, None)
        with self._sub_lock:
            self._subscribers.pop(run_id, None)
        return deleted

    def _broadcast(self, run_id: str, event: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subscribers.get(run_id, ()))
        if not subs:
            return
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        cur_tid = threading.get_ident()
        dead_queues: list[asyncio.Queue[dict[str, Any]]] = []
        for sub_loop, sub_tid, queue in subs:
            if sub_loop is not None:
                if sub_loop.is_closed():
                    dead_queues.append(queue)
                    continue
                try:
                    if running_loop is sub_loop:
                        self._enqueue_safe(queue, event)
                    else:
                        sub_loop.call_soon_threadsafe(self._enqueue_safe, queue, event)
                except RuntimeError:
                    dead_queues.append(queue)
            elif cur_tid == sub_tid:
                self._enqueue_safe(queue, event)

        if dead_queues:
            dead_ids = {id(q) for q in dead_queues}
            with self._sub_lock:
                cur = self._subscribers.get(run_id)
                if cur:
                    kept = [(lp, tid, q) for lp, tid, q in cur if id(q) not in dead_ids]
                    if kept:
                        self._subscribers[run_id] = kept
                    else:
                        self._subscribers.pop(run_id, None)

    @staticmethod
    def _enqueue_safe(queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass
