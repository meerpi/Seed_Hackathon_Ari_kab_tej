"""Starlette/SSE Observatory backend (`import-linter` isolated from agents/tools/llm).

Owned by Lane 3 (Tejas). Reads from `RunStoreProtocol` and `ComparatorProtocol`, and
accepts optional dependency-injected `run_launcher` / `run_canceller` callbacks from
`cli.py` so Observatory stays 100% isolated from `agents`, `scheduler`, `tools`, and `llm`.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import random
import secrets
import sqlite3
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from chain_of_command.contracts import ComparatorProtocol, RunStoreProtocol
from chain_of_command.graph.models import ComparisonReport, GraphSnapshot, ProseAuditMetrics
from chain_of_command.observatory._shared import (
    ASSUMPTION_MARKER_RE,
    GAP_MARKER_RE,
    LightweightProseMatcher,
    build_patch_diffs,
    compute_prompt_hash,
    extract_prompt_preview,
    extract_verified_evidence_texts,
    read_final_answer,
    read_store_events,
    read_store_prompt,
    scrub_blind_output,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

RunLauncher = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
RunCanceller = Callable[[str], Awaitable[dict[str, Any]]]

_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<polygon points="16,2 28,9 28,23 16,30 4,23 4,9" fill="#6d28d9"/>'
    '<polygon points="16,8.5 22.5,12.2 22.5,19.8 16,23.5 9.5,19.8 9.5,12.2" fill="none" stroke="#ffffff" stroke-width="1.9"/>'
    '<circle cx="16" cy="16" r="2.6" fill="#ffffff"/>'
    "</svg>"
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_LOCAL_HOSTS: frozenset[str] = _LOOPBACK_HOSTS | {"testserver"}
_ACTIVE_STATES: frozenset[str] = frozenset(
    {"PENDING", "PLANNING", "RUNNING", "AUDITING", "SYNTHESIZING"}
)
_TERMINAL_STATES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
_SESSION_COOKIE = "coc_session"
_DEMO_EMAIL = "evaluator@chainofcommand.local"
_DEMO_NAME = "Evaluator"
_DEMO_PASSWORD = "demo2026"


def _normalize_allowed_hosts(allowed_hosts: Sequence[str] | None) -> frozenset[str]:
    normalized: set[str] = set()
    for raw in allowed_hosts or ():
        item = str(raw).strip().lower()
        if not item or "*" in item:
            continue
        try:
            host = (urlsplit(f"//{item}").hostname or "").lower()
        except ValueError:
            host = ""
        if host:
            normalized.add(host)
    return frozenset(normalized)


def _parse_request_host_and_scheme(
    request: Request,
    *,
    allowed_hosts: frozenset[str] = frozenset(),
) -> tuple[str, int, str, bool] | None:
    """Return `(host_name, host_port, effective_scheme, is_remote_share)` or `None` if malformed."""
    host_header = (request.headers.get("host") or "").strip().lower()
    if not host_header or "@" in host_header or "/" in host_header:
        return None
    req_scheme = (request.url.scheme or "http").lower()
    client_host = (request.client.host if request.client else "") or ""
    forwarded_proto = (
        (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
    )
    try:
        parsed_host = urlsplit(f"//{host_header}")
        host_name = (parsed_host.hostname or "").lower()
        is_allowlisted_share = host_name in allowed_hosts and host_name not in _LOCAL_HOSTS
        effective_scheme = (
            forwarded_proto
            if (
                is_allowlisted_share
                and client_host in _LOOPBACK_HOSTS
                and forwarded_proto in {"http", "https"}
            )
            else req_scheme
        )
        host_port = parsed_host.port or (443 if effective_scheme == "https" else 80)
    except ValueError:
        return None
    return host_name, host_port, effective_scheme, is_allowlisted_share


def _check_mutation_request(
    request: Request,
    *,
    allowed_hosts: frozenset[str] = frozenset(),
    require_json: bool = False,
) -> JSONResponse | None:
    """Enforce loopback or explicitly allowlisted Host, same-origin Origin, and JSON."""
    parsed = _parse_request_host_and_scheme(request, allowed_hosts=allowed_hosts)
    if parsed is None:
        return JSONResponse({"error": "Forbidden Host header."}, status_code=403)
    host_name, host_port, effective_scheme, _ = parsed

    if (request.headers.get("sec-fetch-site") or "").strip().lower() == "cross-site":
        return JSONResponse({"error": "Cross-site request forbidden."}, status_code=403)

    origin = (request.headers.get("origin") or "").strip()
    permitted_hosts = _LOOPBACK_HOSTS | allowed_hosts | ({"testserver"} if not origin else set())
    if host_name not in permitted_hosts:
        return JSONResponse(
            {"error": "Non-loopback Host forbidden for state-changing requests."},
            status_code=403,
        )

    if origin:
        try:
            parsed_origin = urlsplit(origin)
            orig_scheme = parsed_origin.scheme.lower()
            orig_host = (parsed_origin.hostname or "").lower()
            orig_port = parsed_origin.port or (443 if orig_scheme == "https" else 80)
        except ValueError:
            return JSONResponse({"error": "Invalid Origin header."}, status_code=403)
        if (
            orig_scheme not in {"http", "https"}
            or parsed_origin.username is not None
            or parsed_origin.password is not None
            or orig_scheme != effective_scheme
            or orig_host not in (_LOOPBACK_HOSTS | allowed_hosts)
            or orig_host != host_name
            or orig_port != host_port
        ):
            return JSONResponse(
                {"error": "Origin mismatch forbidden for state-changing requests."},
                status_code=403,
            )

    if require_json:
        content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return JSONResponse(
                {"error": "Content-Type must be application/json."},
                status_code=415,
            )
    return None


def _compute_latency(status: Any) -> float:
    if status is None or status.finished_at is None or status.started_at is None:
        return 0.0
    return round(max(0.0, (status.finished_at - status.started_at).total_seconds()), 3)


class _ReadOnlyFallbackComparator:
    """Self-contained read-only comparator aligned cleanly with `SymmetricComparator`."""

    def __init__(self) -> None:
        self._matcher = LightweightProseMatcher()

    def analyze_prose(
        self,
        prompt: str,
        output_text: str,
        evidence_texts: list[str],
        *,
        run_id: str,
        llm_calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_sec: float = 0.0,
        applied_patches_count: int = 0,
    ) -> ProseAuditMetrics:
        stats = self._matcher.analyze_prose(
            prompt,
            output_text,
            evidence_texts,
            run_id=run_id,
            llm_calls=llm_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_sec=latency_sec,
            applied_patches_count=applied_patches_count,
        )
        return ProseAuditMetrics(
            **stats,
            assumption_markers=len(ASSUMPTION_MARKER_RE.findall(output_text)),
            gap_markers=len(GAP_MARKER_RE.findall(output_text)),
        )

    def compare_runs(
        self,
        team_run_id: str,
        baseline_run_id: str,
        store: RunStoreProtocol,
    ) -> ComparisonReport:
        metrics: list[ProseAuditMetrics] = []
        for rid in (team_run_id, baseline_run_id):
            status = store.get_run_status(rid)
            if status is None:
                raise ValueError(f"Run '{rid}' not found.")
            events = read_store_events(store, rid)
            snap = store.load_graph_snapshot(rid)
            prompt = read_store_prompt(store, rid, events, snap)
            answer = read_final_answer(events)
            ev_texts = extract_verified_evidence_texts(snap)
            latency = _compute_latency(status)
            patches = sum(1 for p in snap.patches if p.applied) if snap else 0
            metrics.append(
                self.analyze_prose(
                    prompt,
                    answer,
                    ev_texts,
                    run_id=rid,
                    llm_calls=status.llm_calls,
                    input_tokens=status.input_tokens,
                    output_tokens=status.output_tokens,
                    latency_sec=round(latency, 4),
                    applied_patches_count=patches,
                )
            )
        return ComparisonReport(team=metrics[0], baseline=metrics[1])


def _hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        120_000,
    ).hex()


def _hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class _ProfileStore:
    """Offline-first SQLite store mapping operator accounts, sessions, and owned runs."""

    def __init__(self, db_path: Path | str) -> None:
        self._lock = threading.RLock()
        db_str = str(db_path)
        self._conn = sqlite3.connect(db_str, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if db_str != ":memory:":
                self._conn.execute("PRAGMA busy_timeout=5000;")
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    email TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS profile_runs (
                    run_id TEXT PRIMARY KEY,
                    owner_email TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    email TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_profile_runs_owner
                    ON profile_runs(owner_email);
                CREATE INDEX IF NOT EXISTS idx_sessions_email
                    ON sessions(email);
                """
            )
            self._seed_demo_operator()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _seed_demo_operator(self) -> None:
        row = self._conn.execute(
            "SELECT 1 FROM profiles WHERE email = ?", (_DEMO_EMAIL,)
        ).fetchone()
        if row is not None:
            return
        salt = secrets.token_hex(16)
        pw_hash = _hash_password(_DEMO_PASSWORD, salt)
        self._conn.execute(
            "INSERT INTO profiles (email, name, role, salt, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                _DEMO_EMAIL,
                _DEMO_NAME,
                "Verification Engineer",
                salt,
                pw_hash,
                datetime.now(UTC).isoformat(),
            ),
        )

    def register(
        self,
        *,
        name: str,
        email: str,
        password: str,
        role: str = "Verification Engineer",
    ) -> dict[str, str]:
        clean_name = name.strip()
        clean_email = email.strip().lower()
        clean_role = role.strip() or "Verification Engineer"
        if not clean_name or not clean_email or "@" not in clean_email:
            raise ValueError("Enter a valid name and email address.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters.")
        with self._lock:
            existing = self._conn.execute(
                "SELECT 1 FROM profiles WHERE email = ?", (clean_email,)
            ).fetchone()
            if existing is not None:
                raise FileExistsError("An account with this email already exists — sign in.")
            salt = secrets.token_hex(16)
            pw_hash = _hash_password(password, salt)
            self._conn.execute(
                "INSERT INTO profiles (email, name, role, salt, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    clean_email,
                    clean_name,
                    clean_role,
                    salt,
                    pw_hash,
                    datetime.now(UTC).isoformat(),
                ),
            )
        return {"name": clean_name, "email": clean_email, "role": clean_role}

    def authenticate(self, *, email: str, password: str) -> dict[str, str] | None:
        clean_email = email.strip().lower()
        if not clean_email or not password:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT email, name, role, salt, password_hash FROM profiles WHERE email = ?",
                (clean_email,),
            ).fetchone()
        if row is None:
            return None
        candidate = _hash_password(password, str(row["salt"]))
        if not hmac.compare_digest(candidate, str(row["password_hash"])):
            return None
        return {
            "name": str(row["name"]),
            "email": str(row["email"]),
            "role": str(row["role"]),
        }

    def create_session(self, email: str, *, ttl_seconds: int = 7 * 86400) -> str:
        token = secrets.token_urlsafe(32)
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=max(60, ttl_seconds))
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions (token_hash, email, expires_at, created_at) VALUES (?, ?, ?, ?)",
                (
                    _hash_session_token(token),
                    email.strip().lower(),
                    expires.isoformat(),
                    now.isoformat(),
                ),
            )
        return token

    def get_session_profile(self, token: str | None) -> dict[str, str] | None:
        if not token:
            return None
        token_hash = _hash_session_token(token)
        now_iso = datetime.now(UTC).isoformat()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.expires_at, p.email, p.name, p.role
                FROM sessions s
                JOIN profiles p ON p.email = s.email
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if str(row["expires_at"]) <= now_iso:
                self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                return None
        return {
            "name": str(row["name"]),
            "email": str(row["email"]),
            "role": str(row["role"]),
        }

    def delete_session(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._conn.execute(
                "DELETE FROM sessions WHERE token_hash = ?", (_hash_session_token(token),)
            )

    def assign_runs(self, owner_email: str, run_ids: list[str]) -> None:
        clean_owner = owner_email.strip().lower()
        if not clean_owner or not run_ids:
            return
        now_iso = datetime.now(UTC).isoformat()
        with self._lock:
            for rid in run_ids:
                clean_id = str(rid).strip()
                if not clean_id:
                    continue
                self._conn.execute(
                    "INSERT OR REPLACE INTO profile_runs (run_id, owner_email, created_at) VALUES (?, ?, ?)",
                    (clean_id, clean_owner, now_iso),
                )

    def get_run_owner(self, run_id: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT owner_email FROM profile_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return str(row["owner_email"]) if row is not None else ""

    def get_owner_map(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT run_id, owner_email FROM profile_runs").fetchall()
        return {str(r["run_id"]): str(r["owner_email"]) for r in rows}

    def remove_run(self, run_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM profile_runs WHERE run_id = ?", (run_id,))


def create_observatory_app(
    store: RunStoreProtocol,
    *,
    comparator: ComparatorProtocol | Any = None,
    run_launcher: RunLauncher | None = None,
    run_canceller: RunCanceller | None = None,
    runtime_defaults: dict[str, Any] | None = None,
    allowed_hosts: Sequence[str] | None = None,
) -> Starlette:
    """Create the Starlette Observatory API + SSE + static UI application."""
    comp = comparator or _ReadOnlyFallbackComparator()
    defaults = dict(runtime_defaults or {})
    extra_allowed_hosts = _normalize_allowed_hosts(allowed_hosts)
    sys_rng = random.SystemRandom()
    raw_db_path = getattr(store, "db_path", None)
    if isinstance(raw_db_path, Path) and str(raw_db_path) != ":memory:":
        profile_db: Path | str = raw_db_path.parent / "observatory_profiles.db"
    else:
        profile_db = ":memory:"
    profile_store = _ProfileStore(profile_db)

    def _session_profile(request: Request) -> dict[str, str] | None:
        return profile_store.get_session_profile(request.cookies.get(_SESSION_COOKIE))

    def _is_remote_host(request: Request) -> tuple[bool, bool, str]:
        """Return `(host_allowed, is_remote_share, effective_scheme)`."""
        parsed = _parse_request_host_and_scheme(request, allowed_hosts=extra_allowed_hosts)
        if parsed is None:
            return False, True, "http"
        host_name, _, effective_scheme, is_remote_share = parsed
        if host_name in _LOCAL_HOSTS:
            return True, False, effective_scheme
        if is_remote_share:
            return True, True, effective_scheme
        return False, True, effective_scheme

    def _require_remote_session(
        request: Request,
    ) -> tuple[dict[str, str] | None, bool, JSONResponse | None]:
        """Validate Host and enforce a real server session cookie on shared tunnel hosts."""
        allowed, is_remote, _ = _is_remote_host(request)
        if not allowed:
            return (
                None,
                is_remote,
                JSONResponse({"error": "Forbidden Host header."}, status_code=403),
            )
        session = _session_profile(request)
        if is_remote and session is None:
            return (
                None,
                is_remote,
                JSONResponse({"error": "Authentication required."}, status_code=401),
            )
        return session, is_remote, None

    def _set_session_cookie(
        response: JSONResponse,
        request: Request,
        email: str,
        *,
        remember: bool = True,
    ) -> None:
        ttl = 7 * 86400 if remember else 86400
        token = profile_store.create_session(email, ttl_seconds=ttl)
        _, _, scheme = _is_remote_host(request)
        response.set_cookie(
            key=_SESSION_COOKIE,
            value=token,
            max_age=ttl if remember else None,
            httponly=True,
            samesite="lax",
            secure=(scheme == "https"),
            path="/",
        )

    def _check_run_access(
        run_id: str,
        session: dict[str, str] | None,
        is_remote: bool,
    ) -> JSONResponse | None:
        if not is_remote:
            return None
        owner = profile_store.get_run_owner(run_id)
        session_email = (session or {}).get("email", "")
        if owner and owner != session_email:
            return JSONResponse({"error": f"Run '{run_id}' is not accessible."}, status_code=403)
        return None

    async def index(_request: Request) -> Response:
        index_file = STATIC_DIR / "index.html"
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    async def favicon(_request: Request) -> Response:
        logo_file = STATIC_DIR / "logo.png"
        if logo_file.is_file():
            return Response(
                logo_file.read_bytes(),
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        return Response(
            _FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    async def health(_request: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def capabilities(_request: Request) -> Response:
        return JSONResponse(
            {
                "can_launch": run_launcher is not None,
                "can_cancel": run_canceller is not None,
                "defaults": defaults,
            }
        )

    async def auth_me(request: Request) -> Response:
        return JSONResponse({"profile": _session_profile(request)})

    async def auth_register(request: Request) -> Response:
        guard = _check_mutation_request(
            request, allowed_hosts=extra_allowed_hosts, require_json=True
        )
        if guard is not None:
            return guard
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)
        try:
            profile = profile_store.register(
                name=str(body.get("name") or ""),
                email=str(body.get("email") or ""),
                password=str(body.get("password") or ""),
                role=str(body.get("role") or "Verification Engineer"),
            )
        except FileExistsError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        resp = JSONResponse({"profile": profile}, status_code=201)
        _set_session_cookie(resp, request, profile["email"], remember=True)
        return resp

    async def auth_login(request: Request) -> Response:
        guard = _check_mutation_request(
            request, allowed_hosts=extra_allowed_hosts, require_json=True
        )
        if guard is not None:
            return guard
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)
        profile = profile_store.authenticate(
            email=str(body.get("email") or ""),
            password=str(body.get("password") or ""),
        )
        if profile is None:
            return JSONResponse(
                {"error": "Invalid email or password. Check your credentials or Sign Up."},
                status_code=401,
            )
        remember = bool(body.get("remember", True))
        resp = JSONResponse({"profile": profile}, status_code=200)
        _set_session_cookie(resp, request, profile["email"], remember=remember)
        return resp

    async def auth_logout(request: Request) -> Response:
        guard = _check_mutation_request(request, allowed_hosts=extra_allowed_hosts)
        if guard is not None:
            return guard
        profile_store.delete_session(request.cookies.get(_SESSION_COOKIE))
        resp = JSONResponse({"ok": True}, status_code=200)
        resp.delete_cookie(_SESSION_COOKIE, path="/")
        return resp

    async def list_runs(request: Request) -> Response:
        session, is_remote, err = _require_remote_session(request)
        if err is not None:
            return err
        if is_remote and session is not None:
            profile_filter = session["email"]
        else:
            profile_filter = str(request.query_params.get("profile") or "").strip().lower()
        owner_map = profile_store.get_owner_map()
        bulk_fn = getattr(store, "list_runs_with_prompts", None)
        if callable(bulk_fn):
            bulk_rows: Any = bulk_fn(limit=100)
            rows: list[tuple[Any, str]] = [(r, str(p or "")) for r, p in bulk_rows]
        else:
            rows = [(r, read_store_prompt(store, r.run_id)) for r in store.list_runs(limit=100)]
        enriched: list[dict[str, Any]] = []
        for r, prompt in rows:
            owner = owner_map.get(r.run_id, "")
            # Isolate profile-owned runs between operators while keeping unowned MCP/CLI/eval runs visible.
            if profile_filter and owner and owner != profile_filter:
                continue
            item = r.model_dump(mode="json")
            item["prompt_preview"] = extract_prompt_preview(prompt) if prompt else ""
            item["prompt_hash"] = compute_prompt_hash(prompt) if prompt else ""
            item["latency_sec"] = _compute_latency(r)
            item["owner_profile"] = owner
            enriched.append(item)
        return JSONResponse({"runs": enriched})

    async def get_run_detail(request: Request) -> Response:
        session, is_remote, err = _require_remote_session(request)
        if err is not None:
            return err
        run_id = str(request.path_params["run_id"])
        access_err = _check_run_access(run_id, session, is_remote)
        if access_err is not None:
            return access_err
        status = store.get_run_status(run_id)
        snapshot = store.load_graph_snapshot(run_id)
        if status is None and snapshot is None:
            return JSONResponse({"error": f"Run '{run_id}' not found"}, status_code=404)

        events = read_store_events(store, run_id)
        prompt = read_store_prompt(store, run_id, events, snapshot)
        final_answer = read_final_answer(events)
        messages = [m.model_dump(mode="json") for m in store.list_messages(run_id)]
        raw_backups = store.load_patch_backups(run_id)
        backups = [b.model_dump(mode="json") for b in raw_backups]
        resolved_snap = snapshot or GraphSnapshot(run_id=run_id)
        patch_diffs = build_patch_diffs(resolved_snap.patches, raw_backups)
        latency_sec = _compute_latency(status)

        prose_audit: dict[str, Any] | None = None
        if final_answer:
            ev_texts = extract_verified_evidence_texts(resolved_snap)
            applied_patches_count = sum(1 for p in resolved_snap.patches if p.applied)
            audit_metrics = comp.analyze_prose(
                prompt,
                final_answer,
                ev_texts,
                run_id=run_id,
                llm_calls=status.llm_calls if status is not None else 0,
                input_tokens=status.input_tokens if status is not None else 0,
                output_tokens=status.output_tokens if status is not None else 0,
                latency_sec=latency_sec,
                applied_patches_count=applied_patches_count,
            )
            prose_audit = audit_metrics.model_dump(mode="json")

        return JSONResponse(
            {
                "run_id": run_id,
                "status": status.model_dump(mode="json") if status is not None else None,
                "prompt": prompt,
                "prompt_hash": compute_prompt_hash(prompt) if prompt else "",
                "final_answer": final_answer,
                "latency_sec": latency_sec,
                "prose_audit": prose_audit,
                "snapshot": resolved_snap.model_dump(mode="json"),
                "messages": messages,
                "events": events,
                "backups": backups,
                "patch_diffs": patch_diffs,
            }
        )

    async def launch_run(request: Request) -> Response:
        guard = _check_mutation_request(
            request, allowed_hosts=extra_allowed_hosts, require_json=True
        )
        if guard is not None:
            return guard
        session, is_remote, err = _require_remote_session(request)
        if err is not None:
            return err
        if run_launcher is None:
            return JSONResponse(
                {
                    "error": (
                        "Run launching is unavailable in read-only mode. "
                        "Start via `coc ui` or `coc serve --ui-port` to enable live launches."
                    )
                },
                status_code=501,
            )
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)

        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return JSONResponse({"error": "Field 'prompt' is required."}, status_code=400)

        mode = str(body.get("mode") or "team").strip().lower()
        if mode not in {"team", "baseline", "ab_pair"}:
            return JSONResponse(
                {"error": "Field 'mode' must be 'team', 'baseline', or 'ab_pair'."},
                status_code=400,
            )

        payload = dict(body)
        requested_owner = str(payload.pop("owner_profile", "") or "").strip().lower()
        if is_remote and session is not None:
            owner_profile = session["email"]
        else:
            owner_profile = requested_owner or (session["email"] if session is not None else "")
        payload["prompt"] = prompt
        payload["mode"] = mode

        try:
            launched = await run_launcher(payload)
        except PermissionError as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse(
                {"error": f"{type(exc).__name__}: {exc}"},
                status_code=500,
            )
        if owner_profile and isinstance(launched, dict):
            assigned_ids: list[str] = []
            primary_id = str(launched.get("primary_run_id") or "").strip()
            if primary_id:
                assigned_ids.append(primary_id)
            for rid in launched.get("run_ids") or []:
                clean_rid = str(rid or "").strip()
                if clean_rid and clean_rid not in assigned_ids:
                    assigned_ids.append(clean_rid)
            for key in ("team_run_id", "baseline_run_id"):
                val = str(launched.get(key) or "").strip()
                if val and val not in assigned_ids:
                    assigned_ids.append(val)
            profile_store.assign_runs(owner_profile, assigned_ids)
        return JSONResponse(launched, status_code=202)

    async def cancel_run(request: Request) -> Response:
        guard = _check_mutation_request(request, allowed_hosts=extra_allowed_hosts)
        if guard is not None:
            return guard
        session, is_remote, err = _require_remote_session(request)
        if err is not None:
            return err
        if run_canceller is None:
            return JSONResponse(
                {
                    "error": (
                        "Run cancellation is unavailable in read-only mode. "
                        "Start via `coc ui` or `coc serve --ui-port`."
                    )
                },
                status_code=501,
            )
        run_id = str(request.path_params["run_id"])
        access_err = _check_run_access(run_id, session, is_remote)
        if access_err is not None:
            return access_err
        if store.get_run_status(run_id) is None:
            return JSONResponse({"error": f"Run '{run_id}' not found."}, status_code=404)
        try:
            res = await run_canceller(run_id)
        except KeyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except Exception as exc:
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
        return JSONResponse(res, status_code=200)

    async def delete_run(request: Request) -> Response:
        guard = _check_mutation_request(request, allowed_hosts=extra_allowed_hosts)
        if guard is not None:
            return guard
        session, is_remote, err = _require_remote_session(request)
        if err is not None:
            return err
        run_id = str(request.path_params["run_id"])
        access_err = _check_run_access(run_id, session, is_remote)
        if access_err is not None:
            return access_err
        status = store.get_run_status(run_id)
        snapshot = store.load_graph_snapshot(run_id)
        if status is None and snapshot is None:
            return JSONResponse({"error": f"Run '{run_id}' not found."}, status_code=404)

        if status is not None and str(status.state).upper() in _ACTIVE_STATES:
            if run_canceller is None:
                return JSONResponse(
                    {"error": f"Run '{run_id}' is active; cancel it before deleting."},
                    status_code=409,
                )
            try:
                cancel_res = await run_canceller(run_id)
            except KeyError:
                cancel_res = {}
            except Exception as exc:
                return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
            latest = store.get_run_status(run_id)
            if (
                cancel_res.get("cancelled") is False
                and latest is not None
                and str(latest.state).upper() in _ACTIVE_STATES
            ):
                return JSONResponse(
                    {
                        "error": (
                            f"Run '{run_id}' is still active ({latest.state}); "
                            "cannot delete while live execution is shutting down."
                        )
                    },
                    status_code=409,
                )

        delete_fn = getattr(store, "delete_run", None)
        if not callable(delete_fn):
            return JSONResponse(
                {"error": "RunStore does not support deleting runs."},
                status_code=501,
            )
        deleted = bool(delete_fn(run_id))
        if deleted:
            profile_store.remove_run(run_id)
        return JSONResponse({"run_id": run_id, "deleted": deleted}, status_code=200)

    async def stream_run(request: Request) -> Response:
        session, is_remote, err = _require_remote_session(request)
        if err is not None:
            return err
        run_id = str(request.path_params["run_id"])
        access_err = _check_run_access(run_id, session, is_remote)
        if access_err is not None:
            return access_err
        if store.get_run_status(run_id) is None and store.load_graph_snapshot(run_id) is None:
            return JSONResponse({"error": f"Run '{run_id}' not found"}, status_code=404)

        once_param = request.query_params.get("once")
        max_events_raw = request.query_params.get("max_events")
        max_events = int(max_events_raw) if max_events_raw and max_events_raw.isdigit() else None

        async def _event_stream() -> AsyncIterator[bytes]:
            sent_count = 0
            queue: asyncio.Queue[dict[str, Any]] | None = None
            try:
                queue = store.subscribe(run_id)
                cur_status = store.get_run_status(run_id)
                cur_snapshot = store.load_graph_snapshot(run_id)
                init_payload = {
                    "type": "snapshot_sync",
                    "payload": {
                        "run_id": run_id,
                        "status": cur_status.model_dump(mode="json")
                        if cur_status is not None
                        else None,
                        "snapshot_version": cur_snapshot.version if cur_snapshot is not None else 0,
                    },
                }
                yield f"event: snapshot_sync\ndata: {json.dumps(init_payload)}\n\n".encode()
                if once_param == "1":
                    return
                if (
                    max_events is None
                    and cur_status is not None
                    and str(cur_status.state).upper() in _TERMINAL_STATES
                ):
                    return

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=10.0)
                    except TimeoutError:
                        yield b": keepalive\n\n"
                        continue

                    etype = str(event.get("type", "message"))
                    yield f"event: {etype}\ndata: {json.dumps(event)}\n\n".encode()
                    sent_count += 1
                    if max_events is not None and sent_count >= max_events:
                        break
                    if max_events is None and etype in {
                        "run_completed",
                        "run_failed",
                        "run_cancelled",
                    }:
                        break
            except asyncio.CancelledError:
                return
            finally:
                if queue is not None:
                    unsub = getattr(store, "unsubscribe", None)
                    if callable(unsub):
                        unsub(run_id, queue)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def compare_runs(request: Request) -> Response:
        session, is_remote, err = _require_remote_session(request)
        if err is not None:
            return err
        team_id = request.query_params.get("team", "").strip()
        baseline_id = request.query_params.get("baseline", "").strip()
        if not team_id or not baseline_id:
            return JSONResponse(
                {"error": "Query parameters 'team' and 'baseline' are required."},
                status_code=400,
            )
        for rid in (team_id, baseline_id):
            access_err = _check_run_access(rid, session, is_remote)
            if access_err is not None:
                return access_err
        seed_raw = (request.query_params.get("seed") or "").strip()
        if not seed_raw or seed_raw.lower() == "random":
            seed = sys_rng.randint(1, 999_999)
        else:
            try:
                seed = int(seed_raw)
            except ValueError:
                seed = sys_rng.randint(1, 999_999)

        if store.get_run_status(team_id) is None:
            return JSONResponse({"error": f"Team run '{team_id}' not found."}, status_code=404)
        if store.get_run_status(baseline_id) is None:
            return JSONResponse(
                {"error": f"Baseline run '{baseline_id}' not found."}, status_code=404
            )

        report = comp.compare_runs(team_id, baseline_id, store)
        team_events = read_store_events(store, team_id)
        base_events = read_store_events(store, baseline_id)
        team_snap = store.load_graph_snapshot(team_id)
        base_snap = store.load_graph_snapshot(baseline_id)
        team_prompt = read_store_prompt(store, team_id, team_events, team_snap)
        base_prompt = read_store_prompt(store, baseline_id, base_events, base_snap)
        prompt_match = bool(
            team_prompt
            and base_prompt
            and compute_prompt_hash(team_prompt) == compute_prompt_hash(base_prompt)
        )

        team_text = scrub_blind_output(read_final_answer(team_events))
        base_text = scrub_blind_output(read_final_answer(base_events))

        rng = random.Random(seed)
        if rng.random() < 0.5:
            label_mapping = {"A": "team", "B": "baseline"}
            responses = {"A": team_text, "B": base_text}
        else:
            label_mapping = {"A": "baseline", "B": "team"}
            responses = {"A": base_text, "B": team_text}

        report_with_map = report.model_copy(update={"label_mapping": label_mapping})
        return JSONResponse(
            {
                "team_run_id": team_id,
                "baseline_run_id": baseline_id,
                "seed": seed,
                "prompt_match": prompt_match,
                "prompts": {"team": team_prompt, "baseline": base_prompt},
                "label_mapping": label_mapping,
                "responses": responses,
                "report": report_with_map.model_dump(mode="json"),
            }
        )

    routes: list[Route | Mount] = [
        Route("/", endpoint=index, methods=["GET"]),
        Route("/favicon.ico", endpoint=favicon, methods=["GET"]),
        Route("/api/health", endpoint=health, methods=["GET"]),
        Route("/api/capabilities", endpoint=capabilities, methods=["GET"]),
        Route("/api/auth/me", endpoint=auth_me, methods=["GET"]),
        Route("/api/auth/register", endpoint=auth_register, methods=["POST"]),
        Route("/api/auth/login", endpoint=auth_login, methods=["POST"]),
        Route("/api/auth/logout", endpoint=auth_logout, methods=["POST"]),
        Route("/api/runs", endpoint=list_runs, methods=["GET"]),
        Route("/api/runs/launch", endpoint=launch_run, methods=["POST"]),
        Route("/api/runs/{run_id}", endpoint=get_run_detail, methods=["GET"]),
        Route("/api/runs/{run_id}", endpoint=delete_run, methods=["DELETE"]),
        Route("/api/runs/{run_id}/cancel", endpoint=cancel_run, methods=["POST"]),
        Route("/api/runs/{run_id}/stream", endpoint=stream_run, methods=["GET"]),
        Route("/api/compare", endpoint=compare_runs, methods=["GET"]),
    ]
    if STATIC_DIR.exists():
        routes.append(Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"))

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            profile_store.close()

    return Starlette(routes=routes, lifespan=_lifespan)


__all__ = ["STATIC_DIR", "RunCanceller", "RunLauncher", "create_observatory_app"]
