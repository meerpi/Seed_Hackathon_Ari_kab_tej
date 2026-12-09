"""Starlette/SSE Observatory backend (`import-linter` isolated from agents/tools/llm).

Owned by Lane 3 (Tejas). Reads from `RunStoreProtocol` and `ComparatorProtocol`, and
accepts optional dependency-injected `run_launcher` / `run_canceller` callbacks from
`cli.py` so Observatory stays 100% isolated from `agents`, `scheduler`, `tools`, and `llm`.
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import ipaddress
import json
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from chain_of_command.contracts import ComparatorProtocol, RunStoreProtocol
from chain_of_command.graph.models import ComparisonReport, GraphSnapshot, ProseAuditMetrics
from chain_of_command.observatory._shared import (
    ASSUMPTION_MARKER_RE,
    GAP_MARKER_RE,
    LightweightProseMatcher,
    build_anonymized_pair,
    build_patch_diffs,
    compute_prompt_hash,
    extract_prompt_preview,
    extract_verified_evidence_texts,
    read_final_answer,
    read_store_events,
    read_store_prompt,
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
_MAX_LAUNCH_PROMPT_CHARS = 100_000
_MAX_SSE_STREAMS = 64


class _ObservatoryBearerAuthMiddleware:
    """Protect Observatory `/api/*` endpoints when a Bearer token is configured."""

    def __init__(self, app: ASGIApp, bearer_token: str) -> None:
        self.app = app
        self._expected = f"Bearer {bearer_token}"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "GET").upper()
        if path.startswith("/api/") and not (
            method in {"GET", "HEAD"} and path in {"/api/health", "/api/healthz"}
        ):
            auth_header = ""
            for raw_key, raw_val in scope.get("headers", ()):
                if raw_key.decode("latin-1").strip().lower() == "authorization":
                    auth_header = raw_val.decode("latin-1").strip()
                    break
            if not auth_header or not hmac.compare_digest(auth_header, self._expected):
                resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _is_trusted_proxy_ip(client_host: str) -> bool:
    """Return True for loopback or private reverse-proxy edges (Docker bridge / PaaS ingress)."""
    if client_host in _LOOPBACK_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(client_host.split("%", 1)[0])
    except ValueError:
        return False
    return addr.is_loopback or addr.is_private or addr.is_link_local


_ACTIVE_STATES: frozenset[str] = frozenset(
    {"PENDING", "PLANNING", "RUNNING", "AUDITING", "SYNTHESIZING"}
)
_TERMINAL_STATES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "CANCELLED"})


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
                and _is_trusted_proxy_ip(client_host)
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
        url_evidence_texts: list[str] | None = None,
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
            url_evidence_texts=url_evidence_texts,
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
            url_texts = extract_verified_evidence_texts(snap, include_sandbox=False)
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
                    url_evidence_texts=url_texts,
                )
            )
        return ComparisonReport(team=metrics[0], baseline=metrics[1])


def create_observatory_app(
    store: RunStoreProtocol,
    *,
    comparator: ComparatorProtocol | Any = None,
    run_launcher: RunLauncher | None = None,
    run_canceller: RunCanceller | None = None,
    runtime_defaults: dict[str, Any] | None = None,
    allowed_hosts: Sequence[str] | None = None,
    bearer_token: str | None = None,
    allow_delete: bool = True,
) -> Starlette:
    """Create the Starlette Observatory API + SSE + static UI application."""
    comp = comparator or _ReadOnlyFallbackComparator()
    defaults = dict(runtime_defaults or {})
    extra_allowed_hosts = _normalize_allowed_hosts(allowed_hosts)
    sys_rng = random.SystemRandom()
    active_sse_streams = 0
    supports_url_evidence = "url_evidence_texts" in inspect.signature(comp.analyze_prose).parameters

    def _check_host(request: Request) -> JSONResponse | None:
        parsed = _parse_request_host_and_scheme(request, allowed_hosts=extra_allowed_hosts)
        if parsed is None or (parsed[0] not in _LOCAL_HOSTS and not parsed[3]):
            return JSONResponse({"error": "Forbidden Host header."}, status_code=403)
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

    async def capabilities(request: Request) -> Response:
        err = _check_host(request)
        if err is not None:
            return err
        return JSONResponse(
            {
                "can_launch": run_launcher is not None,
                "can_cancel": run_canceller is not None,
                "can_delete": allow_delete,
                "defaults": defaults,
            }
        )

    async def list_runs(request: Request) -> Response:
        err = _check_host(request)
        if err is not None:
            return err
        bulk_fn = getattr(store, "list_runs_with_prompts", None)
        if callable(bulk_fn):
            bulk_rows: Any = bulk_fn(limit=100)
            rows: list[tuple[Any, str]] = [(r, str(p or "")) for r, p in bulk_rows]
        else:
            rows = [(r, read_store_prompt(store, r.run_id)) for r in store.list_runs(limit=100)]
        enriched: list[dict[str, Any]] = []
        for r, prompt in rows:
            item = r.model_dump(mode="json")
            item["prompt_preview"] = extract_prompt_preview(prompt) if prompt else ""
            item["prompt_hash"] = compute_prompt_hash(prompt) if prompt else ""
            item["latency_sec"] = _compute_latency(r)
            enriched.append(item)
        return JSONResponse({"runs": enriched})

    async def get_run_detail(request: Request) -> Response:
        err = _check_host(request)
        if err is not None:
            return err
        run_id = str(request.path_params["run_id"])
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
            extra_kwargs: dict[str, Any] = {}
            if supports_url_evidence:
                extra_kwargs["url_evidence_texts"] = extract_verified_evidence_texts(
                    resolved_snap, include_sandbox=False
                )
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
                **extra_kwargs,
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
        if len(prompt) > _MAX_LAUNCH_PROMPT_CHARS:
            return JSONResponse(
                {
                    "error": f"Field 'prompt' exceeds maximum length ({_MAX_LAUNCH_PROMPT_CHARS} chars)."
                },
                status_code=400,
            )

        mode = str(body.get("mode") or "team").strip().lower()
        if mode not in {"team", "baseline", "ab_pair"}:
            return JSONResponse(
                {"error": "Field 'mode' must be 'team', 'baseline', or 'ab_pair'."},
                status_code=400,
            )

        payload = dict(body)
        payload.pop("owner_profile", None)
        payload.pop("base_url", None)
        payload.pop("api_key", None)
        payload.pop("byok_api_key", None)
        header_api_key = (request.headers.get("x-llm-api-key") or "").strip()
        if header_api_key:
            payload["byok_api_key"] = header_api_key
        payload["prompt"] = prompt
        payload["mode"] = mode

        try:
            launched = await run_launcher(payload)
        except PermissionError as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except OverflowError as exc:
            return JSONResponse({"error": str(exc)}, status_code=429)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse(
                {"error": f"{type(exc).__name__}: {exc}"},
                status_code=500,
            )
        return JSONResponse(launched, status_code=202)

    async def cancel_run(request: Request) -> Response:
        guard = _check_mutation_request(request, allowed_hosts=extra_allowed_hosts)
        if guard is not None:
            return guard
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
        if not allow_delete:
            return JSONResponse(
                {"error": "Run deletion is disabled in read-only mode."},
                status_code=403,
            )
        run_id = str(request.path_params["run_id"])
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
        return JSONResponse({"run_id": run_id, "deleted": deleted}, status_code=200)

    async def stream_run(request: Request) -> Response:
        nonlocal active_sse_streams
        err = _check_host(request)
        if err is not None:
            return err
        if active_sse_streams >= _MAX_SSE_STREAMS:
            return JSONResponse(
                {"error": "Too many concurrent SSE streams."},
                status_code=429,
            )
        run_id = str(request.path_params["run_id"])
        if store.get_run_status(run_id) is None and store.load_graph_snapshot(run_id) is None:
            return JSONResponse({"error": f"Run '{run_id}' not found"}, status_code=404)

        once_param = request.query_params.get("once")
        max_events_raw = request.query_params.get("max_events")
        max_events = int(max_events_raw) if max_events_raw and max_events_raw.isdigit() else None

        active_sse_streams += 1

        async def _event_stream() -> AsyncIterator[bytes]:
            nonlocal active_sse_streams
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
                        latest_status = await asyncio.to_thread(store.get_run_status, run_id)
                        if latest_status is None:
                            break
                        if str(latest_status.state).upper() in _TERMINAL_STATES:
                            latest_snap = await asyncio.to_thread(store.load_graph_snapshot, run_id)
                            final_sync = {
                                "type": "snapshot_sync",
                                "payload": {
                                    "run_id": run_id,
                                    "status": latest_status.model_dump(mode="json"),
                                    "snapshot_version": (
                                        latest_snap.version if latest_snap is not None else 0
                                    ),
                                },
                            }
                            yield f"event: snapshot_sync\ndata: {json.dumps(final_sync)}\n\n".encode()
                            break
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
                active_sse_streams = max(0, active_sse_streams - 1)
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
        err = _check_host(request)
        if err is not None:
            return err
        team_id = request.query_params.get("team", "").strip()
        baseline_id = request.query_params.get("baseline", "").strip()
        if not team_id or not baseline_id:
            return JSONResponse(
                {"error": "Query parameters 'team' and 'baseline' are required."},
                status_code=400,
            )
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

        label_mapping, shown_a, shown_b = build_anonymized_pair(
            read_final_answer(team_events),
            read_final_answer(base_events),
            seed=seed,
        )
        responses = {"A": shown_a, "B": shown_b}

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

    app = Starlette(routes=routes)
    if bearer_token is not None:
        app.add_middleware(_ObservatoryBearerAuthMiddleware, bearer_token=bearer_token)
    return app


__all__ = ["STATIC_DIR", "RunCanceller", "RunLauncher", "create_observatory_app"]
