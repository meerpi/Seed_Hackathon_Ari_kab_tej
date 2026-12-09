"""MCPServer (mcp 2.x) server with stdio + Streamable HTTP, 4-layer BYOK, async tasks, and resources.

Owned by Lane 3 (Tejas). Exposes all 9 Chain of Command MCP tools and all 6 `chain://`
resources across MCP protocol versions (`2025-03-26`, `2025-11-25`, `2026-07-28`) with
zero reliance on deprecated `SEP-2577` callbacks and zero host `sympy`/`z3` imports.
"""

from __future__ import annotations

import asyncio
import contextvars
import hmac
import importlib
import json
import os
import re
import uuid
import warnings
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from chain_of_command.agents.baseline import SingleAgentBaseline
from chain_of_command.config import RuntimeConfig, detect_profile, resolve_config
from chain_of_command.contracts import (
    BaselineRunnerProtocol,
    OrchestratorProtocol,
    RunStoreProtocol,
)
from chain_of_command.eval.metrics import (
    SymmetricComparator,
    extract_run_artifacts,
)
from chain_of_command.graph.models import (
    GraphSnapshot,
    RunResult,
    RunState,
    RunStatus,
)
from chain_of_command.llm.client import LLMClient, validate_endpoint_credentials
from chain_of_command.observatory._shared import (
    ensure_run_persisted,
    read_store_events,
    scrub_blind_output,
)
from chain_of_command.tools.workspace import WorkspaceTools, resolve_jailed_workspace_path

_HTTP_BYOK_HEADERS: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "coc_http_byok_headers",
    default=None,
)
_HTTP_REQUEST_MODE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "coc_http_request_mode",
    default=None,
)

_BYOK_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "x-llm-provider",
        "x-llm-model",
        "x-llm-api-key",
        "x-llm-base-url",
        "x-llm-profile",
        "x-coc-web-search",
        "x-coc-workspace-root",
    }
)

OrchestratorFactory = Callable[[RuntimeConfig, RunStoreProtocol], OrchestratorProtocol]
BaselineFactory = Callable[[RuntimeConfig, RunStoreProtocol], BaselineRunnerProtocol]


def resolve_default_orchestrator(
    config: RuntimeConfig,
    store: RunStoreProtocol,
) -> OrchestratorProtocol:
    """Resolve `RunOrchestrator` dynamically when Lane 1 Task 9 is present."""
    try:
        mod = importlib.import_module("chain_of_command.scheduler.orchestrator")
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("chain_of_command.scheduler.orchestrator"):
            raise RuntimeError(
                "RunOrchestrator (chain_of_command.scheduler.orchestrator) is not present on this "
                "branch yet. Merge Lane 1 Task 9 or supply an explicit orchestrator_factory."
            ) from exc
        raise
    cls = getattr(mod, "RunOrchestrator", None)
    if cls is None:
        raise RuntimeError(
            "chain_of_command.scheduler.orchestrator does not define RunOrchestrator."
        )
    instance = cls(config, store)
    if not isinstance(instance, OrchestratorProtocol):
        raise TypeError("RunOrchestrator does not satisfy OrchestratorProtocol.")
    return instance


def resolve_default_baseline(
    config: RuntimeConfig,
    store: RunStoreProtocol,
) -> BaselineRunnerProtocol:
    """Create the default unhandicapped `SingleAgentBaseline`."""
    return SingleAgentBaseline(config, store)


class _BYOKHeaderMiddleware:
    """ASGI middleware extracting `X-LLM-*` / `X-COC-*` headers and optional Bearer auth."""

    def __init__(
        self,
        app: ASGIApp,
        bearer_token: str | None = None,
        *,
        http_mode: str = "stateless",
    ) -> None:
        self.app = app
        self._bearer_token = bearer_token
        self._http_mode = http_mode

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        extracted: dict[str, str] = {}
        auth_header: str = ""
        for raw_key, raw_val in scope.get("headers", ()):
            key = raw_key.decode("latin-1").strip().lower()
            val = raw_val.decode("latin-1").strip()
            if key == "authorization":
                auth_header = val
            elif key in _BYOK_HEADER_KEYS and val:
                extracted[key] = val

        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "GET").upper()
        if self._bearer_token is not None and not (
            method in {"GET", "HEAD"} and path in {"/health", "/healthz"}
        ):
            expected = f"Bearer {self._bearer_token}"
            if not auth_header or not hmac.compare_digest(auth_header, expected):
                resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
                await resp(scope, receive, send)
                return

        token = _HTTP_BYOK_HEADERS.set(extracted or None)
        mode_token = _HTTP_REQUEST_MODE.set(self._http_mode)
        try:
            await self.app(scope, receive, send)
        finally:
            _HTTP_REQUEST_MODE.reset(mode_token)
            _HTTP_BYOK_HEADERS.reset(token)


def _env_positive_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


@dataclass
class ServerRuntimeState:
    """Mutable per-server runtime state for BYOK overrides and bounded async task tracking."""

    base_config: RuntimeConfig
    store: RunStoreProtocol
    orchestrator_factory: OrchestratorFactory = resolve_default_orchestrator
    baseline_factory: BaselineFactory = resolve_default_baseline
    env: Mapping[str, str] | None = None
    stored_overrides: dict[str, Any] = field(default_factory=dict)
    tasks: dict[str, asyncio.Task[RunResult]] = field(default_factory=dict)
    results: dict[str, RunResult] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    max_cached_results: int = 32
    max_concurrent_runs: int = field(
        default_factory=lambda: _env_positive_int("COC_MAX_CONCURRENT_RUNS", 12)
    )
    max_queued_runs: int = field(
        default_factory=lambda: _env_positive_int("COC_MAX_QUEUED_RUNS", 64)
    )
    run_semaphore: asyncio.Semaphore | None = field(default=None, repr=False)
    active_sync_runs: int = 0

    def record_result(self, run_id: str, result: RunResult) -> None:
        self.results.pop(run_id, None)
        self.results[run_id] = result
        while len(self.results) > max(1, self.max_cached_results):
            self.results.pop(next(iter(self.results)))

    def record_error(self, run_id: str, error: str) -> None:
        self.errors.pop(run_id, None)
        self.errors[run_id] = error
        while len(self.errors) > max(1, self.max_cached_results):
            self.errors.pop(next(iter(self.errors)))

    def validate_workspace_path(
        self,
        workspace_path: str | None,
        resolved_cfg: RuntimeConfig,
    ) -> Path | None:
        """Enforce server `workspace_root` jail on caller-supplied `workspace_path`."""
        ws_str = str(workspace_path or "").strip()
        if (
            _HTTP_REQUEST_MODE.get() is not None
            and self.base_config.workspace_root is None
            and ws_str
        ):
            raise PermissionError(
                "Workspace file access is disabled over HTTP MCP unless --workspace-root is configured on the server."
            )
        effective_ws: str | None = ws_str or None
        if effective_ws and self.base_config.workspace_root is not None:
            cand = Path(effective_ws)
            if not cand.is_absolute():
                effective_ws = str(self.base_config.workspace_root / cand)
        return resolve_jailed_workspace_path(
            effective_ws,
            self.base_config.workspace_root,
            resolved_cfg.workspace_root,
        )

    def __post_init__(self) -> None:
        if self.run_semaphore is None:
            self.run_semaphore = asyncio.Semaphore(max(1, self.max_concurrent_runs))
        if not self.stored_overrides:
            detected_base_profile = detect_profile(
                self.base_config.endpoint.base_url,
                self.base_config.endpoint.model,
                provider=self.base_config.endpoint.provider,
            )
            self.stored_overrides = {
                "provider": self.base_config.endpoint.provider,
                "model": self.base_config.endpoint.model,
                "api_key": self.base_config.endpoint.api_key,
                "base_url": self.base_config.endpoint.base_url,
                "profile": (
                    self.base_config.profile.name
                    if self.base_config.profile.name != detected_base_profile
                    else None
                ),
                "enable_web_search": self.base_config.enable_web_search,
                "web_search_provider": self.base_config.web_search_provider,
                "workspace_root": (
                    str(self.base_config.workspace_root)
                    if self.base_config.workspace_root is not None
                    else None
                ),
                "data_dir": str(self.base_config.data_dir),
            }

    def resolve_request_config(
        self,
        *,
        ctx: Context[Any, Any] | None = None,
        tool_args: Mapping[str, Any] | None = None,
    ) -> RuntimeConfig:
        request_meta: dict[str, Any] = {}
        http_headers = _HTTP_BYOK_HEADERS.get()
        if http_headers:
            request_meta.update(http_headers)

        if ctx is not None and getattr(ctx, "_request_context", None) is not None:
            ctx_headers = ctx.headers
            if ctx_headers:
                for raw_k, raw_v in ctx_headers.items():
                    lowered = str(raw_k).strip().lower()
                    if lowered in _BYOK_HEADER_KEYS and raw_v:
                        request_meta[lowered] = str(raw_v).strip()

            raw_meta = ctx.request_context.meta
            if raw_meta is not None:
                for k, v in dict(raw_meta).items():
                    if v is not None:
                        request_meta[str(k)] = v

        resolved = resolve_config(
            env=self.env,
            stored=self.stored_overrides,
            tool_args=tool_args,
            request_meta=request_meta or None,
        )
        if (
            _HTTP_REQUEST_MODE.get() is not None
            and self.base_config.workspace_root is None
            and resolved.workspace_root is not None
        ):
            raise PermissionError(
                "Workspace file access is disabled over HTTP MCP unless --workspace-root is configured on the server."
            )
        # Preserve server-level workspace_root boundary whenever base_config set one.
        if self.base_config.workspace_root is not None and resolved.workspace_root is not None:
            server_root = self.base_config.workspace_root.resolve()
            req_root = resolved.workspace_root.resolve()
            if not req_root.is_relative_to(server_root):
                raise PermissionError(
                    f"Requested workspace_path '{req_root}' escapes server workspace_root '{server_root}'."
                )
        elif self.base_config.workspace_root is not None:
            resolved = resolved.model_copy(
                update={"workspace_root": self.base_config.workspace_root}
            )
        return resolved

    async def shutdown(self) -> None:
        """Cancel and await any active background tasks cleanly on server shutdown."""
        pending = [t for t in self.tasks.values() if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


def _format_run_result_output(result: RunResult, *, blind_output: bool) -> str:
    if blind_output:
        return scrub_blind_output(result.final_answer)
    return json.dumps(
        {
            "run_id": result.run_id,
            "state": result.status.state.value,
            "profile": result.status.profile,
            "model": result.status.model,
            "final_answer": result.final_answer,
            "applied_patches": result.applied_patches,
            "degraded_mode": result.degraded_mode,
            "snapshot_version": result.snapshot.version,
        },
        indent=2,
    )


def create_mcp_server(
    base_config: RuntimeConfig,
    store: RunStoreProtocol,
    *,
    orchestrator_factory: OrchestratorFactory | None = None,
    baseline_factory: BaselineFactory | None = None,
    env: Mapping[str, str] | None = None,
    run_semaphore: asyncio.Semaphore | None = None,
) -> tuple[MCPServer[ServerRuntimeState], ServerRuntimeState]:
    """Create the configured `MCPServer` exposing 9 tools and 6 `chain://` resources."""
    state = ServerRuntimeState(
        base_config=base_config,
        store=store,
        orchestrator_factory=orchestrator_factory or resolve_default_orchestrator,
        baseline_factory=baseline_factory or resolve_default_baseline,
        env=env,
        run_semaphore=run_semaphore,
    )

    @asynccontextmanager
    async def _lifespan(
        _server: MCPServer[ServerRuntimeState],
    ) -> AsyncIterator[ServerRuntimeState]:
        try:
            yield state
        finally:
            await state.shutdown()

    mcp = MCPServer(
        name="chain-of-command",
        title="Chain of Command (CoC)",
        description=(
            "Offline-first, model-agnostic multi-agent runtime with SCADG shared state, "
            "deterministic + context-blind verification loops, and symmetric A/B comparison."
        ),
        version="0.1.0",
        lifespan=_lifespan,
    )
    comparator = SymmetricComparator()

    async def _execute_team_run(
        *,
        prompt: str,
        run_id: str | None,
        workspace_path: str | None,
        apply_patches: bool,
        profile: str | None,
        enable_web_search: bool | None,
        model_override: str | None,
        provider: str | None,
        base_url: str | None,
        blind_output: bool,
        ctx: Context[Any, Any] | None,
    ) -> RunResult:
        tool_args: dict[str, Any] = {
            "provider": provider,
            "model": model_override,
            "base_url": base_url,
            "profile": profile,
            "enable_web_search": enable_web_search,
        }
        try:
            cfg = state.resolve_request_config(ctx=ctx, tool_args=tool_args)
            if state.orchestrator_factory is resolve_default_orchestrator:
                validate_endpoint_credentials(cfg.endpoint)
        except Exception as exc:
            raise ToolError(f"Configuration error: {exc}") from exc

        try:
            ws_arg = state.validate_workspace_path(workspace_path, cfg)
        except PermissionError as exc:
            raise ToolError(f"PermissionError: {exc}") from exc

        async def _progress_cb(progress: float, phase: str) -> None:
            if ctx is not None and getattr(ctx, "_request_context", None) is not None:
                try:
                    await ctx.report_progress(progress=float(progress), total=1.0, message=phase)
                except Exception:
                    pass

        active_count = sum(1 for t in state.tasks.values() if not t.done()) + state.active_sync_runs
        if active_count >= state.max_queued_runs:
            raise ToolError(
                f"Server overloaded: {active_count} runs queued/active (max {state.max_queued_runs})."
            )

        assert state.run_semaphore is not None
        state.active_sync_runs += 1
        try:
            async with state.run_semaphore:
                orchestrator = state.orchestrator_factory(cfg, store)
                result = await orchestrator.run(
                    prompt,
                    run_id=run_id,
                    workspace_path=ws_arg,
                    apply_patches=apply_patches,
                    blind_output=blind_output,
                    progress_cb=_progress_cb,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            state.active_sync_runs = max(0, state.active_sync_runs - 1)

        ensure_run_persisted(
            store,
            result.run_id,
            result.status,
            prompt,
            result.final_answer,
            run_type="team",
            applied_patches=result.applied_patches,
            snapshot=result.snapshot,
            extra_payload={"degraded_mode": result.degraded_mode},
        )
        state.record_result(result.run_id, result)
        return result

    @mcp.tool(
        name="solve_task",
        description=(
            "Execute the full multi-agent Chain of Command pipeline on `prompt`, streaming "
            "progress notifications and returning pure single-voice prose when `blind_output=true`."
        ),
    )
    async def solve_task(
        prompt: str,
        workspace_path: str | None = None,
        apply_patches: bool = True,
        profile: str | None = None,
        enable_web_search: bool | None = None,
        model_override: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        blind_output: bool = True,
        ctx: Context[Any, Any] | None = None,
    ) -> str:
        result = await _execute_team_run(
            prompt=prompt,
            run_id=None,
            workspace_path=workspace_path,
            apply_patches=apply_patches,
            profile=profile,
            enable_web_search=enable_web_search,
            model_override=model_override,
            provider=provider,
            base_url=base_url,
            blind_output=blind_output,
            ctx=ctx,
        )
        return _format_run_result_output(result, blind_output=blind_output)

    @mcp.tool(
        name="start_task",
        description="Start a multi-agent Chain of Command run asynchronously and return its `run_id` immediately.",
    )
    async def start_task(
        prompt: str,
        workspace_path: str | None = None,
        apply_patches: bool = True,
        profile: str | None = None,
        enable_web_search: bool | None = None,
        model_override: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        blind_output: bool = True,
        ctx: Context[Any, Any] | None = None,
    ) -> dict[str, Any]:
        tool_args: dict[str, Any] = {
            "provider": provider,
            "model": model_override,
            "base_url": base_url,
            "profile": profile,
            "enable_web_search": enable_web_search,
        }
        try:
            cfg = state.resolve_request_config(ctx=ctx, tool_args=tool_args)
            if state.orchestrator_factory is resolve_default_orchestrator:
                validate_endpoint_credentials(cfg.endpoint)
            ws_validated = state.validate_workspace_path(workspace_path, cfg)
        except PermissionError as exc:
            raise ToolError(f"PermissionError: {exc}") from exc
        except Exception as exc:
            raise ToolError(f"Configuration error: {exc}") from exc

        active_count = sum(1 for t in state.tasks.values() if not t.done()) + state.active_sync_runs
        if active_count >= state.max_queued_runs:
            raise ToolError(
                f"Server overloaded: {active_count} runs queued/active (max {state.max_queued_runs})."
            )

        rid = f"run_{uuid.uuid4().hex[:12]}"
        pending_status = RunStatus(
            run_id=rid,
            run_type="team",
            state=RunState.PENDING,
            profile=cfg.profile.name,
            model=cfg.endpoint.model,
            progress=0.0,
            phase="queued",
        )
        store.create_run(pending_status, prompt)
        store.append_event(rid, "run_queued", {"prompt": prompt, "model": cfg.endpoint.model})

        async def _runner() -> RunResult:
            try:
                assert state.run_semaphore is not None
                async with state.run_semaphore:
                    orchestrator = state.orchestrator_factory(cfg, store)
                    res = await orchestrator.run(
                        prompt,
                        run_id=rid,
                        workspace_path=ws_validated,
                        apply_patches=apply_patches,
                        blind_output=blind_output,
                        progress_cb=None,
                    )
                ensure_run_persisted(
                    store,
                    res.run_id,
                    res.status,
                    prompt,
                    res.final_answer,
                    run_type="team",
                    applied_patches=res.applied_patches,
                    snapshot=res.snapshot,
                    extra_payload={"degraded_mode": res.degraded_mode},
                )
                state.record_result(rid, res)
                return res
            except asyncio.CancelledError:
                cur = store.get_run_status(rid) or pending_status
                store.update_run_status(
                    cur.model_copy(
                        update={
                            "state": RunState.CANCELLED,
                            "phase": "cancelled",
                            "finished_at": datetime.now(UTC),
                            "error": "Run cancelled",
                        }
                    )
                )
                store.append_event(rid, "run_cancelled", {"run_id": rid})
                raise
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                state.record_error(rid, err_msg)
                cur = store.get_run_status(rid) or pending_status
                store.update_run_status(
                    cur.model_copy(
                        update={
                            "state": RunState.FAILED,
                            "phase": "failed",
                            "finished_at": datetime.now(UTC),
                            "error": err_msg,
                        }
                    )
                )
                store.append_event(rid, "run_failed", {"error": err_msg})
                raise

        task = asyncio.create_task(_runner(), name=f"coc-{rid}")
        state.tasks[rid] = task

        def _on_task_done(done_task: asyncio.Task[RunResult], run_key: str = rid) -> None:
            state.tasks.pop(run_key, None)
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_on_task_done)
        return {
            "run_id": rid,
            "state": RunState.PENDING.value,
            "profile": cfg.profile.name,
            "model": cfg.endpoint.model,
        }

    @mcp.tool(
        name="get_task_status",
        description="Inspect current lifecycle state, progress, phase, and token telemetry for `run_id`.",
    )
    async def get_task_status(run_id: str) -> dict[str, Any]:
        status = store.get_run_status(run_id)
        if status is None:
            raise ToolError(f"Unknown run_id: '{run_id}'")
        return status.model_dump(mode="json")

    @mcp.tool(
        name="get_task_result",
        description="Wait for (if still active) and retrieve the final answer for `run_id`.",
    )
    async def get_task_result(run_id: str, blind_output: bool = True) -> str:
        task = state.tasks.get(run_id)
        if task is not None and not task.done():
            try:
                res = await task
                return _format_run_result_output(res, blind_output=blind_output)
            except asyncio.CancelledError as exc:
                raise ToolError(f"Run '{run_id}' was cancelled.") from exc
            except Exception as exc:
                raise ToolError(f"Run '{run_id}' failed: {exc}") from exc

        if run_id in state.results:
            return _format_run_result_output(state.results[run_id], blind_output=blind_output)

        status = store.get_run_status(run_id)
        if status is None:
            raise ToolError(f"Unknown run_id: '{run_id}'")
        if status.state == RunState.CANCELLED:
            raise ToolError(f"Run '{run_id}' was cancelled.")
        if status.state == RunState.FAILED:
            raise ToolError(
                f"Run '{run_id}' failed: {status.error or state.errors.get(run_id, '')}"
            )
        if status.state != RunState.COMPLETED:
            raise ToolError(
                f"Run '{run_id}' is still {status.state.value} and has not completed yet."
            )

        _prompt, final_answer, _ev, _meta = extract_run_artifacts(run_id, store)
        if blind_output:
            return scrub_blind_output(final_answer)
        snap = store.load_graph_snapshot(run_id) or GraphSnapshot(run_id=run_id)
        events = read_store_events(store, run_id)
        applied_patches: list[str] = [p.relative_path for p in snap.patches if p.applied]
        degraded_mode = False
        for evt in events:
            payload = evt.get("payload")
            if isinstance(payload, dict) and evt.get("type") == "run_completed":
                if isinstance(payload.get("applied_patches"), list) and not applied_patches:
                    applied_patches = [str(p) for p in payload["applied_patches"]]
                if isinstance(payload.get("degraded_mode"), bool):
                    degraded_mode = payload["degraded_mode"]
        return json.dumps(
            {
                "run_id": run_id,
                "state": status.state.value,
                "profile": status.profile,
                "model": status.model,
                "final_answer": final_answer,
                "applied_patches": applied_patches,
                "degraded_mode": degraded_mode,
                "snapshot_version": snap.version,
            },
            indent=2,
        )

    @mcp.tool(
        name="cancel_task",
        description="Cancel an in-flight asynchronous task cleanly and persist CANCELLED status.",
    )
    async def cancel_task(run_id: str) -> dict[str, Any]:
        task = state.tasks.get(run_id)
        status = store.get_run_status(run_id)
        if task is None and status is None:
            raise ToolError(f"Unknown run_id: '{run_id}'")

        cancelled_live = False
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            cancelled_live = task.cancelled()

        latest = store.get_run_status(run_id)
        terminal = {RunState.COMPLETED, RunState.FAILED, RunState.CANCELLED}
        if latest is not None and latest.state not in terminal:
            updated = latest.model_copy(
                update={
                    "state": RunState.CANCELLED,
                    "phase": "cancelled",
                    "finished_at": latest.finished_at or datetime.now(UTC),
                    "error": latest.error or "Run cancelled by client",
                }
            )
            store.update_run_status(updated)
            store.append_event(run_id, "run_cancelled", {"run_id": run_id})
            return {"run_id": run_id, "cancelled": True, "state": RunState.CANCELLED.value}

        return {
            "run_id": run_id,
            "cancelled": cancelled_live,
            "state": latest.state.value if latest is not None else RunState.CANCELLED.value,
        }

    @mcp.tool(
        name="rollback_patches",
        description="Atomically restore pre-edit workspace backups for `run_id` from RunStore.",
    )
    async def rollback_patches(run_id: str) -> dict[str, Any]:
        if store.get_run_status(run_id) is None and not store.load_patch_backups(run_id):
            raise ToolError(f"Unknown run_id: '{run_id}'")
        try:
            if base_config.workspace_root is not None:
                server_root = base_config.workspace_root.resolve()
                target_jail = server_root
                for evt in reversed(read_store_events(store, run_id)):
                    if evt.get("type") == "patches_applied":
                        payload = evt.get("payload")
                        if isinstance(payload, dict) and payload.get("jail_root"):
                            recorded = Path(str(payload["jail_root"])).resolve()
                            if not recorded.is_relative_to(server_root):
                                raise PermissionError(
                                    f"Recorded jail_root '{recorded}' escapes server workspace_root '{server_root}'."
                                )
                            target_jail = recorded
                            break
                restored = await asyncio.to_thread(
                    WorkspaceTools.rollback_run_patches,
                    run_id,
                    store,
                    jail_root=target_jail,
                )
            else:
                restored = await asyncio.to_thread(
                    WorkspaceTools.rollback_run_patches,
                    run_id,
                    store,
                    jail_root=None,
                )
        except Exception as exc:
            raise ToolError(f"Patch rollback failed for '{run_id}': {exc}") from exc
        return {"run_id": run_id, "restored_paths": restored, "count": len(restored)}

    @mcp.tool(
        name="configure_model",
        description="Zero-restart runtime BYOK configuration (provider, model, api_key, base_url, profile).",
    )
    async def configure_model(
        provider: str,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        profile: str | None = None,
        enable_web_search: bool | None = None,
    ) -> dict[str, Any]:
        if _HTTP_REQUEST_MODE.get() is not None:
            raise ToolError(
                "configure_model is disabled over shared HTTP MCP to prevent cross-tenant API key leaks. "
                "Pass per-request X-LLM-* HTTP headers instead."
            )
        new_stored: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "profile": profile,
            "enable_web_search": (
                enable_web_search
                if enable_web_search is not None
                else state.stored_overrides.get("enable_web_search", False)
            ),
            "web_search_provider": state.stored_overrides.get("web_search_provider", "duckduckgo"),
            "workspace_root": state.stored_overrides.get("workspace_root"),
            "data_dir": state.stored_overrides.get("data_dir", ".coc"),
        }
        try:
            resolved = resolve_config(env=state.env, stored=new_stored)
        except Exception as exc:
            raise ToolError(f"Invalid model configuration: {exc}") from exc

        state.stored_overrides = new_stored
        return {
            "provider": resolved.endpoint.provider,
            "model": resolved.endpoint.model,
            "base_url": resolved.endpoint.base_url,
            "profile": resolved.profile.name,
            "enable_web_search": resolved.enable_web_search,
            "api_key_configured": bool(resolved.endpoint.api_key),
        }

    @mcp.tool(
        name="run_baseline",
        description="Run the fair, unhandicapped single-agent baseline using identical model & tools.",
    )
    async def run_baseline(
        prompt: str,
        workspace_path: str | None = None,
        apply_patches: bool = True,
        enable_web_search: bool | None = None,
        model_override: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        ctx: Context[Any, Any] | None = None,
    ) -> dict[str, Any]:
        tool_args: dict[str, Any] = {
            "provider": provider,
            "model": model_override,
            "base_url": base_url,
            "enable_web_search": enable_web_search,
        }
        try:
            cfg = state.resolve_request_config(ctx=ctx, tool_args=tool_args)
            if state.baseline_factory is resolve_default_baseline:
                validate_endpoint_credentials(cfg.endpoint)
            ws_arg = state.validate_workspace_path(workspace_path, cfg)
            active_count = (
                sum(1 for t in state.tasks.values() if not t.done()) + state.active_sync_runs
            )
            if active_count >= state.max_queued_runs:
                raise ToolError(
                    f"Server overloaded: {active_count} runs queued/active (max {state.max_queued_runs})."
                )
            assert state.run_semaphore is not None
            state.active_sync_runs += 1
            try:
                async with state.run_semaphore:
                    runner = state.baseline_factory(cfg, store)
                    res = await runner.run(
                        prompt,
                        workspace_path=ws_arg,
                        apply_patches=apply_patches,
                    )
            finally:
                state.active_sync_runs = max(0, state.active_sync_runs - 1)
        except PermissionError as exc:
            raise ToolError(f"PermissionError: {exc}") from exc
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

        return {
            "run_id": res.run_id,
            "state": res.status.state.value,
            "model": res.status.model,
            "profile": res.status.profile,
            "final_answer": res.final_answer,
            "evidence_count": len(res.evidence),
            "applied_patches": res.applied_patches,
        }

    @mcp.tool(
        name="compare_runs",
        description="Run symmetric post-hoc prose auditing (and optional blind A/B judge) on Team vs Baseline.",
    )
    async def compare_runs(
        team_run_id: str,
        baseline_run_id: str,
        judge_model: str | None = None,
        judge_provider: str | None = None,
        judge_base_url: str | None = None,
        seed: int = 42,
        ctx: Context[Any, Any] | None = None,
    ) -> dict[str, Any]:
        if judge_model and not judge_provider:
            raise ToolError(
                "judge_provider is required when judge_model is specified to prevent provider mismatch."
            )
        try:
            if judge_model:
                judge_meta: dict[str, Any] = {}
                raw_http = _HTTP_BYOK_HEADERS.get()
                if raw_http:
                    judge_meta.update(raw_http)
                if ctx is not None and getattr(ctx, "_request_context", None) is not None:
                    ctx_headers = ctx.headers
                    if ctx_headers:
                        for raw_k, raw_v in ctx_headers.items():
                            lowered = str(raw_k).strip().lower()
                            if lowered in _BYOK_HEADER_KEYS and raw_v:
                                judge_meta[lowered] = str(raw_v).strip()
                    raw_meta = ctx.request_context.meta
                    if raw_meta is not None:
                        for k, v in dict(raw_meta).items():
                            if v is not None:
                                judge_meta[str(k)] = v

                # Do not let worker X-LLM-* headers clobber explicit judge_* parameters.
                hdr_prov = (
                    str(judge_meta.get("x-llm-provider") or judge_meta.get("provider") or "")
                    .strip()
                    .lower()
                )
                if judge_provider and hdr_prov and hdr_prov != judge_provider.strip().lower():
                    judge_meta.pop("x-llm-api-key", None)
                    judge_meta.pop("api_key", None)
                for worker_key in (
                    "x-llm-provider",
                    "provider",
                    "x-llm-model",
                    "model",
                    "model_override",
                    "x-llm-base-url",
                    "base_url",
                    "x-llm-profile",
                    "profile",
                ):
                    judge_meta.pop(worker_key, None)

                cfg = resolve_config(
                    env=state.env,
                    stored=state.stored_overrides,
                    tool_args={
                        "model": judge_model,
                        "provider": judge_provider,
                        "base_url": judge_base_url,
                    },
                    request_meta=judge_meta or None,
                )
                validate_endpoint_credentials(cfg.endpoint)
                async with LLMClient(cfg.endpoint) as judge_llm:
                    report = await comparator.compare_and_judge_runs(
                        team_run_id,
                        baseline_run_id,
                        store,
                        judge_llm=judge_llm,
                        seed=seed,
                    )
            else:
                report = await comparator.compare_and_judge_runs(
                    team_run_id,
                    baseline_run_id,
                    store,
                    judge_llm=None,
                    seed=seed,
                )
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        return report.model_dump(mode="json")

    @mcp.resource(
        "chain://runs",
        name="runs_index",
        description="List recorded Chain of Command team and baseline runs.",
        mime_type="application/json",
    )
    def resource_runs() -> str:
        runs = [r.model_dump(mode="json") for r in store.list_runs(limit=100)]
        return json.dumps({"runs": runs}, indent=2)

    @mcp.resource(
        "chain://runs/{run_id}/summary",
        name="run_summary",
        description="Structured status, prompt, counts, and final answer summary for `run_id`.",
        mime_type="application/json",
    )
    def resource_run_summary(run_id: str) -> str:
        status = store.get_run_status(run_id)
        if status is None:
            raise ResourceNotFoundError(f"Run '{run_id}' not found.")
        prompt, final_answer, _ev, _meta = extract_run_artifacts(run_id, store)
        snap = store.load_graph_snapshot(run_id)
        return json.dumps(
            {
                "status": status.model_dump(mode="json"),
                "prompt": prompt,
                "final_answer": final_answer,
                "counts": {
                    "prompt_facts": len(snap.prompt_facts) if snap else 0,
                    "evidence": len(snap.evidence) if snap else 0,
                    "figures": len(snap.figures) if snap else 0,
                    "assumptions": len(snap.assumptions) if snap else 0,
                    "claims": len(snap.claims) if snap else 0,
                    "decisions": len(snap.decisions) if snap else 0,
                    "constraints": len(snap.constraints) if snap else 0,
                    "rejections": len(snap.rejections) if snap else 0,
                    "messages": len(store.list_messages(run_id)),
                },
            },
            indent=2,
        )

    @mcp.resource(
        "chain://runs/{run_id}/graph",
        name="run_graph",
        description="Full SCADG GraphSnapshot JSON for `run_id`.",
        mime_type="application/json",
    )
    def resource_run_graph(run_id: str) -> str:
        status = store.get_run_status(run_id)
        snap = store.load_graph_snapshot(run_id)
        if status is None and snap is None:
            raise ResourceNotFoundError(f"Run '{run_id}' not found.")
        resolved = snap or GraphSnapshot(run_id=run_id)
        return resolved.model_dump_json(indent=2)

    @mcp.resource(
        "chain://runs/{run_id}/messages",
        name="run_messages",
        description="Chronological P2P actor mailbox envelopes for `run_id`.",
        mime_type="application/json",
    )
    def resource_run_messages(run_id: str) -> str:
        if store.get_run_status(run_id) is None:
            raise ResourceNotFoundError(f"Run '{run_id}' not found.")
        msgs = [m.model_dump(mode="json") for m in store.list_messages(run_id)]
        return json.dumps({"run_id": run_id, "messages": msgs}, indent=2)

    @mcp.resource(
        "chain://runs/{run_id}/audit",
        name="run_audit",
        description="Stage 3A/3B rejection tickets, rework events, and audit telemetry for `run_id`.",
        mime_type="application/json",
    )
    def resource_run_audit(run_id: str) -> str:
        if store.get_run_status(run_id) is None:
            raise ResourceNotFoundError(f"Run '{run_id}' not found.")
        snap = store.load_graph_snapshot(run_id)
        events = read_store_events(store, run_id)
        audit_events = [
            e
            for e in events
            if any(
                k in str(e.get("type", "")).lower()
                for k in ("audit", "reject", "rework", "backoff", "atms", "gate", "conflict")
            )
        ]
        return json.dumps(
            {
                "run_id": run_id,
                "rejections": [
                    r.model_dump(mode="json") for r in (snap.rejections if snap else [])
                ],
                "audit_events": audit_events,
            },
            indent=2,
        )

    @mcp.resource(
        "chain://runs/{run_id}/patches",
        name="run_patches",
        description="Staged/applied workspace patches and pre-edit backups for `run_id`.",
        mime_type="application/json",
    )
    def resource_run_patches(run_id: str) -> str:
        if store.get_run_status(run_id) is None:
            raise ResourceNotFoundError(f"Run '{run_id}' not found.")
        snap = store.load_graph_snapshot(run_id)
        backups = store.load_patch_backups(run_id)
        return json.dumps(
            {
                "run_id": run_id,
                "patches": [p.model_dump(mode="json") for p in (snap.patches if snap else [])],
                "backups": [b.model_dump(mode="json") for b in backups],
            },
            indent=2,
        )

    return mcp, state


def _derive_allowed_origins(
    allowed_hosts: Sequence[str] | None,
    explicit_origins: Sequence[str] | None = None,
) -> list[str]:
    origins: list[str] = []

    def _add(origin: str) -> None:
        cleaned = origin.strip().rstrip("/")
        if cleaned and cleaned not in origins:
            origins.append(cleaned)

    for raw in explicit_origins or ():
        _add(str(raw))
    env_origins = (os.environ.get("COC_ALLOWED_ORIGINS") or "").strip()
    if env_origins:
        for item in env_origins.split(","):
            _add(item)
    for host_pat in allowed_hosts or ():
        cleaned = str(host_pat).strip()
        if not cleaned:
            continue
        base = cleaned[:-2] if cleaned.endswith(":*") else cleaned
        _add(f"https://{base}")
        _add(f"http://{base}")
        if (
            cleaned.endswith(":*")
            or ":" not in base
            or (base.startswith("[") and base.endswith("]"))
        ):
            _add(f"https://{base}:*")
            _add(f"http://{base}:*")
    return origins


def _cors_config_for_origins(origins: Sequence[str]) -> tuple[list[str], str | None]:
    if not origins or "*" in origins:
        return ["*"], None
    exact: list[str] = []
    regex_parts: list[str] = []
    for origin in origins:
        if origin.endswith(":*"):
            prefix = re.escape(origin[:-2])
            regex_parts.append(f"{prefix}(?::\\d+)?")
        else:
            exact.append(origin)
    regex = f"^(?:{'|'.join(regex_parts)})$" if regex_parts else None
    return exact, regex


def create_streamable_http_app(
    mcp: MCPServer[Any],
    *,
    host: str = "127.0.0.1",
    stateless_http: bool = True,
    streamable_http_path: str = "/mcp",
    transport_security: TransportSecuritySettings | None = None,
    allowed_hosts: Sequence[str] | None = None,
    allowed_origins: Sequence[str] | None = None,
    bearer_token: str | None = None,
) -> Starlette:
    """Build Streamable HTTP Starlette app wrapped in ASGI BYOK header middleware."""
    effective_security = transport_security
    derived_origins = _derive_allowed_origins(allowed_hosts, allowed_origins)
    if effective_security is None and allowed_hosts:
        effective_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=list(allowed_hosts),
            allowed_origins=derived_origins,
        )
    if (
        host not in {"127.0.0.1", "localhost", "::1"}
        and effective_security is None
        and not bearer_token
    ):
        warnings.warn(
            f"Binding Streamable HTTP MCP server to non-loopback host '{host}' without "
            "allowed_hosts or bearer_token exposes /mcp without Host validation or auth.",
            RuntimeWarning,
            stacklevel=2,
        )

    starlette_app = mcp.streamable_http_app(
        streamable_http_path=streamable_http_path,
        stateless_http=stateless_http,
        host=host,
        transport_security=effective_security,
    )

    async def _health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    starlette_app.routes.insert(0, Route("/health", endpoint=_health, methods=["GET", "HEAD"]))
    starlette_app.routes.insert(1, Route("/healthz", endpoint=_health, methods=["GET", "HEAD"]))
    starlette_app.add_middleware(
        _BYOKHeaderMiddleware,
        bearer_token=bearer_token,
        http_mode="stateless" if stateless_http else "stateful",
    )
    cors_origins, cors_regex = _cors_config_for_origins(
        effective_security.allowed_origins
        if effective_security is not None and effective_security.allowed_origins
        else (
            derived_origins if allowed_origins or os.environ.get("COC_ALLOWED_ORIGINS") else ["*"]
        )
    )
    starlette_app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=cors_regex,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id", "Mcp-Protocol-Version"],
    )
    return starlette_app


__all__ = [
    "BaselineFactory",
    "OrchestratorFactory",
    "ServerRuntimeState",
    "create_mcp_server",
    "create_streamable_http_app",
    "resolve_default_baseline",
    "resolve_default_orchestrator",
]
