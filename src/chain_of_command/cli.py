"""Command-line interface (`coc`) for serving MCP, running tasks, launching UI, and evals.

Owned by Lane 3 (Tejas). Exposes `coc serve`, `coc run`, `coc ui`, and `coc eval`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import uvicorn
import uvicorn.config

from chain_of_command import __version__
from chain_of_command.agents.baseline import SingleAgentBaseline
from chain_of_command.config import RuntimeConfig, resolve_config
from chain_of_command.eval.metrics import SymmetricComparator
from chain_of_command.graph.models import RunState, RunStatus
from chain_of_command.graph.store import RunStore
from chain_of_command.llm.client import validate_endpoint_credentials
from chain_of_command.mcp_server.server import (
    create_mcp_server,
    create_streamable_http_app,
    resolve_default_orchestrator,
)
from chain_of_command.observatory._shared import ensure_run_persisted
from chain_of_command.observatory.app import create_observatory_app
from chain_of_command.tools.workspace import resolve_jailed_workspace_path

_ORIG_SINGLE_AGENT_BASELINE = SingleAgentBaseline
_ORIG_RESOLVE_DEFAULT_ORCHESTRATOR = resolve_default_orchestrator


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _merge_allowed_hosts(cli_hosts: Sequence[str] | None) -> list[str] | None:
    merged: list[str] = list(cli_hosts or ())
    env_raw = (os.environ.get("COC_ALLOWED_HOSTS") or "").strip()
    if env_raw:
        for item in env_raw.split(","):
            host = item.strip()
            if host and host not in merged:
                merged.append(host)
    return merged or None


def _add_runtime_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", default=None, help="LLM provider override")
    parser.add_argument("--model", default=None, help="LLM model override")
    parser.add_argument("--base-url", default=None, help="LLM endpoint base URL override")
    parser.add_argument("--profile", default=None, help="Execution profile (low_mem|slm|standard)")
    parser.add_argument(
        "--web-search",
        action="store_true",
        default=None,
        help="Opt-in web search/fetch tools (disabled by default)",
    )
    parser.add_argument("--workspace-root", default=None, help="Workspace security jail root")
    parser.add_argument("--data-dir", default=None, help="Persistent .coc data directory")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coc",
        description="Chain of Command multi-agent MCP server",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"chain-of-command {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start MCP server (stdio or Streamable HTTP)")
    p_serve.add_argument(
        "--transport",
        choices=("stdio", "http", "streamable-http"),
        default="stdio",
        help="MCP transport protocol",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    p_serve.add_argument(
        "--port",
        type=int,
        default=_env_int("PORT", 8000),
        help="Streamable HTTP port (defaults to $PORT or 8000)",
    )
    p_serve.add_argument(
        "--ui-host",
        default=os.environ.get("COC_UI_HOST") or "127.0.0.1",
        help="Optional Observatory UI bind host (default 127.0.0.1)",
    )
    p_serve.add_argument(
        "--ui-port",
        type=int,
        default=None,
        help="Optional Observatory UI port sharing the same RunStore",
    )
    p_serve.add_argument(
        "--stateless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable stateless Streamable HTTP compatibility (2026-07-28)",
    )
    p_serve.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        default=None,
        help="Explicit Host header allowlist for HTTP transport (repeatable)",
    )
    p_serve.add_argument(
        "--auth-token",
        default=None,
        help="Optional Bearer token protecting HTTP /mcp requests (or COC_HTTP_AUTH_TOKEN)",
    )
    _add_runtime_flags(p_serve)

    p_run = sub.add_parser("run", help="Run a single task directly from CLI")
    p_run.add_argument("prompt", help="Task prompt to execute")
    p_run.add_argument(
        "--baseline",
        action="store_true",
        help="Run the fair single-agent baseline instead of the multi-agent team",
    )
    p_run.add_argument(
        "--apply-patches",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply verified staged workspace edits to disk",
    )
    p_run.add_argument("--json", action="store_true", help="Emit structured JSON output")
    _add_runtime_flags(p_run)

    p_ui = sub.add_parser("ui", help="Start Observatory web UI")
    p_ui.add_argument("--host", default="127.0.0.1", help="UI bind host")
    p_ui.add_argument(
        "--port",
        type=int,
        default=_env_int("PORT", 8765),
        help="UI listen port (defaults to $PORT or 8765)",
    )
    p_ui.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        default=None,
        help="Explicit Host header allowlist for shared Observatory tunnels (repeatable)",
    )
    _add_runtime_flags(p_ui)

    p_eval = sub.add_parser("eval", help="Run fault-injection and 5-world benchmark suites")
    p_eval.add_argument(
        "--fault-injection",
        action="store_true",
        help="Run the 4-case deterministic adversarial fault-injection suite",
    )
    p_eval.add_argument(
        "--worlds",
        action="store_true",
        help="Run the 5-world blind benchmark suite",
    )
    p_eval.add_argument(
        "--world",
        action="append",
        dest="world_ids",
        default=None,
        help="Filter specific world_id(s) when running --worlds",
    )
    p_eval.add_argument("--goliath-model", default=None, help="Optional Goliath baseline model")
    p_eval.add_argument("--goliath-provider", default=None, help="Optional Goliath provider")
    p_eval.add_argument("--goliath-base-url", default=None, help="Optional Goliath base URL")
    p_eval.add_argument("--judge-model", default=None, help="Optional blind A/B judge model")
    p_eval.add_argument("--judge-provider", default=None, help="Optional blind judge provider")
    p_eval.add_argument("--judge-base-url", default=None, help="Optional blind judge base URL")
    p_eval.add_argument("--output-dir", default=None, help="Directory for JSON/Markdown scorecards")
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output")
    _add_runtime_flags(p_eval)

    return parser


def _clean_cli_env_val(raw: Any) -> str:
    text = str(raw or "").strip()
    if text.startswith("${") and text.endswith("}"):
        return ""
    return text


def _load_local_dotenv() -> None:
    """Load missing variables from local `.env` for non-test CLI runs."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    candidates: list[Path] = [Path.cwd() / ".env"]
    repo_env = Path(__file__).resolve().parents[2] / ".env"
    if repo_env not in candidates:
        candidates.append(repo_env)
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            text = env_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, sep, value = line.partition("=")
            if not sep:
                continue
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            if key and not _clean_cli_env_val(os.environ.get(key)):
                os.environ[key] = value
        return


def _parse_flag_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if not lowered:
            return default
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid boolean flag value: {value!r}")
    return bool(value)


def _infer_cli_env_provider(env_map: Mapping[str, str]) -> str:
    explicit = _clean_cli_env_val(env_map.get("COC_LLM_PROVIDER")).lower()
    if explicit:
        return explicit
    if _clean_cli_env_val(env_map.get("NVIDIA_API_KEY")) or _clean_cli_env_val(
        env_map.get("NIM_API_KEY")
    ):
        return "nvidia"
    if _clean_cli_env_val(env_map.get("ANTHROPIC_API_KEY")):
        return "anthropic"
    if _clean_cli_env_val(env_map.get("GEMINI_API_KEY")):
        return "gemini"
    if _clean_cli_env_val(env_map.get("OPENROUTER_API_KEY")):
        return "openrouter"
    if _clean_cli_env_val(env_map.get("OLLAMA_HOST")):
        return "ollama"
    return "openai"


def _resolve_cli_config(args: argparse.Namespace) -> RuntimeConfig:
    _load_local_dotenv()
    cli_env = dict(os.environ)
    cli_provider = str(getattr(args, "provider", None) or "").strip()
    cli_model = str(getattr(args, "model", None) or "").strip()
    cli_base_url = str(getattr(args, "base_url", None) or "").strip()
    if cli_provider:
        prev_env_prov = _infer_cli_env_provider(cli_env)
        if cli_provider.lower() != prev_env_prov:
            cli_env.pop("COC_LLM_BASE_URL", None)
            cli_env.pop("COC_LLM_MODEL", None)
        cli_env["COC_LLM_PROVIDER"] = cli_provider
    if cli_model:
        cli_env["COC_LLM_MODEL"] = cli_model
    if cli_base_url:
        cli_env["COC_LLM_BASE_URL"] = cli_base_url
    tool_args: dict[str, Any] = {
        "profile": getattr(args, "profile", None),
        "enable_web_search": getattr(args, "web_search", None),
        "workspace_root": getattr(args, "workspace_root", None),
        "data_dir": getattr(args, "data_dir", None),
    }
    return resolve_config(env=cli_env, tool_args=tool_args)


class _ObservatoryRunController:
    """Dependency-injected live launch & cancel controller wired by `cli.py` into Observatory."""

    def __init__(
        self,
        base_config: RuntimeConfig,
        store: RunStore,
        *,
        external_tasks: Mapping[str, asyncio.Task[Any]] | None = None,
        cancel_timeout_sec: float = 2.0,
        run_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._base_config = base_config
        self._store = store
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._external_tasks = external_tasks
        self._cancel_timeout_sec = cancel_timeout_sec
        self._max_concurrent_runs = _env_int("COC_MAX_CONCURRENT_RUNS", 12)
        self._max_queued_runs = _env_int("COC_MAX_QUEUED_RUNS", 64)
        self._run_semaphore = run_semaphore or asyncio.Semaphore(self._max_concurrent_runs)

    def runtime_defaults(self) -> dict[str, Any]:
        env_key_map: dict[str, tuple[str, ...]] = {
            "nvidia": ("NVIDIA_API_KEY", "NIM_API_KEY"),
            "openai": ("OPENAI_API_KEY",),
            "anthropic": ("ANTHROPIC_API_KEY",),
            "gemini": ("GEMINI_API_KEY",),
            "openrouter": ("OPENROUTER_API_KEY",),
        }
        configured = [
            prov
            for prov, env_names in env_key_map.items()
            if any(_clean_cli_env_val(os.environ.get(env_name)) for env_name in env_names)
            or (
                prov == self._base_config.endpoint.provider
                and bool(
                    (self._base_config.endpoint.api_key or "").strip()
                    or (self._base_config.endpoint.base_url or "").strip()
                )
            )
        ]
        if (
            self._base_config.endpoint.provider in {"ollama", "vllm", "sglang"}
            and self._base_config.endpoint.provider not in configured
        ):
            configured.append(self._base_config.endpoint.provider)
        has_creds = (
            self._base_config.endpoint.provider not in env_key_map
            or bool((self._base_config.endpoint.api_key or "").strip())
            or bool((self._base_config.endpoint.base_url or "").strip())
        )
        return {
            "provider": self._base_config.endpoint.provider,
            "model": self._base_config.endpoint.model,
            "profile": self._base_config.profile.name,
            "enable_web_search": self._base_config.enable_web_search,
            "workspace_root": (
                str(self._base_config.workspace_root)
                if self._base_config.workspace_root is not None
                else ""
            ),
            "has_credentials": has_creds,
            "configured_providers": configured,
        }

    def _validate_workspace_path(
        self,
        workspace_path: str | None,
        resolved_cfg: RuntimeConfig,
    ) -> Path | None:
        ws_str = str(workspace_path or "").strip()
        if self._base_config.workspace_root is None and ws_str:
            raise PermissionError(
                "Workspace file access is disabled unless --workspace-root is configured."
            )
        effective_ws: str | None = ws_str or None
        if effective_ws and self._base_config.workspace_root is not None:
            cand = Path(effective_ws)
            if not cand.is_absolute():
                effective_ws = str(self._base_config.workspace_root / cand)
        return resolve_jailed_workspace_path(
            effective_ws,
            self._base_config.workspace_root,
            resolved_cfg.workspace_root,
        )

    def _resolve_launch_config(self, payload: dict[str, Any]) -> RuntimeConfig:
        provider = (
            str(payload.get("provider") or "").strip().lower()
            or self._base_config.endpoint.provider
        )
        model_raw = str(payload.get("model") or "").strip()
        same_provider = provider == self._base_config.endpoint.provider.lower()
        same_model = not model_raw or model_raw == self._base_config.endpoint.model
        raw_profile = str(payload.get("profile") or "").strip()
        effective_profile: str | None = (
            raw_profile
            if raw_profile
            else (self._base_config.profile.name if same_provider and same_model else None)
        )
        tool_args: dict[str, Any] = {
            "provider": provider,
            "model": model_raw or (self._base_config.endpoint.model if same_provider else None),
            "base_url": self._base_config.endpoint.base_url if same_provider else None,
            "profile": effective_profile,
            "enable_web_search": _parse_flag_bool(payload.get("enable_web_search"), default=False),
            "workspace_root": (
                str(self._base_config.workspace_root)
                if self._base_config.workspace_root is not None
                else None
            ),
            "data_dir": str(self._base_config.data_dir),
        }
        byok_api_key = str(payload.get("byok_api_key") or "").strip()
        if byok_api_key:
            tool_args["api_key"] = byok_api_key
        elif same_provider and self._base_config.endpoint.api_key:
            tool_args["api_key"] = self._base_config.endpoint.api_key
        return resolve_config(tool_args=tool_args)

    def _queue_run_row(
        self,
        run_id: str,
        run_type: str,
        prompt: str,
        cfg: RuntimeConfig,
    ) -> None:
        status = RunStatus(
            run_id=run_id,
            run_type="baseline" if run_type == "baseline" else "team",
            state=RunState.PENDING,
            profile=cfg.profile.name,
            model=cfg.endpoint.model,
            progress=0.0,
            phase="queued",
            started_at=datetime.now(UTC),
        )
        self._store.create_run(status, prompt)
        self._store.append_event(
            run_id,
            "run_queued",
            {
                "run_type": status.run_type,
                "model": cfg.endpoint.model,
                "profile": cfg.profile.name,
            },
        )

    def _spawn_team(
        self,
        run_id: str,
        prompt: str,
        cfg: RuntimeConfig,
        ws_path: Path | None,
        apply_patches: bool,
    ) -> None:
        async def _runner() -> None:
            try:
                async with self._run_semaphore:
                    orchestrator = resolve_default_orchestrator(cfg, self._store)
                    result = await orchestrator.run(
                        prompt,
                        run_id=run_id,
                        workspace_path=ws_path,
                        apply_patches=apply_patches,
                        blind_output=True,
                    )
                ensure_run_persisted(
                    self._store,
                    result.run_id,
                    result.status,
                    prompt,
                    result.final_answer,
                    run_type="team",
                    applied_patches=result.applied_patches,
                    snapshot=result.snapshot,
                    extra_payload={"degraded_mode": result.degraded_mode},
                )
            except asyncio.CancelledError:
                cur = self._store.get_run_status(run_id)
                if cur is not None and cur.state != RunState.CANCELLED:
                    self._store.update_run_status(
                        cur.model_copy(
                            update={
                                "state": RunState.CANCELLED,
                                "phase": "cancelled",
                                "finished_at": datetime.now(UTC),
                                "error": "Cancelled from Observatory UI",
                            }
                        )
                    )
                    self._store.append_event(run_id, "run_cancelled", {"run_type": "team"})
                raise
            except Exception as exc:
                cur = self._store.get_run_status(run_id)
                if cur is not None and cur.state not in {
                    RunState.FAILED,
                    RunState.CANCELLED,
                    RunState.COMPLETED,
                }:
                    self._store.update_run_status(
                        cur.model_copy(
                            update={
                                "state": RunState.FAILED,
                                "phase": "failed",
                                "finished_at": datetime.now(UTC),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    )
                    self._store.append_event(
                        run_id,
                        "run_failed",
                        {"run_type": "team", "error": f"{type(exc).__name__}: {exc}"},
                    )
            finally:
                self._tasks.pop(run_id, None)

        task = asyncio.create_task(_runner(), name=f"coc-ui-team-{run_id}")
        self._tasks[run_id] = task

    def _spawn_baseline(
        self,
        run_id: str,
        prompt: str,
        cfg: RuntimeConfig,
        ws_path: Path | None,
        apply_patches: bool,
    ) -> None:
        async def _runner() -> None:
            try:
                async with self._run_semaphore:
                    runner = SingleAgentBaseline(cfg, self._store)
                    await runner.run(
                        prompt,
                        run_id=run_id,
                        workspace_path=ws_path,
                        apply_patches=apply_patches,
                    )
            except asyncio.CancelledError:
                cur = self._store.get_run_status(run_id)
                if cur is not None and cur.state != RunState.CANCELLED:
                    self._store.update_run_status(
                        cur.model_copy(
                            update={
                                "state": RunState.CANCELLED,
                                "phase": "cancelled",
                                "finished_at": datetime.now(UTC),
                                "error": "Cancelled from Observatory UI",
                            }
                        )
                    )
                    self._store.append_event(run_id, "run_cancelled", {"run_type": "baseline"})
                raise
            except Exception as exc:
                cur = self._store.get_run_status(run_id)
                if cur is not None and cur.state not in {
                    RunState.FAILED,
                    RunState.CANCELLED,
                    RunState.COMPLETED,
                }:
                    self._store.update_run_status(
                        cur.model_copy(
                            update={
                                "state": RunState.FAILED,
                                "phase": "failed",
                                "finished_at": datetime.now(UTC),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    )
                    self._store.append_event(
                        run_id,
                        "run_failed",
                        {"run_type": "baseline", "error": f"{type(exc).__name__}: {exc}"},
                    )
            finally:
                self._tasks.pop(run_id, None)

        task = asyncio.create_task(_runner(), name=f"coc-ui-base-{run_id}")
        self._tasks[run_id] = task

    async def launch(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload["prompt"]).strip()
        mode = str(payload.get("mode") or "team").strip().lower()
        apply_patches = (
            False
            if mode == "ab_pair"
            else _parse_flag_bool(payload.get("apply_patches"), default=True)
        )
        raw_ws = str(payload.get("workspace_path") or "").strip() or None

        cfg = self._resolve_launch_config(payload)
        validate_endpoint_credentials(cfg.endpoint)
        ws_path = self._validate_workspace_path(raw_ws, cfg)

        needed = 2 if mode == "ab_pair" else 1
        active_count = sum(1 for t in self._tasks.values() if not t.done())
        if active_count + needed > self._max_queued_runs:
            raise OverflowError(
                f"Run queue saturated ({active_count} active/queued; max {self._max_queued_runs})."
            )

        launched_ids: list[str] = []
        team_id: str | None = None
        baseline_id: str | None = None

        if mode in {"team", "ab_pair"}:
            team_id = f"run_{uuid.uuid4().hex[:12]}"
            self._queue_run_row(team_id, "team", prompt, cfg)
            self._spawn_team(team_id, prompt, cfg, ws_path, apply_patches)
            launched_ids.append(team_id)

        if mode in {"baseline", "ab_pair"}:
            baseline_id = f"base_{uuid.uuid4().hex[:12]}"
            self._queue_run_row(baseline_id, "baseline", prompt, cfg)
            self._spawn_baseline(baseline_id, prompt, cfg, ws_path, apply_patches)
            launched_ids.append(baseline_id)

        return {
            "mode": mode,
            "run_ids": launched_ids,
            "primary_run_id": launched_ids[0],
            "team_run_id": team_id,
            "baseline_run_id": baseline_id,
            "provider": cfg.endpoint.provider,
            "model": cfg.endpoint.model,
            "profile": cfg.profile.name,
        }

    async def cancel(self, run_id: str) -> dict[str, Any]:
        status = self._store.get_run_status(run_id)
        if status is None:
            raise KeyError(f"Run '{run_id}' not found.")

        task = self._tasks.get(run_id) or (
            self._external_tasks.get(run_id) if self._external_tasks is not None else None
        )
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=self._cancel_timeout_sec)
            except (asyncio.CancelledError, TimeoutError, Exception):
                pass
            updated = self._store.get_run_status(run_id)
            if not task.done():
                return {
                    "run_id": run_id,
                    "cancelled": False,
                    "state": updated.state.value if updated else status.state.value,
                }
            return {
                "run_id": run_id,
                "cancelled": True,
                "state": updated.state.value if updated else RunState.CANCELLED.value,
            }

        if status.state in {
            RunState.PENDING,
            RunState.PLANNING,
            RunState.RUNNING,
            RunState.AUDITING,
            RunState.SYNTHESIZING,
        }:
            updated_status = status.model_copy(
                update={
                    "state": RunState.CANCELLED,
                    "phase": "cancelled",
                    "finished_at": datetime.now(UTC),
                    "error": "Marked cancelled from Observatory UI",
                }
            )
            self._store.update_run_status(updated_status)
            self._store.append_event(run_id, "run_cancelled", {"run_type": status.run_type})
            return {"run_id": run_id, "cancelled": True, "state": RunState.CANCELLED.value}

        return {"run_id": run_id, "cancelled": False, "state": status.state.value}

    async def shutdown(self) -> None:
        pending = list(self._tasks.values())
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()


async def _serve_async(args: argparse.Namespace) -> int:
    cfg = _resolve_cli_config(args)
    store = RunStore(cfg.data_dir / "coc.db")
    mcp, mcp_state = create_mcp_server(cfg, store)
    controller = _ObservatoryRunController(
        cfg,
        store,
        external_tasks=mcp_state.tasks,
        run_semaphore=getattr(mcp_state, "run_semaphore", None),
    )
    try:
        tasks: list[asyncio.Task[Any]] = []

        allowed_hosts = _merge_allowed_hosts(args.allowed_hosts)
        auth_token = (
            getattr(args, "auth_token", None) or os.environ.get("COC_HTTP_AUTH_TOKEN") or None
        )
        if args.ui_port is not None:
            ui_host = getattr(args, "ui_host", None) or "127.0.0.1"
            ui_exposed = ui_host not in {"127.0.0.1", "localhost", "::1"} or bool(allowed_hosts)
            allow_unauth_mut = os.environ.get("COC_OBSERVATORY_ALLOW_UNAUTH_MUTATIONS") == "1"
            ui_read_only = ui_exposed and auth_token is None and not allow_unauth_mut
            obs_app = create_observatory_app(
                store,
                comparator=SymmetricComparator(),
                run_launcher=None if ui_read_only else controller.launch,
                run_canceller=None if ui_read_only else controller.cancel,
                runtime_defaults=controller.runtime_defaults(),
                allowed_hosts=allowed_hosts,
                bearer_token=auth_token if ui_exposed else None,
                allow_delete=not ui_read_only,
            )
            # In stdio mode, stdout carries MCP JSON-RPC frames — silence uvicorn stdout noise.
            is_stdio = args.transport == "stdio"
            ui_config = uvicorn.Config(
                obs_app,
                host=ui_host,
                port=args.ui_port,
                timeout_graceful_shutdown=3,
                log_level="warning" if is_stdio else "info",
                access_log=not is_stdio,
                log_config=None if is_stdio else uvicorn.config.LOGGING_CONFIG,
            )
            ui_server = uvicorn.Server(ui_config)

            async def _serve_ui() -> None:
                try:
                    await ui_server.serve()
                except (OSError, SystemExit) as exc:
                    if not is_stdio:
                        raise
                    print(
                        f"Warning: Observatory UI port {args.ui_port} unavailable ({exc}); continuing stdio MCP.",
                        file=sys.stderr,
                    )
                    await asyncio.Event().wait()

            tasks.append(asyncio.create_task(_serve_ui(), name="coc-observatory"))

        if args.transport == "stdio":
            tasks.append(asyncio.create_task(mcp.run_stdio_async(), name="coc-mcp-stdio"))
        else:
            http_app = create_streamable_http_app(
                mcp,
                host=args.host,
                stateless_http=bool(args.stateless),
                allowed_hosts=allowed_hosts,
                bearer_token=auth_token,
            )
            mcp_config = uvicorn.Config(
                http_app,
                host=args.host,
                port=args.port,
                timeout_graceful_shutdown=3,
                log_level="info",
            )
            mcp_server = uvicorn.Server(mcp_config)
            tasks.append(asyncio.create_task(mcp_server.serve(), name="coc-mcp-http"))

        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for p in pending:
            p.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for d in done:
            exc = d.exception()
            if exc is not None and not isinstance(exc, asyncio.CancelledError):
                raise exc
        return 0
    finally:
        await controller.shutdown()
        store.close()


async def _run_async(args: argparse.Namespace) -> int:
    cfg = _resolve_cli_config(args)
    store = RunStore(cfg.data_dir / "coc.db")
    try:
        if args.baseline:
            if SingleAgentBaseline is _ORIG_SINGLE_AGENT_BASELINE:
                validate_endpoint_credentials(cfg.endpoint)
            runner = SingleAgentBaseline(cfg, store)
            res = await runner.run(
                args.prompt,
                workspace_path=cfg.workspace_root,
                apply_patches=bool(args.apply_patches),
            )
            if args.json:
                print(res.model_dump_json(indent=2))
            else:
                print(res.final_answer)
            return 0

        if resolve_default_orchestrator is _ORIG_RESOLVE_DEFAULT_ORCHESTRATOR:
            validate_endpoint_credentials(cfg.endpoint)
        orchestrator = resolve_default_orchestrator(cfg, store)
        team_res = await orchestrator.run(
            args.prompt,
            workspace_path=cfg.workspace_root,
            apply_patches=bool(args.apply_patches),
            blind_output=True,
        )
        if args.json:
            print(team_res.model_dump_json(indent=2))
        else:
            print(team_res.final_answer)
        return 0
    finally:
        store.close()


async def _ui_async(args: argparse.Namespace) -> int:
    cfg = _resolve_cli_config(args)
    store = RunStore(cfg.data_dir / "coc.db")
    controller = _ObservatoryRunController(cfg, store)
    try:
        allowed_hosts = _merge_allowed_hosts(args.allowed_hosts)
        auth_token = os.environ.get("COC_HTTP_AUTH_TOKEN") or None
        ui_exposed = args.host not in {"127.0.0.1", "localhost", "::1"} or bool(allowed_hosts)
        allow_unauth_mut = os.environ.get("COC_OBSERVATORY_ALLOW_UNAUTH_MUTATIONS") == "1"
        ui_read_only = ui_exposed and auth_token is None and not allow_unauth_mut
        app = create_observatory_app(
            store,
            comparator=SymmetricComparator(),
            run_launcher=None if ui_read_only else controller.launch,
            run_canceller=None if ui_read_only else controller.cancel,
            runtime_defaults=controller.runtime_defaults(),
            allowed_hosts=allowed_hosts,
            bearer_token=auth_token if ui_exposed else None,
            allow_delete=not ui_read_only,
        )
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=args.host,
                port=args.port,
                timeout_graceful_shutdown=3,
            )
        )
        await server.serve()
        return 0
    finally:
        await controller.shutdown()
        store.close()


def _build_eval_subconfig(
    base_cfg: Any,
    *,
    provider: str | None,
    model: str | None,
    base_url: str | None,
) -> Any | None:
    if not model:
        return None
    target_provider = (provider or base_cfg.endpoint.provider).strip().lower()
    same_provider = target_provider == base_cfg.endpoint.provider.lower()
    effective_base_url = (
        base_url
        if base_url is not None
        else (base_cfg.endpoint.base_url if same_provider else None)
    )
    tool_args: dict[str, Any] = {
        "provider": target_provider,
        "model": model,
        "base_url": effective_base_url,
    }
    if same_provider and base_cfg.endpoint.api_key:
        tool_args["api_key"] = base_cfg.endpoint.api_key
    return resolve_config(tool_args=tool_args)


async def _eval_async(args: argparse.Namespace) -> int:
    for candidate in (Path.cwd(), Path(__file__).resolve().parents[2]):
        if (candidate / "eval" / "__init__.py").is_file() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
            break
    from eval.fault_injection.suite import run_fault_injection_suite
    from eval.runner import format_eval_markdown, run_5_world_eval

    cfg = _resolve_cli_config(args)
    store = RunStore(cfg.data_dir / "coc.db")
    try:
        run_faults = bool(args.fault_injection) or not bool(args.worlds)
        run_worlds = bool(args.worlds)
        output: dict[str, Any] = {}
        exit_code = 0

        if run_faults:
            fault_report = await run_fault_injection_suite(store)
            output["fault_injection"] = fault_report.model_dump(mode="json")
            if not fault_report.passed:
                exit_code = 1
            if not args.json:
                print(
                    f"Fault Injection: {fault_report.caught_cases}/{fault_report.total_cases} caught | "
                    f"unsupported_leaked={fault_report.unsupported_leaked} | "
                    f"contradictions_leaked={fault_report.contradictions_leaked} | "
                    f"infinite_loops={fault_report.infinite_loops}"
                )

        if run_worlds:
            goliath_cfg = _build_eval_subconfig(
                cfg,
                provider=args.goliath_provider,
                model=args.goliath_model,
                base_url=args.goliath_base_url,
            )
            judge_cfg = _build_eval_subconfig(
                cfg,
                provider=args.judge_provider,
                model=args.judge_model,
                base_url=args.judge_base_url,
            )
            summary = await run_5_world_eval(
                store,
                team_config=cfg,
                goliath_config=goliath_cfg,
                judge_config=judge_cfg,
                world_ids=args.world_ids,
                output_dir=Path(args.output_dir) if args.output_dir else None,
            )
            output["worlds"] = summary.model_dump(mode="json")
            if not args.json:
                print(format_eval_markdown(summary))

        if args.json:
            print(json.dumps(output, indent=2))
        return exit_code
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    _load_local_dotenv()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "serve":
            return asyncio.run(_serve_async(args))
        if args.command == "run":
            return asyncio.run(_run_async(args))
        if args.command == "ui":
            return asyncio.run(_ui_async(args))
        if args.command == "eval":
            return asyncio.run(_eval_async(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc), "error_type": type(exc).__name__}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
