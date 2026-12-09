"""Unhandicapped fair single-agent baseline runner implementing `BaselineRunnerProtocol`.

Owned by Lane 3 (Tejas). Uses the exact same model endpoint, temperatures, workspace
jail, Python/SymPy/Z3 sandbox, and opt-in web tools as the multi-agent Team runner.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chain_of_command.config import RuntimeConfig
from chain_of_command.contracts import LLMClientProtocol, RunStoreProtocol
from chain_of_command.graph.models import (
    BaselineResult,
    EvidenceNode,
    EvidenceSourceType,
    GraphDelta,
    LLMResponse,
    PromptFactNode,
    RunState,
    RunStatus,
)
from chain_of_command.graph.scadg import SCADGEngine
from chain_of_command.llm.client import LLMClient
from chain_of_command.llm.parser import extract_thought_and_payload
from chain_of_command.tools.sandbox import PythonSandbox
from chain_of_command.tools.web_search import WebTools
from chain_of_command.tools.workspace import WorkspaceTools

_BASELINE_SYSTEM_PROMPT = (
    "You are an autonomous analytical problem solver operating in an offline-first workspace.\n"
    "Rules:\n"
    "1. Ground every empirical figure, date, ratio, and URL in the user prompt, workspace files, "
    "Python/SymPy/Z3 sandbox stdout, or enabled web tool results. Never fabricate statistics or URLs.\n"
    "2. Perform calculations and constraint checks in `python_sandbox` rather than mentally.\n"
    "3. Explicitly state assumptions with sensitivity thresholds and mark missing external facts as knowledge gaps.\n"
    "\n"
    "Tool protocol (ReAct):\n"
    "To call a tool, respond ONLY with JSON:\n"
    '{"tool": "<tool_name>", "args": {<arguments>}}\n'
    "Available tools:\n"
    "- list_files: {} (when workspace is configured)\n"
    '- read_file: {"path": "...", "start_line": 1, "end_line": 200}\n'
    '- search_files: {"pattern": "..."}\n'
    '- stage_file_edit: {"path": "...", "new_content": "..."}\n'
    '- python_sandbox: {"code": "..."}\n'
    "{web_tools_doc}"
    "\n"
    'When ready to deliver the final response, respond with JSON {"final_answer": "..."} '
    "or provide your complete, well-structured final response directly."
)


_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "python_sandbox",
        "list_files",
        "read_file",
        "search_files",
        "stage_file_edit",
        "web_search",
        "web_fetch",
    }
)


def _looks_like_unparsed_tool_call(text: str) -> bool:
    """Detect raw tool-call JSON emitted by an LLM when JSON parsing fails."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        body = lines[1:-1] if len(lines) > 2 and lines[-1].strip().startswith("```") else lines[1:]
        s = "\n".join(body).strip()
    if not s.startswith("{"):
        return False
    head = s[:120]
    return '"tool"' in head or '"tool_calls"' in head or '"args"' in head


def _extract_final_answer_payload(payload: dict[str, Any] | None) -> str | None:
    """Unwrap either `{"final_answer": ...}` or pseudo-tool `{"tool": "final_answer", ...}` JSON."""
    if not payload:
        return None
    if "final_answer" in payload:
        val = payload["final_answer"]
        return str(val).strip() if val is not None else ""
    tool_name = str(payload.get("tool") or payload.get("name") or "").strip().lower()
    if tool_name not in {"final_answer", "final_response", "answer"}:
        return None
    raw_args = payload.get("args")
    if raw_args is None:
        raw_args = payload.get("arguments", payload.get("input"))
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            loaded = json.loads(raw_args)
            raw_args = loaded if isinstance(loaded, dict) else {"content": raw_args}
        except json.JSONDecodeError:
            return raw_args.strip()
    if isinstance(raw_args, dict):
        for key in ("content", "final_answer", "answer", "response", "text", "summary"):
            if raw_args.get(key):
                return str(raw_args[key]).strip()
    for key in ("content", "answer", "response", "text"):
        if payload.get(key):
            return str(payload[key]).strip()
    return None


class SingleAgentBaseline:
    """Unhandicapped single-agent ReAct baseline sharing identical model & tool capabilities."""

    def __init__(
        self,
        config: RuntimeConfig,
        store: RunStoreProtocol,
        *,
        llm_client: LLMClientProtocol | None = None,
        max_turns: int = 10,
        web_tools_factory: Callable[[RuntimeConfig], WebTools] | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._injected_llm = llm_client
        self._max_turns = max(1, max_turns)
        self._web_tools_factory = web_tools_factory

    def _build_system_prompt(self, *, workspace_enabled: bool, web_enabled: bool) -> str:
        web_doc = (
            '- web_search: {"query": "..."}\n- web_fetch: {"url": "..."}\n'
            if web_enabled
            else "(Web tools are disabled in offline-first mode.)\n"
        )
        ws_note = (
            ""
            if workspace_enabled
            else "\n(No workspace directory is mounted; workspace file tools are disabled.)"
        )
        return _BASELINE_SYSTEM_PROMPT.replace("{web_tools_doc}", web_doc) + ws_note

    async def _dispatch_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        ws: WorkspaceTools,
        sandbox: PythonSandbox,
        web: WebTools,
        scadg: SCADGEngine,
    ) -> str:
        try:
            if tool_name == "list_files":
                files = await asyncio.to_thread(ws.list_files)
                return json.dumps({"files": files[:200], "total": len(files)})
            if tool_name == "read_file":
                path = str(args.get("path", ""))
                start_line = int(args.get("start_line", 1) or 1)
                end_line = int(args.get("end_line", 200) or 200)
                ev, excerpt = await asyncio.to_thread(
                    ws.read_file, path, start_line=start_line, end_line=end_line
                )
                await ws.flush_pending_commits()
                return f"[Evidence {ev.id} | {ev.locator}]\n{excerpt}"
            if tool_name == "search_files":
                pattern = str(args.get("pattern", ""))
                hits = (await asyncio.to_thread(ws.search_files, pattern))[:100]
                ev = EvidenceNode(
                    id=f"E_search_{uuid.uuid4().hex[:8]}",
                    source_type=EvidenceSourceType.FILE,
                    locator=f"search:{pattern[:80]}",
                    quote_or_stdout=(
                        "\n".join(hits)
                        if hits
                        else f"0 matches in workspace for pattern {pattern!r}."
                    ),
                    owner_agent="baseline",
                    verified=True,
                )
                await scadg.commit_delta(
                    GraphDelta(agent_id="baseline", task_id="baseline", evidence=[ev])
                )
                return json.dumps({"evidence_id": ev.id, "matches": hits})
            if tool_name == "stage_file_edit":
                path = str(args.get("path", "")).strip()
                if not path:
                    return (
                        "Tool error (stage_file_edit): missing required non-empty 'path' argument. "
                        'Pass {"tool": "stage_file_edit", "args": {"path": "...", "new_content": "..."}}.'
                    )
                raw_content = args.get("new_content")
                if raw_content is None:
                    raw_content = args.get("content")
                if raw_content is None:
                    return (
                        "Tool error (stage_file_edit): missing required 'new_content' argument. "
                        'Pass {"tool": "stage_file_edit", "args": {"path": "...", "new_content": "..."}}.'
                    )
                patch = await asyncio.to_thread(
                    ws.stage_file_edit, "baseline", path, str(raw_content)
                )
                return json.dumps(
                    {
                        "staged": True,
                        "patch_id": patch.patch_id,
                        "relative_path": patch.relative_path,
                    }
                )
            if tool_name == "python_sandbox":
                code = str(
                    args.get("code")
                    or args.get("script")
                    or args.get("python_code")
                    or args.get("source")
                    or ""
                ).strip()
                if not code:
                    return (
                        "Tool error (python_sandbox): missing required non-empty 'code' argument. "
                        'Pass {"tool": "python_sandbox", "args": {"code": "print(...)"}}.'
                    )
                ro_ws = (
                    await asyncio.to_thread(ws.overlay_dir, scadg.run_id)
                    if ws.staged_patches
                    else ws.jail_root
                )
                ev, res = await sandbox.execute(code, scadg, "baseline", ro_workspace=ro_ws)
                return json.dumps(
                    {
                        "evidence_id": ev.id,
                        "ok": res.ok,
                        "stdout": res.stdout,
                        "stderr": res.stderr,
                        "error": res.error,
                    }
                )
            if tool_name == "web_search":
                query = str(args.get("query", ""))
                ev, text = await web.web_search(query, scadg)
                return f"[Evidence {ev.id}]\n{text}"
            if tool_name != "web_fetch":
                raise ValueError(f"Unknown tool '{tool_name}'")
            url = str(args.get("url", ""))
            ev, text = await web.web_fetch(url, scadg)
            return f"[Evidence {ev.id} | {ev.url}]\n{text}"
        except Exception as exc:
            return f"Tool error ({tool_name}): {type(exc).__name__}: {exc}"

    @staticmethod
    def _looks_like_tool_payload(payload: dict[str, Any] | None) -> bool:
        if not isinstance(payload, dict) or "final_answer" in payload:
            return False
        if any(k in payload for k in ("tool", "tool_calls", "function")):
            return True
        return isinstance(payload.get("name"), str) and (
            "args" in payload or "arguments" in payload or "input" in payload
        )

    @staticmethod
    def _extract_tool_calls(payload: dict[str, Any] | None) -> list[tuple[str, dict[str, Any]]]:
        if not payload or "final_answer" in payload:
            return []
        raw_batch = payload.get("tool_calls")
        items = raw_batch if isinstance(raw_batch, list) else [payload]
        calls: list[tuple[str, dict[str, Any]]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            fn_obj = item.get("function") if isinstance(item.get("function"), dict) else None
            raw_name = (
                fn_obj.get("name")
                if fn_obj is not None
                else (item.get("tool") or item.get("name") or item.get("function"))
            )
            if not isinstance(raw_name, str):
                continue
            tool_name = raw_name.strip()
            if tool_name not in _ALLOWED_TOOLS:
                continue
            if fn_obj is not None:
                raw_args = fn_obj.get("arguments", fn_obj.get("args"))
            elif "args" in item:
                raw_args = item.get("args")
            elif "arguments" in item:
                raw_args = item.get("arguments")
            else:
                raw_args = item.get("input")
            parsed_args: dict[str, Any] = {}
            if isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except json.JSONDecodeError:
                    parsed_args = {}
            calls.append((tool_name, parsed_args))
        return calls

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        workspace_path: Path | None = None,
        apply_patches: bool = True,
    ) -> BaselineResult:
        """Execute a fair multi-turn single-agent baseline run and persist telemetry in `RunStore`."""
        rid = run_id or f"base_{uuid.uuid4().hex[:12]}"
        started_wall = time.monotonic()
        started_at = datetime.now(UTC)

        status = RunStatus(
            run_id=rid,
            run_type="baseline",
            state=RunState.RUNNING,
            profile=self._config.profile.name,
            model=self._config.endpoint.model,
            progress=0.05,
            phase="initializing",
            started_at=started_at,
        )
        if self._store.get_run_status(rid) is None:
            self._store.create_run(status, prompt)
        else:
            self._store.update_run_status(status)
        self._store.append_event(
            rid,
            "run_started",
            {
                "run_type": "baseline",
                "model": self._config.endpoint.model,
                "profile": self._config.profile.name,
            },
        )

        scadg = SCADGEngine(rid, store=self._store)
        await scadg.commit_delta(
            GraphDelta(
                agent_id="baseline",
                task_id="intake",
                prompt_facts=[
                    PromptFactNode(
                        id="P1",
                        quote=prompt,
                        span_start=0,
                        span_end=len(prompt),
                    )
                ],
            )
        )

        ws = WorkspaceTools(
            jail_root=workspace_path,
            scadg=scadg,
            owner_globs=None,
            run_id=rid,
            server_workspace_root=self._config.workspace_root,
            default_agent_id="baseline",
        )
        sandbox = PythonSandbox.from_profile(
            self._config.profile,
            timeout_sec=self._config.sandbox_timeout_sec,
        )
        web = (
            self._web_tools_factory(self._config)
            if self._web_tools_factory is not None
            else WebTools(
                enabled=self._config.enable_web_search,
                provider=self._config.web_search_provider,
                agent_id="baseline",
            )
        )

        owns_client = self._injected_llm is None
        llm: LLMClientProtocol = (
            self._injected_llm
            if self._injected_llm is not None
            else LLMClient(self._config.endpoint)
        )

        llm_calls = 0
        input_tokens = 0
        output_tokens = 0
        final_answer = ""
        applied_patches: list[str] = []

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    self._build_system_prompt(
                        workspace_enabled=ws.jail_root is not None,
                        web_enabled=self._config.enable_web_search,
                    )
                    + (
                        "\nTool call budget is closed for this single-turn run; "
                        "deliver your complete final answer directly."
                        if self._max_turns == 1
                        else ""
                    )
                ),
            },
            {"role": "user", "content": prompt},
        ]

        try:
            turn = 0
            empty_retries = 0
            trunc_retries = 0
            while turn < self._max_turns:
                tools_allowed = turn < self._max_turns - 1
                progress = round(min(0.85, 0.1 + 0.75 * ((turn + 1) / self._max_turns)), 3)
                status = status.model_copy(
                    update={
                        "progress": progress,
                        "phase": f"turn_{turn + 1}",
                        "llm_calls": llm_calls,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    }
                )
                self._store.update_run_status(status)

                resp = await llm.complete(
                    messages,
                    temperature=0.2,
                    max_tokens=self._config.profile.max_output_tokens_reasoning,
                )
                llm_calls += 1
                input_tokens += resp.input_tokens
                output_tokens += resp.output_tokens

                parsed = extract_thought_and_payload(resp)
                payload = parsed.payload if isinstance(parsed.payload, dict) else None
                tool_calls = self._extract_tool_calls(payload) if tools_allowed else []

                if tool_calls:
                    observations: list[str] = []
                    for tool_name, tool_args in tool_calls:
                        self._store.append_event(
                            rid,
                            "baseline_tool_call",
                            {"turn": turn + 1, "tool": tool_name, "args": list(tool_args.keys())},
                        )
                        observation = await self._dispatch_tool(
                            tool_name,
                            tool_args,
                            ws=ws,
                            sandbox=sandbox,
                            web=web,
                            scadg=scadg,
                        )
                        observations.append(f"TOOL_RESULT ({tool_name}):\n{observation}")
                    assistant_msg = (resp.text or parsed.reasoning).strip() or json.dumps(payload)
                    messages.append({"role": "assistant", "content": assistant_msg})
                    next_is_final = (turn + 1) >= (self._max_turns - 1)
                    suffix = (
                        "\n\nFinal turn reached: do not call further tools. "
                        "Provide your complete final answer now."
                        if next_is_final
                        else ""
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": "\n\n".join(observations) + suffix,
                        }
                    )
                    turn += 1
                    continue

                unwrapped_final = _extract_final_answer_payload(payload)
                if unwrapped_final is not None:
                    final_answer = unwrapped_final
                else:
                    final_answer = (resp.text or parsed.reasoning).strip()
                hit_len_cap = (resp.finish_reason or "").strip().lower() in {"length", "max_tokens"}
                if (
                    hit_len_cap
                    and final_answer
                    and not _looks_like_unparsed_tool_call(final_answer)
                    and trunc_retries < 1
                    and (turn + 1) < self._max_turns
                ):
                    trunc_retries += 1
                    turn += 1
                    cont_resp = await llm.complete(
                        [
                            *messages,
                            {"role": "assistant", "content": final_answer},
                            {
                                "role": "user",
                                "content": "Continue directly from where you stopped without repeating prior text.",
                            },
                        ],
                        temperature=0.2,
                        max_tokens=self._config.profile.max_output_tokens_reasoning,
                        thinking_mode="off",
                    )
                    llm_calls += 1
                    input_tokens += cont_resp.input_tokens
                    output_tokens += cont_resp.output_tokens
                    raw_combined = f"{(resp.text or final_answer).rstrip()}{cont_resp.text}"
                    combined_parsed = extract_thought_and_payload(
                        LLMResponse(
                            text=raw_combined,
                            model=cont_resp.model,
                            thinking=cont_resp.thinking,
                        )
                    )
                    combined_payload = (
                        combined_parsed.payload
                        if isinstance(combined_parsed.payload, dict)
                        else None
                    )
                    cont_parsed = extract_thought_and_payload(cont_resp)
                    cont_payload = (
                        cont_parsed.payload if isinstance(cont_parsed.payload, dict) else None
                    )
                    combined_calls = (
                        self._extract_tool_calls(combined_payload) if tools_allowed else []
                    )
                    if combined_calls and turn < self._max_turns:
                        payload = combined_payload
                        tool_calls = combined_calls
                        observations = []
                        for tool_name, tool_args in tool_calls:
                            self._store.append_event(
                                rid,
                                "baseline_tool_call",
                                {
                                    "turn": turn + 1,
                                    "tool": tool_name,
                                    "args": list(tool_args.keys()),
                                },
                            )
                            observation = await self._dispatch_tool(
                                tool_name,
                                tool_args,
                                ws=ws,
                                sandbox=sandbox,
                                web=web,
                                scadg=scadg,
                            )
                            observations.append(f"TOOL_RESULT ({tool_name}):\n{observation}")
                        messages.append(
                            {
                                "role": "assistant",
                                "content": raw_combined.strip() or json.dumps(payload),
                            }
                        )
                        next_is_final = (turn + 1) >= (self._max_turns - 1)
                        suffix = (
                            "\n\nFinal turn reached: do not call further tools. "
                            "Provide your complete final answer now."
                            if next_is_final
                            else ""
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": "\n\n".join(observations) + suffix,
                            }
                        )
                        turn += 1
                        continue
                    combined_final = _extract_final_answer_payload(combined_payload)
                    if combined_final is not None:
                        payload = combined_payload
                        final_answer = combined_final
                    else:
                        cont_text = (
                            _extract_final_answer_payload(cont_payload) or cont_resp.text.strip()
                        )
                        if cont_text:
                            final_answer = f"{final_answer.rstrip()}\n{cont_text.lstrip()}".strip()
                        if cont_payload is not None:
                            payload = cont_payload
                    unwrapped_final = _extract_final_answer_payload(payload)
                    if not (unwrapped_final is None and self._looks_like_tool_payload(payload)):
                        break
                if unwrapped_final is None and self._looks_like_tool_payload(payload):
                    if tools_allowed and empty_retries < 2 and (turn + 1) < self._max_turns:
                        empty_retries += 1
                        turn += 1
                        messages.append(
                            {
                                "role": "assistant",
                                "content": (resp.text or final_answer or json.dumps(payload)),
                            }
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Unknown or invalid tool call JSON. Allowed tools: "
                                    f"{', '.join(sorted(_ALLOWED_TOOLS))}. "
                                    "Call an allowed tool with valid arguments or provide your "
                                    'complete final answer in plain prose or {"final_answer": "..."}.'
                                ),
                            }
                        )
                        continue
                    final_answer = (
                        "Tool execution budget closed before a prose synthesis was produced."
                    )
                    break
                if (
                    payload is None
                    and empty_retries < 2
                    and (turn + 1) < self._max_turns
                    and _looks_like_unparsed_tool_call(final_answer)
                ):
                    empty_retries += 1
                    turn += 1
                    messages.append({"role": "assistant", "content": final_answer})
                    retry_hint = (
                        "Your previous message looked like malformed JSON for a tool call. "
                        'Return valid JSON with escaped newlines ({"tool": "...", "args": {...}}) '
                        'or provide your complete final answer in prose or {"final_answer": "..."}.'
                        if tools_allowed
                        else "Do not emit raw tool-call JSON here; provide your complete final answer in prose."
                    )
                    messages.append({"role": "user", "content": retry_hint})
                    continue
                if not final_answer and empty_retries < 2 and (turn + 1) < self._max_turns:
                    empty_retries += 1
                    turn += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response was empty. "
                                "Please provide your complete final answer or invoke an allowed tool."
                            ),
                        }
                    )
                    continue
                break

            await ws.flush_pending_commits()
            if apply_patches and ws.staged_patches:
                applied_patches = await ws.apply_run_patches(rid, self._store, strict_cas=True)

            snap = scadg.get_snapshot()
            if ws.staged_patches:
                snap = snap.model_copy(update={"patches": ws.staged_patches})
            self._store.save_graph_snapshot(snap)

            finished_at = datetime.now(UTC)
            latency_sec = round(time.monotonic() - started_wall, 4)
            final_status = status.model_copy(
                update={
                    "state": RunState.COMPLETED,
                    "progress": 1.0,
                    "phase": "completed",
                    "llm_calls": llm_calls,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "finished_at": finished_at,
                }
            )
            self._store.update_run_status(final_status)
            self._store.append_event(
                rid,
                "run_completed",
                {
                    "run_type": "baseline",
                    "prompt": prompt,
                    "final_answer": final_answer,
                    "applied_patches": applied_patches,
                    "latency_sec": latency_sec,
                    "evidence_count": len(snap.evidence),
                },
            )
            return BaselineResult(
                run_id=rid,
                status=final_status,
                final_answer=final_answer,
                evidence=list(snap.evidence),
                applied_patches=applied_patches,
            )
        except asyncio.CancelledError:
            cancel_status = status.model_copy(
                update={
                    "state": RunState.CANCELLED,
                    "phase": "cancelled",
                    "llm_calls": llm_calls,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "finished_at": datetime.now(UTC),
                    "error": "Baseline run cancelled",
                }
            )
            self._store.update_run_status(cancel_status)
            self._store.append_event(rid, "run_cancelled", {"run_type": "baseline"})
            raise
        except Exception as exc:
            fail_status = status.model_copy(
                update={
                    "state": RunState.FAILED,
                    "phase": "failed",
                    "llm_calls": llm_calls,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "finished_at": datetime.now(UTC),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            self._store.update_run_status(fail_status)
            self._store.append_event(
                rid,
                "run_failed",
                {"run_type": "baseline", "error": fail_status.error},
            )
            raise
        finally:
            await asyncio.to_thread(ws.cleanup_overlays)
            await asyncio.to_thread(sandbox.cleanup_all)
            if owns_client and isinstance(llm, LLMClient):
                await llm.aclose()


__all__ = ["SingleAgentBaseline"]
