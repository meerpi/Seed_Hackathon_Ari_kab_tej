"""Context-quarantined Specialist Actor with batched tools, P2P fast-path, and flat delta coercion."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from chain_of_command.config import ProfileSettings
from chain_of_command.contracts import (
    BudgetGovernorProtocol,
    LLMClientProtocol,
    MessageBusProtocol,
    SandboxProtocol,
    SCADGProtocol,
    WebToolsProtocol,
    WorkspaceToolsProtocol,
)
from chain_of_command.graph.models import (
    AssumptionNode,
    ClaimNode,
    ConstraintNode,
    DecisionNode,
    EdgeType,
    EpistemicTier,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphEdge,
    MessageIntent,
    NodeStatus,
    PeerEnvelope,
    StrictModel,
    TaskNode,
)
from chain_of_command.llm.parser import extract_thought_and_payload

_MAX_BATCH_TOOLS = 6
_FLOAT_STRIP_RE = re.compile(r"[^0-9.\-+eE]")
_AT_ID_RE = re.compile(r"^@([A-Za-z0-9_.\-]+)$")
_DELTA_SCHEMA_HINT = (
    '{"draft_text": "...", "delta": {'
    '"figures": [{"id": "F1", "entity": "...", "metric": "...", "value": 0.0, '
    '"raw_text": "...", "unit": "...", "denominator": "total", "time_scope": "unspecified", '
    '"origin": "FILE|COMPUTED|PROMPT|WEB|STANDARD_CONSTANT|ASSUMPTION", '
    '"source_ids": ["exact_evidence_or_prompt_id_without_at"]}], '
    '"assumptions": [{"id": "A1", "statement": "...", "parameter_name": "...", "assumed_value_or_range": "..."}], '
    '"claims": [{"id": "C1", "text": "...", "epistemic_tier": "DIRECT|COMPUTED|DERIVED|EXPLICIT_ASSUMPTION|PARAMETRIC_PROPOSED|KNOWLEDGE_GAP", "supported_by": ["E_...", "F1"], "centrality": 0.8}], '
    '"decisions": [{"id": "D1", "action": "...", "rationale_ids": ["C1"], "depends_on": []}], '
    '"constraints": [{"id": "K1", "description": "...", "expression_py": "...", "bound_keys": []}], '
    '"edges": [{"source_id": "...", "target_id": "...", "edge_type": "SUPPORTS|DERIVED_FROM|DEPENDS_ON|CONTRADICTS|SUPERSEDES|CONDITIONAL_ON"}]}}\n'
    "Grounding rules: Every empirical number in `draft_text` MUST have a matching entry in `delta.figures` "
    "with non-empty `source_ids` using exact IDs returned by tools/prompt facts (no `@` prefix). "
    "File figures use origin=FILE citing `E_file_...`; sandbox outputs use origin=COMPUTED citing `E_sbx_...`."
)


class SpecialistResult(StrictModel):
    """Structured output returned from a specialist actor execution pass."""

    task_id: str
    agent_id: str
    delta: GraphDelta
    draft_text: str
    thinking: str | None = None
    logprobs: list[dict[str, Any]] | None = None
    turns_used: int = 0


def _coerce_float(raw: Any, raw_text: str = "") -> float:
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        return float(raw)
    cleaned = _FLOAT_STRIP_RE.sub("", str(raw if raw is not None else raw_text))
    try:
        return float(cleaned) if cleaned else 0.0
    except ValueError:
        return 0.0


def _coerce_origin(raw: Any) -> FigureOrigin:
    val = str(raw or "COMPUTED").strip().upper()
    for member in FigureOrigin:
        if member.value == val:
            return member
    return FigureOrigin.COMPUTED


def _coerce_tier(raw: Any) -> EpistemicTier:
    val = str(raw or "DERIVED").strip().upper()
    for member in EpistemicTier:
        if member.value == val:
            return member
    return EpistemicTier.DERIVED


def _coerce_edge_type(raw: Any) -> EdgeType:
    val = str(raw or "DEPENDS_ON").strip().upper()
    for member in EdgeType:
        if member.value == val:
            return member
    return EdgeType.DEPENDS_ON


def _coerce_str_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        raw_items = [raw]
    elif isinstance(raw, list):
        raw_items = raw
    else:
        return []
    out: list[str] = []
    for x in raw_items:
        s = str(x).strip()
        if not s:
            continue
        m = _AT_ID_RE.match(s)
        out.append(m.group(1) if m else s)
    return out


def _coerce_ref_ids(item: dict[str, Any], *keys: str) -> list[str]:
    """Extract reference IDs across common small-model key variants cleanly."""
    seen: list[str] = []
    for key in keys:
        for val in _coerce_str_list(item.get(key)):
            if val not in seen:
                seen.append(val)
    return seen


def _dict_items(mapping: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Extract dict entries from an arbitrary JSON list field safely."""
    raw = mapping.get(key)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _coerce_delta(payload: dict[str, Any], task: TaskNode) -> tuple[GraphDelta, str]:
    """Coerce small-model JSON delta emissions deterministically into valid `GraphDelta`."""
    nested = payload.get("delta")
    raw_delta: dict[str, Any] = nested if isinstance(nested, dict) else payload
    agent = task.assigned_agent
    tid = task.task_id

    figures: list[FigureNode] = []
    for idx, item in enumerate(_dict_items(raw_delta, "figures"), start=1):
        raw_text = str(item.get("raw_text") or item.get("value") or "0").strip()
        figures.append(
            FigureNode(
                id=str(item.get("id") or f"F_{tid}_{idx}").strip(),
                entity=str(item.get("entity") or "entity").strip(),
                metric=str(item.get("metric") or "metric").strip(),
                value=_coerce_float(item.get("value"), raw_text),
                raw_text=raw_text,
                unit=str(item.get("unit") or "").strip(),
                denominator=str(item.get("denominator") or "total").strip(),
                time_scope=str(item.get("time_scope") or "unspecified").strip(),
                origin=_coerce_origin(item.get("origin")),
                source_ids=_coerce_ref_ids(
                    item, "source_ids", "evidence_ids", "sources", "source_id", "evidence_id"
                ),
                owner_agent=agent,
                status=NodeStatus.PROPOSED,
            )
        )

    assumptions: list[AssumptionNode] = []
    for idx, item in enumerate(_dict_items(raw_delta, "assumptions"), start=1):
        stmt = str(item.get("statement") or item.get("assumed_value_or_range") or "").strip()
        param = str(item.get("parameter_name") or f"param_{idx}").strip()
        val_range = str(item.get("assumed_value_or_range") or stmt).strip()
        if not stmt:
            continue
        assumptions.append(
            AssumptionNode(
                id=str(item.get("id") or f"A_{tid}_{idx}").strip(),
                statement=stmt,
                parameter_name=param,
                assumed_value_or_range=val_range,
                sensitivity_threshold=str(item.get("sensitivity_threshold") or "").strip(),
                owner_agent=agent,
                status=NodeStatus.PROPOSED,
            )
        )

    claims: list[ClaimNode] = []
    for idx, item in enumerate(_dict_items(raw_delta, "claims"), start=1):
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        try:
            centrality = float(item.get("centrality", 0.5))
        except (TypeError, ValueError):
            centrality = 0.5
        claims.append(
            ClaimNode(
                id=str(item.get("id") or f"C_{tid}_{idx}").strip(),
                text=text,
                epistemic_tier=_coerce_tier(item.get("epistemic_tier")),
                supported_by=_coerce_str_list(item.get("supported_by")),
                owner_agent=agent,
                status=NodeStatus.PROPOSED,
                centrality=max(0.0, min(1.0, centrality)),
            )
        )

    decisions: list[DecisionNode] = []
    for idx, item in enumerate(_dict_items(raw_delta, "decisions"), start=1):
        action = str(item.get("action") or "").strip()
        if not action:
            continue
        decisions.append(
            DecisionNode(
                id=str(item.get("id") or f"D_{tid}_{idx}").strip(),
                action=action,
                rationale_ids=_coerce_str_list(item.get("rationale_ids")),
                depends_on=_coerce_str_list(item.get("depends_on")),
                conditional_on=_coerce_str_list(item.get("conditional_on")),
                owner_agent=agent,
                status=NodeStatus.PROPOSED,
            )
        )

    constraints: list[ConstraintNode] = []
    for idx, item in enumerate(_dict_items(raw_delta, "constraints"), start=1):
        desc = str(item.get("description") or "").strip()
        expr = str(item.get("expression_py") or "").strip()
        if not desc or not expr:
            continue
        constraints.append(
            ConstraintNode(
                id=str(item.get("id") or f"K_{tid}_{idx}").strip(),
                description=desc,
                expression_py=expr,
                bound_keys=_coerce_str_list(item.get("bound_keys")),
                owner_agent=agent,
                status=NodeStatus.PROPOSED,
            )
        )

    edges: list[GraphEdge] = []
    for item in _dict_items(raw_delta, "edges"):
        src = str(item.get("source_id") or "").strip()
        dst = str(item.get("target_id") or "").strip()
        if not src or not dst:
            continue
        edges.append(
            GraphEdge(
                source_id=src,
                target_id=dst,
                edge_type=_coerce_edge_type(item.get("edge_type")),
                reason=str(item.get("reason") or "").strip(),
            )
        )

    draft_text = str(
        payload.get("draft_text")
        or payload.get("final_answer")
        or payload.get("summary")
        or " ".join(c.text for c in claims)
        or " ".join(d.action for d in decisions)
    ).strip()

    delta = GraphDelta(
        agent_id=agent,
        task_id=tid,
        figures=figures,
        assumptions=assumptions,
        claims=claims,
        decisions=decisions,
        constraints=constraints,
        edges=edges,
    )
    return delta, draft_text


def _extract_tool_requests(payload: dict[str, Any] | None) -> list[tuple[str, dict[str, Any]]]:
    if not payload:
        return []
    requests: list[tuple[str, dict[str, Any]]] = []
    batch = payload.get("tool_calls")
    if isinstance(batch, list):
        for item in batch[:_MAX_BATCH_TOOLS]:
            if (
                isinstance(item, dict)
                and isinstance(item.get("tool"), str)
                and item["tool"].strip()
            ):
                raw_args = item.get("args") or item.get("arguments") or {}
                requests.append(
                    (item["tool"].strip(), dict(raw_args) if isinstance(raw_args, dict) else {})
                )
    if not requests and isinstance(payload.get("tool"), str) and payload["tool"].strip():
        raw_args = payload.get("args") or payload.get("arguments") or {}
        requests.append(
            (payload["tool"].strip(), dict(raw_args) if isinstance(raw_args, dict) else {})
        )
    return requests


class SpecialistRunner:
    """Executes one scoped `TaskNode` inside an isolated tool + ReAct + P2P loop."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        scadg: SCADGProtocol,
        bus: MessageBusProtocol,
        workspace: WorkspaceToolsProtocol,
        sandbox: SandboxProtocol,
        web: WebToolsProtocol,
        budget: BudgetGovernorProtocol,
        profile: ProfileSettings,
        *,
        run_id: str,
        workspace_enabled: bool = False,
        web_enabled: bool = False,
        max_turns: int | None = None,
    ) -> None:
        self._llm = llm
        self._scadg = scadg
        self._bus = bus
        self._ws = workspace
        self._sandbox = sandbox
        self._web = web
        self._budget = budget
        self._profile = profile
        self._run_id = run_id
        self._ws_enabled = workspace_enabled
        self._web_enabled = web_enabled
        self._max_turns = max(2, max_turns or (6 if profile.name == "low_mem" else 8))

    def _protocol_instructions(self, *, tools_allowed: bool) -> str:
        if not tools_allowed:
            return (
                f"FINAL TURN (tools disabled). Emit ONLY valid JSON matching:\n{_DELTA_SCHEMA_HINT}"
            )

        tools_doc: list[str] = ['- python_sandbox: {"code": "..."} (required for calculations)']
        if self._ws_enabled:
            tools_doc.extend(
                [
                    "- list_files: {}",
                    '- read_file: {"path": "...", "start_line": 1, "end_line": 200}',
                    '- search_files: {"pattern": "..."}',
                    '- stage_file_edit: {"path": "...", "new_content": "..."}',
                ]
            )
        if self._web_enabled:
            tools_doc.extend(['- web_search: {"query": "..."}', '- web_fetch: {"url": "..."}'])
        if self._profile.enable_query_peer:
            tools_doc.append(
                '- query_peer: {"to_agent": "spec_#", "question": "...", "ref_node_ids": []}'
            )
        tools_doc.extend(
            [
                '- share_evidence: {"to_agent": "spec_#", "ref_node_ids": [...], "payload": "..."}',
                '- flag_conflict: {"to_agent": "spec_#", "ref_node_ids": [...], "payload": "..."}',
            ]
        )
        return (
            "TOOL PROTOCOL:\n"
            'Call tools with single `{"tool": "...", "args": {...}}` or batched '
            '`{"tool_calls": [{"tool": "...", "args": {...}}]}`:\n'
            + "\n".join(tools_doc)
            + f"\nWhen finished, return ONLY JSON:\n{_DELTA_SCHEMA_HINT}"
        )

    async def _drain_inbox(self, agent_id: str) -> list[str]:
        notices: list[str] = []
        while True:
            env = await self._bus.receive(agent_id, timeout=0.0)
            if env is None:
                break
            if env.intent == MessageIntent.QUERY_PEER:
                summary = await self._scadg.lookup_entity_summary(
                    agent_id, env.ref_node_ids or None
                )
                await self._bus.reply(env, summary or "No committed findings yet.")
            notices.append(
                f"[{env.intent.value} from {env.from_agent} refs={env.ref_node_ids}]: {env.payload}"
            )
        return notices

    async def _dispatch_single_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        agent_id: str,
    ) -> str:
        try:
            if tool_name == "list_files":
                files = self._ws.list_files()
                return json.dumps({"files": files[:150], "total": len(files)})
            if tool_name == "read_file":
                ev, excerpt = self._ws.read_file(
                    str(args.get("path", "")),
                    start_line=int(args.get("start_line", 1) or 1),
                    end_line=int(args.get("end_line", 200) or 200),
                )
                flush_fn = getattr(self._ws, "flush_pending_commits", None)
                if callable(flush_fn):
                    await flush_fn()  # type: ignore[misc] # reason: optional flush helper on WorkspaceTools
                return f"[Evidence {ev.id} | {ev.locator}]\n{excerpt}"
            if tool_name == "search_files":
                return json.dumps(
                    {"matches": self._ws.search_files(str(args.get("pattern", "")))[:80]}
                )
            if tool_name == "stage_file_edit":
                patch = self._ws.stage_file_edit(
                    agent_id,
                    str(args.get("path", "")),
                    str(args.get("new_content", "")),
                )
                return json.dumps(
                    {
                        "staged": True,
                        "patch_id": patch.patch_id,
                        "relative_path": patch.relative_path,
                    }
                )
            if tool_name == "python_sandbox":
                jail_root = getattr(self._ws, "jail_root", None)
                ev, res = await self._sandbox.execute(
                    str(args.get("code", "")),
                    self._scadg,
                    agent_id,
                    ro_workspace=jail_root,
                )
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
                ev, text = await self._web.web_search(str(args.get("query", "")), self._scadg)
                return f"[Evidence {ev.id}]\n{text}"
            if tool_name == "web_fetch":
                ev, text = await self._web.web_fetch(str(args.get("url", "")), self._scadg)
                return f"[Evidence {ev.id} | {ev.url}]\n{text}"
            if tool_name == "query_peer":
                to_agent = str(args.get("to_agent", "")).strip()
                question = str(args.get("question", "")).strip()
                refs = _coerce_str_list(args.get("ref_node_ids"))
                reply = await self._bus.query_peer(agent_id, to_agent, question, refs or None)
                if reply is None:
                    return f"No peer response from '{to_agent}' (disabled, exited, or timed out)."
                return f"[Peer Reply from {reply.from_agent}]: {reply.payload}"
            if tool_name in {"share_evidence", "flag_conflict"}:
                intent = (
                    MessageIntent.SHARE_EVIDENCE
                    if tool_name == "share_evidence"
                    else MessageIntent.FLAG_CONFLICT
                )
                to_agent = str(args.get("to_agent", "")).strip()
                ok = await self._bus.send(
                    PeerEnvelope(
                        msg_id=f"msg_{uuid.uuid4().hex[:10]}",
                        run_id=self._run_id,
                        from_agent=agent_id,
                        to_agent=to_agent,
                        intent=intent,
                        priority=4 if intent == MessageIntent.SHARE_EVIDENCE else 2,
                        ref_node_ids=_coerce_str_list(args.get("ref_node_ids")),
                        payload=str(args.get("payload", "")),
                    )
                )
                return json.dumps({"sent": ok, "to_agent": to_agent, "intent": intent.value})
            return f"Error: unknown tool '{tool_name}'."
        except Exception as exc:
            return f"Tool error ({tool_name}): {type(exc).__name__}: {exc}"

    async def execute_task(
        self,
        task: TaskNode,
        static_prefix: str,
        brief: str,
    ) -> SpecialistResult:
        """Run the bounded ReAct + P2P loop for `task`, returning its coerced `GraphDelta`."""
        agent_id = task.assigned_agent
        messages: list[dict[str, str]] = [
            {"role": "system", "content": static_prefix},
            {
                "role": "user",
                "content": f"{brief}\n\n{self._protocol_instructions(tools_allowed=True)}",
            },
        ]

        last_thinking: str | None = None
        last_logprobs: list[dict[str, Any]] | None = None
        last_payload: dict[str, Any] = {}
        last_text = ""
        turns_used = 0

        for turn in range(self._max_turns):
            rem_fn = getattr(self._budget, "remaining_calls", None)
            rem_calls = rem_fn() if callable(rem_fn) else None
            low_calls = isinstance(rem_calls, int) and rem_calls <= 2
            final_turn = (turn + 1 >= self._max_turns) or low_calls
            t_mode = (
                "off" if final_turn else ("low" if self._budget.is_degraded_mode() else "default")
            )
            if final_turn and turn > 0:
                messages[-1]["content"] += f"\n\n{self._protocol_instructions(tools_allowed=False)}"

            resp, parsed = await self._llm.complete_json_with_repair(
                messages,
                max_tokens=self._profile.max_output_tokens_reasoning,
                thinking_mode=t_mode,
            )
            self._budget.record_call(resp.input_tokens, resp.output_tokens)
            turns_used += 1
            last_thinking = resp.thinking or parsed.thinking or last_thinking
            last_logprobs = resp.logprobs or last_logprobs
            last_text = resp.text

            payload = parsed.payload if isinstance(parsed.payload, dict) else None
            if payload is None:
                fallback = extract_thought_and_payload(resp)
                payload = fallback.payload if isinstance(fallback.payload, dict) else None

            tool_reqs = [] if final_turn else _extract_tool_requests(payload)
            if tool_reqs:
                obs_parts: list[str] = []
                for tool_name, tool_args in tool_reqs:
                    obs = await self._dispatch_single_tool(tool_name, tool_args, agent_id)
                    obs_parts.append(f"TOOL_RESULT ({tool_name}):\n{obs}")
                inbox_msgs = await self._drain_inbox(agent_id)
                if inbox_msgs:
                    obs_parts.append("INBOX_MESSAGES:\n" + "\n".join(inbox_msgs))
                messages.append(
                    {"role": "assistant", "content": resp.text or parsed.reasoning or "{}"}
                )
                messages.append({"role": "user", "content": "\n\n".join(obs_parts)})
                if self._budget.exhausted():
                    break
                continue

            if payload is not None:
                last_payload = payload
            else:
                last_payload = {"draft_text": last_text}
            break

        inbox_left = await self._drain_inbox(agent_id)
        if inbox_left and not last_payload:
            last_payload = {"draft_text": last_text}

        delta, draft_text = _coerce_delta(last_payload, task)
        return SpecialistResult(
            task_id=task.task_id,
            agent_id=agent_id,
            delta=delta,
            draft_text=draft_text,
            thinking=last_thinking,
            logprobs=last_logprobs,
            turns_used=turns_used,
        )


__all__ = ["SpecialistResult", "SpecialistRunner"]
