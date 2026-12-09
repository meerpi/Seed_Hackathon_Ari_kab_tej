"""Context-quarantined Specialist Actor with batched tools, P2P fast-path, and flat delta coercion."""

from __future__ import annotations

import ast
import asyncio
import builtins
import json
import keyword
import math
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
    EvidenceNode,
    EvidenceSourceType,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphEdge,
    LLMResponse,
    MessageIntent,
    NodeStatus,
    PeerEnvelope,
    StrictModel,
    TaskNode,
)
from chain_of_command.graph.projector import split_static_prefix_messages
from chain_of_command.llm.parser import extract_thought_and_payload
from chain_of_command.numeric import sanitize_python_constraint_expr
from chain_of_command.tools.workspace import WorkspaceTools

_MAX_BATCH_TOOLS = 6
_RESERVED_PREBIND_NAMES: frozenset[str] = frozenset(dir(builtins)) | {"math", "sp", "sympy"}
_FLOAT_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_AT_ID_RE = re.compile(r"^@([A-Za-z0-9_.\-]+)$")
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)(?::([^}]+))?\s*\}\}")
_SCALAR_TOKEN_RE = re.compile(
    r"(?<![A-Za-z\d.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:[ \t]*(%|(?:percent|thousand|million|billion|trillion|[kmbt])\b))?",
    re.IGNORECASE,
)
_SCALE_FACTORS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "trillion": 1e12,
}
_UNIVERSAL_OPERANDS: frozenset[float] = frozenset(
    {
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        7.0,
        10.0,
        12.0,
        24.0,
        30.0,
        52.0,
        60.0,
        100.0,
        365.0,
        366.0,
        1000.0,
        1024.0,
        3600.0,
        8760.0,
        86400.0,
    }
)
_NON_NUMERIC_UNITS: frozenset[str] = frozenset(
    {"qualitative", "boolean", "bool", "text", "string", "none", "n/a", "na"}
)
_COMPUTED_SENTINEL = "__COC_COMPUTED__="
_DELTA_SCHEMA_HINT = (
    '{"compute": {"var": "optional_python_expr"}, '
    '"draft_text": "1-3 concise sentences summarizing verified findings (Synthesizer writes final brief; may use {{var}})", "delta": {'
    '"figures": [{"id": "F_<TASK>_1", "entity": "...", "metric": "...", "value": 0.0, "expr": "optional_var_or_py_expr", '
    '"raw_text": "...", "unit": "...", "origin": "FILE|COMPUTED|PROMPT|WEB|STANDARD_CONSTANT|ASSUMPTION", '
    '"source_ids": ["exact_evidence_or_prompt_id_without_at"]}], '
    '"assumptions": [{"id": "A_<TASK>_1", "statement": "...", "parameter_name": "...", "assumed_value_or_range": "...", "sensitivity_threshold": "..."}], '
    '"claims": [{"id": "C_<TASK>_1", "text": "...", "epistemic_tier": "PROMPT_FACT|SOURCE_VERIFIED|COMPUTED|DERIVED|EXPLICIT_ASSUMPTION|PARAMETRIC_PROPOSED|KNOWLEDGE_GAP", "supported_by": ["E_...", "F_<TASK>_1"]}], '
    '"decisions": [{"id": "D_<TASK>_1", "action": "...", "rationale_ids": ["C_<TASK>_1"], "depends_on": []}], '
    '"constraints": [{"id": "K_<TASK>_1", "description": "...", "expression_py": "...", "bound_keys": []}], '
    '"edges": []}}\n'
    "Grounding & compactness rules: Prefix EVERY new node ID with your TASK_ID (F_T1_1, A_T2_1, C_T3_1) and stay strictly in TASK scope. "
    "Omit empty arrays and omit 'edges' except for SUPERSEDES or CONTRADICTS (SCADG auto-links source_ids/supported_by). "
    "Put ONLY numeric quantities in delta.figures (put qualitative/boolean facts in delta.claims). "
    "For direct 1-turn math when conclusions don't branch on unknown outcomes, put formulas in top-level 'compute' + figure 'expr' and '{{var}}' in prose/claims (Python evaluates & grounds them automatically). "
    "Every empirical or proposed numeric value in draft_text/claims MUST appear in delta.figures or delta.assumptions with non-empty source_ids (no '@'): "
    "prompt values -> origin=PROMPT citing P*; file values -> origin=FILE citing E_file_*; "
    "sandbox outputs (including derived policy sums/margins) -> origin=COMPUTED citing E_sbx_*; "
    "proposed policy/design parameters not given in the prompt (e.g., retry delays, multipliers, TTLs, thresholds) -> declare in delta.assumptions with sensitivity_threshold, "
    "and cite their A* ID in assumption-dependent claims. Constraints require valid Python boolean expression_py."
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
    text = str(raw if raw not in (None, "") else raw_text).replace(",", "")
    match = _FLOAT_NUM_RE.search(text)
    if match is None:
        return 0.0
    try:
        return float(match.group(0))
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


def _format_computed_num(val: float, fmt: str | None = None) -> str:
    if fmt:
        try:
            return format(val, fmt)
        except ValueError:
            pass
    if float(val).is_integer() and abs(val) < 1e15:
        return f"{int(val):,}" if abs(val) >= 1000 else str(int(val))
    return f"{val:.6g}"


def _extract_pure_math_expr(raw_text: str) -> str | None:
    """Extract a pure arithmetic expression from raw_text like '(1 - 0.9995) * 43200 = 21.6'."""
    text = raw_text.strip()
    if "=" in text:
        text = text.split("=", 1)[0].strip()
    if not any(op in text for op in ("+", "-", "*", "/")):
        return None
    candidate = text.replace(",", "").replace("^", "**")
    if not re.fullmatch(r"[\d.\s+\-*/()]+", candidate):
        return None
    try:
        tree = ast.parse(candidate, mode="eval").body
    except SyntaxError:
        return None
    if not any(isinstance(n, ast.BinOp) for n in ast.walk(tree)):
        return None
    return candidate


def _collect_grounded_scalars(texts: list[str], existing_values: list[float]) -> list[float]:
    allowed: list[float] = list(_UNIVERSAL_OPERANDS)
    allowed.extend(existing_values)
    for text in texts:
        for m in _SCALAR_TOKEN_RE.finditer(text):
            try:
                val = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            allowed.append(val)
            tail = (m.group(2) or "").strip().lower()
            if tail in {"%", "percent"}:
                frac = val / 100.0
                allowed.extend((frac, 1.0 + frac, 1.0 - frac))
            elif tail in _SCALE_FACTORS:
                allowed.append(val * _SCALE_FACTORS[tail])
    return allowed


def _operands_grounded(expr: str, allowed_scalars: list[float]) -> bool:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
        ):
            lit = float(node.value)
            if not any(
                math.isclose(lit, ref, rel_tol=1e-4, abs_tol=1e-6) for ref in allowed_scalars
            ):
                return False
    return True


def _coerce_delta(payload: dict[str, Any], task: TaskNode) -> tuple[GraphDelta, str]:
    """Coerce small-model JSON delta emissions deterministically into valid `GraphDelta`."""
    nested = payload.get("delta")
    raw_delta: dict[str, Any] = nested if isinstance(nested, dict) else payload
    agent = task.assigned_agent
    tid = task.task_id

    figures: list[FigureNode] = []
    promoted_claims: list[ClaimNode] = []
    for idx, item in enumerate(_dict_items(raw_delta, "figures"), start=1):
        raw_val = item.get("value")
        raw_text = str(item.get("raw_text") or ("" if raw_val is None else raw_val) or "0").strip()
        unit = str(item.get("unit") or "").strip()
        src_ids = _coerce_ref_ids(
            item, "source_ids", "evidence_ids", "sources", "source_id", "evidence_id"
        )
        has_numeric_value = (
            (isinstance(raw_val, int | float) and not isinstance(raw_val, bool))
            or (raw_val is not None and _FLOAT_NUM_RE.search(str(raw_val)) is not None)
            or (_FLOAT_NUM_RE.search(raw_text) is not None)
        )
        if unit.lower() in _NON_NUMERIC_UNITS or not has_numeric_value:
            # Qualitative/boolean entries belong in claims, not coerced into bogus 0.0 figures.
            if raw_text and raw_text != "0":
                promoted_claims.append(
                    ClaimNode(
                        id=str(item.get("id") or f"C_{tid}_fig_{idx}").strip(),
                        text=raw_text,
                        epistemic_tier=(
                            EpistemicTier.SOURCE_VERIFIED
                            if src_ids
                            else EpistemicTier.PARAMETRIC_PROPOSED
                        ),
                        supported_by=src_ids,
                        owner_agent=agent,
                        status=NodeStatus.PROPOSED,
                    )
                )
            continue
        figures.append(
            FigureNode(
                id=str(item.get("id") or f"F_{tid}_{idx}").strip(),
                entity=str(item.get("entity") or "entity").strip(),
                metric=str(item.get("metric") or "metric").strip(),
                value=_coerce_float(raw_val, raw_text),
                raw_text=raw_text,
                unit=unit,
                denominator=str(item.get("denominator") or "total").strip(),
                time_scope=str(item.get("time_scope") or "unspecified").strip(),
                origin=_coerce_origin(item.get("origin")),
                source_ids=src_ids,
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

    claims: list[ClaimNode] = list(promoted_claims)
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
        expr = sanitize_python_constraint_expr(item.get("expression_py"))
        if not desc or expr is None:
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


def _parse_single_tool_item(item: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    raw_fn = item.get("function") if isinstance(item.get("function"), dict) else None
    raw_name = (
        item.get("tool")
        or item.get("tool_name")
        or item.get("name")
        or item.get("action")
        or (raw_fn.get("name") if raw_fn else None)
    )
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    raw_args = (
        item.get("args")
        if item.get("args") is not None
        else (
            item.get("arguments")
            if item.get("arguments") is not None
            else (
                item.get("input")
                if item.get("input") is not None
                else (
                    item.get("params")
                    if item.get("params") is not None
                    else (raw_fn.get("arguments") if raw_fn else {})
                )
            )
        )
    )
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            raw_args = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            raw_args = {}
    return raw_name.strip(), dict(raw_args) if isinstance(raw_args, dict) else {}


def _extract_tool_requests(payload: dict[str, Any] | None) -> list[tuple[str, dict[str, Any]]]:
    if not payload:
        return []
    requests: list[tuple[str, dict[str, Any]]] = []
    batch = payload.get("tool_calls") or payload.get("tools")
    if isinstance(batch, list):
        for item in batch[:_MAX_BATCH_TOOLS]:
            if isinstance(item, dict):
                parsed_item = _parse_single_tool_item(item)
                if parsed_item is not None:
                    requests.append(parsed_item)
    if not requests:
        # Guard: avoid confusing a DecisionNode-only payload that happens to carry `action`
        # with a tool invocation unless it also omits delta keys or matches a real tool name.
        known_tools = {
            "python_sandbox",
            "list_files",
            "read_file",
            "search_files",
            "stage_file_edit",
            "web_search",
            "web_fetch",
            "query_peer",
            "share_evidence",
            "flag_conflict",
        }
        parsed_single = _parse_single_tool_item(payload)
        if parsed_single is not None and (
            isinstance(payload.get("tool"), str)
            or isinstance(payload.get("tool_name"), str)
            or parsed_single[0] in known_tools
        ):
            requests.append(parsed_single)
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
        self._max_turns = max(2, max_turns or (4 if profile.name == "low_mem" else 5))

    def _protocol_instructions(self, *, tools_allowed: bool) -> str:
        if not tools_allowed:
            return (
                f"FINAL TURN (tools disabled). Emit ONLY valid JSON matching:\n{_DELTA_SCHEMA_HINT}"
            )

        sbx_doc = (
            '- python_sandbox: {"code": "..."} (required for calculations & verifying staged edits; '
            "import modules directly from WORKSPACE_DIR or open(WORKSPACE_DIR + '/<relpath>') and run pure-Python "
            "assert/try-except checks — external CLI commands and test runners are unavailable in sandbox)"
            if self._ws_enabled
            else '- python_sandbox: {"code": "..."} (required for calculations; optional in BUILD mode unless verifying math)'
        )
        tools_doc: list[str] = [sbx_doc]
        if self._ws_enabled:
            tools_doc.extend(
                [
                    "- list_files: {}",
                    '- read_file: {"path": "...", "start_line": 1, "end_line": 200}',
                    '- search_files: {"pattern": "..."} (returns matching lines and a verifiable evidence_id)',
                    '- stage_file_edit: {"path": "...", "new_content": "..."} '
                    "(required whenever the task asks to create/update a file; prose alone does not edit disk)",
                ]
            )
        if self._web_enabled:
            tools_doc.extend(
                [
                    '- web_search: {"query": "..."}',
                    '- web_fetch: {"url": "..."} (required before citing prompt URLs or external docs)',
                ]
            )
        if self._profile.enable_query_peer:
            tools_doc.append(
                '- query_peer: {"to_agent": "spec_#", "question": "...", "ref_node_ids": []} '
                "(check a Peer Specialist's SCADG findings or ask an active peer)"
            )
        tools_doc.extend(
            [
                '- share_evidence: {"to_agent": "spec_#", "ref_node_ids": [...], "payload": "..."} '
                "(proactively send key verified Evidence/Figure IDs to a coupled Peer Specialist)",
                '- flag_conflict: {"to_agent": "spec_#", "ref_node_ids": [...], "payload": "..."} '
                "(alert a Peer Specialist if their assumptions or figures conflict with yours)",
            ]
        )
        ws_tool_rule = (
            "While reading or editing workspace files, respond ONLY with tool JSON "
            '(`{"tool_calls": [...]}`) — never submit a `delta`/`draft_text` stating '
            "you plan or need to read or edit files.\n"
            if self._ws_enabled
            else ""
        )
        return (
            "TOOL PROTOCOL:\n"
            'Call tools with single `{"tool": "...", "args": {...}}` or batched '
            '`{"tool_calls": [{"tool": "...", "args": {...}}]}`:\n'
            + "\n".join(tools_doc)
            + f"\n{ws_tool_rule}When finished, return ONLY JSON:\n{_DELTA_SCHEMA_HINT}"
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
        *,
        task_id: str = "",
    ) -> str:
        try:
            if tool_name == "list_files":
                files = await asyncio.to_thread(self._ws.list_files)
                return json.dumps({"files": files[:150], "total": len(files)})
            if tool_name == "read_file":
                ev, excerpt = await asyncio.to_thread(
                    self._ws.read_file,
                    str(args.get("path", "")),
                    start_line=int(args.get("start_line", 1) or 1),
                    end_line=int(args.get("end_line", 200) or 200),
                )
                flush_fn = getattr(self._ws, "flush_pending_commits", None)
                if callable(flush_fn):
                    await flush_fn()  # type: ignore[misc] # reason: optional flush helper on WorkspaceTools
                return f"[Evidence {ev.id} | {ev.locator}]\n{excerpt}"
            if tool_name == "search_files":
                pattern = str(args.get("pattern", ""))
                hits = (await asyncio.to_thread(self._ws.search_files, pattern))[:80]
                ev = EvidenceNode(
                    id=f"E_search_{uuid.uuid4().hex[:8]}",
                    source_type=EvidenceSourceType.FILE,
                    locator=f"search:{pattern[:80]}",
                    quote_or_stdout=(
                        "\n".join(hits)
                        if hits
                        else f"0 matches in workspace for pattern {pattern!r}."
                    ),
                    owner_agent=agent_id,
                    verified=True,
                )
                await self._scadg.commit_delta(
                    GraphDelta(agent_id=agent_id, task_id=task_id or agent_id, evidence=[ev])
                )
                return json.dumps({"evidence_id": ev.id, "matches": hits})
            if tool_name == "stage_file_edit":
                edit_path = str(args.get("path", "")).strip()
                if not edit_path:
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
                    self._ws.stage_file_edit,
                    agent_id,
                    edit_path,
                    str(raw_content),
                )
                return json.dumps(
                    {
                        "staged": True,
                        "patch_id": patch.patch_id,
                        "relative_path": patch.relative_path,
                        "note": (
                            "Staged in memory (applied atomically after verification). Do NOT call "
                            "read_file to verify staged edits—read_file always shows pre-edit disk. "
                            "Verify staged code via python_sandbox or proceed to submit; cite patch_id directly."
                        ),
                    }
                )
            if tool_name == "python_sandbox":
                code_str = str(
                    args.get("code")
                    or args.get("script")
                    or args.get("python_code")
                    or args.get("source")
                    or ""
                ).strip()
                if not code_str:
                    return (
                        "Tool error (python_sandbox): missing required non-empty 'code' argument. "
                        'Pass {"tool": "python_sandbox", "args": {"code": "print(...)"}}.'
                    )
                ro_ws = (
                    await asyncio.to_thread(self._ws.overlay_dir, self._run_id)
                    if isinstance(self._ws, WorkspaceTools) and self._ws.staged_patches
                    else getattr(self._ws, "jail_root", None)
                )
                ev, res = await self._sandbox.execute(
                    code_str,
                    self._scadg,
                    agent_id,
                    ro_workspace=ro_ws,
                )
                out_payload: dict[str, Any] = {
                    "evidence_id": ev.id,
                    "ok": res.ok,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                    "error": res.error,
                }
                if (
                    not res.ok
                    and self._ws_enabled
                    and any(
                        tok in (res.error or "").lower()
                        for tok in (
                            "blocked import",
                            "process execution",
                            "pytest",
                            "filenotfounderror",
                        )
                    )
                ):
                    out_payload["hint"] = (
                        "Shell/CLI runners are disabled in sandbox and cwd is a scratch dir. "
                        "Verify staged modules directly in pure Python via `from <module> import ...` "
                        "or `open(WORKSPACE_DIR + '/<relpath>')` with assert / try-except."
                    )
                return json.dumps(out_payload)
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

    async def _hydrate_computed_payload(
        self,
        payload: dict[str, Any],
        task: TaskNode,
        *,
        allow_retry: bool,
    ) -> tuple[dict[str, Any], str | None]:
        """Execute inline `compute`/figure `expr` and grounded formula raw_text in one sandbox call."""
        compute_raw = payload.get("compute")
        compute_items: list[tuple[str, str]] = []
        if isinstance(compute_raw, dict):
            for key, expr in compute_raw.items():
                k = str(key).strip()
                e = str(expr or "").strip()
                if k.isidentifier() and e:
                    compute_items.append((k, e))

        nested = payload.get("delta") if isinstance(payload.get("delta"), dict) else payload
        raw_figs_val = nested.get("figures") if isinstance(nested, dict) else None
        raw_figs_list: list[Any] = raw_figs_val if isinstance(raw_figs_val, list) else []

        # Build grounded scalar allowlist lazily only when a figure has an inline formula lacking E_sbx_*.
        allowed_scalars: list[float] | None = None
        fig_jobs: list[tuple[int, str, str, bool]] = []  # (fig_idx, var_name, expr, is_explicit)
        for idx, item in enumerate(raw_figs_list):
            if not isinstance(item, dict):
                continue
            explicit_expr = str(item.get("expr") or "").strip()
            srcs = _coerce_ref_ids(
                item, "source_ids", "evidence_ids", "sources", "source_id", "evidence_id"
            )
            has_sbx = any(s.startswith(("E_sbx_", "E_batch_")) for s in srcs)
            if explicit_expr:
                if tmpl_m := _PLACEHOLDER_RE.fullmatch(explicit_expr):
                    explicit_expr = tmpl_m.group(1)
                if has_sbx:
                    try:
                        ast.parse(explicit_expr, mode="eval")
                    except SyntaxError:
                        continue
                fig_jobs.append((idx, f"_coc_f_{idx}", explicit_expr, True))
                continue
            if has_sbx:
                continue
            auto_expr = _extract_pure_math_expr(str(item.get("raw_text") or ""))
            if not auto_expr:
                continue
            if allowed_scalars is None:
                snap = self._scadg.get_snapshot()
                texts = [pf.quote for pf in snap.prompt_facts if pf.quote]
                texts.extend(
                    ev.quote_or_stdout for ev in snap.evidence if ev.verified and ev.quote_or_stdout
                )
                texts.extend(
                    f"{a.assumed_value_or_range} {a.statement}"
                    for a in snap.assumptions
                    if a.status
                    not in {NodeStatus.REJECTED, NodeStatus.SUPERSEDED, NodeStatus.STALE}
                )
                for raw_a in _dict_items(nested, "assumptions") if isinstance(nested, dict) else ():
                    texts.append(
                        f"{raw_a.get('assumed_value_or_range', '')} {raw_a.get('statement', '')}"
                    )
                existing_vals = [
                    float(f.value)
                    for f in snap.figures
                    if f.status
                    not in {NodeStatus.REJECTED, NodeStatus.SUPERSEDED, NodeStatus.STALE}
                ]
                allowed_scalars = _collect_grounded_scalars(texts, existing_vals)
            if _operands_grounded(auto_expr, allowed_scalars):
                fig_jobs.append((idx, f"_coc_f_{idx}", auto_expr, False))
                raw_val = item.get("value")
                if isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
                    allowed_scalars.append(float(raw_val))

        if not compute_items and not fig_jobs:
            return payload, None

        all_exprs = [e for _, e in compute_items] + [e for _, _, e, _ in fig_jobs]
        code_lines: list[str] = ["import json as _coc_json, math as _coc_math"]
        if any(re.search(r"\bmath\.", expr) for expr in all_exprs):
            code_lines.append("math = _coc_math")
        if any(re.search(r"\b(?:sp|sympy)\b", expr) for expr in all_exprs):
            code_lines.append("import sympy\nsp = sympy")
        declared_compute_keys = {k for k, _ in compute_items}
        prebound: dict[str, float] = {}
        ambiguous_prebound: set[str] = set()

        def _register_prebind(keys: tuple[Any, ...], fval: float) -> None:
            for key_cand in keys:
                k = str(key_cand or "").strip()
                if (
                    not k.isidentifier()
                    or keyword.iskeyword(k)
                    or k in declared_compute_keys
                    or k in _RESERVED_PREBIND_NAMES
                    or k in ambiguous_prebound
                ):
                    continue
                if k in prebound and not math.isclose(prebound[k], fval):
                    ambiguous_prebound.add(k)
                    prebound.pop(k, None)
                else:
                    prebound[k] = fval

        snap_for_bind = self._scadg.get_snapshot()
        for existing_fig in snap_for_bind.figures:
            if existing_fig.status in {
                NodeStatus.REJECTED,
                NodeStatus.SUPERSEDED,
                NodeStatus.STALE,
            }:
                continue
            fval = float(existing_fig.value)
            if math.isfinite(fval):
                _register_prebind((existing_fig.id, existing_fig.metric, existing_fig.entity), fval)
        for item in raw_figs_list:
            if not isinstance(item, dict):
                continue
            raw_v = item.get("value")
            if not isinstance(raw_v, int | float) or isinstance(raw_v, bool):
                continue
            fval = float(raw_v)
            if math.isfinite(fval):
                _register_prebind((item.get("id"), item.get("metric"), item.get("entity")), fval)
        for k, fval in prebound.items():
            code_lines.append(f"{k} = {repr(fval)}")
        var_names: list[str] = []
        for var, expr in compute_items:
            code_lines.append(f"{var} = ({expr})")
            code_lines.append(f"print({var!r}, '=', {var})")
            var_names.append(var)
        for idx, vname, expr, _is_explicit in fig_jobs:
            fig_item = raw_figs_list[idx]
            fid = str(
                (fig_item.get("id") if isinstance(fig_item, dict) else None)
                or f"F_{task.task_id}_{idx + 1}"
            ).strip()
            code_lines.append(f"{vname} = ({expr})")
            if fid.isidentifier():
                code_lines.append(f"{fid} = {vname}")
            code_lines.append(f"print({fid!r}, '=', {vname})")
            var_names.append(vname)
        code_lines.append(
            "_coc_vals = {}\n"
            f"for _k in {repr(var_names)}:\n"
            "    _v = globals().get(_k)\n"
            "    if isinstance(_v, bool):\n"
            "        continue\n"
            "    try:\n"
            "        _fv = float(_v)\n"
            "    except (TypeError, ValueError):\n"
            "        continue\n"
            "    if _coc_math.isfinite(_fv):\n"
            "        _coc_vals[_k] = _fv"
        )
        code_lines.append(f"print({_COMPUTED_SENTINEL!r} + _coc_json.dumps(_coc_vals))")

        ro_ws = (
            await asyncio.to_thread(self._ws.overlay_dir, self._run_id)
            if isinstance(self._ws, WorkspaceTools) and self._ws.staged_patches
            else getattr(self._ws, "jail_root", None)
        )
        ev, res = await self._sandbox.execute(
            "\n".join(code_lines),
            self._scadg,
            task.assigned_agent,
            ro_workspace=ro_ws,
        )
        if not res.ok:
            if allow_retry:
                return (
                    payload,
                    f"TOOL_RESULT (compute):\nPython compute failed ({ev.id}): "
                    f"{res.error or res.stderr.strip()[:300]}. Fix the formula and re-submit valid JSON.",
                )
            return payload, None

        computed: dict[str, float] | None = None
        for line in res.stdout.splitlines():
            if line.startswith(_COMPUTED_SENTINEL):
                try:
                    loaded = json.loads(line[len(_COMPUTED_SENTINEL) :])
                    if isinstance(loaded, dict):
                        computed = {
                            str(k): float(v)
                            for k, v in loaded.items()
                            if isinstance(v, int | float)
                        }
                except ValueError:
                    computed = None
                break
        if not computed:
            return payload, None

        hydrated: dict[str, Any] = json.loads(json.dumps(payload))
        h_nested = hydrated.get("delta") if isinstance(hydrated.get("delta"), dict) else hydrated
        h_figs_val = h_nested.get("figures") if isinstance(h_nested, dict) else None
        h_figs: list[Any] = h_figs_val if isinstance(h_figs_val, list) else []
        env: dict[str, float] = {k: v for k, v in computed.items() if not k.startswith("_coc_f_")}
        mismatches: list[str] = []
        wrong_to_right: list[tuple[str, str, bool]] = []

        for idx, vname, expr, is_explicit in fig_jobs:
            if vname not in computed or idx >= len(h_figs) or not isinstance(h_figs[idx], dict):
                continue
            exact_val = computed[vname]
            item = h_figs[idx]
            fid = str(item.get("id") or f"F_{task.task_id}_{idx + 1}").strip()
            env[fid] = exact_val
            fig_mismatched = False
            if not is_explicit:
                old_val = item.get("value")
                if isinstance(old_val, int | float) and not isinstance(old_val, bool):
                    old_f = float(old_val)
                    if not math.isclose(old_f, exact_val, rel_tol=1e-3, abs_tol=1e-6):
                        fig_mismatched = True
                        mismatches.append(
                            f"{fid}: formula '{expr}' = {_format_computed_num(exact_val)} (you wrote {old_val})"
                        )
                        raw_old = str(int(old_f)) if old_f.is_integer() else str(old_val)
                        is_small = (old_f.is_integer() and -12.0 <= old_f <= 12.0) or len(
                            raw_old.lstrip("-")
                        ) <= 1
                        wrong_to_right.append(
                            (_format_computed_num(old_f), _format_computed_num(exact_val), is_small)
                        )
                        wrong_to_right.append((raw_old, _format_computed_num(exact_val), is_small))
            unit = str(item.get("unit") or "").strip()
            item["value"] = exact_val
            if is_explicit or not item.get("raw_text") or fig_mismatched:
                item["raw_text"] = f"{_format_computed_num(exact_val)} {unit}".strip()
            item["origin"] = FigureOrigin.COMPUTED.value
            srcs = _coerce_ref_ids(
                item, "source_ids", "evidence_ids", "sources", "source_id", "evidence_id"
            )
            if ev.id not in srcs:
                srcs.append(ev.id)
            item["source_ids"] = srcs

        # When LLM mental arithmetic disagreed with Python on a non-final turn, let it update conclusions too.
        if mismatches and allow_retry:
            return (
                payload,
                f"PYTHON_COMPUTE_MISMATCH (Evidence {ev.id}): "
                + "; ".join(mismatches)
                + f". Cite '{ev.id}' and re-emit your JSON delta using the exact Python values and updated conclusions.",
            )

        def _subst(text: str) -> str:
            out = _PLACEHOLDER_RE.sub(
                lambda m: (
                    _format_computed_num(env[m.group(1)], m.group(2))
                    if m.group(1) in env
                    else m.group(0)
                ),
                text,
            )
            for bad, good, small_guard in wrong_to_right:
                if bad and bad != good:

                    def _replace_match(
                        m: re.Match[str],
                        g: str = good,
                        guard_small: bool = small_guard,
                        cur_text: str = out,
                    ) -> str:
                        if guard_small and re.search(
                            r"(?:\b(?:phase|step|stage|tier|rule|section|option|level|task|part|chapter|item|figure|table|version)\s+|#\s*)$",
                            cur_text[: m.start()],
                            re.IGNORECASE,
                        ):
                            return m.group(0)
                        return g

                    out = re.sub(
                        rf"(?<![A-Za-z0-9_.])(?<!\d,){re.escape(bad)}(?![A-Za-z0-9_]|\.[A-Za-z0-9]|,\d)",
                        _replace_match,
                        out,
                    )
            return out

        for key in ("draft_text", "final_answer", "summary"):
            if isinstance(hydrated.get(key), str):
                hydrated[key] = _subst(hydrated[key])
        if isinstance(h_nested, dict):
            for cl in h_nested.get("claims") or ():
                if isinstance(cl, dict) and isinstance(cl.get("text"), str):
                    cl["text"] = _subst(cl["text"])
            for dec in h_nested.get("decisions") or ():
                if isinstance(dec, dict) and isinstance(dec.get("action"), str):
                    dec["action"] = _subst(dec["action"])
        return hydrated, None

    def _record_llm_call(self, resp: LLMResponse) -> None:
        self._budget.record_call(resp.input_tokens, resp.output_tokens)
        repair_calls = max(0, int(getattr(self._llm, "last_repair_calls", 0)))
        for _ in range(repair_calls):
            self._budget.record_call(0, 0)

    async def execute_task(
        self,
        task: TaskNode,
        static_prefix: str,
        brief: str,
    ) -> SpecialistResult:
        """Run the bounded ReAct + P2P loop for `task`, returning its coerced `GraphDelta`."""
        agent_id = task.assigned_agent
        rem_fn = getattr(self._budget, "remaining_calls", None)
        init_rem = rem_fn() if callable(rem_fn) else None
        first_turn_final = (1 >= self._max_turns) or (isinstance(init_rem, int) and init_rem <= 2)
        initial_inbox = await self._drain_inbox(agent_id)
        initial_user = (
            f"{brief}\n\n{self._protocol_instructions(tools_allowed=not first_turn_final)}"
        )
        if initial_inbox:
            initial_user += "\n\nINBOX_MESSAGES:\n" + "\n".join(initial_inbox)
        messages = split_static_prefix_messages(static_prefix, initial_user)

        last_thinking: str | None = None
        last_logprobs: list[dict[str, Any]] | None = None
        last_payload: dict[str, Any] = {}
        last_text = ""
        turns_used = 0
        is_build_task = "Mode: BUILD" in brief

        for turn in range(self._max_turns):
            rem_calls = rem_fn() if callable(rem_fn) else None
            low_calls = isinstance(rem_calls, int) and rem_calls <= 2
            final_turn = (turn + 1 >= self._max_turns) or low_calls
            t_mode = (
                "off"
                if final_turn
                else (
                    "low"
                    if (
                        is_build_task
                        or turn > 0
                        or task.rework_count > 0
                        or self._budget.is_degraded_mode()
                    )
                    else "default"
                )
            )
            if final_turn and turn > 0:
                messages[-1]["content"] += f"\n\n{self._protocol_instructions(tools_allowed=False)}"

            turn_max_tokens = (
                max(self._profile.max_output_tokens_reasoning, 4096)
                if (is_build_task and not self._ws_enabled and self._profile.name != "low_mem")
                else self._profile.max_output_tokens_reasoning
            )
            resp, parsed = await self._llm.complete_json_with_repair(
                messages,
                max_tokens=turn_max_tokens,
                thinking_mode=t_mode,
            )
            self._record_llm_call(resp)
            turns_used += 1
            last_thinking = resp.thinking or parsed.thinking or last_thinking
            last_logprobs = resp.logprobs or last_logprobs
            last_text = resp.text

            payload = parsed.payload if isinstance(parsed.payload, dict) else None
            if payload is None:
                fallback = extract_thought_and_payload(resp)
                payload = fallback.payload if isinstance(fallback.payload, dict) else None

            raw_tool_reqs = _extract_tool_requests(payload)
            tool_reqs = [] if final_turn else raw_tool_reqs
            if tool_reqs:
                if len(tool_reqs) > 1 and all(name != "stage_file_edit" for name, _ in tool_reqs):
                    results = await asyncio.gather(
                        *(
                            self._dispatch_single_tool(
                                tool_name, tool_args, agent_id, task_id=task.task_id
                            )
                            for tool_name, tool_args in tool_reqs
                        )
                    )
                    obs_parts = [
                        f"TOOL_RESULT ({tool_name}):\n{obs}"
                        for (tool_name, _), obs in zip(tool_reqs, results, strict=True)
                    ]
                else:
                    obs_parts = []
                    for tool_name, tool_args in tool_reqs:
                        obs = await self._dispatch_single_tool(
                            tool_name, tool_args, agent_id, task_id=task.task_id
                        )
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

            if payload is not None and not (final_turn and raw_tool_reqs):
                hydrated_payload, compute_feedback = await self._hydrate_computed_payload(
                    payload,
                    task,
                    allow_retry=(not final_turn and not self._budget.exhausted()),
                )
                if compute_feedback is not None:
                    messages.append(
                        {"role": "assistant", "content": resp.text or parsed.reasoning or "{}"}
                    )
                    messages.append({"role": "user", "content": compute_feedback})
                    continue
                last_payload = hydrated_payload
                malformed_json_blob = False
            else:
                malformed_json_blob = (
                    bool(final_turn and raw_tool_reqs)
                    or last_text.lstrip().startswith(("{", "```"))
                    or any(
                        tok in last_text
                        for tok in (
                            '"delta"',
                            '"claims"',
                            '"figures"',
                            '"tool_calls"',
                            '"centrality"',
                        )
                    )
                )
                last_payload = {} if malformed_json_blob else {"draft_text": last_text}

            # Guard against empty/truncated JSON emissions (or dropped rework deltas with zero SCADG nodes).
            probe_delta, probe_text = _coerce_delta(last_payload, task)
            has_delta_nodes = bool(
                probe_delta.figures
                or probe_delta.claims
                or probe_delta.assumptions
                or probe_delta.decisions
                or probe_delta.constraints
            )
            has_staged_patches = any(
                getattr(p, "agent_id", None) == task.assigned_agent
                for p in getattr(self._ws, "staged_patches", ())
            )
            has_file_evidence = (
                any(
                    ev.source_type == EvidenceSourceType.FILE
                    and (
                        ev.owner_agent == agent_id
                        or any(glob in ev.locator for glob in task.owner_globs)
                    )
                    for ev in self._scadg.get_snapshot().evidence
                )
                if self._ws_enabled and task.owner_globs and not has_staged_patches
                else True
            )
            needs_staged_edit = (
                self._ws_enabled
                and bool(task.owner_globs)
                and not has_staged_patches
                and (
                    "```" in probe_text
                    or any(glob in probe_text for glob in task.owner_globs)
                    or any("```" in c.text for c in probe_delta.claims)
                )
            )
            if needs_staged_edit and not final_turn and not self._budget.exhausted():
                messages.append(
                    {"role": "assistant", "content": resp.text or parsed.reasoning or "{}"}
                )
                staged_hint = (
                    "Workspace edit required: call `read_file` via "
                    '`{"tool_calls": [{"tool": "read_file", "args": {"path": "..."}}]}` first '
                    f"if needed to inspect files, then call `stage_file_edit` for {task.owner_globs} via "
                    '`{"tool": "stage_file_edit", "args": {"path": "...", "new_content": "..."}}` '
                    "before submitting your final JSON GraphDelta."
                    if not has_file_evidence and "```" not in probe_text
                    else "Workspace edit required: you emitted code or file changes in prose without "
                    f"calling `stage_file_edit` for {task.owner_globs}. Prose alone never writes "
                    "to disk. Call `stage_file_edit` now with "
                    '`{"tool": "stage_file_edit", "args": {"path": "...", "new_content": "..."}}` '
                    "before submitting your final JSON GraphDelta."
                )
                messages.append({"role": "user", "content": staged_hint})
                continue
            is_empty_submission = (
                malformed_json_blob
                or (not probe_text and not has_delta_nodes)
                or (task.rework_count > 0 and not has_delta_nodes and not has_staged_patches)
            )
            if is_empty_submission and not final_turn and not self._budget.exhausted():
                messages.append(
                    {"role": "assistant", "content": resp.text or parsed.reasoning or "{}"}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Empty or malformed submission rejected: you emitted neither tool calls nor a valid "
                            "GraphDelta with claims/figures/draft_text. Invoke the required tools now "
                            '(`{"tool_calls": [{"tool": "...", "args": {...}}]}`) or return a '
                            "populated single valid JSON GraphDelta (no markdown fences)."
                        ),
                    }
                )
                continue
            if is_empty_submission and final_turn and not self._budget.exhausted():
                # One compact think-off salvage pass so a single final-turn JSON error does not lose prior tool work.
                salvage_msgs = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Your final response was empty or unparseable JSON. Return ONLY a concise, valid "
                            f"JSON object matching:\n{_DELTA_SCHEMA_HINT}"
                        ),
                    },
                ]
                s_resp, s_parsed = await self._llm.complete_json_with_repair(
                    salvage_msgs,
                    max_tokens=self._profile.max_output_tokens_reasoning,
                    thinking_mode="off",
                )
                self._record_llm_call(s_resp)
                turns_used += 1
                s_payload = s_parsed.payload if isinstance(s_parsed.payload, dict) else None
                if s_payload is not None:
                    last_payload, _ = await self._hydrate_computed_payload(
                        s_payload, task, allow_retry=False
                    )
            break

        await self._drain_inbox(agent_id)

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
