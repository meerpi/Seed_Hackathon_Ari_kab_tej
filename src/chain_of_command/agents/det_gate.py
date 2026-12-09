"""Stage 3A Deterministic Gate: numeric/unit/denominator/URL/constraint/hesitation checks.

Owned by Lane 2 (Kabir). Implements `DeterministicGateProtocol` from `contracts.py` and
exposes `NumericMatcher` / `ExtractedQuantity` for symmetric post-hoc auditing (Lane 3).
Zero LLM calls, zero rubber-stamping.
"""

from __future__ import annotations

import ast
import asyncio
import json
import math
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chain_of_command.contracts import SandboxProtocol, WorkspaceToolsProtocol
from chain_of_command.graph.models import (
    CommitResult,
    DefectClass,
    EdgeType,
    EpistemicTier,
    EvidenceSourceType,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphSnapshot,
    HesitationFlag,
    NodeStatus,
    RejectionTicket,
    SandboxResult,
)
from chain_of_command.llm.parser import scan_thought_hesitation as _scan_claims_hesitation
from chain_of_command.numeric import (
    _FENCED_CODE_BLOCK_RE,
    ExtractedQuantity,
    NumericMatcher,
    is_universal_unit_constant,
    normalize_value_and_unit,
)
from chain_of_command.numeric import (
    CURRENCY_CODES as _CURRENCY_CODES,
)
from chain_of_command.numeric import (
    units_compatible as _units_compatible,
)

_INACTIVE_STATUSES: frozenset[NodeStatus] = frozenset(
    {
        NodeStatus.REJECTED,
        NodeStatus.SUPERSEDED,
        NodeStatus.STALE,
        NodeStatus.DISPUTED,
    }
)
_SMALL_LITERAL_WORDS: tuple[str, ...] = tuple(
    "zero one two three four five six seven eight nine ten eleven twelve".split()
)
_BUILD_FENCE_RE = re.compile(r"(?m)^[ \t]*```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)^[ \t]*```", re.DOTALL)
_CONCRETE_EV_REF_RE = re.compile(r"\bE_(?:sbx|file|web|fetch|search|batch|prompt)_[A-Za-z0-9_]+\b")


def _strip_fenced_blocks(text: str) -> str:
    return _FENCED_CODE_BLOCK_RE.sub(" ", text)


def _is_design_default_line(text: str, start: int, end: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    return "[design_default]" in text[line_start:line_end].lower()


def _check_code_artifact_syntax(lang: str, code: str, label: str) -> str | None:
    lower_lang = lang.strip().lower()
    if not code.strip():
        return None
    if lower_lang in {"py", "python"}:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return f"Python syntax error in {label} (line {exc.lineno or '?'}): {exc.msg}"
    elif lower_lang == "json":
        try:
            json.loads(code)
        except ValueError as exc:
            return f"JSON syntax error in {label}: {exc}"
    elif lower_lang in {"html", "htm"}:
        for tag in ("script", "style"):
            opens = len(re.findall(rf"(?i)<{tag}\b[^>]*>", code))
            closes = len(re.findall(rf"(?i)</{tag}\s*>", code))
            if opens != closes:
                return f"HTML tag mismatch in {label}: {opens} <{tag}> vs {closes} </{tag}>"
    return None


def _check_build_syntax_errors(text: str, staged_patches: Sequence[Any]) -> list[str]:
    errors: list[str] = []
    for idx, m in enumerate(_BUILD_FENCE_RE.finditer(text), start=1):
        err = _check_code_artifact_syntax(m.group(1), m.group(2), f"code block #{idx}")
        if err:
            errors.append(err)
    for patch in staged_patches:
        rel_path = str(getattr(patch, "relative_path", "") or "")
        ext = Path(rel_path).suffix.lstrip(".").lower()
        content = str(getattr(patch, "new_content", "") or "")
        err = _check_code_artifact_syntax(ext, content, f"staged patch '{rel_path}'")
        if err:
            errors.append(err)
    return errors


_PRIMARY_EVIDENCE_TYPES: frozenset[EvidenceSourceType] = frozenset({EvidenceSourceType.FILE})
_SMALL_WORD_DISALLOWED_UNITS: frozenset[str] = (
    frozenset({"%", "bytes", "sec", "date", "ratio"}) | _CURRENCY_CODES
)


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip().lower()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        return f"v_{cleaned}"
    return cleaned


class _FloatEqRewriter(ast.NodeTransformer):
    """Rewrite single `a == b` comparisons to tolerance-safe `_coc_eq(a, b)` for IEEE-754 floats."""

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_coc_eq", ctx=ast.Load()),
                    args=[node.left, node.comparators[0]],
                    keywords=[],
                ),
                node,
            )
        return node


def _rewrite_constraint_float_eq(expr_ast: ast.Expression) -> tuple[str, bool]:
    """Return compiled Python source with IEEE-754 float `==` tolerance and whether `_coc_eq` is used."""
    used = any(
        isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq)
        for n in ast.walk(expr_ast)
    )
    if not used:
        return ast.unparse(expr_ast), False
    rewritten = _FloatEqRewriter().visit(ast.Expression(body=expr_ast.body))
    ast.fix_missing_locations(rewritten)
    return ast.unparse(rewritten), True


class _TransientSCADG:
    """Read-only lightweight SCADG wrapper used for transient sandbox verification checks."""

    def __init__(self, snapshot: GraphSnapshot) -> None:
        self._snapshot = snapshot

    async def commit_delta(
        self,
        delta: GraphDelta,
        expected_version: int | None = None,
    ) -> CommitResult:
        return CommitResult(accepted=True, new_version=self._snapshot.version)

    async def invalidate_dependents(self, node_ids: list[str], reason: str) -> list[str]:
        return []

    async def resolve_provenance_collision(self, node_a: str, node_b: str) -> str | None:
        return None

    async def lookup_entity_summary(
        self,
        target_agent: str,
        ref_ids: list[str] | None = None,
    ) -> str | None:
        return None

    def get_snapshot(self) -> GraphSnapshot:
        return self._snapshot


def scan_thought_hesitation(
    thinking: str | None,
    delta: GraphDelta,
    logprobs: list[dict[str, Any]] | None = None,
) -> list[HesitationFlag]:
    """Delegate hesitation scanning to the canonical `llm.parser.scan_thought_hesitation`."""
    return _scan_claims_hesitation(thinking, delta.claims, logprobs=logprobs)


def strip_unbacked_tokens(text: str, matcher: NumericMatcher | None = None) -> str:
    """Deterministically redact empirical figures and URLs from unverified prose."""
    active_matcher = matcher or NumericMatcher()
    cleaned = text
    for url in sorted(active_matcher.extract_urls(cleaned), key=len, reverse=True):
        cleaned = cleaned.replace(url, "[unverified-url-removed]")
    for qty in reversed(active_matcher.extract_quantities(cleaned, mask_code_blocks=True)):
        cleaned = (
            cleaned[: qty.span_start] + "[unverified-figure-removed]" + cleaned[qty.span_end :]
        )
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


_UNIT_IDENT_ALIASES: dict[str, frozenset[str]] = {
    "ms": frozenset({"ms", "msec", "millis", "milliseconds"}),
    "s": frozenset({"s", "sec", "secs", "second", "seconds"}),
    "sec": frozenset({"s", "sec", "secs", "second", "seconds"}),
    "secs": frozenset({"s", "sec", "secs", "second", "seconds"}),
    "second": frozenset({"s", "sec", "secs", "second", "seconds"}),
    "seconds": frozenset({"s", "sec", "secs", "second", "seconds"}),
    "min": frozenset({"min", "mins", "minute", "minutes"}),
    "mins": frozenset({"min", "mins", "minute", "minutes"}),
    "minute": frozenset({"min", "mins", "minute", "minutes"}),
    "minutes": frozenset({"min", "mins", "minute", "minutes"}),
    "hr": frozenset({"hr", "hrs", "hour", "hours"}),
    "hrs": frozenset({"hr", "hrs", "hour", "hours"}),
    "hour": frozenset({"hr", "hrs", "hour", "hours"}),
    "hours": frozenset({"hr", "hrs", "hour", "hours"}),
    "day": frozenset({"day", "days"}),
    "days": frozenset({"day", "days"}),
}


def _ident_encodes_raw_unit(ident: str, raw_unit: str) -> bool:
    """Return True when a constraint variable name explicitly declares the figure's raw unit."""
    unit_head = re.split(r"[/\s]+", raw_unit.strip().lower())[0]
    if not unit_head:
        return False
    tokens = set(ident.lower().split("_"))
    aliases = _UNIT_IDENT_ALIASES.get(unit_head, frozenset({unit_head}))
    return bool(tokens & aliases)


class DeterministicGate:
    """Stage 3A deterministic verification gate (0 LLM calls, 0% rubber-stamping)."""

    def __init__(
        self,
        sandbox: SandboxProtocol,
        matcher: NumericMatcher | None = None,
        *,
        workspace: WorkspaceToolsProtocol | None = None,
    ) -> None:
        self._sandbox = sandbox
        self._matcher = matcher or NumericMatcher()
        self._workspace = workspace

    @staticmethod
    def _make_ticket(
        *,
        target_node_id: str,
        defect_class: DefectClass,
        concrete_evidence: str,
        required_fix: str,
    ) -> RejectionTicket:
        return RejectionTicket(
            ticket_id=f"det_{uuid.uuid4().hex[:8]}",
            target_node_id=target_node_id,
            defect_class=defect_class,
            auditor_name="det_gate",
            concrete_evidence=concrete_evidence,
            required_fix=required_fix,
            severity="hard",
        )

    def _collect_allowed_urls(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta | None = None,
    ) -> set[str]:
        allowed: set[str] = set()
        prompt_facts = list(snapshot.prompt_facts) + (list(delta.prompt_facts) if delta else [])
        evidence_nodes = list(snapshot.evidence) + (list(delta.evidence) if delta else [])

        for pf in prompt_facts:
            allowed.update(self._matcher.extract_urls(pf.quote))
            if pf.value:
                allowed.update(self._matcher.extract_urls(pf.value))

        for ev in evidence_nodes:
            if ev.source_type in {EvidenceSourceType.WEB_SEARCH, EvidenceSourceType.WEB_FETCH}:
                if ev.url:
                    allowed.add(ev.url.rstrip(".,;:!?)]}\"'"))
                allowed.update(self._matcher.extract_urls(ev.quote_or_stdout))
        return allowed

    def _collect_evidence_texts(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta | None = None,
        source_types: frozenset[EvidenceSourceType] | None = None,
    ) -> list[str]:
        allowed_types = source_types or {
            EvidenceSourceType.PYTHON_SANDBOX,
            EvidenceSourceType.Z3_SOLVER,
            EvidenceSourceType.FILE,
            EvidenceSourceType.WEB_FETCH,
            EvidenceSourceType.WEB_SEARCH,
        }
        nodes = list(snapshot.evidence) + (list(delta.evidence) if delta is not None else [])
        return [
            e.quote_or_stdout
            for e in nodes
            if e.verified and e.quote_or_stdout and e.source_type in allowed_types
        ]

    def _collect_assumption_texts(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta | None = None,
        superseded_ids: set[str] | frozenset[str] = frozenset(),
    ) -> list[str]:
        """Extract text from active AssumptionNodes and EXPLICIT_ASSUMPTION claims."""
        assumptions = [
            a
            for a in snapshot.assumptions
            if a.status not in _INACTIVE_STATUSES and a.id not in superseded_ids
        ]
        claims = [
            c
            for c in snapshot.claims
            if c.status not in _INACTIVE_STATUSES
            and c.id not in superseded_ids
            and c.epistemic_tier == EpistemicTier.EXPLICIT_ASSUMPTION
        ]
        if delta is not None:
            assumptions.extend(a for a in delta.assumptions if a.status not in _INACTIVE_STATUSES)
            active_assumption_ids = {a.id for a in assumptions}
            claims.extend(
                c
                for c in delta.claims
                if c.status not in _INACTIVE_STATUSES
                and c.epistemic_tier == EpistemicTier.EXPLICIT_ASSUMPTION
                and any(sid in active_assumption_ids for sid in c.supported_by)
            )
        texts: list[str] = []
        for a in assumptions:
            for field in (a.assumed_value_or_range, a.statement, a.sensitivity_threshold):
                if field:
                    texts.append(field)
        texts.extend(c.text for c in claims if c.text)
        return texts

    def _matches_extracted(self, qty: ExtractedQuantity, ref: ExtractedQuantity) -> bool:
        if self._matcher.values_match(qty, ref.normalized_value, ref.normalized_unit, ref.raw_text):
            return True
        if (
            bool(ref.unit)
            and ref.normalized_unit not in _CURRENCY_CODES
            and ref.value != ref.normalized_value
        ):
            return self._matcher.values_match(qty, ref.value, ref.unit, ref.raw_text)
        return False

    def _matches_small_literal_source(
        self,
        src_text: str,
        fig: FigureNode,
        norm_unit: str,
    ) -> bool:
        """Allow explicitly cited small integers (0..9) or 'zero'..'twelve' in a cited source."""
        if not math.isfinite(fig.value) or fig.value < 0 or fig.value > 12:
            return False
        n = int(fig.value)
        if fig.value != float(n):
            return False
        if n > 0 and norm_unit in _SMALL_WORD_DISALLOWED_UNITS:
            return False
        masked = self._matcher._mask_excluded_spans(src_text)
        if n <= 9 and re.search(
            rf"(?<![A-Za-z\d\.\-/$€£¥])(?<!\d,){n}(?!(?:[A-Za-z\d%]|,\d|/\d|-\d|\.\d))",
            masked,
        ):
            return True
        word = _SMALL_LITERAL_WORDS[n]
        return bool(re.search(rf"\b{word}\b", masked, re.IGNORECASE))

    def _match_quantity_against_figures(
        self,
        qty: ExtractedQuantity,
        active_figures: list[FigureNode],
        assumption_qtys: list[ExtractedQuantity],
        backing_qtys: list[ExtractedQuantity] | None = None,
        inactive_figures: list[FigureNode] | None = None,
        primary_backing_qtys: list[ExtractedQuantity] | None = None,
        backing_texts: tuple[str, ...] | list[str] | None = None,
    ) -> bool:
        if is_universal_unit_constant(qty.value, qty.unit, qty.raw_text):
            return True

        for fig in active_figures:
            if self._matcher.values_match(qty, fig.value, fig.unit, fig.raw_text):
                return True

        for a_qty in assumption_qtys:
            if self._matches_extracted(qty, a_qty):
                return True

        # Primary PromptFact / FILE quantities remain valid even if a downstream task backed off
        # and turned its own FigureNodes STALE; only an actively DISPUTED figure overrides them.
        if primary_backing_qtys:
            disputed_conflict = any(
                fig.status == NodeStatus.DISPUTED
                and self._matcher.values_match(qty, fig.value, fig.unit, fig.raw_text)
                for fig in (inactive_figures or ())
            )
            if not disputed_conflict:
                for p_qty in primary_backing_qtys:
                    if self._matches_extracted(qty, p_qty):
                        return True

        # Allow verified tool evidence outputs (e.g., sandbox stdout, fetched documentation quotes)
        # unless contradicted by a DISPUTED or STALE figure.
        if backing_qtys:
            blocked_by_conflict = any(
                fig.status in {NodeStatus.DISPUTED, NodeStatus.STALE}
                and self._matcher.values_match(qty, fig.value, fig.unit, fig.raw_text)
                for fig in (inactive_figures or ())
            )
            if not blocked_by_conflict:
                for b_qty in backing_qtys:
                    if self._matches_extracted(qty, b_qty):
                        return True
        if (
            backing_texts
            and not qty.unit
            and not any(
                fig.status in {NodeStatus.DISPUTED, NodeStatus.STALE}
                and self._matcher.values_match(qty, fig.value, fig.unit, fig.raw_text)
                for fig in (inactive_figures or ())
            )
        ):
            tok = re.escape(qty.raw_text.strip())
            slash_re = re.compile(rf"(?<![A-Za-z0-9_.]){tok}\s*/\s*\d+(?:\.\d+)?\b")
            if tok and any(slash_re.search(src) for src in backing_texts if src):
                return True
        return False

    def _audit_figure_provenance_and_collisions(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta,
        all_ids: set[str],
        superseded_ids: set[str],
    ) -> list[RejectionTicket]:
        tickets: list[RejectionTicket] = []
        updated_fig_ids = {f.id for f in delta.figures}
        figure_by_id: dict[str, FigureNode] = {
            f.id: f
            for f in list(snapshot.figures) + list(delta.figures)
            if f.status not in _INACTIVE_STATUSES
        }
        active_assumption_ids = {
            a.id
            for a in list(snapshot.assumptions) + list(delta.assumptions)
            if a.status not in _INACTIVE_STATUSES and a.id not in superseded_ids
        }
        prompt_by_id = {p.id: p for p in list(snapshot.prompt_facts) + list(delta.prompt_facts)}
        ev_by_id = {e.id: e for e in list(snapshot.evidence) + list(delta.evidence)}
        patch_by_id = {p.patch_id: p for p in snapshot.patches}
        if self._workspace is not None:
            for p in getattr(self._workspace, "staged_patches", ()):
                patch_by_id[p.patch_id] = p

        # Index existing active snapshot figures (excluding figures superseded/updated by this delta)
        existing_index: dict[tuple[str, str, str], list[FigureNode]] = {}
        for f in snapshot.figures:
            if f.status in _INACTIVE_STATUSES or f.id in superseded_ids or f.id in updated_fig_ids:
                continue
            key = (f.entity.strip().lower(), f.metric.strip().lower(), f.time_scope.strip().lower())
            existing_index.setdefault(key, []).append(f)

        for fig in delta.figures:
            norm_val, norm_unit = normalize_value_and_unit(fig.value, fig.unit)

            # 1. Origin & source_ids validation
            if fig.id in fig.source_ids:
                tickets.append(
                    self._make_ticket(
                        target_node_id=fig.id,
                        defect_class=DefectClass.UNSOURCED_FIGURE,
                        concrete_evidence=f"Figure '{fig.id}' self-cites its own ID in source_ids={fig.source_ids}.",
                        required_fix="Cite independent upstream PROMPT_FACT, EVIDENCE, or FIGURE node IDs.",
                    )
                )
                continue
            if fig.origin == FigureOrigin.STANDARD_CONSTANT:
                if not is_universal_unit_constant(fig.value, fig.unit, fig.raw_text):
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=(
                                f"Figure '{fig.raw_text}' ({fig.value} {fig.unit}) claims STANDARD_CONSTANT "
                                "origin but is not a valid unit-qualified universal constant."
                            ),
                            required_fix="Cite verified source evidence or mark as EXPLICIT_ASSUMPTION.",
                        )
                    )
                    continue
            elif fig.origin == FigureOrigin.ASSUMPTION:
                missing_srcs = [sid for sid in fig.source_ids if sid not in all_ids]
                if (
                    not fig.source_ids
                    or missing_srcs
                    or not any(sid in active_assumption_ids for sid in fig.source_ids)
                ):
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=(
                                f"Assumption figure '{fig.id}' must cite at least one active AssumptionNode ID "
                                f"(source_ids={fig.source_ids}, missing={missing_srcs})."
                            ),
                            required_fix="Link to an existing active AssumptionNode ID in source_ids.",
                        )
                    )
                    continue
            else:
                if not fig.source_ids:
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=f"Figure '{fig.id}' ({fig.raw_text}) has origin={fig.origin} with empty source_ids.",
                            required_fix="Attach valid PROMPT_FACT, EVIDENCE, or FIGURE source_ids.",
                        )
                    )
                    continue
                missing_srcs = [sid for sid in fig.source_ids if sid not in all_ids]
                if missing_srcs:
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=f"Figure '{fig.id}' references unknown source_ids: {missing_srcs}.",
                            required_fix="Cite only registered SCADG node IDs.",
                        )
                    )
                    continue

            # 2. Check against referenced source figures/evidence for unit & denominator mismatches
            text_source_matched = False
            pending_text_mismatches: list[RejectionTicket] = []
            for sid in fig.source_ids:
                src_fig = figure_by_id.get(sid)
                if src_fig is not None and fig.origin != FigureOrigin.COMPUTED:
                    src_norm_val, src_norm_unit = normalize_value_and_unit(
                        src_fig.value, src_fig.unit
                    )
                    if fig.denominator.strip().lower() != src_fig.denominator.strip().lower():
                        tickets.append(
                            self._make_ticket(
                                target_node_id=fig.id,
                                defect_class=DefectClass.UNIT_MISMATCH,
                                concrete_evidence=(
                                    f"Denominator mismatch on '{fig.id}': '{fig.denominator}' "
                                    f"vs source '{sid}' denominator '{src_fig.denominator}'."
                                ),
                                required_fix="Align figure denominator with its source or compute an explicit conversion.",
                            )
                        )
                    elif not _units_compatible(norm_unit, src_norm_unit):
                        tickets.append(
                            self._make_ticket(
                                target_node_id=fig.id,
                                defect_class=DefectClass.UNIT_MISMATCH,
                                concrete_evidence=(
                                    f"Unit mismatch on '{fig.id}': '{fig.unit}' ({norm_unit}) "
                                    f"vs source '{sid}' unit '{src_fig.unit}' ({src_norm_unit})."
                                ),
                                required_fix="Use the exact unit of the cited source or run a Python unit conversion.",
                            )
                        )
                    elif not math.isclose(norm_val, src_norm_val, rel_tol=0.01, abs_tol=1e-4):
                        tickets.append(
                            self._make_ticket(
                                target_node_id=fig.id,
                                defect_class=DefectClass.UNIT_MISMATCH,
                                concrete_evidence=(
                                    f"Scale/value mismatch on '{fig.id}': normalized {norm_val} {norm_unit} "
                                    f"({fig.raw_text}) != source '{sid}' normalized {src_norm_val} {src_norm_unit} ({src_fig.raw_text})."
                                ),
                                required_fix="Correct the unit scale (e.g. M vs B) to match the cited source.",
                            )
                        )
                    continue

                src_text: str | None = None
                if sid in prompt_by_id:
                    src_text = prompt_by_id[sid].quote
                elif sid in ev_by_id:
                    src_text = ev_by_id[sid].quote_or_stdout
                elif sid in patch_by_id:
                    src_text = patch_by_id[sid].new_content

                if src_text is not None and fig.origin != FigureOrigin.COMPUTED:
                    src_qtys = self._matcher.extract_quantities(src_text)
                    matched_src = False
                    if src_qtys:
                        lower_src = src_text.lower()
                        fig_unit_low = fig.unit.strip().lower()
                        matched_src = any(
                            self._matcher.values_match(sq, fig.value, fig.unit, fig.raw_text)
                            or (
                                fig_unit_low == "pages/tx"
                                and sq.normalized_unit == "pages"
                                and math.isclose(sq.normalized_value, fig.value, rel_tol=1e-4)
                                and ("transaction" in lower_src or "tx" in lower_src)
                            )
                            for sq in src_qtys
                        )
                    if (
                        not matched_src
                        and not any(
                            math.isclose(sq.value, fig.value, abs_tol=1e-9) for sq in src_qtys
                        )
                        and self._matches_small_literal_source(src_text, fig, norm_unit)
                    ):
                        matched_src = True
                    if matched_src:
                        text_source_matched = True
                    elif not src_qtys:
                        pending_text_mismatches.append(
                            self._make_ticket(
                                target_node_id=fig.id,
                                defect_class=DefectClass.UNSOURCED_FIGURE,
                                concrete_evidence=(
                                    f"Figure '{fig.id}' ({fig.raw_text}) cites source '{sid}' "
                                    "which contains no extractable numeric quantities."
                                ),
                                required_fix="Cite a source containing the figure or declare an EXPLICIT_ASSUMPTION.",
                            )
                        )
                    else:
                        pending_text_mismatches.append(
                            self._make_ticket(
                                target_node_id=fig.id,
                                defect_class=DefectClass.UNIT_MISMATCH,
                                concrete_evidence=(
                                    f"Figure '{fig.id}' ({fig.raw_text}, normalized {norm_val} {norm_unit}) "
                                    f"does not match quantities in cited source '{sid}': "
                                    f"{[sq.raw_text for sq in src_qtys]}."
                                ),
                                required_fix="Match the exact numeric magnitude and unit in the cited source.",
                            )
                        )
            if pending_text_mismatches and not text_source_matched:
                tickets.extend(pending_text_mismatches)

            # 3. Check (entity, metric, time_scope) collisions against existing snapshot figures
            key = (
                fig.entity.strip().lower(),
                fig.metric.strip().lower(),
                fig.time_scope.strip().lower(),
            )
            for other in existing_index.get(key, []):
                if other.id == fig.id:
                    continue
                other_val, other_unit = normalize_value_and_unit(other.value, other.unit)
                if fig.denominator.strip().lower() != other.denominator.strip().lower():
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNIT_MISMATCH,
                            concrete_evidence=(
                                f"Denominator mismatch for {key}: '{fig.id}' ({fig.denominator}) "
                                f"conflicts with '{other.id}' ({other.denominator})."
                            ),
                            required_fix="Reconcile denominators or distinguish metrics explicitly.",
                        )
                    )
                elif not _units_compatible(norm_unit, other_unit):
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNIT_MISMATCH,
                            concrete_evidence=(
                                f"Unit collision for {key}: '{fig.id}' ({norm_unit}) "
                                f"conflicts with '{other.id}' ({other_unit})."
                            ),
                            required_fix="Standardize units across figures for the same metric.",
                        )
                    )
                elif not math.isclose(norm_val, other_val, rel_tol=0.01, abs_tol=1e-4):
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.CONTRADICTION,
                            concrete_evidence=(
                                f"Value collision on {key}: '{fig.id}'={norm_val} {norm_unit} "
                                f"contradicts '{other.id}'={other_val} {other_unit}."
                            ),
                            required_fix="Resolve contradiction via provenance priority or FLAG_CONFLICT.",
                        )
                    )
            existing_index.setdefault(key, []).append(fig)

        return tickets

    async def _run_batched_replay_and_constraints(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta,
        active_figures: list[FigureNode],
    ) -> list[RejectionTicket]:
        tickets: list[RejectionTicket] = []
        replay_checks: dict[str, str] = {}
        constraint_checks: dict[str, str] = {}
        check_meta: dict[str, tuple[str, str, DefectClass]] = {}
        # Deduplicate repeated replay of the same EvidenceNode or identical code across COMPUTED figures.
        ev_replay_cid: dict[tuple[str, bool], str] = {}
        replay_targets: dict[str, list[tuple[FigureNode, str]]] = {}

        ev_by_id = {e.id: e for e in list(snapshot.evidence) + list(delta.evidence)}
        prompt_by_id = {p.id: p for p in list(snapshot.prompt_facts) + list(delta.prompt_facts)}
        patch_by_id = {p.patch_id: p for p in snapshot.patches}
        if self._workspace is not None:
            for p in getattr(self._workspace, "staged_patches", ()):
                patch_by_id[p.patch_id] = p

        # 1. COMPUTED figure replay checks (must cite at least one verified sandbox/Z3 evidence node,
        # unless the value appears verbatim inside a cited verified FILE/PROMPT/STAGED_PATCH source).
        replay_passed: set[str] = set()
        replay_error_tickets: dict[str, list[RejectionTicket]] = {}
        replay_mismatch_tickets: dict[str, RejectionTicket] = {}
        for fig in delta.figures:
            if fig.origin != FigureOrigin.COMPUTED:
                continue
            has_sandbox_source = False
            verbatim_grounded = False
            _, fig_norm_unit = normalize_value_and_unit(fig.value, fig.unit)
            for sid in fig.source_ids:
                ev = ev_by_id.get(sid)
                if ev and ev.source_type in {
                    EvidenceSourceType.PYTHON_SANDBOX,
                    EvidenceSourceType.Z3_SOLVER,
                }:
                    has_sandbox_source = True
                    if ev.code:
                        code_key = (ev.code_hash or ev.code, ev.verified)
                        cid = ev_replay_cid.get(code_key)
                        if cid is None:
                            cid = (
                                f"replay_{fig.id}"
                                if f"replay_{fig.id}" not in replay_checks
                                else f"replay_{fig.id}_{sid}"
                            )
                            ev_replay_cid[code_key] = cid
                            replay_checks[cid] = ev.code
                            check_meta[cid] = (
                                fig.id,
                                f"Replay of COMPUTED figure '{fig.id}' via {sid}",
                                DefectClass.UNSOURCED_FIGURE,
                            )
                        replay_targets.setdefault(cid, []).append((fig, sid))
                    else:
                        out_qtys = self._matcher.extract_quantities(ev.quote_or_stdout or "")
                        matched_out = any(
                            self._matcher.values_match(oq, fig.value, fig.unit, fig.raw_text)
                            for oq in out_qtys
                        ) or self._matches_small_literal_source(
                            ev.quote_or_stdout or "", fig, fig_norm_unit
                        )
                        if not ev.verified:
                            replay_error_tickets.setdefault(fig.id, []).append(
                                self._make_ticket(
                                    target_node_id=fig.id,
                                    defect_class=DefectClass.UNSOURCED_FIGURE,
                                    concrete_evidence=(
                                        f"COMPUTED figure '{fig.id}' ({fig.raw_text}) cites "
                                        f"unverified sandbox evidence '{sid}'."
                                    ),
                                    required_fix="Use verified PythonSandbox execution results.",
                                )
                            )
                        elif matched_out:
                            replay_passed.add(fig.id)
                        else:
                            replay_mismatch_tickets[fig.id] = self._make_ticket(
                                target_node_id=fig.id,
                                defect_class=DefectClass.UNSOURCED_FIGURE,
                                concrete_evidence=(
                                    f"COMPUTED figure '{fig.id}' ({fig.raw_text}) does not match "
                                    f"logged sandbox stdout in '{sid}': {(ev.quote_or_stdout or '<empty>')[:200]}"
                                ),
                                required_fix="Print the computed numeric value in sandbox stdout and match the FIGURE value to it.",
                            )
                elif not verbatim_grounded:
                    src_text: str | None = None
                    if ev and ev.verified and ev.source_type == EvidenceSourceType.FILE:
                        src_text = ev.quote_or_stdout
                    elif sid in prompt_by_id:
                        src_text = prompt_by_id[sid].quote
                    elif sid in patch_by_id:
                        src_text = patch_by_id[sid].new_content
                    if src_text:
                        s_qtys = self._matcher.extract_quantities(src_text)
                        if any(
                            self._matcher.values_match(sq, fig.value, fig.unit, fig.raw_text)
                            for sq in s_qtys
                        ) or self._matches_small_literal_source(src_text, fig, fig_norm_unit):
                            verbatim_grounded = True
            if not has_sandbox_source and not verbatim_grounded:
                tickets.append(
                    self._make_ticket(
                        target_node_id=fig.id,
                        defect_class=DefectClass.UNSOURCED_FIGURE,
                        concrete_evidence=(
                            f"COMPUTED figure '{fig.id}' ({fig.raw_text}) cites no PYTHON_SANDBOX "
                            f"or Z3_SOLVER evidence in source_ids={fig.source_ids}."
                        ),
                        required_fix=(
                            "Execute the calculation in PythonSandbox and cite the resulting "
                            "PYTHON_SANDBOX/Z3_SOLVER EvidenceNode ID."
                        ),
                    )
                )

        # 2. Active CONSTRAINT evaluation checks (avoid ambiguous bare-metric overwrites across entities)
        bindings: dict[str, float] = {}
        metric_counts: dict[str, int] = {}
        for fig in active_figures:
            m_ident = _sanitize_ident(fig.metric)
            metric_counts[m_ident] = metric_counts.get(m_ident, 0) + 1
        for fig in active_figures:
            norm_val, _ = normalize_value_and_unit(fig.value, fig.unit)
            m_ident = _sanitize_ident(fig.metric)
            em_ident = _sanitize_ident(f"{fig.entity}_{fig.metric}")
            if metric_counts[m_ident] == 1:
                bindings[m_ident] = (
                    fig.value if _ident_encodes_raw_unit(m_ident, fig.unit) else norm_val
                )
            bindings[em_ident] = (
                fig.value if _ident_encodes_raw_unit(em_ident, fig.unit) else norm_val
            )

        constraints = [
            c
            for c in list(snapshot.constraints) + list(delta.constraints)
            if c.status not in _INACTIVE_STATUSES
        ]
        seen_constraints: set[str] = set()
        for con in constraints:
            if con.id in seen_constraints:
                continue
            seen_constraints.add(con.id)
            try:
                expr_ast = ast.parse(con.expression_py, mode="eval")
            except SyntaxError as exc:
                tickets.append(
                    self._make_ticket(
                        target_node_id=con.id,
                        defect_class=DefectClass.CONSTRAINT_VIOLATION,
                        concrete_evidence=f"Constraint '{con.id}' has invalid Python expression: {exc}",
                        required_fix="Provide a valid Python boolean expression for ConstraintNode.expression_py.",
                    )
                )
                continue

            forbidden_attrs = {
                "__traceback__",
                "tb_frame",
                "f_locals",
                "f_globals",
                "f_builtins",
                "__globals__",
                "__builtins__",
                "__subclasses__",
                "__mro__",
                "__class__",
                "__bases__",
                "__import__",
            }
            forbidden_names = {
                "__import__",
                "eval",
                "exec",
                "open",
                "compile",
                "getattr",
                "setattr",
                "delattr",
                "globals",
                "locals",
                "vars",
            }
            unsafe_node = False
            comp_bound_names: set[str] = set()
            for ast_node in ast.walk(expr_ast):
                if isinstance(ast_node, ast.Attribute) and ast_node.attr in forbidden_attrs:
                    unsafe_node = True
                    break
                if isinstance(ast_node, ast.Name) and ast_node.id in forbidden_names:
                    unsafe_node = True
                    break
                if isinstance(ast_node, ast.comprehension):
                    for tnode in ast.walk(ast_node.target):
                        if isinstance(tnode, ast.Name):
                            comp_bound_names.add(tnode.id)
                elif isinstance(ast_node, ast.Lambda):
                    for arg in (
                        *ast_node.args.posonlyargs,
                        *ast_node.args.args,
                        *ast_node.args.kwonlyargs,
                    ):
                        comp_bound_names.add(arg.arg)
                    if ast_node.args.vararg is not None:
                        comp_bound_names.add(ast_node.args.vararg.arg)
                    if ast_node.args.kwarg is not None:
                        comp_bound_names.add(ast_node.args.kwarg.arg)
            if unsafe_node:
                tickets.append(
                    self._make_ticket(
                        target_node_id=con.id,
                        defect_class=DefectClass.CONSTRAINT_VIOLATION,
                        concrete_evidence=(
                            f"Constraint '{con.id}' uses disallowed reflection or builtin call."
                        ),
                        required_fix="Use only pure arithmetic/boolean expressions in ConstraintNode.expression_py.",
                    )
                )
                continue

            ignored_names = {
                "abs",
                "min",
                "max",
                "round",
                "sum",
                "int",
                "float",
                "bool",
                "len",
                "pow",
                "all",
                "any",
                "sorted",
                "range",
                "True",
                "False",
                "math",
                "sympy",
            } | comp_bound_names
            referenced_names = {
                node.id
                for node in ast.walk(expr_ast)
                if isinstance(node, ast.Name) and node.id not in ignored_names
            }
            required_keys = set(con.bound_keys) | referenced_names
            if not required_keys.issubset(bindings.keys()):
                continue

            bound_subset = {k: bindings[k] for k in sorted(required_keys)}
            compiled_expr, uses_eq = _rewrite_constraint_float_eq(expr_ast)
            preamble: list[str] = []
            if uses_eq or "math" in con.expression_py:
                preamble.append("import math")
            if uses_eq:
                preamble.append(
                    "_coc_eq = lambda a, b: (a == b) or ("
                    "isinstance(a, (int, float)) and isinstance(b, (int, float)) "
                    "and not isinstance(a, bool) and not isinstance(b, bool) "
                    "and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9))"
                )
            assign_lines = preamble + [f"{k} = {repr(v)}" for k, v in bound_subset.items()]
            fail_msg = f"Constraint {con.id} ({con.expression_py}) failed with {bound_subset}"
            snippet = (
                "\n".join(assign_lines)
                + f"\n_result = bool({compiled_expr})\n"
                + "if not _result:\n"
                + f"    raise AssertionError({repr(fail_msg)})\n"
                + "print('CONSTRAINT_PASS')\n"
            )
            cid = f"constraint_{con.id}"
            constraint_checks[cid] = snippet
            check_meta[cid] = (con.id, con.expression_py, DefectClass.CONSTRAINT_VIOLATION)

        def _append_unpassed_replay_tickets() -> None:
            for fid, errs in replay_error_tickets.items():
                if fid not in replay_passed:
                    tickets.extend(errs)
            for fid, mismatch in replay_mismatch_tickets.items():
                if fid not in replay_passed and fid not in replay_error_tickets:
                    tickets.append(mismatch)

        if not replay_checks and not constraint_checks:
            _append_unpassed_replay_tickets()
            return tickets

        ro_ws: Path | None = None
        if self._workspace is not None:
            staged_list = getattr(self._workspace, "staged_patches", None)
            overlay_fn = getattr(self._workspace, "overlay_dir", None)
            if isinstance(staged_list, list) and staged_list and callable(overlay_fn):
                overlay_res = await asyncio.to_thread(overlay_fn, snapshot.run_id)
                ro_ws = overlay_res if isinstance(overlay_res, Path) else None
            else:
                ro_ws = getattr(self._workspace, "jail_root", None)
        transient_scadg = _TransientSCADG(snapshot)
        batch_results: dict[str, SandboxResult] = {}
        # Isolate untrusted specialist replay scripts from trusted Lead constraint checks.
        if replay_checks:
            batch_results.update(
                await self._sandbox.execute_batch(
                    replay_checks,
                    transient_scadg,
                    "det_gate",
                    ro_workspace=ro_ws,
                )
            )
        if constraint_checks:
            batch_results.update(
                await self._sandbox.execute_batch(
                    constraint_checks,
                    transient_scadg,
                    "det_gate",
                    ro_workspace=ro_ws,
                )
            )

        for cid, res in batch_results.items():
            target_id, desc, defect_cls = check_meta[cid]
            if cid.startswith("replay_"):
                replayed_qtys = self._matcher.extract_quantities(res.stdout) if res.ok else []
                for fig, sid in replay_targets.get(cid, ()):
                    if not res.ok:
                        replay_error_tickets.setdefault(fig.id, []).append(
                            self._make_ticket(
                                target_node_id=fig.id,
                                defect_class=DefectClass.UNSOURCED_FIGURE,
                                concrete_evidence=(
                                    f"Replay of COMPUTED figure '{fig.id}' via {sid} failed during "
                                    f"sandbox replay: {res.error or res.stderr}"
                                ),
                                required_fix="Re-run valid Python code and update the COMPUTED figure to match stdout.",
                            )
                        )
                        continue
                    _, fig_norm_unit = normalize_value_and_unit(fig.value, fig.unit)
                    matched_replay = any(
                        self._matcher.values_match(rq, fig.value, fig.unit, fig.raw_text)
                        for rq in replayed_qtys
                    ) or self._matches_small_literal_source(res.stdout, fig, fig_norm_unit)
                    if matched_replay:
                        replay_passed.add(fig.id)
                    else:
                        replay_mismatch_tickets[fig.id] = self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=(
                                f"COMPUTED figure '{fig.id}' ({fig.raw_text}) does not match "
                                f"replayed sandbox stdout: {(res.stdout.strip() or '<empty>')[:200]}"
                            ),
                            required_fix="Print the computed numeric value in sandbox stdout and update the FIGURE to match.",
                        )
            elif not res.ok:
                tickets.append(
                    self._make_ticket(
                        target_node_id=target_id,
                        defect_class=defect_cls,
                        concrete_evidence=f"Constraint failed ({desc}): {res.error or res.stderr.strip()}",
                        required_fix="Revise figures or decisions so the active constraint evaluates to True.",
                    )
                )

        _append_unpassed_replay_tickets()
        return tickets

    async def audit_submission(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta,
        draft_text: str,
        agent_id: str,
        thinking: str | None = None,
        logprobs: list[dict[str, Any]] | None = None,
        *,
        verification_mode: str = "epistemic",
    ) -> list[RejectionTicket]:
        """Run all Stage 3A deterministic checks against a specialist submission."""
        is_build_mode = verification_mode.strip().lower() == "build"
        tickets: list[RejectionTicket] = []
        all_ids = snapshot.all_node_ids()
        for coll in (
            delta.prompt_facts,
            delta.evidence,
            delta.figures,
            delta.assumptions,
            delta.claims,
            delta.decisions,
            delta.constraints,
        ):
            all_ids.update(item.id for item in coll)
        staged_patches: Sequence[Any] = (
            getattr(self._workspace, "staged_patches", ())
            if self._workspace is not None
            else snapshot.patches
        )
        all_ids.update(p.patch_id for p in snapshot.patches)
        if self._workspace is not None:
            all_ids.update(p.patch_id for p in staged_patches)

        superseded_ids = {e.target_id for e in delta.edges if e.edge_type == EdgeType.SUPERSEDES}
        updated_fig_ids = {f.id for f in delta.figures}
        active_figures = [
            f
            for f in snapshot.figures
            if f.status not in _INACTIVE_STATUSES
            and f.id not in superseded_ids
            and f.id not in updated_fig_ids
        ] + [f for f in delta.figures if f.status not in _INACTIVE_STATUSES]
        assumption_texts = self._collect_assumption_texts(snapshot, delta, superseded_ids)
        inactive_figures = [
            f
            for f in snapshot.figures
            if f.status in _INACTIVE_STATUSES
            and f.id not in superseded_ids
            and f.id not in updated_fig_ids
        ] + [f for f in delta.figures if f.status in _INACTIVE_STATUSES]
        prompt_texts = [
            p.quote for p in list(snapshot.prompt_facts) + list(delta.prompt_facts) if p.quote
        ]
        evidence_texts = self._collect_evidence_texts(snapshot, delta)
        assumption_qtys = [
            q for text in assumption_texts for q in self._matcher.extract_quantities(text)
        ]
        backing_qtys = [
            q
            for text in (*prompt_texts, *evidence_texts)
            for q in self._matcher.extract_quantities(text)
        ]

        # 1. Forged URL check across draft prose and delta claims/decisions
        allowed_urls = self._collect_allowed_urls(snapshot, delta)
        texts_to_check_urls: list[tuple[str, str]] = [(delta.task_id, draft_text)]
        texts_to_check_urls.extend((c.id, c.text) for c in delta.claims)
        texts_to_check_urls.extend((d.id, d.action) for d in delta.decisions)
        for target_id, text_blob in texts_to_check_urls:
            for url in self._matcher.extract_urls(text_blob):
                if url not in allowed_urls:
                    tickets.append(
                        self._make_ticket(
                            target_node_id=target_id,
                            defect_class=DefectClass.CITATION_FORGERY,
                            concrete_evidence=(
                                f"Unverified URL '{url}' not found verbatim in PROMPT_FACT "
                                "or tool-logged WEB_SEARCH/WEB_FETCH evidence."
                            ),
                            required_fix="Remove the unverified URL or retrieve it via enabled web tools.",
                        )
                    )

        # 1b. Always reject fabricated concrete E_* ID citations in prose/claims (every mode).
        seen_forged_ev: set[tuple[str, str]] = set()
        ev_texts: list[tuple[str, str]] = [(delta.task_id, _strip_fenced_blocks(draft_text))]
        ev_texts.extend((c.id, c.text) for c in delta.claims)
        for target_id, text_blob in ev_texts:
            for m in _CONCRETE_EV_REF_RE.finditer(text_blob):
                ev_ref = m.group(0)
                if ev_ref not in all_ids and (target_id, ev_ref) not in seen_forged_ev:
                    seen_forged_ev.add((target_id, ev_ref))
                    tickets.append(
                        self._make_ticket(
                            target_node_id=target_id,
                            defect_class=DefectClass.UNSUPPORTED_CLAIM,
                            concrete_evidence=f"Fabricated or missing evidence reference '{ev_ref}' is not in SCADG.",
                            required_fix="Cite only real E_* IDs returned by tools in this run.",
                        )
                    )

        # 2. Figure provenance, unit/denominator mismatch, and collision checks
        tickets.extend(
            self._audit_figure_provenance_and_collisions(snapshot, delta, all_ids, superseded_ids)
        )

        # 3. Draft prose quantity verification (deduplicated per unique normalized quantity)
        seen_draft_unsourced: set[tuple[float, str]] = set()
        for qty in self._matcher.extract_quantities(
            draft_text, mask_code_blocks=True, mask_inline_code=is_build_mode
        ):
            if is_build_mode and _is_design_default_line(draft_text, qty.span_start, qty.span_end):
                continue
            if not self._match_quantity_against_figures(
                qty,
                active_figures,
                assumption_qtys,
                backing_qtys,
                inactive_figures,
                backing_texts=(*prompt_texts, *evidence_texts),
            ):
                dedup_key = (round(qty.normalized_value, 6), qty.normalized_unit)
                if dedup_key in seen_draft_unsourced:
                    continue
                seen_draft_unsourced.add(dedup_key)
                tickets.append(
                    self._make_ticket(
                        target_node_id=delta.task_id,
                        defect_class=DefectClass.UNSOURCED_FIGURE,
                        concrete_evidence=(
                            f"Unsourced empirical figure '{qty.raw_text}' in draft prose has no "
                            "matching PROMPT, FILE, COMPUTED, WEB, STANDARD_CONSTANT, or ASSUMPTION FIGURE."
                        ),
                        required_fix=(
                            "Register a grounded FIGURE node backed by evidence/computation, "
                            "declare an explicit ASSUMPTION, or remove the unbacked number."
                        ),
                    )
                )

        # 4. Claim & decision empirical quantity gate + claim lineage verification
        updated_active_ids = {
            n.id
            for coll in (delta.figures, delta.assumptions, delta.claims, delta.decisions)
            for n in coll
            if n.status not in _INACTIVE_STATUSES
        }
        rejected_ids = (
            (
                {
                    n.id
                    for coll in (
                        snapshot.figures,
                        snapshot.assumptions,
                        snapshot.claims,
                        snapshot.decisions,
                    )
                    for n in coll
                    if n.status in _INACTIVE_STATUSES
                }
                - updated_active_ids
            )
            | superseded_ids
            | {e.id for e in (*snapshot.evidence, *delta.evidence) if not e.verified}
        )
        for claim in delta.claims:
            if claim.epistemic_tier not in {
                EpistemicTier.EXPLICIT_ASSUMPTION,
                EpistemicTier.KNOWLEDGE_GAP,
            }:
                for qty in self._matcher.extract_quantities(
                    claim.text,
                    mask_code_blocks=is_build_mode,
                    mask_inline_code=is_build_mode,
                ):
                    if is_build_mode and _is_design_default_line(
                        claim.text, qty.span_start, qty.span_end
                    ):
                        continue
                    if not self._match_quantity_against_figures(
                        qty, active_figures, assumption_qtys, backing_qtys, inactive_figures
                    ):
                        tickets.append(
                            self._make_ticket(
                                target_node_id=claim.id,
                                defect_class=DefectClass.UNSOURCED_FIGURE,
                                concrete_evidence=(
                                    f"{claim.epistemic_tier.value} claim '{claim.id}' contains "
                                    f"unsourced empirical figure '{qty.raw_text}'."
                                ),
                                required_fix=(
                                    "Register a verified FIGURE node, downgrade to "
                                    "EXPLICIT_ASSUMPTION, or remove the unbacked figure."
                                ),
                            )
                        )
            if claim.id in claim.supported_by:
                tickets.append(
                    self._make_ticket(
                        target_node_id=claim.id,
                        defect_class=DefectClass.UNSUPPORTED_CLAIM,
                        concrete_evidence=(
                            f"Claim '{claim.id}' self-cites its own ID in "
                            f"supported_by={claim.supported_by}."
                        ),
                        required_fix="Link claim.supported_by only to upstream SCADG node IDs.",
                    )
                )
            elif claim.epistemic_tier in {
                EpistemicTier.PROMPT_FACT,
                EpistemicTier.SOURCE_VERIFIED,
                EpistemicTier.COMPUTED,
                EpistemicTier.DERIVED,
            }:
                bad_links = [
                    sid for sid in claim.supported_by if sid not in all_ids or sid in rejected_ids
                ]
                if not claim.supported_by or bad_links:
                    tickets.append(
                        self._make_ticket(
                            target_node_id=claim.id,
                            defect_class=DefectClass.UNSUPPORTED_CLAIM,
                            concrete_evidence=(
                                f"Claim '{claim.id}' ({claim.epistemic_tier}) has missing or "
                                f"invalid supported_by links: {claim.supported_by} (bad={bad_links})."
                            ),
                            required_fix="Link claim.supported_by to valid active SCADG node IDs.",
                        )
                    )

        for dec in delta.decisions:
            for qty in self._matcher.extract_quantities(
                dec.action,
                mask_code_blocks=is_build_mode,
                mask_inline_code=is_build_mode,
            ):
                if is_build_mode and _is_design_default_line(
                    dec.action, qty.span_start, qty.span_end
                ):
                    continue
                if not self._match_quantity_against_figures(
                    qty, active_figures, assumption_qtys, backing_qtys, inactive_figures
                ):
                    tickets.append(
                        self._make_ticket(
                            target_node_id=dec.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=(
                                f"Decision '{dec.id}' contains unsourced empirical figure "
                                f"'{qty.raw_text}'."
                            ),
                            required_fix=(
                                "Back the figure with a verified FIGURE or EXPLICIT_ASSUMPTION "
                                "before committing the decision."
                            ),
                        )
                    )

        if is_build_mode:
            agent_patches = [p for p in staged_patches if getattr(p, "agent_id", None) == agent_id]
            for syn_err in _check_build_syntax_errors(draft_text, agent_patches):
                tickets.append(
                    self._make_ticket(
                        target_node_id=delta.task_id,
                        defect_class=DefectClass.CONSTRAINT_VIOLATION,
                        concrete_evidence=syn_err,
                        required_fix="Fix the syntax or tag-balance error in the generated code.",
                    )
                )

        # 5. Single-subprocess batched COMPUTED replay & active CONSTRAINT check
        tickets.extend(
            await self._run_batched_replay_and_constraints(snapshot, delta, active_figures)
        )

        # 6. <think> and logprobs hesitation scanner
        for flag in scan_thought_hesitation(thinking, delta, logprobs=logprobs):
            tickets.append(
                self._make_ticket(
                    target_node_id=flag.node_id,
                    defect_class=DefectClass.HESITATION_FLAG,
                    concrete_evidence=(
                        f"Thought hesitation '{flag.matched_phrase}' contradicts confident claim "
                        f"'{flag.node_id}': {flag.evidence_snippet}"
                    ),
                    required_fix=(
                        "Downgrade claim to EXPLICIT_ASSUMPTION (with sensitivity threshold) or "
                        "KNOWLEDGE_GAP, or verify via sandbox/evidence."
                    ),
                )
            )

        return tickets

    async def audit_synthesis_prose(
        self,
        snapshot: GraphSnapshot,
        final_text: str,
        *,
        verification_mode: str = "epistemic",
    ) -> list[RejectionTicket]:
        """Post-Synthesis Deterministic Delta Gate checking final prose against Approved SCADG."""
        is_build_mode = verification_mode.strip().lower() == "build"
        tickets: list[RejectionTicket] = []
        allowed_urls = self._collect_allowed_urls(snapshot)
        active_figures = [f for f in snapshot.figures if f.status not in _INACTIVE_STATUSES]
        assumption_texts = self._collect_assumption_texts(snapshot)
        inactive_figures = [f for f in snapshot.figures if f.status in _INACTIVE_STATUSES]
        prompt_texts = [p.quote for p in snapshot.prompt_facts if p.quote]
        primary_evidence_texts = self._collect_evidence_texts(
            snapshot, source_types=_PRIMARY_EVIDENCE_TYPES
        )
        evidence_texts = self._collect_evidence_texts(snapshot)

        primary_evidence_qtys = [
            q for text in primary_evidence_texts for q in self._matcher.extract_quantities(text)
        ]
        prompt_qtys = [q for text in prompt_texts for q in self._matcher.extract_quantities(text)]
        extra_evidence_texts = self._collect_evidence_texts(
            snapshot,
            source_types=frozenset(
                {
                    EvidenceSourceType.PYTHON_SANDBOX,
                    EvidenceSourceType.Z3_SOLVER,
                    EvidenceSourceType.WEB_FETCH,
                    EvidenceSourceType.WEB_SEARCH,
                }
            ),
        )
        extra_evidence_qtys = [
            q for text in extra_evidence_texts for q in self._matcher.extract_quantities(text)
        ]
        assumption_qtys = [
            q for text in assumption_texts for q in self._matcher.extract_quantities(text)
        ]
        primary_backing_qtys = [*prompt_qtys, *primary_evidence_qtys]
        backing_qtys = [*primary_backing_qtys, *extra_evidence_qtys]

        for url in self._matcher.extract_urls(final_text):
            if url not in allowed_urls:
                tickets.append(
                    self._make_ticket(
                        target_node_id="synthesis",
                        defect_class=DefectClass.CITATION_FORGERY,
                        concrete_evidence=(
                            f"Synthesis introduced unverified URL '{url}' not in PROMPT_FACT or "
                            "logged web evidence."
                        ),
                        required_fix="Strip the unverified URL from final synthesis prose.",
                    )
                )

        for qty in self._matcher.extract_quantities(
            final_text, mask_code_blocks=True, mask_inline_code=is_build_mode
        ):
            if is_build_mode and _is_design_default_line(final_text, qty.span_start, qty.span_end):
                continue
            if not self._match_quantity_against_figures(
                qty,
                active_figures,
                assumption_qtys,
                backing_qtys,
                inactive_figures,
                primary_backing_qtys=primary_backing_qtys,
                backing_texts=(*prompt_texts, *evidence_texts),
            ):
                tickets.append(
                    self._make_ticket(
                        target_node_id="synthesis",
                        defect_class=DefectClass.UNSOURCED_FIGURE,
                        concrete_evidence=(
                            f"Synthesis introduced unbacked figure '{qty.raw_text}' absent from "
                            "the Approved SCADG."
                        ),
                        required_fix="Remove or replace the hallucinated figure with approved SCADG figures.",
                    )
                )

        return tickets


__all__ = [
    "DeterministicGate",
    "ExtractedQuantity",
    "NumericMatcher",
    "normalize_value_and_unit",
    "scan_thought_hesitation",
    "strip_unbacked_tokens",
]
