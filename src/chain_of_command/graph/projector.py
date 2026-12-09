"""KV-cache prefix-ordered prompt builder, suffix budgeter, and MARCH blind audit projector."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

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
    GraphSnapshot,
    NodeStatus,
    PromptFactNode,
    TaskNode,
)
from chain_of_command.graph.scadg import iter_snapshot_nodes

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},;]+", re.IGNORECASE)
_AUDIT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(\d[\d,]*(?:\.\d+)?)(?:\s*(k|m|b|thousand|million|billion)\b)?",
    re.IGNORECASE,
)
_AUDIT_SCALE_MAP: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
}
_INACTIVE_BRIEF_STATUSES = frozenset({NodeStatus.REJECTED, NodeStatus.SUPERSEDED, NodeStatus.STALE})
_INACTIVE_OUTLINE_STATUSES = frozenset(
    {NodeStatus.REJECTED, NodeStatus.SUPERSEDED, NodeStatus.STALE, NodeStatus.DISPUTED}
)


def _extract_audit_nums(text: str) -> set[float]:
    nums: set[float] = set()
    for m in _AUDIT_NUM_RE.finditer(text):
        raw = m.group(1).replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        suffix = (m.group(2) or "").lower()
        if suffix in _AUDIT_SCALE_MAP:
            val *= _AUDIT_SCALE_MAP[suffix]
        if abs(val) > 12.0 or "." in raw:
            nums.add(round(val, 2))
    return nums


def _extract_urls(text: str) -> list[str]:
    return [
        cleaned for m in _URL_RE.finditer(text) if (cleaned := m.group(0).rstrip(".,;:!?)]}\"'"))
    ]


def _format_prompt_fact_pointer(pf: PromptFactNode) -> str:
    loc = pf.line_ref or (
        f"span {pf.span_start}:{pf.span_end}" if pf.span_end > pf.span_start else ""
    )
    loc_tag = f" [{loc}]" if loc else ""
    if pf.key and pf.value:
        return f"@{pf.id}: {pf.key}={pf.value}{loc_tag}"
    if pf.key or pf.value:
        return f"@{pf.id}: {pf.key or pf.value}{loc_tag}"
    preview = " ".join(pf.quote.split())
    if len(preview) > 64:
        preview = preview[:61] + "..."
    return f"@{pf.id}:{loc_tag or ' span'} {preview}".strip()


def _node_citations(node: Any) -> list[str]:
    if isinstance(node, FigureNode):
        return list(node.source_ids)
    if isinstance(node, ClaimNode):
        return list(node.supported_by)
    if isinstance(node, DecisionNode):
        return [*node.rationale_ids, *node.depends_on, *node.conditional_on]
    return []


def _format_audit_node(node: Any) -> str:
    if isinstance(node, PromptFactNode):
        loc = f" [{node.line_ref}]" if node.line_ref else ""
        return f"PROMPT_FACT {node.id}{loc}: {node.quote}"
    if isinstance(node, EvidenceNode):
        excerpt = node.quote_or_stdout[:1200]
        url_part = f" url={node.url}" if node.url else ""
        code_part = (
            f" [code: {node.code.strip()[:400]}]"
            if node.source_type == EvidenceSourceType.PYTHON_SANDBOX
            and node.code
            and len(excerpt) < 160
            else ""
        )
        return (
            f"EVIDENCE {node.id} [{node.source_type.value}] locator={node.locator}"
            f"{url_part}: {excerpt}{code_part}"
        )
    if isinstance(node, FigureNode):
        return (
            f"FIGURE {node.id}: ({node.entity}, {node.metric}, {node.time_scope}) = "
            f"{node.raw_text} [val={node.value:g}, unit={node.unit or '-'}, "
            f"denom={node.denominator}, origin={node.origin.value}, "
            f"status={node.status.value}, source_ids={node.source_ids}]"
        )
    if isinstance(node, AssumptionNode):
        return (
            f"ASSUMPTION {node.id} [status={node.status.value}]: "
            f"{node.parameter_name}={node.assumed_value_or_range} "
            f"(threshold={node.sensitivity_threshold}) | {node.statement}"
        )
    if isinstance(node, ClaimNode):
        return (
            f"CLAIM {node.id} [{node.epistemic_tier.value}, status={node.status.value}, "
            f"supported_by={node.supported_by}]: {node.text}"
        )
    if isinstance(node, DecisionNode):
        return (
            f"DECISION {node.id} [status={node.status.value}, rationale_ids={node.rationale_ids}, "
            f"depends_on={node.depends_on}, conditional_on={node.conditional_on}]: {node.action}"
        )
    if isinstance(node, ConstraintNode):
        return (
            f"CONSTRAINT {node.id} [status={node.status.value}]: "
            f"{node.description} | expr={node.expression_py}"
        )
    return ""


def _fit_within_chars(header: str, sections: list[tuple[str, list[str]]], max_chars: int) -> str:
    if len(header) >= max_chars:
        return header[:max_chars].rstrip()

    chunks: list[str] = [header]
    used = len(header)
    for title, items in sections:
        if not items:
            continue
        sec_head = f"\n\n{title}:"
        if used + len(sec_head) + 2 > max_chars:
            continue
        sec_lines = [sec_head]
        sec_len = len(sec_head)
        added_item = False
        for item in items:
            line = f"\n- {item}"
            if used + sec_len + len(line) > max_chars:
                continue
            sec_lines.append(line)
            sec_len += len(line)
            added_item = True
        if not added_item:
            continue
        chunks.extend(sec_lines)
        used += sec_len
    return "".join(chunks)


def split_static_prefix_messages(
    static_prefix: str,
    user_content: str,
) -> list[dict[str, str]]:
    """Keep immutable Constitution in `system` and move `[STATIC PREFIX B]` into leading `user`."""
    marker = "[STATIC PREFIX B]"
    idx = static_prefix.find(marker)
    if idx != -1:
        prefix_a = static_prefix[:idx].strip() or "[STATIC PREFIX A]"
        prefix_b = static_prefix[idx:].strip()
        combined_user = f"{prefix_b}\n---\n{user_content.lstrip()}"
        return [
            {"role": "system", "content": prefix_a},
            {"role": "user", "content": combined_user},
        ]
    return [
        {"role": "system", "content": static_prefix},
        {"role": "user", "content": user_content},
    ]


class PromptProjector:
    """KV-cache prefix-ordered prompt builder implementing `PromptProjectorProtocol`."""

    def __init__(
        self,
        epistemic_constitution: str,
        meta_skills: Mapping[str, str] | None = None,
    ) -> None:
        if not epistemic_constitution or not epistemic_constitution.strip():
            raise ValueError("epistemic_constitution must be non-empty.")
        self._constitution = epistemic_constitution.strip()
        self._meta_skills: dict[str, str] = {str(k): str(v) for k, v in (meta_skills or {}).items()}

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Deterministic ~4 chars/token budget estimator matching Spec §5.3."""
        if not text:
            return 0
        return max(1, len(text) // 4)

    def build_static_prefix(
        self,
        user_prompt: str,
        prompt_facts: list[PromptFactNode],
        invariants: list[str],
    ) -> str:
        """Build byte-identical `[STATIC PREFIX A + B]` frozen for every call inside a run."""
        facts_sorted = sorted(prompt_facts, key=lambda pf: pf.id)
        fact_lines = (
            "\n".join(f"- {_format_prompt_fact_pointer(pf)}" for pf in facts_sorted)
            if facts_sorted
            else "- (none)"
        )
        invariants_sorted = sorted({inv.strip() for inv in invariants if inv.strip()})
        inv_lines = (
            "\n".join(f"- {inv}" for inv in invariants_sorted) if invariants_sorted else "- (none)"
        )
        return (
            f"[STATIC PREFIX A]\n{self._constitution}\n\n"
            f"[STATIC PREFIX B]\n"
            f"USER_PROMPT:\n{user_prompt.strip()}\n\n"
            f"PROMPT_FACTS:\n{fact_lines}\n\n"
            f"GLOBAL_INVARIANTS:\n{inv_lines}"
        )

    def compile_worker_brief(
        self,
        snapshot: GraphSnapshot,
        task: TaskNode,
        suffix_budget_tokens: int,
        *,
        verification_mode: str = "epistemic",
    ) -> str:
        """Build strictly `[DYNAMIC SUFFIX]` within `suffix_budget_tokens` without touching Prefix A+B."""
        if suffix_budget_tokens <= 0:
            raise ValueError("suffix_budget_tokens must be positive.")

        skill_doc = self._meta_skills.get(task.meta_skill, "").strip()
        objective = task.objective.strip()
        if len(objective) > 400:
            objective = f"{objective[:376].rstrip()}... (see USER_PROMPT)"
        role_parts = [
            f"[DYNAMIC SUFFIX]\nTASK {task.task_id}: {task.title}",
            f"Assigned Agent: {task.assigned_agent}",
            f"Objective: {objective}",
            f"Meta-Skill ({task.meta_skill}): {skill_doc}"
            if skill_doc
            else f"Meta-Skill: {task.meta_skill}",
        ]
        if task.depends_on:
            role_parts.append(f"Depends On Tasks: {', '.join(task.depends_on)}")
        if task.forbidden_overlap:
            role_parts.append(f"Forbidden Overlap: {', '.join(task.forbidden_overlap)}")
        peers = [
            f"{t.assigned_agent} ({t.task_id}: {t.title})"
            for t in snapshot.tasks
            if t.assigned_agent and t.assigned_agent != task.assigned_agent
        ]
        if peers:
            role_parts.append(
                f"Peer Specialists: {', '.join(peers)} — STRICT SCOPE: work ONLY on your own Task "
                "Objective and Editable Globs; do NOT read, edit, or emit figures/claims/decisions "
                "for files or subsystems owned by Peer Specialists."
            )
        max_chars = suffix_budget_tokens * 4
        if task.owner_globs:
            role_parts.append(f"Editable Globs: {', '.join(task.owner_globs)}")
        if task.verification_checklist:
            role_parts.append(f"Checklist: {'; '.join(task.verification_checklist)}")
        if verification_mode == "build":
            if task.owner_globs:
                role_parts.append(
                    "Mode: BUILD — apply file changes via stage_file_edit or include runnable fenced blocks "
                    "(```lang); label unprompted engineering defaults [DESIGN_DEFAULT] in prose; NEVER fabricate E_* IDs."
                )
            else:
                role_parts.append(
                    "Mode: BUILD — emit the COMPLETE self-contained runnable deliverable inside fenced code blocks "
                    "(```lang) in draft_text directly on your first response (skip python_sandbox for pure HTML/CSS/JS/UI "
                    "unless computing non-trivial math); put unprompted design choices in ASSUMPTION/[DESIGN_DEFAULT] "
                    "(only set origin='COMPUTED' if citing real E_sbx_*); NEVER fabricate E_* IDs."
                )
        role_header = "\n".join(role_parts)

        parent_agents = {
            t.assigned_agent for t in snapshot.tasks if t.task_id in set(task.depends_on)
        }
        own_node_ids: set[str] = set()
        for coll in (snapshot.figures, snapshot.assumptions, snapshot.claims, snapshot.decisions):
            own_node_ids.update(n.id for n in coll if n.owner_agent == task.assigned_agent)

        constraint_ids = {k.id for k in snapshot.constraints}
        seen_tickets: set[tuple[str, str]] = set()
        ticket_lines: list[str] = []
        for t in reversed(snapshot.rejections):
            if t.target_node_id not in {task.task_id, *own_node_ids, *constraint_ids}:
                continue
            t_key = (t.target_node_id, t.defect_class.value)
            if t_key in seen_tickets:
                continue
            seen_tickets.add(t_key)
            ticket_lines.append(
                f"[{t.defect_class.value}] target={t.target_node_id}: {t.concrete_evidence} | Fix: {t.required_fix}"
            )

        if ticket_lines:
            header_cap = max(400, int(max_chars * 0.55))
            if len(role_header) > header_cap:
                role_header = role_header[: header_cap - 16].rstrip() + "\n... [header capped]"

        constraint_lines = [
            f"@{k.id}: {k.description} [{k.expression_py}]"
            for k in snapshot.constraints
            if k.status not in _INACTIVE_BRIEF_STATUSES
        ]

        parent_items: list[tuple[int, str]] = []
        for fig in snapshot.figures:
            if fig.status in _INACTIVE_BRIEF_STATUSES:
                continue
            rank = (
                0 if (fig.owner_agent in parent_agents or fig.status == NodeStatus.VERIFIED) else 1
            )
            srcs = ",".join(f"@{s}" for s in fig.source_ids)
            parent_items.append(
                (
                    rank,
                    f"@{fig.id} {fig.entity}.{fig.metric}={fig.raw_text} [{fig.status.value}]"
                    + (f" src=[{srcs}]" if srcs else ""),
                )
            )
        for dec in snapshot.decisions:
            if dec.status in _INACTIVE_BRIEF_STATUSES:
                continue
            rank = (
                0 if (dec.owner_agent in parent_agents or dec.status == NodeStatus.VERIFIED) else 1
            )
            parent_items.append((rank, f"@{dec.id} [{dec.status.value}] {dec.action}"))
        for claim in snapshot.claims:
            if claim.status in _INACTIVE_BRIEF_STATUSES:
                continue
            rank = (
                0
                if (claim.owner_agent in parent_agents or claim.status == NodeStatus.VERIFIED)
                else 1
            )
            parent_items.append(
                (
                    rank,
                    f"@{claim.id} [{claim.epistemic_tier.value}/{claim.status.value}] {claim.text}",
                )
            )
        parent_items.sort(key=lambda item: item[0])
        scadg_lines = [text for _, text in parent_items]

        active_ids = snapshot.all_node_ids()
        for coll in (snapshot.figures, snapshot.assumptions, snapshot.claims, snapshot.decisions):
            for n in coll:
                if n.status in _INACTIVE_BRIEF_STATUSES:
                    active_ids.discard(n.id)

        assumption_conflict_lines = [
            f"@{a.id}: {a.parameter_name}={a.assumed_value_or_range} (threshold: {a.sensitivity_threshold})"
            for a in snapshot.assumptions
            if a.status not in _INACTIVE_BRIEF_STATUSES
        ]
        assumption_conflict_lines.extend(
            f"CONFLICT {e.source_id} <-> {e.target_id}: {e.reason}"
            for e in snapshot.edges
            if e.edge_type == EdgeType.CONTRADICTS
            and e.source_id in active_ids
            and e.target_id in active_ids
        )

        # Reference EvidenceNodes by compact locator only — never embed raw tool dumps.
        evidence_lines = [
            f"@{ev.id} [{ev.source_type.value}] {ev.locator}" for ev in snapshot.evidence
        ]

        sections = [
            ("REWORK_TICKETS", ticket_lines),
            ("ACTIVE_CONSTRAINTS", constraint_lines),
            ("VERIFIED_AND_PARENT_SCADG", scadg_lines),
            ("ASSUMPTIONS_AND_CONFLICTS", assumption_conflict_lines),
            ("EVIDENCE_REFS", evidence_lines),
        ]
        return _fit_within_chars(role_header, sections, max_chars=suffix_budget_tokens * 4)

    def compile_audit_slice(
        self,
        snapshot: GraphSnapshot,
        target_node_ids: list[str],
    ) -> str:
        """Build MARCH context-blind audit slice with zero worker identities or task prose."""
        node_map: dict[str, Any] = {item.id: item for item in iter_snapshot_nodes(snapshot)}

        target_set = set(target_node_ids)
        # Expand upstream citations transitively so audits see exact supporting spans.
        cited_ids: set[str] = set()
        frontier: list[str] = list(dict.fromkeys(target_node_ids))
        visited: set[str] = set()
        while frontier:
            nid = frontier.pop()
            if nid in visited:
                continue
            visited.add(nid)
            node = node_map.get(nid)
            if node is None:
                continue
            for ref in _node_citations(node):
                if ref not in target_set:
                    cited_ids.add(ref)
                if ref not in visited:
                    frontier.append(ref)

        lines: list[str] = ["BLIND AUDIT SLICE (PERSUASION & IDENTITY STRIPPED)"]
        seen_target_ids: set[str] = set()
        slice_body: list[str] = []
        for nid in target_node_ids:
            if nid in seen_target_ids:
                continue
            seen_target_ids.add(nid)
            node = node_map.get(nid)
            if node is None or getattr(node, "status", None) in _INACTIVE_BRIEF_STATUSES:
                continue
            formatted = _format_audit_node(node)
            if formatted:
                slice_body.append(formatted)

        # Pull in prompt_facts whose numeric inputs or bound keys match the audited slice so
        # blind auditors never false-positive on user-supplied caps/thresholds missing from citations.
        prelim_text = "\n".join(slice_body)
        prelim_nums = _extract_audit_nums(prelim_text)
        prelim_lower = prelim_text.lower()
        for pf in snapshot.prompt_facts:
            if pf.id in cited_ids or pf.id in target_set:
                continue
            pf_nums = _extract_audit_nums(f"{pf.quote} {pf.value or ''}")
            key_hit = bool(
                pf.key and len(pf.key.strip()) >= 4 and pf.key.strip().lower() in prelim_lower
            )
            if (pf_nums & prelim_nums) or key_hit:
                cited_ids.add(pf.id)

        target_owners = {
            owner
            for nid in target_node_ids
            if (node := node_map.get(nid)) is not None
            and isinstance(owner := getattr(node, "owner_agent", None), str)
            and owner
        }
        relevant_patches = [
            p
            for p in snapshot.patches
            if not target_owners
            or p.agent_id in target_owners
            or p.patch_id in cited_ids
            or p.patch_id in target_set
        ]
        patched_paths = {p.relative_path for p in relevant_patches}
        lines.extend(slice_body)
        for cid in sorted(cited_ids):
            cnode = node_map.get(cid)
            if cnode is None or getattr(cnode, "status", None) in _INACTIVE_BRIEF_STATUSES:
                continue
            formatted = _format_audit_node(cnode)
            if (
                formatted
                and patched_paths
                and isinstance(cnode, EvidenceNode)
                and cnode.source_type == EvidenceSourceType.FILE
                and cnode.locator.split(":", 1)[0] in patched_paths
            ):
                rel_loc = cnode.locator.split(":", 1)[0]
                formatted = (
                    f"[PRE_EDIT_FILE_SNAPSHOT — SUPERSEDED BY STAGED_PATCH path={rel_loc}] "
                    + formatted
                )
            if formatted:
                lines.append(formatted)

        for patch in relevant_patches:
            excerpt = patch.new_content[:4000]
            lines.append(
                f"STAGED_PATCH {patch.patch_id} (ACTIVE PROPOSED FILE STATE for path={patch.relative_path}) "
                f"path={patch.relative_path}: {excerpt}"
            )

        return "\n".join(lines)

    def compile_synthesis_outline(self, snapshot: GraphSnapshot) -> str:
        """Build Approved-SCADG-only outline (zero agent IDs, separating assumptions/gaps/branches)."""
        sections: list[str] = ["APPROVED SCADG SYNTHESIS OUTLINE"]

        active_figs = [f for f in snapshot.figures if f.status not in _INACTIVE_OUTLINE_STATUSES]
        sections.append("VERIFIED_FIGURES:")
        if active_figs:
            sections.extend(
                f"- @{f.id} ({f.entity}.{f.metric}, scope={f.time_scope}, denom={f.denominator}) = "
                f"{f.raw_text} [origin={f.origin.value}, sources={f.source_ids}]"
                for f in active_figs
            )
        else:
            sections.append("- (none)")

        cited_ev_ids: set[str] = set()
        for f in active_figs:
            cited_ev_ids.update(f.source_ids)
        for c in snapshot.claims:
            if c.status not in _INACTIVE_OUTLINE_STATUSES:
                cited_ev_ids.update(c.supported_by)

        core_evidence: list[EvidenceNode] = []
        uncited_web_fetch: list[EvidenceNode] = []
        uncited_web_search: list[EvidenceNode] = []
        for ev in snapshot.evidence:
            if not (ev.verified and ev.quote_or_stdout.strip()):
                continue
            if (
                ev.source_type
                in {
                    EvidenceSourceType.PYTHON_SANDBOX,
                    EvidenceSourceType.Z3_SOLVER,
                    EvidenceSourceType.FILE,
                }
                or ev.id in cited_ev_ids
            ):
                core_evidence.append(ev)
            elif ev.source_type == EvidenceSourceType.WEB_FETCH:
                uncited_web_fetch.append(ev)
            elif ev.source_type == EvidenceSourceType.WEB_SEARCH:
                uncited_web_search.append(ev)

        uncited_web = (uncited_web_fetch + uncited_web_search)[:6]
        if core_evidence or uncited_web:
            sections.append("\nVERIFIED_EVIDENCE:")
            sections.extend(
                f"- @{ev.id} [{ev.source_type.value}] {ev.locator}: {ev.quote_or_stdout.strip()[:600]}"
                for ev in core_evidence
            )
            sections.extend(
                f"- @{ev.id} [{ev.source_type.value}] {ev.locator}: {ev.quote_or_stdout.strip()[:300]}"
                for ev in uncited_web
            )

        active_claims = [c for c in snapshot.claims if c.status not in _INACTIVE_OUTLINE_STATUSES]
        solid_claims = [
            c
            for c in active_claims
            if c.epistemic_tier
            not in {EpistemicTier.EXPLICIT_ASSUMPTION, EpistemicTier.KNOWLEDGE_GAP}
        ]
        assumption_claims = [
            c for c in active_claims if c.epistemic_tier == EpistemicTier.EXPLICIT_ASSUMPTION
        ]
        gap_claims = [c for c in active_claims if c.epistemic_tier == EpistemicTier.KNOWLEDGE_GAP]

        sections.append("\nVERIFIED_CLAIMS:")
        sections.extend(
            f"- @{c.id} [{c.epistemic_tier.value}] {c.text} (supported_by={c.supported_by})"
            for c in solid_claims
        )
        if not solid_claims:
            sections.append("- (none)")

        active_assumptions = [
            a for a in snapshot.assumptions if a.status not in _INACTIVE_OUTLINE_STATUSES
        ]
        sections.append("\nEXPLICIT_ASSUMPTIONS_AND_THRESHOLDS:")
        for a in active_assumptions:
            sections.append(
                f"- @{a.id} {a.parameter_name}={a.assumed_value_or_range} "
                f"(sensitivity={a.sensitivity_threshold}): {a.statement}"
            )
        for c in assumption_claims:
            tag = (
                ""
                if c.text.lstrip().startswith("[EXPLICIT_ASSUMPTION]")
                else "[EXPLICIT_ASSUMPTION] "
            )
            sections.append(f"- @{c.id} {tag}{c.text}")
        if not active_assumptions and not assumption_claims:
            sections.append("- (none)")

        sections.append("\nKNOWLEDGE_GAPS:")
        for c in gap_claims:
            tag = "" if c.text.lstrip().startswith("[KNOWLEDGE_GAP]") else "[KNOWLEDGE_GAP] "
            sections.append(f"- @{c.id} {tag}{c.text}")
        if not gap_claims:
            sections.append("- (none)")

        active_decisions = [
            d for d in snapshot.decisions if d.status not in _INACTIVE_OUTLINE_STATUSES
        ]
        sections.append("\nDECISIONS_AND_CONDITIONAL_BRANCHES:")
        for d in active_decisions:
            cond = f" [CONDITIONAL_ON {d.conditional_on}]" if d.conditional_on else ""
            sections.append(
                f"- @{d.id}{cond}: {d.action} (rationale={d.rationale_ids}, depends_on={d.depends_on})"
            )
        if not active_decisions:
            sections.append("- (none)")

        active_ids: set[str] = {
            *(n.id for n in active_figs),
            *(n.id for n in active_assumptions),
            *(n.id for n in active_claims),
            *(n.id for n in active_decisions),
        }
        active_conflicts = [
            e
            for e in snapshot.edges
            if e.edge_type == EdgeType.CONTRADICTS
            and e.source_id in active_ids
            and e.target_id in active_ids
        ]
        if active_conflicts:
            sections.append("\nUNRESOLVED_CONFLICTS:")
            sections.extend(
                f"- {e.source_id} <-> {e.target_id}: {e.reason}" for e in active_conflicts
            )

        allowed_urls: list[str] = []
        seen_urls: set[str] = set()

        def _add_urls(candidates: Sequence[str]) -> None:
            for u in candidates:
                if u not in seen_urls:
                    seen_urls.add(u)
                    allowed_urls.append(u)

        for pf in snapshot.prompt_facts:
            _add_urls(_extract_urls(pf.quote))
            if pf.value:
                _add_urls(_extract_urls(pf.value))
        for ev in snapshot.evidence:
            if ev.source_type in {EvidenceSourceType.WEB_SEARCH, EvidenceSourceType.WEB_FETCH}:
                if ev.url:
                    _add_urls([ev.url.rstrip(".,;:!?)]}\"'")])
                _add_urls(_extract_urls(ev.quote_or_stdout))

        sections.append("\nALLOWED_URLS:")
        sections.extend(f"- {u}" for u in allowed_urls)
        if not allowed_urls:
            sections.append("- (none)")

        if snapshot.patches:
            sections.append("\nSTAGED_FILE_EDITS:")
            seen_paths: set[str] = set()
            for patch in snapshot.patches:
                if patch.relative_path not in seen_paths:
                    seen_paths.add(patch.relative_path)
                    sections.append(f"- {patch.relative_path} (staged edit verified)")

        return "\n".join(sections)


__all__ = ["PromptProjector", "split_static_prefix_messages"]
