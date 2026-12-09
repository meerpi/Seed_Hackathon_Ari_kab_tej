"""Stage 3B Context-Blind MARCH Auditors, Trace Inversion, Z3 Contradiction Prover & Prompt-Free EVSE.

Owned by Lane 2 (Kabir). Implements `BlindAuditorsProtocol` from `contracts.py`.
Zero worker identity leakage, zero persuasive narrative exposure, and strictly prompt-free
(`thinking_mode="off"`, `max_tokens=128`) closed-book EVSE consistency probes.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

from chain_of_command.agents.det_gate import _TransientSCADG
from chain_of_command.contracts import (
    BudgetGovernorProtocol,
    LLMClientProtocol,
    PromptProjectorProtocol,
    SandboxProtocol,
    SCADGProtocol,
)
from chain_of_command.graph.models import (
    AuditVerdict,
    ClaimNode,
    DefectClass,
    EpistemicTier,
    GraphSnapshot,
    NodeStatus,
    RejectionTicket,
)
from chain_of_command.scheduler.loop_control import validate_ticket_contract

_AGENT_ID_SCRUB_RE = re.compile(r"\b(?:spec|specialist|worker|agent)[_\-\s]?\d+\b", re.IGNORECASE)
_AFFIRMATIVE_RE = re.compile(r"\b(?:TRUE|YES|VERIFIED|SUPPORTED|ESTABLISHED)\b", re.IGNORECASE)
_NEGATIVE_RE = re.compile(
    r"\b(?:FALSE|NO|NOT|NEVER|CANNOT|CAN['’]?T|ISN['’]?T|AREN['’]?T|DOESN['’]?T|"
    r"UNCERTAIN|UNVERIFIED|UNSUPPORTED|CONFLICTING|UNKNOWN|INCORRECT|INACCURATE)\b",
    re.IGNORECASE,
)
_Z3_UNSAT_LINE_RE = re.compile(r"(?i)(?:\bunsat\b|^\s*contradiction(?:\s*[:!-].*)?\s*$)")
_Z3_NEGATED_UNSAT_RE = re.compile(
    r"(?i)(?:\b(?:no|not|without|zero)\s+(?:unsat|contradiction)\b"
    r"|\b(?:unsat|contradiction)\s*[:=-]\s*(?:none|false|no|0|absent)\b)"
)

_EVSE_TEMPLATES: tuple[str, str, str] = (
    "Evaluate the following standalone general statement strictly from established factual "
    "knowledge. Reply with a single verdict word (TRUE, FALSE, or UNCERTAIN) followed by one "
    "brief sentence:\nStatement: {claim}",
    "Is the following general domain principle universally well-established and accurate? "
    "Answer TRUE, FALSE, or UNCERTAIN:\nStatement: {claim}",
    "Closed-book factual consistency check. Without assuming any external context, classify "
    "this claim as TRUE, FALSE, or UNCERTAIN:\nStatement: {claim}",
)


def _scrub_identities(text: str, snapshot: GraphSnapshot | None = None) -> str:
    """Defense-in-depth scrubbing of numbered and named worker identifiers from blind audit slices."""
    scrubbed = _AGENT_ID_SCRUB_RE.sub("[REDACTED_OWNER]", text)
    if snapshot is None:
        return scrubbed
    owners = {
        n.owner_agent.strip()
        for coll in (
            snapshot.figures,
            snapshot.assumptions,
            snapshot.claims,
            snapshot.decisions,
            snapshot.evidence,
            snapshot.constraints,
        )
        for n in coll
        if n.owner_agent and n.owner_agent.strip().lower() not in {"system", "lead"}
    } | {
        t.assigned_agent.strip()
        for t in snapshot.tasks
        if t.assigned_agent and t.assigned_agent.strip().lower() not in {"system", "lead"}
    }
    for owner in sorted(owners, key=len, reverse=True):
        scrubbed = re.sub(
            rf"\b{re.escape(owner)}\b",
            "[REDACTED_OWNER]",
            scrubbed,
            flags=re.IGNORECASE,
        )
    return scrubbed


def _first_active_node_id(snapshot: GraphSnapshot, preferred: list[str] | None = None) -> str:
    if preferred:
        return preferred[0]
    inactive = {NodeStatus.REJECTED, NodeStatus.SUPERSEDED, NodeStatus.STALE, NodeStatus.DISPUTED}
    for coll in (snapshot.decisions, snapshot.claims, snapshot.figures, snapshot.constraints):
        for node in coll:
            if node.status not in inactive:
                return node.id
    return ""


def _stdout_proves_unsat(stdout: str) -> bool:
    for line in stdout.splitlines():
        if _Z3_NEGATED_UNSAT_RE.search(line):
            continue
        if _Z3_UNSAT_LINE_RE.search(line):
            return True
    return False


_NON_DEFECT_CLASSES: frozenset[str] = frozenset(
    {"NONE", "NO_DEFECT", "VALID", "VERIFIED", "OK", "PASS", "PASSED", "N/A", "NA"}
)
_NO_FIX_RE = re.compile(
    r"^(?:no(?:ne|\s+fix|\s+action|\s+change|\s+issue|\s+defect)s?(?:\s+needed|\s+required)?|n/?a|valid|verified|already\s+verified|ok)\b",
    re.IGNORECASE,
)


def _parse_defect_class(raw: Any, default: DefectClass) -> DefectClass:
    if isinstance(raw, DefectClass):
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip().upper()
        for member in DefectClass:
            if member.value == cleaned:
                return member
    return default


def _parse_tickets_from_payload(
    payload: dict[str, Any] | None,
    auditor_name: str,
    default_defect: DefectClass,
) -> list[RejectionTicket]:
    if not payload:
        return []
    raw_items = payload.get("tickets")
    if not isinstance(raw_items, list):
        return []

    tickets: list[RejectionTicket] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_defect = str(item.get("defect_class") or "").strip().upper()
        if raw_defect in _NON_DEFECT_CLASSES:
            continue
        required_fix = str(item.get("required_fix") or "").strip()
        if _NO_FIX_RE.match(required_fix):
            continue
        ticket = RejectionTicket(
            ticket_id=str(item.get("ticket_id") or f"aud_{uuid.uuid4().hex[:8]}"),
            target_node_id=str(item.get("target_node_id") or "").strip(),
            defect_class=_parse_defect_class(item.get("defect_class"), default_defect),
            auditor_name=auditor_name,
            concrete_evidence=str(item.get("concrete_evidence") or "").strip(),
            required_fix=required_fix,
            severity="soft" if str(item.get("severity", "hard")).lower() == "soft" else "hard",
        )
        if validate_ticket_contract(ticket):
            tickets.append(ticket)
    return tickets


class BlindAuditors:
    """Stage 3B persuasion-stripped blind MARCH auditors + Z3 prover + prompt-free EVSE."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        projector: PromptProjectorProtocol,
        sandbox: SandboxProtocol,
        budget: BudgetGovernorProtocol,
        scadg: SCADGProtocol | None = None,
    ) -> None:
        self._llm = llm
        self._projector = projector
        self._sandbox = sandbox
        self._budget = budget
        self._scadg = scadg

    def _sandbox_scadg(self, snapshot: GraphSnapshot) -> SCADGProtocol:
        return self._scadg if self._scadg is not None else _TransientSCADG(snapshot)

    async def _run_single_auditor(
        self,
        *,
        auditor_name: str,
        system_prompt: str,
        audit_slice: str,
        default_defect: DefectClass,
        snapshot: GraphSnapshot,
        allow_script: bool = False,
        fallback_node_ids: list[str] | None = None,
    ) -> tuple[list[RejectionTicket], int]:
        if self._budget.exhausted():
            return [], 0

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": audit_slice},
        ]
        resp, parsed = await self._llm.complete_json_with_repair(
            messages,
            max_tokens=768,
            thinking_mode="off",
        )
        self._budget.record_call(resp.input_tokens, resp.output_tokens)
        for _ in range(int(getattr(self._llm, "last_repair_calls", 0) or 0)):
            self._budget.record_call(0, 0)

        payload = parsed.payload if isinstance(parsed.payload, dict) else None
        immutable_ids = {p.id for p in snapshot.prompt_facts} | {e.id for e in snapshot.evidence}
        valid_mutable_ids = (
            set(fallback_node_ids)
            if fallback_node_ids is not None
            else (snapshot.all_node_ids() - immutable_ids)
        )
        tickets = [
            tk
            for tk in _parse_tickets_from_payload(payload, auditor_name, default_defect)
            if tk.target_node_id not in immutable_ids and tk.target_node_id in valid_mutable_ids
        ]

        if allow_script and payload:
            script = str(payload.get("z3_script") or payload.get("python_script") or "").strip()
            if script:
                ev, res = await self._sandbox.execute(
                    script,
                    self._sandbox_scadg(snapshot),
                    auditor_name,
                )
                is_unsat = _stdout_proves_unsat(res.stdout)
                is_explicit_assertion = (
                    not res.ok
                    and not res.timed_out
                    and (res.error or "").startswith("AssertionError:")
                )
                if (res.ok and is_unsat) or is_explicit_assertion:
                    raw_target = str(payload.get("target_node_id") or "").strip()
                    target_id = (
                        raw_target
                        if raw_target
                        and raw_target not in immutable_ids
                        and raw_target in valid_mutable_ids
                        else _first_active_node_id(snapshot, fallback_node_ids)
                    )
                    proof = (res.stdout.strip() or res.error or res.stderr.strip())[:300]
                    ticket = RejectionTicket(
                        ticket_id=f"z3_{uuid.uuid4().hex[:8]}",
                        target_node_id=target_id,
                        defect_class=DefectClass.CONTRADICTION,
                        auditor_name=auditor_name,
                        concrete_evidence=(
                            f"Z3/Python formal check ({ev.id}) proved contradiction/infeasibility: {proof}"
                        ),
                        required_fix=(
                            "Reconcile the conflicting numeric/schedule/budget premises or split into "
                            "explicit CONDITIONAL_ON branches."
                        ),
                        severity="hard",
                    )
                    if validate_ticket_contract(ticket):
                        tickets.append(ticket)

        return tickets, 1

    async def audit_specialist(
        self,
        snapshot: GraphSnapshot,
        task_id: str,
        node_ids: list[str],
        merged: bool,
        *,
        verification_mode: str = "epistemic",
    ) -> AuditVerdict:
        """Run Stage 3B blind audit on a stripped slice (1 call if merged/LOW_MEM, else 3 concurrent)."""
        raw_slice = self._projector.compile_audit_slice(snapshot, node_ids)
        blind_slice = _scrub_identities(raw_slice, snapshot)
        build_clause = (
            " BUILD MODE: Do NOT flag standard unprompted engineering defaults "
            "([DESIGN_DEFAULT], CSS/UI sizing, canvas/grid dimensions, colors, animation/loop timings) "
            "as ungrounded claims unless they contradict an explicit PROMPT_FACT/CONSTRAINT or cause "
            "a functional bug."
            if verification_mode.strip().lower() == "build"
            else ""
        )

        all_tickets: list[RejectionTicket] = []
        calls_used = 0

        staged_patch_note = (
            " Audit ONLY the target nodes in this slice—never reject a task for omitting unrelated files or "
            "constraints owned by sibling parallel tasks. When STAGED_PATCH records exist, PRE_EDIT_FILE_SNAPSHOT "
            "E_file_* records show disk state BEFORE patching, while STAGED_PATCH shows the ACTIVE PROPOSED CODE. "
            "Verify patched claims/figures directly against STAGED_PATCH and E_sbx_*—never reject STAGED_PATCH-backed "
            "claims for differing from pre-edit snapshots or SPEC E_file_* inputs, ignore earlier blocked CLI/subprocess "
            "probes once STAGED_PATCH plus direct Python checks verify behavior, keep concrete_evidence under 140 chars, "
            "and emit tickets ONLY for real defects needing fixes (return {\"tickets\": []} when valid—NEVER emit 'No fix' or valid confirmations in tickets)."
        )

        if merged:
            merged_prompt = (
                "You are a context-blind combined verification auditor (Source & Numeric Entailment, "
                "Cross-Step Contradiction, and Epistemic Trace Inversion). You see ONLY stripped records "
                "and cited evidence spans. Never critique tone, style, or formatting. "
                "PROMPT_FACT (P*) lines and CONSTRAINT (K*) bounds matching P* are authoritative inputs; "
                "accept verified E_sbx_* sandbox calculations and E_search_* workspace search records "
                "(including 0-match records proving absence). When a COMPUTED figure cites valid E_sbx_* "
                "evidence and component figures/PROMPT_FACT/E_file_* records appear in the same slice, do NOT "
                "reject it merely for omitting redundant ancestor IDs in its own source_ids. "
                "EXPLICIT_ASSUMPTION and KNOWLEDGE_GAP claims backed by a declared ASSUMPTION (with sensitivity "
                "threshold) or explicit CONDITIONAL_ON branch ARE valid transparent disclosures—never reject "
                "them or conditional COMPUTED figures merely because the assumption is PROPOSED/unverified."
                f"{staged_patch_note}"
                f"{build_clause} "
                'Emit ONLY JSON: {"tickets": [{"target_node_id", "defect_class", '
                '"concrete_evidence", "required_fix"}], "z3_script": ""}.'
            )
            tickets, used = await self._run_single_auditor(
                auditor_name="merged_blind_auditor",
                system_prompt=merged_prompt,
                audit_slice=blind_slice,
                default_defect=DefectClass.UNSUPPORTED_CLAIM,
                snapshot=snapshot,
                allow_script=True,
                fallback_node_ids=node_ids,
            )
            all_tickets.extend(tickets)
            calls_used += used
        else:
            source_prompt = (
                "You are the context-blind Source & Numeric Entailment Auditor. Verify strict entailment "
                "between cited PROMPT_FACT/EVIDENCE spans and each CLAIM/FIGURE (catch entity swaps, "
                "extrapolations, and denominator shifts). PROMPT_FACT (P*) lines are authoritative inputs; "
                "accept verified E_sbx_* sandbox outputs, E_search_* search records, and standard unit conversions. "
                "Do NOT reject a COMPUTED figure citing E_sbx_* merely for omitting ancestor E_file_*/P* IDs "
                "already present on sibling/component nodes in the same slice. Never reject an "
                "ASSUMPTION, EXPLICIT_ASSUMPTION, or KNOWLEDGE_GAP node for disclosing a sensitivity "
                "boundary, and never reject conditional COMPUTED figures solely because an accompanying "
                "ASSUMPTION notes sensitivity."
                f"{staged_patch_note} Reject ONLY falsifiable factual defects; never emit style "
                f'nitpicks.{build_clause} Return JSON: {{"tickets": [{{"target_node_id", "defect_class", '
                '"concrete_evidence", "required_fix"}]}.'
            )
            contradiction_prompt = (
                "You are the context-blind Contradiction Auditor (Python/Z3-backed). Detect logical, "
                "numeric, schedule, or budget incompatibilities across nodes. Do NOT treat an explicit "
                "ASSUMPTION's sensitivity boundary or explicit CONDITIONAL_ON branch as a contradiction. "
                "Optionally provide a self-contained Python/Z3 script in 'z3_script' printing 'unsat' on "
                'infeasibility. Return JSON: {"tickets": [...], "target_node_id": "", "z3_script": ""}.'
            )
            epistemic_prompt = (
                "You are the context-blind Epistemic Falsifier running Trace Inversion. Check whether "
                "any conclusion silently shifts premises or papers over an unanswerable sub-question. "
                "An EXPLICIT_ASSUMPTION or KNOWLEDGE_GAP claim citing a declared ASSUMPTION (with "
                "sensitivity_threshold) IS proper disclosure—do NOT reject EXPLICIT_ASSUMPTION, KNOWLEDGE_GAP, "
                "or any COMPUTED/DERIVED claim or DECISION that explicitly discloses its dependency via "
                "conditional_on or citing its ASSUMPTION ID (A*) in supported_by/text merely because the "
                "ASSUMPTION is PROPOSED/unverified. Never reject a calculation solely for relying on "
                "an explicit PROMPT_FACT premise given in P* or a declared ASSUMPTION in the same slice, "
                "and never reject a specialist task for awaiting downstream synthesis. Reject ONLY "
                f'undisclosed epistemic leaps.{build_clause} Return JSON: {{"tickets": '
                '[{"target_node_id", "defect_class", "concrete_evidence", "required_fix"}]}.'
            )

            results = await asyncio.gather(
                self._run_single_auditor(
                    auditor_name="source_numeric_auditor",
                    system_prompt=source_prompt,
                    audit_slice=blind_slice,
                    default_defect=DefectClass.UNSUPPORTED_CLAIM,
                    snapshot=snapshot,
                    allow_script=False,
                    fallback_node_ids=node_ids,
                ),
                self._run_single_auditor(
                    auditor_name="contradiction_auditor",
                    system_prompt=contradiction_prompt,
                    audit_slice=blind_slice,
                    default_defect=DefectClass.CONTRADICTION,
                    snapshot=snapshot,
                    allow_script=True,
                    fallback_node_ids=node_ids,
                ),
                self._run_single_auditor(
                    auditor_name="epistemic_falsifier",
                    system_prompt=epistemic_prompt,
                    audit_slice=blind_slice,
                    default_defect=DefectClass.UNSUPPORTED_CLAIM,
                    snapshot=snapshot,
                    allow_script=False,
                    fallback_node_ids=node_ids,
                ),
            )
            for t_list, used in results:
                all_tickets.extend(t_list)
                calls_used += used

        # Top-K prompt-free EVSE probe on PARAMETRIC_PROPOSED claims in this submission
        node_id_set = set(node_ids)
        is_build_mode = verification_mode.strip().lower() == "build"
        parametric_claims = [
            c
            for c in snapshot.claims
            if c.id in node_id_set
            and c.epistemic_tier == EpistemicTier.PARAMETRIC_PROPOSED
            and not (is_build_mode and "[design_default]" in c.text.lower())
            and c.status
            not in {
                NodeStatus.REJECTED,
                NodeStatus.SUPERSEDED,
                NodeStatus.STALE,
                NodeStatus.DISPUTED,
            }
        ]
        parametric_claims.sort(key=lambda c: c.centrality, reverse=True)

        promoted_ids: list[str] = []
        for claim in parametric_claims:
            if not self._budget.allow_evse():
                break
            passed_evse, probe_calls = await self._run_evse_probe_with_count(claim)
            calls_used += probe_calls
            if passed_evse:
                promoted_ids.append(claim.id)
            else:
                all_tickets.append(
                    RejectionTicket(
                        ticket_id=f"evse_{uuid.uuid4().hex[:8]}",
                        target_node_id=claim.id,
                        defect_class=DefectClass.UNSUPPORTED_CLAIM,
                        auditor_name="evse_probe",
                        concrete_evidence=(
                            f"Closed-book 3-sample EVSE probe failed consensus (< 3/3) for "
                            f"PARAMETRIC_PROPOSED claim '{claim.id}'."
                        ),
                        required_fix=(
                            "Provide primary EVIDENCE, downgrade to EXPLICIT_ASSUMPTION, or mark "
                            "as KNOWLEDGE_GAP."
                        ),
                        severity="hard",
                    )
                )

        return AuditVerdict(
            task_id=task_id,
            passed=(len(all_tickets) == 0),
            tickets=all_tickets,
            promoted_node_ids=promoted_ids,
            auditor_calls_used=calls_used,
        )

    async def audit_cross_step(self, snapshot: GraphSnapshot) -> list[RejectionTicket]:
        """Per-wave & pre-synthesis cross-specialist Contradiction Auditor backed by Python/Z3."""
        excluded_statuses = {
            NodeStatus.REJECTED,
            NodeStatus.SUPERSEDED,
            NodeStatus.STALE,
            NodeStatus.DISPUTED,
            NodeStatus.BACKED_OFF,
        }
        lines: list[str] = ["CROSS-SPECIALIST ANONYMIZED SCADG SLICE"]
        for pf in snapshot.prompt_facts:
            lines.append(f"PROMPT_FACT {pf.id}: {pf.quote}")
        for fig in snapshot.figures:
            if fig.status not in excluded_statuses:
                lines.append(
                    f"FIGURE {fig.id}: ({fig.entity}, {fig.metric}, {fig.time_scope}) = "
                    f"{fig.raw_text} [{fig.value} {fig.unit} / {fig.denominator}] origin={fig.origin.value}"
                )
        for assumption in snapshot.assumptions:
            if assumption.status not in excluded_statuses:
                lines.append(
                    f"ASSUMPTION {assumption.id}: {assumption.parameter_name}="
                    f"{assumption.assumed_value_or_range} ({assumption.statement})"
                )
        for claim in snapshot.claims:
            if (
                claim.status not in excluded_statuses
                and claim.epistemic_tier != EpistemicTier.KNOWLEDGE_GAP
            ):
                lines.append(
                    f"CLAIM {claim.id} [{claim.epistemic_tier.value}, supported_by={claim.supported_by}]: "
                    f"{claim.text}"
                )
        for dec in snapshot.decisions:
            if dec.status not in excluded_statuses:
                lines.append(
                    f"DECISION {dec.id}: {dec.action} "
                    f"(depends_on={dec.depends_on}, conditional_on={dec.conditional_on})"
                )
        for con in snapshot.constraints:
            if con.status not in excluded_statuses:
                lines.append(f"CONSTRAINT {con.id}: {con.description} | expr={con.expression_py}")

        blind_slice = _scrub_identities("\n".join(lines), snapshot)
        system_prompt = (
            "You are the context-blind Cross-Step Contradiction Auditor with Python/Z3 access. "
            "Inspect ONLY genuine numerical, timeline, or logical contradictions across branches. "
            "PROMPT_FACT lines are authoritative inputs; never ask to re-verify primary sources, "
            "never reject EXPLICIT_ASSUMPTION/KNOWLEDGE_GAP/CONDITIONAL_ON disclosures, and never emit "
            "a ticket for a CONSTRAINT whose equation holds mathematically. "
            "When constraints/timelines truly conflict across branches, emit a self-contained "
            "Z3/Python script in 'z3_script' that prints 'unsat' if infeasible. "
            'Return JSON: {"tickets": [{"target_node_id", "defect_class", '
            '"concrete_evidence", "required_fix"}], "target_node_id": "", "z3_script": ""}.'
        )
        tickets, _used = await self._run_single_auditor(
            auditor_name="cross_step_contradiction_auditor",
            system_prompt=system_prompt,
            audit_slice=blind_slice,
            default_defect=DefectClass.CONTRADICTION,
            snapshot=snapshot,
            allow_script=True,
        )
        return tickets

    @staticmethod
    def _is_affirmative_sample(text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        first_token = re.split(r"[\s:,\.\-\n]+", stripped, maxsplit=1)[0].strip("*`\"'()[]").upper()
        if first_token in {"TRUE", "YES", "VERIFIED", "SUPPORTED", "ESTABLISHED"}:
            return True
        if first_token in {"FALSE", "NO", "UNCERTAIN", "UNVERIFIED", "CONFLICTING", "UNKNOWN"}:
            return False
        has_aff = bool(_AFFIRMATIVE_RE.search(stripped))
        has_neg = bool(_NEGATIVE_RE.search(stripped))
        return has_aff and not has_neg

    async def _run_evse_probe_with_count(self, claim: ClaimNode) -> tuple[bool, int]:
        if self._budget.exhausted():
            return False, 0
        if hasattr(self._budget, "record_evse_probe"):
            self._budget.record_evse_probe()  # type: ignore[attr-defined] # reason: optional helper on BudgetGovernor beyond frozen Protocol

        calls_made = 0
        for template in _EVSE_TEMPLATES:
            if self._budget.exhausted():
                return False, calls_made
            messages = [
                {
                    "role": "user",
                    "content": template.format(claim=claim.text),
                }
            ]
            resp = await self._llm.complete(
                messages,
                temperature=0.3,
                max_tokens=128,
                thinking_mode="off",
            )
            calls_made += 1
            self._budget.record_call(resp.input_tokens, resp.output_tokens)
            if not self._is_affirmative_sample(resp.text):
                return False, calls_made

        return True, calls_made

    async def run_evse_probe(self, claim: ClaimNode) -> bool:
        """Strictly prompt-free 3-sample closed-book EVSE probe (`thinking_mode='off'`, `max_tokens=128`).

        Never inherits `[STATIC PREFIX B]` or user prompt context so prompt phrasing cannot bias
        consistency evaluation. Short-circuits on the first non-affirmative sample (requires 3/3).
        """
        passed, _calls_made = await self._run_evse_probe_with_count(claim)
        return passed


__all__ = ["BlindAuditors"]
