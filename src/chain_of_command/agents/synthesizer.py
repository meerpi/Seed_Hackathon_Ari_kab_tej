"""Single-voice Evidence-Locked Synthesizer + Post-Synthesis Deterministic Delta Gate."""

from __future__ import annotations

import re

from chain_of_command.agents.det_gate import NumericMatcher
from chain_of_command.config import ProfileSettings
from chain_of_command.contracts import (
    BudgetGovernorProtocol,
    DeterministicGateProtocol,
    LLMClientProtocol,
)
from chain_of_command.graph.models import GraphSnapshot, RejectionTicket
from chain_of_command.graph.projector import PromptProjector

_AGENT_SCRUB_RE = re.compile(
    r"\b(?:spec|specialist|worker|agent)[_\-\s]?\d+\b|\[REDACTED_OWNER\]",
    re.IGNORECASE,
)


def _deterministic_strip_defects(text: str, matcher: NumericMatcher) -> str:
    cleaned = text
    for url in matcher.extract_urls(cleaned):
        cleaned = cleaned.replace(url, "[unverified-url-removed]")
    for qty in reversed(matcher.extract_quantities(cleaned)):
        cleaned = (
            cleaned[: qty.span_start] + "[unverified-figure-removed]" + cleaned[qty.span_end :]
        )
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _scrub_agent_identities(text: str, snapshot: GraphSnapshot) -> str:
    cleaned = _AGENT_SCRUB_RE.sub("", text)
    owners = {
        n.owner_agent.strip()
        for coll in (snapshot.figures, snapshot.assumptions, snapshot.claims, snapshot.decisions)
        for n in coll
        if n.owner_agent and n.owner_agent.strip().lower() not in {"system", "lead"}
    }
    for owner in sorted(owners, key=len, reverse=True):
        cleaned = re.sub(rf"\b{re.escape(owner)}\b", "", cleaned)
    return re.sub(r"[ \t]{2,}", " ", re.sub(r"\s+([,.;:])", r"\1", cleaned)).strip()


class Synthesizer:
    """Compiles verified SCADG records into clean single-voice prose guarded by Stage 3A."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        projector: PromptProjector,
        det_gate: DeterministicGateProtocol,
        budget: BudgetGovernorProtocol,
        profile: ProfileSettings,
    ) -> None:
        self._llm = llm
        self._projector = projector
        self._det_gate = det_gate
        self._budget = budget
        self._profile = profile
        self._matcher = NumericMatcher()

    async def compile_final_answer(
        self,
        static_prefix: str,
        snapshot: GraphSnapshot,
        *,
        blind_output: bool = True,
    ) -> tuple[str, list[RejectionTicket]]:
        """Generate single-voice final prose, verify via Delta Gate, and apply max-1 patch."""
        outline = self._projector.compile_synthesis_outline(snapshot)
        draft_prompt = (
            "You are the Single-Voice Evidence-Locked Synthesizer.\n"
            "Rules:\n"
            "1. Synthesize ONE cohesive, domain-native response using ONLY the approved records below.\n"
            "2. Cite ONLY figures present in VERIFIED_FIGURES or EXPLICIT_ASSUMPTIONS_AND_THRESHOLDS, "
            "and ONLY URLs listed in ALLOWED_URLS.\n"
            "3. State explicit assumptions with sensitivity thresholds, preserve CONDITIONAL_ON branches, "
            "and preserve KNOWLEDGE_GAP items transparently without guessing.\n"
            "4. Never mention internal agents, specialists, tasks, or verification stages.\n\n"
            f"{outline}"
        )
        t_mode = "off" if self._budget.is_degraded_mode() else "low"
        resp = await self._llm.complete(
            [
                {"role": "system", "content": static_prefix},
                {"role": "user", "content": draft_prompt},
            ],
            temperature=0.2,
            max_tokens=self._profile.max_output_tokens_reasoning,
            thinking_mode=t_mode,
        )
        self._budget.record_call(resp.input_tokens, resp.output_tokens)
        answer = resp.text.strip() or outline

        tickets = await self._det_gate.audit_synthesis_prose(snapshot, answer)
        if tickets and not self._budget.exhausted():
            ticket_notes = "\n".join(
                f"- [{t.defect_class.value}] {t.concrete_evidence} -> {t.required_fix}"
                for t in tickets
            )
            patch_prompt = (
                "Surgical Synthesis Patcher: Repair ONLY the flagged defects below in the draft prose. "
                "Remove every unbacked figure or unverified URL while preserving all verified facts, "
                "assumptions, and knowledge gaps cleanly.\n\n"
                f"FLAGGED DEFECTS:\n{ticket_notes}\n\n"
                f"APPROVED OUTLINE:\n{outline}\n\n"
                f"DRAFT PROSE:\n{answer}"
            )
            patch_resp = await self._llm.complete(
                [
                    {"role": "system", "content": static_prefix},
                    {"role": "user", "content": patch_prompt},
                ],
                temperature=0.0,
                max_tokens=self._profile.max_output_tokens_reasoning,
                thinking_mode="off",
            )
            self._budget.record_call(patch_resp.input_tokens, patch_resp.output_tokens)
            if patch_resp.text.strip():
                answer = patch_resp.text.strip()
                tickets = await self._det_gate.audit_synthesis_prose(snapshot, answer)

        if tickets:
            # Deterministic safety fallback guarantees zero leaked figures/URLs if patch missed one.
            bad_tokens = {
                m.group(1)
                for t in tickets
                if (m := re.search(r"'([^']+)'", t.concrete_evidence)) is not None
            }
            if bad_tokens:
                for tok in sorted(bad_tokens, key=len, reverse=True):
                    answer = answer.replace(tok, "[removed]")
            else:
                answer = _deterministic_strip_defects(answer, self._matcher)
            tickets = await self._det_gate.audit_synthesis_prose(snapshot, answer)

        if blind_output:
            answer = _scrub_agent_identities(answer, snapshot)
        return answer, tickets


__all__ = ["Synthesizer"]
