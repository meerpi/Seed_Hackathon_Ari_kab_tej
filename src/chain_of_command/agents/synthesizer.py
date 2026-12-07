"""Single-voice Evidence-Locked Synthesizer + Post-Synthesis Deterministic Delta Gate."""

from __future__ import annotations

import re

from chain_of_command.agents.det_gate import NumericMatcher, strip_unbacked_tokens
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


def _dedupe_repeated_pass(text: str) -> str:
    """Drop an accidental full-document repetition glued onto the end of synthesis output."""
    normalized = re.sub(r"([.!?])[ \t]*(#{1,6}[ \t]+)", r"\1\n\n\2", text.strip())
    m = re.search(r"^(#{1,3}[ \t]+[^\n]{10,})$", normalized, re.MULTILINE)
    if m and m.start() <= 160:
        heading = m.group(1).strip()
        repeat_idx = normalized.find(heading, m.end() + 80)
        if repeat_idx != -1:
            first_body = re.sub(r"\s+", " ", normalized[m.end() : m.end() + 80]).strip()
            second_body = re.sub(
                r"\s+", " ", normalized[repeat_idx + len(heading) : repeat_idx + len(heading) + 80]
            ).strip()
            if (
                first_body
                and second_body
                and (
                    first_body[:24] == second_body[:24]
                    or len(set(first_body.split()) & set(second_body.split())) >= 3
                )
            ):
                return normalized[:repeat_idx].rstrip()

    # Catch heading-less full-prose restarts (e.g. "...verification.The data pipeline...").
    probe = normalized[:48].strip()
    if len(probe) >= 36 and len(normalized) >= 240:
        search_from = max(120, len(probe))
        repeat_idx = normalized.find(probe, search_from)
        if repeat_idx != -1 and normalized[repeat_idx - 1] in ".!?:;\n \t":
            first_ws = re.sub(r"\s+", " ", normalized[:repeat_idx]).strip()
            second_ws = re.sub(r"\s+", " ", normalized[repeat_idx:]).strip()
            if (
                len(second_ws) >= 80
                and len(second_ws) >= 0.35 * len(first_ws)
                and first_ws[:60] == second_ws[:60]
            ):
                return normalized[:repeat_idx].rstrip()
    return normalized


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
            "1. Synthesize ONE cohesive, domain-native response using ONLY the approved records below, ONCE without repeating sections.\n"
            "2. Cite ONLY figures present in VERIFIED_FIGURES, VERIFIED_EVIDENCE, or "
            "EXPLICIT_ASSUMPTIONS_AND_THRESHOLDS, and ONLY URLs listed in ALLOWED_URLS.\n"
            "3. Do NOT invent arbitrary numeric weights, rubric scores, or multipliers on qualitative prompts that lack empirical figures.\n"
            "4. State explicit assumptions with sensitivity thresholds, preserve conditional branches, "
            "and preserve KNOWLEDGE_GAP items transparently without guessing.\n"
            "5. Never mention internal agents, specialists, tasks, verification stages, or internal IDs/tokens "
            "(such as GLOBAL_INVARIANTS, E_sbx_*, E_file_*, F_*, _backed_off). Refer to sources by human-readable "
            "names or omit blank Source columns rather than printing empty cells.\n"
            "6. Present verified figures cleanly; round long decimal fractions to 2-4 decimal places "
            "(e.g., 0.114 MiB/s) — half-ULP display rounding is automatically verified. If a derived value is missing "
            "or unverified, explain it qualitatively without writing partial equations or '[removed]' placeholders.\n"
            "7. Do NOT embed raw Python/subprocess scripts unless asked for code.\n\n"
            f"{outline}"
        )
        t_mode = "off" if self._budget.is_degraded_mode() else "low"
        synth_messages = [
            {"role": "system", "content": static_prefix},
            {"role": "user", "content": draft_prompt},
        ]
        resp = await self._llm.complete(
            synth_messages,
            temperature=0.2,
            max_tokens=self._profile.max_output_tokens_reasoning,
            thinking_mode=t_mode,
        )
        self._budget.record_call(resp.input_tokens, resp.output_tokens)
        if not resp.text.strip() and t_mode != "off" and not self._budget.exhausted():
            # Reasoning models can spend max_tokens in hidden thoughts and return empty prose.
            retry_resp = await self._llm.complete(
                synth_messages,
                temperature=0.2,
                max_tokens=self._profile.max_output_tokens_reasoning,
                thinking_mode="off",
            )
            self._budget.record_call(retry_resp.input_tokens, retry_resp.output_tokens)
            if retry_resp.text.strip():
                resp = retry_resp
        answer = _dedupe_repeated_pass(resp.text.strip()) or outline
        hit_len_cap = (resp.finish_reason or "").strip().lower() in {"length", "max_tokens"}
        if hit_len_cap and resp.text.strip() and not self._budget.exhausted():
            cont_resp = await self._llm.complete(
                [
                    *synth_messages,
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": (
                            "Continue directly from where your response stopped, completing all "
                            "remaining verified points and conclusions without repeating prior text."
                        ),
                    },
                ],
                temperature=0.2,
                max_tokens=self._profile.max_output_tokens_reasoning,
                thinking_mode="off",
            )
            self._budget.record_call(cont_resp.input_tokens, cont_resp.output_tokens)
            cont_text = _dedupe_repeated_pass(cont_resp.text.strip())
            if cont_text:
                answer = _dedupe_repeated_pass(f"{answer.rstrip()}\n{cont_text.lstrip()}".strip())

        tickets = await self._det_gate.audit_synthesis_prose(snapshot, answer)
        if tickets and not self._budget.exhausted():
            ticket_notes = "\n".join(
                f"- [{t.defect_class.value}] {t.concrete_evidence} -> {t.required_fix}"
                for t in tickets
            )
            patch_prompt = (
                "Surgical Synthesis Patcher: Repair ONLY the flagged defects below in the draft prose. "
                "Rewrite or remove clauses with unbacked figures or unverified URLs cleanly in plain language "
                "without leaving broken equations or '[removed]' placeholders, while preserving all verified facts, "
                "assumptions, and knowledge gaps cleanly. Return the repaired prose ONCE without repeating.\n\n"
                f"FLAGGED DEFECTS:\n{ticket_notes}\n\n"
                f"APPROVED OUTLINE:\n{outline}\n\n"
                f"DRAFT PROSE:\n{answer}"
            )
            patch_resp = await self._llm.complete(
                [
                    {"role": "system", "content": static_prefix},
                    {"role": "user", "content": patch_prompt},
                ],
                temperature=0.2,
                max_tokens=self._profile.max_output_tokens_reasoning,
                thinking_mode="off",
            )
            self._budget.record_call(patch_resp.input_tokens, patch_resp.output_tokens)
            if patch_resp.text.strip():
                answer = _dedupe_repeated_pass(patch_resp.text.strip())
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
                    answer = re.sub(
                        rf"(?<![A-Za-z0-9_.])(?<!\d,){re.escape(tok)}(?![A-Za-z0-9_%]|\.[A-Za-z0-9]|,\d)",
                        "[removed]",
                        answer,
                    )
            else:
                answer = strip_unbacked_tokens(answer, self._matcher)
            tickets = await self._det_gate.audit_synthesis_prose(snapshot, answer)

        if blind_output:
            answer = _scrub_agent_identities(answer, snapshot)
        return answer, tickets


__all__ = ["Synthesizer"]
