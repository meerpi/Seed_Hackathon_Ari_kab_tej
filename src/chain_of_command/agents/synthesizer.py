"""Single-voice Evidence-Locked Synthesizer + Post-Synthesis Deterministic Delta Gate."""

from __future__ import annotations

import inspect
import re
from typing import Any

from chain_of_command.agents.det_gate import NumericMatcher
from chain_of_command.config import ProfileSettings
from chain_of_command.contracts import (
    BudgetGovernorProtocol,
    DeterministicGateProtocol,
    LLMClientProtocol,
)
from chain_of_command.graph.models import GraphSnapshot, RejectionTicket
from chain_of_command.graph.projector import PromptProjector, split_static_prefix_messages
from chain_of_command.numeric import _FENCED_CODE_BLOCK_RE

_AGENT_SCRUB_RE = re.compile(
    r"\b(?:spec|specialist|worker|agent)[_\-]\d+\b"
    r"|\b(?:Specialist|Worker|Agent)\s+\d+\b"
    r"|(?<![A-Za-z0-9_])(?:\[\s*)?(?:@T[0-9][A-Za-z0-9_\-]*|T\d+_gap)(?:\s*\])?(?![A-Za-z0-9_])"
    r"|\[REDACTED_OWNER\]"
)
_DEDUPE_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "as",
        "at",
        "is",
        "are",
        "was",
        "were",
        "be",
        "this",
        "that",
        "it",
        "from",
    }
)


def _dedupe_repeated_pass(text: str) -> str:
    """Drop an accidental full-document repetition glued onto the end of synthesis output."""
    normalized = re.sub(r"([.!?])[ \t]*(#{1,6}[ \t]+)", r"\1\n\n\2", text.strip())
    for m in re.finditer(r"^(#{1,3}[ \t]+[^\n]{10,})$", normalized, re.MULTILINE):
        if m.start() > 320:
            break
        heading = m.group(1).strip()
        repeat_idx = normalized.find(heading, m.end() + 80)
        if repeat_idx != -1:
            first_body = re.sub(r"\s+", " ", normalized[m.end() : m.end() + 80]).strip()
            second_body = re.sub(
                r"\s+", " ", normalized[repeat_idx + len(heading) : repeat_idx + len(heading) + 80]
            ).strip()
            first_tokens = {
                tok
                for tok in re.findall(r"[a-z0-9_]+", first_body.lower())
                if tok not in _DEDUPE_STOPWORDS
            }
            second_tokens = {
                tok
                for tok in re.findall(r"[a-z0-9_]+", second_body.lower())
                if tok not in _DEDUPE_STOPWORDS
            }
            union_count = len(first_tokens | second_tokens)
            overlap_count = len(first_tokens & second_tokens)
            jaccard = (overlap_count / union_count) if union_count else 0.0
            if (
                first_body
                and second_body
                and (
                    first_body[:24] == second_body[:24] or (overlap_count >= 2 and jaccard >= 0.45)
                )
            ):
                cut_idx = repeat_idx
                if m.start() > 0 and re.search(
                    r"(?:^|\n)#{1,3}[ \t]+[^\n]+\s*$", normalized[: m.start()].rstrip()
                ):
                    title_m = re.search(
                        r"(?:^|\n\n)(#{1,3}[ \t]+[^\n]+)\Z", normalized[:cut_idx].rstrip()
                    )
                    if title_m:
                        cut_idx = title_m.start(1)
                return normalized[:cut_idx].rstrip()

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
    owners = {
        n.owner_agent.strip()
        for coll in (snapshot.figures, snapshot.assumptions, snapshot.claims, snapshot.decisions)
        for n in coll
        if n.owner_agent and n.owner_agent.strip().lower() not in {"system", "lead"}
    }
    sorted_owners = sorted(owners, key=len, reverse=True)

    def _scrub_prose(segment: str) -> str:
        cleaned = _AGENT_SCRUB_RE.sub("", segment)
        for owner in sorted_owners:
            cleaned = re.sub(rf"\b{re.escape(owner)}\b", "", cleaned)
        return re.sub(r"[ \t]{2,}", " ", re.sub(r"[ \t]+([,.;:])", r"\1", cleaned))

    parts: list[str] = []
    pos = 0
    for m in _FENCED_CODE_BLOCK_RE.finditer(text):
        parts.append(_scrub_prose(text[pos : m.start()]))
        parts.append(m.group(0))
        pos = m.end()
    parts.append(_scrub_prose(text[pos:]))
    return "".join(parts).strip()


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
        user_prompt: str = "",
        verification_mode: str = "epistemic",
        verified_draft: str | None = None,
    ) -> tuple[str, list[RejectionTicket]]:
        """Generate single-voice final prose, verify via Delta Gate, and apply max-1 patch."""
        is_build_mode = verification_mode.strip().lower() == "build"

        async def _audit_final(text: str) -> list[RejectionTicket]:
            audit_fn: Any = self._det_gate.audit_synthesis_prose
            if is_build_mode and "verification_mode" in inspect.signature(audit_fn).parameters:
                return await audit_fn(snapshot, text, verification_mode="build")
            return await self._det_gate.audit_synthesis_prose(snapshot, text)

        if (
            is_build_mode
            and verified_draft
            and not snapshot.patches
            and _FENCED_CODE_BLOCK_RE.search(verified_draft)
        ):
            passthrough = (
                _scrub_agent_identities(verified_draft, snapshot)
                if blind_output
                else verified_draft.strip()
            )
            if passthrough and not await _audit_final(passthrough):
                return passthrough, []

        outline = self._projector.compile_synthesis_outline(snapshot)
        req_section = f"USER_REQUEST:\n{user_prompt.strip()}\n\n" if user_prompt.strip() else ""
        patch_note = (
            "8. STAGED_FILE_EDITS already hold verified file patches to write to disk — write ONLY a "
            "concise summary (paths edited, key verified behavior, checks) and NEVER reprint full file code.\n"
            if snapshot.patches
            else ""
        )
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
            "7. When USER_REQUEST asks to create, build, implement, or write software, a UI, a script, or code "
            "(and STAGED_FILE_EDITS is absent or empty), deliver the complete, self-contained runnable source code in "
            "fenced code blocks with language tags (e.g., ```html, ```python) matching verified parameters rather than stopping "
            "at a design specification; otherwise do NOT embed raw Python/subprocess verification scripts.\n"
            f"{patch_note}\n"
            f"{req_section}{outline}"
        )
        t_mode = "off" if self._budget.is_degraded_mode() else "low"
        synth_max_tokens = (
            max(self._profile.max_output_tokens_reasoning, 4096)
            if (user_prompt.strip() and self._profile.name != "low_mem" and not snapshot.patches)
            else self._profile.max_output_tokens_reasoning
        )
        synth_messages = split_static_prefix_messages(static_prefix, draft_prompt)
        resp = await self._llm.complete(
            synth_messages,
            temperature=0.2,
            max_tokens=synth_max_tokens,
            thinking_mode=t_mode,
        )
        self._budget.record_call(resp.input_tokens, resp.output_tokens)
        if not resp.text.strip() and t_mode != "off" and not self._budget.exhausted():
            # Reasoning models can spend max_tokens in hidden thoughts and return empty prose.
            retry_resp = await self._llm.complete(
                synth_messages,
                temperature=0.2,
                max_tokens=synth_max_tokens,
                thinking_mode="off",
            )
            self._budget.record_call(retry_resp.input_tokens, retry_resp.output_tokens)
            if retry_resp.text.strip():
                resp = retry_resp

        async def _finish_truncated(
            base_msgs: list[dict[str, str]], text: str, finish_reason: str | None
        ) -> str:
            cur = text
            cur_reason = finish_reason
            for _ in range(3):
                truncated = (cur_reason or "").strip().lower() in {"length", "max_tokens"}
                unclosed_fence = len(re.findall(r"(?m)^[ \t]*```", cur)) % 2 == 1
                if not (truncated or unclosed_fence) or not cur.strip() or self._budget.exhausted():
                    break
                cont_resp = await self._llm.complete(
                    [
                        *base_msgs,
                        {"role": "assistant", "content": cur},
                        {
                            "role": "user",
                            "content": (
                                "Continue seamlessly from the exact final tokens of your previous text, "
                                "completing any unfinished code block and remaining verified points cleanly "
                                "without repeating trailing words, tags, or prior sections."
                            ),
                        },
                    ],
                    temperature=0.2,
                    max_tokens=synth_max_tokens,
                    thinking_mode="off",
                )
                self._budget.record_call(cont_resp.input_tokens, cont_resp.output_tokens)
                cont_text = _dedupe_repeated_pass(cont_resp.text.strip())
                cur_reason = cont_resp.finish_reason
                if not cont_text:
                    break
                head_m = re.match(r"^([A-Za-z_][A-Za-z0-9_]+)\b", cont_text.lstrip())
                tail_m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]+)$", cur.rstrip())
                if head_m and tail_m and head_m.group(1) == tail_m.group(1):
                    # Drop duplicated boundary keyword when continuation restarted one token early.
                    cont_text = cont_text.lstrip()[len(head_m.group(1)) :]
                    joined = f"{cur.rstrip()}{cont_text}"
                else:
                    joined = f"{cur.rstrip()}\n{cont_text.lstrip()}"
                cur = _dedupe_repeated_pass(joined.strip())
            return cur

        answer = (
            await _finish_truncated(
                synth_messages, _dedupe_repeated_pass(resp.text.strip()), resp.finish_reason
            )
            or outline
        )

        tickets = await _audit_final(answer)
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
            patch_msgs = split_static_prefix_messages(static_prefix, patch_prompt)
            patch_resp = await self._llm.complete(
                patch_msgs,
                temperature=0.2,
                max_tokens=synth_max_tokens,
                thinking_mode="off",
            )
            self._budget.record_call(patch_resp.input_tokens, patch_resp.output_tokens)
            if patch_resp.text.strip():
                answer = await _finish_truncated(
                    patch_msgs,
                    _dedupe_repeated_pass(patch_resp.text.strip()),
                    patch_resp.finish_reason,
                )
                tickets = await _audit_final(answer)

        if tickets:
            # Deterministic safety fallback strips leaked figures/URLs in prose while preserving fenced code blocks.
            bad_tokens = {
                m.group(1)
                for t in tickets
                if (m := re.search(r"'([^']+)'", t.concrete_evidence)) is not None
            }

            def _tidy_prose(seg: str) -> str:
                cleaned = re.sub(r"[ \t]+([,.;:)])", r"\1", seg)
                cleaned = re.sub(r"\(\s*\)", "", cleaned)
                cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
                return "\n".join(line.rstrip() for line in cleaned.splitlines())

            def _clean_segment(seg: str) -> str:
                out = seg
                if bad_tokens:
                    for tok in sorted(bad_tokens, key=len, reverse=True):
                        out = re.sub(
                            rf"(?<![A-Za-z0-9_.])(?<!\d,){re.escape(tok)}(?![A-Za-z0-9_%]|\.[A-Za-z0-9]|,\d)",
                            "",
                            out,
                        )
                else:
                    for url in sorted(self._matcher.extract_urls(out), key=len, reverse=True):
                        out = out.replace(url, "")
                    for qty in reversed(
                        self._matcher.extract_quantities(out, mask_code_blocks=False)
                    ):
                        out = out[: qty.span_start] + out[qty.span_end :]
                return _tidy_prose(out)

            parts: list[str] = []
            pos = 0
            for m in _FENCED_CODE_BLOCK_RE.finditer(answer):
                parts.append(_clean_segment(answer[pos : m.start()]))
                parts.append(m.group(0))
                pos = m.end()
            parts.append(_clean_segment(answer[pos:]))
            answer = "".join(parts).strip()
            tickets = await _audit_final(answer)

        if blind_output:
            answer = _scrub_agent_identities(answer, snapshot)
        return answer, tickets


__all__ = ["Synthesizer"]
