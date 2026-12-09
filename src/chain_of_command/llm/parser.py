"""Think-Free -> Parse-Strict JSON extractor, deterministic repair, and hesitation scanner."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from chain_of_command.graph.models import ClaimNode, HesitationFlag, LLMResponse, ParsedOutput

_CLOSED_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>", re.IGNORECASE)
_EXPLICIT_BOUNDARY_RE = re.compile(
    r"(===JSON===|```(?:json)?[ \t]*\r?\n|\r?\n[ \t]*\{)",
    re.IGNORECASE,
)
_JSON_BLOCK_RE = re.compile(
    r"(?:===JSON===[ \t]*\r?\n?(?:```(?:json)?[ \t]*\r?\n?)?(.*?)(?:```|===END===|\Z))"
    r"|(?:```(?:json)?[ \t]*\r?\n(.*?)(?:```|\Z))",
    re.DOTALL | re.IGNORECASE,
)
_HESITATION_RE = re.compile(
    r"\b("
    r"wait,\s*i['’]?m\s+not\s+sure|"
    r"i['’]?m\s+not\s+sure|"
    r"not\s+sure|"
    r"i['’]?m\s+guessing|"
    r"guessing|"
    r"i\s+guess|"
    r"let['’]?s\s+estimate|"
    r"let\s+me\s+estimate|"
    r"probably\s+around|"
    r"roughly|"
    r"ballpark|"
    r"uncertain|"
    r"approximately|"
    r"approx\.?|"
    r"maybe|"
    r"probably"
    r")\b",
    re.IGNORECASE,
)
_META_SCHEMA_HESITATION_RE = re.compile(
    r"\bmaybe\s+(?:(?:we|i)\s+(?:should|can|could|need\s+to)\s+"
    r"(?:add|include|note|mention|put|omit|create|list|emit)|"
    r"(?:no|an?)\s+(?:decision|constraint|assumption|claim|figure)s?\b)"
    r"|\bdelta\.(?:figures|claims|assumptions|decisions|constraints|edges)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"(?<!\w)(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:([kKmMbB])(?![a-zA-Z0-9_])|(?=[a-zA-Z]+(?![0-9_])|\W|$))"
)
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{3,}")
_STOPWORDS = frozenset(
    {
        "about",
        "actually",
        "around",
        "could",
        "estimate",
        "from",
        "guess",
        "guessing",
        "have",
        "just",
        "maybe",
        "might",
        "more",
        "most",
        "need",
        "probably",
        "roughly",
        "should",
        "some",
        "sure",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "wait",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
    }
)


def split_thinking(text: str, existing_thinking: str | None = None) -> tuple[str | None, str]:
    """Extract `<think>` blocks (including unclosed tags before JSON) from model output."""
    chunks: list[str] = []
    if existing_thinking and existing_thinking.strip():
        chunks.append(existing_thinking.strip())

    def _collect_closed(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner and inner not in chunks:
            chunks.append(inner)
        return ""

    cleaned = _CLOSED_THINK_RE.sub(_collect_closed, text)

    open_match = _OPEN_THINK_RE.search(cleaned)
    if open_match is not None:
        before = cleaned[: open_match.start()]
        after = cleaned[open_match.end() :]
        boundary = _EXPLICIT_BOUNDARY_RE.search(after)
        if boundary is not None:
            thought_tail = after[: boundary.start()].strip()
            cleaned = f"{before}{after[boundary.start() :]}"
        else:
            thought_tail = after.strip()
            cleaned = before
        if thought_tail and thought_tail not in chunks:
            chunks.append(thought_tail)

    combined = "\n".join(chunks).strip() if chunks else None
    return combined, cleaned.strip()


def repair_json_text(raw: str) -> str:
    """Deterministically repair comments, smart/single quotes, raw newlines, and trailing commas."""
    text = raw.strip()
    out: list[str] = []
    n = len(text)
    i = 0
    in_quote: str | None = None
    escaped = False

    while i < n:
        ch = text[i]
        if in_quote is None:
            if ch == "/" and i + 1 < n and text[i + 1] == "/":
                newline = text.find("\n", i + 2)
                if newline == -1:
                    break
                i = newline
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                end = text.find("*/", i + 2)
                i = n if end == -1 else end + 2
                continue
            if ch in {'"', "'", "“", "‘"}:
                in_quote = "”" if ch == "“" else ("’" if ch == "‘" else ch)
                out.append('"')
                i += 1
                continue
            if ch == ",":
                # Look past whitespace and comments to drop trailing commas before } or ].
                j = i + 1
                while j < n:
                    if text[j].isspace():
                        j += 1
                    elif text[j : j + 2] == "//":
                        nl = text.find("\n", j + 2)
                        j = n if nl == -1 else nl + 1
                    elif text[j : j + 2] == "/*":
                        end = text.find("*/", j + 2)
                        j = n if end == -1 else end + 2
                    else:
                        break
                if j < n and text[j] in {"}", "]"}:
                    i += 1
                    continue
                out.append(ch)
                i += 1
                continue
            if ch.isalpha() and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                for py_lit, json_lit in (("True", "true"), ("False", "false"), ("None", "null")):
                    end = i + len(py_lit)
                    if text.startswith(py_lit, i) and (
                        end == n or not (text[end].isalnum() or text[end] == "_")
                    ):
                        out.append(json_lit)
                        i = end
                        break
                else:
                    out.append(ch)
                    i += 1
                continue
            out.append(ch)
            i += 1
            continue

        if escaped:
            if ch == "'":
                out.append("'")
            elif ch in {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}:
                out.append("\\" + ch)
            else:
                out.append("\\\\" + ch)
            escaped = False
            i += 1
            continue

        if ch == "\\":
            escaped = True
            i += 1
            continue

        if ch == in_quote:
            out.append('"')
            in_quote = None
            i += 1
            continue

        if in_quote in {"'", "’"} and ch == '"':
            out.append('\\"')
            i += 1
            continue

        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
        i += 1

    return "".join(out)


def _is_json_object_start(text: str, brace_idx: int, *, allow_single_quote: bool) -> bool:
    j = brace_idx + 1
    n = len(text)
    while j < n and text[j].isspace():
        j += 1
    if j >= n:
        return False
    ch = text[j]
    return ch in {'"', "}", "/", "“", "‘"} or (allow_single_quote and ch == "'")


def _scan_balanced_spans(text: str, *, allow_single_quote: bool) -> list[tuple[int, int]]:
    """Return outermost balanced `{...}` JSON `(start, end)` spans in a single O(n) pass."""
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        stack: list[int] = []
        in_quote: str | None = None
        escaped = False

        for idx in range(pos, n):
            ch = text[idx]
            if in_quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == in_quote or (in_quote == "“" and ch == "”"):
                    in_quote = None
                continue

            if stack and (
                ch in {'"', "“"}
                or (allow_single_quote and ch == "'" and (idx == 0 or not text[idx - 1].isalnum()))
            ):
                in_quote = ch
            elif ch == "{":
                if stack or _is_json_object_start(text, idx, allow_single_quote=allow_single_quote):
                    stack.append(idx)
            elif ch == "}" and stack:
                start = stack.pop()
                if not stack:
                    spans.append((start, idx + 1))

        if not stack:
            break
        # Only advance past an unclosed `{` if it was NOT a real JSON `"key": ...` object start
        # (prevents extracting inner nested objects from truncated outer JSON payloads).
        if re.match(r'\s*"[^"\n]+"\s*:', text[stack[0] + 1 :]):
            break
        pos = stack[0] + 1

    return spans


def _scan_balanced_braces(text: str, *, allow_single_quote: bool) -> list[str]:
    """Extract outermost balanced `{...}` JSON spans in a single O(n) pass."""
    return [text[s:e] for s, e in _scan_balanced_spans(text, allow_single_quote=allow_single_quote)]


def _extract_balanced_objects(text: str) -> list[str]:
    dq = _scan_balanced_braces(text, allow_single_quote=False)
    sq = _scan_balanced_braces(text, allow_single_quote=True)
    return list(dict.fromkeys([*dq, *sq]))


def _parse_json_dict(candidate: str) -> tuple[dict[str, Any] | None, str | None]:
    last_err = "Invalid JSON"
    for text in (candidate.strip(), repair_json_text(candidate)):
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            continue
        if isinstance(loaded, dict):
            return loaded, None
        return None, "JSON root must be an object"
    return None, last_err


def extract_thought_and_payload(response: LLMResponse) -> ParsedOutput:
    """Split `<think>` traces and extract/repair the final JSON payload block."""
    thinking, reasoning = split_thinking(response.text, response.thinking)

    explicit_blocks: list[tuple[str, int]] = []
    for match in _JSON_BLOCK_RE.finditer(reasoning):
        group_idx = 1 if match.group(1) is not None else 2
        block = (match.group(group_idx) or "").strip()
        if not block:
            continue
        # Skip bare fenced blocks that are clearly non-JSON prose/code unless marked ===JSON===.
        if (
            match.group(1) is None
            and block[0] not in "{["
            and not match.group(0).lower().startswith("```json")
        ):
            continue
        explicit_blocks.append((block, match.start(group_idx)))

    explicit_err: str | None = None
    if explicit_blocks:
        last_block, last_start = explicit_blocks[-1]
        payload, err = _parse_json_dict(last_block)
        if payload is not None:
            return ParsedOutput(reasoning=reasoning, thinking=thinking, payload=payload)
        explicit_err = err
        if last_block.count("{") > last_block.count("}") or last_block.count(
            "["
        ) > last_block.count("]"):
            # Recover full JSON if inner triple backticks split a fenced block early;
            # genuinely truncated JSON has no closed outermost object spanning `last_start`.
            spanning = list(
                dict.fromkeys(
                    reasoning[s:e]
                    for allow_sq in (False, True)
                    for s, e in _scan_balanced_spans(reasoning, allow_single_quote=allow_sq)
                    if s <= last_start < e
                )
            )
            for obj in reversed(spanning):
                obj_payload, _ = _parse_json_dict(obj)
                if obj_payload is not None:
                    return ParsedOutput(reasoning=reasoning, thinking=thinking, payload=obj_payload)
            return ParsedOutput(
                reasoning=reasoning, thinking=thinking, payload=None, parse_error=err
            )
        for obj in reversed(_extract_balanced_objects(last_block)):
            obj_payload, _ = _parse_json_dict(obj)
            if obj_payload is not None:
                return ParsedOutput(reasoning=reasoning, thinking=thinking, payload=obj_payload)
        for block, _ in reversed(explicit_blocks[:-1]):
            payload, _ = _parse_json_dict(block)
            if payload is not None:
                return ParsedOutput(reasoning=reasoning, thinking=thinking, payload=payload)

    last_obj_err: str | None = None
    for obj in reversed(_extract_balanced_objects(reasoning)):
        payload, err = _parse_json_dict(obj)
        if payload is not None:
            return ParsedOutput(reasoning=reasoning, thinking=thinking, payload=payload)
        last_obj_err = last_obj_err or err
    if last_obj_err is not None or explicit_err is not None:
        return ParsedOutput(
            reasoning=reasoning,
            thinking=thinking,
            payload=None,
            parse_error=last_obj_err or explicit_err,
        )

    return ParsedOutput(
        reasoning=reasoning,
        thinking=thinking,
        payload=None,
        parse_error="No JSON object found in response",
    )


_SCALE_MULT = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}


def _norm_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        raw_num = match.group(0)
        suffix = match.group(1)
        if suffix:
            raw_num = raw_num[:-1]
        cleaned = raw_num.replace(",", "")
        try:
            val = float(cleaned)
        except ValueError:
            continue
        nums.add(str(int(val)) if val.is_integer() else f"{val:g}")
        if suffix:
            scaled = val * _SCALE_MULT[suffix.lower()]
            nums.add(str(int(scaled)) if scaled.is_integer() else f"{scaled:g}")
    return nums


def _keywords(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS}


def _claim_fields(claim: ClaimNode | Mapping[str, Any]) -> tuple[str, str, str]:
    if isinstance(claim, ClaimNode):
        return claim.id, claim.text, str(claim.epistemic_tier)
    node_id = str(claim.get("id") or claim.get("node_id") or "")
    text = str(claim.get("text") or claim.get("claim_text") or "")
    tier = str(claim.get("epistemic_tier") or "")
    return node_id, text, tier


def _extract_top_logprobs(entry: Mapping[str, Any]) -> list[tuple[str, float]]:
    top = entry.get("top_logprobs")
    pairs: list[tuple[str, float]] = []
    if isinstance(top, Mapping):
        for tok, lp in top.items():
            if isinstance(lp, int | float):
                pairs.append((str(tok), float(lp)))
    elif isinstance(top, Sequence) and not isinstance(top, str | bytes):
        for item in top:
            if (
                isinstance(item, Mapping)
                and "token" in item
                and isinstance(item.get("logprob"), int | float)
            ):
                pairs.append((str(item["token"]), float(item["logprob"])))
    pairs.sort(key=lambda pair: pair[1], reverse=True)
    return pairs


def scan_thought_hesitation(
    thinking: str | None,
    claims: Sequence[ClaimNode | Mapping[str, Any]],
    logprobs: list[dict[str, Any]] | None = None,
) -> list[HesitationFlag]:
    """Flag claims lacking ASSUMPTION/KNOWLEDGE_GAP when `<think>` or numeric logprobs hedge."""
    eligible: list[tuple[str, str, set[str], set[str]]] = []
    for raw_claim in claims:
        node_id, text, tier = _claim_fields(raw_claim)
        if not node_id or not text:
            continue
        if tier.upper() in {"EXPLICIT_ASSUMPTION", "ASSUMPTION", "KNOWLEDGE_GAP"}:
            continue
        eligible.append((node_id, text, _norm_numbers(text), _keywords(text)))

    if not eligible:
        return []

    flags_by_node: dict[str, HesitationFlag] = {}

    if thinking and thinking.strip():
        for clause in re.split(r"(?<=[.!?])\s+|\n+", thinking):
            snippet = clause.strip()
            if not snippet:
                continue
            match = _HESITATION_RE.search(snippet)
            if match is None or _META_SCHEMA_HESITATION_RE.search(snippet):
                continue
            c_nums = _norm_numbers(snippet)
            c_words = _keywords(snippet)
            for node_id, text, claim_nums, claim_words in eligible:
                if node_id in flags_by_node:
                    continue
                word_hits = len(c_words & claim_words)
                if (
                    (c_nums & claim_nums)
                    or word_hits >= 2
                    or (not claim_nums and word_hits == 1 and len(claim_words) <= 2)
                ):
                    flags_by_node[node_id] = HesitationFlag(
                        node_id=node_id,
                        claim_text=text,
                        matched_phrase=match.group(0),
                        evidence_snippet=snippet[:200],
                        severity="hard",
                    )

    if logprobs:
        # Build token-level entries plus merged consecutive numeric BPE spans (e.g. "42", ".", "5").
        lp_candidates: list[tuple[set[str], float, str, float, float]] = []
        run_toks: list[str] = []
        run_margins: list[tuple[float, float, float]] = []

        def _flush_run() -> None:
            if len(run_toks) >= 2:
                joined = "".join(run_toks)
                j_nums = _norm_numbers(joined)
                if j_nums:
                    min_m, p0, p1 = min(run_margins, key=lambda x: x[0])
                    lp_candidates.append((j_nums, min_m, joined.strip(), p0, p1))
            run_toks.clear()
            run_margins.clear()

        for entry in logprobs:
            tok = str(entry.get("token", ""))
            pairs = _extract_top_logprobs(entry)
            margin = (pairs[0][1] - pairs[1][1]) if len(pairs) >= 2 else 999.0
            if re.fullmatch(r"\s*[+-]?[\d.,]+%?\s*", tok) and len(pairs) >= 2:
                run_toks.append(tok.strip())
                run_margins.append((margin, pairs[0][1], pairs[1][1]))
            else:
                _flush_run()
            tok_nums = _norm_numbers(tok)
            if tok_nums and len(pairs) >= 2 and margin < 0.5:
                lp_candidates.append((tok_nums, margin, tok.strip(), pairs[0][1], pairs[1][1]))
        _flush_run()

        for cand_nums, margin, tok_label, top1, top2 in lp_candidates:
            if margin >= 0.5:
                continue
            severity = "hard" if margin < 0.2 else "soft"
            for node_id, text, claim_nums, _ in eligible:
                if node_id in flags_by_node:
                    continue
                if cand_nums & claim_nums:
                    flags_by_node[node_id] = HesitationFlag(
                        node_id=node_id,
                        claim_text=text,
                        matched_phrase=f"low_logprob_margin({tok_label}={margin:.2f})",
                        evidence_snippet=f"top1={top1:.2f}, top2={top2:.2f}",
                        severity=severity,
                    )

    return list(flags_by_node.values())
