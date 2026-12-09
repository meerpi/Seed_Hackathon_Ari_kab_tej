"""MAKER red-flagging filter and First-to-Ahead-by-k ballot consensus."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

from chain_of_command.graph.models import LLMResponse
from chain_of_command.llm.parser import extract_thought_and_payload

_REFUSAL_RE = re.compile(
    r"\b(i\s+cannot|i\s+can['’]?t|i\s+don['’]?t\s+know|i\s+am\s+unable\s+to|"
    r"unable\s+to\s+provide|cannot\s+fulfill|as\s+an\s+ai)\b",
    re.IGNORECASE,
)


def is_red_flagged(
    response: LLMResponse,
    max_expected_tokens: int,
    require_valid_payload: bool = True,
) -> tuple[bool, str | None]:
    """Pre-ballot MAKER filter discarding empty, rambling (>2.5x), refusal, or invalid JSON outputs."""
    if not response.text.strip():
        return True, "empty_output"

    token_count = (
        response.output_tokens if response.output_tokens > 0 else max(1, len(response.text) // 4)
    )
    if max_expected_tokens > 0 and token_count > 2.5 * max_expected_tokens:
        return True, f"excess_length:{token_count}>{2.5 * max_expected_tokens:.0f}"

    if require_valid_payload:
        parsed = extract_thought_and_payload(response)
        if parsed.payload is not None:
            return False, None
        if _REFUSAL_RE.search(response.text):
            return True, "refusal"
        return True, f"invalid_payload:{parsed.parse_error}"

    if _REFUSAL_RE.search(response.text):
        return True, "refusal"

    return False, None


def _normalize_json_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return 0 if value == 0.0 else value
    if isinstance(value, list):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _normalize_json_value(v) for k, v in value.items()}
    return value


def canonicalize_ballot(candidate: str) -> tuple[str, str]:
    """Return `(vote_key, canonical_output)` normalizing JSON key order and numeric formatting."""
    stripped = candidate.strip()
    loaded: Any = None
    try:
        loaded = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = extract_thought_and_payload(LLMResponse(text=stripped))
        loaded = parsed.payload

    if isinstance(loaded, dict | list):
        canonical = json.dumps(
            _normalize_json_value(loaded),
            sort_keys=True,
            separators=(",", ":"),
        )
        return canonical, canonical

    normalized_text = " ".join(stripped.split())
    return normalized_text, stripped


def first_to_ahead_by_k(candidates: list[str], k: int = 2) -> str | None:
    """Sequential SPRT First-to-Ahead-by-k ballot counter with JSON canonicalization."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not candidates:
        return None

    counts: Counter[str] = Counter()
    values: dict[str, str] = {}
    for candidate in candidates:
        key, canonical = canonicalize_ballot(candidate)
        if not key:
            continue
        counts[key] += 1
        values.setdefault(key, canonical)
        runner_up = max((cnt for other, cnt in counts.items() if other != key), default=0)
        if counts[key] - runner_up >= k:
            return values[key]

    return None
