"""Stage 3A Deterministic Gate: numeric/unit/denominator/URL/constraint/hesitation checks.

Owned by Lane 2 (Kabir). Implements `DeterministicGateProtocol` from `contracts.py` and
exposes `NumericMatcher` / `ExtractedQuantity` for symmetric post-hoc auditing (Lane 3).
Zero LLM calls, zero rubber-stamping.
"""

from __future__ import annotations

import ast
import math
import re
import uuid
from typing import Any

from chain_of_command.agents.constitution import (
    is_standard_constant_value,
    is_universal_unit_constant,
)
from chain_of_command.contracts import SandboxProtocol
from chain_of_command.graph.models import (
    CommitResult,
    DefectClass,
    EpistemicTier,
    EvidenceSourceType,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphSnapshot,
    HesitationFlag,
    NodeStatus,
    RejectionTicket,
    StrictModel,
)

_INACTIVE_STATUSES: frozenset[NodeStatus] = frozenset(
    {
        NodeStatus.REJECTED,
        NodeStatus.SUPERSEDED,
        NodeStatus.STALE,
        NodeStatus.DISPUTED,
    }
)

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},;]+", re.IGNORECASE)
_NODE_REF_RE = re.compile(r"\[?@[PEFACDK][A-Za-z0-9_\-]*\]?")

# Structural / protocol / standard identifiers excluded from empirical quantity checks.
_STRUCTURAL_ID_RES: tuple[re.Pattern[str], ...] = (
    # Phase 1, Step 3, Stage 3A, Section 2.1, Option 2, Tier 1, Layer 3, Table 2, etc.
    re.compile(
        r"\b(?:phase|step|stage|section|option|tier|layer|level|wave|cycle|part|"
        r"table|figure|fig\.?|appendix|item|rule|task|branch|track|chapter|clause|"
        r"article|art\.?|criterion|pillar)\s+\d+(?:\.\d+)*[A-Za-z]?\b",
        re.IGNORECASE,
    ),
    # Standards, protocols & status/error codes: HTTP 503, HTTP/2, ISO 27001, RFC 9110, IEEE 802.11, CVE-2024-1234
    re.compile(
        r"\b(?:HTTP[/\s]?|HTTPS[/\s]?|ISO[-\s]?|RFC[-\s]?|IEEE[-\s]?|CVE-\d{4}-|SOC[-\s]?|"
        r"SHA-?|UTF-?|IPv|TLS\s+|OAuth\s+|SQL-?|WCAG\s+|ANSI[-\s]?|FIPS[-\s]?|"
        r"NIST[-\s]?SP\s+|EC|S)\d+(?:[\.\-/]\d+)*\b",
        re.IGNORECASE,
    ),
    # Quarters: Q1, Q2, Q3, Q4, Q1-Q4
    re.compile(r"\bQ[1-4](?:\s*[-–—]\s*Q[1-4])?\b", re.IGNORECASE),
    # Semver: v2.1, v1.2.3, 3.12.0
    re.compile(r"\bv\d+\.\d+(?:\.\d+)?(?:-[A-Za-z0-9\.]+)?\b"),
    re.compile(r"\b\d+\.\d+\.\d+\b"),
    # Numbered list markers at line start: "1. Foo", "2) Bar"
    re.compile(r"(?m)^\s*\d+[\.\)]\s+"),
    # Numeric ordinals: 1st, 2nd, 3rd, 4th ...
    re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE),
    # Bare small integer counts (<= 12) before structural nouns (never domain measurements/entities)
    re.compile(
        r"(?<![\$€£¥\.\d\-])\b(?:1[0-2]|[1-9])\b"
        r"(?!(?:\s*%|\s*percent|\s*(?:k|m|b|t|thousand|million|billion|trillion)\b|"
        r"\s*(?:usd|eur|gbp|jpy|ms|sec|s|min|hr|hrs|hours?|days?|weeks?|months?|years?|"
        r"kg|g|mg|ml|l|gb|mb|kb|tb|mw|kw|bps)\b))"
        r"\s+(?:[A-Za-z\-]+\s+){0,2}"
        r"(?:steps?|risks?|options?|phases?|stages?|criteria|pillars?|tracks?|layers?|"
        r"recommendations?|scenarios?|factors?|categories|category|branches?|priorities|"
        r"priority|controls?|safeguards?|hypotheses|gaps?|assumptions?|trade-?offs?|"
        r"constraints?|findings?|actions?|sections?|deliverables?|milestones?|objectives?|"
        r"principles?|components?|dimensions?|reasons?|alternatives?|approaches?|issues?|"
        r"items?|themes?|checks?|gates?|auditors?|modes?|levels?|tiers?|rules?|paths?|"
        r"points?|questions?|areas?|goals?|tasks?)\b",
        re.IGNORECASE,
    ),
)

_SCALE_MAP: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mm": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "tn": 1e12,
    "trillion": 1e12,
}

_CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
}

_CURRENCY_CODES: frozenset[str] = frozenset(
    {"USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "INR"}
)

_WORD_ONES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_WORD_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_APPROX_PREFIX_RE = r"(?:(?:~|≈|approx\.?\s*|approximately\s+|roughly\s+|about\s+|around\s+))?"

# ISO dates: 2026-08-15 (CVE-YYYY-NNNN is already masked before extraction)
_ISO_DATE_RE = re.compile(
    r"\b(?P<y>(?:19|20)\d{2})-(?P<m>0[1-9]|1[0-2])-(?P<d>0[1-9]|[12]\d|3[01])\b"
)

# Ratios: 3:1, 4.5:2 (excluding HH:MM:SS timestamps)
_RATIO_RE = re.compile(
    r"(?<![A-Za-z\d:])\b(?P<a>\d+(?:\.\d+)?)\s*:\s*(?P<b>\d+(?:\.\d+)?)\b(?![\d:])"
)

# Currency + number + optional scale: $1.2 million, -$1,200,000, $40M, USD 40B, €500k
_CURRENCY_NUM_RE = re.compile(
    _APPROX_PREFIX_RE
    + r"(?:(?<![A-Za-z\d])(?P<neg>-)\s*)?"
    + r"(?:(?P<sym>[\$€£¥])\s*|(?P<code>USD|EUR|GBP|JPY|CAD|AUD|CHF|INR)\s+)"
    + r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    + r"(?:\s*(?P<scale>thousand|million|billion|trillion|[KMBT]\b))?",
    re.IGNORECASE,
)

# Number + percent / scale / unit: 14%, -39%, 14.3%, 14 percent, 1.2M, 40 ms, 256 MB
_NUM_UNIT_RE = re.compile(
    _APPROX_PREFIX_RE
    + r"(?<![A-Za-z\d\.])"
    + r"(?P<neg>-)?"
    + r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    + r"(?:"
    + r"\s*(?P<pct>%|percent\b|pct\b)"
    + r"|\s*(?P<scale>thousand|million|billion|trillion)\b"
    + r"|(?P<short_scale>[KMBT])\b"
    + r"|\s+(?P<unit>USD|EUR|GBP|JPY|ms|sec|secs|second|seconds|min|mins|minute|minutes|"
    + r"hr|hrs|hour|hours|day|days|wk|wks|week|weeks|mo|mos|month|months|yr|yrs|year|years|"
    + r"kg|g|mg|ml|l|gb|mb|kb|tb|bytes?|bits?|mw|kw|w|bps|req/s|rps|qps|deg|degrees?|°)\b"
    + r")",
    re.IGNORECASE,
)

# Word-number + percent / scale: "fourteen percent", "two million", "twenty-five percent"
_WORD_NUM_TOKEN = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
)
_WORD_QUANTITY_RE = re.compile(
    _APPROX_PREFIX_RE
    + rf"\b(?P<words>{_WORD_NUM_TOKEN}(?:[\s\-]+(?:and\s+)?{_WORD_NUM_TOKEN})*)"
    + r"(?:\s+point\s+(?P<frac>(?:zero|one|two|three|four|five|six|seven|eight|nine)(?:\s+(?:zero|one|two|three|four|five|six|seven|eight|nine))*))?"
    + r"\s+(?P<tail>percent|%|thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)

# Standalone empirical numbers (decimals, comma-grouped, or bare integers >= 2 digits)
_STANDALONE_NUM_RE = re.compile(
    _APPROX_PREFIX_RE
    + r"(?<![A-Za-z\d\.\-/])"
    + r"(?P<neg>-)?"
    + r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{2,})"
    + r"(?![A-Za-z\d\.\-/])",
    re.IGNORECASE,
)

_HESITATION_RE = re.compile(
    r"\b(?:i(?:'|’)?m\s+guessing|just\s+guessing|wild\s+guess|guessing|not\s+sure|"
    r"no\s+idea|probably\s+around|roughly|ballpark|made\s+up|fabricat\w*|"
    r"unsure|might\s+be\s+around|hard\s+to\s+say|i\s+think\s+maybe|assuming\s+without)\b",
    re.IGNORECASE,
)


def _parse_word_number(words: str, frac_words: str | None = None) -> float | None:
    tokens = re.split(r"[\s\-]+", words.strip().lower())
    total = 0
    current = 0
    seen = False
    for tok in tokens:
        if tok in {"", "and"}:
            continue
        if tok in _WORD_ONES:
            current += _WORD_ONES[tok]
            seen = True
        elif tok in _WORD_TENS:
            current += _WORD_TENS[tok]
            seen = True
        elif tok == "hundred":
            current = (current or 1) * 100
            seen = True
        else:
            return None
    if not seen:
        return None
    total += current
    val = float(total)
    if frac_words:
        digits: list[str] = []
        for ftok in frac_words.strip().lower().split():
            if ftok in _WORD_ONES and _WORD_ONES[ftok] < 10:
                digits.append(str(_WORD_ONES[ftok]))
            else:
                return None
        val += float(f"0.{''.join(digits)}")
    return val


def normalize_value_and_unit(value: float, unit: str = "") -> tuple[float, str]:
    """Normalize a numeric figure's scale suffix encoded in its unit (e.g., USD_M -> USD * 1e6)."""
    raw_u = unit.strip()
    if not raw_u:
        return value, ""

    lower_u = raw_u.lower()
    if lower_u in {"%", "percent", "pct"}:
        return value, "%"
    if lower_u in {"bps", "basis_points", "basis points"}:
        return value / 100.0, "%"

    # Handle patterns like USD_M, USD_K, USD_B, $M, $B, M USD, EUR_M
    m_compound = re.match(
        r"^(?P<cur>\$|€|£|¥|usd|eur|gbp|jpy|cad|aud|chf|inr)[_\s\-]*(?P<sc>k|m|mm|mn|b|bn|t|thousand|million|billion|trillion)$",
        lower_u,
    )
    if m_compound:
        cur = m_compound.group("cur")
        base_cur = _CURRENCY_SYMBOL_MAP.get(cur, cur.upper())
        mult = _SCALE_MAP[m_compound.group("sc")]
        return value * mult, base_cur

    m_rev = re.match(
        r"^(?P<sc>k|m|mm|mn|b|bn|t|thousand|million|billion|trillion)[_\s\-]*(?P<cur>\$|€|£|¥|usd|eur|gbp|jpy)$",
        lower_u,
    )
    if m_rev:
        cur = m_rev.group("cur")
        base_cur = _CURRENCY_SYMBOL_MAP.get(cur, cur.upper())
        mult = _SCALE_MAP[m_rev.group("sc")]
        return value * mult, base_cur

    if raw_u in _CURRENCY_SYMBOL_MAP:
        return value, _CURRENCY_SYMBOL_MAP[raw_u]
    if raw_u.upper() in _CURRENCY_CODES:
        return value, raw_u.upper()
    if lower_u in _SCALE_MAP:
        return value * _SCALE_MAP[lower_u], ""

    # Time/mass/data canonical aliases
    alias_map = {
        "sec": "s",
        "secs": "s",
        "second": "s",
        "seconds": "s",
        "mins": "min",
        "minute": "min",
        "minutes": "min",
        "hr": "h",
        "hrs": "h",
        "hour": "h",
        "hours": "h",
        "day": "days",
        "wk": "weeks",
        "wks": "weeks",
        "week": "weeks",
        "mo": "months",
        "mos": "months",
        "month": "months",
        "yr": "years",
        "yrs": "years",
        "year": "years",
        "byte": "bytes",
        "bit": "bits",
        "degree": "deg",
        "degrees": "deg",
        "°": "deg",
    }
    return value, alias_map.get(lower_u, lower_u)


def _units_compatible(unit_a: str, unit_b: str) -> bool:
    ua = unit_a.strip()
    ub = unit_b.strip()
    if ua == ub:
        return True
    if not ua or not ub:
        # Allow unitless match EXCEPT currency vs percent mismatch
        other = ua or ub
        return other not in _CURRENCY_CODES or not (ua and ub)
    if ua == "%" and ub in {"ratio", "fraction"}:
        return True
    if ub == "%" and ua in {"ratio", "fraction"}:
        return True
    return ua.lower() == ub.lower()


def _count_decimals(num_str: str) -> int:
    if "." not in num_str:
        return 0
    return len(num_str.split(".", 1)[1])


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip().lower()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        return f"v_{cleaned}"
    return cleaned


class ExtractedQuantity(StrictModel):
    """Normalized quantitative token extracted from prose or evidence."""

    raw_text: str
    value: float
    unit: str = ""
    normalized_value: float
    normalized_unit: str = ""
    scale_factor: float = 1.0
    precision_decimals: int = 0
    is_approximate: bool = False
    span_start: int = 0
    span_end: int = 0


class NumericMatcher:
    """Deterministic quantity and URL extractor with format & display-rounding equivalence."""

    def extract_urls(self, text: str) -> list[str]:
        """Extract all http/https URLs verbatim, stripping trailing punctuation."""
        urls: list[str] = []
        for match in _URL_RE.finditer(text):
            cleaned = match.group(0).rstrip(".,;:!?)]}\"'")
            if cleaned:
                urls.append(cleaned)
        return urls

    @staticmethod
    def _mask_excluded_spans(text: str) -> str:
        chars = list(text)

        def _blank(start: int, end: int) -> None:
            for idx in range(start, end):
                if chars[idx] != "\n":
                    chars[idx] = " "

        for m in _URL_RE.finditer(text):
            _blank(m.start(), m.end())
        for m in _NODE_REF_RE.finditer(text):
            _blank(m.start(), m.end())
        for pattern in _STRUCTURAL_ID_RES:
            for m in pattern.finditer(text):
                _blank(m.start(), m.end())
        return "".join(chars)

    def extract_quantities(self, text: str) -> list[ExtractedQuantity]:
        """Extract empirical quantities while excluding structural IDs, URLs, and small structural counts."""
        masked = self._mask_excluded_spans(text)
        occupied: list[tuple[int, int]] = []
        results: list[ExtractedQuantity] = []

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in occupied)

        def _record(item: ExtractedQuantity) -> None:
            occupied.append((item.span_start, item.span_end))
            results.append(item)

        # 0. ISO dates (YYYY-MM-DD) and explicit ratios (a:b)
        for m in _ISO_DATE_RE.finditer(masked):
            if _overlaps(m.start(), m.end()):
                continue
            raw = text[m.start() : m.end()].strip()
            val = float(f"{m.group('y')}{m.group('m')}{m.group('d')}")
            _record(
                ExtractedQuantity(
                    raw_text=raw,
                    value=val,
                    unit="date",
                    normalized_value=val,
                    normalized_unit="date",
                    scale_factor=1.0,
                    precision_decimals=0,
                    is_approximate=False,
                    span_start=m.start(),
                    span_end=m.end(),
                )
            )

        for m in _RATIO_RE.finditer(masked):
            if _overlaps(m.start(), m.end()):
                continue
            a_val = float(m.group("a"))
            b_val = float(m.group("b"))
            if b_val == 0.0:
                continue
            raw = text[m.start() : m.end()].strip()
            ratio_val = a_val / b_val
            _record(
                ExtractedQuantity(
                    raw_text=raw,
                    value=ratio_val,
                    unit="ratio",
                    normalized_value=ratio_val,
                    normalized_unit="ratio",
                    scale_factor=1.0,
                    precision_decimals=4,
                    is_approximate=False,
                    span_start=m.start(),
                    span_end=m.end(),
                )
            )

        # 1. Currency quantities ($1.2 million, -$1,200,000, $40B, USD 40M)
        for m in _CURRENCY_NUM_RE.finditer(masked):
            if _overlaps(m.start(), m.end()):
                continue
            raw = text[m.start() : m.end()].strip()
            num_str = m.group("num")
            sign = -1.0 if m.group("neg") else 1.0
            val = sign * float(num_str.replace(",", ""))
            scale_raw = (m.group("scale") or "").strip().lower()
            scale = _SCALE_MAP.get(scale_raw, 1.0)
            sym = m.group("sym")
            code = m.group("code")
            unit = _CURRENCY_SYMBOL_MAP.get(sym, "") if sym else (code.upper() if code else "")
            is_approx = bool(re.match(r"^(?:~|≈|approx|roughly|about|around)", raw, re.IGNORECASE))
            _record(
                ExtractedQuantity(
                    raw_text=raw,
                    value=val,
                    unit=unit,
                    normalized_value=val * scale,
                    normalized_unit=unit,
                    scale_factor=scale,
                    precision_decimals=_count_decimals(num_str),
                    is_approximate=is_approx,
                    span_start=m.start(),
                    span_end=m.end(),
                )
            )

        # 2. Word-numbers with percent or scale ("fourteen percent", "two million")
        for m in _WORD_QUANTITY_RE.finditer(masked):
            if _overlaps(m.start(), m.end()):
                continue
            raw = text[m.start() : m.end()].strip()
            parsed_val = _parse_word_number(m.group("words"), m.group("frac"))
            if parsed_val is None:
                continue
            tail = m.group("tail").strip().lower()
            is_approx = bool(re.match(r"^(?:~|≈|approx|roughly|about|around)", raw, re.IGNORECASE))
            if tail in {"percent", "%"}:
                unit = "%"
                scale = 1.0
            else:
                unit = ""
                scale = _SCALE_MAP.get(tail, 1.0)
            _record(
                ExtractedQuantity(
                    raw_text=raw,
                    value=parsed_val,
                    unit=unit,
                    normalized_value=parsed_val * scale,
                    normalized_unit=unit,
                    scale_factor=scale,
                    precision_decimals=len((m.group("frac") or "").split())
                    if m.group("frac")
                    else 0,
                    is_approximate=is_approx,
                    span_start=m.start(),
                    span_end=m.end(),
                )
            )

        # 3. Numeric + percent / scale / unit (14%, -39%, 14.3%, 1.2M, 40 ms)
        for m in _NUM_UNIT_RE.finditer(masked):
            if _overlaps(m.start(), m.end()):
                continue
            raw = text[m.start() : m.end()].strip()
            num_str = m.group("num")
            sign = -1.0 if m.group("neg") else 1.0
            val = sign * float(num_str.replace(",", ""))
            is_approx = bool(re.match(r"^(?:~|≈|approx|roughly|about|around)", raw, re.IGNORECASE))
            pct = m.group("pct")
            scale_word = (m.group("scale") or m.group("short_scale") or "").strip().lower()
            unit_raw = (m.group("unit") or "").strip()

            if pct:
                norm_val, norm_unit = val, "%"
                scale = 1.0
                unit = "%"
            elif scale_word:
                scale = _SCALE_MAP.get(scale_word, 1.0)
                norm_val, norm_unit = val * scale, ""
                unit = ""
            else:
                scale = 1.0
                unit = unit_raw
                norm_val, norm_unit = normalize_value_and_unit(val, unit_raw)

            _record(
                ExtractedQuantity(
                    raw_text=raw,
                    value=val,
                    unit=unit,
                    normalized_value=norm_val,
                    normalized_unit=norm_unit,
                    scale_factor=scale,
                    precision_decimals=_count_decimals(num_str),
                    is_approximate=is_approx,
                    span_start=m.start(),
                    span_end=m.end(),
                )
            )

        # 4. Standalone empirical numbers
        for m in _STANDALONE_NUM_RE.finditer(masked):
            if _overlaps(m.start(), m.end()):
                continue
            raw = text[m.start() : m.end()].strip()
            num_str = m.group("num")
            sign = -1.0 if m.group("neg") else 1.0
            val = sign * float(num_str.replace(",", ""))
            is_approx = bool(re.match(r"^(?:~|≈|approx|roughly|about|around)", raw, re.IGNORECASE))
            _record(
                ExtractedQuantity(
                    raw_text=raw,
                    value=val,
                    unit="",
                    normalized_value=val,
                    normalized_unit="",
                    scale_factor=1.0,
                    precision_decimals=_count_decimals(num_str),
                    is_approximate=is_approx,
                    span_start=m.start(),
                    span_end=m.end(),
                )
            )

        results.sort(key=lambda item: item.span_start)
        return results

    def values_match(
        self,
        extracted: ExtractedQuantity,
        target_value: float,
        target_unit: str = "",
        target_raw: str = "",
    ) -> bool:
        """Check whether an extracted prose quantity matches a registered figure within half-ULP rounding."""
        if extracted.normalized_unit == "date" and target_raw:
            if extracted.raw_text.strip() == target_raw.strip():
                return True

        norm_target_val, norm_target_unit = normalize_value_and_unit(target_value, target_unit)
        ext_val = extracted.normalized_value
        ext_unit = extracted.normalized_unit

        # Reject explicit unit incompatibilities (e.g., USD vs EUR, USD vs %, ms vs s)
        if ext_unit and norm_target_unit and not _units_compatible(ext_unit, norm_target_unit):
            return False

        # Compute tight half-ULP display-rounding tolerance.
        # Only apply half-ULP when precision_decimals >= 1, and cap scaled units (K/M/B/T)
        # at <= 0.5% relative so coarse numbers like "$1B" never match "$600M".
        base_eps = 1e-6 * max(1.0, abs(norm_target_val))
        if extracted.precision_decimals >= 1:
            raw_half_ulp = 0.5 * (10.0 ** (-extracted.precision_decimals)) * extracted.scale_factor
            if extracted.scale_factor > 1.0:
                rel_cap = 0.005 * abs(norm_target_val)
                half_ulp = min(raw_half_ulp, rel_cap) + base_eps
            else:
                half_ulp = raw_half_ulp + base_eps
        else:
            half_ulp = base_eps

        tol = max(half_ulp, 0.015 * abs(norm_target_val)) if extracted.is_approximate else half_ulp

        if abs(ext_val - norm_target_val) <= tol:
            return True

        # Handle percentage <-> decimal ratio equivalence (14% <-> 0.14)
        if ext_unit == "%" and norm_target_unit in {"", "ratio", "fraction"}:
            if abs(ext_val - (norm_target_val * 100.0)) <= tol:
                return True
        if norm_target_unit == "%" and ext_unit in {"", "ratio", "fraction"}:
            ratio_half_ulp = (
                0.5 * (10.0 ** (-extracted.precision_decimals)) * 100.0
                if extracted.precision_decimals >= 1
                else 0.0
            )
            ratio_tol = max(
                ratio_half_ulp + 1e-4,
                0.015 * abs(norm_target_val) if extracted.is_approximate else 0.0,
            )
            if abs((ext_val * 100.0) - norm_target_val) <= ratio_tol:
                return True

        return False


class _TransientSCADG:
    """Read-only lightweight SCADG wrapper used by DeterministicGate when invoking sandbox."""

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
    """Detect mismatches between uncertain `<think>`/logprobs and confident non-assumption claims."""
    flags: list[HesitationFlag] = []
    matcher = NumericMatcher()

    if thinking:
        sentences = re.split(r"(?<=[\.\!\?\n])\s+", thinking)
        hedged_sentences = [s.strip() for s in sentences if _HESITATION_RE.search(s)]
        if hedged_sentences:
            hedged_nums: list[tuple[ExtractedQuantity, str, str]] = []
            for sent in hedged_sentences:
                m_phrase = _HESITATION_RE.search(sent)
                phrase = m_phrase.group(0) if m_phrase else "uncertainty"
                for qty in matcher.extract_quantities(sent):
                    hedged_nums.append((qty, phrase, sent))

            for claim in delta.claims:
                if claim.epistemic_tier in {
                    EpistemicTier.EXPLICIT_ASSUMPTION,
                    EpistemicTier.KNOWLEDGE_GAP,
                }:
                    continue
                claim_qtys = matcher.extract_quantities(claim.text)
                matched = False
                for c_qty in claim_qtys:
                    for h_qty, phrase, sent in hedged_nums:
                        if matcher.values_match(
                            c_qty, h_qty.normalized_value, h_qty.normalized_unit
                        ):
                            flags.append(
                                HesitationFlag(
                                    node_id=claim.id,
                                    claim_text=claim.text,
                                    matched_phrase=phrase,
                                    evidence_snippet=sent[:240],
                                    severity="hard",
                                )
                            )
                            matched = True
                            break
                    if matched:
                        break

                if not matched:
                    # Also check strong keyword overlap between hedged thought and non-assumption claim
                    claim_words = {w for w in re.findall(r"[a-z]{5,}", claim.text.lower())}
                    for sent in hedged_sentences:
                        sent_words = {w for w in re.findall(r"[a-z]{5,}", sent.lower())}
                        if len(claim_words & sent_words) >= 3:
                            m_phrase = _HESITATION_RE.search(sent)
                            flags.append(
                                HesitationFlag(
                                    node_id=claim.id,
                                    claim_text=claim.text,
                                    matched_phrase=m_phrase.group(0) if m_phrase else "uncertainty",
                                    evidence_snippet=sent[:240],
                                    severity="hard",
                                )
                            )
                            break

    if logprobs:
        low_conf_tokens: list[str] = []
        for entry in logprobs:
            tok = str(entry.get("token", "")).strip()
            lp = entry.get("logprob")
            if isinstance(lp, (int, float)) and lp < -1.5 and re.search(r"\d", tok):
                low_conf_tokens.append(tok)
        if low_conf_tokens:
            flagged_ids = {f.node_id for f in flags}
            for claim in delta.claims:
                if claim.id in flagged_ids or claim.epistemic_tier in {
                    EpistemicTier.EXPLICIT_ASSUMPTION,
                    EpistemicTier.KNOWLEDGE_GAP,
                }:
                    continue
                for tok in low_conf_tokens:
                    if tok in claim.text:
                        flags.append(
                            HesitationFlag(
                                node_id=claim.id,
                                claim_text=claim.text,
                                matched_phrase=f"low_logprob({tok})",
                                evidence_snippet=f"Low token confidence on '{tok}'",
                                severity="hard",
                            )
                        )
                        break

    return flags


class DeterministicGate:
    """Stage 3A deterministic verification gate (0 LLM calls, 0% rubber-stamping)."""

    def __init__(
        self,
        sandbox: SandboxProtocol,
        matcher: NumericMatcher | None = None,
    ) -> None:
        self._sandbox = sandbox
        self._matcher = matcher or NumericMatcher()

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

    def _match_quantity_against_figures(
        self,
        qty: ExtractedQuantity,
        active_figures: list[FigureNode],
        assumption_texts: list[str],
    ) -> bool:
        if is_universal_unit_constant(qty.value, qty.unit, qty.raw_text):
            return True

        for fig in active_figures:
            if self._matcher.values_match(qty, fig.value, fig.unit, fig.raw_text):
                return True

        for a_text in assumption_texts:
            for a_qty in self._matcher.extract_quantities(a_text):
                if self._matcher.values_match(
                    qty, a_qty.normalized_value, a_qty.normalized_unit, a_qty.raw_text
                ):
                    return True
        return False

    def _audit_figure_provenance_and_collisions(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta,
        all_ids: set[str],
    ) -> list[RejectionTicket]:
        tickets: list[RejectionTicket] = []
        figure_by_id: dict[str, FigureNode] = {
            f.id: f
            for f in list(snapshot.figures) + list(delta.figures)
            if f.status not in _INACTIVE_STATUSES
        }
        prompt_by_id = {p.id: p for p in list(snapshot.prompt_facts) + list(delta.prompt_facts)}
        ev_by_id = {e.id: e for e in list(snapshot.evidence) + list(delta.evidence)}

        # Index existing active snapshot figures by (entity, metric, time_scope)
        existing_index: dict[tuple[str, str, str], list[FigureNode]] = {}
        for f in snapshot.figures:
            if f.status in _INACTIVE_STATUSES:
                continue
            key = (f.entity.strip().lower(), f.metric.strip().lower(), f.time_scope.strip().lower())
            existing_index.setdefault(key, []).append(f)

        for fig in delta.figures:
            norm_val, norm_unit = normalize_value_and_unit(fig.value, fig.unit)

            # 1. Origin & source_ids validation
            if fig.origin == FigureOrigin.STANDARD_CONSTANT:
                if not is_standard_constant_value(fig.value):
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=(
                                f"Figure '{fig.raw_text}' ({fig.value}) claims STANDARD_CONSTANT "
                                "origin but is not in STANDARD_CONSTANTS."
                            ),
                            required_fix="Cite verified source evidence or mark as EXPLICIT_ASSUMPTION.",
                        )
                    )
                    continue
            elif fig.origin == FigureOrigin.ASSUMPTION:
                missing_srcs = [sid for sid in fig.source_ids if sid not in all_ids]
                if missing_srcs:
                    tickets.append(
                        self._make_ticket(
                            target_node_id=fig.id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=f"Assumption figure '{fig.id}' references missing IDs: {missing_srcs}.",
                            required_fix="Link to an existing AssumptionNode ID.",
                        )
                    )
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
            for sid in fig.source_ids:
                src_fig = figure_by_id.get(sid)
                if src_fig is not None:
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

                if src_text and fig.origin != FigureOrigin.COMPUTED:
                    src_qtys = self._matcher.extract_quantities(src_text)
                    if src_qtys:
                        matched_src = any(
                            self._matcher.values_match(sq, fig.value, fig.unit, fig.raw_text)
                            for sq in src_qtys
                        )
                        if not matched_src:
                            tickets.append(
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
        checks: dict[str, str] = {}
        check_meta: dict[str, tuple[str, str, DefectClass]] = {}

        ev_by_id = {e.id: e for e in list(snapshot.evidence) + list(delta.evidence)}

        # 1. COMPUTED figure replay checks (and stdout verification when code is absent)
        for fig in delta.figures:
            if fig.origin != FigureOrigin.COMPUTED:
                continue
            for sid in fig.source_ids:
                ev = ev_by_id.get(sid)
                if ev and ev.source_type in {
                    EvidenceSourceType.PYTHON_SANDBOX,
                    EvidenceSourceType.Z3_SOLVER,
                }:
                    if ev.code:
                        cid = f"replay_{fig.id}"
                        checks[cid] = ev.code
                        check_meta[cid] = (
                            fig.id,
                            f"Replay of COMPUTED figure '{fig.id}' via {sid}",
                            DefectClass.UNSOURCED_FIGURE,
                        )
                    else:
                        out_qtys = self._matcher.extract_quantities(ev.quote_or_stdout or "")
                        if not out_qtys or not any(
                            self._matcher.values_match(oq, fig.value, fig.unit, fig.raw_text)
                            for oq in out_qtys
                        ):
                            tickets.append(
                                self._make_ticket(
                                    target_node_id=fig.id,
                                    defect_class=DefectClass.UNSOURCED_FIGURE,
                                    concrete_evidence=(
                                        f"COMPUTED figure '{fig.id}' ({fig.raw_text}) does not match "
                                        f"logged sandbox stdout in '{sid}': {(ev.quote_or_stdout or '<empty>')[:200]}"
                                    ),
                                    required_fix="Print the computed numeric value in sandbox stdout and match the FIGURE value to it.",
                                )
                            )
                    break

        # 2. Active CONSTRAINT evaluation checks
        bindings: dict[str, float] = {}
        for fig in active_figures:
            norm_val, _ = normalize_value_and_unit(fig.value, fig.unit)
            m_ident = _sanitize_ident(fig.metric)
            em_ident = _sanitize_ident(f"{fig.entity}_{fig.metric}")
            bindings[m_ident] = norm_val
            bindings[em_ident] = norm_val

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

            ignored_names = {
                "abs",
                "min",
                "max",
                "round",
                "sum",
                "True",
                "False",
                "math",
                "sympy",
            }
            referenced_names = {
                node.id
                for node in ast.walk(expr_ast)
                if isinstance(node, ast.Name) and node.id not in ignored_names
            }
            required_keys = set(con.bound_keys) | referenced_names
            if not required_keys or not required_keys.issubset(bindings.keys()):
                continue

            bound_subset = {k: bindings[k] for k in sorted(required_keys)}
            preamble: list[str] = []
            if "math" in con.expression_py:
                preamble.append("import math")
            assign_lines = preamble + [f"{k} = {repr(v)}" for k, v in bound_subset.items()]
            fail_msg = f"Constraint {con.id} ({con.expression_py}) failed with {bound_subset}"
            snippet = (
                "\n".join(assign_lines)
                + f"\n_result = bool({con.expression_py})\n"
                + "if not _result:\n"
                + f"    raise AssertionError({repr(fail_msg)})\n"
                + "print('CONSTRAINT_PASS')\n"
            )
            cid = f"constraint_{con.id}"
            checks[cid] = snippet
            check_meta[cid] = (con.id, con.expression_py, DefectClass.CONSTRAINT_VIOLATION)

        if not checks:
            return tickets

        batch_results = await self._sandbox.execute_batch(
            checks,
            _TransientSCADG(snapshot),
            "det_gate",
        )

        fig_by_id = {f.id: f for f in delta.figures}
        for cid, res in batch_results.items():
            target_id, desc, defect_cls = check_meta[cid]
            if cid.startswith("replay_"):
                fig = fig_by_id[target_id]
                if not res.ok:
                    tickets.append(
                        self._make_ticket(
                            target_node_id=target_id,
                            defect_class=DefectClass.UNSOURCED_FIGURE,
                            concrete_evidence=f"{desc} failed during sandbox replay: {res.error or res.stderr}",
                            required_fix="Re-run valid Python code and update the COMPUTED figure to match stdout.",
                        )
                    )
                else:
                    replayed_qtys = self._matcher.extract_quantities(res.stdout)
                    if not replayed_qtys or not any(
                        self._matcher.values_match(rq, fig.value, fig.unit, fig.raw_text)
                        for rq in replayed_qtys
                    ):
                        tickets.append(
                            self._make_ticket(
                                target_node_id=target_id,
                                defect_class=DefectClass.UNSOURCED_FIGURE,
                                concrete_evidence=(
                                    f"COMPUTED figure '{fig.id}' ({fig.raw_text}) does not match "
                                    f"replayed sandbox stdout: {(res.stdout.strip() or '<empty>')[:200]}"
                                ),
                                required_fix="Print the computed numeric value in sandbox stdout and update the FIGURE to match.",
                            )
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

        return tickets

    async def audit_submission(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta,
        draft_text: str,
        agent_id: str,
        thinking: str | None = None,
        logprobs: list[dict[str, Any]] | None = None,
    ) -> list[RejectionTicket]:
        """Run all Stage 3A deterministic checks against a specialist submission."""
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

        active_figures = [
            f
            for f in list(snapshot.figures) + list(delta.figures)
            if f.status not in _INACTIVE_STATUSES
        ]
        assumption_texts = [
            a.assumed_value_or_range
            for a in list(snapshot.assumptions) + list(delta.assumptions)
            if a.status not in _INACTIVE_STATUSES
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

        # 2. Figure provenance, unit/denominator mismatch, and collision checks
        tickets.extend(self._audit_figure_provenance_and_collisions(snapshot, delta, all_ids))

        # 3. Draft prose quantity verification
        for qty in self._matcher.extract_quantities(draft_text):
            if not self._match_quantity_against_figures(qty, active_figures, assumption_texts):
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

        # 4. Claim lineage & PARAMETRIC_PROPOSED numeric gate
        rejected_ids = {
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
        for claim in delta.claims:
            if claim.epistemic_tier == EpistemicTier.PARAMETRIC_PROPOSED:
                for qty in self._matcher.extract_quantities(claim.text):
                    if not self._match_quantity_against_figures(
                        qty, active_figures, assumption_texts
                    ):
                        tickets.append(
                            self._make_ticket(
                                target_node_id=claim.id,
                                defect_class=DefectClass.UNSOURCED_FIGURE,
                                concrete_evidence=(
                                    f"PARAMETRIC_PROPOSED claim '{claim.id}' contains unsourced "
                                    f"empirical figure '{qty.raw_text}'."
                                ),
                                required_fix=(
                                    "Remove empirical figures from PARAMETRIC_PROPOSED claims or "
                                    "back them with verified EVIDENCE / EXPLICIT_ASSUMPTION."
                                ),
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
    ) -> list[RejectionTicket]:
        """Post-Synthesis Deterministic Delta Gate checking final prose against Approved SCADG."""
        tickets: list[RejectionTicket] = []
        allowed_urls = self._collect_allowed_urls(snapshot)
        active_figures = [f for f in snapshot.figures if f.status not in _INACTIVE_STATUSES]
        assumption_texts = [
            a.assumed_value_or_range
            for a in snapshot.assumptions
            if a.status not in _INACTIVE_STATUSES
        ]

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

        for qty in self._matcher.extract_quantities(final_text):
            if not self._match_quantity_against_figures(qty, active_figures, assumption_texts):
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
]
