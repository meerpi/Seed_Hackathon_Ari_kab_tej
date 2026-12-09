"""Shared numeric/unit/URL extraction, universal constants, and half-ULP matching.

Single source of truth imported by `agents/det_gate.py`, `agents/constitution.py`,
`eval/metrics.py`, and `observatory/_shared.py` (keeping `observatory` isolated from `agents`).
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any

from chain_of_command.graph.models import StrictModel

URL_RE = re.compile(r"https?://[^\s<>\"'`\)\]\},;]+", re.IGNORECASE)
_INLINE_CODE_RE = re.compile(r"(?<!`)`[^`\n]+`(?!`)")
_NODE_REF_RE = re.compile(
    r"\[?@[PEFACDK][A-Za-z0-9_\-]*\]?"
    r"|\b(?:E_(?:sbx|file|web|fetch|prompt)|[FCADK]_T\d+|A_backoff)_[A-Za-z0-9_]+\b"
)

INACTIVE_STATUS_VALUES: frozenset[str] = frozenset({"REJECTED", "SUPERSEDED", "STALE", "DISPUTED"})

STANDARD_CONSTANTS: dict[str, float] = {
    "seconds_per_minute": 60.0,
    "minutes_per_hour": 60.0,
    "hours_per_day": 24.0,
    "seconds_per_hour": 3600.0,
    "seconds_per_day": 86400.0,
    "days_per_week": 7.0,
    "days_per_year": 365.0,
    "days_per_leap_year": 366.0,
    "days_per_avg_year": 365.25,
    "weeks_per_year": 52.0,
    "months_per_year": 12.0,
    "quarters_per_year": 4.0,
    "hours_per_year": 8760.0,
    "percent_base": 100.0,
    "basis_points_per_percent": 100.0,
    "basis_points_per_unit": 10000.0,
    "si_kilo": 1000.0,
    "si_mega": 1_000_000.0,
    "si_giga": 1_000_000_000.0,
    "binary_kibi": 1024.0,
    "binary_mebi": 1_048_576.0,
    "binary_gibi": 1_073_741_824.0,
    "bits_per_byte": 8.0,
    "pi": math.pi,
    "e": math.e,
    "sqrt2": math.sqrt(2.0),
    "ln2": math.log(2.0),
    "degrees_per_circle": 360.0,
    "degrees_per_straight_angle": 180.0,
    "degrees_per_right_angle": 90.0,
    "z_90": 1.645,
    "z_95": 1.96,
    "z_99": 2.576,
    "alpha_05": 0.05,
    "alpha_01": 0.01,
    "celsius_kelvin_offset": 273.15,
    "gravity_m_s2": 9.80665,
}

_UNIVERSAL_UNIT_PAIRS: tuple[tuple[float, frozenset[str]], ...] = tuple(
    (v, frozenset(units.split()))
    for v, units in (
        (
            60.0,
            "s sec secs second seconds min mins minute minutes s/min sec/min seconds/min "
            "seconds/minute min/h min/hr mins/hr minutes/hr minutes/hour",
        ),
        (24.0, "h hr hrs hour hours h/d hr/d hr/day hrs/day hours/day"),
        (7.0, "d day days d/wk day/wk days/week"),
        (365.0, "d day days days/yr days/year"),
        (366.0, "d day days days/yr days/year"),
        (365.25, "d day days days/yr days/year"),
        (52.0, "wk wks week weeks wk/yr wks/yr weeks/year"),
        (12.0, "mo mos month months mo/yr mos/yr months/year"),
        (8760.0, "h hr hrs hour hours hr/yr hrs/yr hours/year"),
        (86400.0, "s sec secs second seconds s/d s/day sec/day secs/day seconds/day"),
        (3600.0, "s sec secs second seconds s/h s/hr sec/hr secs/hr seconds/hour"),
        (
            1024.0,
            "b byte bytes kb mb gb kib mib gib bytes/kb bytes/kib kb/mb kib/mib mb/gb mib/gib",
        ),
        (1_048_576.0, "b byte bytes mb mib bytes/mb bytes/mib"),
        (1_073_741_824.0, "b byte bytes gb gib bytes/gb bytes/gib"),
        (8.0, "bit bits bits/byte"),
        (360.0, "deg degree degrees °"),
        (180.0, "deg degree degrees °"),
        (90.0, "deg degree degrees °"),
        (273.15, "k kelvin"),
        (9.80665, "m/s2 m/s^2"),
    )
)
_UNAMBIGUOUS_BARE_SCALES: frozenset[float] = frozenset(
    {1024.0, 1_048_576.0, 1_073_741_824.0, 3600.0, 86400.0, 8760.0}
)


def is_standard_constant_value(value: float) -> bool:
    """Return True if ``value`` matches a registered universal constant in STANDARD_CONSTANTS."""
    return any(
        math.isclose(value, c, rel_tol=1e-3, abs_tol=1e-6) for c in STANDARD_CONSTANTS.values()
    )


def is_universal_unit_constant(value: float, unit: str = "", raw_text: str = "") -> bool:
    """Return True if an extracted prose quantity is unmistakably a universal constant."""
    norm_unit = unit.strip().lower()
    raw_lower = raw_text.strip().lower()
    if math.isclose(value, 100.0, abs_tol=1e-9) and (
        norm_unit in {"%", "percent"} or "%" in raw_lower
    ):
        return True
    if math.isclose(value, 0.0, abs_tol=1e-9) and norm_unit in {"", "%"}:
        return True
    if ("z" in raw_lower or norm_unit == "z") and any(
        math.isclose(value, z, rel_tol=1e-3, abs_tol=1e-4) for z in (1.645, 1.96, 2.576)
    ):
        return True
    if (
        norm_unit == ""
        and not any(ch in raw_lower for ch in "₹$€£¥%")
        and (
            math.isclose(value, math.pi, rel_tol=1e-3, abs_tol=1e-4)
            or any(
                math.isclose(value, s, rel_tol=1e-9, abs_tol=1e-9) for s in _UNAMBIGUOUS_BARE_SCALES
            )
        )
    ):
        return True
    return bool(
        norm_unit
        and any(
            norm_unit in valid_units and math.isclose(value, c, rel_tol=1e-3, abs_tol=1e-6)
            for c, valid_units in _UNIVERSAL_UNIT_PAIRS
        )
    )


_STRUCTURAL_ID_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:phase|step|stage|section|option|tier|layer|level|wave|cycle|part|"
        r"table|figure|fig\.?|appendix|item|rule|task|branch|track|chapter|clause|"
        r"article|art\.?|criterion|pillar)\s+\d+(?:\.\d+)*[A-Za-z]?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:HTTP[/\s]?|HTTPS[/\s]?|ISO[-\s]?|RFC[-\s]?|IEEE[-\s]?|CVE-\d{4}-|SOC[-\s]?|"
        r"SHA-?|UTF-?|IPv|TLS\s+|OAuth\s+|SQL-?|WCAG\s+|ANSI[-\s]?|FIPS[-\s]?|"
        r"NIST[-\s]?SP\s+|EC|S)\d+(?:[\.\-/]\d+)*\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bQ[1-4](?:\s*[-–—]\s*Q[1-4])?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:Python|PyPy|Node(?:\.js)?|TypeScript|JavaScript|React|Next\.js|Vue|Svelte|"
        r"PostgreSQL|Postgres|MySQL|SQLite|Redis|MongoDB|DuckDB|"
        r"PyTorch|TensorFlow|JAX|NumPy|SciPy|FastAPI|Pydantic|Uvicorn|Ruff|Playwright|"
        r"Go|Golang|Rust|Cargo|Java|JDK|JVM|Kotlin|Swift|GCC|Clang|LLVM|CUDA|cuDNN|"
        r"Linux|Ubuntu|Debian|Alpine|macOS|Windows|Android|iOS|"
        r"Docker|Kubernetes|K8s|Terraform|Chrome|Firefox|Safari|Edge)\s+"
        r"v?\d+(?:\.\d+){0,3}(?:-[A-Za-z0-9\.]+)?\b"
        r"(?!\s*(?:%|percent\b|ms\b|s\b|sec|secs|second|min|mins|hr|hrs|hours?|days?|gb|mb|kb|tb|gib|mib|x\b))",
        re.IGNORECASE,
    ),
    re.compile(r"\bv\d+\.\d+(?:\.\d+)?(?:-[A-Za-z0-9\.]+)?\b"),
    re.compile(r"\b\d+\.\d+\.\d+\b"),
    re.compile(r"(?m)^\s*\d+[\.\)]\s+"),
    re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE),
    re.compile(
        r"(?<![₹\$€£¥\.\d\-\u2212])\b(?:1[0-2]|[1-9])\b"
        r"(?!(?:\s*%|\s*percent|\s*(?:k|m|b|t|lakh|lakhs|crore|crores|thousand|million|billion|trillion)\b|"
        r"\s*(?:usd|eur|gbp|jpy|ms|sec|secs|second|seconds|s|min|mins|minute|minutes|"
        r"hr|hrs|hours?|days?|weeks?|months?|years?|kg|g|mg|ml|l|gb|mb|kb|tb|gib|mib|kib|bytes?|bits?|pages?|mw|kw|bps|"
        r"(?:basis|percentage)\s+points?)\b))"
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
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
}
_CURRENCY_SYMBOL_MAP: dict[str, str] = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}
CURRENCY_CODES: frozenset[str] = frozenset({"USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "INR"})
_DATA_SIZE_BYTES: dict[str, float] = {
    "byte": 1.0,
    "bytes": 1.0,
    "kib": 1024.0,
    "mib": 1024.0**2,
    "gib": 1024.0**3,
    "tib": 1024.0**4,
    "kb": 1e3,
    "mb": 1e6,
    "gb": 1e9,
    "tb": 1e12,
}
_RATE_DEN_SECONDS: dict[str, float] = {
    "s": 1.0,
    "min": 60.0,
    "h": 3600.0,
    "days": 86400.0,
    "weeks": 604800.0,
    "years": 31536000.0,
}
_UNIT_ALIAS_MAP: dict[str, str] = {
    alias: canon
    for canon, aliases in (
        ("s", ("sec", "secs", "second", "seconds")),
        ("min", ("mins", "minute", "minutes")),
        ("h", ("hr", "hrs", "hour", "hours")),
        ("days", ("day",)),
        ("weeks", ("wk", "wks", "week")),
        ("months", ("mo", "mos", "month")),
        ("years", ("yr", "yrs", "year")),
        ("bytes", ("byte",)),
        ("bits", ("bit",)),
        ("pages", ("page", "database page", "database pages")),
        (
            "tx",
            (
                "transaction",
                "transactions",
                "write transaction",
                "write transactions",
                "read transaction",
                "read transactions",
            ),
        ),
        ("deg", ("degree", "degrees", "°")),
        ("req/s", ("rps",)),
        ("query/s", ("qps",)),
        ("req", ("reqs", "request", "requests")),
        ("query", ("queries",)),
        ("pp", ("percentage point", "percentage points")),
        ("ohms", ("ohm", "ω")),
        ("px", ("pixel", "pixels", "css_px", "css px", "css-px")),
        ("db", ("decibel", "decibels")),
        ("db/mw", ("db/mw",)),
        ("db/v", ("db/v",)),
    )
    for alias in aliases
}
_WORD_ONES: dict[str, int] = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_WORD_TENS: dict[str, int] = {
    w: (i + 2) * 10
    for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())
}

_APPROX_PREFIX_RE = r"(?:(?:~|≈|approx\.?\s*|approximately\s+|roughly\s+|about\s+|around\s+))?"
_ISO_DATE_RE = re.compile(
    r"\b(?P<y>(?:19|20)\d{2})-(?P<m>0[1-9]|1[0-2])-(?P<d>0[1-9]|[12]\d|3[01])\b"
)
_RATIO_RE = re.compile(
    r"(?<![A-Za-z\d:{,])\b(?P<a>\d+(?:\.\d+)?)"
    r"(?::(?P<b1>\d+(?:\.\d+)?)|[ \t]+:[ \t]+(?P<b2>\d+(?:\.\d+)?))\b(?![\d:])"
)
_GROUPED_INT = r"(?:\d{1,2}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})+)"
_SCI_NUM = r"\d+(?:\.\d+)?[eE][+\-\u2212]?\d+"
_NUM_TOKEN = rf"(?:{_GROUPED_INT}(?:\.\d+)?|{_SCI_NUM}|\d+(?:\.\d+)?)"
_NUM_TOKEN_2PLUS = rf"(?:{_GROUPED_INT}(?:\.\d+)?|{_SCI_NUM}|\d+\.\d+|\d{{2,}})"
_UNIT_TIGHT_PAT = (
    r"(?:ms|sec|secs|min|mins|hr|hrs|px|css_px|kg|mg|ml|"
    r"gb|mb|kb|tb|gib|mib|kib|tib|bytes?|bits?|mw|kw|bps|rps|qps|"
    r"hz|khz|mhz|ghz|deg|degrees?|ohms?|Ω|db(?:/(?:mw|v))?|x)"
    r"(?:/(?:sec|secs|second|seconds|s|min|mins|minute|minutes|hr|hrs|hour|hours|h|"
    r"day|days|d|wk|wks|week|weeks|yr|yrs|year|years|tx|op|ops|req|reqs|requests?|query|queries))?"
)
_UNIT_SPACED_PAT = (
    r"(?:USD|EUR|GBP|JPY|CAD|AUD|CHF|INR|ms|sec|secs|second|seconds|min|mins|minute|minutes|"
    r"hr|hrs|hour|hours|day|days|wk|wks|week|weeks|mo|mos|month|months|yr|yrs|year|years|"
    r"px|css[_\- ]?px|pixels?|kg|g|mg|ml|l|gb|mb|kb|tb|gib|mib|kib|tib|bytes?|bits?|(?:database[ \t]+)?pages?(?:/tx)?|"
    r"mw|kw|w|bps|basis[ \t]+points?|percentage[ \t]+points?|rps|qps|hz|khz|mhz|ghz|deg|degrees?|°|ohms?|Ω|db/(?:mw|v)|decibels?)"
    r"(?:/(?:sec|secs|second|seconds|s|min|mins|minute|minutes|hr|hrs|hour|hours|h|"
    r"day|days|d|wk|wks|week|weeks|yr|yrs|year|years|tx|op|ops|req|reqs|requests?|query|queries))?"
    r"|(?:(?:write|read)[ \t]+)?(?:transactions?|requests?|reqs?|ops?|tx|queries)/(?:sec|secs|second|seconds|s|min|mins|minute|minutes|hr|hrs|hour|hours|h)"
)
_CURRENCY_NUM_RE = re.compile(
    _APPROX_PREFIX_RE
    + r"(?:(?<![A-Za-z\d])(?P<neg>[-\u2212]))?"
    + r"(?:(?P<sym>[₹\$€£¥])[ \t]*|(?P<code>\b(?:USD|EUR|GBP|JPY|CAD|AUD|CHF|INR)[ \t]+|\bRs\.?[ \t]*))"
    + rf"(?P<num>{_NUM_TOKEN})"
    + r"(?:[ \t]*(?P<scale>thousand|million|billion|trillion|lakhs?|lacs?|crores?|mm|mn|bn|tn|cr)\b"
    + r"|(?P<scale_tight>(?-i:[kKMBT]))(?![A-Za-z-]))?"
    + r"(?:[ \t]*(?P<rate>/(?:year|yr|month|mo|week|wk|day|hr|h|min|s)\b))?",
    re.IGNORECASE,
)
_RANGE_CURRENCY_RE = re.compile(
    _APPROX_PREFIX_RE
    + r"(?:(?P<sym>[₹\$€£¥])[ \t]*|(?P<code>\b(?:USD|EUR|GBP|JPY|CAD|AUD|CHF|INR)[ \t]+|\bRs\.?[ \t]*))"
    + rf"(?P<a>{_NUM_TOKEN})"
    + r"(?:[ \t]*(?P<scale_a>thousand|million|billion|trillion|lakhs?|lacs?|crores?|mm|mn|bn|tn|cr)\b"
    + r"|(?P<scale_a_tight>(?-i:[kKMBT]))(?![A-Za-z-]))?"
    + r"[ \t]*[-–—][ \t]*"
    + r"(?:(?P<sym2>[₹\$€£¥])[ \t]*|(?P<code2>\b(?:USD|EUR|GBP|JPY|CAD|AUD|CHF|INR)[ \t]+|\bRs\.?[ \t]*))?"
    + rf"(?P<b>{_NUM_TOKEN})"
    + r"(?:[ \t]*(?P<scale>thousand|million|billion|trillion|lakhs?|lacs?|crores?|mm|mn|bn|tn|cr)\b"
    + r"|(?P<scale_tight>(?-i:[kKMBT]))(?![A-Za-z-]))?",
    re.IGNORECASE,
)
_RANGE_UNIT_RE = re.compile(
    _APPROX_PREFIX_RE
    + rf"(?<![A-Za-z\d\.\-/])(?P<a>{_NUM_TOKEN})"
    + r"[ \t]*(?P<pct_a>%|percent\b|pct\b)?[ \t]*[-–—][ \t]*"
    + rf"(?P<b>{_NUM_TOKEN})"
    + r"(?:[ \t]*(?P<pct>%|percent\b|pct\b)"
    + r"|[ \t]*(?P<scale>thousand|million|billion|trillion|lakhs?|lacs?|crores?)\b"
    + rf"|(?P<unit_tight>{_UNIT_TIGHT_PAT})\b"
    + rf"|[ \t]+(?P<unit>{_UNIT_SPACED_PAT})\b)",
    re.IGNORECASE,
)
_RANGE_LEAD_UNIT_RE = re.compile(
    r"\b(?P<lead_unit>days?|weeks?|wks?|months?|mos?|years?|yrs?|hours?|hrs?|minutes?|mins?|seconds?|secs?)"
    r"[ \t]+(?P<a>\d+(?:\.\d+)?)[ \t]*[-–—][ \t]*(?P<b>\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_RANGE_STANDALONE_RE = re.compile(
    rf"(?<![A-Za-z\d\.\-/])(?P<a>{_NUM_TOKEN_2PLUS})[ \t]*[-–][ \t]*(?P<b>{_NUM_TOKEN_2PLUS})(?![A-Za-z\d,\.\-/])",
    re.IGNORECASE,
)
_DIMENSION_RE = re.compile(
    rf"(?<![A-Za-z\d\.])(?P<a>{_NUM_TOKEN})[ \t]*[x\u00d7][ \t]*(?P<b>{_NUM_TOKEN})(?![A-Za-z\d\.])",
    re.IGNORECASE,
)
_NUM_UNIT_RE = re.compile(
    _APPROX_PREFIX_RE
    + r"(?<![A-Za-z\d\.])(?P<neg>(?<![A-Za-z\d\.%])[-\u2212])?"
    + rf"(?P<num>{_NUM_TOKEN})"
    + r"(?:[ \t]*(?P<pct>%|percent\b|pct\b)"
    + r"|[ \t]*(?P<scale>thousand|million|billion|trillion|lakhs?|lacs?|crores?)\b"
    + rf"|(?P<unit_tight>{_UNIT_TIGHT_PAT})\b"
    + r"|(?P<short_scale>(?-i:[kKMBT]))(?![A-Za-z-])"
    + rf"|[ \t\-]+(?P<unit>{_UNIT_SPACED_PAT})\b)",
    re.IGNORECASE,
)
_WORD_NUM_TOKEN = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
)
_WORD_QUANTITY_RE = re.compile(
    _APPROX_PREFIX_RE
    + rf"\b(?P<words>{_WORD_NUM_TOKEN}(?:[ \t\-]+(?:and[ \t]+)?{_WORD_NUM_TOKEN})*)"
    + r"(?:[ \t]+point[ \t]+(?P<frac>(?:zero|one|two|three|four|five|six|seven|eight|nine)(?:[ \t]+(?:zero|one|two|three|four|five|six|seven|eight|nine))*))?"
    + r"[ \t]+(?P<tail>percent|%|thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)
_STANDALONE_NUM_RE = re.compile(
    _APPROX_PREFIX_RE
    + r"(?<![A-Za-z\d\.\-/])(?<!\d,)(?P<neg>[-\u2212])?"
    + rf"(?P<num>{_NUM_TOKEN_2PLUS})"
    + r"(?!(?:[A-Za-z\d]|,\d|/\d|-\d|\.\d))",
    re.IGNORECASE,
)
_COMPOUND_CUR_RE = re.compile(
    r"^(?P<cur>₹|\$|€|£|¥|usd|eur|gbp|jpy|cad|aud|chf|inr|rs\.?)[_\s\-]*(?P<sc>k|m|mm|mn|b|bn|t|cr|thousand|million|billion|trillion|lakhs?|lacs?|crores?)$"
)
_REV_CUR_RE = re.compile(
    r"^(?P<sc>k|m|mm|mn|b|bn|t|cr|thousand|million|billion|trillion|lakhs?|lacs?|crores?)[_\s\-]*(?P<cur>₹|\$|€|£|¥|usd|eur|gbp|jpy|inr)$"
)
_IS_APPROX_RE = re.compile(r"^(?:~|≈|approx|roughly|about|around)", re.IGNORECASE)
_FENCED_CODE_BLOCK_RE = re.compile(
    r"^[ \t]*```[ \t]*(?:html|htm|css|scss|less|js|javascript|ts|typescript|"
    r"jsx|tsx|python|py|sh|bash|zsh|sql|xml|svg|vue|svelte|c|cpp|rust|go|java|"
    r"swift|kotlin|ruby|php|json|yaml|yml|toml)\b[^\n]*\n.*?^[ \t]*```[ \t]*$",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)


def _parse_word_number(words: str, frac_words: str | None = None) -> float | None:
    current = 0
    seen = False
    for tok in re.split(r"[\s\-]+", words.strip().lower()):
        if tok in {"", "and"}:
            continue
        if tok in _WORD_ONES:
            current += _WORD_ONES[tok]
        elif tok in _WORD_TENS:
            current += _WORD_TENS[tok]
        elif tok == "hundred":
            current = (current or 1) * 100
        else:
            return None
        seen = True
    if not seen:
        return None
    val = float(current)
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
    if lower_u in {"%", "percent", "pct", "percentage"} or lower_u.startswith(("percent_", "pct_")):
        return value, "%"
    if lower_u in {"bps", "basis_points", "basis points", "basis_point", "basis point"}:
        return value / 100.0, "%"

    for pattern in (_COMPOUND_CUR_RE, _REV_CUR_RE):
        if m := pattern.match(lower_u):
            cur = m.group("cur")
            return value * _SCALE_MAP[m.group("sc")], _CURRENCY_SYMBOL_MAP.get(cur, cur.upper())

    if raw_u in _CURRENCY_SYMBOL_MAP:
        return value, _CURRENCY_SYMBOL_MAP[raw_u]
    upper_cur = raw_u.rstrip(".").upper()
    if upper_cur == "RS":
        return value, "INR"
    if upper_cur in CURRENCY_CODES:
        return value, upper_cur
    if "/" in raw_u:
        num_part, den_part = raw_u.split("/", 1)
        num_val, num_norm = normalize_value_and_unit(value, num_part.strip())
        _, den_norm = normalize_value_and_unit(1.0, den_part.strip())
        if num_norm and den_norm:
            if den_norm in _RATE_DEN_SECONDS:
                return num_val / _RATE_DEN_SECONDS[den_norm], f"{num_norm}/s"
            return num_val, f"{num_norm}/{den_norm}"
    if lower_u in _DATA_SIZE_BYTES:
        return value * _DATA_SIZE_BYTES[lower_u], "bytes"
    if raw_u in {"K", "M", "B", "T"} or (len(lower_u) > 1 and lower_u in _SCALE_MAP):
        return value * _SCALE_MAP[lower_u], ""
    return value, _UNIT_ALIAS_MAP.get(lower_u, lower_u)


def units_compatible(unit_a: str, unit_b: str) -> bool:
    """Return True when two normalized units are compatible for value comparison."""
    ua, ub = unit_a.strip(), unit_b.strip()
    if ua == ub or not ua or not ub:
        return True
    if {ua, ub} <= {"%", "ratio", "fraction"} and "%" in {ua, ub}:
        return True
    for rate_u, base_u in ((ua, ub), (ub, ua)):
        if "/" in rate_u and "/" not in base_u:
            num_p, den_p = rate_u.split("/", 1)
            if num_p == base_u and den_p == "months":
                return True
    return ua.lower() == ub.lower()


def _tol_for(
    target_mag: float,
    precision_decimals: int,
    scale_factor: float,
    is_approx: bool,
) -> float:
    base_eps = 1e-6 * max(1.0, abs(target_mag))
    if precision_decimals >= 1:
        raw_half = 0.5 * (10.0 ** (-precision_decimals)) * scale_factor
        half_ulp = (
            min(raw_half, 0.005 * abs(target_mag)) if scale_factor > 1.0 else raw_half
        ) + base_eps
    else:
        half_ulp = base_eps
    return max(half_ulp, 0.015 * abs(target_mag)) if is_approx else half_ulp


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


def _parse_num_token(num_str: str) -> float:
    return float(num_str.replace(",", "").replace("\u2212", "-"))


def _precision_decimals(num_str: str) -> int:
    s = num_str.replace(",", "").replace("\u2212", "-")
    if "e" in s or "E" in s:
        mant, exp_s = re.split(r"[eE]", s, maxsplit=1)
        mant_dec = len(mant.split(".", 1)[1]) if "." in mant else 0
        try:
            exp_i = int(exp_s)
        except ValueError:
            return mant_dec
        return max(0, mant_dec - exp_i)
    return len(s.split(".", 1)[1]) if "." in s else 0


def _currency_unit_from_groups(sym: str | None, code: str | None) -> str:
    if sym:
        return _CURRENCY_SYMBOL_MAP.get(sym, "")
    if code:
        c = code.strip().rstrip(".").upper()
        return "INR" if c == "RS" else c
    return ""


class NumericMatcher:
    """Deterministic quantity and URL extractor with format & display-rounding equivalence."""

    def extract_urls(self, text: str) -> list[str]:
        """Extract all http/https URLs verbatim, stripping trailing punctuation."""
        return [c for m in URL_RE.finditer(text) if (c := m.group(0).rstrip(".,;:!?)]}\"'`"))]

    @staticmethod
    def _mask_excluded_spans(
        text: str,
        *,
        mask_code_blocks: bool = False,
        mask_inline_code: bool = False,
    ) -> str:
        chars = list(text)
        patterns: list[re.Pattern[str]] = [URL_RE, _NODE_REF_RE, *_STRUCTURAL_ID_RES]
        if mask_code_blocks:
            patterns.append(_FENCED_CODE_BLOCK_RE)
        if mask_inline_code:
            patterns.append(_INLINE_CODE_RE)
        for pattern in patterns:
            for m in pattern.finditer(text):
                for idx in range(m.start(), m.end()):
                    if chars[idx] != "\n":
                        chars[idx] = " "
        return "".join(chars)

    def extract_quantities(
        self,
        text: str,
        *,
        mask_code_blocks: bool = False,
        mask_inline_code: bool = False,
    ) -> list[ExtractedQuantity]:
        """Extract empirical quantities while excluding structural IDs, URLs, and small structural counts."""
        masked = self._mask_excluded_spans(
            text, mask_code_blocks=mask_code_blocks, mask_inline_code=mask_inline_code
        )
        occupied_mask = bytearray(len(text))
        results: list[ExtractedQuantity] = []

        def _add_span(
            span_start: int,
            span_end: int,
            val: float,
            unit: str,
            norm_val: float,
            norm_unit: str,
            scale: float,
            prec: int,
            approx: bool,
        ) -> None:
            occupied_mask[span_start:span_end] = b"\x01" * (span_end - span_start)
            results.append(
                ExtractedQuantity(
                    raw_text=text[span_start:span_end].strip(),
                    value=val,
                    unit=unit,
                    normalized_value=norm_val,
                    normalized_unit=norm_unit,
                    scale_factor=scale,
                    precision_decimals=prec,
                    is_approximate=approx,
                    span_start=span_start,
                    span_end=span_end,
                )
            )

        def _add(
            m: re.Match[str],
            val: float,
            unit: str,
            norm_val: float,
            norm_unit: str,
            scale: float,
            prec: int,
            approx: bool,
        ) -> None:
            _add_span(m.start(), m.end(), val, unit, norm_val, norm_unit, scale, prec, approx)

        def _free(m: re.Match[str]) -> bool:
            return not any(occupied_mask[m.start() : m.end()])

        for m in _ISO_DATE_RE.finditer(masked):
            if _free(m):
                val = float(f"{m.group('y')}{m.group('m')}{m.group('d')}")
                _add(m, val, "date", val, "date", 1.0, 0, False)

        for m in _RATIO_RE.finditer(masked):
            if _free(m):
                b_val = float(m.group("b1") or m.group("b2"))
                if b_val != 0.0:
                    ratio_val = float(m.group("a")) / b_val
                    _add(m, ratio_val, "ratio", ratio_val, "ratio", 1.0, 4, False)

        for m in _RANGE_CURRENCY_RE.finditer(masked):
            if not _free(m):
                continue
            unit = _currency_unit_from_groups(m.group("sym"), m.group("code"))
            shared_scale_raw = (m.group("scale") or m.group("scale_tight") or "").strip().lower()
            shared_scale = _SCALE_MAP.get(shared_scale_raw, 1.0)
            scale_a_raw = (m.group("scale_a") or m.group("scale_a_tight") or "").strip().lower()
            scale_a = _SCALE_MAP.get(scale_a_raw, shared_scale)
            unit_b = _currency_unit_from_groups(m.group("sym2"), m.group("code2")) or unit
            approx = bool(_IS_APPROX_RE.match(text[m.start() : m.end()].strip()))
            a_str, b_str = m.group("a"), m.group("b")
            va, vb = _parse_num_token(a_str), _parse_num_token(b_str)
            occupied_mask[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
            _add_span(
                m.start(),
                m.end("a"),
                va,
                unit,
                va * scale_a,
                unit,
                scale_a,
                _precision_decimals(a_str),
                approx,
            )
            b_s = (
                m.start("sym2")
                if m.group("sym2")
                else (m.start("code2") if m.group("code2") else m.start("b"))
            )
            _add_span(
                b_s,
                m.end(),
                vb,
                unit_b,
                vb * shared_scale,
                unit_b,
                shared_scale,
                _precision_decimals(b_str),
                approx,
            )

        for m in _RANGE_UNIT_RE.finditer(masked):
            if not _free(m):
                continue
            approx = bool(_IS_APPROX_RE.match(text[m.start() : m.end()].strip()))
            a_str, b_str = m.group("a"), m.group("b")
            va, vb = _parse_num_token(a_str), _parse_num_token(b_str)
            scale_word = (m.group("scale") or "").strip().lower()
            unit_raw = (m.group("unit_tight") or m.group("unit") or "").strip()
            occupied_mask[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
            for idx_ep, (num_s, num_v, sp_s, sp_e) in enumerate(
                ((a_str, va, m.start(), m.end("a")), (b_str, vb, m.start("b"), m.end()))
            ):
                if m.group("pct") or (idx_ep == 0 and m.group("pct_a")):
                    u_lbl, nv, nu, sc = "%", num_v, "%", 1.0
                elif scale_word:
                    sc = _SCALE_MAP.get(scale_word, 1.0)
                    u_lbl, nv, nu = "", num_v * sc, ""
                else:
                    u_lbl = unit_raw
                    nv, nu = normalize_value_and_unit(num_v, unit_raw)
                    sc = abs(nv / num_v) if num_v != 0.0 and nv != num_v else 1.0
                _add_span(sp_s, sp_e, num_v, u_lbl, nv, nu, sc, _precision_decimals(num_s), approx)

        for m in _RANGE_LEAD_UNIT_RE.finditer(masked):
            if not _free(m):
                continue
            lead_u = m.group("lead_unit").strip()
            a_str, b_str = m.group("a"), m.group("b")
            va, vb = _parse_num_token(a_str), _parse_num_token(b_str)
            nva, nua = normalize_value_and_unit(va, lead_u)
            nvb, nub = normalize_value_and_unit(vb, lead_u)
            occupied_mask[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
            _add_span(
                m.start("a"),
                m.end("a"),
                va,
                lead_u,
                nva,
                nua,
                1.0,
                _precision_decimals(a_str),
                False,
            )
            _add_span(
                m.start("b"),
                m.end("b"),
                vb,
                lead_u,
                nvb,
                nub,
                1.0,
                _precision_decimals(b_str),
                False,
            )

        for m in _RANGE_STANDALONE_RE.finditer(masked):
            if not _free(m):
                continue
            a_str, b_str = m.group("a"), m.group("b")
            va, vb = _parse_num_token(a_str), _parse_num_token(b_str)
            occupied_mask[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
            _add_span(
                m.start("a"), m.end("a"), va, "", va, "", 1.0, _precision_decimals(a_str), False
            )
            _add_span(
                m.start("b"), m.end("b"), vb, "", vb, "", 1.0, _precision_decimals(b_str), False
            )

        for m in _DIMENSION_RE.finditer(masked):
            if not _free(m):
                continue
            a_str, b_str = m.group("a"), m.group("b")
            if a_str == "0" and m.group(0).lower().startswith("0x"):
                continue
            va, vb = _parse_num_token(a_str), _parse_num_token(b_str)
            occupied_mask[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
            _add_span(
                m.start("a"), m.end("a"), va, "", va, "", 1.0, _precision_decimals(a_str), False
            )
            _add_span(
                m.start("b"), m.end("b"), vb, "", vb, "", 1.0, _precision_decimals(b_str), False
            )

        for m in _CURRENCY_NUM_RE.finditer(masked):
            if not _free(m):
                continue
            num_str = m.group("num")
            val = (-1.0 if m.group("neg") else 1.0) * _parse_num_token(num_str)
            scale_raw = (m.group("scale") or m.group("scale_tight") or "").strip().lower()
            scale = _SCALE_MAP.get(scale_raw, 1.0)
            base_unit = _currency_unit_from_groups(m.group("sym"), m.group("code"))
            rate_part = (m.group("rate") or "").strip()
            unit = f"{base_unit}{rate_part}" if rate_part else base_unit
            nv, nu = normalize_value_and_unit(val * scale, unit)
            prec = _precision_decimals(num_str)
            _add(
                m,
                val,
                unit,
                nv,
                nu,
                scale,
                prec,
                bool(_IS_APPROX_RE.match(text[m.start() : m.end()].strip())),
            )

        for m in _WORD_QUANTITY_RE.finditer(masked):
            if not _free(m):
                continue
            parsed_val = _parse_word_number(m.group("words"), m.group("frac"))
            if parsed_val is None:
                continue
            tail = m.group("tail").strip().lower()
            unit, scale = (
                ("%", 1.0) if tail in {"percent", "%"} else ("", _SCALE_MAP.get(tail, 1.0))
            )
            prec = len(m.group("frac").split()) if m.group("frac") else 0
            _add(
                m,
                parsed_val,
                unit,
                parsed_val * scale,
                unit,
                scale,
                prec,
                bool(_IS_APPROX_RE.match(text[m.start() : m.end()].strip())),
            )

        for m in _NUM_UNIT_RE.finditer(masked):
            if not _free(m):
                continue
            num_str = m.group("num")
            val = (-1.0 if m.group("neg") else 1.0) * _parse_num_token(num_str)
            scale_word = (m.group("scale") or m.group("short_scale") or "").strip().lower()
            unit_raw = (m.group("unit_tight") or m.group("unit") or "").strip()
            if m.group("pct"):
                unit, norm_val, norm_unit, scale = "%", val, "%", 1.0
            elif scale_word:
                scale = _SCALE_MAP.get(scale_word, 1.0)
                unit, norm_val, norm_unit = "", val * scale, ""
            else:
                unit = unit_raw
                norm_val, norm_unit = normalize_value_and_unit(val, unit_raw)
                scale = abs(norm_val / val) if val != 0.0 and norm_val != val else 1.0
            prec = _precision_decimals(num_str)
            _add(
                m,
                val,
                unit,
                norm_val,
                norm_unit,
                scale,
                prec,
                bool(_IS_APPROX_RE.match(text[m.start() : m.end()].strip())),
            )

        for m in _STANDALONE_NUM_RE.finditer(masked):
            if not _free(m):
                continue
            num_str = m.group("num")
            val = (-1.0 if m.group("neg") else 1.0) * _parse_num_token(num_str)
            prec = _precision_decimals(num_str)
            _add(
                m,
                val,
                "",
                val,
                "",
                1.0,
                prec,
                bool(_IS_APPROX_RE.match(text[m.start() : m.end()].strip())),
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
        if (
            extracted.normalized_unit == "date"
            and target_raw
            and extracted.raw_text.strip() == target_raw.strip()
        ):
            return True
        norm_target_val, norm_target_unit = normalize_value_and_unit(target_value, target_unit)
        ext_val, ext_unit = extracted.normalized_value, extracted.normalized_unit
        if ext_unit and norm_target_unit and not units_compatible(ext_unit, norm_target_unit):
            return False

        tol = _tol_for(
            norm_target_val,
            extracted.precision_decimals,
            extracted.scale_factor,
            extracted.is_approximate,
        )
        if abs(ext_val - norm_target_val) <= tol:
            return True

        # Unannotated table/sandbox prints vs scaled byte/rate units (both directions).
        if (
            not ext_unit
            and extracted.scale_factor == 1.0
            and target_unit.strip()
            and norm_target_unit not in CURRENCY_CODES
            and (norm_target_unit == "bytes" or "/" in norm_target_unit)
        ):
            if abs(ext_val - target_value) <= _tol_for(
                target_value, extracted.precision_decimals, 1.0, extracted.is_approximate
            ):
                return True
        if (
            not norm_target_unit
            and ext_unit
            and extracted.value != ext_val
            and ext_unit not in CURRENCY_CODES
            and (ext_unit == "bytes" or "/" in ext_unit)
        ):
            if abs(extracted.value - target_value) <= _tol_for(
                target_value, extracted.precision_decimals, 1.0, extracted.is_approximate
            ):
                return True

        # Percentage <-> decimal ratio equivalence (14% <-> 0.14).
        if ext_unit == "%" and norm_target_unit in {"", "ratio", "fraction"}:
            pct_tol = _tol_for(
                norm_target_val * 100.0,
                extracted.precision_decimals,
                extracted.scale_factor,
                extracted.is_approximate,
            )
            if abs(ext_val - (norm_target_val * 100.0)) <= pct_tol:
                return True
        if norm_target_unit == "%" and ext_unit in {"", "ratio", "fraction"}:
            r_half = (
                0.5 * (10.0 ** (-extracted.precision_decimals)) * 100.0
                if extracted.precision_decimals >= 1
                else 0.0
            )
            r_tol = max(
                r_half + 1e-4, 0.015 * abs(norm_target_val) if extracted.is_approximate else 0.0
            )
            if abs((ext_val * 100.0) - norm_target_val) <= r_tol:
                return True
        return False


def sanitize_python_constraint_expr(raw: Any, *, unwrap_assert: bool = True) -> str | None:
    """Unwrap optional single `assert ...` and validate Python expression syntax via AST."""
    expr = str(raw or "").strip()
    if not expr:
        return None
    if unwrap_assert and expr.startswith("assert "):
        candidate = expr[len("assert ") :].strip()
        try:
            if not isinstance(ast.parse(candidate, mode="eval").body, ast.Tuple):
                expr = candidate
        except SyntaxError:
            pass
    try:
        ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    return expr


__all__ = [
    "CURRENCY_CODES",
    "ExtractedQuantity",
    "INACTIVE_STATUS_VALUES",
    "NumericMatcher",
    "STANDARD_CONSTANTS",
    "URL_RE",
    "is_standard_constant_value",
    "is_universal_unit_constant",
    "normalize_value_and_unit",
    "sanitize_python_constraint_expr",
    "units_compatible",
]
