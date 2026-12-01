"""Static Epistemic Constitution, 5 domain-agnostic cognitive meta-skills, and universal constants.

Owned by Lane 2 (Kabir). Strictly 100% topic-free: zero hardcoded domain personas,
industry verticals, or static domain rubrics.
"""

from __future__ import annotations

import math

EPISTEMIC_CONSTITUTION: str = (
    "EPISTEMIC CONSTITUTION (IMMUTABLE)\n"
    "1. Ground every empirical figure, date, ratio, and quote in an explicit source ID "
    "(@P# prompt fact, @E# file/sandbox/web evidence, @A# declared assumption, or universal "
    "STANDARD_CONSTANT). Never fabricate statistics, citations, or URLs.\n"
    "2. Never cite any URL unless it appears verbatim in the user prompt or tool-logged web evidence.\n"
    "3. Offload all arithmetic, aggregations, unit conversions, and constraint checks to the "
    "Python/SymPy/Z3 sandbox; never perform multi-step math mentally.\n"
    "4. Tag every claim by epistemic tier: PROMPT_FACT, SOURCE_VERIFIED, COMPUTED, DERIVED, "
    "PARAMETRIC_PROPOSED (general principles with zero unsourced figures), EXPLICIT_ASSUMPTION "
    "(with parameter value/range and sensitivity threshold), or KNOWLEDGE_GAP (exact missing fact "
    "and fastest verification action).\n"
    "5. Respect assigned scope and forbidden-overlap boundaries. Emit flat structured deltas, "
    "surface contradictions explicitly via FLAG_CONFLICT, and prefer calibrated conditional bounds "
    "over unwarranted certainty."
)

META_SKILLS: dict[str, str] = {
    "quantitative_modeler": (
        "Formulate explicit symbolic and numerical models from verified inputs. "
        "Verify every unit, denominator, and time scope; run all calculations, sensitivity sweeps, "
        "and sanity bounds inside the Python/SymPy sandbox before emitting FIGURE records."
    ),
    "constraint_verifier": (
        "Translate explicit requirements, limits, resource caps, schedules, and invariants into "
        "executable Python/SymPy or Z3 assertions. Test feasibility, detect boundary violations, "
        "and emit concrete counter-examples whenever constraints conflict."
    ),
    "causal_risk_analyst": (
        "Trace upstream dependencies, failure modes, edge conditions, and second-order cascades. "
        "Separate observed causes from hypothesized mechanisms, identify single points of failure, "
        "and state testable falsification conditions and mitigation triggers."
    ),
    "rule_compliance_mapper": (
        "Decompose explicit policies, specifications, protocols, and criteria into atomic checkable "
        "obligations. Map each obligation strictly to prompt or workspace evidence, flag gaps or "
        "ambiguous clauses as KNOWLEDGE_GAP, and avoid extrapolating unwritten requirements."
    ),
    "tradeoff_architect": (
        "Compare viable options across explicitly weighted criteria grounded in verified constraints. "
        "Quantify opportunity costs where data exists, mark unmeasured dimensions as EXPLICIT_ASSUMPTION "
        "with decision-flipping thresholds, and preserve genuine ties as CONDITIONAL_ON branches."
    ),
}

STANDARD_CONSTANTS: dict[str, float] = {
    # Calendar & time conversions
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
    # Percentage, basis points & SI / binary scale factors
    "percent_base": 100.0,
    "basis_points_per_percent": 100.0,
    "basis_points_per_unit": 10000.0,
    "si_kilo": 1000.0,
    "si_mega": 1_000_000.0,
    "si_giga": 1_000_000_000.0,
    "binary_kibi": 1024.0,
    "binary_mebi": 1_048_576.0,
    "bits_per_byte": 8.0,
    # Mathematical & geometric constants
    "pi": math.pi,
    "e": math.e,
    "sqrt2": math.sqrt(2.0),
    "ln2": math.log(2.0),
    "degrees_per_circle": 360.0,
    "degrees_per_straight_angle": 180.0,
    "degrees_per_right_angle": 90.0,
    # Standard statistical z-scores & significance thresholds
    "z_90": 1.645,
    "z_95": 1.96,
    "z_99": 2.576,
    "alpha_05": 0.05,
    "alpha_01": 0.01,
    # Standard physical/SI unit conversions
    "celsius_kelvin_offset": 273.15,
    "gravity_m_s2": 9.80665,
}

# Unit-qualified pairs safe for automatic prose exemption without an explicit FIGURE node.
_UNIVERSAL_UNIT_PAIRS: tuple[tuple[float, frozenset[str]], ...] = (
    (
        60.0,
        frozenset({"s", "sec", "secs", "second", "seconds", "min", "mins", "minute", "minutes"}),
    ),
    (24.0, frozenset({"h", "hr", "hrs", "hour", "hours"})),
    (7.0, frozenset({"d", "day", "days"})),
    (365.0, frozenset({"d", "day", "days"})),
    (366.0, frozenset({"d", "day", "days"})),
    (365.25, frozenset({"d", "day", "days"})),
    (52.0, frozenset({"wk", "wks", "week", "weeks"})),
    (12.0, frozenset({"mo", "mos", "month", "months"})),
    (8760.0, frozenset({"h", "hr", "hrs", "hour", "hours"})),
    (86400.0, frozenset({"s", "sec", "secs", "second", "seconds"})),
    (3600.0, frozenset({"s", "sec", "secs", "second", "seconds"})),
    (1024.0, frozenset({"b", "byte", "bytes", "kb", "mb", "gb"})),
    (8.0, frozenset({"bit", "bits"})),
    (360.0, frozenset({"deg", "degree", "degrees", "°"})),
    (180.0, frozenset({"deg", "degree", "degrees", "°"})),
    (90.0, frozenset({"deg", "degree", "degrees", "°"})),
    (273.15, frozenset({"k", "kelvin"})),
    (9.80665, frozenset({"m/s2", "m/s^2"})),
)


def is_standard_constant_value(value: float) -> bool:
    """Return True if ``value`` matches a registered universal constant in STANDARD_CONSTANTS."""
    return any(
        math.isclose(value, const_val, rel_tol=1e-3, abs_tol=1e-6)
        for const_val in STANDARD_CONSTANTS.values()
    )


def is_universal_unit_constant(value: float, unit: str = "", raw_text: str = "") -> bool:
    """Return True if an extracted prose quantity is unmistakably a universal constant.

    Intentionally strict so arbitrary empirical measurements (e.g., '24% drop' or '60ms latency')
    are NOT exempted just because 24 or 60 appear in STANDARD_CONSTANTS.
    """
    norm_unit = unit.strip().lower()
    raw_lower = raw_text.strip().lower()

    if math.isclose(value, 100.0, abs_tol=1e-9) and (
        norm_unit in {"%", "percent"} or "%" in raw_lower
    ):
        return True
    if math.isclose(value, 0.0, abs_tol=1e-9) and norm_unit in {"", "%"}:
        return True
    if any(
        math.isclose(value, z_val, rel_tol=1e-3, abs_tol=1e-4) for z_val in (1.645, 1.96, 2.576)
    ) and ("z" in raw_lower or norm_unit == "z"):
        return True
    if math.isclose(value, math.pi, rel_tol=1e-3, abs_tol=1e-4):
        return True

    if norm_unit:
        for const_val, valid_units in _UNIVERSAL_UNIT_PAIRS:
            if norm_unit in valid_units and math.isclose(
                value, const_val, rel_tol=1e-3, abs_tol=1e-6
            ):
                return True
    return False


__all__ = [
    "EPISTEMIC_CONSTITUTION",
    "META_SKILLS",
    "STANDARD_CONSTANTS",
    "is_standard_constant_value",
    "is_universal_unit_constant",
]
