"""Unit tests for the static Epistemic Constitution, 5 meta-skills, and standard constants."""

from __future__ import annotations

import math

from chain_of_command.agents.constitution import (
    EPISTEMIC_CONSTITUTION,
    META_SKILLS,
    STANDARD_CONSTANTS,
    is_standard_constant_value,
    is_universal_unit_constant,
)


def test_constitution_is_compact_and_topic_free() -> None:
    approx_tokens = len(EPISTEMIC_CONSTITUTION) // 4
    assert 100 <= approx_tokens <= 280
    lowered = EPISTEMIC_CONSTITUTION.lower()
    for forbidden_domain_word in (
        "medical",
        "clinical",
        "patient",
        "legal",
        "attorney",
        "finance",
        "portfolio",
        "municipal",
        "supply chain",
        "kubernetes",
    ):
        assert forbidden_domain_word not in lowered


def test_exact_five_domain_agnostic_meta_skills() -> None:
    expected = {
        "quantitative_modeler",
        "constraint_verifier",
        "causal_risk_analyst",
        "rule_compliance_mapper",
        "tradeoff_architect",
    }
    assert set(META_SKILLS.keys()) == expected
    for name, text in META_SKILLS.items():
        assert len(text) >= 40, f"Meta-skill {name} description too short"
        lowered = text.lower()
        for forbidden_domain_word in ("doctor", "lawyer", "hospital", "stock market", "tax code"):
            assert forbidden_domain_word not in lowered


def test_standard_constants_and_strict_prose_exemption() -> None:
    assert STANDARD_CONSTANTS["days_per_year"] == 365.0
    assert STANDARD_CONSTANTS["z_95"] == 1.96
    assert math.isclose(STANDARD_CONSTANTS["pi"], math.pi)
    assert is_standard_constant_value(365.0)
    assert is_standard_constant_value(1.96)
    assert not is_standard_constant_value(34.7)

    # Unit-qualified universal constants pass prose exemption
    assert is_universal_unit_constant(365.0, "days", "365 days")
    assert is_universal_unit_constant(100.0, "%", "100%")
    assert is_universal_unit_constant(24.0, "hours", "24 hours")
    assert is_universal_unit_constant(1.96, "z", "z=1.96")

    # Arbitrary empirical measurements must NOT be falsely exempted
    assert not is_universal_unit_constant(24.0, "%", "24%")
    assert not is_universal_unit_constant(60.0, "ms", "60 ms")
    assert not is_universal_unit_constant(34.7, "%", "34.7%")
