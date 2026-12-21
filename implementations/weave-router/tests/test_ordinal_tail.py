"""Tests for the ordinal tail-probability statistic."""

import math

from weave_router.ordinal_tail import (
    compute_ordinal_tail_shadow,
    normalize_ordinal_group,
    ordinal_mass_by_rank,
    sum_tail_above,
    sum_tail_up_to,
)


def test_normalize_ordinal_group_aliases():
    assert normalize_ordinal_group("fast") == "low"
    assert normalize_ordinal_group("explore") == "low"
    assert normalize_ordinal_group("balanced") == "medium"
    assert normalize_ordinal_group("high") == "high"
    assert normalize_ordinal_group("bogus") == ""


def test_ordinal_mass_by_rank():
    probs = {"low": 0.05, "medium": 0.25, "high": 0.45, "maximum": 0.25}
    assert ordinal_mass_by_rank(probs) == [0.05, 0.25, 0.45, 0.25]
    assert ordinal_mass_by_rank({}) is None
    assert ordinal_mass_by_rank({"low": 0.5, "high": 0.6}) is None  # sums > 1
    assert ordinal_mass_by_rank({"low": 0.5, "unknown": 0.5}) is None


def test_tail_sums():
    mass = [0.05, 0.25, 0.45, 0.25]
    assert sum_tail_above(mass, 1) == 0.70  # P(Y > medium)
    assert sum_tail_up_to(mass, 1) == 0.30  # P(Y <= medium)


def test_medium_pin_upper_tail():
    # Worked example from the upstream doc/tests: medium pin, dense mass above.
    shadow = compute_ordinal_tail_shadow(
        stay_pin_model="m",
        pin_policy_group="medium",
        fresh_policy_group="medium",
        classifier_predicted_label="medium",
        classifier_probabilities={"low": 0.05, "medium": 0.25, "high": 0.45, "maximum": 0.25},
    )
    assert shadow.computed is True
    assert math.isclose(shadow.upper_tail_prob, 0.70, abs_tol=1e-12)
    assert shadow.lower_tail_computed is False
    assert shadow.classifier_candidate_group_mismatch is False


def test_high_pin_lower_tail():
    # high pin, candidate band medium -> lower tail = P(Y <= medium).
    shadow = compute_ordinal_tail_shadow(
        stay_pin_model="m",
        pin_policy_group="high",
        fresh_policy_group="medium",
        classifier_predicted_label="low",
        classifier_probabilities={"low": 0.40, "medium": 0.35, "high": 0.20, "maximum": 0.05},
    )
    assert shadow.computed is True
    assert math.isclose(shadow.upper_tail_prob, 0.05, abs_tol=1e-12)
    assert shadow.lower_tail_computed is True
    assert math.isclose(shadow.candidate_lower_tail_prob, 0.75, abs_tol=1e-12)
    assert shadow.classifier_candidate_group_mismatch is True


def test_invalid_inputs_not_computed():
    assert compute_ordinal_tail_shadow("", "low", "low", "low", {"low": 1.0}).computed is False
    assert compute_ordinal_tail_shadow("m", "unknown", "low", "low", {"low": 1.0}).computed is False
    assert compute_ordinal_tail_shadow("m", "low", "low", "low", {}).computed is False