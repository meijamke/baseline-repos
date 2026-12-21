"""Tests for the cost-quality scoring core (selection.Scores / EffectiveAlpha)."""

import math

from weave_router.selection import arm_scores, effective_alpha, preference_order


def test_effective_alpha_low_band(roster):
    # low band: alpha=0.5, alpha_min=0.3, alpha_max=0.7, neutral=0.70
    assert effective_alpha(roster, "low", 0.0) == 0.3
    assert math.isclose(effective_alpha(roster, "low", 0.35), 0.4, abs_tol=1e-9)
    assert effective_alpha(roster, "low", 0.70) == 0.5
    assert effective_alpha(roster, "low", 1.0) == 0.7
    # clamping to [0, 1]
    assert effective_alpha(roster, "low", -5.0) == 0.3
    assert effective_alpha(roster, "low", 99.0) == 0.7


def test_arm_scores_neutral_returns_static(roster):
    cluster = roster.clusters["low"]
    # neutral -> the precomputed static arm_scores map is returned verbatim.
    assert arm_scores(roster, "low", cluster, None) == cluster.arm_scores
    assert arm_scores(roster, "low", cluster, 0.70) == cluster.arm_scores


def test_arm_scores_quality_vs_cost_tradeoff(roster):
    cluster = roster.clusters["low"]
    # alpha=0.3 (cheapest dial): budget arm wins.
    cheap = arm_scores(roster, "low", cluster, 0.0)
    assert math.isclose(cheap["vendor-a/model-a1"], 0.3 * 32 - 0.7 * 8, abs_tol=1e-9)
    assert math.isclose(cheap["vendor-b/model-b1"], 0.3 * 45 - 0.7 * 24, abs_tol=1e-9)
    assert cheap["vendor-a/model-a1"] > cheap["vendor-b/model-b1"]

    # alpha=0.7 (best-quality dial): quality arm wins.
    quality = arm_scores(roster, "low", cluster, 1.0)
    assert math.isclose(quality["vendor-a/model-a1"], 0.7 * 32 - 0.3 * 8, abs_tol=1e-9)
    assert quality["vendor-b/model-b1"] > quality["vendor-a/model-a1"]


def test_preference_order_neutral_is_fixed_order(roster):
    cluster = roster.clusters["low"]
    scores = arm_scores(roster, "low", cluster, None)
    # neutral + no preferred models -> the generated fixed order is untouched.
    assert preference_order(roster, cluster, "", cluster.arms, None, False, scores) == cluster.arms


def test_preference_order_sorts_by_score_when_biased(roster):
    cluster = roster.clusters["low"]
    scores = arm_scores(roster, "low", cluster, 1.0)
    order = preference_order(roster, cluster, "", cluster.arms, 1.0, False, scores)
    # at full quality dial the higher-scoring quality arm leads.
    assert order[0] == "vendor-b/model-b1"
    assert order[1] == "vendor-a/model-a1"
