"""Tests for band ranking, ranked fallback and the deterministic selector."""

import json

import pytest

from weave_router import selection, selector
from weave_router.roster import parse


def test_classifier_groups_orders_by_probability():
    order = ["low", "medium", "high", "maximum"]
    probs = {"low": 0.10, "medium": 0.20, "high": 0.30, "maximum": 0.40}
    assert selection.classifier_groups(order, probs) == ["maximum", "high", "medium", "low"]


def test_classifier_groups_ties_keep_class_order():
    order = ["low", "medium", "high", "maximum"]
    probs = {"low": 0.25, "medium": 0.25, "high": 0.25, "maximum": 0.25}
    assert selection.classifier_groups(order, probs) == order


def test_classifier_groups_rejects_bad_input():
    with pytest.raises(ValueError):
        selection.classifier_groups([], {})
    with pytest.raises(ValueError):
        selection.classifier_groups(["low", "high"], {"low": 0.5, "high": 0.6})  # sums > 1
    with pytest.raises(ValueError):
        selection.classifier_groups(["low"], {"low": float("nan")})


def test_select_groups_picks_first_eligible_band(roster):
    candidates = {"vendor-a/model-a1", "vendor-a/model-a3"}
    groups = ["low", "high"]
    pick, scores, orders = selection.select_groups(roster, groups, "", candidates, None)
    assert pick is not None
    assert pick.group == "low"
    assert pick.arm == "vendor-a/model-a1"
    assert pick.fallback_depth == 0


def test_select_groups_skips_ineligible_bands(roster):
    # low band has no eligible arm -> fall back to high band.
    candidates = {"vendor-a/model-a3"}
    groups = ["low", "high"]
    pick, _, _ = selection.select_groups(roster, groups, "", candidates, None)
    assert pick is not None
    assert pick.group == "high"
    assert pick.fallback_depth == 1


def test_select_groups_no_eligible_arm(roster):
    candidates = {"vendor-a/unknown-model"}
    groups = ["low", "high"]
    pick, _, _ = selection.select_groups(roster, groups, "", candidates, None)
    assert pick is None


def test_select_groups_minimum_group_floor(roster):
    candidates = {"vendor-a/model-a1", "vendor-a/model-a3"}
    groups = ["low", "medium", "high", "maximum"]
    # floor = high: low/medium are below the floor and are dropped.
    pick, _, _ = selection.select_groups(
        roster, groups, "", candidates, None, minimum_group="high"
    )
    assert pick is not None
    assert pick.group == "high"


def _harness_roster() -> "parse":
    """A minimal 1-band roster with harness-specific pins and vendor priority."""
    return parse(
        json.dumps(
            {
                "schema_version": "hmm_router_cluster_roster_v7",
                "class_order": ["low"],
                "ranking": {
                    "alpha": {"low": 0.5},
                    "alpha_min": {"low": 0.3},
                    "alpha_max": {"low": 0.7},
                    "quality_bias_neutral": 0.70,
                    "wii_score_version": "v",
                    "wii_normalization_sha256": "0" * 64,
                    "wpi_score_version": "v",
                    "wpi_normalization_sha256": "0" * 64,
                },
                "clusters": {
                    "low": {
                        "complexity_label": "low",
                        "arms": ["vendor-a/model-a1", "vendor-b/model-b1"],
                        "arms_by_harness": {"codex": ["vendor-a/model-a1", "vendor-b/model-b1"]},
                        "cost_ref_usd": 0.02,
                        "latency_ref_ms": 8000,
                        "arm_scores": {
                            "vendor-a/model-a1": 12.0,
                            "vendor-b/model-b1": 10.5,
                        },
                        "arm_indices": {
                            "vendor-a/model-a1": {"wii_v1": 32.0, "wpi_v1": 8.0},
                            "vendor-b/model-b1": {"wii_v1": 45.0, "wpi_v1": 24.0},
                        },
                        "manual_pins_by_harness": {"codex": ["vendor-b/model-b1"]},
                        "preferred_vendors_by_harness": {"codex": ["vendor-a"]},
                    }
                },
            }
        )
    )


def test_manual_pin_beats_vendor_priority():
    roster = _harness_roster()
    # A non-neutral dial activates the dynamic reorder, where a manual pin of
    # vendor-b out-ranks the preferred vendor-a and the score.
    candidates = {"vendor-a/model-a1", "vendor-b/model-b1"}
    pick, scores, _ = selection.select_groups(roster, ["low"], "codex", candidates, 0.0)
    assert pick is not None
    assert pick.arm == "vendor-b/model-b1"
    assert pick.harness_order is True


def test_neutral_dial_uses_fixed_order_not_pins():
    roster = _harness_roster()
    # At the neutral/unset dial the generated fixed order is used byte-for-byte,
    # so the manual pin does NOT apply (upstream behavior).
    candidates = {"vendor-a/model-a1", "vendor-b/model-b1"}
    pick, scores, _ = selection.select_groups(roster, ["low"], "codex", candidates, None)
    assert pick is not None
    assert pick.arm == "vendor-a/model-a1"


def test_preferred_vendor_beats_score():
    roster = _harness_roster()
    # quality dial 0 (cheapest): a1 scores higher, but vendor-b is pinned so it
    # still leads; drop the pin by using the default harness "" to observe the
    # preferred-vendor rule in isolation on a fresh roster without a pin.
    no_pin = parse(
        json.dumps(
            {
                "schema_version": "hmm_router_cluster_roster_v7",
                "class_order": ["low"],
                "ranking": {
                    "alpha": {"low": 0.5},
                    "alpha_min": {"low": 0.3},
                    "alpha_max": {"low": 0.7},
                    "quality_bias_neutral": 0.70,
                    "wii_score_version": "v",
                    "wii_normalization_sha256": "0" * 64,
                    "wpi_score_version": "v",
                    "wpi_normalization_sha256": "0" * 64,
                },
                "clusters": {
                    "low": {
                        "complexity_label": "low",
                        "arms": ["vendor-a/model-a1", "vendor-b/model-b1"],
                        "cost_ref_usd": 0.02,
                        "latency_ref_ms": 8000,
                        "arm_scores": {
                            "vendor-a/model-a1": 12.0,
                            "vendor-b/model-b1": 10.5,
                        },
                        "arm_indices": {
                            "vendor-a/model-a1": {"wii_v1": 32.0, "wpi_v1": 8.0},
                            "vendor-b/model-b1": {"wii_v1": 45.0, "wpi_v1": 24.0},
                        },
                        "preferred_vendors_by_harness": {"codex": ["vendor-b"]},
                    }
                },
            }
        )
    )
    candidates = {"vendor-a/model-a1", "vendor-b/model-b1"}
    # quality dial 0: a1 scores 4.0 > b1 -3.3, but vendor-b is preferred on
    # harness codex, so b1 leads despite the lower score.
    pick, _, _ = selection.select_groups(no_pin, ["low"], "codex", candidates, 0.0)
    assert pick is not None
    assert pick.arm == "vendor-b/model-b1"


def test_selector_end_to_end(roster):
    sel = selector.Selector(roster)
    pick = sel.select(
        selector.SelectionInput(
            class_order=["low", "medium", "high", "maximum"],
            class_probabilities={"low": 0.6, "medium": 0.3, "high": 0.08, "maximum": 0.02},
            candidate_roster_ids=["vendor-a/model-a1", "vendor-b/model-b1", "vendor-b/model-b3"],
            harness="",
        )
    )
    assert pick.group == "low"
    assert pick.arm == "vendor-a/model-a1"
    assert pick.ranked_fallback[0].group == "low"
    assert pick.ranked_fallback[0].eligible_arms == ["vendor-a/model-a1", "vendor-b/model-b1"]


def test_selector_no_eligible_arm_raises(roster):
    sel = selector.Selector(roster)
    with pytest.raises(selection.NoEligibleArm):
        sel.select(
            selector.SelectionInput(
                class_order=["low"],
                class_probabilities={"low": 1.0},
                candidate_roster_ids=["vendor-a/absent"],
            )
        )
