"""Tests for the stage-router scoring core (port of stage.rs tests).

Each expected value below is the exact upstream test value from
``crates/libsy/src/algorithms/util/stage.rs`` (the ``scorer_ceilings`` test,
lines 1225-1275) and the documented "Reachable scores" table.
"""

import pytest

from switchyard.stage import (
    CodingAgentDimensions,
    DecisionSource,
    PickerMode,
    ScoreResult,
    StageRouter,
    StageSessionState,
    Tier,
    dimensions_from_signal,
    override_reason,
    pick_tier,
    score_signal,
)
from switchyard.tool_signals import HARD, ToolSignals


def sig(**kwargs):
    defaults = dict(severity=0.0, turn_depth=0)
    defaults.update(kwargs)
    return ToolSignals(**defaults)


# ─── score_signal: exact documented ceilings ──────────────────────────────────


def test_scorer_ceilings_match_the_documented_values():
    cases = [
        ("hard error alone", sig(severity=HARD, turn_depth=1), 0.4621),
        ("hard error plus stall", sig(severity=HARD, turn_depth=8), 0.7616),
        (
            "one write among three operations, no error",
            sig(recent_write_count=1, recent_read_count=2, turn_depth=1),
            -0.6911,
        ),
        ("full clean production", sig(recent_write_count=3, turn_depth=1), -0.8741),
    ]
    for name, signal, expected in cases:
        scored = score_signal(signal)
        assert scored.score == pytest.approx(expected, abs=0.0005), name
        assert scored.confidence == pytest.approx(abs(expected), abs=0.0005), name


def test_one_signal_scores_below_half():
    scored = score_signal(sig(severity=HARD, turn_depth=1))
    assert scored.score > 0.0
    assert scored.confidence < 0.5


# ─── pick_tier: overrides ──────────────────────────────────────────────────────


def test_critical_severity_overrides_to_capable():
    outcome = pick_tier(sig(severity=1.0), PickerMode.EfficientFirst, 0.5)
    assert outcome.resolved
    assert outcome.tier is Tier.Capable
    assert outcome.source is DecisionSource.Override


def test_compaction_overrides_to_capable():
    outcome = pick_tier(sig(compacted=True), PickerMode.EfficientFirst, 0.5)
    assert outcome.resolved
    assert outcome.tier is Tier.Capable
    assert outcome.source is DecisionSource.Override


def test_repeated_failure_overrides_to_capable():
    outcome = pick_tier(
        sig(severity=HARD, repeated_failure=True), PickerMode.EfficientFirst, 0.5
    )
    assert outcome.resolved
    assert outcome.tier is Tier.Capable
    assert outcome.source is DecisionSource.Override


def test_override_reasons_are_specific():
    assert override_reason(sig(repeated_failure=True)).value == "repeated_failure"
    assert override_reason(sig(severity=1.0)).value == "critical_error"
    assert override_reason(sig(compacted=True)).value == "compaction"
    assert override_reason(sig()) is None


# ─── pick_tier: band semantics ─────────────────────────────────────────────────


def test_pick_tier_treats_the_exact_threshold_score_as_ambiguous():
    signal = sig(severity=HARD, turn_depth=1)
    threshold = score_signal(signal).confidence
    outcome = pick_tier(signal, PickerMode.EfficientFirst, threshold)
    assert not outcome.resolved  # ConsultClassifier


def test_the_picker_mode_names_the_tier_an_undecided_turn_falls_back_to():
    assert PickerMode.CapableFirst.default_tier() is Tier.Capable
    assert PickerMode.EfficientFirst.default_tier() is Tier.Efficient


def test_quiet_signal_falls_open_to_default():
    outcome = pick_tier(sig(), PickerMode.EfficientFirst, 0.5)
    assert not outcome.resolved
    assert outcome.default_tier is Tier.Efficient


def test_clean_production_resolves_efficient_from_dimensions():
    outcome = pick_tier(
        sig(recent_write_count=3, turn_depth=1), PickerMode.EfficientFirst, 0.5
    )
    assert outcome.resolved
    assert outcome.tier is Tier.Efficient
    assert outcome.source is DecisionSource.Dimensions


# ─── dimensions ────────────────────────────────────────────────────────────────


def test_new_activity_suppresses_stall_dimensions_without_biasing_the_score():
    signal = sig(turn_depth=8, recent_new_count=1)
    dims = dimensions_from_signal(signal)
    assert dims.spinning == 0.0
    assert dims.exploring == 0.0
    assert score_signal(signal).score == 0.0


def test_old_new_activity_does_not_suppress_a_current_stall():
    signal = sig(turn_depth=8, new_count=1, recent_new_count=0)
    dims = dimensions_from_signal(signal)
    assert dims.spinning == 1.0
    assert dims.exploring == 0.0
    assert score_signal(signal).score > 0.0


# ─── StageRouter: hold behavior (stage.rs:739-846) ────────────────────────────


def test_signal_driven_escalation_arms_a_finite_hold():
    router = StageRouter(PickerMode.EfficientFirst, 0.5, hold_turns=2)
    state = StageSessionState()

    # A hard error + stall clears 0.5 and escalates to capable.
    d1 = router.decide(state, sig(severity=HARD, turn_depth=8))
    assert d1.tier is Tier.Capable
    assert d1.source is DecisionSource.Dimensions

    # The next two requests are held on capable without scoring.
    d2 = router.decide(state, sig())  # clean signal
    assert d2.tier is Tier.Capable
    assert d2.source is DecisionSource.CapableHold
    assert d2.confidence == 1.0

    d3 = router.decide(state, sig())
    assert d3.tier is Tier.Capable
    assert d3.source is DecisionSource.CapableHold

    # Hold exhausted: a clean signal falls back to efficient.
    d4 = router.decide(state, sig())
    assert d4.tier is Tier.Efficient


def test_hold_turns_zero_disables_finite_holds():
    router = StageRouter(PickerMode.EfficientFirst, 0.5, hold_turns=0)
    state = StageSessionState()
    router.decide(state, sig(severity=HARD, turn_depth=8))
    # No hold armed; the next clean turn drops back to efficient.
    assert router.decide(state, sig()).tier is Tier.Efficient


def test_capable_sticky_pins_after_switch():
    router = StageRouter(
        PickerMode.EfficientFirst, 0.5, hold_turns=2, capable_sticky=True
    )
    state = StageSessionState()
    router.decide(state, sig(severity=HARD, turn_depth=8))
    # Pinned: stays capable through any number of clean turns.
    for _ in range(5):
        assert router.decide(state, sig()).tier is Tier.Capable


def test_first_turn_is_not_a_switch_and_does_not_arm_a_hold():
    router = StageRouter(PickerMode.EfficientFirst, 0.5, hold_turns=2)
    state = StageSessionState()
    # First turn with no history falls open to efficient; no hold armed.
    d1 = router.decide(state, None)
    assert d1.tier is Tier.Efficient
    assert d1.source is DecisionSource.FallOpen
    # Next clean turn is still efficient (no hold to ride).
    assert router.decide(state, sig()).tier is Tier.Efficient


def test_capable_first_defaults_to_capable_and_offloads_on_clean_production():
    router = StageRouter(PickerMode.CapableFirst, 0.5)
    state = StageSessionState()
    # No history -> capable (quality-first default).
    assert router.decide(state, None).tier is Tier.Capable
    # Clean production (score -0.8741 < -0.5) offloads to efficient.
    d = router.decide(state, sig(recent_write_count=3, turn_depth=1))
    assert d.tier is Tier.Efficient
    assert d.source is DecisionSource.Dimensions
