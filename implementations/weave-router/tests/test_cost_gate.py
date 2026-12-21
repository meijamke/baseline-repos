"""Tests for the session cost gate (confidence threshold + downgrade hysteresis)."""

from weave_router.cost_gate import (
    AuthoritativeGuards,
    AuthoritativeHold,
    CostGateConfig,
    FreshDecision,
    Pin,
    decision_confidence,
    DEFAULT_DOWNGRADE_HYSTERESIS_TURNS,
    DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD,
    fresh_is_upgrade,
)


def test_defaults():
    assert DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD == 0.50
    assert DEFAULT_DOWNGRADE_HYSTERESIS_TURNS == 2
    cfg = CostGateConfig()
    assert cfg.upgrade_conf_threshold == 0.50
    assert cfg.downgrade_gate is True
    assert cfg.downgrade_hysteresis_turns == 2


def test_decision_confidence():
    assert decision_confidence(FreshDecision(model="m", chosen_score=0.45)) == (0.45, True)
    assert decision_confidence(FreshDecision(model="m", chosen_score=0.0)) == (0.0, False)


def test_same_model_always_serves():
    guards = AuthoritativeGuards()
    pin = Pin(model="m", policy_group="low")
    fresh = FreshDecision(model="m", policy_group="low", chosen_score=0.0)
    assert guards.judge(pin, True, fresh).hold == AuthoritativeHold.SERVE


def test_confident_upgrade_serves():
    guards = AuthoritativeGuards()
    pin = Pin(model="m", policy_group="low")
    fresh = FreshDecision(model="n", policy_group="maximum", chosen_score=0.9)
    verdict = guards.judge(pin, True, fresh)
    assert verdict.hold == AuthoritativeHold.SERVE
    assert verdict.downgrade is False


def test_unconfident_upgrade_held():
    guards = AuthoritativeGuards()
    pin = Pin(model="m", policy_group="low")
    fresh = FreshDecision(model="n", policy_group="maximum", chosen_score=0.4)
    verdict = guards.judge(pin, True, fresh)
    assert verdict.hold == AuthoritativeHold.HOLD_UPGRADE_CONFIDENCE_LOW


def test_downgrade_hysteresis_needs_votes():
    guards = AuthoritativeGuards()
    pin = Pin(model="high-model", policy_group="high", consecutive_downgrade_votes=0)
    fresh = FreshDecision(model="low-model", policy_group="low", chosen_score=0.9)
    verdict = guards.judge(pin, True, fresh)
    assert verdict.downgrade is True
    assert verdict.hold == AuthoritativeHold.HOLD_DOWNGRADE_HYSTERESIS
    assert verdict.downgrade_votes == 1


def test_downgrade_serves_after_enough_votes():
    guards = AuthoritativeGuards()
    pin = Pin(model="high-model", policy_group="high", consecutive_downgrade_votes=1)
    fresh = FreshDecision(model="low-model", policy_group="low", chosen_score=0.9)
    verdict = guards.judge(pin, True, fresh)
    assert verdict.downgrade is True
    assert verdict.hold == AuthoritativeHold.SERVE
    assert verdict.downgrade_votes == 2


def test_downgrade_low_confidence_held():
    guards = AuthoritativeGuards()
    pin = Pin(model="high-model", policy_group="high", consecutive_downgrade_votes=3)
    fresh = FreshDecision(model="low-model", policy_group="low", chosen_score=0.3)
    verdict = guards.judge(pin, True, fresh)
    assert verdict.hold == AuthoritativeHold.HOLD_DOWNGRADE_CONFIDENCE_LOW
    assert verdict.downgrade_votes == 3


def test_fresh_is_upgrade_by_band_rank():
    assert fresh_is_upgrade(Pin("m", "low"), FreshDecision("n", "high")) is True
    assert fresh_is_upgrade(Pin("m", "high"), FreshDecision("n", "low")) is False
    assert fresh_is_upgrade(Pin("m", "low"), FreshDecision("m", "low")) is False


def test_fresh_is_upgrade_by_cost():
    pin = Pin("m", "low", input_cost_usd_per_1m=1.0)
    fresh = FreshDecision("n", "low", input_cost_usd_per_1m=3.0)
    assert fresh_is_upgrade(pin, fresh) is True
    assert fresh_is_upgrade(pin, FreshDecision("n", "low", input_cost_usd_per_1m=0.5)) is False