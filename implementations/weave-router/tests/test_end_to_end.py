"""End-to-end tests: prompt + candidates -> endpoint (or ranking)."""

from weave_router import (
    CostGateConfig,
    HeuristicClassifier,
    Pin,
    Router,
)
from weave_router.cost_gate import AuthoritativeHold

ALL_ARMS = [
    "vendor-a/model-a1",
    "vendor-b/model-b1",
    "vendor-a/model-a2",
    "vendor-b/model-b2",
    "vendor-a/model-a3",
    "vendor-b/model-b3",
    "vendor-a/model-a4",
    "vendor-b/model-b4",
]


def _router(roster):
    return Router(roster, classifier=HeuristicClassifier(roster.class_order))


def test_short_prompt_cost_quality_tradeoff(roster):
    router = _router(roster)
    # Cheapest dial -> the budget arm in the low band.
    cheap, _, _ = router.route("What is 2 + 2?", ALL_ARMS, quality_bias=0.0)
    assert cheap.group == "low"
    assert cheap.endpoint == "vendor-a/model-a1"

    # Best-quality dial -> the higher-quality arm in the same low band.
    quality, _, _ = router.route("What is 2 + 2?", ALL_ARMS, quality_bias=1.0)
    assert quality.group == "low"
    assert quality.endpoint == "vendor-b/model-b1"


def test_neutral_dial_uses_fixed_order(roster):
    router = _router(roster)
    decision, _, _ = router.route("What is 2 + 2?", ALL_ARMS, quality_bias=None)
    assert decision.group == "low"
    assert decision.endpoint == "vendor-a/model-a1"


def test_complex_prompt_routes_to_higher_band(roster):
    router = _router(roster)
    decision, _, _ = router.route(
        "write me a distributed scheduler with retries and backpressure",
        ALL_ARMS,
        estimated_tokens=4096,
        has_tools=True,
        quality_bias=None,
    )
    assert decision.group == "maximum"


def test_candidates_are_respected(roster):
    router = _router(roster)
    # Only the maximum-band arm is eligible -> fall back past the lower bands.
    decision, _, _ = router.route(
        "What is 2 + 2?", ["vendor-a/model-a4"], quality_bias=None
    )
    assert decision.group == "maximum"
    assert decision.endpoint == "vendor-a/model-a4"
    assert decision.fallback_depth == 3


def test_ranking_output(roster):
    router = _router(roster)
    decision, _, _ = router.route("What is 2 + 2?", ALL_ARMS, quality_bias=0.0)
    ranking = decision.endpoint_rank
    assert ranking[0] == decision.endpoint == "vendor-a/model-a1"
    # all eight candidates appear exactly once, band order then arm order.
    assert sorted(ranking) == sorted(ALL_ARMS)
    assert len(ranking) == 8


def test_route_with_pin_returns_gate_and_tail(roster):
    router = _router(roster)
    pin = Pin(model="high-model", policy_group="high", consecutive_downgrade_votes=0)
    decision, verdict, tail = router.route("What is 2 + 2?", ALL_ARMS, quality_bias=None, pin=pin)
    assert decision.group == "low"
    # downgrade from high -> low with only 1 accumulated vote -> held by hysteresis.
    assert verdict is not None
    assert verdict.hold == AuthoritativeHold.HOLD_DOWNGRADE_HYSTERESIS
    assert tail is not None
    assert tail.computed is True
    assert tail.pin_policy_group == "high"


def test_forced_group_limits_selection(roster):
    router = _router(roster)
    decision, _, _ = router.route(
        "What is 2 + 2?", ALL_ARMS, forced_group="maximum", quality_bias=None
    )
    assert decision.group == "maximum"
    assert decision.endpoint == "vendor-a/model-a4"
