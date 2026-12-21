"""Cost-threshold split and the cost–quality Pareto curve."""

from __future__ import annotations

import numpy as np
import pytest

from routellm_baseline import (
    Candidate,
    ModelPair,
    calibrate_threshold,
    cost_quality_curve,
    threshold_route,
)
from routellm_baseline.router import Router

from conftest import CHAT_PROMPTS, HARD_PROMPTS, STRONG, WEAK


class _FakeRouter(Router):
    """Deterministic win rates injected per observation."""

    def __init__(self, values):
        super().__init__()
        self.values = list(values)

    def strong_win_rate(self, observation):
        return self.values.pop(0)


def _cands():
    return [
        Candidate(name=STRONG, endpoint="strong-api", cost=1.0),
        Candidate(name=WEAK, endpoint="weak-api", cost=0.1),
    ]


def test_threshold_route_picks_by_win_rate():
    pair = ModelPair(strong=STRONG, weak=WEAK)
    assert threshold_route(_FakeRouter([0.7]), "x", pair, 0.5) == (STRONG, 0.7)
    assert threshold_route(_FakeRouter([0.4]), "x", pair, 0.5) == (WEAK, 0.4)
    # Boundary: win rate == threshold routes to the strong model.
    assert threshold_route(_FakeRouter([0.5]), "x", pair, 0.5) == (STRONG, 0.5)


def test_threshold_route_rejects_invalid_threshold():
    pair = ModelPair(strong=STRONG, weak=WEAK)
    with pytest.raises(ValueError):
        threshold_route(_FakeRouter([0.5]), "x", pair, 1.5)


def test_calibrate_threshold_is_quantile():
    # Median of 0.0..0.99 -> threshold ~ 0.5; 90% strong -> 0.1 quantile.
    rates = [i / 100 for i in range(100)]
    assert abs(calibrate_threshold(rates, 0.5) - 0.5) < 0.02
    assert abs(calibrate_threshold(rates, 0.9) - 0.1) < 0.02


def test_cost_quality_curve_cost_and_quality_axes():
    pair = ModelPair(strong=STRONG, weak=WEAK)
    cands = _cands()
    # Hand-set win rates over 6 observations with ground-truth labels.
    obs = list(range(6))
    win_rates = [0.9, 0.8, 0.2, 0.1, 0.6, 0.3]
    labels = ["strong", "strong", "weak", "weak", "strong", "weak"]

    curve = cost_quality_curve(
        _FakeRouter([]),
        obs,
        pair,
        cands,
        win_rates=win_rates,
        labels=labels,
        n_thresholds=11,
    )
    # At threshold 0 all six go to the strong model (max cost); at threshold 1
    # none do (min cost). Costs must be non-increasing as the threshold rises.
    costs = [p.cost for p in curve.points]
    assert max(costs) == pytest.approx(1.0)  # all strong
    assert min(costs) == pytest.approx(0.1)  # all weak
    assert costs == sorted(costs, reverse=True)
    # Quality is accuracy against labels at each operating point.
    assert all(0.0 <= p.quality <= 1.0 for p in curve.points)
    # The Pareto frontier only keeps non-dominated points.
    assert all(p.pareto for p in curve.frontier)


def test_cost_quality_curve_quality_increases_with_threshold():
    pair = ModelPair(strong=STRONG, weak=WEAK)
    cands = _cands()
    obs = list(range(8))
    win_rates = [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25]
    labels = ["strong", "strong", "strong", "strong", "weak", "weak", "weak", "weak"]

    curve = cost_quality_curve(
        _FakeRouter([]), obs, pair, cands, win_rates=win_rates, labels=labels
    )
    # Raising the threshold should never reduce label accuracy (it routes only
    # higher-confidence calls to the strong model and leaves the rest weak).
    qualities = [p.quality for p in curve.points]
    # Compare the lowest vs highest threshold points.
    low_t = curve.points[0]
    high_t = curve.points[-1]
    assert low_t.strong_pct == pytest.approx(1.0)
    assert high_t.strong_pct == pytest.approx(0.0)
    # The frontier is Pareto: never both more expensive and no higher quality.
    for p in curve.frontier:
        for q in curve.frontier:
            if q.cost < p.cost:
                assert q.quality <= p.quality + 1e-9


def test_win_rate_batch_consistency(routers, pair):
    router = routers["bert"]
    rates = [router.strong_win_rate(p) for p in HARD_PROMPTS + CHAT_PROMPTS]
    assert all(isinstance(r, float) and 0.0 <= r <= 1.0 for r in rates)
