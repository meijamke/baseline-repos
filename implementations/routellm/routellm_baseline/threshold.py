"""Cost-threshold routing and the cost–quality (Pareto) curve.

RouteLLM's router turns every observation into one scalar ``strong_win_rate``,
then a *cost threshold* decides whether to pay for the strong model. The full
``calibrate_threshold.py`` loop turns that dial into the cost–quality frontier:

* pick a ``strong_model_pct`` (how many calls should reach the strong model);
* calibrate the threshold to the ``1 - pct`` quantile of the router's win rates
  over a calibration set;
* sweep thresholds ``0 → 1`` to trace cost (expected per-call cost) against
  quality (the achieved strong-model win rate), and keep the Pareto frontier.

The monetary cost axis excludes latency, per RouteLLM's documented cost口径.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .router import Router
from .types import Candidate, ModelPair, Observation


@dataclass
class CostQualityPoint:
    """One operating point on the cost–quality curve."""

    threshold: float
    strong_pct: float
    cost: float
    quality: float
    pareto: bool = False


@dataclass
class CostQualityCurve:
    """The swept cost–quality curve plus its Pareto frontier."""

    points: list[CostQualityPoint]
    frontier: list[CostQualityPoint]

    @property
    def quality_axis(self) -> list[float]:
        return [p.quality for p in self.points]

    @property
    def cost_axis(self) -> list[float]:
        return [p.cost for p in self.points]


def _quantile(values: list[float], q: float) -> float:
    """Linear-interpolation quantile (numpy ``method="linear"`` default)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if len(arr) == 0:
        raise ValueError("cannot compute a quantile of an empty sample")
    q = float(q)
    if q < 0.0 or q > 1.0:
        raise ValueError("quantile must be in [0, 1]")
    idx = q * (len(arr) - 1)
    lo = int(np.floor(idx))
    hi = int(np.ceil(idx))
    if lo == hi:
        return float(arr[lo])
    frac = idx - lo
    return float(arr[lo] * (1.0 - frac) + arr[hi] * frac)


def calibrate_threshold(win_rates: list[float], strong_model_pct: float) -> float:
    """The threshold that sends ``strong_model_pct`` of calls to the strong model.

    Mirrors ``calibrate_threshold.py``: ``threshold = quantile(win_rates, 1 - pct)``.
    A higher threshold routes fewer calls to the strong model (lower cost, lower
    quality); a lower threshold routes more (higher cost, higher quality).
    """
    if not 0.0 <= strong_model_pct <= 1.0:
        raise ValueError("strong_model_pct must be in [0, 1]")
    return _quantile(win_rates, 1.0 - strong_model_pct)


def threshold_route(
    router: Router,
    observation: Observation,
    pair: ModelPair,
    threshold: float,
) -> tuple[str, float]:
    """Return ``(selected_model, strong_win_rate)`` for one observation."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    p = float(router.strong_win_rate(observation))
    return (pair.strong if p >= threshold else pair.weak), p


def cost_quality_curve(
    router: Router,
    observations: list[Observation],
    pair: ModelPair,
    candidates: list[Candidate],
    *,
    n_thresholds: int = 21,
    win_rates: list[float] | None = None,
    labels: list[str] | None = None,
) -> CostQualityCurve:
    """Sweep the cost threshold and trace the cost–quality Pareto frontier.

    Args:
        router: A configured router.
        observations: The calibration set (each may be text or an embedding).
        pair: The strong/weak model pair to choose between.
        candidates: Candidate endpoints carrying the per-call costs. The strong
            and weak candidates are looked up from ``pair``.
        n_thresholds: Number of thresholds to sweep from ``0`` to ``1`` inclusive.
        win_rates: Optional pre-computed strong win rates (one per observation),
            so callers may re-use a single router pass across sweeps.
        labels: Optional ground-truth ``"strong"`` / ``"weak"`` winner per
            observation. When given, quality is the share of routed calls won by
            the *selected* model; otherwise quality is the mean strong win rate
            on the observations routed to the strong model.

    Returns:
        A :class:`CostQualityCurve` whose ``frontier`` holds the non-dominated
        (lowest cost for a given quality) operating points.
    """
    if win_rates is None:
        win_rates = [float(router.strong_win_rate(o)) for o in observations]
    if len(win_rates) != len(observations):
        raise ValueError("win_rates must match observations length")
    if labels is not None and len(labels) != len(observations):
        raise ValueError("labels must match observations length")

    by_name = {c.name: c for c in candidates}
    missing = [m for m in (pair.strong, pair.weak) if m not in by_name]
    if missing:
        raise ValueError(f"candidates missing model(s) {missing}")
    c_strong = by_name[pair.strong].cost
    c_weak = by_name[pair.weak].cost

    thresholds = np.linspace(0.0, 1.0, int(n_thresholds))
    points: list[CostQualityPoint] = []
    for t in thresholds:
        picked = [pair.strong if p >= t else pair.weak for p in win_rates]
        strong_pct = (
            float(sum(m == pair.strong for m in picked) / len(picked)) if picked else 0.0
        )
        cost = (
            float(np.mean([c_strong if m == pair.strong else c_weak for m in picked]))
            if picked
            else 0.0
        )
        if labels is not None:
            # Accuracy of the selected model against ground truth; a tie earns
            # half credit whichever side the router picked.
            correct = 0.0
            for m, g in zip(picked, labels):
                if g == "tie":
                    correct += 0.5
                elif (m == pair.strong and g == "strong") or (m == pair.weak and g == "weak"):
                    correct += 1.0
            quality = float(correct / len(picked)) if picked else 0.0
        else:
            strong_routed = [p for p, m in zip(win_rates, picked) if m == pair.strong]
            quality = float(np.mean(strong_routed)) if strong_routed else 0.0
        points.append(
            CostQualityPoint(
                threshold=float(t),
                strong_pct=strong_pct,
                cost=cost,
                quality=quality,
            )
        )

    # Keep the non-dominated points (lowest cost for a given quality).
    for p in points:
        p.pareto = not any(
            other.cost < p.cost and other.quality >= p.quality for other in points
        )

    frontier = [p for p in points if p.pareto]
    return CostQualityCurve(points=points, frontier=frontier)