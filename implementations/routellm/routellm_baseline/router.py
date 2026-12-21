"""The shared router contract and the cost-threshold routing entry point.

Every RouteLLM router implements one method — :meth:`Router.strong_win_rate` —
which returns ``p ∈ [0, 1]``: the estimated win probability of the strong model
over the weak model on a single observation. Given that scalar, the cost
threshold does the actual selection:

* ``p >= threshold`` → route to the **strong** model (higher cost, higher quality);
* ``p <  threshold`` → route to the **weak** model (lower cost, lower quality).

This mirrors the upstream ``routellm/routers/routers.py`` ``Router.route``
(``calculate_strong_win_rate(prompt) >= threshold`` → strong else weak) and the
``Controller`` threshold validation in ``routellm/controller.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from .encoding import HashingEmbedder
from .types import Candidate, ModelPair, Observation, RoutingDecision


def _as_embedding(observation: Observation, embedder: HashingEmbedder) -> np.ndarray:
    if isinstance(observation, str):
        return embedder.encode_one(observation)
    arr = np.asarray(observation, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("observation embedding must be a 1-D vector")
    return arr


class Router(ABC):
    """Base class for all RouteLLM routers.

    Subclasses only implement :meth:`strong_win_rate`. Text observations are
    encoded with the offline :class:`~routellm_baseline.encoding.HashingEmbedder`
    unless the caller passes a pre-computed embedding vector.
    """

    def __init__(self, embedder: HashingEmbedder | None = None) -> None:
        self.embedder = embedder if embedder is not None else HashingEmbedder()

    def _embed(self, observation: Observation) -> np.ndarray:
        return _as_embedding(observation, self.embedder)

    @abstractmethod
    def strong_win_rate(self, observation: Observation) -> float:
        """Return ``p ∈ [0, 1]``: strong model's win probability on ``observation``."""

    def route_pair(
        self, observation: Observation, pair: ModelPair, threshold: float
    ) -> str:
        """Select ``pair.strong`` or ``pair.weak`` by the cost threshold.

        Args:
            observation: The prompt/query (text) or its pre-computed embedding.
            pair: The strong/weak model pair to choose between.
            threshold: Cost threshold in ``[0, 1]``. ``>= threshold`` routes to the
                strong model, otherwise to the weak model.

        Returns:
            The selected model name (``pair.strong`` or ``pair.weak``).
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
        p = self.strong_win_rate(observation)
        return pair.strong if p >= threshold else pair.weak


def route(
    router: Router,
    observation: Observation,
    candidates: Sequence[Candidate],
    strong: str,
    weak: str,
    threshold: float,
    *,
    model_pair: ModelPair | None = None,
) -> RoutingDecision:
    """Route one observation over candidate endpoints by strong/weak win rate.

    Args:
        router: A configured router (any ``Router`` subclass).
        observation: The prompt/query (text) or its pre-computed embedding.
        candidates: The candidate endpoint list (each with a name and cost).
        strong: The strong candidate's model name.
        weak: The weak candidate's model name.
        threshold: Cost threshold in ``[0, 1]``.
        model_pair: Optional explicit :class:`ModelPair` (defaults to strong/weak).

    Returns:
        A :class:`RoutingDecision` whose ``selected``/``endpoint`` are the chosen
        candidate and whose ``ranking`` is ``[(strong, p), (weak, 1 - p)]``.
    """
    pair = model_pair if model_pair is not None else ModelPair(strong=strong, weak=weak)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")

    by_name = {c.name: c for c in candidates}
    missing = [m for m in (pair.strong, pair.weak) if m not in by_name]
    if missing:
        raise ValueError(
            f"candidates missing model(s) {missing}; candidates are {sorted(by_name)}"
        )

    p = float(router.strong_win_rate(observation))
    chosen = pair.strong if p >= threshold else pair.weak
    candidate = by_name[chosen]
    return RoutingDecision(
        selected=chosen,
        endpoint=candidate.target,
        strong_win_rate=p,
        threshold=float(threshold),
        model=chosen,
        routing="strong" if chosen == pair.strong else "weak",
        ranking=[(pair.strong, p), (pair.weak, 1.0 - p)],
    )
