"""The semantic router: score routes by similarity, then threshold and choose."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .choices import MatchedUtterance, RouteChoice
from .encoder import Encoder
from .route import Route

Aggregation = Callable[[np.ndarray], float]

_AGGREGATIONS: dict[str, Aggregation] = {
    "mean": lambda v: float(np.mean(v)),
    "sum": lambda v: float(np.sum(v)),
    "max": lambda v: float(np.max(v)),
}


class SemanticRouter:
    """Routes a query to one candidate endpoint by embedding similarity.

    For a query, the router encodes it and each route's example utterances into
    the same vector space, scores every route with the cosine similarity of the
    query against the route's ``top_k`` most similar utterances (aggregated with
    ``aggregation``), then keeps the routes whose score reaches their threshold,
    ranked best first.

    Threshold precedence (highest first):

    1. the per-call ``threshold`` argument,
    2. the route's explicit ``Route.threshold``,
    3. the dynamic threshold (only when ``dynamic_threshold=True``) or the global
       ``score_threshold``.

    Dynamic thresholds are derived per route from its own utterances, so the two
    supported decision paths are:

    * **fixed** — ``dynamic_threshold=False`` (default): every route without an
      explicit threshold is held to ``score_threshold``;
    * **dynamic** — ``dynamic_threshold=True``: such a route instead gets
      ``mean(pairwise cosine) - dynamic_margin * std(pairwise cosine)`` over its
      own example utterances, clamped to ``[0, 0.999]``. Tightly-clustered routes
      (high mean, low spread) get a higher bar than broad ones. A route with a
      single utterance cannot estimate self-similarity and falls back to
      ``score_threshold``.
    """

    def __init__(
        self,
        routes: Sequence[Route],
        encoder: Encoder,
        *,
        top_k: int = 5,
        aggregation: str = "mean",
        score_threshold: float = 0.5,
        dynamic_threshold: bool = False,
        dynamic_margin: float = 1.0,
    ) -> None:
        if aggregation not in _AGGREGATIONS:
            raise ValueError(
                f"aggregation must be one of {sorted(_AGGREGATIONS)}, got {aggregation!r}"
            )
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        self.routes = list(routes)
        self.encoder = encoder
        self.top_k = int(top_k)
        self.aggregation = aggregation
        self.score_threshold = float(score_threshold)
        self.dynamic_threshold = bool(dynamic_threshold)
        self.dynamic_margin = float(dynamic_margin)
        self._aggregate = _AGGREGATIONS[aggregation]

        self._by_name: dict[str, Route] = {}
        for route in self.routes:
            if route.name in self._by_name:
                raise ValueError(f"duplicate route name: {route.name!r}")
            self._by_name[route.name] = route

        # Embed utterances once up front; the index is the route set's examples.
        self._embeddings: dict[str, np.ndarray | None] = {}
        texts = [u for route in self.routes for u in route.utterances]
        if texts:
            encoded = np.asarray(self.encoder.encode(texts), dtype=np.float64)
            pos = 0
            for route in self.routes:
                n = len(route.utterances)
                self._embeddings[route.name] = encoded[pos : pos + n]
                pos += n
        else:
            for route in self.routes:
                self._embeddings[route.name] = None

    # -- scoring ---------------------------------------------------------

    def _query_vector(self, query: str) -> np.ndarray:
        return np.asarray(self.encoder.encode([query]), dtype=np.float64)[0]

    def _cosine(self, query_vec: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        denom = np.linalg.norm(query_vec) * np.linalg.norm(vectors, axis=1)
        denom = np.where(denom == 0.0, 1e-12, denom)
        return vectors @ query_vec / denom

    def _route_score(self, route: Route, query_vec: np.ndarray) -> float:
        embeddings = self._embeddings[route.name]
        if embeddings is None or len(embeddings) == 0:
            return 0.0
        sims = self._cosine(query_vec, embeddings)
        k = min(self.top_k, len(sims))
        top = np.sort(sims)[-k:]
        return self._aggregate(top)

    def scores(self, query: str) -> dict[str, float]:
        """Raw score for every route (higher = more likely), keyed by route name."""
        query_vec = self._query_vector(query)
        return {route.name: self._route_score(route, query_vec) for route in self.routes}

    # -- thresholds ------------------------------------------------------

    def _pairwise_cosine(self, embeddings: np.ndarray) -> np.ndarray:
        matrix = embeddings @ embeddings.T
        iu = np.triu_indices(len(embeddings), k=1)
        return matrix[iu]

    def dynamic_threshold_of(self, route: Route) -> float:
        """The auto-computed threshold for ``route`` (falls back to the global one)."""
        embeddings = self._embeddings[route.name]
        if embeddings is None or len(embeddings) < 2:
            return self.score_threshold
        pairwise = self._pairwise_cosine(embeddings)
        mu = float(np.mean(pairwise))
        sigma = float(np.std(pairwise))
        return float(np.clip(mu - self.dynamic_margin * sigma, 0.0, 0.999))

    def _bar(self, route: Route, threshold: float | None) -> float | None:
        if threshold is not None:
            return float(threshold)
        if route.threshold is not None:
            return float(route.threshold)
        if self.dynamic_threshold:
            return self.dynamic_threshold_of(route)
        return self.score_threshold

    # -- choosing --------------------------------------------------------

    def _matched(
        self, route: Route, query_vec: np.ndarray, top_k: int
    ) -> list[MatchedUtterance]:
        embeddings = self._embeddings[route.name]
        if embeddings is None or len(embeddings) == 0:
            return []
        sims = self._cosine(query_vec, embeddings)
        k = min(top_k, len(sims))
        order = np.argsort(-sims)[:k]
        return [
            MatchedUtterance(
                text=route.utterances[int(i)], score=float(sims[i]), route=route.name
            )
            for i in order
        ]

    def route(
        self,
        query: str,
        limit: int | None = 1,
        threshold: float | None = None,
        return_utterances: bool = False,
    ) -> RouteChoice | list[RouteChoice] | None:
        """Route ``query`` to the endpoint(s) that clear their threshold.

        Args:
            query: The observation / utterance to route.
            limit: ``1`` returns a single :class:`RouteChoice` (or ``None`` when
                nothing matches); ``None`` returns every matching route; an int
                ``> 1`` returns up to that many, best first.
            threshold: A one-off threshold overriding every route's and the
                router's for this call only.
            return_utterances: Also fill each choice's ``matched`` list with the
                top-k stored utterances that pulled the route.

        Returns:
            A single choice (``limit=1``) or a ranked list (otherwise).
        """
        query_vec = self._query_vector(query)
        scoring = {
            route.name: self._route_score(route, query_vec) for route in self.routes
        }
        ranked = sorted(scoring.items(), key=lambda kv: kv[1], reverse=True)

        picked: list[RouteChoice] = []
        for name, score in ranked:
            route = self._by_name[name]
            bar = self._bar(route, threshold)
            if bar is None or score >= bar:
                picked.append(
                    RouteChoice(
                        name=route.name,
                        endpoint=route.target,
                        score=score,
                        threshold=bar,
                        matched=(
                            self._matched(route, query_vec, self.top_k)
                            if return_utterances
                            else []
                        ),
                    )
                )

        if limit == 1:
            return picked[0] if picked else None
        if limit is None:
            return picked
        return picked[:limit]

    def rank(self, query: str) -> list[tuple[str, float]]:
        """Full ranking of all routes by score, best first (no threshold cut)."""
        scoring = self.scores(query)
        return sorted(scoring.items(), key=lambda kv: kv[1], reverse=True)