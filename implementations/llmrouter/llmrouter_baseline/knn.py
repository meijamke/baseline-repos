"""K-Nearest-Neighbours router — the "router" (single-hop) paradigm.

Faithful port of upstream ``KNNRouter`` (``llmrouter/models/knnrouter/
router.py``): from routing training data it keeps, for each query, the
best-performing candidate model and fits a KNN classifier over query
embeddings; a new query is embedded and routed to the most similar training
query's winning model.

Upstream delegates to ``sklearn.neighbors.KNeighborsClassifier``
(``hparam`` from ``configs/model_config_train/knnrouter.yaml``: ``n_neighbors=5``,
``weights="uniform"``). This module provides a pure-numpy KNN classifier with
the same decision rule (``k`` neighbours, ``uniform``/``distance`` weighting,
``cosine``/``minkowski`` metric) as an offline fallback, and additionally
returns a ranked candidate list (the required "选中的 endpoint（或排序）" output).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .decisions import RouteChoice
from .endpoints import EndpointChain


class KNNRouter:
    """Pure-numpy K-nearest-neighbours endpoint router."""

    def __init__(
        self,
        chain: EndpointChain,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "cosine",
        p: int = 2,
    ):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if metric not in ("cosine", "minkowski"):
            raise ValueError("metric must be 'cosine' or 'minkowski'")
        self.chain = chain
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.metric = metric
        self.p = int(p)

        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None  # class indices, dtype int
        self.classes: List[str] = []  # sorted unique endpoint names

    # -- distance --------------------------------------------------------
    def _distances(self, x: np.ndarray) -> np.ndarray:
        """Distance from one query vector to every training vector."""
        X = self._X
        assert X is not None
        if self.metric == "cosine":
            x_n = x / (np.linalg.norm(x) + 1e-12)
            X_n = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
            sim = X_n @ x_n
            return 1.0 - np.clip(sim, -1.0, 1.0)
        # minkowski with power p
        diff = X - x
        return np.power(np.sum(np.abs(diff) ** self.p, axis=1), 1.0 / self.p)

    def _neighbor_weights(self, dists: np.ndarray) -> np.ndarray:
        if self.weights == "uniform":
            return np.ones(dists.shape[0])
        # distance weighting: zero distances receive a dominant weight
        w = np.where(dists <= 1e-12, 1e12, 1.0 / np.maximum(dists, 1e-12))
        return w

    # -- fit / predict ---------------------------------------------------
    def fit(self, X: np.ndarray, y: Sequence[str]) -> "KNNRouter":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        y = [str(v) for v in y]
        if X.shape[0] != len(y):
            raise ValueError("X and y must have the same number of rows")
        if len(y) == 0:
            raise ValueError("cannot fit an empty dataset")
        self._X = X
        # Classes in sorted order (matching sklearn's classes_ ordering, which
        # also makes argmax tie-breaking deterministic).
        self.classes = sorted(set(y))
        index = {c: i for i, c in enumerate(self.classes)}
        unknown = [c for c in y if c not in self.chain.names]
        if unknown:
            raise ValueError(
                f"labels contain endpoints not in the chain: {sorted(set(unknown))}"
            )
        self._y = np.asarray([index[c] for c in y], dtype=int)
        if self.n_neighbors > X.shape[0]:
            self.n_neighbors = X.shape[0]
        return self

    def _vote(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dists = self._distances(x)
        order = np.argsort(dists, kind="stable")[: self.n_neighbors]
        w = self._neighbor_weights(dists[order])
        votes = np.zeros(len(self.classes))
        for cls, weight in zip(self._y[order], w):
            votes[cls] += weight
        return votes, dists[order]

    def predict_one(self, x: np.ndarray) -> RouteChoice:
        if self._X is None:
            raise RuntimeError("router is not fitted")
        votes, _ = self._vote(np.asarray(x, dtype=np.float64))
        total = votes.sum()
        scores = {c: (votes[i] / total if total else 0.0) for i, c in enumerate(self.classes)}
        best = int(np.argmax(votes)) if total else 0
        return RouteChoice(endpoint=self.classes[best], scores=scores)

    def predict(self, X: np.ndarray) -> List[RouteChoice]:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return [self.predict_one(row) for row in X]

    def rank(self, x: np.ndarray) -> List[Tuple[str, float]]:
        """Ranked candidate endpoints (best first) for a single query."""
        return self.predict_one(x).ranking

    def route_single(self, x: np.ndarray) -> str:
        """Return only the selected endpoint name."""
        return self.predict_one(x).endpoint

    # -- persistence -----------------------------------------------------
    def save(self, path: str) -> None:
        if self._X is None:
            raise RuntimeError("cannot save an unfitted router")
        np.savez(
            path,
            X=self._X,
            y=self._y,
            classes=np.asarray(self.classes, dtype=object),
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
            p=self.p,
        )

    @classmethod
    def load(cls, path: str, chain: EndpointChain) -> "KNNRouter":
        data = np.load(path, allow_pickle=True)
        router = cls(
            chain=chain,
            n_neighbors=int(data["n_neighbors"]),
            weights=str(data["weights"]),
            metric=str(data["metric"]),
            p=int(data["p"]),
        )
        router.classes = [str(c) for c in data["classes"]]
        router._X = np.asarray(data["X"], dtype=np.float64)
        router._y = np.asarray(data["y"], dtype=int)
        return router