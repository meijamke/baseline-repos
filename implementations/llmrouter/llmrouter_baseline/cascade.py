"""Cascade router — the "cascade" (escalation) paradigm.

Faithful port of upstream ``HybridLLMRouter``
(``llmrouter/models/hybrid_llm/router.py``, the "Hybrid LLM (Ding et al., 2024)"
strategy), generalised from the binary small-vs-large cascade to an N-tier
capability chain:

* The chain is ordered by model size (cheapest/weakest first, strongest last) —
  the same key upstream uses in ``_resolve_small_large``.
* For every tier except the strongest fallback, a regressor learns
  ``P(this tier suffices)`` from the hybrid label modes
  ``deterministic`` / ``probabilistic`` / ``transformed``, exactly as upstream
  builds them from quality gaps against the reference (best) quality.
* At inference the router walks the chain cheapest-first and selects the first
  tier whose score meets ``router_threshold``; otherwise it escalates, always
  ending at the strongest tier.

For the binary case (chain length 2) the label ``1[q(small) >= q(large)]`` and
the "route small if score >= threshold else large" rule reduce exactly to
upstream ``HybridLLMRouter``.
"""

from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cost import estimate_cost
from .decisions import CascadeDecision
from .endpoints import EndpointChain
from .mlp import NumpyMLPRegressor

_SUPPORTED_MODES = ("deterministic", "probabilistic", "transformed")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # numerically stable sigmoid
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _transformed_labels(gaps: np.ndarray) -> Tuple[np.ndarray, float]:
    """Faithful port of ``HybridLLMRouter._compute_transformed_labels``.

    Searches ``t`` on a 50-point grid in ``[0, max|gap|]``, scoring each
    candidate label vector by the balance ``2*p*(1-p)``, and returns the label
    vector ``1[gap >= -t*]`` together with the winning ``t*``.
    """
    if gaps.size == 0:
        raise ValueError("gaps array is empty")
    t_values = np.linspace(0.0, float(np.max(np.abs(gaps))) + 1e-8, 50)
    best_t = 0.0
    best_score = -1.0
    for t in t_values:
        y_t = (gaps >= -t).astype(float)
        p = float(y_t.mean())
        score = 2.0 * p * (1.0 - p)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return (gaps >= -best_t).astype(float), best_t


Regressor = Callable[[], object]


class CascadeRouter:
    """Hybrid-LLM cascade router over an ordered endpoint chain."""

    def __init__(
        self,
        chain: EndpointChain,
        mode: str = "probabilistic",
        tau: float = 0.1,
        threshold: float = 0.5,
        hidden_layer_sizes: Sequence[int] = (32, 16),
        max_iter: int = 2000,
        random_state: int = 0,
        regressor_factory: Optional[Regressor] = None,
    ):
        if mode not in _SUPPORTED_MODES:
            raise ValueError(f"mode must be one of {_SUPPORTED_MODES}, got {mode!r}")
        if len(chain) < 2:
            raise ValueError("cascade requires at least two endpoints in the chain")
        self.chain = chain
        self.mode = mode
        self.tau = float(tau)
        self.threshold = float(threshold)
        self.hidden_layer_sizes = tuple(int(h) for h in hidden_layer_sizes)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self._regressor_factory = regressor_factory
        self._regressors: Dict[int, object] = {}
        self._t_star: Dict[int, float] = {}

    # -- construction helpers -------------------------------------------
    def _make_regressor(self) -> object:
        if self._regressor_factory is not None:
            return self._regressor_factory()
        return NumpyMLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

    def _labels(self, quality: np.ndarray) -> Dict[int, np.ndarray]:
        """Build per-tier "suffices" labels from the observed quality matrix.

        ``quality`` has shape ``(n_queries, n_tiers)``. For tier ``i < n_tiers-1``
        the gap is ``quality[:, i] - ref`` where ``ref = quality.max(axis=1)``,
        matching upstream's ``q(S) - q(L)`` with the strongest tier as reference.
        """
        quality = np.asarray(quality, dtype=np.float64)
        if quality.ndim != 2 or quality.shape[1] != len(self.chain):
            raise ValueError(
                "quality must have shape (n_queries, n_tiers=%d)" % len(self.chain)
            )
        ref = quality.max(axis=1)
        labels: Dict[int, np.ndarray] = {}
        for i in range(len(self.chain) - 1):
            gaps = quality[:, i] - ref
            if self.mode == "deterministic":
                y = (gaps >= 0.0).astype(float)
            elif self.mode == "probabilistic":
                y = _sigmoid(gaps / self.tau)
            else:  # transformed
                y, t_star = _transformed_labels(gaps)
                self._t_star[i] = t_star
            labels[i] = y
        return labels

    # -- training / inference -------------------------------------------
    def fit(self, X: np.ndarray, quality: np.ndarray) -> "CascadeRouter":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        quality = np.asarray(quality, dtype=np.float64)
        if quality.ndim == 1:
            quality = quality.reshape(1, -1)
        if X.shape[0] != quality.shape[0]:
            raise ValueError("X and quality must have the same number of rows")
        labels = self._labels(quality)
        self._regressors = {}
        for i, y in labels.items():
            reg = self._make_regressor()
            reg.fit(X, y)  # type: ignore[attr-defined]
            self._regressors[i] = reg
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Per-tier "suffices" scores (one per tier except the fallback)."""
        if not self._regressors:
            raise RuntimeError("cascade router is not fitted")
        x = np.asarray(x, dtype=np.float64).reshape(1, -1)
        out = []
        for i in range(len(self.chain) - 1):
            s = float(np.asarray(self._regressors[i].predict(x), dtype=np.float64).ravel()[0])  # type: ignore[attr-defined]
            out.append(max(0.0, min(1.0, s)))
        return np.asarray(out)

    def route(
        self,
        x: np.ndarray,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> CascadeDecision:
        """Route one query through the cascade escalation, returning the decision."""
        s = self.scores(x)
        path: List[str] = []
        selected: Optional[str] = None
        for i in range(len(self.chain) - 1):
            path.append(self.chain[i].name)
            if s[i] >= self.threshold:
                selected = self.chain[i].name
                break
        if selected is None:
            selected = self.chain[-1].name
            path.append(selected)
        decision = CascadeDecision(
            selected=selected,
            scores=s.tolist(),
            escalation_path=path,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
        )
        if prompt_tokens or completion_tokens:
            decision.cost = estimate_cost(
                self.chain.by_name(selected), prompt_tokens, completion_tokens
            )
        return decision

    # -- persistence -----------------------------------------------------
    def save(self, path: str) -> None:
        """Save cascade weights and configuration as a JSON file."""
        if not self._regressors:
            raise RuntimeError("cannot save an unfitted router")
        regs: Dict[str, Dict[str, object]] = {}
        for i, reg in self._regressors.items():
            regs[str(i)] = _to_jsonable(getattr(reg, "get_params")())  # type: ignore[attr-defined]
        payload = {
            "mode": self.mode,
            "tau": self.tau,
            "threshold": self.threshold,
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "chain_names": self.chain.names,
            "t_star": {str(i): t for i, t in self._t_star.items()},
            "regressors": regs,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str, chain: EndpointChain) -> "CascadeRouter":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload["chain_names"] != chain.names:
            raise ValueError(
                "saved cascade was trained on a different endpoint chain: "
                f"{payload['chain_names']} != {chain.names}"
            )
        router = cls(
            chain=chain,
            mode=payload["mode"],
            tau=payload["tau"],
            threshold=payload["threshold"],
            hidden_layer_sizes=tuple(payload["hidden_layer_sizes"]),
            max_iter=payload["max_iter"],
            random_state=payload["random_state"],
        )
        router._t_star = {int(k): float(v) for k, v in payload["t_star"].items()}
        router._regressors = {}
        for k, params in payload["regressors"].items():
            reg = NumpyMLPRegressor.from_params(_from_jsonable(params))
            router._regressors[int(k)] = reg
        return router


def _to_jsonable(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _from_jsonable(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _from_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return obj  # NumpyMLPRegressor.from_params re-wraps lists as arrays
    return obj