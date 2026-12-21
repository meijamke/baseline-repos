"""Offline feedforward regressor used by the cascade router.

Upstream ``HybridLLMRouter`` learns a ``sklearn.neural_network.MLPRegressor``
(``hparam`` in ``configs/model_config_train/hybrid_llm.yaml``:
``hidden_layer_sizes=[128, 64]``, ``relu``, ``adam``, ``max_iter=300``). To keep
this replica pure-numpy and offline, this module provides a small deterministic
feedforward regressor exposing the same ``fit`` / ``predict`` contract.

This is an *offline fallback* for the upstream estimator, not a replication of
sklearn's exact solver. It is a full-batch gradient-descent MLP with a fixed
random seed, so training is bit-for-bit reproducible.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

_SUPPORTED_ACTIVATIONS = ("relu", "tanh")


def _activate(z: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(0.0, z)
    return np.tanh(z)


def _activate_prime(z: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return (z > 0.0).astype(np.float64)
    return 1.0 - np.tanh(z) ** 2


class NumpyMLPRegressor:
    """Small deterministic multi-layer perceptron regressor (pure numpy)."""

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (16,),
        activation: str = "relu",
        learning_rate: float = 0.01,
        max_iter: int = 2000,
        random_state: int = 0,
        grad_clip: float = 10.0,
    ):
        if activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {_SUPPORTED_ACTIVATIONS}, got {activation!r}"
            )
        self.hidden_layer_sizes = tuple(int(h) for h in hidden_layer_sizes)
        self.activation = activation
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.grad_clip = float(grad_clip)

        self._weights: List[np.ndarray] = []
        self._biases: List[np.ndarray] = []
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    # -- serialization ---------------------------------------------------
    def get_params(self) -> Dict[str, object]:
        """Return a JSON/npz-serialisable snapshot of the trained state."""
        return {
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "activation": self.activation,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "grad_clip": self.grad_clip,
            "weights": [w for w in self._weights],
            "biases": [b for b in self._biases],
            "mean": self._mean,
            "std": self._std,
        }

    @classmethod
    def from_params(cls, params: Dict[str, object]) -> "NumpyMLPRegressor":
        """Rebuild a regressor from :meth:`get_params` output."""
        model = cls(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            activation=params["activation"],
            learning_rate=params["learning_rate"],
            max_iter=params["max_iter"],
            random_state=params["random_state"],
            grad_clip=params["grad_clip"],
        )
        model._weights = [np.asarray(w, dtype=np.float64) for w in params["weights"]]
        model._biases = [np.asarray(b, dtype=np.float64) for b in params["biases"]]
        model._mean = None if params["mean"] is None else np.asarray(params["mean"], dtype=np.float64)
        model._std = None if params["std"] is None else np.asarray(params["std"], dtype=np.float64)
        return model

    # -- helpers ---------------------------------------------------------
    def _standardize(self, X: np.ndarray, *, fit: bool) -> np.ndarray:
        if fit:
            self._mean = X.mean(axis=0)
            self._std = X.std(axis=0)
            self._std[self._std == 0.0] = 1.0
        assert self._mean is not None and self._std is not None
        return (X - self._mean) / self._std

    def _init_weights(self, n_features: int) -> None:
        rng = np.random.RandomState(self.random_state)
        sizes = [n_features] + list(self.hidden_layer_sizes) + [1]
        self._weights = []
        self._biases = []
        for i in range(len(sizes) - 1):
            fan_in, fan_out = sizes[i], sizes[i + 1]
            is_hidden = i < len(sizes) - 2
            if is_hidden:
                scale = np.sqrt(2.0 / max(1, fan_in))  # He init
            else:
                scale = 0.01  # small output layer init
            self._weights.append(rng.randn(fan_in, fan_out) * scale)
            self._biases.append(np.zeros(fan_out))

    def _forward(self, Xs: np.ndarray) -> tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """Return (output, activations, pre_activations) for backprop."""
        acts: List[np.ndarray] = [Xs]
        zs: List[np.ndarray] = []
        a = Xs
        n_layers = len(self._weights)
        for i in range(n_layers):
            z = a @ self._weights[i] + self._biases[i]
            zs.append(z)
            a = _activate(z, self.activation) if i < n_layers - 1 else z
            acts.append(a)
        return a, acts, zs

    # -- training / inference -------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyMLPRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if X.shape[0] == 0:
            raise ValueError("cannot fit an empty dataset")

        Xs = self._standardize(X, fit=True)
        self._init_weights(X.shape[1])
        n = Xs.shape[0]

        for _ in range(self.max_iter):
            out, acts, zs = self._forward(Xs)
            # dLoss/dout = (out - y) / n
            delta = (out - y) / n
            n_layers = len(self._weights)
            for i in reversed(range(n_layers)):
                dW = acts[i].T @ delta
                db = delta.sum(axis=0)
                dW = np.clip(dW, -self.grad_clip, self.grad_clip)
                db = np.clip(db, -self.grad_clip, self.grad_clip)
                self._weights[i] -= self.learning_rate * dW
                self._biases[i] -= self.learning_rate * db
                if i > 0:
                    delta = (delta @ self._weights[i].T) * _activate_prime(zs[i - 1], self.activation)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if not self._weights:
            raise RuntimeError("model is not fitted")
        Xs = self._standardize(X, fit=False)
        out, _, _ = self._forward(Xs)
        return out.ravel()
