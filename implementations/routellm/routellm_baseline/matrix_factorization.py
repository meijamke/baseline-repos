"""Matrix-factorization (MF) router — purpose-trained, pure NumPy.

Port of ``routellm/routers/matrix_factorization/model.py``. The upstream model is
a small torch module: a per-model embedding table ``P``, an optional linear
``text_proj`` on the prompt embedding, and a bias-free linear ``classifier``,
trained with the pairwise BCE loss of ``train_matrix_factorization.py``.

The score of model ``m`` on prompt embedding ``e`` is
``classifier(normalize(P[m]) ⊙ text_proj(e))`` and the strong model's win rate is
``sigmoid(score(strong) − score(weak))`` — exactly
``MFModel.pred_win_rate`` / ``forward``. Those three tunables are the only
parameters, so the offline baseline fits them in pure NumPy with Adam on a small
seed corpus; the fitted state is the same payload a torch checkpoint would
otherwise carry over from HuggingFace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .data import ModelBattle, default_battles
from .encoding import HashingEmbedder
from .router import Router
from .types import Observation


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class MFWeights:
    """Fitted MF parameters (the checkpoint payload minus torch).

    ``models`` maps model name → row index in ``P``; ``P`` is ``[num_models, hidden]``;
    ``proj`` is ``[text_dim, hidden]`` (``None`` when ``use_proj=False``); and
    ``classifier`` is ``[hidden]`` (the bias-free linear head, ``num_classes=1``).
    """

    P: np.ndarray
    proj: np.ndarray | None
    classifier: np.ndarray
    models: list[str]
    use_proj: bool = True

    def score(self, model: str, embedding: np.ndarray) -> float:
        """Scalar score of ``model`` on one observation embedding."""
        if model not in self.models:
            raise ValueError(f"unknown model {model!r}; known: {self.models}")
        mid = self.models.index(model)
        me = self.P[mid] / (np.linalg.norm(self.P[mid]) + 1e-12)
        pe = self.proj @ embedding if self.use_proj else embedding
        return float(self.classifier @ (me * pe))

    def win_rate(self, strong: str, weak: str, embedding: np.ndarray) -> float:
        """``sigmoid(score(strong) − score(weak))``, the MF win-rate estimate."""
        diff = self.score(strong, embedding) - self.score(weak, embedding)
        return float(_sigmoid(np.asarray(diff, dtype=np.float64)))

    def to_dict(self) -> dict:
        return {
            "P": self.P.tolist(),
            "proj": None if self.proj is None else self.proj.tolist(),
            "classifier": self.classifier.tolist(),
            "models": list(self.models),
            "use_proj": self.use_proj,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MFWeights":
        return cls(
            P=np.asarray(d["P"], dtype=np.float64),
            proj=None if d.get("proj") is None else np.asarray(d["proj"], dtype=np.float64),
            classifier=np.asarray(d["classifier"], dtype=np.float64),
            models=[str(m) for m in d["models"]],
            use_proj=bool(d.get("use_proj", True)),
        )


def train_mf(
    battles: list[ModelBattle],
    *,
    embedder: HashingEmbedder,
    hidden: int = 32,
    strong: str = "gpt-4-1106-preview",
    weak: str = "mixtral-8x7b-instruct-v0.1",
    steps: int = 400,
    lr: float = 0.5,
    seed: int = 0,
    l2: float = 1e-4,
) -> MFWeights:
    """Fit the MF model with Adam on ``battles`` (pure NumPy, deterministic).

    The training objective is exactly the upstream pairwise BCE: for each battle
    ``p(strong wins) = sigmoid(score(strong) − score(weak))`` and the target is
    ``1`` for a strong win / ``0`` for a weak win (ties are skipped, mirroring the
    upstream ``filtered_data`` that only keeps ``winner in {model_a, model_b}``).
    """
    rng = np.random.default_rng(seed)
    names = [strong, weak]

    prompts: list[str] = []
    targets: list[float] = []
    for b in battles:
        if b.winner in ("strong", "weak"):
            prompts.append(b.prompt)
            targets.append(1.0 if b.winner == "strong" else 0.0)

    X = embedder.encode(prompts)
    y = np.asarray(targets, dtype=np.float64)
    # Strong is index 0, weak is index 1.
    m_s = np.zeros(len(prompts), dtype=np.int64)
    m_w = np.ones(len(prompts), dtype=np.int64)

    P = rng.normal(0.0, 0.1 / np.sqrt(hidden), size=(len(names), hidden))
    proj = rng.normal(0.0, 0.1 / np.sqrt(embedder.dim), size=(embedder.dim, hidden))
    W = rng.normal(0.0, 0.1 / np.sqrt(hidden), size=(hidden,))

    params = [P, proj, W]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = len(y)

    for t in range(1, int(steps) + 1):
        Pe = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        projX = X @ proj  # [n, hidden]
        fused_s = Pe[m_s] * projX
        fused_w = Pe[m_w] * projX
        diff = fused_s - fused_w
        logit = diff @ W
        p = _sigmoid(logit)
        dlogit = (p - y) / n

        gW = diff.T @ dlogit + l2 * W

        gsent = dlogit[:, None] * W[None, :]  # [n, hidden]
        dPe = np.zeros_like(Pe)
        for i in range(n):
            dPe[m_s[i]] += gsent[i] * projX[i]
            dPe[m_w[i]] -= gsent[i] * projX[i]

        # Chain through the per-row L2 normalisation of P.
        gP = np.zeros_like(P)
        for i in range(P.shape[0]):
            pi = P[i]
            pn = np.linalg.norm(pi) + 1e-12
            J = (np.eye(hidden) - np.outer(pi, pi) / (pn * pn)) / pn
            gP[i] = J @ dPe[i]
        gP = gP + l2 * P

        # d loss/d projX, then d loss/d proj = X.T @ gprojX.
        gprojX = np.zeros_like(projX)
        for i in range(n):
            gprojX[i] = gsent[i] * (Pe[m_s[i]] - Pe[m_w[i]])
        gproj = X.T @ gprojX + l2 * proj

        grads = [gP, gproj, gW]
        for j in range(3):
            ms[j] = beta1 * ms[j] + (1 - beta1) * grads[j]
            vs[j] = beta2 * vs[j] + (1 - beta2) * (grads[j] * grads[j])
            mhat = ms[j] / (1 - beta1**t)
            vhat = vs[j] / (1 - beta2**t)
            lr_t = lr / float(np.sqrt(t))
            params[j] = params[j] - lr_t * mhat / (np.sqrt(vhat) + eps)

    return MFWeights(P=params[0], proj=params[1], classifier=params[2], models=names, use_proj=True)


class MatrixFactorizationRouter(Router):
    """Routes by the MF score ``sigmoid(score(strong) − score(weak))``."""

    def __init__(
        self,
        weights: MFWeights,
        strong: str,
        weak: str,
        embedder: HashingEmbedder | None = None,
    ) -> None:
        super().__init__(embedder)
        self.weights = weights
        self.strong = strong
        self.weak = weak

    def strong_win_rate(self, observation: Observation) -> float:
        return self.weights.win_rate(self.strong, self.weak, self._embed(observation))

    def save(self, path: str) -> None:
        payload = {"mf": self.weights.to_dict(), "strong": self.strong, "weak": self.weak}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str, embedder: HashingEmbedder | None = None) -> "MatrixFactorizationRouter":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        w = MFWeights.from_dict(d["mf"])
        return cls(w, strong=d["strong"], weak=d["weak"], embedder=embedder)


def fit_default_mf(
    embedder: HashingEmbedder | None = None,
    strong: str = "gpt-4-1106-preview",
    weak: str = "mixtral-8x7b-instruct-v0.1",
) -> MatrixFactorizationRouter:
    """Build an offline MF router trained on the bundled seed corpus."""
    emb = embedder if embedder is not None else HashingEmbedder()
    weights = train_mf(default_battles(), embedder=emb, hidden=128, strong=strong, weak=weak)
    return MatrixFactorizationRouter(weights, strong=strong, weak=weak, embedder=emb)