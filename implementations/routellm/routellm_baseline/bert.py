"""BERT classifier router — three-way softmax head, pure NumPy.

Port of ``routellm/routers/routers.py`` ``BERTRouter``. Upstream wraps a
``AutoModelForSequenceClassification`` checkpoint with ``num_labels=3`` (strong
wins / tie / weak wins) and returns::

    binary_prob = sum(softmax(logits)[-2:])   # P(tie) + P(weak wins)
    return 1 - binary_prob                    # == P(strong) + 0.5 * P(tie)

(the tie mass is implicitly split half/half after the two "bad" labels are
collapsed). The offline baseline keeps the *classification head* but learns it
over observation embeddings with a multinomial logistic regression, i.e. the
same softmax on ``embedding @ W`` the BERT classifier computes on its ``[CLS]``
hidden state. Swapping in a real locally cached BERT checkpoint only changes the
encoder, not the decision path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._solver import multiclass_irls
from .data import ModelBattle, default_battles
from .encoding import HashingEmbedder
from .router import Router
from .types import Observation

# Class layout, mirroring the upstream three labels:
#   0 -> strong wins, 1 -> tie, 2 -> weak wins
_STRONG, _TIE, _WEAK = 0, 1, 2

_LABEL_TO_IDX = {"strong": _STRONG, "weak": _WEAK, "tie": _TIE}


@dataclass
class BERTWeights:
    """The three-way multinomial head ``W`` of shape ``[embed_dim, 3]``."""

    W: np.ndarray

    def predict_proba(self, embedding: np.ndarray) -> np.ndarray:
        logits = self.W.T @ embedding
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        return exp / np.sum(exp)

    def win_rate(self, embedding: np.ndarray) -> float:
        proba = self.predict_proba(embedding)
        # P(strong) + 0.5 * P(tie): the upstream collapse of the two "bad" labels.
        return float(proba[_STRONG] + 0.5 * proba[_TIE])

    def to_dict(self) -> dict:
        return {"W": self.W.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "BERTWeights":
        return cls(W=np.asarray(d["W"], dtype=np.float64))


def train_bert(
    battles: list[ModelBattle],
    *,
    embedder: HashingEmbedder,
    l2: float = 1e-2,
) -> BERTWeights:
    """Learn the three-way softmax head on ``battles`` (pure NumPy)."""
    texts = [b.prompt for b in battles]
    labels = [_LABEL_TO_IDX[b.winner] for b in battles]
    X = embedder.encode(texts)
    W = multiclass_irls(X, np.asarray(labels, dtype=np.int64), l2=l2)
    return BERTWeights(W=W)


class BertRouter(Router):
    """Routes by the three-way softmax head ``P(strong) + 0.5 * P(tie)``."""

    def __init__(self, weights: BERTWeights, embedder: HashingEmbedder | None = None) -> None:
        super().__init__(embedder)
        self.weights = weights

    def strong_win_rate(self, observation: Observation) -> float:
        return self.weights.win_rate(self._embed(observation))

    def predict_proba(self, observation: Observation) -> dict[str, float]:
        proba = self.weights.predict_proba(self._embed(observation))
        return {"strong": float(proba[_STRONG]), "tie": float(proba[_TIE]), "weak": float(proba[_WEAK])}


def fit_default_bert(embedder: HashingEmbedder | None = None) -> BertRouter:
    """Build an offline three-way BERT head on the bundled seed corpus."""
    emb = embedder if embedder is not None else HashingEmbedder()
    return BertRouter(train_bert(default_battles(), embedder=emb), embedder=emb)