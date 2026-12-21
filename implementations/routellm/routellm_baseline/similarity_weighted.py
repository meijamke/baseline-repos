"""Similarity-weighted (SW) ranking router — weighted Elo + tiering, pure NumPy.

Port of ``routellm/routers/routers.py`` ``SWRankingRouter`` and
``routellm/routers/similarity_weighted/utils.py``. Upstream embeds the LMSYS
Arena with ``text-embedding-3-small``, fits an Elo rating per model with a
sklearn logistic regression (``compute_elo_mle_with_tie``), splits the rating
into tiers via the variance-minimising DP of ``compute_tiers``, then at inference
re-weights every Arena battle by how similar the query is to that battle's prompt
(``10 * 10 ** (sim / max_sim)``) and re-runs the Elo MLE to read off the
strong-vs-weak win rate from the logistic ``(1 + 10 ** (Δ/400))⁻¹``.

The offline baseline keeps every one of those steps (cosine similarity, the
exponential weighting, the weighted Elo MLE, the DP tiering) but runs them on a
bundled synthetic Arena with the local hashing embedder instead of the paid
OpenAI embedding.
"""

from __future__ import annotations

import numpy as np

from ._solver import logistic_irls
from .data import ArenaBattle, default_arena
from .encoding import HashingEmbedder
from .router import Router
from .types import Observation

_SCALE = 400.0
_BASE = 10.0
_INIT_RATING = 1000.0


def compute_elo(battles: list[ArenaBattle], sample_weight: np.ndarray | None = None) -> dict[str, float]:
    """Maximum-likelihood Elo ratings from Arena battles (with ties).

    Mirrors ``compute_elo_mle_with_tie``: each battle is duplicated once; a tie
    contributes one win to each side across the two copies, and the design matrix
    is ``±log(BASE)`` columns so the regression recovers ``elo = 400·w + 1000``.
    The optional ``llama-2-70b-chat`` anchor is skipped (not present offline).
    """
    models: list[str] = []
    for b in battles:
        if b.model_a not in models:
            models.append(b.model_a)
        if b.model_b not in models:
            models.append(b.model_b)
    index = {m: i for i, m in enumerate(models)}

    n = len(battles)
    p = len(models)
    X = np.zeros((2 * n, p), dtype=np.float64)
    Y = np.zeros(2 * n, dtype=np.float64)
    for i, b in enumerate(battles):
        X[i, index[b.model_a]] = +np.log(_BASE)
        X[i, index[b.model_b]] = -np.log(_BASE)
        X[n + i, index[b.model_a]] = +np.log(_BASE)
        X[n + i, index[b.model_b]] = -np.log(_BASE)
        if b.winner == "a":
            Y[i] = 1.0
            Y[n + i] = 1.0
        elif b.winner == "b":
            Y[i] = 0.0
            Y[n + i] = 0.0
        else:  # tie: one win for A in the first copy, one win for B in the second.
            Y[i] = 1.0
            Y[n + i] = 0.0

    sw = None
    if sample_weight is not None:
        sw = np.concatenate([sample_weight, sample_weight])

    coef = logistic_irls(X, Y, sample_weight=sw)
    elo = _SCALE * coef + _INIT_RATING
    return {m: float(elo[i]) for i, m in enumerate(models)}


def compute_tiers(ratings: dict[str, float], num_tiers: int) -> dict[str, int]:
    """Partition models (sorted by rating desc) into ``num_tiers`` tiers.

    Direct port of ``compute_tiers``: a DP over contiguous segments minimises the
    sum of within-segment rating variance, then each model is assigned the tier
    index of its segment (0 = highest-rated).
    """
    names = [m for m, _ in sorted(ratings.items(), key=lambda kv: -kv[1])]
    vals = np.asarray([ratings[m] for m in names], dtype=np.float64)
    n = len(names)
    m = int(num_tiers)

    if n == 0:
        return {}
    if m < 1:
        raise ValueError("num_tiers must be >= 1")

    dp = np.zeros((n, n, m), dtype=np.float64)
    dp_split = np.zeros((n, n, m), dtype=np.int64)
    for i in range(n):
        for j in range(i, n):
            dp[i, j, 0] = float(np.var(vals[i : j + 1]))

    for tier in range(1, m):
        for i in range(n):
            for j in range(i, n):
                dp[i, j, tier] = 1e9
                for ell in range(i, j):
                    cand = dp[i, ell, tier - 1] + dp[ell + 1, j, 0]
                    if cand < dp[i, j, tier]:
                        dp[i, j, tier] = cand
                        dp_split[i, j, tier] = ell

    cur_n = n
    split_idx: list[int] = []
    for tier in range(m - 1, 0, -1):
        split = int(dp_split[0, cur_n - 1, tier])
        split_idx.append(split)
        cur_n = split + 1
    split_idx = split_idx[::-1] + [n - 1]

    tier_of_name: dict[str, int] = {}
    cur_idx = 0
    for i, end in enumerate(split_idx):
        for j in range(cur_idx, end + 1):
            tier_of_name[names[j]] = i
        cur_idx = end + 1
    return tier_of_name


def _weightings(similarities: np.ndarray) -> np.ndarray:
    max_sim = float(np.max(similarities)) if len(similarities) else 0.0
    if max_sim <= 0.0:
        return np.ones(len(similarities), dtype=np.float64)
    return 10.0 * np.power(10.0, similarities / max_sim)


class SimilarityWeightedRouter(Router):
    """Routes by similarity-weighted Elo of a (bundled or user-supplied) Arena.

    Args:
        battles: Arena battles (prompt + model pair + winner).
        strong: The strong model name (must be tierable from the Arena).
        weak: The weak model name (must be tierable from the Arena).
        embedder: Observation embedder (defaults to the offline hashing embedder).
        num_tiers: Number of Elo tiers to partition the Arena into; defaults to
            one tier per model so strong/weak stay distinguishable.
    """

    def __init__(
        self,
        battles: list[ArenaBattle],
        strong: str = "gpt-4-1106-preview",
        weak: str = "mixtral-8x7b-instruct-v0.1",
        embedder: HashingEmbedder | None = None,
        num_tiers: int | None = None,
    ) -> None:
        super().__init__(embedder)
        self.strong = strong
        self.weak = weak
        self.battles = list(battles)
        self._prompt_emb = np.asarray(self.embedder.encode([b.prompt for b in self.battles]), dtype=np.float64)

        # Global tiering from the unweighted Elo of the Arena.
        ratings = compute_elo(self.battles)
        self._ratings = ratings
        if num_tiers is None:
            num_tiers = len(ratings)  # one tier per model, preserving resolution
        self._tiers = compute_tiers(ratings, num_tiers=num_tiers)
        for name in (strong, weak):
            if name not in self._tiers:
                raise ValueError(f"model {name!r} is not present in the Arena battles")
        self._strong_tier = self._tiers[strong]
        self._weak_tier = self._tiers[weak]

    def _similarities(self, embedding: np.ndarray) -> np.ndarray:
        denom = np.linalg.norm(self._prompt_emb, axis=1) * (np.linalg.norm(embedding) + 1e-12)
        denom = np.where(denom == 0.0, 1.0, denom)
        return self._prompt_emb @ embedding / denom

    def strong_win_rate(self, observation: Observation) -> float:
        emb = self._embed(observation)
        sims = self._similarities(emb)
        weights = _weightings(sims)

        # Re-rank the Arena using similarity weights, reading off the tier scores.
        # Battles that collapse into the same tier carry no information and are
        # dropped (mirrors upstream only using distinct model tiers at inference).
        tiered: list[ArenaBattle] = []
        kept: list[float] = []
        for b, w in zip(self.battles, weights):
            ta = str(self._tiers[b.model_a])
            tb = str(self._tiers[b.model_b])
            if ta == tb:
                continue
            tiered.append(ArenaBattle(b.prompt, ta, tb, b.winner))
            kept.append(w)
        if not tiered:
            return 0.5

        weighted_elo = compute_elo(tiered, sample_weight=np.asarray(kept, dtype=np.float64))

        strong_score = weighted_elo[str(self._strong_tier)]
        weak_score = weighted_elo[str(self._weak_tier)]
        weak_winrate = 1.0 / (1.0 + 10.0 ** ((strong_score - weak_score) / _SCALE))
        return float(1.0 - weak_winrate)

    @property
    def ratings(self) -> dict[str, float]:
        return dict(self._ratings)

    @property
    def tiers(self) -> dict[str, int]:
        return dict(self._tiers)


def fit_default_sw(
    embedder: HashingEmbedder | None = None,
    strong: str = "gpt-4-1106-preview",
    weak: str = "mixtral-8x7b-instruct-v0.1",
) -> SimilarityWeightedRouter:
    """Build an offline similarity-weighted router on the bundled synthetic Arena."""
    emb = embedder if embedder is not None else HashingEmbedder()
    battles, _ = default_arena()
    return SimilarityWeightedRouter(battles, strong=strong, weak=weak, embedder=emb)