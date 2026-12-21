"""RouteLLM baseline: learned cost–quality routing (strong/weak pick).

A self-contained, offline-reproducible implementation of the decision algorithm
behind `lm-sys/RouteLLM <https://github.com/lm-sys/RouteLLM>`_: every router
estimates one scalar ``strong_win_rate ∈ [0, 1]`` (the probability the strong
model beats the weak model on the current observation), and a **cost threshold**
picks the strong model when that rate is met and the weak model otherwise.

Three learned routers are provided, mirroring the upstream ``routellm/routers``:

* :class:`MatrixFactorizationRouter` — ``sigmoid(score(strong) − score(weak))``
  over model × prompt embeddings (``matrix_factorization/model.py``);
* :class:`BertRouter` — a three-way softmax head (strong / tie / weak) that
  collapses to ``P(strong) + 0.5·P(tie)`` (``routers.py`` ``BERTRouter``);
* :class:`SimilarityWeightedRouter` — similarity-weighted Elo over an Arena of
  battles (``routers.py`` ``SWRankingRouter`` + ``similarity_weighted/utils.py``).

All three are pure NumPy and fully offline: the default
:class:`~routellm_baseline.encoding.HashingEmbedder` needs no downloaded model,
no paid API and no real device, and the learned routers are fitted on a bundled
deterministic seed corpus. The cost–quality trade-off is exercised by
:func:`~routellm_baseline.threshold.cost_quality_curve` and
:func:`~routellm_baseline.threshold.calibrate_threshold`.
"""

from .bert import BERTWeights, BertRouter, fit_default_bert, train_bert
from .data import ArenaBattle, ModelBattle
from .encoding import HashingEmbedder, LocalModelEmbedder
from .matrix_factorization import (
    MFWeights,
    MatrixFactorizationRouter,
    fit_default_mf,
    train_mf,
)
from .router import Router, route
from .similarity_weighted import (
    SimilarityWeightedRouter,
    compute_elo,
    compute_tiers,
    fit_default_sw,
)
from .threshold import (
    CostQualityCurve,
    CostQualityPoint,
    calibrate_threshold,
    cost_quality_curve,
    threshold_route,
)
from .types import Candidate, ModelPair, RoutingDecision

__all__ = [
    "ArenaBattle",
    "BERTWeights",
    "BertRouter",
    "Candidate",
    "CostQualityCurve",
    "CostQualityPoint",
    "HashingEmbedder",
    "LocalModelEmbedder",
    "MFWeights",
    "MatrixFactorizationRouter",
    "ModelBattle",
    "ModelPair",
    "Router",
    "RoutingDecision",
    "SimilarityWeightedRouter",
    "calibrate_threshold",
    "compute_elo",
    "compute_tiers",
    "cost_quality_curve",
    "fit_default_bert",
    "fit_default_mf",
    "fit_default_sw",
    "route",
    "threshold_route",
    "train_bert",
    "train_mf",
]

__version__ = "0.1.0"
