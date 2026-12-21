"""llmrouter_baseline — offline, pure-Python replica of ulab-uiuc/LLMRouter's
two core routing paradigms (learned router + cascade).

The replica faithfully ports the decision logic of:

* ``KNNRouter``            (llmrouter/models/knnrouter/router.py)
* ``HybridLLMRouter``       (llmrouter/models/hybrid_llm/router.py)

while replacing network/model dependencies (Longformer embeddings, scikit-learn
estimators) with deterministic offline fallbacks so the package runs with only
``numpy`` installed, no network access, no paid API and no real device.
"""

from .cascade import CascadeRouter
from .cost import cascade_cost, estimate_cost
from .dataset import Dataset, build_dataset, load_queries, load_routing_rows
from .decisions import CascadeDecision, Embedder, RouteChoice
from .embedder import HashingEmbedder, embed_queries
from .endpoints import (
    CandidateEndpoint,
    EndpointChain,
    load_llm_candidates,
)
from .knn import KNNRouter
from .mlp import NumpyMLPRegressor
from .size import parse_size

__all__ = [
    "CascadeRouter",
    "KNNRouter",
    "NumpyMLPRegressor",
    "HashingEmbedder",
    "embed_queries",
    "Embedder",
    "CandidateEndpoint",
    "EndpointChain",
    "load_llm_candidates",
    "parse_size",
    "RouteChoice",
    "CascadeDecision",
    "Dataset",
    "build_dataset",
    "load_queries",
    "load_routing_rows",
    "estimate_cost",
    "cascade_cost",
]

__version__ = "0.1.0"