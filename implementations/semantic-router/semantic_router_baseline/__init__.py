"""Semantic-router baseline: embedding-similarity + threshold routing.

A self-contained, offline-reproducible implementation of the decision algorithm
behind `aurelio-labs/semantic-router <https://github.com/aurelio-labs/semantic-router>`_:
encode a query and each route's example utterances into vectors, score each route
by cosine similarity (top-k aggregated), then select the endpoint whose score
clears its threshold.

Two threshold paths are provided:

* **fixed threshold** — every route shares the router's ``score_threshold``
  unless a route sets its own ``Route.threshold``;
* **dynamic threshold** — a route without an explicit threshold gets one computed
  from its own example utterances (self-similarity), so a tight route demands a
  closer match than a broad one.

The default :class:`~semantic_router_baseline.encoder.HashingEmbedder` is a
deterministic, local, hashing-based embedder: fully offline, no downloaded model,
no paid API and no real device required, so both threshold paths reproduce
bit-for-bit across runs and machines.
"""

from .choices import MatchedUtterance, RouteChoice
from .encoder import HashingEmbedder, SentenceTransformerEmbedder
from .route import Route
from .router import SemanticRouter

__all__ = [
    "HashingEmbedder",
    "MatchedUtterance",
    "Route",
    "RouteChoice",
    "SemanticRouter",
    "SentenceTransformerEmbedder",
]

__version__ = "0.1.0"