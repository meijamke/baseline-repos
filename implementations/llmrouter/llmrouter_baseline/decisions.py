"""Result types shared by the two routing paradigms.

Upstream returns plain ``dict`` rows (e.g. ``{"model_name": ..., "router_score":
...}``); this module gives those outputs a typed, reviewable shape for the
replica while keeping the same field semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np


class Embedder(Protocol):
    """Anything that maps query text to embedding vectors.

    Upstream uses ``get_longformer_embedding`` (a downloaded model). The
    replica only consumes an embedding vector, so any embedder implementing
    this protocol — including precomputed Longformer features — can be plugged
    in. ``HashingEmbedder`` is the offline fallback.
    """

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - protocol
        ...


@dataclass(frozen=True)
class RouteChoice:
    """Single-hop router output: one selected endpoint (or a ranked list)."""

    endpoint: str
    scores: Dict[str, float] = field(default_factory=dict)

    @property
    def ranking(self) -> List[Tuple[str, float]]:
        """Candidate endpoints ranked by score, best first."""
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class CascadeDecision:
    """Cascade-router output: the escalation path and the selected tier.

    ``scores`` holds the per-tier "this tier suffices" confidence (in
    ``[0, 1]``) computed before the fallback; ``escalation_path`` is the chain
    of tiers visited in order (the cascade upgrade strategy), and ``selected``
    is the first tier whose score met the threshold (or the strongest fallback
    tier if none did).
    """

    selected: str
    scores: List[float] = field(default_factory=list)
    escalation_path: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: Optional[float] = None
