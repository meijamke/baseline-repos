"""Shared dataclasses: candidates, observations and routing outputs.

The RouteLLM decision is a *cost–quality* trade-off between a strong and a weak
model: every router reduces to one scalar ``strong_win_rate ∈ [0, 1]`` (the
estimated probability that the strong model beats the weak model on the current
observation), and the ``cost threshold`` decides which side of that scalar is
worth paying for. These dataclasses express that contract in terms of the
DeviceRouterBench input/output shape ("observation + candidate endpoints → the
selected endpoint, or a ranking").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Union

import numpy as np

# An observation is either raw text (encoded internally) or a pre-computed
# embedding vector (the "观测: prompt/query，可选 BERT embedding" input).
Observation = Union[str, np.ndarray]


@dataclass
class Candidate:
    """One candidate endpoint: a model with a per-call monetary cost.

    Args:
        name: Model name (also used as the endpoint when ``endpoint`` is omitted).
        endpoint: Concrete deployment/endpoint this candidate selects.
        cost: Per-call cost in monetary units (RouteLLM's cost axis excludes
            latency, per the AGENTS cost口径).
        metadata: Arbitrary extra information carried with the candidate.
    """

    name: str
    endpoint: str | None = None
    cost: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("candidate name must be a non-empty string")
        if self.cost < 0:
            raise ValueError("candidate cost must be >= 0")

    @property
    def target(self) -> str:
        return self.endpoint if self.endpoint is not None else self.name


@dataclass
class ModelPair:
    """The strong/weak pair a router scores between.

    ``strong``/``weak`` are model names that must appear in the candidate set; the
    router's ``strong_win_rate`` is the win probability of ``strong`` over
    ``weak``, and a threshold selects ``strong`` when that rate is met.
    """

    strong: str
    weak: str

    def __post_init__(self) -> None:
        if not self.strong or not self.weak:
            raise ValueError("strong and weak model names must be non-empty")
        if self.strong == self.weak:
            raise ValueError("strong and weak models must differ")


@dataclass
class RoutingDecision:
    """One routing decision: the selected endpoint plus the ranking behind it.

    ``selected``/``score`` are ``None`` only when no candidate could be resolved
    (e.g. an empty candidate set). For the cost–quality baseline the two-way
    ranking is ``[(strong, p), (weak, 1 - p)]`` with ``p = strong_win_rate``.
    """

    selected: str | None = None
    endpoint: str | None = None
    strong_win_rate: float | None = None
    threshold: float | None = None
    model: str | None = None
    routing: str = ""
    ranking: list[tuple[str, float]] = field(default_factory=list)

    @property
    def matched(self) -> bool:
        return self.selected is not None