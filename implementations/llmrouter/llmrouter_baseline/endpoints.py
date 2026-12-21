"""Candidate-endpoint model and the capability cascade chain.

Upstream models each candidate LLM as an entry of ``llm_data``, a JSON dict
``name -> {size, feature, input_price, output_price, model, service,
api_endpoint}`` (see ``data/example_data/llm_candidates/default_llm.json``).
This module mirrors that schema and adds the ``EndpointChain`` used by both the
cascade router (escalation order by size) and the KNN router (candidate set).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

from .size import parse_size


@dataclass(frozen=True)
class CandidateEndpoint:
    """One candidate model/endpoint, mirroring an upstream ``llm_data`` entry.

    Cost口径 (upstream): ``input_price`` / ``output_price`` are USD per one
    million tokens; the model-call cost is ``(input_price * prompt_tokens +
    output_price * completion_tokens) / 1e6`` (see ``cost.py``). Upstream does
    NOT carry a latency field in ``llm_data``; latency is not modelled by the
    routing decision itself and must be measured separately.
    """

    name: str
    size: str = "0B"
    feature: str = ""
    input_price: float = 0.0  # USD per 1M input tokens
    output_price: float = 0.0  # USD per 1M output tokens
    model: str = ""  # upstream model id
    service: str = ""
    api_endpoint: str = ""
    latency_ms: Optional[float] = None  # optional; NOT in upstream llm_data

    @property
    def size_b(self) -> float:
        """Model size in billions of parameters (via :func:`parse_size`)."""
        return parse_size(self.size)

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "CandidateEndpoint":
        return cls(
            name=name,
            size=str(data.get("size", "0B")),
            feature=str(data.get("feature", "")),
            input_price=float(data.get("input_price", 0.0)),
            output_price=float(data.get("output_price", 0.0)),
            model=str(data.get("model", name)),
            service=str(data.get("service", "")),
            api_endpoint=str(data.get("api_endpoint", "")),
            latency_ms=data.get("latency_ms"),
        )


def load_llm_candidates(path: str) -> Dict[str, CandidateEndpoint]:
    """Load candidate endpoints from an upstream-style ``llm_data`` JSON file.

    Returns an insertion-ordered mapping of ``name -> CandidateEndpoint``.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"llm_data must be a JSON object, got {type(raw).__name__}")
    return {name: CandidateEndpoint.from_dict(name, data) for name, data in raw.items()}


@dataclass
class EndpointChain:
    """The ordered capability chain of candidate endpoints.

    Endpoints are sorted ascending by size (via :func:`parse_size`), the same
    key upstream uses to resolve the smallest/largest model
    (``HybridLLMRouter._resolve_small_large``) and the ``smallest_llm`` /
    ``largest_llm`` heuristics. Index 0 is the cheapest/weakest tier (device
    tier), the last index the strongest fallback (cloud tier). Size ties keep
    the input order (stable sort).
    """

    endpoints: List[CandidateEndpoint] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.endpoints:
            raise ValueError("EndpointChain requires at least one endpoint.")
        # Ascending by size; ties preserve the original order.
        self.endpoints = sorted(self.endpoints, key=lambda e: e.size_b)

    @classmethod
    def from_candidates(
        cls,
        candidates: Dict[str, CandidateEndpoint],
        only_b_suffix: bool = False,
    ) -> "EndpointChain":
        """Build a chain from a ``name -> CandidateEndpoint`` mapping.

        ``only_b_suffix=True`` reproduces upstream's ``_resolve_small_large``
        restriction (only models whose ``size`` ends with ``B``), used by the
        binary small-vs-large cascade. The default keeps every candidate.
        """
        eps = list(candidates.values())
        if only_b_suffix:
            eps = [e for e in eps if e.size.upper().endswith("B")]
        return cls(eps)

    @property
    def names(self) -> List[str]:
        return [e.name for e in self.endpoints]

    @property
    def smallest(self) -> CandidateEndpoint:
        return self.endpoints[0]

    @property
    def largest(self) -> CandidateEndpoint:
        return self.endpoints[-1]

    def by_name(self, name: str) -> CandidateEndpoint:
        for e in self.endpoints:
            if e.name == name:
                return e
        raise KeyError(name)

    def __len__(self) -> int:
        return len(self.endpoints)

    def __iter__(self) -> Iterator[CandidateEndpoint]:
        return iter(self.endpoints)

    def __getitem__(self, i: int) -> CandidateEndpoint:
        return self.endpoints[i]