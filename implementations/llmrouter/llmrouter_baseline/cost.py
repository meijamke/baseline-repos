"""Model-call cost accounting (upstream cost口径).

Upstream ``llm_data`` carries ``input_price`` / ``output_price`` in USD per one
million tokens (see ``data/example_data/llm_candidates/default_llm.json``). The
model-call cost of a routed query is therefore::

    (input_price * prompt_tokens + output_price * completion_tokens) / 1e6

Latency is NOT modelled by the upstream routing decision (there is no latency
field in ``llm_data``), so the cascade escalation's latency trade-off must be
measured separately — e.g. in DeviceRouterBench. See the README "成本/延迟口径"
section.
"""

from __future__ import annotations

from typing import Iterable, Tuple

from .endpoints import CandidateEndpoint


def estimate_cost(
    endpoint: CandidateEndpoint,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Token-based model-call cost in USD for one routed query."""
    return (
        endpoint.input_price * int(prompt_tokens)
        + endpoint.output_price * int(completion_tokens)
    ) / 1_000_000.0


def cascade_cost(
    invoked_tiers: Iterable[Tuple[CandidateEndpoint, int, int]],
) -> float:
    """Total cost of a cascade escalation.

    ``invoked_tiers`` is an iterable of ``(endpoint, prompt_tokens,
    completion_tokens)`` for every tier actually called along the escalation
    path (a query may pay the cheap tier's call *and* the upgrade tier's call).
    """
    return sum(estimate_cost(e, pt, ct) for e, pt, ct in invoked_tiers)