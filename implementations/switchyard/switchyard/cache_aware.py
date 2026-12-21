"""Cache-aware switch cost gate (the budget/cost constraint).

Faithful Python port of Switchyard's cache-aware check at commit
``91549522e52d991d1a3cf3bc89d41a10f8a89ff1``:

* ``CacheAware.revise_pick`` — ``crates/libsy/src/algorithms/util/cache_aware.rs``
  line 43;
* usage prediction ``predict_usage`` / ``predict_cache`` / ``median`` —
  ``crates/switchyard-costs/src/session/prediction/calibration.rs`` lines 35, 95, 162;
* ``UsagePrediction.usage`` — ``crates/switchyard-costs/src/session/prediction.rs``
  line 144.

The gate runs *after* the stage router picks a model and before the request is
sent. It only evaluates discretionary switches: a hard override or hold keeps
precedence. It blocks a switch when **both** hold — the switch costs more than
staying *and* the cache penalty exceeds ``max_cache_penalty``.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from dataclasses import dataclass
from typing import List, Optional

from .costs import Pricing, UsagePrediction, compare_estimates

#: Evidence requirements for each estimator part (calibration.rs:11-25).
SIZE_WINDOW_MIN = 3
SIZE_WINDOW_RECENT = 32
REUSE_WINDOW_MIN = 2
REUSE_WINDOW_RECENT = 8


@dataclass
class SessionCall:
    """A completed harness call and the evidence retained for it.

    ``input_tokens`` is the *fresh* (uncached) input-token count; total prompt
    tokens equal ``input_tokens + cached_input + cache_creation``.
    """

    served_model: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    cache_creation_input_tokens: Optional[int] = None
    cache_creation_1h_input_tokens: Optional[int] = None
    sent_prompt_bytes: Optional[int] = None
    is_success: bool = True
    agent_id: Optional[str] = None

    def prompt_tokens(self) -> Optional[int]:
        """Total input tokens for a successful call (cache.rs:64-75)."""
        if not self.is_success or self.input_tokens is None:
            return None
        return (
            self.input_tokens
            + (self.cached_input_tokens or 0)
            + (self.cache_creation_input_tokens or 0)
        )


class SessionState:
    """A host-owned session history (session.rs:274-386)."""

    def __init__(self, session_id: str, model_pool: Optional[List[str]] = None) -> None:
        self.session_id = session_id
        self.model_pool = model_pool or []
        self._calls: List[SessionCall] = []

    def append_call(self, call: SessionCall) -> None:
        self._calls.append(call)

    def calls(self) -> List[SessionCall]:
        return self._calls

    def agent_calls(self, agent: Optional[str]) -> List[SessionCall]:
        """This agent's successful calls, oldest first (cache.rs:81-90)."""
        return [c for c in self._calls if c.is_success and c.agent_id == agent]

    def last_model(self, agent: Optional[str]) -> Optional[str]:
        """The target that served this agent's latest successful call."""
        calls = self.agent_calls(agent)
        return calls[-1].served_model if calls else None


def _round_half_away_from_zero(x: float) -> int:
    """Rust ``f64::round`` (ties away from zero)."""
    return int(math.floor(x + 0.5)) if x >= 0 else int(math.ceil(x - 0.5))


def median(values: List[float], minimum: int) -> Optional[float]:
    """Median only when the sample set supports an estimate (calibration.rs:162-169)."""
    if not values or len(values) < minimum:
        return None
    values = sorted(values)
    middle = len(values) // 2
    return (values[middle] + values[(len(values) - 1) // 2]) / 2.0


@dataclass(frozen=True)
class CacheTokens:
    read: int
    write: int
    write_1h: int


def predict_cache(
    session: SessionState,
    agent: Optional[str],
    target: str,
    input_tokens: int,
) -> Optional[tuple]:
    """Project token-weighted cache shares of prior stays or returns (calibration.rs:95-159)."""
    stays = session.last_model(agent) == target
    previous = None
    seen = False
    recent = deque()
    for call in session.agent_calls(agent):
        served = call.served_model
        if served == target:
            if seen and (previous == target) == stays:
                total = call.prompt_tokens()
                read = call.cached_input_tokens
                if total is not None and total > 0 and read is not None:
                    if len(recent) == REUSE_WINDOW_RECENT:
                        recent.popleft()
                    recent.append(
                        (
                            total,
                            CacheTokens(
                                read=read,
                                write=call.cache_creation_input_tokens or 0,
                                write_1h=call.cache_creation_1h_input_tokens or 0,
                            ),
                        )
                    )
            seen = True
        previous = served

    if len(recent) < REUSE_WINDOW_MIN:
        return None
    total = sum(tokens for tokens, _ in recent)

    def project(count_fn) -> int:
        observed = sum(count_fn(ct) for _, ct in recent)
        return _round_half_away_from_zero(input_tokens * observed / total)

    read = min(project(lambda c: c.read), input_tokens)
    write = min(project(lambda c: c.write), input_tokens - read)
    write_1h = min(project(lambda c: c.write_1h), write)
    return (CacheTokens(read=read, write=write, write_1h=write_1h), len(recent))


def predict_usage(
    session: SessionState,
    agent: Optional[str],
    target: str,
    prompt_bytes: int,
) -> Optional[UsagePrediction]:
    """Estimate next-call token usage from session samples (calibration.rs:35-85)."""
    if prompt_bytes == 0:
        return None

    calls = [c for c in reversed(session.calls()) if c.served_model == target]
    ratios: List[float] = []
    for call in calls[:SIZE_WINDOW_RECENT]:
        pt = call.prompt_tokens()
        spb = call.sent_prompt_bytes
        if pt is not None and spb is not None and spb > 0:
            ratios.append(pt / spb)
    size_samples = len(ratios)
    med = median(ratios, SIZE_WINDOW_MIN)
    if med is None:
        return None
    input_tokens = _round_half_away_from_zero(prompt_bytes * med)

    cache = predict_cache(session, agent, target, input_tokens)
    if cache is None:
        return None
    cache_tokens, reuse_samples = cache

    outputs: List[float] = []
    for call in calls[:SIZE_WINDOW_RECENT]:
        if call.is_success and call.output_tokens is not None:
            outputs.append(float(call.output_tokens))
    output_med = median(outputs, SIZE_WINDOW_MIN)
    output = _round_half_away_from_zero(output_med) if output_med is not None else None

    return UsagePrediction(
        input=input_tokens,
        uncached=input_tokens - cache_tokens.read,
        output=output,
        cache_write=cache_tokens.write,
        cache_write_1h=cache_tokens.write_1h,
        size_samples=size_samples,
        reuse_samples=reuse_samples,
    )


@dataclass(frozen=True)
class CacheAwareDecision:
    """Result of a cache-aware switch check."""

    blocked: bool
    target: str
    decision: str  # "cache_stay" or "keep_pick"
    cache_penalty: Optional[float] = None
    stay_usd: Optional[float] = None
    switch_usd: Optional[float] = None
    same_usage_usd: Optional[float] = None
    includes_output: bool = False
    category: Optional[str] = None


class CacheAware:
    """Veto a switch that costs too much (cache_aware.rs:24-162)."""

    def __init__(self, max_penalty: float, pricing: Pricing) -> None:
        self.max_penalty = max_penalty
        self.pricing = pricing

    def revise_pick(
        self,
        session: SessionState,
        agent: Optional[str],
        prompt_bytes: int,
        pick_target: str,
        route_targets: Optional[List[str]] = None,
        category_of_current: Optional[str] = None,
    ) -> Optional[CacheAwareDecision]:
        """Run the cost check after a discretionary pick (cache_aware.rs:43-162).

        ``current`` is the model that served this agent's latest successful call
        (read from ``session``). Returns ``None`` when the check cannot decide
        (no history, no price, no token estimate, or ``current`` is outside the
        route); otherwise a :class:`CacheAwareDecision` whose ``target`` is the
        model that should actually serve the request.
        """
        current = session.last_model(agent)
        if current is None or pick_target == current:
            return None
        if route_targets is not None and current not in route_targets:
            return None

        destination = pick_target
        current_usage = predict_usage(session, agent, current, prompt_bytes)
        destination_usage = predict_usage(session, agent, destination, prompt_bytes)
        if current_usage is None or destination_usage is None:
            return None

        cost = compare_estimates(
            self.pricing,
            (current, current_usage),
            (destination, destination_usage),
        )
        if cost is None:
            return None

        baseline_usage = current_usage.usage(cost.includes_output)
        same_usage_quote = self.pricing.estimate(destination, baseline_usage)
        if same_usage_quote is None:
            # Retry with the one-hour cache-write count cleared (cache_aware.rs:105-117).
            if baseline_usage.cache is not None:
                baseline_usage.cache.cache_creation_1h_input_tokens = None
            same_usage_quote = self.pricing.estimate(destination, baseline_usage)
            if same_usage_quote is None:
                return None
        same_usage_usd = same_usage_quote.usd

        cache_penalty = (
            cost.candidate_usd / same_usage_usd if same_usage_usd > 0.0 else None
        )
        allowed_usd = max(cost.baseline_usd, self.max_penalty * same_usage_usd)
        eps = sys.float_info.epsilon
        stay = cost.candidate_usd - allowed_usd > 4.0 * eps * cost.candidate_usd
        decision = "cache_stay" if stay else "keep_pick"

        if stay:
            return CacheAwareDecision(
                blocked=True,
                target=current,
                decision=decision,
                cache_penalty=cache_penalty,
                stay_usd=cost.baseline_usd,
                switch_usd=cost.candidate_usd,
                same_usage_usd=same_usage_usd,
                includes_output=cost.includes_output,
                category=category_of_current,
            )
        return CacheAwareDecision(
            blocked=False,
            target=pick_target,
            decision=decision,
            cache_penalty=cache_penalty,
            stay_usd=cost.baseline_usd,
            switch_usd=cost.candidate_usd,
            same_usage_usd=same_usage_usd,
            includes_output=cost.includes_output,
            category=None,
        )


__all__ = [
    "SessionCall", "SessionState", "CacheTokens", "CacheAware", "CacheAwareDecision",
    "predict_usage", "predict_cache", "median",
]