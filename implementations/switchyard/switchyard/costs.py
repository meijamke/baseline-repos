"""Token pricing and call-cost estimation.

Faithful Python port of Switchyard's ``switchyard-costs`` crate at commit
``91549522e52d991d1a3cf3bc89d41a10f8a89ff1``:

* ``Rates`` / ``Pricing`` / ``estimate`` — ``crates/switchyard-costs/src/lib.rs``
  lines 53, 226;
* ``cache_write_cost`` — ``crates/switchyard-costs/src/anthropic.rs`` line 9;
* ``compare_estimates`` — ``crates/switchyard-costs/src/comparison.rs`` line 26.

Rates are USD per million tokens. Provider charges take precedence over token-rate
estimates upstream; this port keeps only the token-rate estimate (the offline
degradation path).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


@dataclass(frozen=True)
class Rates:
    """Token rates in USD per million tokens (lib.rs:52-59)."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    cache_write_1h: Optional[float] = None


class CostSource(Enum):
    ProviderReported = "provider_reported"
    Estimated = "estimated"


@dataclass(frozen=True)
class RecordedCost:
    """A charge or estimate for one call (lib.rs:132-139)."""

    usd: float
    source: CostSource = CostSource.Estimated


@dataclass
class InputCacheUsage:
    """Optional provider-reported cache-token detail (llm.rs:631-640)."""

    cached_input_tokens: Optional[int] = None
    cache_creation_input_tokens: Optional[int] = None
    cache_creation_1h_input_tokens: Optional[int] = None


@dataclass
class Usage:
    """Provider-reported token usage."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache: Optional[InputCacheUsage] = None
    provider_cost: Optional[float] = None

    def cached_input_tokens(self) -> Optional[int]:
        return self.cache.cached_input_tokens if self.cache else None

    def cache_creation_input_tokens(self) -> Optional[int]:
        return self.cache.cache_creation_input_tokens if self.cache else None

    def cache_creation_1h_input_tokens(self) -> Optional[int]:
        return self.cache.cache_creation_1h_input_tokens if self.cache else None

    @staticmethod
    def cache_details(
        cached_input_tokens: Optional[int],
        cache_creation_input_tokens: Optional[int],
    ) -> Optional[InputCacheUsage]:
        if cached_input_tokens is None and cache_creation_input_tokens is None:
            return None
        return InputCacheUsage(
            cached_input_tokens=cached_input_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_creation_1h_input_tokens=None,
        )


@dataclass
class UsagePrediction:
    """Estimated token counts for the next call to one model.

    Port of ``prediction.rs`` lines 94-156. ``input`` is total prompt tokens
    (including predicted cache reads); ``uncached`` is the share to reprocess;
    ``cache_write`` sits inside ``uncached``.
    """

    input: int
    uncached: int
    output: Optional[int]
    cache_write: int
    cache_write_1h: int
    size_samples: Optional[int] = None
    reuse_samples: Optional[int] = None

    def usage(self, include_output: bool) -> Usage:
        read = self.input - self.uncached
        cache = InputCacheUsage(
            cached_input_tokens=read,
            cache_creation_input_tokens=self.cache_write,
            cache_creation_1h_input_tokens=self.cache_write_1h,
        )
        return Usage(
            input_tokens=self.uncached - self.cache_write,
            output_tokens=self.output if include_output else 0,
            cache=cache,
        )


def cache_write_cost(usage: Usage, short_rate: float, long_rate: Optional[float]) -> Optional[float]:
    """Weighted cache-write token sum (in one-millionths of USD) (anthropic.rs:9-27)."""
    written = usage.cache_creation_input_tokens() or 0
    one_hour = usage.cache_creation_1h_input_tokens() or 0
    if written < one_hour:
        return None
    five_minute = written - one_hour
    if one_hour > 0:
        if long_rate is None:
            return None
        long_cost = one_hour * long_rate
    else:
        long_cost = 0.0
    return five_minute * short_rate + long_cost


class Pricing:
    """Maps served model IDs to token rates (lib.rs:20-240)."""

    def __init__(self, rates: dict) -> None:
        self._rates = dict(rates)

    def contains(self, model: str) -> bool:
        return model in self._rates

    def estimate(self, model: str, usage: Usage) -> Optional[RecordedCost]:
        rate = self._rates.get(model)
        if rate is None:
            return None
        if usage.input_tokens is None or usage.output_tokens is None:
            return None
        read = usage.cached_input_tokens() or 0
        write_cost = cache_write_cost(usage, rate.cache_write, rate.cache_write_1h)
        if write_cost is None:
            return None
        usd = (
            usage.input_tokens * rate.input
            + usage.output_tokens * rate.output
            + read * rate.cache_read
            + write_cost
        ) / 1_000_000.0
        return RecordedCost(usd=usd, source=CostSource.Estimated)

    @staticmethod
    def validate_model_rate(model: str, rate: Rates) -> None:
        values = [rate.input, rate.output, rate.cache_read, rate.cache_write]
        if rate.cache_write_1h is not None:
            values.append(rate.cache_write_1h)
        if (
            not model.strip()
            or model.strip() != model
            or any(v != v or v < 0.0 or v > 10000.0 for v in values)  # NaN check
        ):
            raise ValueError(
                f"invalid pricing for model {model!r}: use a nonempty model ID and rates from 0 to 10000 USD per million tokens"
            )

    @classmethod
    def from_groups(cls, groups) -> "Pricing":
        """Build pricing from a ``prices`` array of groups (lib.rs:69-108)."""
        rates: dict = {}
        for group in groups:
            models = group["models"]
            if not models:
                raise ValueError("a pricing group must contain at least one model ID")
            rate = Rates(
                input=group["input"],
                output=group["output"],
                cache_read=group["cache_read"],
                cache_write=group["cache_write"],
                cache_write_1h=group.get("cache_write_1h"),
            )
            for model in models:
                if model in rates:
                    raise ValueError(f"duplicate pricing model {model!r}")
                rates[model] = rate
        for model, rate in rates.items():
            cls.validate_model_rate(model, rate)
        return cls(rates)

    @classmethod
    def from_keyed(cls, rates: dict) -> "Pricing":
        """Build pricing from a model-keyed ``{model: {input, output, ...}}`` map."""
        built = {}
        for model, r in rates.items():
            built[model] = Rates(
                input=r["input"],
                output=r["output"],
                cache_read=r["cache_read"],
                cache_write=r["cache_write"],
                cache_write_1h=r.get("cache_write_1h"),
            )
        for model, rate in built.items():
            cls.validate_model_rate(model, rate)
        return cls(built)


@dataclass(frozen=True)
class EstimatedCostComparison:
    """Two estimates quoted with the same billing components (comparison.rs:9-20)."""

    baseline_usd: float
    candidate_usd: float
    delta_usd: float
    relative_delta: Optional[float]
    includes_output: bool


def compare_estimates(
    pricing: Pricing,
    baseline: tuple,
    candidate: tuple,
) -> Optional[EstimatedCostComparison]:
    """Price two usage predictions at each model's catalog rates (comparison.rs:26-46).

    ``baseline`` / ``candidate`` are ``(model_id, UsagePrediction)`` pairs.
    """
    baseline_model, baseline_pred = baseline
    candidate_model, candidate_pred = candidate
    includes_output = baseline_pred.output is not None and candidate_pred.output is not None
    baseline_quote = pricing.estimate(baseline_model, baseline_pred.usage(includes_output))
    candidate_quote = pricing.estimate(candidate_model, candidate_pred.usage(includes_output))
    if baseline_quote is None or candidate_quote is None:
        return None
    baseline_usd = baseline_quote.usd
    candidate_usd = candidate_quote.usd
    delta_usd = candidate_usd - baseline_usd
    return EstimatedCostComparison(
        baseline_usd=baseline_usd,
        candidate_usd=candidate_usd,
        delta_usd=delta_usd,
        relative_delta=(delta_usd / candidate_usd) if candidate_usd > 0.0 else None,
        includes_output=includes_output,
    )


__all__ = [
    "Rates", "Pricing", "RecordedCost", "CostSource", "Usage", "InputCacheUsage",
    "UsagePrediction", "cache_write_cost", "compare_estimates", "EstimatedCostComparison",
]