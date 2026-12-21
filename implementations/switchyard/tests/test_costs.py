"""Tests for the pricing model (port of comparison.rs / anthropic.rs tests)."""

import pytest

from switchyard.costs import (
    Pricing,
    Usage,
    UsagePrediction,
    cache_write_cost,
    compare_estimates,
)


def test_quotes_keep_the_same_basis_for_both_candidates():
    pricing = Pricing.from_groups(
        [
            {"models": ["current"], "input": 2, "output": 5, "cache_read": 1, "cache_write": 2},
            {"models": ["destination"], "input": 1, "output": 3, "cache_read": 0, "cache_write": 1},
            {"models": ["free"], "input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
        ]
    )
    usage = UsagePrediction(
        input=1_000_000, uncached=500_000, output=1_000_000, cache_write=0, cache_write_1h=0
    )

    quote = compare_estimates(
        pricing, ("current", usage), ("destination", usage)
    )
    assert quote.includes_output
    assert (quote.baseline_usd, quote.candidate_usd, quote.delta_usd) == (6.5, 3.5, -3.0)
    assert quote.relative_delta == pytest.approx(-3.0 / 3.5)

    no_output = UsagePrediction(
        input=1_000_000, uncached=500_000, output=None, cache_write=0, cache_write_1h=0
    )
    quote = compare_estimates(pricing, ("current", no_output), ("destination", no_output))
    assert not quote.includes_output
    assert (quote.baseline_usd, quote.candidate_usd) == (1.5, 0.5)

    assert compare_estimates(pricing, ("current", usage), ("free", usage)).relative_delta is None
    assert compare_estimates(pricing, ("unknown", usage), ("destination", usage)) is None


def test_estimate_bills_input_output_cache_read_and_write():
    pricing = Pricing.from_groups(
        [{"models": ["m"], "input": 2, "output": 5, "cache_read": 1, "cache_write": 3}]
    )
    # 500k fresh + 1M output + 500k cache-read = 1M + 5M + 500k = 6.5M token-units.
    usage = Usage(
        input_tokens=500_000,
        output_tokens=1_000_000,
        cache=Usage.cache_details(500_000, 0),
    )
    quote = pricing.estimate("m", usage)
    assert quote.usd == pytest.approx(6.5)


def test_cache_write_cost_splits_five_minute_and_one_hour():
    usage = Usage(cache=Usage.cache_details(0, 100))
    usage.cache.cache_creation_1h_input_tokens = 30
    # 70 tokens at the 5-minute rate, 30 at the 1-hour rate.
    assert cache_write_cost(usage, short_rate=2.0, long_rate=5.0) == pytest.approx(70 * 2 + 30 * 5)


def test_cache_write_cost_requires_a_long_rate_for_one_hour_writes():
    usage = Usage(cache=Usage.cache_details(0, 100))
    usage.cache.cache_creation_1h_input_tokens = 30
    assert cache_write_cost(usage, short_rate=2.0, long_rate=None) is None


def test_cache_write_cost_rejects_writes_below_one_hour():
    usage = Usage(cache=Usage.cache_details(0, 100))
    usage.cache.cache_creation_1h_input_tokens = 120
    assert cache_write_cost(usage, short_rate=2.0, long_rate=5.0) is None


def test_pricing_rejects_duplicate_models_and_bad_rates():
    with pytest.raises(ValueError):
        Pricing.from_groups(
            [
                {"models": ["m"], "input": 1, "output": 1, "cache_read": 0, "cache_write": 0},
                {"models": ["m"], "input": 1, "output": 1, "cache_read": 0, "cache_write": 0},
            ]
        )
    with pytest.raises(ValueError):
        Pricing.from_groups([{"models": [], "input": 1, "output": 1, "cache_read": 0, "cache_write": 0}])
    with pytest.raises(ValueError):
        Pricing.from_groups(
            [{"models": ["m"], "input": -1, "output": 1, "cache_read": 0, "cache_write": 0}]
        )
