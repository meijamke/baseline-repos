"""Multi-factor selector tests (multi_factor.go / multi_factor_objective.go)."""

from __future__ import annotations

import pytest

from vllm_semantic_router_baseline import (
    CandidateEstimate,
    IndexResult,
    ModelParams,
    ModelPricing,
    ModelRef,
    MultiFactorConfig,
    MultiFactorPriority,
    MultiFactorSelector,
    MultiFactorWeights,
    SelectionContext,
    SelectionError,
    ScoreDirection,
)


def make_params(quality: float, prompt: float, completion: float) -> ModelParams:
    return ModelParams(
        pricing=ModelPricing(
            currency="USD", prompt_per_1m=prompt, completion_per_1m=completion
        ),
        index_results={"avg": IndexResult(score=quality, coverage=1.0)},
        quality_index="avg",
    )


def make_selector(
    candidates: list[ModelRef],
    params: dict[str, ModelParams],
    config: MultiFactorConfig,
    inflight: dict[str, int] | None = None,
    tpot: dict[str, float] | None = None,
    ttft: dict[str, float] | None = None,
) -> MultiFactorSelector:
    inflight = inflight or {}
    tpot = tpot or {}
    ttft = ttft or {}

    def get_tpot(model, pct):
        return tpot.get(model)

    def get_ttft(model, pct):
        return ttft.get(model)

    def get_inflight(model):
        return inflight.get(model, 0)

    return MultiFactorSelector(
        config=config,
        model_params=params,
        get_tpot=get_tpot,
        get_ttft=get_ttft,
        get_inflight=get_inflight,
    )


def ctx(candidates: list[ModelRef], input_tokens=100, output_tokens=20):
    return SelectionContext(
        candidate_models=candidates,
        input_tokens=input_tokens,
        expected_output_tokens=output_tokens,
    )


# ── Weighted objective ──────────────────────────────────────────────────────


def test_weighted_objective_picks_quality_over_cost_winner():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {
        "a": make_params(0.9, prompt=2.0, completion=6.0),
        "b": make_params(0.8, prompt=1.0, completion=3.0),
    }
    config = MultiFactorConfig()
    config.weights = MultiFactorWeights(quality=0.6, latency=0.0, cost=0.4, load=0.0)
    selector = make_selector(candidates, params, config)

    result = selector.select(ctx(candidates))
    assert result.selected_model == "a"
    assert result.candidate_scores is not None
    assert result.candidate_scores.get(a) == pytest.approx(0.6)
    # b: quality normalized to 0, cost normalized to 1.0 => 0.4 * 1.0 = 0.4
    assert result.candidate_scores.get(b) == pytest.approx(0.4)


def test_lower_latency_is_better_when_weighted():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {"a": make_params(0.8, 1.0, 1.0), "b": make_params(0.8, 1.0, 1.0)}
    config = MultiFactorConfig()
    config.weights = MultiFactorWeights(0.0, 1.0, 0.0, 0.0)
    selector = make_selector(candidates, params, config, tpot={"a": 0.5, "b": 0.1})

    result = selector.select(ctx(candidates))
    assert result.selected_model == "b"


def test_weights_normalized_to_sum_one():
    config = MultiFactorConfig()
    config.weights = MultiFactorWeights(quality=3, latency=1, cost=0, load=0)
    selector = make_selector([ModelRef("a")], {}, config)
    w = selector.config.weights
    assert w.quality + w.latency + w.cost + w.load == pytest.approx(1.0)
    assert w.quality == pytest.approx(0.75)
    assert w.latency == pytest.approx(0.25)


def test_negative_weights_clamped_to_zero():
    config = MultiFactorConfig()
    config.weights = MultiFactorWeights(quality=-1, latency=-1, cost=1, load=1)
    selector = make_selector([ModelRef("a")], {}, config)
    w = selector.config.weights
    assert w.quality == pytest.approx(0.0)
    assert w.latency == pytest.approx(0.0)
    assert w.cost == pytest.approx(0.5)
    assert w.load == pytest.approx(0.5)


# ── SLO ceilings ────────────────────────────────────────────────────────────


def test_slo_max_cost_prunes_candidate():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {
        "a": make_params(0.9, prompt=2.0, completion=6.0),  # expensive
        "b": make_params(0.8, prompt=1.0, completion=3.0),
    }
    config = MultiFactorConfig()
    # blended rate of b = (100*1 + 20*3) / 120 = 1.333; a = 320/120 = 2.667
    config.slo.max_cost_per_1m = 2.0
    config.weights = MultiFactorWeights(1.0, 0.0, 0.0, 0.0)
    selector = make_selector(candidates, params, config)

    result = selector.select(ctx(candidates))
    assert result.selected_model == "b"


# ── Quality evidence policies ───────────────────────────────────────────────


def test_quality_on_missing_exclude_drops_candidates_without_evidence():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {"a": make_params(0.9, 1.0, 1.0)}  # b has no params at all
    config = MultiFactorConfig()
    config.quality_on_missing = "exclude"
    config.weights = MultiFactorWeights(1.0, 0.0, 0.0, 0.0)
    selector = make_selector(candidates, params, config)

    result = selector.select(ctx(candidates))
    assert result.selected_model == "a"


def test_quality_min_score_excludes_low_quality():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {"a": make_params(0.9, 1.0, 1.0), "b": make_params(0.5, 1.0, 1.0)}
    config = MultiFactorConfig()
    config.quality_min_score = 0.8
    config.weights = MultiFactorWeights(1.0, 0.0, 0.0, 0.0)
    selector = make_selector(candidates, params, config)

    result = selector.select(ctx(candidates))
    assert result.selected_model == "a"


# ── No-candidate policy ─────────────────────────────────────────────────────


def test_no_candidate_fail_raises():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {"a": make_params(0.9, 1.0, 1.0), "b": make_params(0.9, 1.0, 1.0)}
    config = MultiFactorConfig()
    config.quality_min_score = 0.99  # excludes both
    config.on_no_candidates = "fail"
    selector = make_selector(candidates, params, config)
    with pytest.raises(SelectionError):
        selector.select(ctx(candidates))


def test_no_candidate_cheapest_fallback():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {
        "a": make_params(0.5, prompt=2.0, completion=2.0),  # expensive
        "b": make_params(0.5, prompt=1.0, completion=1.0),  # cheap
    }
    config = MultiFactorConfig()
    config.quality_min_score = 0.9  # excludes both
    config.on_no_candidates = "cheapest"
    selector = make_selector(candidates, params, config)
    result = selector.select(ctx(candidates))
    assert result.selected_model == "b"


# ── Lexicographic objective ─────────────────────────────────────────────────


def test_lexicographic_breaks_quality_tie_on_cost():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {
        "a": make_params(0.9, prompt=5.0, completion=5.0),
        "b": make_params(0.9, prompt=1.0, completion=1.0),
    }
    config = MultiFactorConfig()
    config.objective.strategy = "lexicographic"
    config.objective.priorities = [
        MultiFactorPriority("quality", 0.0),
        MultiFactorPriority("cost", 0.0),
    ]
    selector = make_selector(candidates, params, config)

    result = selector.select(ctx(candidates))
    assert result.selected_model == "b"
    # Survivors are the winners of the final band.
    assert len(result.eligible_models) == 1


def test_lexicographic_tolerance_keeps_close_candidates():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {
        "a": make_params(0.90, prompt=1.0, completion=1.0),
        "b": make_params(0.85, prompt=1.0, completion=1.0),
    }
    config = MultiFactorConfig()
    config.objective.strategy = "lexicographic"
    config.objective.priorities = [MultiFactorPriority("quality", 0.2)]
    selector = make_selector(candidates, params, config)

    result = selector.select(ctx(candidates))
    # ||0.90 - 0.85|| / 0.90 <= 0.2 -> both survive quality; then input order for tie.
    assert result.selected_model == "a"
    assert len(result.eligible_models) == 2


# ── Utility objective (estimates) ───────────────────────────────────────────


def test_utility_objective_uses_value_times_quality_minus_cost():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    config = MultiFactorConfig()
    config.objective.strategy = "utility"
    config.objective.value_per_success = 1.0
    config.weights = MultiFactorWeights(0.25, 0.25, 0.25, 0.25)
    selector = make_selector(candidates, {}, config)
    estimates = {
        a: CandidateEstimate(success_probability=0.9, estimated_cost=0.3),
        b: CandidateEstimate(success_probability=0.8, estimated_cost=0.1),
    }
    result = selector.select(ctx(candidates), estimates=estimates)
    assert result.selected_model == "b"
    assert result.score == pytest.approx(0.7)  # 0.8 - 0.1


def test_utility_without_estimates_falls_back_to_weighted():
    a = ModelRef("a")
    b = ModelRef("b")
    candidates = [a, b]
    params = {
        "a": make_params(0.9, prompt=1.0, completion=1.0),
        "b": make_params(0.8, prompt=1.0, completion=1.0),
    }
    config = MultiFactorConfig()
    config.objective.strategy = "utility"
    config.objective.value_per_success = 1.0  # but no estimates supplied
    config.weights = MultiFactorWeights(1.0, 0.0, 0.0, 0.0)
    selector = make_selector(candidates, params, config)

    result = selector.select(ctx(candidates))
    # Without estimates utility compares with Weights like weighted (L56-61).
    assert result.selected_model == "a"


# ── Confidence ──────────────────────────────────────────────────────────────


def test_single_candidate_after_filter_has_full_confidence():
    a = ModelRef("a")
    candidates = [a]
    params = {"a": make_params(0.9, 1.0, 1.0)}
    config = MultiFactorConfig()
    config.weights = MultiFactorWeights(1.0, 0.0, 0.0, 0.0)
    selector = make_selector(candidates, params, config)
    result = selector.select(ctx(candidates))
    assert result.confidence == pytest.approx(1.0)