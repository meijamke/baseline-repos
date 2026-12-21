"""End-to-end semantic router tests (signals → decision → selection)."""

from __future__ import annotations

import pytest

from vllm_semantic_router_baseline import (
    Category,
    Decision,
    ModelRef,
    RuleNode,
    SelectionMethod,
    SemanticRouter,
    SignalMatches,
)

from conftest import (
    catch_all_decision,
    coding_decision,
    coding_signals,
    make_model_params,
    math_decision,
    math_signals,
)


def make_router(decisions, categories=None, method=SelectionMethod.STATIC):
    return SemanticRouter(
        decisions=decisions,
        categories=categories,
        model_params=make_model_params(),
        selection_method=method,
    )


def test_routes_by_domain_decision_static():
    categories = [
        Category("math", {"math-expert": 0.95, "generalist": 0.55}),
        Category("coding", {"code-expert": 0.97, "generalist": 0.6}),
    ]
    router = make_router([math_decision(), coding_decision()], categories)

    decision = router.route("solve an integral", math_signals())
    assert decision.matched
    assert decision.category == "math"
    assert decision.selected.model == "math-expert"
    assert decision.endpoint == "math-expert"


def test_routes_by_domain_decision_with_ranking():
    categories = [
        Category("math", {"math-expert": 0.95, "generalist": 0.55}),
    ]
    router = make_router([math_decision()], categories)
    decision = router.route("solve an integral", math_signals(), limit=None)
    names = [ref.model for ref, _ in decision.ranking]
    assert names[0] == "math-expert"
    assert names[1] == "generalist"


def test_catch_all_when_no_domain_matches():
    router = make_router([math_decision(), catch_all_decision()])
    decision = router.route("hello", SignalMatches())
    assert decision.matched
    assert decision.category == "general"
    assert decision.selected.model == "generalist"


def test_no_decision_and_no_candidates_returns_unmatched():
    router = make_router([])
    decision = router.route("hello", SignalMatches())
    assert not decision.matched


def test_multi_factor_selection_via_router():
    from vllm_semantic_router_baseline import MultiFactorConfig, MultiFactorWeights

    config = MultiFactorConfig()
    config.weights = MultiFactorWeights(1.0, 0.0, 0.0, 0.0)
    router = SemanticRouter(
        decisions=[math_decision()],
        model_params=make_model_params(),
        selection_method=SelectionMethod.MULTI_FACTOR,
        multi_factor_config=config,
    )
    decision = router.route("solve an integral", math_signals())
    assert decision.matched
    # math decision candidates: math-expert (0.86) vs generalist (0.70) -> expert wins.
    assert decision.selected.model == "math-expert"
    assert decision.method == "multi_factor"


def test_endpoint_resolves_to_device_address():
    params = make_model_params()
    params["math-expert"].preferred_endpoints = ["math-expert.hpc.local:8000"]
    router = SemanticRouter(
        decisions=[math_decision()],
        model_params=params,
        selection_method=SelectionMethod.STATIC,
    )
    decision = router.route("solve an integral", math_signals())
    assert decision.endpoint == "math-expert.hpc.local:8000"


def test_decision_algorithm_overrides_selection_method():
    import copy

    decision = math_decision()
    decision.algorithm = type("Algo", (), {"type": "random", "multi_factor": None, "systemone": None})()
    router = make_router([decision], method=SelectionMethod.STATIC)
    decision_result = router.route("solve an integral", math_signals())
    assert decision_result.method == "random"
