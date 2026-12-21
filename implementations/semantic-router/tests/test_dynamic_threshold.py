"""Tests for the dynamic-threshold decision path."""

from __future__ import annotations

import pytest

from semantic_router_baseline import HashingEmbedder, Route, SemanticRouter
from semantic_router_baseline.choices import RouteChoice


def tight_route() -> Route:
    return Route(
        name="tight",
        endpoint="tight-service",
        utterances=["refund my money", "refund my payment", "give me a refund"],
    )


def broad_route() -> Route:
    return Route(
        name="broad",
        endpoint="broad-service",
        utterances=[
            "where is my package",
            "how much does it cost",
            "cancel my order",
        ],
    )


def test_tight_route_gets_higher_dynamic_threshold() -> None:
    router = SemanticRouter(
        [tight_route(), broad_route()],
        HashingEmbedder(),
        dynamic_threshold=True,
    )
    tight = router.dynamic_threshold_of(router._by_name["tight"])
    broad = router.dynamic_threshold_of(router._by_name["broad"])
    assert tight > broad


def test_dynamic_threshold_within_bounds() -> None:
    router = SemanticRouter(
        [tight_route(), broad_route()],
        HashingEmbedder(),
        dynamic_threshold=True,
    )
    for name in ("tight", "broad"):
        value = router.dynamic_threshold_of(router._by_name[name])
        assert 0.0 <= value <= 0.999


def test_route_without_explicit_threshold_uses_dynamic_value() -> None:
    # The global fixed threshold is set high (0.9); the route has no explicit
    # threshold, so in dynamic mode its bar must be the auto-computed value, not
    # the global one.
    route = tight_route()
    router = SemanticRouter(
        [route], HashingEmbedder(), score_threshold=0.9, dynamic_threshold=True
    )
    choice = router.route("refund my money")
    assert isinstance(choice, RouteChoice)
    assert choice is not None
    assert choice.threshold == pytest.approx(router.dynamic_threshold_of(route))
    assert choice.threshold != 0.9


def test_explicit_threshold_overrides_dynamic() -> None:
    route = tight_route()
    route.threshold = 0.999
    router = SemanticRouter([route], HashingEmbedder(), dynamic_threshold=True)
    # The auto-computed threshold would accept the query, but the explicit 0.999
    # bar blocks even a near-perfect match unless it is a perfect one.
    assert router.route("refund my money") is None


def test_single_utterance_route_falls_back_to_global() -> None:
    route = Route(name="single", endpoint="single-service", utterances=["only one"])
    router = SemanticRouter(
        [route], HashingEmbedder(), score_threshold=0.7, dynamic_threshold=True
    )
    assert router.dynamic_threshold_of(route) == pytest.approx(0.7)


def test_aggregation_max_never_below_mean() -> None:
    encoder = HashingEmbedder()
    mean_router = SemanticRouter(
        [tight_route()], encoder, aggregation="mean"
    )
    max_router = SemanticRouter(
        [tight_route()], encoder, aggregation="max"
    )
    query = "please refund my money"
    assert max_router.scores(query)["tight"] >= mean_router.scores(query)["tight"]


def test_invalid_aggregation_rejected() -> None:
    with pytest.raises(ValueError):
        SemanticRouter([tight_route()], HashingEmbedder(), aggregation="median")
