"""Tests for the fixed-threshold routing path."""

from __future__ import annotations

import pytest

from semantic_router_baseline import HashingEmbedder, Route, SemanticRouter
from semantic_router_baseline.choices import RouteChoice


def test_routes_close_query_to_matching_endpoint(router: SemanticRouter) -> None:
    choice = router.route("Can I get a refund for my broken order?")
    assert isinstance(choice, RouteChoice)
    assert choice is not None
    assert choice.name == "refund"
    assert choice.endpoint == "refund-service"
    assert choice.score is not None and choice.score >= 0.2


def test_unrelated_query_matches_nothing(router: SemanticRouter) -> None:
    assert router.route("quantum physics entanglement field theory") is None


def test_exact_match_scores_one() -> None:
    route = Route(name="only", endpoint="only-service", utterances=["exact phrase"])
    router = SemanticRouter([route], encoder=HashingEmbedder())
    assert router.scores("exact phrase")["only"] == pytest.approx(1.0)


def test_route_level_threshold_overrides_global(
    encoder, routes: list[Route]
) -> None:
    # A per-route threshold higher than the query's score blocks that route even
    # though the global default would have accepted it.
    routes[0].threshold = 0.99
    router = SemanticRouter(routes, encoder, score_threshold=0.4)
    assert router.route("Can I get a refund for my broken order?") is None


def test_per_call_threshold_wins(router: SemanticRouter) -> None:
    assert router.route("Can I get a refund?", threshold=0.99) is None
    choice = router.route("Can I get a refund?", threshold=0.0)
    assert choice is not None and choice.name == "refund"


def test_ranking_is_best_first(router: SemanticRouter) -> None:
    query = "track my order and refund my money"
    scoring = router.scores(query)
    picks = router.route(query, limit=None)
    assert isinstance(picks, list)
    names = [c.name for c in picks]
    scores = [scoring[n] for n in names]
    assert scores == sorted(scores, reverse=True)
    assert names[0] == max(scoring, key=scoring.__getitem__)


def test_limit_returns_up_to_k(router: SemanticRouter) -> None:
    picks = router.route("help me with my account", limit=2, threshold=0.0)
    assert isinstance(picks, list)
    assert len(picks) <= 2


def test_return_utterances_fills_matches(router: SemanticRouter) -> None:
    choice = router.route("where is my package", return_utterances=True)
    assert choice is not None
    assert choice.matched and all(m.route == "shipping" for m in choice.matched)


def test_duplicate_route_names_rejected(encoder) -> None:
    routes = [
        Route(name="same", utterances=["a"]),
        Route(name="same", utterances=["b"]),
    ]
    with pytest.raises(ValueError):
        SemanticRouter(routes, encoder)


def test_route_without_utterances_scores_zero(encoder) -> None:
    router = SemanticRouter([Route(name="empty", utterances=[])], encoder)
    assert router.scores("anything")["empty"] == 0.0


def test_empty_router_returns_none(encoder) -> None:
    router = SemanticRouter([], encoder)
    assert router.route("anything") is None
    assert router.rank("anything") == []
