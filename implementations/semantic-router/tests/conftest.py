"""Shared fixtures for the semantic-router baseline tests."""

from __future__ import annotations

import pytest

from semantic_router_baseline import HashingEmbedder, Route, SemanticRouter


def demo_routes() -> list[Route]:
    return [
        Route(
            name="refund",
            endpoint="refund-service",
            utterances=[
                "I want a refund",
                "give me my money back",
                "my order arrived broken",
                "cancel my order and refund me",
            ],
        ),
        Route(
            name="shipping",
            endpoint="shipping-service",
            utterances=[
                "where is my package",
                "track my order",
                "when will my delivery arrive",
                "my shipment is delayed",
            ],
        ),
        Route(
            name="pricing",
            endpoint="billing-service",
            utterances=[
                "how much does it cost",
                "what are your pricing plans",
                "upgrade my subscription",
                "I want to change my plan",
            ],
        ),
    ]


@pytest.fixture
def routes() -> list[Route]:
    return demo_routes()


@pytest.fixture
def encoder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def router(routes: list[Route], encoder: HashingEmbedder) -> SemanticRouter:
    # 0.2 sits between a genuine route match (~0.28+) and an off-topic score
    # (~0.17) on the hashing embedder's cosine scale; thresholds are tuned to
    # the encoder, exactly as in the upstream library.
    return SemanticRouter(routes, encoder, score_threshold=0.2)