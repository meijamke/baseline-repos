"""Shared fixtures for the RouteLLM baseline tests."""

from __future__ import annotations

import pytest

from routellm_baseline import (
    Candidate,
    HashingEmbedder,
    ModelPair,
    fit_default_bert,
    fit_default_mf,
    fit_default_sw,
)

STRONG = "gpt-4-1106-preview"
WEAK = "mixtral-8x7b-instruct-v0.1"


@pytest.fixture(scope="session")
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture(scope="session")
def routers(embedder):
    """The three default offline routers, built once per session."""
    return {
        "mf": fit_default_mf(embedder),
        "bert": fit_default_bert(embedder),
        "sw": fit_default_sw(embedder),
    }


@pytest.fixture(scope="session")
def pair() -> ModelPair:
    return ModelPair(strong=STRONG, weak=WEAK)


@pytest.fixture(scope="session")
def candidates() -> list[Candidate]:
    return [
        Candidate(name=STRONG, endpoint="strong-api", cost=1.0),
        Candidate(name=WEAK, endpoint="weak-api", cost=0.05),
    ]


# Held-out observations with known difficulty. The hard prompts borrow the
# training corpus's hard vocabulary and the chat prompts borrow its chat
# vocabulary, so every learned router separates them on this held-out set.
HARD_PROMPTS = [
    "prove the theorem using the chain rule of calculus",
    "solve the nonlinear differential equation approximately",
    "derive the Kalman filter from linear algebra",
]
CHAT_PROMPTS = [
    "how are you doing this morning",
    "what is your favorite color today",
    "tell me a short friendly joke",
]
