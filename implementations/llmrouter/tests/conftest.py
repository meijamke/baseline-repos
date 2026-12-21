"""Shared pytest fixtures for the llmrouter baseline."""

import os

import numpy as np
import pytest

from llmrouter_baseline import (
    CascadeRouter,
    CandidateEndpoint,
    EndpointChain,
    KNNRouter,
    build_dataset,
    load_llm_candidates,
    load_queries,
    load_routing_rows,
)

_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


@pytest.fixture
def data_dir():
    return _DATA_DIR


@pytest.fixture
def candidates(data_dir):
    return load_llm_candidates(os.path.join(data_dir, "llm_candidates.json"))


@pytest.fixture
def chain(candidates):
    return EndpointChain.from_candidates(candidates)


@pytest.fixture
def train(data_dir, chain):
    queries = load_queries(os.path.join(data_dir, "queries.json"))
    rows = load_routing_rows(os.path.join(data_dir, "routing_train.jsonl"))
    return build_dataset(queries, rows, chain)


@pytest.fixture
def test(data_dir, chain):
    queries = load_queries(os.path.join(data_dir, "queries.json"))
    rows = load_routing_rows(os.path.join(data_dir, "routing_test.jsonl"))
    return build_dataset(queries, rows, chain)


def make_chain(names=None):
    """Build a small synthetic chain with default metadata."""
    defaults = {
        "small": "7B",
        "mid": "49B",
        "large": "70B",
    }
    names = names or ["small", "mid", "large"]
    return EndpointChain(
        [
            CandidateEndpoint(name=n, size=defaults.get(n, "7B"), input_price=1.0, output_price=1.0)
            for n in names
        ]
    )


@pytest.fixture
def chain3():
    return make_chain(["small", "mid", "large"])


@pytest.fixture
def chain2():
    return make_chain(["small", "large"])