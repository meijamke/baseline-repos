"""End-to-end tests over the bundled offline example data."""

import numpy as np
import pytest

from llmrouter_baseline import (
    CascadeRouter,
    KNNRouter,
    build_dataset,
    estimate_cost,
    load_queries,
    load_routing_rows,
)


def test_chain_is_ordered_by_size(chain):
    assert chain.names == [
        "qwen2.5-7b-instruct",
        "llama-3.3-nemotron-super-49b-v1",
        "llama3-70b-instruct",
    ]


def test_dataset_shapes(train, chain):
    assert train.X.shape == (60, 8)
    assert train.quality.shape == (60, 3)
    assert len(train.best_model) == 60
    assert set(train.best_model) == set(chain.names)


def test_knn_routes_test_split_correctly(train, test, chain):
    knn = KNNRouter(chain, n_neighbors=5, weights="uniform", metric="cosine")
    knn.fit(train.X, train.best_model)
    for x, best in zip(test.X, test.best_model):
        assert knn.route_single(x) == best


def test_cascade_routes_test_split_correctly(train, test, chain):
    cascade = CascadeRouter(chain, mode="deterministic", threshold=0.5)
    cascade.fit(train.X, train.quality)
    for x, best in zip(test.X, test.best_model):
        assert cascade.route(x).selected == best


def test_cascade_escalation_is_contiguous_prefix(train, test, chain):
    cascade = CascadeRouter(chain, mode="deterministic", threshold=0.5)
    cascade.fit(train.X, train.quality)
    for x in test.X:
        d = cascade.route(x)
        indices = [chain.names.index(name) for name in d.escalation_path]
        assert indices == list(range(len(indices)))
        assert d.selected == d.escalation_path[-1]
        # scores are probabilities, clipped to [0, 1]
        assert all(0.0 <= s <= 1.0 for s in d.scores)


def test_reproducible_fit(train, chain):
    c1 = CascadeRouter(chain, mode="deterministic", threshold=0.5)
    c2 = CascadeRouter(chain, mode="deterministic", threshold=0.5)
    c1.fit(train.X, train.quality)
    c2.fit(train.X, train.quality)
    for x in train.X[:5]:
        assert np.allclose(c1.scores(x), c2.scores(x))


def test_cost_accounting(candidates):
    small = candidates["qwen2.5-7b-instruct"]
    assert estimate_cost(small, 1_000_000, 0) == pytest.approx(0.20)
    assert estimate_cost(small, 0, 1_000_000) == pytest.approx(0.20)
    assert estimate_cost(small, 0, 0) == 0.0


def test_dataset_builder_rounded_trip(data_dir, chain):
    import os

    queries = load_queries(os.path.join(data_dir, "queries.json"))
    rows = load_routing_rows(os.path.join(data_dir, "routing_train.jsonl"))
    ds = build_dataset(queries, rows, chain)
    assert ds.X.shape[0] == 60
    # every query is fully covered across the three tiers
    assert np.all(ds.quality >= 0.0)