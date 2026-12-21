"""Tests for the KNN router (router paradigm)."""

import numpy as np
import pytest

from llmrouter_baseline import KNNRouter


def _two_cluster_data(n_per=15, seed=0):
    rng = np.random.RandomState(seed)
    easy = rng.randn(n_per, 2) * 0.3 + np.array([2.0, 0.0])
    hard = rng.randn(n_per, 2) * 0.3 + np.array([-2.0, 0.0])
    X = np.vstack([easy, hard])
    y = ["small"] * n_per + ["large"] * n_per
    return X, y


def test_fit_predict_separable(chain2):
    X, y = _two_cluster_data()
    router = KNNRouter(chain2, n_neighbors=5, metric="cosine")
    router.fit(X, y)
    assert router.route_single(np.array([2.0, 0.1])) == "small"
    assert router.route_single(np.array([-2.0, -0.1])) == "large"


def test_ranking_order(chain2):
    X, y = _two_cluster_data()
    router = KNNRouter(chain2, n_neighbors=5, metric="cosine")
    router.fit(X, y)
    ranking = router.rank(np.array([2.0, 0.0]))
    names = [name for name, _ in ranking]
    scores = [s for _, s in ranking]
    assert names[0] == "small"
    assert all(s >= 0 for s in scores)
    assert np.isclose(sum(scores), 1.0)


def test_classes_sorted(chain2):
    X, y = _two_cluster_data()
    router = KNNRouter(chain2, n_neighbors=5)
    router.fit(X, y)
    assert router.classes == ["large", "small"]


def test_distance_weighting_runs(chain2):
    X, y = _two_cluster_data()
    router = KNNRouter(chain2, n_neighbors=5, weights="distance", metric="cosine")
    router.fit(X, y)
    assert router.route_single(np.array([2.0, 0.0])) == "small"


def test_minkowski_metric(chain2):
    X, y = _two_cluster_data()
    router = KNNRouter(chain2, n_neighbors=3, metric="minkowski", p=2)
    router.fit(X, y)
    assert router.route_single(np.array([2.0, 0.0])) == "small"


def test_save_load_round_trip(chain2, tmp_path):
    X, y = _two_cluster_data()
    router = KNNRouter(chain2, n_neighbors=5, metric="cosine")
    router.fit(X, y)
    path = tmp_path / "knn.npz"
    router.save(str(path))

    restored = KNNRouter.load(str(path), chain2)
    for x in X[:5]:
        assert router.route_single(x) == restored.route_single(x)
    assert restored.classes == router.classes


def test_unknown_label_raises(chain2):
    X, y = _two_cluster_data()
    y[0] = "unknown-endpoint"
    router = KNNRouter(chain2, n_neighbors=5)
    with pytest.raises(ValueError):
        router.fit(X, y)


def test_invalid_params(chain2):
    with pytest.raises(ValueError):
        KNNRouter(chain2, n_neighbors=0)
    with pytest.raises(ValueError):
        KNNRouter(chain2, weights="bogus")
    with pytest.raises(ValueError):
        KNNRouter(chain2, metric="euclidean")


def test_predict_unfitted_raises(chain2):
    with pytest.raises(RuntimeError):
        KNNRouter(chain2).predict_one(np.zeros(2))
