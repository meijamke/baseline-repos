"""Tests for the cascade router (cascade/escalation paradigm)."""

import numpy as np
import pytest

from llmrouter_baseline import CascadeRouter
from llmrouter_baseline.cascade import _sigmoid, _transformed_labels


class StubRegressor:
    """Deterministic regressor stub that ignores X and returns a fixed value."""

    def __init__(self, value: float):
        self.value = value
        self.y: np.ndarray | None = None

    def fit(self, X, y):
        self.y = np.asarray(y, dtype=np.float64).copy()
        return self

    def predict(self, X):
        return np.full((len(X),), self.value)


def _three_cluster_quality():
    # easy -> small best; medium -> mid best; hard -> large best
    return np.array(
        [
            [1.0, 0.95, 0.92],
            [0.3, 1.0, 0.95],
            [0.1, 0.4, 1.0],
        ]
    )


# ---------------------------------------------------------------------------
# label construction (the faithful Hybrid-LLM core)
# ---------------------------------------------------------------------------

def test_deterministic_labels(chain3):
    router = CascadeRouter(chain3, mode="deterministic")
    labels = router._labels(_three_cluster_quality())
    assert np.array_equal(labels[0], [1.0, 0.0, 0.0])  # small suffices only on easy
    assert np.array_equal(labels[1], [0.0, 1.0, 0.0])  # mid suffices only on medium


def test_probabilistic_labels(chain3):
    router = CascadeRouter(chain3, mode="probabilistic", tau=0.1)
    labels = router._labels(_three_cluster_quality())
    # tier0 gaps = [0, -0.7, -0.9] -> sigmoid([0, -7, -9])
    assert np.isclose(labels[0][0], 0.5)
    assert labels[0][1] < 0.01
    assert labels[0][2] < 0.001
    # tier1 gaps = [-0.05, 0, -0.6] -> sigmoid([-0.5, 0, -6])
    assert labels[1][1] == pytest.approx(0.5)
    assert labels[1][0] < 0.5
    assert labels[1][2] < 0.01


def test_transformed_labels_binary_and_balanced():
    gaps = np.array([-0.3, 0.1])  # one negative, one positive -> t* = 0
    labels, t_star = _transformed_labels(gaps)
    assert np.array_equal(labels, [0.0, 1.0])
    assert t_star == 0.0


def test_transformed_labels_all_positive():
    labels, t_star = _transformed_labels(np.array([0.2, 0.5]))
    assert np.array_equal(labels, [1.0, 1.0])


def test_sigmoid_endpoints():
    assert _sigmoid(np.array([0.0]))[0] == pytest.approx(0.5)
    assert _sigmoid(np.array([100.0]))[0] == pytest.approx(1.0)
    assert _sigmoid(np.array([-100.0]))[0] == pytest.approx(0.0)


def test_transformed_mode_labels(chain3):
    router = CascadeRouter(chain3, mode="transformed")
    labels = router._labels(_three_cluster_quality())
    # tier0 gaps = [0, -0.7, -0.9]; at least the easy query must suffice
    assert labels[0][0] == 1.0
    assert labels[0][2] == 0.0


# ---------------------------------------------------------------------------
# escalation routing logic (controlled via stub regressors)
# ---------------------------------------------------------------------------

def _stubbed_router(chain, values):
    it = iter(values)
    return CascadeRouter(
        chain,
        mode="deterministic",
        threshold=0.5,
        regressor_factory=lambda: StubRegressor(next(it)),
    )


def test_selects_cheapest_when_score_meets_threshold(chain3):
    router = _stubbed_router(chain3, [0.9, 0.9])
    router.fit(np.zeros((3, 2)), _three_cluster_quality())
    d = router.route(np.zeros(2))
    assert d.selected == "small"
    assert d.escalation_path == ["small"]


def test_escalates_when_cheap_tier_below_threshold(chain3):
    router = _stubbed_router(chain3, [0.4, 0.9])
    router.fit(np.zeros((3, 2)), _three_cluster_quality())
    d = router.route(np.zeros(2))
    assert d.selected == "mid"
    assert d.escalation_path == ["small", "mid"]


def test_falls_back_to_strongest_tier(chain3):
    router = _stubbed_router(chain3, [0.4, 0.4])
    router.fit(np.zeros((3, 2)), _three_cluster_quality())
    d = router.route(np.zeros(2))
    assert d.selected == "large"
    assert d.escalation_path == ["small", "mid", "large"]


def test_threshold_is_inclusive(chain3):
    router = _stubbed_router(chain3, [0.5, 0.5])
    router.fit(np.zeros((3, 2)), _three_cluster_quality())
    d = router.route(np.zeros(2))
    assert d.selected == "small"


def test_binary_cascade_reduces_to_hybrid_llm(chain2):
    """2-tier chain: labels are exactly upstream's 1[q(small) >= q(large)]."""
    quality = np.array([[1.0, 0.0], [0.0, 1.0]])
    router = CascadeRouter(chain2, mode="deterministic")
    labels = router._labels(quality)
    assert np.array_equal(labels[0], [1.0, 0.0])


# ---------------------------------------------------------------------------
# learned routing + persistence
# ---------------------------------------------------------------------------

def _two_cluster(seed=0, n_per=15):
    rng = np.random.RandomState(seed)
    easy = rng.randn(n_per, 2) * 0.3 + np.array([2.0, 0.0])
    hard = rng.randn(n_per, 2) * 0.3 + np.array([-2.0, 0.0])
    X = np.vstack([easy, hard])
    quality = np.vstack(
        [np.tile([1.0, 0.0], (n_per, 1)), np.tile([0.0, 1.0], (n_per, 1))]
    )
    return X, quality


def test_deterministic_routing_separable(chain2):
    X, quality = _two_cluster()
    router = CascadeRouter(chain2, mode="deterministic", threshold=0.5)
    router.fit(X, quality)
    assert router.route(np.array([2.0, 0.0])).selected == "small"
    assert router.route(np.array([-2.0, 0.0])).selected == "large"


def test_save_load_round_trip(chain2, tmp_path):
    X, quality = _two_cluster()
    router = CascadeRouter(chain2, mode="deterministic", threshold=0.5)
    router.fit(X, quality)
    path = tmp_path / "cascade.json"
    router.save(str(path))

    restored = CascadeRouter.load(str(path), chain2)
    assert np.allclose(router.scores(X[0]), restored.scores(X[0]))
    assert router.route(X[0]).selected == restored.route(X[0]).selected


def test_save_unfitted_raises(chain2):
    with pytest.raises(RuntimeError):
        CascadeRouter(chain2).save("unused.json")


def test_requires_two_endpoints():
    from llmrouter_baseline import CandidateEndpoint, EndpointChain

    single = EndpointChain([CandidateEndpoint(name="only", size="7B")])
    with pytest.raises(ValueError):
        CascadeRouter(single)


def test_invalid_mode(chain2):
    with pytest.raises(ValueError):
        CascadeRouter(chain2, mode="bogus")
