"""Tests for the offline NumpyMLPRegressor."""

import numpy as np
import pytest

from llmrouter_baseline import NumpyMLPRegressor


def test_fit_predict_shape():
    rng = np.random.RandomState(0)
    X = rng.randn(30, 4)
    y = rng.randn(30)
    model = NumpyMLPRegressor(hidden_layer_sizes=(8,), max_iter=500)
    model.fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (30,)


def test_deterministic_training():
    rng = np.random.RandomState(1)
    X = rng.randn(25, 3)
    y = X[:, 0] * 2.0 - X[:, 1]

    m1 = NumpyMLPRegressor(hidden_layer_sizes=(16,), random_state=7)
    m2 = NumpyMLPRegressor(hidden_layer_sizes=(16,), random_state=7)
    m1.fit(X, y)
    m2.fit(X, y)
    assert np.array_equal(m1.predict(X), m2.predict(X))

    p1 = m1.get_params()
    p2 = m2.get_params()
    for w1, w2 in zip(p1["weights"], p2["weights"]):
        assert np.array_equal(np.asarray(w1), np.asarray(w2))


def test_learns_affine_relation():
    rng = np.random.RandomState(2)
    X = rng.randn(100, 3)
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 1.5
    model = NumpyMLPRegressor(hidden_layer_sizes=(16,), max_iter=3000, learning_rate=0.05)
    model.fit(X, y)
    pred = model.predict(X)
    corr = np.corrcoef(pred, y)[0, 1]
    assert corr > 0.95


def test_params_round_trip():
    rng = np.random.RandomState(3)
    X = rng.randn(10, 3)
    y = rng.randn(10)
    model = NumpyMLPRegressor(hidden_layer_sizes=(8,), random_state=11)
    model.fit(X, y)

    restored = NumpyMLPRegressor.from_params(model.get_params())
    assert np.allclose(model.predict(X), restored.predict(X))


def test_invalid_activation():
    with pytest.raises(ValueError):
        NumpyMLPRegressor(activation="gelu")


def test_predict_unfitted_raises():
    with pytest.raises(RuntimeError):
        NumpyMLPRegressor().predict(np.zeros((2, 2)))