"""Reproducibility: deterministic fits, Elo/tiering, and checkpoint round-trips."""

from __future__ import annotations

import numpy as np

from routellm_baseline import (
    ArenaBattle,
    MatrixFactorizationRouter,
    compute_elo,
    compute_tiers,
    fit_default_mf,
    train_mf,
)
from routellm_baseline.encoding import HashingEmbedder
from routellm_baseline.data import default_battles

from conftest import CHAT_PROMPTS, HARD_PROMPTS


def test_train_mf_is_deterministic():
    emb = HashingEmbedder()
    w1 = train_mf(default_battles(), embedder=emb, hidden=32)
    w2 = train_mf(default_battles(), embedder=emb, hidden=32)
    assert np.array_equal(w1.P, w2.P)
    assert np.array_equal(w1.classifier, w2.classifier)


def test_mf_checkpoint_roundtrip(tmp_path):
    emb = HashingEmbedder()
    router = fit_default_mf(emb)
    path = tmp_path / "mf.json"
    router.save(str(path))
    loaded = MatrixFactorizationRouter.load(str(path), embedder=emb)
    q = HARD_PROMPTS[0]
    assert abs(router.strong_win_rate(q) - loaded.strong_win_rate(q)) < 1e-12


def test_compute_elo_orders_models():
    # A simple transitive arena: 0 always beats 1, 1 always beats 2.
    battles = [
        ArenaBattle(prompt="p", model_a="m0", model_b="m1", winner="a"),
        ArenaBattle(prompt="p", model_a="m0", model_b="m1", winner="a"),
        ArenaBattle(prompt="p", model_a="m1", model_b="m2", winner="a"),
        ArenaBattle(prompt="p", model_a="m1", model_b="m2", winner="a"),
    ]
    elo = compute_elo(battles)
    assert elo["m0"] > elo["m1"] > elo["m2"]


def test_compute_tiers_partitions_by_rating():
    ratings = {"a": 1300.0, "b": 1100.0, "c": 900.0, "d": 700.0}
    tiers = compute_tiers(ratings, num_tiers=2)
    assert tiers["a"] == 0
    assert tiers["b"] == 0
    assert tiers["c"] == 1
    assert tiers["d"] == 1


def test_hashing_embedder_deterministic_and_normalised():
    emb = HashingEmbedder()
    a = emb.encode_one(HARD_PROMPTS[0])
    b = emb.encode_one(HARD_PROMPTS[0])
    assert np.array_equal(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-12
    # Distinct text should map to a distinct direction.
    c = emb.encode_one(CHAT_PROMPTS[0])
    assert not np.allclose(a, c)
