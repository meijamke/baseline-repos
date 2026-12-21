"""Tests for the offline HashingEmbedder."""

import numpy as np

from llmrouter_baseline import HashingEmbedder, embed_queries


def test_output_shape():
    emb = HashingEmbedder(dim=64)
    X = emb.embed(["hello world", "another query", "third"])
    assert X.shape == (3, 64)


def test_deterministic():
    e1 = HashingEmbedder(dim=128)
    e2 = HashingEmbedder(dim=128)
    a = e1.embed(["a", "b", "c"])
    b = e2.embed(["a", "b", "c"])
    assert np.array_equal(a, b)


def test_unit_norm():
    emb = HashingEmbedder(dim=32)
    X = emb.embed(["some text", ""])
    norms = np.linalg.norm(X, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-9)


def test_empty_text_embeds_to_bias():
    emb = HashingEmbedder(dim=16)
    a = emb.embed([""])
    b = emb.embed([""])
    assert np.array_equal(a, b)
    assert np.linalg.norm(a) > 0.0


def test_different_text_differs():
    emb = HashingEmbedder(dim=256)
    a = emb.embed(["the quick brown fox"])
    b = emb.embed(["a completely different sentence"])
    assert not np.allclose(a, b)


def test_similar_text_is_closer():
    emb = HashingEmbedder(dim=512)
    a = emb.embed(["where is my package"])[0]
    b = emb.embed(["where is my parcel"])[0]
    c = emb.embed(["explain quantum field theory"])[0]
    sim_ab = float(a @ b)
    sim_ac = float(a @ c)
    assert sim_ab > sim_ac


def test_embed_queries_helper():
    X = embed_queries(["a", "b"])
    assert X.shape == (2, 256)


def test_invalid_dim_raises():
    import pytest

    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
