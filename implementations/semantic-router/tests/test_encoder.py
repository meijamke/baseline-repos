"""Tests for the offline deterministic encoder."""

from __future__ import annotations

import numpy as np

from semantic_router_baseline import HashingEmbedder


def test_embeds_to_expected_shape() -> None:
    encoder = HashingEmbedder(dim=256)
    vectors = encoder.encode(["hello world", "another query"])
    assert vectors.shape == (2, 256)


def test_deterministic_within_and_across_instances() -> None:
    first = HashingEmbedder().encode(["refund my money"])
    second = HashingEmbedder().encode(["refund my money"])
    np.testing.assert_array_equal(first, second)


def test_vectors_are_l2_normalised() -> None:
    vectors = HashingEmbedder().encode(["a", "b", "a longer sentence"])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-9)


def test_distinct_texts_give_distinct_vectors() -> None:
    encoder = HashingEmbedder()
    a = encoder.encode(["refund my money"])[0]
    b = encoder.encode(["track my package"])[0]
    assert not np.allclose(a, b)


def test_empty_text_gives_zero_vector() -> None:
    vector = HashingEmbedder().encode([""])[0]
    assert np.count_nonzero(vector) == 0


def test_more_overlap_higher_similarity() -> None:
    encoder = HashingEmbedder()
    base = encoder.encode(["where is my package"])[0]
    near = encoder.encode(["where is my package tracking"])[0]
    far = encoder.encode(["how much does it cost"])[0]
    assert float(base @ near) > float(base @ far)
