"""Random selector tests (pkg/selection/random.go)."""

from __future__ import annotations

import random

import pytest

from vllm_semantic_router_baseline import (
    ModelRef,
    RandomSelector,
    SelectionContext,
)


def test_uniform_choice_and_equal_slot_scores():
    candidates = [ModelRef("a"), ModelRef("b"), ModelRef("c")]
    ctx = SelectionContext(candidate_models=candidates)
    selector = RandomSelector(rng=random.Random(0))
    result = selector.select(ctx)
    assert result.selected_model in {"a", "b", "c"}
    assert result.score == pytest.approx(1.0 / 3.0)
    assert result.confidence == pytest.approx(1.0 / 3.0)
    # Every candidate keeps its own equal slot.
    assert len(result.candidate_scores) == 3
    for row in result.candidate_scores:
        assert row.score == pytest.approx(1.0 / 3.0)


def test_deterministic_with_seed():
    candidates = [ModelRef(f"m{i}") for i in range(10)]
    ctx = SelectionContext(candidate_models=candidates)
    r1 = RandomSelector(rng=random.Random(7)).select(ctx)
    r2 = RandomSelector(rng=random.Random(7)).select(ctx)
    assert r1.selected_model == r2.selected_model
