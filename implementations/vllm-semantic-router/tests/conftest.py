"""Shared fixtures for the vllm-semantic-router baseline tests."""

from __future__ import annotations

import pytest

from vllm_semantic_router_baseline import (
    Decision,
    IndexResult,
    ModelParams,
    ModelPricing,
    ModelRef,
    RuleNode,
    SignalMatches,
)


def make_model_refs() -> list[ModelRef]:
    return [
        ModelRef("math-expert"),
        ModelRef("code-expert"),
        ModelRef("generalist"),
    ]


def make_model_params() -> dict[str, ModelParams]:
    """Consistent quality/pricing evidence for the three demo endpoints."""

    return {
        "math-expert": ModelParams(
            pricing=ModelPricing(
                currency="USD", prompt_per_1m=2.0, completion_per_1m=6.0
            ),
            index_results={"avg": IndexResult(score=0.86, coverage=1.0)},
            quality_index="avg",
        ),
        "code-expert": ModelParams(
            pricing=ModelPricing(
                currency="USD", prompt_per_1m=1.0, completion_per_1m=3.0
            ),
            index_results={"avg": IndexResult(score=0.91, coverage=1.0)},
            quality_index="avg",
        ),
        "generalist": ModelParams(
            pricing=ModelPricing(
                currency="USD", prompt_per_1m=0.5, completion_per_1m=1.5
            ),
            index_results={"avg": IndexResult(score=0.70, coverage=1.0)},
            quality_index="avg",
        ),
    }


def math_decision() -> Decision:
    return Decision(
        name="math",
        priority=20,
        model_refs=[ModelRef("math-expert"), ModelRef("generalist")],
        rules=RuleNode(type="domain", name="math"),
    )


def coding_decision() -> Decision:
    return Decision(
        name="coding",
        priority=10,
        model_refs=[ModelRef("code-expert"), ModelRef("generalist")],
        rules=RuleNode(type="domain", name="coding"),
    )


def catch_all_decision() -> Decision:
    return Decision(
        name="general",
        priority=0,
        model_refs=[ModelRef("generalist")],
        rules=RuleNode(),  # empty root = catch-all
    )


def math_signals() -> SignalMatches:
    signals = SignalMatches()
    signals.domain_rules.append("math")
    signals.signal_confidences["domain:math"] = 0.88
    return signals


def coding_signals() -> SignalMatches:
    signals = SignalMatches()
    signals.domain_rules.append("coding")
    signals.signal_confidences["domain:coding"] = 0.77
    return signals


@pytest.fixture
def model_refs() -> list[ModelRef]:
    return make_model_refs()


@pytest.fixture
def model_params() -> dict[str, ModelParams]:
    return make_model_params()