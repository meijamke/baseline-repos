"""Static selector tests (pkg/selection/static.go).

The Go static selector assigns an unscored candidate the default ``1.0`` and
replaces it with the matched category's configured score when present
(static.go L124-131); ``use_first_candidate`` only forces the first candidate
when no configured score was found at all (static.go L142-145). These tests
mirror that exact behaviour, using scores ``> 1.0`` where a configured score
must beat the ``1.0`` default.
"""

from __future__ import annotations

from vllm_semantic_router_baseline import (
    Category,
    ModelRef,
    SelectionContext,
    StaticSelector,
)
from vllm_semantic_router_baseline.static import StaticConfig


def make_ctx(category="math", models=("math-expert", "generalist"), decision_name=""):
    return SelectionContext(
        category_name=category,
        decision_name=decision_name,
        candidate_models=[ModelRef(m) for m in models],
    )


def test_selects_highest_category_score():
    selector = StaticSelector()
    selector.initialize_from_config(
        [Category("math", {"math-expert": 0.95, "generalist": 0.55})]
    )
    result = selector.select(make_ctx())
    assert result.selected_model == "math-expert"
    assert result.score == 0.95
    assert result.confidence == 1.0
    assert result.all_scores == {"math-expert": 0.95, "generalist": 0.55}


def test_unscored_candidate_gets_default_one_float():
    selector = StaticSelector()
    result = selector.select(make_ctx())
    assert result.selected_model == "math-expert"
    assert result.score == 1.0
    assert result.all_scores == {"math-expert": 1.0, "generalist": 1.0}


def test_configured_score_beats_default_when_above_one():
    selector = StaticSelector(StaticConfig(use_first_candidate=False))
    selector.initialize_from_config([Category("math", {"generalist": 1.5})])
    result = selector.select(make_ctx())
    assert result.selected_model == "generalist"
    assert result.score == 1.5


def test_decision_name_fallback_when_no_category_name():
    selector = StaticSelector()
    selector.initialize_from_config([Category("math", {"generalist": 2.0})])
    ctx = make_ctx(category="", decision_name="math")
    result = selector.select(ctx)
    assert result.selected_model == "generalist"
    assert result.score == 2.0