"""Static selector: configuration scores per category/decision.

Faithful Python re-implementation of ``pkg/selection/static.go`` (commit
``d4ff85168b96634507330dc241bc424283b89361``).

* ``StaticConfig`` mirrors static.go L28-43 (``use_first_candidate`` default True,
  ``category_scores`` maps category → model → score).
* ``InitializeFromConfig`` / ``SetCategoryScore`` mirror static.go L72-99.
* ``Select`` mirrors static.go L102-165: a candidate scores 1.0 by default, the
  matched category's configured score wins when present, and
  ``use_first_candidate`` selects the first candidate when no configured score
  was found. ``CategoryName`` is preferred, falling back to ``DecisionName``.
"""

from __future__ import annotations

from .candidates import ModelRef
from .context import SelectionContext, SelectionResult, validate_selection_context
from .selector import AlgorithmTier, Selector, SelectionMethod


class StaticConfig:
    """Static selector configuration (static.go L28-43)."""

    def __init__(
        self,
        use_first_candidate: bool = True,
        category_scores: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.use_first_candidate = use_first_candidate
        self.category_scores = category_scores if category_scores is not None else {}


class Category:
    """A domain with per-model scores (consumed by ``InitializeFromConfig``).

    Mirrors the ``config.Category`` shape read by
    ``StaticSelector.InitializeFromConfig`` (static.go L72-88): ``name`` plus a
    list of ``(model, score)`` entries.
    """

    def __init__(self, name: str, model_scores: dict[str, float] | None = None) -> None:
        self.name = name
        self.model_scores = model_scores if model_scores is not None else {}


class StaticSelector(Selector):
    """Static model selection based on configuration scores (static.go L47-165)."""

    def __init__(self, cfg: StaticConfig | None = None) -> None:
        self.config = cfg if cfg is not None else StaticConfig()
        self.category_scores: dict[str, dict[str, float]] = dict(
            self.config.category_scores
        )

    def method(self) -> str:
        return SelectionMethod.STATIC

    def tier(self) -> str:
        return AlgorithmTier.SUPPORTED

    def initialize_from_config(self, categories: list[Category]) -> None:
        """Emit category → model → score from a category list (static.go L72-88)."""

        for category in categories:
            self.category_scores.setdefault(category.name, {}).update(
                category.model_scores
            )

    def set_category_score(self, category: str, model: str, score: float) -> None:
        self.category_scores.setdefault(category, {})[model] = score

    def select(self, sel_ctx: SelectionContext) -> SelectionResult:
        validate_selection_context(sel_ctx)

        all_scores: dict[str, float] = {}
        best_model: ModelRef | None = None
        best_score = 0.0
        found_configured_score = False

        category_scores = self.category_scores.get(sel_ctx.category_name)
        if not category_scores:
            category_scores = self.category_scores.get(sel_ctx.decision_name, {})

        for model in sel_ctx.candidate_models:
            score = 1.0
            cs = category_scores.get(model.model)
            if cs is not None:
                score = cs
                found_configured_score = True
            all_scores[model.model] = score
            if best_model is None or score > best_score:
                best_score = score
                best_model = model

        if best_model is None or (
            self.config.use_first_candidate and not found_configured_score
        ):
            best_model = sel_ctx.candidate_models[0]
            best_score = all_scores[best_model.model]

        reasoning = "Static selection from configuration"
        if sel_ctx.decision_name != "":
            reasoning = f"Static selection for category '{sel_ctx.decision_name}'"

        return SelectionResult(
            selected_model=best_model.model,
            selected_candidate=best_model,
            lora_name=best_model.lora_name,
            score=best_score,
            confidence=1.0,
            method=SelectionMethod.STATIC,
            tier=AlgorithmTier.SUPPORTED,
            reasoning=reasoning,
            all_scores=all_scores,
        )