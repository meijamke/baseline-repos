"""Selection context and result: the decision layer's input/output contract.

Faithful Python re-implementation of ``pkg/selection`` types of
vllm-project/semantic-router, commit ``d4ff85168b96634507330dc241bc424283b89361``.

* ``SelectionContext`` mirrors ``pkg/selection/selector.go`` L97-152 (the fields
  selectors read: ``query``, ``conversation_history``, ``decision_name``,
  ``recipe_name``, ``category_name``, ``candidate_models``, ``input_tokens``,
  ``expected_output_tokens``, ``user_id`` / ``session_id``).
* ``SelectionResult`` mirrors ``selector.go`` L173-219 (``selected_model``,
  ``selected_candidate``, ``lora_name``, ``score``, ``confidence``, ``method``,
  ``tier``, ``reasoning``, ``eligible_models``, ``candidate_scores``,
  ``score_direction``, ``all_scores``).
* ``ValidateSelectionContext`` mirrors ``selection_context.go`` L31-44.
* ``ValidateSelectionResult`` / ``ResolveSelectionCandidate`` mirror
  ``selection_result.go`` L37-76.

Fidelity boundary: Go carries ``context.Context`` and provider-rendered budgets
(``CandidateDemands``) as separate structs; the offline baseline drops the Go
context plumbing and represents candidate demands as an optional dict, without
changing the selection decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .candidates import CandidateScores, ModelRef, ScoreDirection, candidate_identity

# Validation errors (selection_context.go L25-29 / selection_result.go L27-33).
ERR_SELECTION_CONTEXT_REQUIRED = "selection context is required"
ERR_CANDIDATE_MODELS_REQUIRED = "no candidate models provided"
ERR_CANDIDATE_MODEL_NAME_MISSING = "candidate model name is required"
ERR_SELECTION_RESULT_REQUIRED = "selection result is required"
ERR_SELECTED_MODEL_REQUIRED = "selected model is required"
ERR_SELECTED_MODEL_NOT_CANDIDATE = "selected model must reference a candidate model"
ERR_NO_ELIGIBLE_CANDIDATES = "selection policy rejected all candidates"


class SelectionError(ValueError):
    """A selection context/result contract violation."""


@dataclass
class SelectionContext:
    """Context for a model-selection decision (selector.go L97-152)."""

    query: str = ""
    conversation_history: list[str] = field(default_factory=list)
    decision_name: str = ""
    recipe_name: str = ""
    category_name: str = ""
    candidate_models: list[ModelRef] = field(default_factory=list)
    candidate_demands: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    expected_output_tokens: int = 0
    user_id: str = ""
    session_id: str = ""


@dataclass
class SelectionResult:
    """The result of a model-selection decision (selector.go L173-219)."""

    selected_model: str = ""
    selected_candidate: ModelRef | None = None
    lora_name: str = ""
    score: float = 0.0
    confidence: float = 0.0
    method: str = ""
    tier: str = ""
    reasoning: str = ""
    eligible_models: list[ModelRef] = field(default_factory=list)
    candidate_scores: CandidateScores | None = None
    score_direction: ScoreDirection = ScoreDirection.HIGHER_IS_BETTER
    all_scores: dict[str, float] = field(default_factory=dict)

    def with_candidate(self, ref: ModelRef) -> "SelectionResult":
        """Return a copy whose selected candidate is ``ref`` (candidate.go L164-173)."""

        result = SelectionResult(**{k: v for k, v in self.__dict__.items()})
        result.selected_candidate = ref
        result.selected_model = ref.model
        result.lora_name = ref.lora_name
        return result

    def with_scores(self, scores: CandidateScores) -> "SelectionResult":
        """Return a copy carrying per-candidate scores (candidate.go L175-180)."""

        result = SelectionResult(**{k: v for k, v in self.__dict__.items()})
        result.candidate_scores = CandidateScores(list(scores))
        result.all_scores = scores.diagnostics()
        return result

    def scores_for(self, refs: list[ModelRef]) -> CandidateScores:
        """Typed scores for ``refs`` (candidate.go L107-133)."""

        if self.candidate_scores is not None:
            allowed = {candidate_identity(r) for r in refs}
            return CandidateScores(
                [
                    row
                    for row in self.candidate_scores
                    if candidate_identity(row.candidate) in allowed
                ]
            )
        out: list = []
        for ref in refs:
            score = self.all_scores.get(ref.model)
            if score is not None:
                from .candidates import CandidateScore

                out.append(CandidateScore(candidate=ref, score=score))
            elif (
                self.selected_candidate is not None
                and candidate_identity(self.selected_candidate) == candidate_identity(ref)
            ):
                from .candidates import CandidateScore

                out.append(CandidateScore(candidate=ref, score=self.score))
        return CandidateScores(out)

    def order_candidates(self, refs: list[ModelRef]) -> list[ModelRef]:
        """Order ``refs`` by this result's scores (candidate.go L135-162)."""

        if self.method == "random":
            import random

            ordered = list(refs)
            random.shuffle(ordered)
            return ordered
        return self.scores_for(refs).order_candidates(refs)


def validate_selection_context(sel_ctx: SelectionContext | None) -> None:
    """Check the common public selector input contract (selection_context.go L31-44)."""

    if sel_ctx is None:
        raise SelectionError(ERR_SELECTION_CONTEXT_REQUIRED)
    if len(sel_ctx.candidate_models) == 0:
        raise SelectionError(ERR_CANDIDATE_MODELS_REQUIRED)
    for i, model_ref in enumerate(sel_ctx.candidate_models):
        if not model_ref.model.strip():
            raise SelectionError(f"{ERR_CANDIDATE_MODEL_NAME_MISSING}: candidate_models[{i}]")


def resolve_selection_candidate(
    sel_ctx: SelectionContext, result: SelectionResult | None
) -> ModelRef:
    """Resolve the exact selected candidate (selection_result.go L44-76)."""

    validate_selection_context(sel_ctx)
    if result is None:
        raise SelectionError(ERR_SELECTION_RESULT_REQUIRED)
    selected_model = result.selected_model.strip()
    if selected_model == "":
        raise SelectionError(ERR_SELECTED_MODEL_REQUIRED)
    if result.selected_candidate is not None:
        candidate = result.selected_candidate
        if selected_model != candidate.model and (
            candidate.lora_name == "" or selected_model != candidate.lora_name
        ):
            raise SelectionError(
                f"{ERR_SELECTED_MODEL_NOT_CANDIDATE}: {result.selected_model!r} does not match selected candidate"
            )
        for model_ref in sel_ctx.candidate_models:
            if candidate_identity(model_ref) == candidate_identity(candidate):
                return result.with_candidate(model_ref).selected_candidate
        raise SelectionError(
            f"{ERR_SELECTED_MODEL_NOT_CANDIDATE}: selected candidate is not declared"
        )
    candidate = _candidate_for_model(sel_ctx.candidate_models, selected_model, None)
    if candidate is not None:
        return candidate
    for ref in sel_ctx.candidate_models:
        if ref.model == selected_model or (
            ref.lora_name != "" and ref.lora_name == selected_model
        ):
            raise SelectionError(
                f"{ERR_NO_ELIGIBLE_CANDIDATES}: ambiguous candidate {selected_model!r} requires an exact ModelRef"
            )
    raise SelectionError(f"{ERR_SELECTED_MODEL_NOT_CANDIDATE}: {selected_model!r}")


def validate_selection_result(
    sel_ctx: SelectionContext, result: SelectionResult | None
) -> None:
    """Check the common public selector output contract (selection_result.go L37-40)."""

    resolve_selection_candidate(sel_ctx, result)


def _candidate_for_model(
    refs: list[ModelRef], model: str, preferred: ModelRef | None
) -> ModelRef | None:
    """Resolve a legacy/session model identity only when unique (candidate.go L205-234)."""

    if model == "":
        return None
    if preferred is not None and (preferred.model == model or preferred.lora_name == model):
        for ref in refs:
            if candidate_identity(ref) == candidate_identity(preferred):
                return ref
    exact_model = any(ref.model == model for ref in refs)
    found: ModelRef | None = None
    for ref in refs:
        if exact_model and ref.model != model:
            continue
        if ref.model != model and (ref.lora_name == "" or ref.lora_name != model):
            continue
        if found is not None and candidate_identity(found) != candidate_identity(ref):
            return None
        found = ref
    return found
