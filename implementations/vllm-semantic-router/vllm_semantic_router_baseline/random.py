"""Random selector: uniform choice among eligible candidates.

Faithful Python re-implementation of ``pkg/selection/random.go`` (commit
``d4ff85168b96634507330dc241bc424283b89361``).

* ``RandomSelector.Select`` mirrors random.go L32-57: draw one candidate
  uniformly, assign every candidate the equal slot score ``1 / n``, and report
  that same value as confidence. Eligibility and fallback stay in the shared
  pipeline, never here (the Go comment at random.go L10-11).
"""

from __future__ import annotations

import random

from .candidates import CandidateScore, CandidateScores
from .context import SelectionContext, SelectionResult, validate_selection_context
from .selector import AlgorithmTier, Selector, SelectionMethod


class RandomSelector(Selector):
    """Picks uniformly from the candidates it is given (random.go L12-57)."""

    def __init__(self, rng: random.Random | None = None) -> None:
        # Production has no seed knob; rng is only for tests (random.go L13-14).
        self._rng = rng if rng is not None else random.Random()

    def method(self) -> str:
        return SelectionMethod.RANDOM

    def tier(self) -> str:
        return AlgorithmTier.SUPPORTED

    def external_dependencies(self) -> list:
        return []

    def select(self, sel_ctx: SelectionContext) -> SelectionResult:
        validate_selection_context(sel_ctx)
        candidates = sel_ctx.candidate_models
        chosen = candidates[self._rng.randrange(len(candidates))]

        # Each ModelRef is one equal slot (random.go L40-46).
        score = 1.0 / len(candidates)
        scores = CandidateScores(
            [CandidateScore(candidate=c, score=score) for c in candidates]
        )

        result = SelectionResult(
            score=score,
            confidence=score,
            method=SelectionMethod.RANDOM,
            reasoning="uniform random selection among eligible candidates",
        )
        return result.with_scores(scores).with_candidate(chosen)