"""Candidate model references and their scored ordering.

Faithful Python re-implementation of ``config.ModelRef`` and the ``CandidateScore`` /
``CandidateScores`` helpers of vllm-project/semantic-router, commit
``d4ff85168b96634507330dc241bc424283b89361``.

* ``ModelRef`` mirrors ``src/semantic-router/pkg/config/decision_config.go`` L252-261
  (``Model``, ``LoRAName``, ``Weight``, ``Rung`` and the inlined reasoning control).
* ``CandidateIdentity`` mirrors ``pkg/selection/candidate.go`` L16-34: identity is
  value-based, drops ``Rung`` and ``UseReasoning`` so a model held from one decision
  is the same candidate on another's.
* ``CandidateScores.Best`` / ``Diagnostics`` / ``Get`` mirror
  ``pkg/selection/candidate.go`` L44-101: ``Best`` is a winner reduction that
  preserves input order for ties and skips NaN/Inf scores.
* ``ScoreDirection`` mirrors ``pkg/selection/candidate.go`` L46-51.

Fidelity boundary: Go uses pointers and ``math/rand/v2``; the identity rules and
score semantics are reproduced exactly, but Go's pointer-based defensive copies
degrade to immutable dataclasses here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


# ── ModelRef ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelRef:
    """One candidate model endpoint.

    Mirrors ``config.ModelRef`` (decision_config.go L252-261). ``model`` is the
    upstream route key (the Envoy route header value), ``lora_name`` an optional
    LoRA adapter alias, ``weight`` the candidate's ladder/priority weight,
    ``rung`` its step on a decision's ladder, and ``use_reasoning`` /
    ``reasoning_effort`` its reasoning setting.
    """

    model: str
    lora_name: str = ""
    weight: float = 0.0
    rung: int = 0
    use_reasoning: bool | None = None
    reasoning_effort: str = ""

    def __post_init__(self) -> None:
        # Mirrors CandidateIdentity (candidate.go L29): a rung is where a
        # decision places the candidate, not part of the candidate's identity.
        if not self.model.strip():
            raise ValueError("candidate model name is required")


def candidate_identity(ref: ModelRef) -> tuple:
    """Value identity of a candidate, dropping ``rung`` and ``use_reasoning``.

    Mirrors ``CandidateIdentity`` in candidate.go L21-34. ``use_reasoning`` is
    folded into a ``1``/``2`` discriminator and then dropped, so two copies that
    differ only in rung or reasoning collapse to one candidate identity.
    """

    reasoning = 0
    if ref.use_reasoning is not None:
        reasoning = 2 if ref.use_reasoning else 1
    return (ref.model, ref.lora_name, ref.weight, reasoning)


# ── Score direction ─────────────────────────────────────────────────────────


class ScoreDirection(Enum):
    """Whether a higher or lower score is better (candidate.go L46-51)."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


# ── Candidate scores ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CandidateScore:
    """One candidate's score plus optional benchmark evidence.

    Mirrors ``selection.CandidateScore`` (candidate.go L38-42). ``evidence`` is
    the benchmark contribution only, never attached to learned-only scores.
    """

    candidate: ModelRef
    score: float
    evidence: object | None = None


class CandidateScores:
    """An ordered list of per-candidate scores (candidate.go L44-101).

    The list is a small routing pool; lookups are linear as in the Go source
    (the upstream comment notes this is a deliberate trade-off).
    """

    def __init__(self, rows: list[CandidateScore] | None = None) -> None:
        self._rows: list[CandidateScore] = list(rows or [])

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, index: int) -> CandidateScore:
        return self._rows[index]

    def get(self, ref: ModelRef) -> float | None:
        """Score for an exact candidate, or ``None`` (candidate.go L54-62)."""

        target = candidate_identity(ref)
        for row in self._rows:
            if candidate_identity(row.candidate) == target:
                return row.score
        return None

    def best(self, direction: ScoreDirection, coverage: bool = False) -> int:
        """Index of the best candidate, preserving input order for ties.

        Mirrors ``CandidateScores.Best`` (candidate.go L66-88): a winner
        reduction, never a sort comparator; NaN/Inf scores are skipped so
        incomparable evidence can never become an ordering key.
        """

        best = -1
        for i, row in enumerate(self._rows):
            if math.isnan(row.score) or math.isinf(row.score):
                continue
            if best < 0:
                best = i
                continue
            left = row.score
            right = self._rows[best].score
            if direction is ScoreDirection.LOWER_IS_BETTER:
                left, right = -left, -right
            if left > right:
                best = i
        return best

    def diagnostics(self) -> dict[str, float]:
        """Model-keyed presentation projection (candidate.go L91-101).

        Never read back to rank candidates; duplicates are kept per candidate.
        """

        return {row.candidate.model: row.score for row in self._rows}

    def order_candidates(self, refs: list[ModelRef]) -> list[ModelRef]:
        """Order ``refs`` by descending score, appending un-scored refs last.

        Mirrors ``OrderCandidates`` (candidate.go L135-162).
        """

        ranked: set = set()
        ordered: list[ModelRef] = []
        rows = CandidateScores(self._rows)
        while True:
            winner = rows.best(ScoreDirection.HIGHER_IS_BETTER, coverage=True)
            if winner < 0:
                break
            ref = rows[winner].candidate
            ident = candidate_identity(ref)
            if ident not in ranked:
                ordered.append(ref)
                ranked.add(ident)
            del rows._rows[winner]
        for ref in refs:
            if candidate_identity(ref) not in ranked:
                ordered.append(ref)
        return ordered