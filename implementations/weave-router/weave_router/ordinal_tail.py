"""Ordinal tail-probability statistic.

Faithful replica of ``weave-os/router``, commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

Source reference
----------------
``internal/routingpolicy/ordinal_tail_shadow.go``

- :func:`normalize_ordinal_group` (``normalizeOrdinalGroup``): lines 25-38.
- :func:`ordinal_mass_by_rank` (``ordinalMassByRank``): lines 40-64.
- ``sumTailAbove``: lines 70-76.
- ``sumTailUpTo``: lines 78-84.
- :func:`compute_ordinal_tail_shadow` (``ComputeOrdinalTailShadow``): lines 86-119.

``docs/HMM_GO_SELECTION.md``

- Motivation and the two worked examples (``medium``/``high`` pins): lines 217-266.

This is the *analysis* statistic behind the upstream cost gate's max-probability
threshold: ``upper_tail_prob = P(Y > pin_band)`` and, when the candidate band
sits below the pin, ``candidate_lower_tail_prob = P(Y <= candidate_band)``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional

from . import escalation


def normalize_ordinal_group(raw: str) -> str:
    """Map legacy/alias band labels to the canonical four (``normalizeOrdinalGroup``).

    ``fast``/``explore`` -> ``low``, ``balanced`` -> ``medium``; other known
    bands pass through; unknown labels yield ``""``.
    """
    normalized = raw.strip().lower()
    if normalized in ("fast", "explore"):
        return escalation.LOW
    if normalized == "balanced":
        return escalation.MEDIUM
    if escalation.rank(normalized) in (0, 1, 2, 3):
        return normalized
    return ""


def ordinal_mass_by_rank(probs: dict[str, float]) -> Optional[list[float]]:
    """Accumulate classifier probability mass into the four band ranks.

    Port of ``ordinalMassByRank`` (``ordinal_tail_shadow.go:40-64``). Returns
    ``None`` when the probabilities are invalid (non-finite, out of range,
    unknown labels, or a total drifting from ``1.0`` by more than ``1e-5``).
    """
    mass = [0.0, 0.0, 0.0, 0.0]
    if not probs:
        return None
    total = 0.0
    for raw_label, p in probs.items():
        if math.isnan(p) or math.isinf(p) or p < 0 or p > 1:
            return None
        rank = escalation.rank(normalize_ordinal_group(raw_label))
        if rank < 0:
            return None
        mass[rank] += p
        total += p
    if total <= 0 or abs(total - 1.0) > 1e-5:
        return None
    return [m / total for m in mass]


def sum_tail_above(mass: list[float], rank: int) -> float:
    """``sumTailAbove``: sum of mass strictly above ``rank``, clamped to unit."""
    return min(1.0, max(0.0, sum(mass[rank + 1 :])))


def sum_tail_up_to(mass: list[float], rank: int) -> float:
    """``sumTailUpTo``: sum of mass up to and including ``rank``, clamped."""
    return min(1.0, max(0.0, sum(mass[: rank + 1])))


@dataclasses.dataclass
class OrdinalTailShadow:
    """``OrdinalTailShadow`` (``ordinal_tail_shadow.go:14-23``)."""

    computed: bool = False
    pin_policy_group: str = ""
    candidate_policy_group: str = ""
    classifier_predicted_label: str = ""
    classifier_candidate_group_mismatch: bool = False
    upper_tail_prob: float = 0.0
    lower_tail_computed: bool = False
    candidate_lower_tail_prob: float = 0.0


def compute_ordinal_tail_shadow(
    stay_pin_model: str,
    pin_policy_group: str,
    fresh_policy_group: str,
    classifier_predicted_label: str,
    classifier_probabilities: dict[str, float],
) -> OrdinalTailShadow:
    """Compute the ordinal tail statistic for one turn.

    Port of ``ComputeOrdinalTailShadow`` (``ordinal_tail_shadow.go:86-119``).
    A missing pin model, unknown pin band or invalid probability map makes the
    result ``computed=False`` (the upstream stores ``NULL``).
    """
    if stay_pin_model == "":
        return OrdinalTailShadow()
    pin_group = normalize_ordinal_group(pin_policy_group)
    pin_rank = escalation.rank(pin_group)
    if pin_rank < 0:
        return OrdinalTailShadow()
    mass = ordinal_mass_by_rank(classifier_probabilities)
    if mass is None:
        return OrdinalTailShadow()
    upper_tail = sum_tail_above(mass, pin_rank)
    cand_group = normalize_ordinal_group(fresh_policy_group)
    cand_rank = escalation.rank(cand_group)
    predicted_group = normalize_ordinal_group(classifier_predicted_label)
    mismatch = cand_group != "" and predicted_group != "" and cand_group != predicted_group
    lower_computed = 0 <= cand_rank < pin_rank
    lower_tail = sum_tail_up_to(mass, cand_rank) if lower_computed else 0.0
    return OrdinalTailShadow(
        computed=True,
        pin_policy_group=pin_group,
        candidate_policy_group=cand_group,
        classifier_predicted_label=predicted_group,
        classifier_candidate_group_mismatch=mismatch,
        upper_tail_prob=upper_tail,
        lower_tail_computed=lower_computed,
        candidate_lower_tail_prob=lower_tail,
    )