"""Deterministic cost-quality arm selection.

Faithful replica of ``weave-os/router``'s "Go selection" layer, commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

Source reference
----------------
``internal/router/hmm/selection/selection.go``

- :func:`arm_order`: lines 26-36.
- :func:`select_groups` (``selectGroups``): lines 141-188.
- :func:`arm_scores` (``Scores``): lines 190-205.
- :func:`effective_alpha` (``EffectiveAlpha``): lines 207-215.
- :func:`preference_order` (``preferenceOrder``): lines 217-259.
- :func:`lead_with` (``leadWith``): lines 305-317.
- :func:`preference_ranks`: lines 319-327.
- :func:`harness_list` (``harnessList``): lines 329-334.
- :func:`vendor_rank` (``vendorRank``): lines 336-344.

``internal/router/hmm/selection/selector.go``

- :func:`classifier_groups` (``classifierGroups``): lines 164-193.
- :func:`eligible_order` (``eligibleOrder``): lines 195-203.

``docs/HMM_GO_SELECTION.md``

- The cost-quality formula ``alpha*WII - (1-alpha)*WPI``: line 56.
- The user-facing neutral dial value ``0.70``: line 57.

Fidelity note: this module is a line-for-line port of the deterministic
selection core (the part the Go router owns). The ML *classification* that
produces the band probabilities is kept in a sidecar upstream and is out of
scope here: see :mod:`weave_router.classifier`.
"""

from __future__ import annotations

import math
from functools import cmp_to_key
from typing import Iterable, Optional

from . import escalation, effort
from .roster import Cluster, Roster

# ---------------------------------------------------------------------------
# Arm ordering
# ---------------------------------------------------------------------------


def arm_order(cluster: Cluster, harness: str) -> tuple[list[str], bool]:
    """Return the harness-specific arm order for a cluster.

    Port of ``ArmOrder`` (``selection.go:26-36``). Tries the exact harness,
    then the ``-`` -> ``_`` normalized harness, then the cluster default
    ``arms`` list. Returns ``(order, harness_specific)``.
    """
    if harness in cluster.arms_by_harness and cluster.arms_by_harness[harness]:
        return cluster.arms_by_harness[harness], True
    normalized = harness.replace("-", "_")
    if normalized in cluster.arms_by_harness and cluster.arms_by_harness[normalized]:
        return cluster.arms_by_harness[normalized], True
    return cluster.arms, False


def harness_list(values: dict[str, list[str]], harness: str) -> list[str]:
    """Harness-specific list lookup (``harnessList``, ``selection.go:329-334``)."""
    if harness in values and values[harness]:
        return values[harness]
    return values.get(harness.replace("-", "_"), [])


def vendor_rank(arm: str, preferred_vendors: list[str]) -> int:
    """Rank by whether the arm's vendor is preferred (``vendorRank``)."""
    vendor = arm.split("/", 1)[0]
    for index, candidate in enumerate(preferred_vendors):
        if vendor == candidate:
            return index
    return len(preferred_vendors)


def lead_with(order: list[str], arm: str) -> list[str]:
    """Move ``arm`` to the front (``leadWith``, ``selection.go:305-317``)."""
    if arm == "":
        return order
    led = [arm]
    led.extend(member for member in order if member != arm)
    return led


def preference_ranks(models: list[str]) -> dict[str, int]:
    """First-seen rank per model (``preferenceRanks``, ``selection.go:319-327``)."""
    ranks: dict[str, int] = {}
    for rank, model in enumerate(models):
        if model not in ranks:
            ranks[model] = rank
    return ranks


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def effective_alpha(roster: Roster, label: str, quality_bias: float) -> float:
    """Map the user-facing 0..1 quality dial to the per-band ``alpha``.

    Port of ``EffectiveAlpha`` (``selection.go:207-215``):

    * clamp ``quality_bias`` to ``[0, 1]``;
    * below the neutral point interpolate ``[AlphaMin, Alpha]``;
    * above it interpolate ``[Alpha, AlphaMax]``.
    """
    ranking = roster.ranking
    quality_bias = max(0.0, min(1.0, float(quality_bias)))
    neutral = ranking.quality_bias_neutral
    default_alpha = ranking.alpha[label]
    if quality_bias <= neutral:
        return ranking.alpha_min[label] + (default_alpha - ranking.alpha_min[label]) * (quality_bias / neutral)
    return default_alpha + (ranking.alpha_max[label] - default_alpha) * ((quality_bias - neutral) / (1 - neutral))


def arm_scores(roster: Roster, label: str, cluster: Cluster, quality_bias: Optional[float]) -> dict[str, float]:
    """Per-arm scores in a cluster (``Scores``, ``selection.go:190-205``).

    When the dial is unset or exactly neutral (or the roster is not dynamic),
    the static ``arm_scores`` map is returned verbatim; otherwise each arm is
    scored ``alpha * WII - (1-alpha) * WPI`` -- quality weighted by ``alpha``
    minus price weighted by ``1-alpha``.
    """
    neutral = roster.ranking.quality_bias_neutral
    if quality_bias is None or quality_bias == neutral or not roster.is_dynamic:
        return dict(cluster.arm_scores)
    alpha = effective_alpha(roster, label, quality_bias)
    scores: dict[str, float] = {}
    for arm, indices in cluster.arm_indices.items():
        scores[arm] = alpha * indices.wii - (1 - alpha) * indices.wpi
    return scores


def preference_order(
    roster: Roster,
    cluster: Cluster,
    harness: str,
    order: list[str],
    quality_bias: Optional[float],
    has_preference_inputs: bool,
    scores: dict[str, float],
) -> list[str]:
    """Re-rank a cluster's arms by pins, vendor priority, then score.

    Port of ``preferenceOrder`` (``selection.go:217-259``). When the dial is
    neutral/unset (and there are no preferred models) the roster's generated
    order is used byte-for-byte. Otherwise arms are stably sorted by:

    1. being manually pinned (harness-``*`` pins first, then harness pins, by
       pin index),
    2. preferred-vendor rank,
    3. score descending (scored arms before unscored),
    4. original position (tie-break).
    """
    has_pins = (
        quality_bias is not None
        and quality_bias != roster.ranking.quality_bias_neutral
        and roster.is_dynamic
    ) or has_preference_inputs
    if not has_pins:
        return list(order)

    pins: list[str] = list(cluster.manual_pins_by_harness.get("*", []))
    pins.extend(harness_list(cluster.manual_pins_by_harness, harness))
    preferred_vendors = harness_list(cluster.preferred_vendors_by_harness, harness)

    pin_position: dict[str, int] = {}
    for index, arm in enumerate(pins):
        pin_position[arm] = index
    positions: dict[str, int] = {}
    for index, arm in enumerate(order):
        positions[arm] = index

    def compare(left: str, right: str) -> int:
        left_pinned = left in pin_position
        right_pinned = right in pin_position
        if left_pinned != right_pinned:
            return -1 if left_pinned else 1
        if left_pinned:
            if pin_position[left] != pin_position[right]:
                return -1 if pin_position[left] < pin_position[right] else 1
        left_vendor = vendor_rank(left, preferred_vendors)
        right_vendor = vendor_rank(right, preferred_vendors)
        if left_vendor != right_vendor:
            return -1 if left_vendor < right_vendor else 1
        left_scored = left in scores
        right_scored = right in scores
        if left_scored != right_scored:
            return -1 if left_scored else 1
        if left_scored:
            if scores[left] != scores[right]:
                return -1 if scores[left] > scores[right] else 1
        return -1 if positions[left] < positions[right] else 1

    ranked = list(order)
    return sorted(ranked, key=cmp_to_key(compare))


def scores_with_preference_bonus(
    roster: Roster,
    cluster: Cluster,
    scores: dict[str, float],
    preferred_models: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """Apply the rank-decaying preferred-model bonus to scores.

    Simplified port of ``scoresWithDomainPreferences``
    (``selection.go:261-303``) with the task-domain correction omitted (that
    term needs the proprietary domain profile, which is not public). Returns
    ``(final_scores, base_scores)`` where ``final = base + bonus``.
    """
    bonus = roster.preferred_model_bonus
    ranks = preference_ranks(preferred_models)
    base = dict(scores)
    final = dict(scores)
    for arm, score in scores.items():
        base_id, _ = effort.split_effort(arm)
        catalog_id = base_id  # no public catalog alias table in this replica
        if catalog_id in ranks:
            final[arm] = score + bonus / (ranks[catalog_id] + 1)
    return final, base


# ---------------------------------------------------------------------------
# Classifier groups and ranked fallback
# ---------------------------------------------------------------------------


def classifier_groups(class_order: list[str], class_probabilities: dict[str, float]) -> list[str]:
    """Validate classifier output and return bands ordered by probability desc.

    Port of ``classifierGroups`` (``selector.go:164-193``). Rejects empty
    order, missing/duplicate/invalid labels, non-finite or out-of-range
    probabilities and totals that drift from ``1.0`` by more than ``1e-6``.
    """
    if not class_order or len(class_probabilities) != len(class_order):
        raise ValueError("classifier returned an incomplete class contract")
    rank: dict[str, int] = {}
    total = 0.0
    for index, label in enumerate(class_order):
        if label not in class_probabilities or class_order.count(label) > 1:
            raise ValueError(f"classifier returned duplicate class {label!r}")
        probability = class_probabilities[label]
        if (
            label == ""
            or math.isnan(probability)
            or math.isinf(probability)
            or probability < 0
            or probability > 1
        ):
            raise ValueError(f"classifier returned invalid probability for {label!r}")
        rank[label] = index
        total += probability
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"classifier probabilities sum to {total:.9f}")
    return sorted(class_order, key=lambda label: (-class_probabilities[label], rank[label]))


def eligible_order(order: list[str], candidates: set[str]) -> list[str]:
    """Filter an arm order to arms whose base id is a candidate.

    Port of ``eligibleOrder`` (``selector.go:195-203``).
    """
    eligible: list[str] = []
    for arm in order:
        base_id, _ = effort.split_effort(arm)
        if base_id in candidates:
            eligible.append(arm)
    return eligible


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


class SelectionPick:
    """Result of one selection: the chosen band and arm."""

    def __init__(self, group: str, arm: str, fallback_depth: int, harness_order: bool):
        self.group = group
        self.arm = arm
        self.fallback_depth = fallback_depth
        self.harness_order = harness_order

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SelectionPick(group={self.group!r}, arm={self.arm!r}, fallback_depth={self.fallback_depth})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SelectionPick):
            return NotImplemented
        return (
            self.group == other.group
            and self.arm == other.arm
            and self.fallback_depth == other.fallback_depth
            and self.harness_order == other.harness_order
        )


class NoEligibleArm(Exception):
    """No arm in any ranked band was eligible (``policy.ErrNoEligibleArm``)."""


def select_groups(
    roster: Roster,
    groups: list[str],
    harness: str,
    candidates: set[str],
    quality_bias: Optional[float],
    preferred_models: Optional[list[str]] = None,
    subscription_ladder_provider: str = "",
    minimum_group: Optional[str] = None,
    preferred_roster_id: Optional[str] = None,
) -> tuple[Optional[SelectionPick], dict[str, dict[str, float]], dict[str, list[str]]]:
    """Walk ranked bands and pick the first eligible arm.

    Port of ``selectGroups`` (``selection.go:141-188``) plus the
    ``unscorableGroups`` minimum-group/preferred-id handling
    (``selector.go:130-162``). Returns ``(pick | None, scores_by_group,
    orders_by_group)``; ``None`` pick means no eligible arm anywhere.
    """
    preferred_models = preferred_models or []
    has_preference_inputs = len(preferred_models) > 0

    # Minimum-group floor: drop lower-ranked bands (unscorableGroups).
    if minimum_group is not None and escalation.rank(minimum_group) < 0:
        raise NoEligibleArm(f"unknown minimum group {minimum_group!r}")
    ranked_groups: list[str] = []
    for group in groups:
        if minimum_group is not None and escalation.rank(group) < escalation.rank(minimum_group):
            continue
        ranked_groups.append(group)
    # Preferred roster id bubbles its band to the front (unscorableGroups).
    if preferred_roster_id is not None:
        for index, group in enumerate(ranked_groups):
            cluster = roster.clusters.get(group)
            if cluster is None:
                continue
            for arm in cluster.arms:
                base_id, _ = effort.split_effort(arm)
                if base_id == preferred_roster_id:
                    ranked_groups = [group] + ranked_groups[:index] + ranked_groups[index + 1 :]
                    break
            else:
                continue
            break

    scores_by_group: dict[str, dict[str, float]] = {}
    orders_by_group: dict[str, list[str]] = {}
    for group in ranked_groups:
        cluster = roster.clusters.get(group)
        if cluster is None:
            continue
        scores = arm_scores(roster, group, cluster, quality_bias)
        if preferred_models:
            scores, _ = scores_with_preference_bonus(roster, cluster, scores, preferred_models)
        scores_by_group[group] = scores
        order, _ = arm_order(cluster, harness)
        order = preference_order(roster, cluster, harness, order, quality_bias, has_preference_inputs, scores)
        ladder = roster.subscription_ladders.get(subscription_ladder_provider, {})
        orders_by_group[group] = lead_with(order, ladder.get(group, ""))

    depth = 0
    for group in ranked_groups:
        cluster = roster.clusters.get(group)
        if cluster is None:
            depth += 1
            continue
        _, harness_specific = arm_order(cluster, harness)
        for arm in orders_by_group[group]:
            base_id, _ = effort.split_effort(arm)
            if base_id in candidates:
                return SelectionPick(group, arm, depth, harness_specific), scores_by_group, orders_by_group
        depth += 1
    return None, scores_by_group, orders_by_group