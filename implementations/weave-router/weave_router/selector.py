"""High-level deterministic selector (classifier facts -> chosen arm).

Faithful replica of ``weave-os/router``'s ``selector.Selector``, commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

Source reference
----------------
``internal/router/hmm/selection/selector.go``

- ``Selector``/``SelectorWithDomainEvidence``: lines 30-128.
- ``unscorableGroups``: lines 130-162.
- ``classifierGroups``: lines 164-193.
- ``eligibleOrder``: lines 195-203.

This is the *second half* of the router. To route a full turn the caller needs
classifier facts (``class_order`` + ``class_probabilities``); to obtain those
offline from a raw prompt, see :class:`weave_router.classifier.HeuristicClassifier`,
which is a clearly-labelled stand-in for the upstream ML sidecar.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from . import escalation, selection
from .roster import Roster


@dataclasses.dataclass
class SelectionInput:
    """Classifier facts plus request constraints (``policy.SelectionInput``).

    ``candidate_roster_ids`` are the *eligible* arm base ids (already filtered
    by the serving layer upstream); ``class_order``/``class_probabilities`` are
    the classifier's band contract.
    """

    class_order: list[str]
    class_probabilities: dict[str, float]
    candidate_roster_ids: list[str]
    predicted_label: Optional[str] = None
    quality_bias: Optional[float] = None
    harness: str = ""
    forced_group: Optional[str] = None
    preferred_models: Optional[list[str]] = None
    subscription_providers: Optional[list[str]] = None
    unscorable: bool = False
    minimum_group: Optional[str] = None
    preferred_roster_id: Optional[str] = None


@dataclasses.dataclass
class FallbackGroup:
    """A ranked band's fallback view (``policy.PreviewGroup``)."""

    group: str
    probability: Optional[float]
    roster_arms: list[str]
    eligible_arms: list[str]


@dataclasses.dataclass
class SelectionPick:
    """The chosen band and arm plus ordering evidence."""

    group: str
    arm: str
    fallback_depth: int
    arm_scores_by_group: dict[str, dict[str, float]]
    ranked_fallback: list[FallbackGroup]
    effective_orders: dict[str, list[str]]
    effective_alpha: Optional[float] = None
    baseline_group: Optional[str] = None  # band the classifier would argmax onto

    @property
    def chosen_score(self) -> Optional[float]:
        """Score of the chosen arm within its band, if known."""
        scores = self.arm_scores_by_group.get(self.group, {})
        return scores.get(self.arm)


class Selector:
    """Deterministic within-cluster selection (``selector.Selector``)."""

    def __init__(self, roster: Roster):
        self._roster = roster

    def select(self, input_: SelectionInput) -> SelectionPick:
        roster = self._roster

        if input_.unscorable:
            ranked_groups = roster.class_order if roster.class_order else sorted(roster.clusters)
        else:
            ranked_groups = selection.classifier_groups(input_.class_order, input_.class_probabilities)

        if input_.forced_group is not None:
            if input_.forced_group not in roster.clusters:
                raise selection.NoEligibleArm(f"forced group {input_.forced_group!r} is absent from policy")
            ranked_groups = [input_.forced_group]

        candidates = set(input_.candidate_roster_ids)

        pick, scores_by_group, orders_by_group = selection.select_groups(
            roster,
            ranked_groups,
            input_.harness,
            candidates,
            input_.quality_bias,
            preferred_models=input_.preferred_models or [],
            minimum_group=input_.minimum_group if input_.unscorable else None,
            preferred_roster_id=input_.preferred_roster_id if input_.unscorable else None,
        )
        if pick is None:
            raise selection.NoEligibleArm("no eligible arm in any ranked group")

        fallback: list[FallbackGroup] = []
        for label in ranked_groups:
            cluster = roster.clusters.get(label)
            if cluster is None:
                fallback.append(FallbackGroup(label, input_.class_probabilities.get(label), [], []))
                continue
            order = orders_by_group.get(label, list(cluster.arms))
            fallback.append(
                FallbackGroup(
                    label,
                    input_.class_probabilities.get(label),
                    list(cluster.arms),
                    selection.eligible_order(order, candidates),
                )
            )

        effective_alpha = None
        if input_.quality_bias is not None:
            effective_alpha = selection.effective_alpha(roster, pick.group, input_.quality_bias)

        # The argmax band is the first of classifierGroups; it may differ from
        # the chosen band when that band had no eligible arm (roster fallback).
        baseline_group = ranked_groups[0] if ranked_groups else None

        return SelectionPick(
            group=pick.group,
            arm=pick.arm,
            fallback_depth=pick.fallback_depth,
            arm_scores_by_group=scores_by_group,
            ranked_fallback=fallback,
            effective_orders=orders_by_group,
            effective_alpha=effective_alpha,
            baseline_group=baseline_group,
        )