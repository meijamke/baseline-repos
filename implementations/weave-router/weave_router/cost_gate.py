"""Session cost gate: confidence threshold and downgrade hysteresis.

Faithful replica of ``weave-os/router``, commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

Source reference
----------------
``internal/router/hmm/authoritative_guards.go``

- ``AuthoritativeGuards.Judge``: lines 22-49.

``internal/router/hmm/cost_gate.go``

- :func:`decision_confidence` (``DecisionConfidence``): lines 238-247.
- ``FreshIsUpgrade``: lines 255-266.
- ``freshIsHigherPolicyGroup``: lines 268-272.

``internal/router/continuity/strategy_facts.go``

- ``DefaultUpgradeConfidenceThreshold = 0.50``: line 55.
- ``DefaultDowngradeHysteresisTurns = 2``: line 57.
- ``DefaultAuthoritativeConfig``: lines 65-71.

Fidelity note: the upstream ``FreshIsUpgrade`` also consults per-model catalog
pricing and tier tables (proprietary). This replica keeps the deterministic
band-rank comparison (``freshIsHigherPolicyGroup``) and accepts an optional
per-endpoint cost so the money check can be reproduced when costs are known;
without costs it degrades to the band-rank rule, exactly as documented.
"""

from __future__ import annotations

import dataclasses
from enum import IntEnum
from typing import Optional

from . import escalation

DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD = 0.50
DEFAULT_DOWNGRADE_HYSTERESIS_TURNS = 2


class AuthoritativeHold(IntEnum):
    """``continuity.AuthoritativeHold`` (``strategy_facts.go:11-18``)."""

    SERVE = 0
    HOLD_UPGRADE_CONFIDENCE_LOW = 1
    HOLD_DOWNGRADE_CONFIDENCE_LOW = 2
    HOLD_DOWNGRADE_HYSTERESIS = 3


@dataclasses.dataclass
class AuthoritativeVerdict:
    """``continuity.AuthoritativeVerdict`` (``strategy_facts.go:27-34``)."""

    hold: AuthoritativeHold = AuthoritativeHold.SERVE
    threshold: float = DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD
    confidence: float = 0.0
    downgrade: bool = False
    downgrade_votes: int = 0
    hysteresis_turns: int = 0


@dataclasses.dataclass
class Pin:
    """Minimal session pin: the currently-stuck model and band.

    A superset is needed to serve real traffic (provider bindings, effort,
    pin timestamps); only the fields the cost gate reads are modelled here.
    """

    model: str
    policy_group: str = ""
    consecutive_downgrade_votes: int = 0
    input_cost_usd_per_1m: Optional[float] = None


@dataclasses.dataclass
class FreshDecision:
    """The freshly-selected model and its classifier evidence."""

    model: str
    policy_group: str = ""
    chosen_score: float = 0.0
    input_cost_usd_per_1m: Optional[float] = None


def decision_confidence(fresh: FreshDecision) -> tuple[float, bool]:
    """Return ``(max_c p(c), ok)`` for a fresh decision.

    Port of ``DecisionConfidence`` (``cost_gate.go:238-247``): the confidence is
    the classifier's most-likely-band probability, valid only when positive.
    """
    confidence = fresh.chosen_score
    if confidence <= 0:
        return 0.0, False
    return confidence, True


def fresh_is_higher_policy_group(pin: Pin, fresh: FreshDecision) -> bool:
    """True when the fresh decision's band ranks above the pin's.

    Port of ``freshIsHigherPolicyGroup`` (``cost_gate.go:268-272``).
    """
    pin_rank = escalation.rank(pin.policy_group)
    fresh_rank = escalation.rank(fresh.policy_group)
    return pin_rank >= 0 and fresh_rank > pin_rank


def fresh_is_more_expensive(pin: Pin, fresh: FreshDecision) -> bool:
    """True when the fresh decision costs more than the pin (per 1M input).

    Mirrors ``FreshIsMoreExpensive`` (``cost_gate.go:249-253``). Returns
    ``False`` when either side lacks a cost (the proprietary catalog is not
    available), which is the safe degradation used by this replica.
    """
    if pin.input_cost_usd_per_1m is None or fresh.input_cost_usd_per_1m is None:
        return False
    return fresh.input_cost_usd_per_1m > pin.input_cost_usd_per_1m


def fresh_is_upgrade(pin: Pin, fresh: FreshDecision) -> bool:
    """True when the fresh pick is an upgrade relative to the pin.

    Port of ``FreshIsUpgrade`` (``cost_gate.go:255-266``) with the catalog tier
    table omitted (proprietary): same model is never an upgrade; a more
    expensive model or a higher-ranked band is.
    """
    if pin.model == fresh.model:
        return False
    if fresh_is_more_expensive(pin, fresh):
        return True
    return fresh_is_higher_policy_group(pin, fresh)


@dataclasses.dataclass
class AuthoritativeGuards:
    """The confidence/hysteresis gates (``AuthoritativeGuards``)."""

    confidence_threshold: float = DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD
    upgrade_gate: bool = True
    downgrade_gate: bool = True
    hysteresis_turns: int = DEFAULT_DOWNGRADE_HYSTERESIS_TURNS

    def judge(self, pin: Pin, pin_found: bool, fresh: FreshDecision) -> AuthoritativeVerdict:
        """Decide whether a fresh pick may serve or is held.

        Port of ``AuthoritativeGuards.Judge`` (``authoritative_guards.go:22-49``):

        * an upgrade is held when the upgrade gate is on and confidence is below
          the threshold;
        * a downgrade is held when the downgrade gate is on and confidence is
          low, or when it has not yet accumulated ``hysteresis_turns``
          consecutive downgrade votes.
        """
        verdict = AuthoritativeVerdict(threshold=self.confidence_threshold)
        if not pin_found or pin.model == "" or pin.model == fresh.model:
            return verdict
        confidence, scored = decision_confidence(fresh)
        verdict.confidence = confidence
        unconfident = scored and confidence < self.confidence_threshold
        if fresh_is_upgrade(pin, fresh):
            if self.upgrade_gate and unconfident:
                verdict.hold = AuthoritativeHold.HOLD_UPGRADE_CONFIDENCE_LOW
            return verdict
        verdict.downgrade = True
        verdict.hysteresis_turns = self.hysteresis_turns
        if self.downgrade_gate and unconfident:
            verdict.hold = AuthoritativeHold.HOLD_DOWNGRADE_CONFIDENCE_LOW
            verdict.downgrade_votes = pin.consecutive_downgrade_votes
            return verdict
        verdict.downgrade_votes = pin.consecutive_downgrade_votes + 1
        if self.hysteresis_turns > 0 and verdict.downgrade_votes < self.hysteresis_turns:
            verdict.hold = AuthoritativeHold.HOLD_DOWNGRADE_HYSTERESIS
            return verdict
        return verdict


@dataclasses.dataclass
class CostGateConfig:
    """``continuity.CostGateConfig`` (``strategy_facts.go:36-42``)."""

    upgrade_conf_threshold: float = DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD
    downgrade_gate: bool = True
    downgrade_hysteresis_turns: int = DEFAULT_DOWNGRADE_HYSTERESIS_TURNS

    def guards(self) -> AuthoritativeGuards:
        return AuthoritativeGuards(
            confidence_threshold=self.upgrade_conf_threshold,
            downgrade_gate=self.downgrade_gate,
            hysteresis_turns=self.downgrade_hysteresis_turns,
        )