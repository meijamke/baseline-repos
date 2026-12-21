"""Stage-router scoring and tier selection — the shared routing core.

Faithful Python port of ``crates/libsy/src/algorithms/util/stage.rs`` from
NVIDIA-NeMo/Switchyard at commit ``91549522e52d991d1a3cf3bc89d41a10f8a89ff1``.

The port reproduces, exactly, the numeric scoring of a coding-agent turn onto the
**capable** (powerful/expensive) or **efficient** (cheap/fast) tier:

* ``dimensions_from_signal`` — stage.rs line 262
* ``score_signal`` — stage.rs line 396
* ``override_reason`` — stage.rs line 435
* ``pick_tier`` — stage.rs line 461

Two axes are scored and ``tanh``-squashed into ``(-1, +1)``; ``confidence`` is the
magnitude. The ``confidence_threshold`` creates a closed ambiguous band. Hard
overrides (repeated failure, critical error, context compaction) always escalate
to the capable tier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

# ─── scoring constants (stage.rs lines 37-61) ─────────────────────────────────

#: Turn depth below which stall signals stay quiet (stage.rs:39).
STALL_MIN_TURN_DEPTH: int = 8
#: Gain applied before the tanh squash (stage.rs:43).
SCORE_GAIN: float = 5.0
#: Strongest error severity the scorer sees (critical is caught by the override).
HARD_SEVERITY: float = 0.7
#: Weight one maxed signal contributes (stage.rs:49).
SIGNAL_UNIT: float = 0.10
#: Signal units for full production (stage.rs:52).
PRODUCTION_WEIGHT: float = 1.5
#: Signal units for any production in a clean window (stage.rs:55).
CLEAN_PRODUCTION_WEIGHT: float = 1.2
#: Critical severity forces the capable tier (stage.rs:57).
SEVERITY_CRITICAL: float = 1.0


class Tier(Enum):
    """The two tiers a turn can route to (stage.rs:86-91)."""

    Efficient = "efficient"
    Capable = "capable"

    def label(self) -> str:
        """Stable label for stats (stage.rs:98-103)."""
        return "strong" if self is Tier.Capable else "weak"

    @staticmethod
    def from_label(label: str) -> Optional["Tier"]:
        if label == "strong":
            return Tier.Capable
        if label == "weak":
            return Tier.Efficient
        return None


class PickerMode(Enum):
    """Which tier to default to when the scorer is not confident (stage.rs:117-122)."""

    CapableFirst = "capable_first"
    EfficientFirst = "efficient_first"

    def default_tier(self) -> Tier:
        return Tier.Capable if self is PickerMode.CapableFirst else Tier.Efficient


class DecisionSource(Enum):
    """What produced a decision (stage.rs:169-186)."""

    Override = "override"
    CapableHold = "capable_hold"
    EfficientHold = "efficient_hold"
    PoolHold = "pool_hold"
    Dimensions = "dimensions"
    Ambiguous = "ambiguous"
    LlmClassifier = "llm-classifier"
    FallOpen = "fall_open"

    def as_str(self) -> str:
        return self.value


@dataclass(frozen=True)
class ScoreResult:
    """A signed score in ``(-1, +1)`` and its magnitude (stage.rs:205-211)."""

    score: float
    confidence: float

    def probability(self) -> float:
        """Score remapped from ``(-1, +1)`` onto a ``(0, 1)`` capable probability."""
        return (self.score + 1.0) / 2.0


@dataclass(frozen=True)
class CodingAgentDimensions:
    """The two-axis feature view of a single tool signal (stage.rs:221-231)."""

    severity: float
    spinning: float
    exploring: float
    production_intensity: float


@dataclass(frozen=True)
class PickOutcome:
    """Outcome of ``pick_tier`` (stage.rs:235-259)."""

    resolved: bool
    tier: Optional[Tier] = None
    source: Optional[DecisionSource] = None
    probability: float = 0.5
    confidence: Optional[float] = None
    default_tier: Optional[Tier] = None


@dataclass(frozen=True)
class Decision:
    """A resolved routing decision for one turn."""

    tier: Tier
    source: DecisionSource
    confidence: Optional[float] = None
    probability: Optional[float] = None


def dimensions_from_signal(signal) -> CodingAgentDimensions:
    """Project a tool signal onto the two-axis dimension space (stage.rs:262-285).

    ``signal`` is a :class:`~switchyard.tool_signals.ToolSignals` (or any object
    exposing the same attributes).
    """
    recent_ops = (
        signal.recent_write_count
        + signal.recent_edit_count
        + signal.recent_read_count
        + signal.recent_todowrite_count
    )
    deep_enough = signal.turn_depth >= STALL_MIN_TURN_DEPTH
    no_production = signal.recent_write_count == 0 and signal.recent_edit_count == 0
    investigating = signal.recent_read_count >= 1 or signal.recent_todowrite_count >= 1
    new_activity = signal.recent_new_count >= 1
    spinning = bool(deep_enough and no_production and not investigating and not new_activity)
    exploring = bool(deep_enough and no_production and investigating and not new_activity)

    return CodingAgentDimensions(
        severity=float(signal.severity),
        spinning=1.0 if spinning else 0.0,
        exploring=1.0 if exploring else 0.0,
        production_intensity=_ratio(
            signal.recent_write_count + signal.recent_edit_count, recent_ops
        ),
    )


def score_signal(signal) -> ScoreResult:
    """Weighted sum of the dimensions, ``tanh``-squashed (stage.rs:396-415)."""
    d = dimensions_from_signal(signal)
    clean_production = (
        CLEAN_PRODUCTION_WEIGHT
        if d.production_intensity > 0.0 and d.severity == 0.0
        else 0.0
    )
    raw = SIGNAL_UNIT * (
        d.severity / HARD_SEVERITY
        + d.spinning
        + d.exploring
        - PRODUCTION_WEIGHT * d.production_intensity
        - clean_production
    )
    score = math.tanh(SCORE_GAIN * raw)
    return ScoreResult(score=score, confidence=abs(score))


class OverrideReason(Enum):
    RepeatedFailure = "repeated_failure"
    CriticalError = "critical_error"
    Compaction = "compaction"

    def as_str(self) -> str:
        return self.value


def override_reason(signal) -> Optional[OverrideReason]:
    """Hard escalate — force the capable tier (stage.rs:435-448)."""
    if signal.compacted:
        return OverrideReason.Compaction
    if signal.severity >= SEVERITY_CRITICAL:
        return OverrideReason.CriticalError
    if signal.repeated_failure:
        return OverrideReason.RepeatedFailure
    return None


def pick_tier(signal, mode: PickerMode, confidence_threshold: float) -> PickOutcome:
    """Decide a turn's tier from its signal (stage.rs:461-493).

    Rules run in order; the first that fires wins:

    1. **Escalate** — repeated failure, critical error, or compaction.
    2. **Scorer** — weigh the two axes; resolve outside the closed ambiguous band.
    3. **Fall open** — not confident: hand to a classifier, else the default tier.

    The ambiguous band is the closed interval ``[-threshold, +threshold]`` on the
    signed score (equivalently ``[0.5 - t/2, 0.5 + t/2]`` on the probability).
    """
    if override_reason(signal) is not None:
        return PickOutcome(
            resolved=True,
            tier=Tier.Capable,
            source=DecisionSource.Override,
            probability=0.5,
            confidence=1.0,
        )

    scored = score_signal(signal)
    probability = scored.probability()
    if scored.score > confidence_threshold:
        return PickOutcome(
            resolved=True,
            tier=Tier.Capable,
            source=DecisionSource.Dimensions,
            probability=probability,
            confidence=scored.confidence,
        )
    if scored.score < -confidence_threshold:
        return PickOutcome(
            resolved=True,
            tier=Tier.Efficient,
            source=DecisionSource.Dimensions,
            probability=probability,
            confidence=scored.confidence,
        )

    return PickOutcome(
        resolved=False,
        probability=probability,
        confidence=scored.confidence,
        default_tier=mode.default_tier(),
    )


def _ratio(numerator, denominator) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


# ─── hold state (stage.rs:739-846) ────────────────────────────────────────────


class StageSessionState:
    """Per-session, per-agent routing state: the active hold and previous tier.

    Mirrors the ``State.extra`` entries ``hold_turns`` / ``stage_previous_tier``
    used by ``StageClassifier`` (stage.rs:739-846). A hold value is ``None``
    (inactive), ``("sticky",)`` (pinned), or ``("count", n)`` (finite).
    """

    def __init__(self) -> None:
        self.holds: dict = {}
        self.previous: dict = {}


class StageRouter:
    """Signal-only stage router (the ``StageClassifier`` in stage.rs:586-1104).

    Faithfully ports the *cost/performance* tradeoff: default to one tier and
    escalate only when the tool signals are confident enough, or a hard override
    fires. Finite holds (``hold_turns``) and sticky pins reproduce stage.rs's
    hold behavior. The optional LLM classifier and the multi-target pool are
    documented fidelity boundaries (see README.md).
    """

    def __init__(
        self,
        picker: PickerMode,
        confidence_threshold: float,
        *,
        hold_turns: int = 2,
        capable_sticky: bool = False,
        efficient_sticky: bool = False,
        compaction_override: bool = True,
    ) -> None:
        self.picker = picker
        self.confidence_threshold = confidence_threshold
        self.hold_turns = hold_turns
        self.capable_sticky = capable_sticky
        self.efficient_sticky = efficient_sticky
        self.compaction_override = compaction_override

    # -- hold helpers (stage.rs:712-758) --------------------------------------

    @staticmethod
    def _agent_key(agent_id: Optional[str]) -> str:
        return agent_id if agent_id else ""

    def _hold_active(self, hold) -> bool:
        if hold is None:
            return False
        if hold[0] == "sticky":
            return True
        return hold[1] > 0

    def _consume_hold(self, state: StageSessionState, key: str) -> None:
        hold = state.holds.get(key)
        if hold is None:
            return
        if hold[0] == "sticky":
            return  # unbounded: stays pinned
        remaining = hold[1]
        if remaining <= 0:
            state.holds[key] = None
            return
        remaining -= 1
        state.holds[key] = None if remaining == 0 else ("count", remaining)

    def _arm_hold(self, state: StageSessionState, key: str, tier: Tier) -> None:
        sticky = (
            self.capable_sticky if tier is Tier.Capable else self.efficient_sticky
        )
        if sticky:
            state.holds[key] = ("sticky",)
        elif self.hold_turns > 0:
            state.holds[key] = ("count", self.hold_turns)
        else:
            state.holds[key] = None

    def cancel_hold(self, state: StageSessionState, agent_id: Optional[str] = None) -> None:
        """Clear an armed hold (used when the cache-aware cost gate vetoes)."""
        state.holds[self._agent_key(agent_id)] = None

    # -- routing --------------------------------------------------------------

    def decide(
        self,
        state: StageSessionState,
        signals,
        agent_id: Optional[str] = None,
    ) -> Decision:
        """Decide one turn's tier, reproducing ``score()`` + the ``Decision`` event.

        ``signals`` is a :class:`~switchyard.tool_signals.ToolSignals` or ``None``
        when the request carries no tool activity (the scorer abstains).
        """
        key = self._agent_key(agent_id)
        hold = state.holds.get(key)
        previous = state.previous.get(key)

        # 1. Active endpoint hold bypasses signal extraction and scoring.
        if hold is not None and self._hold_active(hold):
            self._consume_hold(state, key)
            tier = (
                Tier.from_label(previous)
                if previous in ("strong", "weak")
                else Tier.Capable
            )
            source = (
                DecisionSource.CapableHold
                if tier is Tier.Capable
                else DecisionSource.EfficientHold
            )
            state.previous[key] = tier.label()
            return Decision(tier, source, confidence=1.0)

        # 2. Scoring phase.
        arm_signal_capable = False
        if signals is None:
            tier = self.picker.default_tier()
            source = DecisionSource.FallOpen
            probability = None
            confidence = None
        else:
            signals = signals.with_compaction(self.compaction_override)
            outcome = pick_tier(signals, self.picker, self.confidence_threshold)
            if outcome.resolved:
                tier = outcome.tier
                source = outcome.source
                probability = outcome.probability
                confidence = outcome.confidence
                arm_signal_capable = (
                    tier is Tier.Capable
                    and self.hold_turns > 0
                    and source in (DecisionSource.Override, DecisionSource.Dimensions)
                )
            else:
                tier = outcome.default_tier
                source = DecisionSource.FallOpen
                probability = outcome.probability
                confidence = outcome.confidence

        # 3. Decision phase: a switch arms the hold; signal-driven capable
        #    (re)arms it; a non-capable decision clears a stale hold.
        new_label = tier.label()
        if previous is not None and new_label != previous:
            self._arm_hold(state, key, tier)
        elif arm_signal_capable:
            self._arm_hold(state, key, tier)
        elif tier is Tier.Efficient and signals is not None:
            state.holds[key] = None
        state.previous[key] = new_label

        return Decision(tier, source, confidence=confidence, probability=probability)
