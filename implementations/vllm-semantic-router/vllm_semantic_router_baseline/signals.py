"""Routing signal abstraction: matched signals and their score kinds.

Faithful Python re-implementation of the routing-signal vocabulary of
vllm-project/semantic-router, commit ``d4ff85168b96634507330dc241bc424283b89361``.

* Signal-type strings mirror ``config/config.go`` L29-42 plus the signal types
  declared in the sibling config files (``systemone``, ``turn_relation``,
  ``safety``, ``refusal``, ``metadata``, ``input_modality``, ``agent``).
* ``SignalMatches`` mirrors ``pkg/decision/engine.go`` L59-89: one rule-name list
  per signal type, plus ``signal_confidences`` / ``signal_values`` /
  ``signal_errors`` / ``signal_error_matches`` keyed by ``"<type>:<name>[:<label>]"``.
* ``signal_score_kind`` mirrors ``config/signal_score_kind.go`` L20-36: only
  ``systemone``, ``domain``, ``safety``, ``jailbreak``, ``complexity`` and
  ``turn_relation`` report a measured ``"probability"``; every other type is a
  policy leaf that reports ``ScoreKind.NONE``.
* ``NumericPredicate`` / ``numeric_predicate_matches`` mirror
  ``pkg/decision/engine.go`` L513-533 (the predicate lives in
  ``config.RuleNode.Predicate``, decision_config.go L268).
* ``Classification`` mirrors ``pkg/services/classification_signal_types.go``
  L202-207.

Fidelity boundary: the Go classifier produces ``SignalMatches`` by evaluating a
model runtime and keyword/rule scanners; this baseline takes the matched-signal
set as deterministic input (see ``router.py`` for the offline production path).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# Signal-type strings (config/config.go L29-42 and sibling signal files).
SIGNAL_TYPE_KEYWORD = "keyword"
SIGNAL_TYPE_DOMAIN = "domain"
SIGNAL_TYPE_FACT_CHECK = "fact_check"
SIGNAL_TYPE_USER_FEEDBACK = "user_feedback"
SIGNAL_TYPE_LANGUAGE = "language"
SIGNAL_TYPE_CONTEXT = "context"
SIGNAL_TYPE_COMPLEXITY = "complexity"
SIGNAL_TYPE_MODALITY = "modality"
SIGNAL_TYPE_AUTHZ = "authz"
SIGNAL_TYPE_JAILBREAK = "jailbreak"
SIGNAL_TYPE_HALLUCINATION = "hallucination"
SIGNAL_TYPE_PII = "pii"
SIGNAL_TYPE_CONVERSATION = "conversation"
SIGNAL_TYPE_PROJECTION = "projection"
SIGNAL_TYPE_SYSTEMONE = "systemone"
SIGNAL_TYPE_TURN_RELATION = "turn_relation"
SIGNAL_TYPE_SAFETY = "safety"
SIGNAL_TYPE_REFUSAL = "refusal"
SIGNAL_TYPE_METADATA = "metadata"
SIGNAL_TYPE_INPUT_MODALITY = "input_modality"
SIGNAL_TYPE_AGENT = "agent"


class ScoreKind(str, Enum):
    """The quantity a matched signal leaf contributes to a decision's confidence.

    Mirrors ``config.ScoreKind`` (signal_score_kind.go L6-16): ranking may only
    compare scores of the same kind; a policy leaf reports no measurement.
    """

    NONE = ""
    PROBABILITY = "probability"


# signal_score_kind (signal_score_kind.go L20-36): evidence-signal type → kind.
_SIGNAL_SCORE_KINDS: dict[str, ScoreKind] = {
    SIGNAL_TYPE_SYSTEMONE: ScoreKind.PROBABILITY,
    SIGNAL_TYPE_DOMAIN: ScoreKind.PROBABILITY,
    SIGNAL_TYPE_SAFETY: ScoreKind.PROBABILITY,
    SIGNAL_TYPE_JAILBREAK: ScoreKind.PROBABILITY,
    SIGNAL_TYPE_COMPLEXITY: ScoreKind.PROBABILITY,
    SIGNAL_TYPE_TURN_RELATION: ScoreKind.PROBABILITY,
}


def signal_score_kind(signal_type: str) -> ScoreKind:
    """Score kind of a signal type; policy types report ``NONE``."""

    return _SIGNAL_SCORE_KINDS.get(signal_type, ScoreKind.NONE)


def is_evidence_signal(signal_type: str) -> bool:
    """Whether a signal type carries measured evidence."""

    return signal_score_kind(signal_type) is not ScoreKind.NONE


@dataclass(frozen=True)
class NumericPredicate:
    """Bounded numeric predicate over a signal value (engine.go L513-533)."""

    gt: float | None = None
    gte: float | None = None
    lt: float | None = None
    lte: float | None = None


def numeric_predicate_matches(value: float, predicate: NumericPredicate | None) -> bool:
    """Whether ``value`` satisfies the predicate (engine.go L513-533)."""

    if predicate is None:
        return True
    if value != value or value in (float("inf"), float("-inf")):  # NaN / Inf
        return False
    if predicate.gt is not None and value <= predicate.gt:
        return False
    if predicate.gte is not None and value < predicate.gte:
        return False
    if predicate.lt is not None and value >= predicate.lt:
        return False
    if predicate.lte is not None and value > predicate.lte:
        return False
    return True


@dataclass
class SignalMatches:
    """All matched signals for decision evaluation (engine.go L59-89)."""

    keyword_rules: list[str] = field(default_factory=list)
    domain_rules: list[str] = field(default_factory=list)
    fact_check_rules: list[str] = field(default_factory=list)
    user_feedback_rules: list[str] = field(default_factory=list)
    language_rules: list[str] = field(default_factory=list)
    context_rules: list[str] = field(default_factory=list)
    complexity_rules: list[str] = field(default_factory=list)
    modality_rules: list[str] = field(default_factory=list)
    authz_rules: list[str] = field(default_factory=list)
    jailbreak_rules: list[str] = field(default_factory=list)
    safety_rules: list[str] = field(default_factory=list)
    pii_rules: list[str] = field(default_factory=list)
    hallucination_rules: list[str] = field(default_factory=list)
    refusal_rules: list[str] = field(default_factory=list)
    turn_relation_rules: list[str] = field(default_factory=list)
    conversation_rules: list[str] = field(default_factory=list)
    metadata_rules: list[str] = field(default_factory=list)
    input_modality_rules: list[str] = field(default_factory=list)
    agent_rules: list[str] = field(default_factory=list)
    systemone_rules: list[str] = field(default_factory=list)
    projection_rules: list[str] = field(default_factory=list)

    signal_confidences: dict[str, float] = field(default_factory=dict)
    signal_values: dict[str, float] = field(default_factory=dict)
    signal_errors: dict[str, str] = field(default_factory=dict)
    signal_error_matches: dict[str, bool] = field(default_factory=dict)


# Primary vs policy signal resolution (engine.go L545-605).
_PRIMARY_SIGNAL_TYPES: dict[str, str] = {
    SIGNAL_TYPE_KEYWORD: "keyword_rules",
    SIGNAL_TYPE_DOMAIN: "domain_rules",
    SIGNAL_TYPE_FACT_CHECK: "fact_check_rules",
    SIGNAL_TYPE_USER_FEEDBACK: "user_feedback_rules",
    SIGNAL_TYPE_TURN_RELATION: "turn_relation_rules",
    SIGNAL_TYPE_SYSTEMONE: "systemone_rules",
    SIGNAL_TYPE_LANGUAGE: "language_rules",
    SIGNAL_TYPE_CONTEXT: "context_rules",
    SIGNAL_TYPE_COMPLEXITY: "complexity_rules",
}

_POLICY_SIGNAL_TYPES: dict[str, str] = {
    SIGNAL_TYPE_MODALITY: "modality_rules",
    SIGNAL_TYPE_AUTHZ: "authz_rules",
    SIGNAL_TYPE_JAILBREAK: "jailbreak_rules",
    SIGNAL_TYPE_HALLUCINATION: "hallucination_rules",
    SIGNAL_TYPE_REFUSAL: "refusal_rules",
    SIGNAL_TYPE_SAFETY: "safety_rules",
    SIGNAL_TYPE_PII: "pii_rules",
    SIGNAL_TYPE_CONVERSATION: "conversation_rules",
    SIGNAL_TYPE_METADATA: "metadata_rules",
    SIGNAL_TYPE_INPUT_MODALITY: "input_modality_rules",
    SIGNAL_TYPE_AGENT: "agent_rules",
    SIGNAL_TYPE_PROJECTION: "projection_rules",
}


def resolve_signal_rules(signal_type: str, signals: SignalMatches) -> tuple[list[str] | None, bool]:
    """Rule names for a signal type, or ``(None, False)`` when unsupported.

    Mirrors ``resolveSignalRules`` (engine.go L535-543).
    """

    field_name = _PRIMARY_SIGNAL_TYPES.get(signal_type)
    if field_name is None:
        field_name = _POLICY_SIGNAL_TYPES.get(signal_type)
    if field_name is None:
        return None, False
    return getattr(signals, field_name), True


def signal_failed(signals: SignalMatches, signal_type: str, name: str) -> bool:
    """Whether a signal evaluation failed (engine.go L461-467)."""

    return f"{signal_type}:{name}" in signals.signal_errors


def signal_error(signals: SignalMatches, signal_type: str, name: str) -> str:
    """The recorded error for a signal, or ``""`` (engine.go L469-474)."""

    return signals.signal_errors.get(f"{signal_type}:{name}", "")


def signal_error_match(signals: SignalMatches, signal_type: str, name: str) -> bool:
    """Whether a failed signal still matched by policy (engine.go L476-481)."""

    return signals.signal_error_matches.get(f"{signal_type}:{name}", False)


def signal_predicate_value(
    signals: SignalMatches, signal_type: str, name: str, label: str = ""
) -> tuple[float, bool]:
    """Numeric value for a signal, preferring values over confidences.

    Mirrors ``signalPredicateValue`` (engine.go L491-511).
    """

    key = f"{signal_type}:{name}"
    if label:
        key += f":{label}"
    if key in signals.signal_values:
        return signals.signal_values[key], True
    value, ok = _dict_get(signals.signal_confidences, key)
    return value, ok


def signal_confidence(
    confidences: dict[str, float], signal_type: str, name: str
) -> tuple[float, bool]:
    """Reported score for a signal; structural default 1.0 when none (engine.go L610-620)."""

    key = f"{signal_type}:{name}"
    value, ok = _dict_get(confidences, key)
    return value, ok


def _dict_get(mapping: dict[str, float], key: str) -> tuple[float, bool]:
    if key in mapping:
        return mapping[key], True
    return 1.0, False


@dataclass
class Classification:
    """Basic classification result (classification_signal_types.go L202-207)."""

    category: str = "general"
    confidence: float = 0.0
    confidence_available: bool = False
    processing_time_ms: int = 0


@dataclass
class DomainClassification:
    """The domain signal's result: a category plus its confidence."""

    category: str = ""
    confidence: float = 0.0
    confidence_available: bool = False
