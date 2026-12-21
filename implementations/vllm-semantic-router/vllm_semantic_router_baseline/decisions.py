"""The programmable decision layer: rule-tree evaluation over routing signals.

Faithful Python re-implementation of ``pkg/decision`` of
vllm-project/semantic-router, commit ``d4ff85168b96634507330dc241bc424283b89361``.

* ``RuleNode`` mirrors ``config/decision_config.go`` L263-273 (``Type``, ``Name``,
  ``Label``, ``Predicate``, ``OnError``, ``OnUnknown``, ``Operator``, ``Conditions``)
  and the operator constants of ``config/validator_rule_operator.go`` L11-15.
* ``Decision`` mirrors ``config/decision_config.go`` L44-87 (the subset the
  decision engine and selection read: ``Name``, ``Priority``, ``Tier``, ``Rules``,
  ``Action``, ``ModelRefs``, ``Algorithm``).
* The three-valued rule evaluation (``evalNode`` / ``evalLeaf`` / ``evalAND`` /
  ``evalOR`` / ``evalNOT`` / ``preferredMatch`` / ``andEvidence``) mirrors
  ``pkg/decision/engine.go`` L314-811.
* ``applyUnknownPolicy`` mirrors ``pkg/decision/engine_unknown.go`` L27-48.
* Confidence ranking (``selectBestDecision`` / ``comparableConfidencePools`` /
  ``decisionResultLess``) mirrors ``pkg/decision/selection.go`` L25-125, and
  ``declared_score_kinds`` mirrors ``config/validator_confidence_pools.go``
  L91-113.

Fidelity boundary: the ``systemone`` / application signal leaves in the Go engine
ask a model runtime for their probability; here they are ordinary scored leaves
whose ``signal_confidences`` are supplied as deterministic input. ``observe``
lazy signal evaluation and evaluation traces are omitted (they only feed
diagnostics, not the routing decision).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .candidates import ModelRef
from .signals import (
    SIGNAL_TYPE_SYSTEMONE,
    ScoreKind,
    NumericPredicate,
    SignalMatches,
    numeric_predicate_matches,
    resolve_signal_rules,
    signal_confidence,
    signal_error_match,
    signal_failed,
    signal_predicate_value,
    signal_score_kind,
)

# Rule-tree combination operators (validator_rule_operator.go L11-15).
RULE_OPERATOR_AND = "AND"
RULE_OPERATOR_OR = "OR"
RULE_OPERATOR_NOT = "NOT"


class UnknownPolicy(str, Enum):
    """Policy for an unknown (failed-signal) rule outcome (decision_config.go L12-16)."""

    NO_MATCH = "no_match"
    MATCH = "match"
    FAIL_REQUEST = "fail_request"


@dataclass
class RuleNode:
    """One node of a recursive boolean expression tree over signal references."""

    type: str = ""
    name: str = ""
    label: str = ""
    predicate: NumericPredicate | None = None
    on_error: str = ""
    on_unknown: UnknownPolicy | str = ""
    operator: str = ""
    conditions: list["RuleNode"] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return self.type != ""

    def is_empty(self) -> bool:
        return (
            self.type == ""
            and self.name == ""
            and self.operator == ""
            and len(self.conditions) == 0
        )

    def is_catch_all(self) -> bool:
        if self.is_empty():
            return True
        return (
            not self.is_leaf()
            and self.operator.strip().upper() == RULE_OPERATOR_AND
            and len(self.conditions) == 0
        )


@dataclass
class DecisionAction:
    """An explicit action a matched decision applies instead of ranking.

    Mirrors ``config.DecisionAction`` (decision_config.go L39-42); the only
    supported type is ``route``, which sends the request to ``destination``.
    """

    type: str = ""
    destination: str = ""


@dataclass
class AlgorithmConfig:
    """How a decision uses its candidate models (decision_config.go L197-212)."""

    type: str = ""
    multi_factor: Any | None = None
    systemone: Any | None = None


@dataclass
class Decision:
    """A routing decision combining rules with boolean logic and candidates."""

    name: str = ""
    description: str = ""
    priority: int = 0
    tier: int = 0
    output_contract: str = ""
    rules: RuleNode = field(default_factory=RuleNode)
    action: DecisionAction | None = None
    model_refs: list[ModelRef] = field(default_factory=list)
    algorithm: AlgorithmConfig | None = None


class RuleState(Enum):
    """Three-valued outcome of one rule tree (rule_evaluation.go L8-14)."""

    FALSE = "false"
    TRUE = "true"
    UNKNOWN = "unknown"


@dataclass
class _NodeEvaluation:
    """Internal evaluation of one rule node (engine.go L110-124)."""

    state: RuleState = RuleState.FALSE
    confidence: float = 0.0
    scored: bool = False
    matched_rules: list[str] = field(default_factory=list)
    on_error: bool = False
    unknown: bool = False
    kind: ScoreKind = ScoreKind.NONE
    evidence: int = 0


class DecisionUnresolvedError(Exception):
    """A decision could not be resolved under ``on_unknown: fail_request``."""

    def __init__(self, decision: str) -> None:
        super().__init__(
            f"decision {decision!r} could not be resolved because required signal "
            "evidence is unknown or unavailable (rules.on_unknown policy)"
        )
        self.decision = decision


@dataclass
class DecisionResult:
    """The result of evaluating one decision (engine.go L154-175)."""

    decision: Decision | None = None
    confidence: float = 0.0
    matched_rules: list[str] = field(default_factory=list)
    confidence_scored: bool = False
    catch_all: bool = False
    score_kind: ScoreKind = ScoreKind.NONE


class DecisionEngine:
    """Evaluates routing decisions against matched signals (engine.go L31-56)."""

    def __init__(
        self, decisions: list[Decision], strategy: str = "priority"
    ) -> None:
        self.decisions = decisions
        self.strategy = strategy if strategy != "" else "priority"

    # ── Public entry points ────────────────────────────────────────────────

    def evaluate_decisions_with_signals(
        self, signals: SignalMatches
    ) -> DecisionResult | None:
        """Evaluate all decisions and return the best match (engine.go L179-186)."""

        return self._evaluate_decisions(signals)

    def evaluate_rule(self, node: RuleNode, signals: SignalMatches) -> RuleState:
        """Evaluate one rule tree outside decision selection (rule_evaluation.go L44-56)."""

        evaluation = self._eval_node(node, signals, UnknownPolicy.NO_MATCH)
        return evaluation.state

    # ── Decision loop ──────────────────────────────────────────────────────

    def _evaluate_decisions(self, signals: SignalMatches) -> DecisionResult | None:
        results: list[DecisionResult] = []
        for decision in self.decisions:
            resolved = self._evaluate_configured_decision(decision, signals)
            if resolved is None:
                continue
            evaluation, failure = resolved
            if failure is not None:
                raise failure
            if evaluation.state is not RuleState.TRUE:
                continue
            catch_all = decision.rules.is_catch_all()
            scored = evaluation.scored and not evaluation.on_error
            if not catch_all and len(declared_score_kinds(decision.rules)) != 1:
                scored = False
            results.append(
                DecisionResult(
                    decision=decision,
                    confidence=evaluation.confidence,
                    matched_rules=list(evaluation.matched_rules),
                    confidence_scored=scored,
                    catch_all=catch_all,
                    score_kind=evaluation.kind,
                )
            )
        if not results:
            return None
        return self._select_best_decision(results)

    def _evaluate_configured_decision(
        self, decision: Decision, signals: SignalMatches
    ) -> tuple[_NodeEvaluation, Exception | None] | None:
        policy = _normalize_unknown_policy(decision.rules.on_unknown)
        evaluation = self._evaluate_decision_with_signals(decision, signals, policy)
        if evaluation.state is not RuleState.UNKNOWN:
            return evaluation, None
        applied, failure = _apply_unknown_policy(decision, evaluation, policy)
        if failure is not None:
            return None, failure
        return applied, None

    def _evaluate_decision_with_signals(
        self, decision: Decision, signals: SignalMatches, policy: UnknownPolicy
    ) -> _NodeEvaluation:
        if decision.rules.is_empty():
            return _NodeEvaluation(state=RuleState.TRUE)
        return self._eval_node(decision.rules, signals, policy)

    # ── Rule-tree evaluation ───────────────────────────────────────────────

    def _eval_node(
        self, node: RuleNode, signals: SignalMatches, policy: UnknownPolicy
    ) -> _NodeEvaluation:
        if node.is_leaf():
            return self._eval_leaf(node, signals, policy)
        operator = node.operator.strip().upper()
        if operator == RULE_OPERATOR_AND:
            return self._eval_and(node.conditions, signals, policy)
        if operator == RULE_OPERATOR_NOT:
            return self._eval_not(node.conditions, signals, policy)
        return self._eval_or(node.conditions, signals, policy)

    def _eval_leaf(
        self, node: RuleNode, signals: SignalMatches, policy: UnknownPolicy
    ) -> _NodeEvaluation:
        normalized_type = node.type.strip().lower()
        rules, supported = resolve_signal_rules(normalized_type, signals)
        if not supported:
            return _NodeEvaluation(state=RuleState.FALSE)
        matched = node.name in rules
        if node.label != "":
            matched = f"{node.name}:{node.label}" in rules
        if node.predicate is not None:
            _, available = signal_predicate_value(
                signals, normalized_type, node.name, node.label
            )
            model_rule = normalized_type == SIGNAL_TYPE_SYSTEMONE
            if available or not matched or not model_rule:
                return self._evaluate_predicate_leaf(node, normalized_type, signals, policy)

        unresolved = signal_failed(signals, normalized_type, node.name) and (
            not matched or signal_error_match(signals, normalized_type, node.name)
        )
        if unresolved and _policy_value(policy) != "":
            return _NodeEvaluation(state=RuleState.UNKNOWN)
        if (
            unresolved
            and normalized_type == SIGNAL_TYPE_SYSTEMONE
            and node.on_error.strip().lower() == "match"
        ):
            return _NodeEvaluation(
                state=RuleState.TRUE,
                confidence=1.0,
                matched_rules=[_format_matched_rule(node)],
                on_error=True,
            )
        if not matched:
            return _NodeEvaluation(
                state=RuleState.FALSE,
                on_error=unresolved,
                unknown=unresolved and node.on_error.strip() == "",
            )
        confidence, reported = signal_confidence(
            signals.signal_confidences, normalized_type, node.name
        )
        if node.label != "":
            confidence, reported = signal_predicate_value(
                signals, normalized_type, node.name, node.label
            )
        kind = signal_score_kind(normalized_type)
        evidence = 1 if kind is not ScoreKind.NONE else 0
        return _NodeEvaluation(
            state=RuleState.TRUE,
            confidence=confidence,
            scored=evidence == 1 and reported,
            matched_rules=[_format_matched_rule(node)],
            on_error=unresolved,
            kind=kind,
            evidence=evidence,
        )

    def _evaluate_predicate_leaf(
        self, node: RuleNode, normalized_type: str, signals: SignalMatches, policy: UnknownPolicy
    ) -> _NodeEvaluation:
        value, available = signal_predicate_value(
            signals, normalized_type, node.name, node.label
        )
        if available:
            if numeric_predicate_matches(value, node.predicate):
                return _NodeEvaluation(
                    state=RuleState.TRUE,
                    confidence=1.0,
                    matched_rules=[_format_matched_rule(node)],
                )
            return _NodeEvaluation(state=RuleState.FALSE)
        if not signal_failed(signals, normalized_type, node.name):
            return _NodeEvaluation(state=RuleState.FALSE)
        if _policy_value(policy) != "":
            return _NodeEvaluation(state=RuleState.UNKNOWN)
        if node.on_error.strip().lower() == "match":
            return _NodeEvaluation(
                state=RuleState.TRUE,
                confidence=1.0,
                matched_rules=[_format_matched_rule(node)],
                on_error=True,
            )
        return _NodeEvaluation(
            state=RuleState.FALSE,
            on_error=True,
            unknown=node.on_error.strip() == "",
        )

    def _eval_and(
        self, children: list[RuleNode], signals: SignalMatches, policy: UnknownPolicy
    ) -> _NodeEvaluation:
        evaluation = _NodeEvaluation(state=RuleState.TRUE)
        if len(children) == 0:
            return evaluation
        total_confidence = 0.0
        matched_count = 0
        evidence = _AndEvidence()
        for child in children:
            child_eval = self._eval_node(child, signals, policy)
            if child_eval.state is RuleState.FALSE:
                if not child_eval.on_error:
                    return _NodeEvaluation(state=RuleState.FALSE)
                unknown = child_eval.unknown and (
                    evaluation.state is not RuleState.FALSE or evaluation.unknown
                )
                evaluation = _NodeEvaluation(
                    state=RuleState.FALSE, on_error=True, unknown=unknown
                )
                continue
            if child_eval.state is RuleState.UNKNOWN:
                evaluation.state = RuleState.UNKNOWN
                continue
            if evaluation.state is RuleState.FALSE:
                continue
            total_confidence += child_eval.confidence
            matched_count += 1
            evidence.add(child_eval)
            evaluation.on_error = evaluation.on_error or child_eval.on_error
            evaluation.matched_rules.extend(child_eval.matched_rules)
        if evaluation.state is RuleState.UNKNOWN:
            evaluation.scored = False
            evaluation.kind = ScoreKind.NONE
        elif evaluation.state is RuleState.TRUE:
            evidence.apply(evaluation, total_confidence, matched_count)
        return evaluation

    def _eval_or(
        self, children: list[RuleNode], signals: SignalMatches, policy: UnknownPolicy
    ) -> _NodeEvaluation:
        evaluation = _NodeEvaluation(state=RuleState.FALSE)
        unknown = False
        false_on_error, false_unknown = False, False
        for child in children:
            child_eval = self._eval_node(child, signals, policy)
            if child_eval.state is RuleState.UNKNOWN:
                unknown = True
            elif child_eval.state is RuleState.TRUE:
                if evaluation.state is not RuleState.TRUE or _preferred_match(
                    child_eval, evaluation
                ):
                    evaluation = child_eval
            else:
                false_on_error = false_on_error or child_eval.on_error
                false_unknown = false_unknown or child_eval.unknown
        if evaluation.state is not RuleState.TRUE:
            if unknown:
                evaluation.state = RuleState.UNKNOWN
            else:
                evaluation.on_error, evaluation.unknown = false_on_error, false_unknown
        return evaluation

    def _eval_not(
        self, children: list[RuleNode], signals: SignalMatches, policy: UnknownPolicy
    ) -> _NodeEvaluation:
        if len(children) != 1:
            return _NodeEvaluation(state=RuleState.FALSE)
        child_eval = self._eval_node(children[0], signals, policy)
        if child_eval.state is RuleState.FALSE:
            evaluation = _NodeEvaluation(
                state=RuleState.TRUE,
                confidence=1.0,
                matched_rules=list(child_eval.matched_rules),
                on_error=child_eval.on_error,
            )
            if child_eval.unknown:
                evaluation = _NodeEvaluation(
                    state=RuleState.FALSE, on_error=True, unknown=True
                )
            return evaluation
        if child_eval.state is RuleState.UNKNOWN:
            return _NodeEvaluation(state=RuleState.UNKNOWN)
        return _NodeEvaluation(
            state=RuleState.FALSE,
            confidence=child_eval.confidence,
            scored=child_eval.scored,
            matched_rules=list(child_eval.matched_rules),
            on_error=child_eval.on_error,
        )

    # ── Best-decision ranking ──────────────────────────────────────────────

    def _select_best_decision(self, results: list[DecisionResult]) -> DecisionResult:
        use_tiered = any(r.decision is not None and r.decision.tier > 0 for r in results)
        comparable, _ = _comparable_confidence_pools(results, use_tiered)
        ordered = sorted(
            results,
            key=functools.cmp_to_key(
                lambda a, b: _decision_result_less(
                    a, b, use_tiered, comparable, self.strategy
                )
            ),
        )
        return ordered[0]


# ── Module helpers ──────────────────────────────────────────────────────────


def _format_matched_rule(node: RuleNode) -> str:
    rule = f"{node.type}:{node.name}"
    if node.label != "":
        rule += f":{node.label}"
    return rule


def _normalize_unknown_policy(policy: UnknownPolicy | str) -> UnknownPolicy:
    if isinstance(policy, UnknownPolicy):
        return policy
    text = policy.strip()
    if text == "":
        return UnknownPolicy.NO_MATCH
    return UnknownPolicy(text)


def _policy_value(policy: UnknownPolicy) -> str:
    return policy.value if isinstance(policy, UnknownPolicy) else str(policy)


def _apply_unknown_policy(
    decision: Decision, evaluation: _NodeEvaluation, policy: UnknownPolicy
) -> tuple[_NodeEvaluation, Exception | None]:
    if policy is UnknownPolicy.MATCH:
        return (
            _NodeEvaluation(
                state=RuleState.TRUE,
                confidence=1.0,
                matched_rules=["on_unknown:match"],
            ),
            None,
        )
    if policy is UnknownPolicy.NO_MATCH:
        return _NodeEvaluation(state=RuleState.FALSE, confidence=0.0), None
    if policy is UnknownPolicy.FAIL_REQUEST:
        return evaluation, DecisionUnresolvedError(decision.name)
    return evaluation, ValueError(
        f"decision {decision.name!r} has invalid on_unknown policy {policy!r}"
    )


class _AndEvidence:
    """Confidence/evidence accumulation for an AND (engine.go L683-719)."""

    def __init__(self) -> None:
        self.count = 0
        self.value = 0.0
        self.kind: ScoreKind = ScoreKind.NONE
        self.mixed_kinds = False
        self.unreported = False

    def add(self, child: _NodeEvaluation) -> None:
        if child.evidence == 0:
            return
        self.count += child.evidence
        self.value = child.confidence
        self.unreported = self.unreported or not child.scored
        if self.kind is ScoreKind.NONE:
            self.kind = child.kind
        elif child.kind is not self.kind:
            self.mixed_kinds = True

    def apply(
        self, evaluation: _NodeEvaluation, total_confidence: float, matched_count: int
    ) -> None:
        evaluation.evidence = self.count
        if self.count == 1 and not self.mixed_kinds and not self.unreported:
            evaluation.confidence = self.value
            evaluation.scored = True
            evaluation.kind = self.kind
            return
        if matched_count > 0:
            evaluation.confidence = total_confidence / matched_count
        evaluation.scored = False
        evaluation.kind = ScoreKind.NONE


def _preferred_match(candidate: _NodeEvaluation, current: _NodeEvaluation) -> bool:
    if candidate.on_error != current.on_error:
        return current.on_error
    if candidate.scored != current.scored:
        return candidate.scored
    return candidate.confidence > current.confidence


def declared_score_kinds(node: RuleNode) -> list[ScoreKind]:
    """Distinct score kinds a rule tree can report (validator_confidence_pools.go L91-113)."""

    kinds: set[ScoreKind] = set()
    _collect_score_kinds(node, kinds)
    return sorted(kinds, key=lambda k: k.value)


def _collect_score_kinds(node: RuleNode | None, kinds: set[ScoreKind]) -> None:
    if node is None:
        return
    if node.operator.strip().upper() == RULE_OPERATOR_NOT:
        return
    if len(node.conditions) > 0:
        for child in node.conditions:
            _collect_score_kinds(child, kinds)
        return
    if node.predicate is not None:
        return
    kind = signal_score_kind(node.type.strip().lower())
    if kind is not ScoreKind.NONE:
        kinds.add(kind)


def _comparable_confidence_pools(
    results: list[DecisionResult], use_tiered: bool
) -> tuple[dict[int, bool], dict[int, str]]:
    pools: dict[int, bool] = {}
    fallbacks: dict[int, str] = {}
    kinds: dict[int, ScoreKind] = {}
    for result in results:
        key = result.decision.tier if (use_tiered and result.decision) else 0
        comparable = pools.get(key, True)
        if not result.catch_all and comparable:
            if not result.confidence_scored:
                comparable = False
                fallbacks[key] = f"{result.decision.name} reported no comparable score"
            elif key not in kinds:
                kinds[key] = result.score_kind
            elif kinds[key] is not result.score_kind:
                comparable = False
                fallbacks[key] = (
                    f"{result.decision.name} reported a {result.score_kind.value} "
                    f"against a {kinds[key].value}"
                )
        pools[key] = comparable
    return pools, fallbacks


def _decision_result_less(
    left: DecisionResult,
    right: DecisionResult,
    use_tiered: bool,
    comparable: dict[int, bool],
    strategy: str,
) -> int:
    """Order two matched decisions (selection.go L91-125).

    Returns a negative value when ``left`` should rank before ``right``,
    reproducing :func:`decisionResultLess` exactly: tier is the hard precedence
    boundary, a catch-all always ranks after a real match, and
    ``routing.strategy`` decides between policy ordering (priority) and
    evidence (confidence) inside a tier.
    """

    pool = 0
    if use_tiered:
        if left.decision.tier != right.decision.tier:
            return -1 if left.decision.tier < right.decision.tier else 1
        pool = left.decision.tier
    if left.catch_all != right.catch_all:
        # A catch-all ranks after a real match: `right.CatchAll` in Go.
        return 1 if right.catch_all else -1
    ranked_by_confidence = comparable.get(pool, False) and (
        left.confidence != right.confidence
    )
    same_priority = left.decision.priority == right.decision.priority
    if strategy == "confidence":
        if ranked_by_confidence:
            return -1 if left.confidence > right.confidence else 1
        if not same_priority:
            return -1 if left.decision.priority > right.decision.priority else 1
        return -1 if left.decision.name < right.decision.name else 1
    if not same_priority:
        return -1 if left.decision.priority > right.decision.priority else 1
    if ranked_by_confidence:
        return -1 if left.confidence > right.confidence else 1
    return -1 if left.decision.name < right.decision.name else 1


def evaluate_decisions(
    decisions: list[Decision],
    signals: SignalMatches,
    strategy: str = "priority",
) -> DecisionResult | None:
    """Convenience wrapper around :class:`DecisionEngine`."""

    return DecisionEngine(decisions, strategy).evaluate_decisions_with_signals(signals)
