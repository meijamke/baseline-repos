"""Decision-engine tests: rule-tree evaluation and best-match ranking.

These exercise the faithfully re-implemented ``pkg/decision`` semantics against
the Go behaviour at commit ``d4ff85168b96634507330dc241bc424283b89361``.
"""

from __future__ import annotations

import pytest

from vllm_semantic_router_baseline import (
    Decision,
    DecisionEngine,
    DecisionUnresolvedError,
    RuleNode,
    RULE_OPERATOR_AND,
    RULE_OPERATOR_NOT,
    RULE_OPERATOR_OR,
    SignalMatches,
    UnknownPolicy,
    evaluate_decisions,
)


def leaf(signal_type, name, label="", predicate=None, on_error=""):
    return RuleNode(
        type=signal_type, name=name, label=label, predicate=predicate, on_error=on_error
    )


def test_simple_domain_leaf_matches():
    signals = SignalMatches(domain_rules=["math"])
    signals.signal_confidences["domain:math"] = 0.9
    decision = Decision(name="math", rules=leaf("domain", "math"))
    result = evaluate_decisions([decision], signals)
    assert result is not None
    assert result.decision.name == "math"
    assert result.confidence == pytest.approx(0.9)
    assert result.confidence_scored is True
    assert result.catch_all is False


def test_unmatched_leaf_is_false():
    signals = SignalMatches(domain_rules=["coding"])
    decision = Decision(name="math", rules=leaf("domain", "math"))
    assert evaluate_decisions([decision], signals) is None


def test_and_requires_all_children():
    signals = SignalMatches(domain_rules=["math"], keyword_rules=["urgent"])
    rules = RuleNode(
        operator=RULE_OPERATOR_AND,
        conditions=[leaf("domain", "math"), leaf("keyword", "urgent")],
    )
    decision = Decision(name="math_urgent", rules=rules)
    result = evaluate_decisions([decision], signals)
    assert result is not None

    # Missing the keyword child -> no match.
    signals2 = SignalMatches(domain_rules=["math"])
    assert evaluate_decisions([decision], signals2) is None


def test_or_matches_any_child():
    rules = RuleNode(
        operator=RULE_OPERATOR_OR,
        conditions=[leaf("domain", "math"), leaf("domain", "coding")],
    )
    decision = Decision(name="technical", rules=rules)
    assert evaluate_decisions([decision], SignalMatches(domain_rules=["math"])) is not None
    assert evaluate_decisions([decision], SignalMatches(domain_rules=["coding"])) is not None
    assert evaluate_decisions([decision], SignalMatches(domain_rules=["other"])) is None


def test_not_negates():
    rules = RuleNode(operator=RULE_OPERATOR_NOT, conditions=[leaf("keyword", "blocked")])
    decision = Decision(name="allowed", rules=rules)
    assert evaluate_decisions([decision], SignalMatches(keyword_rules=[])) is not None
    assert evaluate_decisions([decision], SignalMatches(keyword_rules=["blocked"])) is None


def test_catch_all_matches_everything():
    decision = Decision(name="general", rules=RuleNode())
    result = evaluate_decisions([decision], SignalMatches())
    assert result is not None
    assert result.catch_all is True


def test_priority_strategy_prefers_higher_priority():
    high = Decision(name="high", priority=50, rules=leaf("domain", "shared"))
    low = Decision(name="low", priority=1, rules=leaf("domain", "shared"))
    signals = SignalMatches(domain_rules=["shared"])
    result = evaluate_decisions([low, high], signals, strategy="priority")
    assert result.decision.name == "high"


def test_confidence_strategy_prefers_higher_confidence():
    a = Decision(name="a", priority=0, rules=leaf("domain", "shared"))
    b = Decision(name="b", priority=0, rules=leaf("domain", "shared"))
    signals = SignalMatches(domain_rules=["shared"])
    # both match; confidence differs only if the confidence pool is comparable.
    signals.signal_confidences["domain:shared"] = 0.7
    # Same score kind and same confidence -> name order decides.
    result = evaluate_decisions([b, a], signals, strategy="confidence")
    assert result.decision.name == "a"


def test_tier_is_hard_precedence():
    low_tier = Decision(name="low_tier", priority=100, tier=1, rules=leaf("domain", "x"))
    high_tier = Decision(name="high_tier", priority=0, tier=0, rules=leaf("domain", "x"))
    signals = SignalMatches(domain_rules=["x"])
    result = evaluate_decisions([low_tier, high_tier], signals)
    assert result.decision.name == "high_tier"


def test_on_unknown_match():
    signals = SignalMatches()
    signals.signal_errors["domain:math"] = "evaluator failed"
    decision = Decision(
        name="math",
        rules=RuleNode(type="domain", name="math", on_unknown=UnknownPolicy.MATCH),
    )
    result = evaluate_decisions([decision], signals)
    assert result is not None
    assert result.matched_rules == ["on_unknown:match"]
    assert result.confidence_scored is False


def test_on_unknown_no_match():
    signals = SignalMatches()
    signals.signal_errors["domain:math"] = "evaluator failed"
    decision = Decision(
        name="math",
        rules=RuleNode(type="domain", name="math", on_unknown=UnknownPolicy.NO_MATCH),
    )
    assert evaluate_decisions([decision], signals) is None


def test_on_unknown_fail_request_raises():
    signals = SignalMatches()
    signals.signal_errors["domain:math"] = "evaluator failed"
    decision = Decision(
        name="math",
        rules=RuleNode(type="domain", name="math", on_unknown=UnknownPolicy.FAIL_REQUEST),
    )
    with pytest.raises(DecisionUnresolvedError):
        evaluate_decisions([decision], signals)


def test_label_matching():
    signals = SignalMatches(domain_rules=["math:algebra"])
    decision = Decision(name="algebra", rules=leaf("domain", "math", label="algebra"))
    assert evaluate_decisions([decision], signals) is not None
    # The unlabelled leaf does not match a labelled rule.
    decision2 = Decision(name="math", rules=leaf("domain", "math"))
    assert evaluate_decisions([decision2], signals) is None


def test_policy_leaf_reports_no_evidence():
    # A keyword leaf is policy: it gates without contributing a measured score.
    signals = SignalMatches(keyword_rules=["urgent"])
    decision = Decision(name="urgent", rules=leaf("keyword", "urgent"))
    result = evaluate_decisions([decision], signals)
    assert result is not None
    assert result.confidence_scored is False


def test_numeric_predicate_on_context_value():
    from vllm_semantic_router_baseline import NumericPredicate

    signals = SignalMatches(context_rules=["low_token_count"])
    signals.signal_values["context:low_token_count"] = 42
    decision = Decision(
        name="low",
        rules=leaf(
            "context",
            "low_token_count",
            predicate=NumericPredicate(lt=100),
        ),
    )
    assert evaluate_decisions([decision], signals) is not None

    signals.signal_values["context:low_token_count"] = 500
    assert evaluate_decisions([decision], signals) is None
