"""vllm-semantic-router baseline: programmable decision layer + routing signals.

A self-contained, offline-reproducible Python re-implementation of the core
"semantic routing" decision layer of `vllm-project/semantic-router
<https://github.com/vllm-project/semantic-router>`_ (Apache-2.0), commit
``d4ff85168b96634507330dc241bc424283b89361``. It re-implements, faithfully and in
pure Python, the three layers that make up an in-request routing decision:

* **routing signals** (:mod:`signals`) — matched keyword / domain / safety / …
  signal sets and their measured-vs-policy score kinds;
* **programmable decisions** (:mod:`decisions`) — a three-valued boolean rule tree
  over signals, with tiered, priority/confidence-ranked best-match selection;
* **endpoint selection** (:mod:`selector` / :mod:`static` / :mod:`random` /
  :mod:`multi_factor`) — static category scores, uniform random, and the
  weighted / lexicographic / utility multi-factor objectives over
  quality / latency / cost / load signals with hard SLO ceilings.

:class:`~vllm_semantic_router_baseline.router.SemanticRouter` ties them together:
input ``observation (query + matched signals) + candidate endpoints`` and get out
the selected endpoint or a ranked list.

Everything runs offline with only the Python standard library: no downloaded
model, no paid API, no live device.
"""

from .candidates import (
    CandidateScore,
    CandidateScores,
    ModelRef,
    ScoreDirection,
)
from .catalog import IndexResult, ModelParams, ModelPricing
from .context import SelectionContext, SelectionError, SelectionResult
from .decisions import (
    Decision,
    DecisionAction,
    DecisionEngine,
    DecisionResult,
    DecisionUnresolvedError,
    RuleNode,
    RULE_OPERATOR_AND,
    RULE_OPERATOR_NOT,
    RULE_OPERATOR_OR,
    UnknownPolicy,
    evaluate_decisions,
)
from .multi_factor import (
    CandidateDemand,
    CandidateEstimate,
    MultiFactorConfig,
    MultiFactorObjective,
    MultiFactorPriority,
    MultiFactorSLO,
    MultiFactorSelector,
    MultiFactorWeights,
)
from .random import RandomSelector
from .router import RouteDecision, SemanticRouter
from .selector import (
    AlgorithmTier,
    Dependency,
    DependencyType,
    Registry,
    SelectionMethod,
    Selector,
)
from .signals import (
    Classification,
    DomainClassification,
    NumericPredicate,
    ScoreKind,
    SignalMatches,
)
from .static import Category, StaticSelector

__all__ = [
    "AlgorithmTier",
    "CandidateDemand",
    "CandidateEstimate",
    "CandidateScore",
    "CandidateScores",
    "Category",
    "Classification",
    "Decision",
    "DecisionAction",
    "DecisionEngine",
    "DecisionResult",
    "DecisionUnresolvedError",
    "Dependency",
    "DependencyType",
    "DomainClassification",
    "IndexResult",
    "ModelParams",
    "ModelPricing",
    "ModelRef",
    "MultiFactorConfig",
    "MultiFactorObjective",
    "MultiFactorPriority",
    "MultiFactorSelector",
    "MultiFactorSLO",
    "MultiFactorWeights",
    "NumericPredicate",
    "RandomSelector",
    "Registry",
    "RouteDecision",
    "RULE_OPERATOR_AND",
    "RULE_OPERATOR_NOT",
    "RULE_OPERATOR_OR",
    "RuleNode",
    "ScoreDirection",
    "ScoreKind",
    "SelectionContext",
    "SelectionError",
    "SelectionMethod",
    "SelectionResult",
    "Selector",
    "SemanticRouter",
    "SignalMatches",
    "StaticSelector",
    "UnknownPolicy",
    "evaluate_decisions",
]

__version__ = "0.1.0"