"""weave_router: a pure-Python, offline replica of weave-os/router's core
cost-quality routing strategy.

Faithful to ``weave-os/router`` commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``. See ``README.md`` for the source
map, the fidelity boundary and how to run it.
"""

from . import escalation, effort, ordinal_tail, roster, selection
from .classifier import (
    CANONICAL_CLASS_ORDER,
    Classifier,
    ClassifierOutput,
    HeuristicClassifier,
    Observation,
)
from .cost_gate import (
    AuthoritativeGuards,
    AuthoritativeHold,
    AuthoritativeVerdict,
    CostGateConfig,
    DEFAULT_DOWNGRADE_HYSTERESIS_TURNS,
    DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD,
    FreshDecision,
    Pin,
)
from .ordinal_tail import OrdinalTailShadow, compute_ordinal_tail_shadow
from .roster import Roster, load, parse
from .selector import FallbackGroup, SelectionInput, SelectionPick, Selector
from .router import Decision, Router

SOURCE_COMMIT_SHA = "5d34380ac814a3ae076de12acd52ebce0c4298a5"
UPSTREAM_REPO = "https://github.com/weave-os/router"

__all__ = [
    "SOURCE_COMMIT_SHA",
    "UPSTREAM_REPO",
    "Roster",
    "load",
    "parse",
    "Router",
    "Decision",
    "Selector",
    "SelectionInput",
    "SelectionPick",
    "FallbackGroup",
    "Classifier",
    "ClassifierOutput",
    "HeuristicClassifier",
    "Observation",
    "CANONICAL_CLASS_ORDER",
    "AuthoritativeGuards",
    "AuthoritativeHold",
    "AuthoritativeVerdict",
    "CostGateConfig",
    "FreshDecision",
    "Pin",
    "OrdinalTailShadow",
    "compute_ordinal_tail_shadow",
    "DEFAULT_UPGRADE_CONFIDENCE_THRESHOLD",
    "DEFAULT_DOWNGRADE_HYSTERESIS_TURNS",
]

__version__ = "0.1.0"