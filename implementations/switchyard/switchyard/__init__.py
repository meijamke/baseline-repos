"""NVIDIA-NeMo/Switchyard — offline Python re-implementation of the routing core.

This package is a faithful strategy re-implementation of Switchyard's
``crates/libsy`` stage router (cost/performance tradeoff between an efficient
and a capable tier) and its cache-aware cost gate (a budget/cost constraint on
discretionary model switches). It is **not** the official Rust library.

Upstream commit this port is based on: ``91549522e52d991d1a3cf3bc89d41a10f8a89ff1``
(``NVIDIA-NeMo/Switchyard``). See README.md for the full fidelity boundary.
"""

from .stage import (
    CodingAgentDimensions,
    DecisionSource,
    PickOutcome,
    PickerMode,
    ScoreResult,
    StageRouter,
    Tier,
    dimensions_from_signal,
    override_reason,
    pick_tier,
    score_signal,
)
from .tool_signals import (
    ToolSemantic,
    ToolSignals,
    classify_text,
    classify_tool_call,
    extract_tool_signals,
)
from .costs import (
    Pricing,
    Rates,
    RecordedCost,
    cache_write_cost,
    compare_estimates,
)
from .cache_aware import (
    CacheAware,
    SessionCall,
    SessionState,
    UsagePrediction,
    predict_cache,
    predict_usage,
)

__all__ = [
    "CodingAgentDimensions",
    "DecisionSource",
    "PickOutcome",
    "PickerMode",
    "ScoreResult",
    "StageRouter",
    "Tier",
    "dimensions_from_signal",
    "override_reason",
    "pick_tier",
    "score_signal",
    "ToolSemantic",
    "ToolSignals",
    "classify_text",
    "classify_tool_call",
    "extract_tool_signals",
    "Pricing",
    "Rates",
    "RecordedCost",
    "cache_write_cost",
    "compare_estimates",
    "CacheAware",
    "SessionCall",
    "SessionState",
    "UsagePrediction",
    "predict_cache",
    "predict_usage",
]

__all__ = list(dict.fromkeys(__all__))
