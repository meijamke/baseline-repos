"""Offline command-line demo of the vllm-semantic-router baseline.

Builds a small three-domain routing setup (math / coding / general) with three
candidate endpoints and prints the selected endpoint plus the ranking, for both
the static (category-score) and multi-factor selection paths.

Usage (from ``implementations/vllm-semantic-router/``)::

    python -m vllm_semantic_router_baseline "solve this integral"
    python -m vllm_semantic_router_baseline "sort a list in python"
    python -m vllm_semantic_router_baseline --multi-factor "linear algebra proof"

The demo's domain detection is a tiny offline keyword scan that stands in for
the upstream model-driven domain classifier (see README "Fidelity 边界"); the
decision layer and selection it feeds are the faithfully re-implemented code.
"""

from __future__ import annotations

import sys

from .candidates import ModelRef
from .catalog import IndexResult, ModelParams, ModelPricing
from .decisions import Decision, RuleNode, RULE_OPERATOR_OR
from .multi_factor import MultiFactorConfig
from .router import SemanticRouter
from .selector import SelectionMethod
from .signals import SignalMatches

_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "math": ["integral", "derivative", "linear algebra", "proof", "equation"],
    "coding": ["python", "code", "function", "sort", "bug", "refactor"],
}


def classify_offline(query: str) -> tuple[SignalMatches, str]:
    """Offline keyword-based domain scan (demo stand-in, not a re-implemented strategy)."""

    lowered = query.lower()
    signals = SignalMatches()
    domain = "general"
    confidence = 0.0
    for name, keywords in _DOMAIN_KEYWORDS.items():
        hits = [k for k in keywords if k in lowered]
        if hits:
            signals.domain_rules.append(name)
            signals.domain_rules.extend(f"{name}:{k}" for k in hits)
            domain = name
            confidence = 1.0
            break
    signals.signal_confidences[f"domain:{domain}"] = confidence
    return signals, domain


def demo_decisions() -> list[Decision]:
    math_refs = [
        ModelRef("math-expert", weight=1.0),
        ModelRef("generalist", weight=0.5),
    ]
    coding_refs = [
        ModelRef("code-expert", weight=1.0),
        ModelRef("generalist", weight=0.7),
    ]
    return [
        Decision(
            name="math",
            priority=20,
            model_refs=math_refs,
            rules=RuleNode(
                type="domain",
                name="math",
                operator=RULE_OPERATOR_OR,
                conditions=[
                    RuleNode(type="domain", name="math"),
                ],
            ),
        ),
        Decision(
            name="coding",
            priority=20,
            model_refs=coding_refs,
            rules=RuleNode(type="domain", name="coding"),
        ),
    ]


def demo_model_params() -> dict[str, ModelParams]:
    return {
        "math-expert": ModelParams(
            pricing=ModelPricing(
                currency="USD", prompt_per_1m=2.0, completion_per_1m=6.0
            ),
            index_results={"avg": IndexResult(score=0.86, coverage=1.0)},
            quality_index="avg",
            preferred_endpoints=["math-expert.hpc.local:8000"],
        ),
        "code-expert": ModelParams(
            pricing=ModelPricing(
                currency="USD", prompt_per_1m=1.0, completion_per_1m=3.0
            ),
            index_results={"avg": IndexResult(score=0.91, coverage=1.0)},
            quality_index="avg",
            preferred_endpoints=["code-expert.gpu.local:8000"],
        ),
        "generalist": ModelParams(
            pricing=ModelPricing(
                currency="USD", prompt_per_1m=0.5, completion_per_1m=1.5
            ),
            index_results={"avg": IndexResult(score=0.70, coverage=1.0)},
            quality_index="avg",
            preferred_endpoints=["generalist.cpu.local:8000"],
        ),
    }


def _static_router() -> SemanticRouter:
    from .static import Category

    return SemanticRouter(
        decisions=demo_decisions(),
        categories=[
            Category("math", {"math-expert": 0.95, "generalist": 0.55}),
            Category("coding", {"code-expert": 0.97, "generalist": 0.6}),
        ],
        model_params=demo_model_params(),
        selection_method=SelectionMethod.STATIC,
    )


def _multi_factor_router() -> SemanticRouter:
    config = MultiFactorConfig()
    config.quality_index = "avg"
    config.weights.quality = 0.7
    config.weights.latency = 0.1
    config.weights.cost = 0.2
    config.weights.load = 0.0
    # offline live signals per model
    tpot = {"math-expert": 0.4, "code-expert": 0.15, "generalist": 0.08}
    inflight = {"math-expert": 2, "code-expert": 12, "generalist": 40}

    def get_tpot(model, pct):
        return tpot.get(model)

    def get_inflight(model):
        return inflight.get(model, 0)

    return SemanticRouter(
        decisions=demo_decisions(),
        model_params=demo_model_params(),
        selection_method=SelectionMethod.MULTI_FACTOR,
        multi_factor_config=config,
        get_tpot=get_tpot,
        get_inflight=get_inflight,
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    use_mf = "--multi-factor" in argv
    queries = [a for a in argv if not a.startswith("--")]
    if not queries:
        queries = ["solve this integral"]

    router = _multi_factor_router() if use_mf else _static_router()

    for query in queries:
        signals, _ = classify_offline(query)
        decision = router.route(
            query,
            signals,
            input_tokens=500,
            expected_output_tokens=200,
            limit=None,
        )
        print(f"query    : {query}")
        print(f"category : {decision.category}")
        if not decision.matched:
            print("  -> no endpoint matched")
            continue
        print(f"endpoint : {decision.endpoint}  (model={decision.selected.model})")
        print(f"score    : {decision.score:+.4f}  confidence={decision.confidence:+.4f}")
        print("ranking  :")
        for ref, score in decision.ranking:
            print(f"  {ref.model:<12} {score:+.4f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())