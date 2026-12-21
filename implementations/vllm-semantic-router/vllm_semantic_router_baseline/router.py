"""End-to-end semantic router: signals → decision → endpoint selection.

This module ties the three faithfully re-implemented layers together, mirroring
the vLLM Semantic Router flow (commit ``d4ff85168b96634507330dc241bc424283b89361``):

1. evaluate decisions over matched signals — ``pkg/decision`` (see ``decisions.py``);
2. resolve the routing category — ``pkg/services/classification_category_result.go``
   L13-47 (a matched decision's name wins, else the domain classification, else
   the ``"other"`` fallback);
3. select the endpoint — ``pkg/selection`` (static / random / multi_factor).

The observation is the user query plus its derived ``SignalMatches``; the
candidate endpoints are ``ModelRef`` entries (model@device) whose quality/pricing
and live latency/load signals are supplied offline. The output is the selected
endpoint or a ranked list.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .candidates import CandidateScores, ModelRef
from .catalog import ModelParams
from .context import SelectionContext, SelectionResult
from .decisions import Decision, DecisionEngine, DecisionResult
from .multi_factor import (
    CandidateEstimate,
    MultiFactorConfig,
    MultiFactorSelector,
)
from .random import RandomSelector
from .selector import Registry, SelectionMethod, select
from .signals import DomainClassification, SignalMatches
from .static import Category, StaticSelector


@dataclass
class RouteDecision:
    """One routing decision: the selected endpoint plus the ranking behind it."""

    selected: ModelRef | None = None
    endpoint: str | None = None
    score: float = 0.0
    confidence: float = 0.0
    method: str = ""
    category: str = ""
    decision: DecisionResult | None = None
    ranking: list[tuple[ModelRef, float]] = field(default_factory=list)
    reasoning: str = ""

    @property
    def matched(self) -> bool:
        return self.selected is not None


class SemanticRouter:
    """The programmable decision layer over candidate model endpoints."""

    def __init__(
        self,
        decisions: list[Decision] | None = None,
        categories: list[Category] | None = None,
        model_params: dict[str, ModelParams] | None = None,
        selection_method: str = SelectionMethod.STATIC,
        multi_factor_config: MultiFactorConfig | None = None,
        strategy: str = "priority",
        get_tpot=None,
        get_ttft=None,
        get_inflight=None,
        get_load=None,
    ) -> None:
        self.decisions = list(decisions or [])
        self.categories = list(categories or [])
        self.model_params = dict(model_params or {})
        self.selection_method = selection_method
        self.multi_factor_config_obj = (
            multi_factor_config
            if multi_factor_config is not None
            else MultiFactorConfig()
        )
        self.strategy = strategy if strategy != "" else "priority"
        self.get_tpot = get_tpot
        self.get_ttft = get_ttft
        self.get_inflight = get_inflight
        self.get_load = get_load
        self._engine = DecisionEngine(self.decisions, self.strategy)
        self._registry = self._build_registry()

    # ── Registry ───────────────────────────────────────────────────────────

    def _build_registry(self) -> Registry:
        registry = Registry()
        static = StaticSelector()
        if self.categories:
            static.initialize_from_config(self.categories)
        registry.register(SelectionMethod.STATIC, static)
        registry.register(SelectionMethod.RANDOM, RandomSelector())
        registry.register(
            SelectionMethod.MULTI_FACTOR,
            self._build_multi_factor(),
        )
        return registry

    def _build_multi_factor(self) -> MultiFactorSelector:
        return MultiFactorSelector(
            config=self.multi_factor_config_obj,
            model_params=self.model_params,
            get_tpot=self.get_tpot,
            get_ttft=self.get_ttft,
            get_inflight=self.get_inflight,
            get_load=self.get_load,
        )

    # ── Routing ────────────────────────────────────────────────────────────

    def route(
        self,
        query: str,
        signals: SignalMatches,
        candidate_models: list[ModelRef] | None = None,
        domain: DomainClassification | None = None,
        input_tokens: int = 0,
        expected_output_tokens: int = 0,
        candidate_demands: dict | None = None,
        estimates: dict[ModelRef, CandidateEstimate] | None = None,
        limit: int | None = None,
    ) -> RouteDecision:
        """Route one observation over candidate endpoints.

        ``limit=1`` (default) returns a single selected endpoint; ``limit=None``
        returns the full ranking in :attr:`RouteDecision.ranking`.
        """

        decision_result = self._engine.evaluate_decisions_with_signals(signals)
        category = self._resolve_category(decision_result, signals, domain)

        candidates = self._candidate_models(decision_result, candidate_models)
        if not candidates:
            return RouteDecision(
                category=category,
                decision=decision_result,
                reasoning="no candidate endpoints available",
            )

        method = self._selection_method(decision_result)
        sel_ctx = SelectionContext(
            query=query,
            decision_name=(
                decision_result.decision.name if decision_result is not None else ""
            ),
            category_name=category,
            candidate_models=candidates,
            candidate_demands=dict(candidate_demands or {}),
            input_tokens=input_tokens,
            expected_output_tokens=expected_output_tokens,
        )

        selector = self._registry.get(method)
        if selector is None:
            selector = self._registry.get(SelectionMethod.STATIC)

        result = self._invoke(selector, method, sel_ctx, estimates)
        return self._build_route_decision(
            result, category, decision_result, candidates, limit
        )

    def rank(
        self,
        query: str,
        signals: SignalMatches,
        candidate_models: list[ModelRef] | None = None,
        **kwargs,
    ) -> list[tuple[ModelRef, float]]:
        """Return the full endpoint ranking (``limit=None``)."""

        return self.route(
            query, signals, candidate_models=candidate_models, limit=None, **kwargs
        ).ranking

    # ── Internals ──────────────────────────────────────────────────────────

    def _invoke(self, selector, method: str, sel_ctx: SelectionContext, estimates):
        if method == SelectionMethod.MULTI_FACTOR and isinstance(
            selector, MultiFactorSelector
        ):
            return selector.select(sel_ctx, estimates=estimates)
        return selector.select(sel_ctx)

    def _resolve_category(
        self,
        decision_result: DecisionResult | None,
        signals: SignalMatches,
        domain: DomainClassification | None,
    ) -> str:
        if decision_result is not None and decision_result.decision is not None:
            return decision_result.decision.name
        if domain is not None:
            return domain.category if domain.confidence_available else "other"
        return "other"

    def _candidate_models(
        self,
        decision_result: DecisionResult | None,
        override: list[ModelRef] | None,
    ) -> list[ModelRef]:
        if (
            decision_result is not None
            and decision_result.decision is not None
            and decision_result.decision.model_refs
        ):
            return list(decision_result.decision.model_refs)
        return list(override or [])

    def _selection_method(self, decision_result: DecisionResult | None) -> str:
        if (
            decision_result is not None
            and decision_result.decision is not None
            and decision_result.decision.algorithm is not None
            and decision_result.decision.algorithm.type
        ):
            return decision_result.decision.algorithm.type
        return self.selection_method

    def _build_route_decision(
        self,
        result: SelectionResult,
        category: str,
        decision_result: DecisionResult | None,
        candidates: list[ModelRef],
        limit: int | None,
    ) -> RouteDecision:
        selected = result.selected_candidate
        ranking = self._ranking(result, candidates)
        if limit is None:
            limit = len(ranking)
        ranking = ranking[:limit] if limit is not None else ranking
        return RouteDecision(
            selected=selected,
            endpoint=self._endpoint_for(selected),
            score=result.score,
            confidence=result.confidence,
            method=result.method,
            category=category,
            decision=decision_result,
            ranking=ranking,
            reasoning=result.reasoning,
        )

    def _ranking(
        self, result: SelectionResult, candidates: list[ModelRef]
    ) -> list[tuple[ModelRef, float]]:
        ordered = result.order_candidates(candidates)
        if result.candidate_scores is not None:
            return [
                (ref, result.candidate_scores.get(ref) or 0.0) for ref in ordered
            ]
        return [(ref, result.all_scores.get(ref.model, 0.0)) for ref in ordered]

    def _endpoint_for(self, ref: ModelRef | None) -> str | None:
        if ref is None:
            return None
        params = self.model_params.get(ref.model)
        if params is not None:
            if params.preferred_endpoints:
                return params.preferred_endpoints[0]
            if params.deployment:
                return params.deployment
        return ref.model
