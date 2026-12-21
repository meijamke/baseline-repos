"""Multi-factor selector: weighted / lexicographic / utility objectives over
quality, latency, cost and load signals.

Faithful Python re-implementation of ``pkg/selection/multi_factor.go`` and
``pkg/selection/multi_factor_objective.go`` plus the config shapes in
``config/selection_config.go``, of vllm-project/semantic-router commit
``d4ff85168b96634507330dc241bc424283b89361``.

* Objective strategies and factors mirror selection_config.go L130-145; the
  config shapes mirror selection_config.go L73-233.
* ``MultiFactorWeights`` mirror multi_factor.go L83-92 (the four ranking factors;
  ``kv_pressure`` / ``headroom`` / ``queue`` / ``cache_affinity`` are zeroed).
* Signal gathering mirrors multi_factor.go L356-384; SLO filtering L501-539;
  quality floor/evidence L386-439; scoring L698-723; extrema L661-692; weight
  normalization L752-771.
* The three objectives mirror multi_factor_objective.go L63-227.

Fidelity boundary: in Go the latency/load signals are scraped from a runtime
(vLLM router metrics / inflight) and the ``utility`` objective normally reads
per-request ``candidate_success`` / ``output_length`` estimates from a System One
model runtime (config/selection_config.go L158-169). The offline baseline takes
those signals as deterministic injected inputs instead of a live runtime, and
runs ``utility`` against the same injected signals when estimates are supplied;
no external service or real device is contacted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .catalog import (
    ModelParams,
    effective_cost_per_1m,
    estimated_request_cost,
)
from .candidates import CandidateScore, CandidateScores, ModelRef, ScoreDirection
from .context import (
    ERR_NO_ELIGIBLE_CANDIDATES,
    SelectionContext,
    SelectionResult,
    SelectionError,
    validate_selection_context,
)
from .selector import AlgorithmTier, Selector, SelectionMethod

# Objective strategies / factors (selection_config.go L130-145).
OBJECTIVE_WEIGHTED = "weighted"
OBJECTIVE_LEXICOGRAPHIC = "lexicographic"
OBJECTIVE_UTILITY = "utility"

FACTOR_QUALITY = "quality"
FACTOR_LATENCY = "latency"
FACTOR_COST = "cost"
FACTOR_LOAD = "load"

QUALITY_ON_MISSING_EXCLUDE = "exclude"
QUALITY_ON_MISSING_DISABLE = "disable_quality"

DEFAULT_LATENCY_PERCENTILE = 95
DEFAULT_ON_NO_CANDIDATES = "cheapest"


@dataclass
class MultiFactorPriority:
    """One lexicographic comparison step (multi_factor.go L70-75)."""

    factor: str = FACTOR_QUALITY
    tolerance: float = 0.0


@dataclass
class MultiFactorObjective:
    """How factors are compared (multi_factor.go L62-68)."""

    strategy: str = OBJECTIVE_WEIGHTED
    priorities: list[MultiFactorPriority] = field(default_factory=list)
    value_per_success: float = 0.0


@dataclass
class MultiFactorWeights:
    """Per-signal weights; active weights are normalized to sum to 1."""

    quality: float = 0.25
    latency: float = 0.25
    cost: float = 0.25
    load: float = 0.25
    kv_pressure: float = 0.0
    headroom: float = 0.0
    queue: float = 0.0
    cache_affinity: float = 0.0


@dataclass
class MultiFactorSLO:
    """Hard ceilings; a zero value means "no ceiling" (multi_factor.go L96-104)."""

    max_tpot_ms: float = 0.0
    max_ttft_ms: float = 0.0
    max_cost_per_1m: float = 0.0
    max_inflight: int = 0
    max_estimated_cost: float = 0.0


@dataclass
class CandidateDemand:
    """Provider-rendered budget for one candidate (cost context, L588-593)."""

    input_tokens: int = 0
    max_output_tokens: int | None = None


@dataclass
class CandidateEstimate:
    """One per-request candidate estimate (candidate_estimate_selection.go L131-144)."""

    success_probability: float | None = None
    estimated_cost: float | None = None


@dataclass
class MultiFactorConfig:
    """Configuration of the multi_factor selector (multi_factor.go L39-57)."""

    objective: MultiFactorObjective = field(default_factory=MultiFactorObjective)
    weights: MultiFactorWeights = field(default_factory=MultiFactorWeights)
    slo: MultiFactorSLO = field(default_factory=MultiFactorSLO)
    quality_index: str = ""
    quality_on_missing: str = QUALITY_ON_MISSING_DISABLE
    quality_min_coverage: float = 0.0
    quality_min_score: float | None = None
    latency_percentile: int = DEFAULT_LATENCY_PERCENTILE
    latency_metric: str = ""
    on_no_candidates: str = DEFAULT_ON_NO_CANDIDATES
    expected_output_tokens: int | None = None


# ── Signal source callables (multi_factor.go L136-141) ──────────────────────
GetLatency = Callable[[str, int], float | None]  # model, percentile -> seconds


@dataclass
class _SignalSet:
    candidate: ModelRef
    quality: float = 0.0
    has_q: bool = False
    evidence: object | None = None
    latency: float = 0.0
    has_lat: bool = False
    latency_metric: str = ""
    cost: float = 0.0
    has_cost: bool = False
    load: float = 0.0


@dataclass
class _Extrema:
    quality: float = math.inf
    latency: float = math.inf
    cost: float = math.inf
    load: float = math.inf
    max_quality: float = -math.inf
    max_latency: float = -math.inf
    max_cost: float = -math.inf
    max_load: float = -math.inf
    has_q: bool = False
    has_lat: bool = False
    has_cost: bool = False


class MultiFactorSelector(Selector):
    """Compares quality/latency/cost/load with a weighted or ordered objective."""

    def __init__(
        self,
        config: MultiFactorConfig | None = None,
        model_params: dict[str, ModelParams] | None = None,
        get_tpot: GetLatency | None = None,
        get_ttft: GetLatency | None = None,
        get_inflight: Callable[[str], int] | None = None,
        get_load: Callable[[str], float] | None = None,
    ) -> None:
        self.config = config if config is not None else MultiFactorConfig()
        self.model_params = dict(model_params or {})
        self.get_tpot = get_tpot or (lambda model, pct: None)
        self.get_ttft = get_ttft or (lambda model, pct: None)
        self.get_inflight = get_inflight or (lambda model: 0)
        self.get_load = get_load

        _normalize_weights(self.config.weights)
        _normalize_objective(self.config.objective)
        if self.config.latency_percentile <= 0 or self.config.latency_percentile > 100:
            self.config.latency_percentile = DEFAULT_LATENCY_PERCENTILE
        if self.config.on_no_candidates == "":
            self.config.on_no_candidates = DEFAULT_ON_NO_CANDIDATES
        if self.config.quality_on_missing == "":
            self.config.quality_on_missing = QUALITY_ON_MISSING_DISABLE

    def method(self) -> str:
        return SelectionMethod.MULTI_FACTOR

    def tier(self) -> str:
        return AlgorithmTier.SUPPORTED

    # ── Select ─────────────────────────────────────────────────────────────

    def select(
        self,
        sel_ctx: SelectionContext,
        estimates: dict[ModelRef, CandidateEstimate] | None = None,
    ) -> SelectionResult:
        """Apply hard eligibility filters, then the configured objective.

        Mirrors ``Select`` (multi_factor.go L192-230). ``estimates`` carries
        per-request candidate estimates; when supplied the objective may read
        them (utility objective) exactly as the Go ``apply`` mode does.
        """

        validate_selection_context(sel_ctx)
        eligible, dropped = self._apply_slo_filter(sel_ctx.candidate_models, sel_ctx)
        if len(eligible) == 0:
            return self._apply_no_candidate_policy(sel_ctx, "slo", len(dropped))
        if estimates is not None:
            return self._select_with_estimates(sel_ctx, eligible, dropped, estimates)
        signals = self._gather_signals(eligible, sel_ctx)
        return self._select_within_slo(sel_ctx, eligible, dropped, signals, None)

    # ── Pipeline stages ────────────────────────────────────────────────────

    def _apply_slo_filter(
        self, candidates: list[ModelRef], sel_ctx: SelectionContext
    ) -> tuple[list[ModelRef], list[ModelRef]]:
        kept: list[ModelRef] = []
        dropped: list[ModelRef] = []
        for c in candidates:
            if self._exceeds_slo(c.model, sel_ctx):
                dropped.append(c)
            else:
                kept.append(c)
        return kept, dropped

    def _exceeds_slo(self, model: str, sel_ctx: SelectionContext) -> bool:
        slo = self.config.slo
        pct = self.config.latency_percentile
        if slo.max_tpot_ms > 0:
            v = self.get_tpot(model, pct)
            if v is not None and v * 1000 > slo.max_tpot_ms:
                return True
        if slo.max_ttft_ms > 0:
            v = self.get_ttft(model, pct)
            if v is not None and v * 1000 > slo.max_ttft_ms:
                return True
        if slo.max_cost_per_1m > 0:
            params = self.model_params.get(model)
            if params is not None:
                in_tok, out_tok = self._cost_context(model, sel_ctx)
                rate = effective_cost_per_1m(params.pricing, in_tok, out_tok)
                if rate is not None and rate > slo.max_cost_per_1m:
                    return True
        if slo.max_inflight > 0:
            if self.get_inflight(model) > slo.max_inflight:
                return True
        return False

    def _gather_signals(
        self, candidates: list[ModelRef], sel_ctx: SelectionContext
    ) -> list[_SignalSet]:
        out: list[_SignalSet] = []
        for c in candidates:
            sig = _SignalSet(candidate=c)
            params = self.model_params.get(c.model)
            if params is not None:
                result = params.evidence_result_at(
                    self.config.quality_index, c.reasoning_effort
                )
                if (
                    result is not None
                    and result.coverage >= self.config.quality_min_coverage
                ):
                    sig.quality = result.score
                    sig.has_q = True
                    sig.evidence = result
                in_tok, out_tok = self._cost_context(c.model, sel_ctx)
                cost = estimated_request_cost(params.pricing, in_tok, out_tok)
                if cost is not None:
                    sig.cost = cost
                    sig.has_cost = True
            v, metric = self._latency_measurement(c.model)
            if v is not None:
                sig.latency = v
                sig.has_lat = True
                sig.latency_metric = metric
            sig.load = float(self.get_inflight(c.model))
            if self.get_load is not None:
                sig.load = self.get_load(c.model)
            out.append(sig)
        return out

    def _latency_measurement(self, model: str) -> tuple[float | None, str]:
        pct = self.config.latency_percentile
        metric = self.config.latency_metric
        if metric == "ttft":
            return self.get_ttft(model, pct), "ttft"
        if metric == "tpot":
            return self.get_tpot(model, pct), "tpot"
        v = self.get_tpot(model, pct)
        if v is not None:
            return v, "tpot"
        v = self.get_ttft(model, pct)
        if v is not None:
            return v, "ttft"
        return None, ""

    def _apply_quality_floor(
        self, candidates: list[ModelRef], signals: list[_SignalSet]
    ) -> tuple[list[ModelRef], list[_SignalSet], int]:
        if self.config.quality_min_score is None:
            return candidates, signals, 0
        kept_c: list[ModelRef] = []
        kept_s: list[_SignalSet] = []
        excluded = 0
        for index, signal in enumerate(signals):
            if not signal.has_q or signal.quality < self.config.quality_min_score:
                excluded += 1
                continue
            kept_c.append(candidates[index])
            kept_s.append(signal)
        return kept_c, kept_s, excluded

    def _apply_quality_evidence_policy(
        self, candidates: list[ModelRef], signals: list[_SignalSet]
    ) -> tuple[list[ModelRef], list[_SignalSet], int, bool]:
        if not self._quality_relevant():
            return candidates, signals, 0, False
        missing = sum(1 for s in signals if not s.has_q)
        if missing == 0:
            return candidates, signals, 0, False
        if self.config.quality_on_missing == QUALITY_ON_MISSING_EXCLUDE:
            kept_c = [candidates[i] for i, s in enumerate(signals) if s.has_q]
            kept_s = [s for s in signals if s.has_q]
            return kept_c, kept_s, missing, False
        for signal in signals:
            signal.has_q = False
        return candidates, signals, 0, True

    def _quality_relevant(self) -> bool:
        if self.config.objective.strategy != OBJECTIVE_LEXICOGRAPHIC:
            return self.config.weights.quality > 0
        return any(
            p.factor == FACTOR_QUALITY for p in self.config.objective.priorities
        )

    def _cost_context(
        self, model: str, sel_ctx: SelectionContext
    ) -> tuple[int, int]:
        input_tokens = sel_ctx.input_tokens
        output_tokens = sel_ctx.expected_output_tokens
        if self.config.expected_output_tokens is not None:
            output_tokens = self.config.expected_output_tokens
            if sel_ctx.expected_output_tokens > 0:
                output_tokens = min(output_tokens, sel_ctx.expected_output_tokens)
        demand = sel_ctx.candidate_demands.get(model)
        if demand is not None:
            input_tokens = demand.input_tokens
            if demand.max_output_tokens is not None:
                output_tokens = min(output_tokens, demand.max_output_tokens)
        return input_tokens, output_tokens

    # ── Objective comparison ───────────────────────────────────────────────

    def _objective_strategy(self, estimated: bool) -> str:
        if (
            self.config.objective.strategy == OBJECTIVE_UTILITY
            and not estimated
        ):
            return OBJECTIVE_WEIGHTED
        return self.config.objective.strategy

    def _choose_candidate(
        self,
        signals: list[_SignalSet],
        mins: _Extrema,
        maxs: _Extrema,
        estimated: bool,
    ) -> tuple[int, list[float], float, float, list[int] | None, object | None]:
        strategy = self._objective_strategy(estimated)
        survivors: list[int] | None = None
        trace = None
        if strategy == OBJECTIVE_LEXICOGRAPHIC:
            best_index, scores, best_score, second_best, survivors, trace = (
                self._choose_lexicographic(signals)
            )
        elif strategy == OBJECTIVE_UTILITY:
            best_index, scores, best_score, second_best = self._choose_utility(
                signals
            )
        else:
            best_index, scores, best_score, second_best = self._choose_weighted(
                signals, mins, maxs
            )

        rows = CandidateScores(
            [
                CandidateScore(
                    candidate=s.candidate,
                    score=scores[i],
                    evidence=s.evidence if s.has_q else None,
                )
                for i, s in enumerate(signals)
            ]
        )
        winner = rows.best(ScoreDirection.HIGHER_IS_BETTER, self._quality_relevant())
        if winner >= 0:
            best_index = winner
        return best_index, scores, best_score, second_best, survivors, trace

    def _choose_weighted(
        self, signals: list[_SignalSet], mins: _Extrema, maxs: _Extrema
    ) -> tuple[int, list[float], float, float]:
        scores: list[float] = []
        best_index = 0
        best_score = -math.inf
        second_best = -math.inf
        for index, signal in enumerate(signals):
            score = self._score_candidate(signal, mins, maxs)
            scores.append(score)
            if score > best_score:
                second_best = best_score
                best_score = score
                best_index = index
            elif score > second_best:
                second_best = score
        return best_index, scores, best_score, second_best

    def _choose_utility(
        self, signals: list[_SignalSet]
    ) -> tuple[int, list[float], float, float]:
        value = self.config.objective.value_per_success
        scores: list[float] = []
        best_index = 0
        best_score = -math.inf
        second_best = -math.inf
        for index, signal in enumerate(signals):
            score = value * signal.quality - signal.cost
            scores.append(score)
            if score > best_score:
                best_score, second_best, best_index = score, best_score, index
            elif score > second_best:
                second_best = score
        return best_index, scores, best_score, second_best

    def _choose_lexicographic(
        self, signals: list[_SignalSet]
    ) -> tuple[int, list[float], float, float, list[int], object]:
        active = list(range(len(signals)))
        candidate_scores = [0.0] * len(signals)
        priorities = self.config.objective.priorities
        denominator = float(len(priorities) + 1)
        trace_stages: list[dict] = []
        for stage, priority in enumerate(priorities):
            values: dict[int, float] = {}
            best = 0.0
            best_set = False
            higher_is_better = False
            for index in active:
                value, available, higher = _factor_value(signals[index], priority.factor)
                if not available:
                    continue
                values[index] = value
                higher_is_better = higher
                if not best_set or (higher and value > best) or (not higher and value < best):
                    best = value
                    best_set = True
            retained: list[int] = []
            for index in active:
                value, available = (values.get(index), index in values)
                if available and _within_relative_tolerance(
                    value, best, higher_is_better, priority.tolerance
                ):
                    retained.append(index)
                    continue
                candidate_scores[index] = stage / denominator
            trace_stages.append(
                {
                    "factor": priority.factor,
                    "tolerance": priority.tolerance,
                    "best": best,
                    "best_set": best_set,
                }
            )
            active = retained
            if len(active) == 1:
                break
        survivors = list(active)
        for index in active:
            candidate_scores[index] = 1.0
        winner = active[0]
        second_best = -math.inf
        for index in range(len(signals)):
            if index == winner:
                continue
            second_best = max(second_best, candidate_scores[index])
        return winner, candidate_scores, 1.0, second_best, survivors, trace_stages

    def _score_candidate(
        self, sig: _SignalSet, mins: _Extrema, maxs: _Extrema
    ) -> float:
        w = self.config.weights
        score = 0.0
        active_weight = 0.0
        if w.quality > 0 and maxs.has_q and sig.has_q:
            score += w.quality * _normalize_direct(sig.quality, mins.quality, maxs.max_quality)
            active_weight += w.quality
        if w.latency > 0 and maxs.has_lat and sig.has_lat:
            score += w.latency * _normalize_inverted(
                sig.latency, mins.latency, maxs.max_latency
            )
            active_weight += w.latency
        if w.cost > 0 and maxs.has_cost and sig.has_cost:
            score += w.cost * _normalize_inverted(sig.cost, mins.cost, maxs.max_cost)
            active_weight += w.cost
        if w.load > 0:
            score += w.load * _normalize_inverted(sig.load, mins.load, maxs.max_load)
            active_weight += w.load
        if active_weight == 0:
            return 0.0
        return score / active_weight

    # ── No-candidate policy ────────────────────────────────────────────────

    def _apply_no_candidate_policy(
        self, sel_ctx: SelectionContext, cause: str, excluded: int
    ) -> SelectionResult:
        policy = self.config.on_no_candidates.strip().lower()
        if policy == "fail":
            raise SelectionError(
                f"{ERR_NO_ELIGIBLE_CANDIDATES}: multi_factor excluded all "
                f"{excluded} candidates by {cause}"
            )
        if policy == "first":
            c = sel_ctx.candidate_models[0]
            return self._no_candidate_result(
                c, f"all_candidates_excluded_by_{cause}:first"
            )
        c = self._cheapest_candidate(sel_ctx.candidate_models, sel_ctx)
        return self._no_candidate_result(
            c, f"all_candidates_excluded_by_{cause}:cheapest"
        )

    def _cheapest_candidate(
        self, candidates: list[ModelRef], sel_ctx: SelectionContext
    ) -> ModelRef:
        best = candidates[0]
        best_cost = math.inf
        for c in candidates:
            cost = math.inf
            params = self.model_params.get(c.model)
            if params is not None:
                in_tok, out_tok = self._cost_context(c.model, sel_ctx)
                estimate = estimated_request_cost(params.pricing, in_tok, out_tok)
                if estimate is not None:
                    cost = estimate
            if cost < best_cost:
                best_cost = cost
                best = c
        return best

    def _no_candidate_result(self, c: ModelRef, reason: str) -> SelectionResult:
        return SelectionResult(
            eligible_models=[c],
            selected_model=c.model,
            selected_candidate=c,
            lora_name=c.lora_name,
            score=0.0,
            confidence=0.0,
            method=SelectionMethod.MULTI_FACTOR,
            tier=AlgorithmTier.SUPPORTED,
            reasoning=f"multi_factor no-candidate policy: {reason}",
        )

    # ── Estimates path (utility objective / estimated-cost ceiling) ─────────

    def _select_with_estimates(
        self,
        sel_ctx: SelectionContext,
        eligible: list[ModelRef],
        dropped: list[ModelRef],
        estimates: dict[ModelRef, CandidateEstimate],
    ) -> SelectionResult:
        signals = self._gather_signals(eligible, sel_ctx)
        return self._select_within_slo(
            sel_ctx, eligible, dropped, signals, estimates
        )

    def _select_within_slo(
        self,
        sel_ctx: SelectionContext,
        kept: list[ModelRef],
        dropped: list[ModelRef],
        signals: list[_SignalSet],
        estimates: dict[ModelRef, CandidateEstimate] | None,
    ) -> SelectionResult:
        estimated_by_id: dict[tuple, CandidateEstimate] | None = None
        estimated_cost_excluded = 0
        if estimates is not None:
            estimated_by_id = {_cand_id(k): v for k, v in estimates.items()}
            kept, signals, estimated_cost_excluded = self._apply_estimated_cost_ceiling(
                kept, signals, estimated_by_id
            )
            if len(kept) == 0:
                return self._apply_no_candidate_policy(
                    sel_ctx, "estimated_cost", estimated_cost_excluded
                )

        kept, signals, _ = self._apply_quality_floor(kept, signals)
        if len(kept) == 0:
            # quality floor excluded every candidate.
            return self._apply_quality_floor_policy(sel_ctx, kept, signals)
        kept, signals, quality_excluded, quality_disabled = (
            self._apply_quality_evidence_policy(kept, signals)
        )
        if len(kept) == 0:
            return self._apply_no_candidate_policy(
                sel_ctx, "quality_evidence", quality_excluded
            )

        applied = estimated_by_id is not None
        if applied:
            self._apply_estimated_signals(signals, estimated_by_id)

        mins, maxs = _signal_extrema(signals)
        best_idx, scores, best_score, second_best, survivors, trace = self._choose_candidate(
            signals, mins, maxs, applied
        )
        chosen = kept[best_idx]

        confidence = 0.5
        if second_best != -math.inf and best_score > 0:
            gap = best_score - second_best
            if gap < 0:
                gap = 0
            confidence = min(1.0, gap / best_score + 0.5)
        elif len(kept) == 1:
            confidence = 1.0

        rows = CandidateScores(
            [
                CandidateScore(
                    candidate=s.candidate,
                    score=scores[i],
                    evidence=s.evidence if s.has_q else None,
                )
                for i, s in enumerate(signals)
            ]
        )
        reasoning = (
            f"multi_factor: objective={self.config.objective.strategy} "
            f"weights(q={self.config.weights.quality:.2f} "
            f"l={self.config.weights.latency:.2f} "
            f"c={self.config.weights.cost:.2f} "
            f"L={self.config.weights.load:.2f}) "
            f"kept={len(kept)}, dropped={len(dropped)}"
        )
        if applied:
            reasoning += f", estimates applied, estimated_cost_excluded={estimated_cost_excluded}"

        return SelectionResult(
            eligible_models=self._eligible_models(kept, survivors),
            selected_model=chosen.model,
            selected_candidate=chosen,
            lora_name=chosen.lora_name,
            score=best_score,
            confidence=confidence,
            method=SelectionMethod.MULTI_FACTOR,
            tier=AlgorithmTier.SUPPORTED,
            reasoning=reasoning,
            all_scores=rows.diagnostics(),
            candidate_scores=rows,
            score_direction=ScoreDirection.HIGHER_IS_BETTER,
        )

    def _apply_quality_floor_policy(
        self, sel_ctx: SelectionContext, original_kept: list[ModelRef], signals: list[_SignalSet]
    ) -> SelectionResult:
        # faithful to the quality_floor branch of selectWithinSLO (remaining
        # candidates were all excluded); the excluded count is len(original).
        return self._apply_no_candidate_policy(sel_ctx, "quality_floor", len(original_kept))

    def _eligible_models(
        self, kept: list[ModelRef], survivors: list[int] | None
    ) -> list[ModelRef]:
        if survivors is not None:
            return [kept[i] for i in survivors]
        slo = self.config.slo
        slo_active = any(
            [
                slo.max_tpot_ms > 0,
                slo.max_ttft_ms > 0,
                slo.max_cost_per_1m > 0,
                slo.max_inflight > 0,
                slo.max_estimated_cost > 0,
            ]
        )
        if (
            not slo_active
            and self.config.quality_min_score is None
            and (
                not self._quality_relevant()
                or self.config.quality_on_missing != QUALITY_ON_MISSING_EXCLUDE
            )
        ):
            return []
        return list(kept)

    def _apply_estimated_cost_ceiling(
        self,
        candidates: list[ModelRef],
        signals: list[_SignalSet],
        estimated: dict[tuple, CandidateEstimate],
    ) -> tuple[list[ModelRef], list[_SignalSet], int]:
        ceiling = self.config.slo.max_estimated_cost
        if ceiling <= 0:
            return candidates, signals, 0
        kept_c: list[ModelRef] = []
        kept_s: list[_SignalSet] = []
        excluded = 0
        for index, candidate in enumerate(candidates):
            est = estimated.get(_cand_id(candidate))
            cost = est.estimated_cost if est is not None else None
            if cost is not None and cost > ceiling:
                excluded += 1
                continue
            kept_c.append(candidate)
            kept_s.append(signals[index])
        return kept_c, kept_s, excluded

    def _apply_estimated_signals(
        self, signals: list[_SignalSet], estimated: dict[tuple, CandidateEstimate]
    ) -> None:
        for signal in signals:
            est = estimated.get(_cand_id(signal.candidate))
            signal.quality, signal.has_q, signal.evidence = 0.0, False, None
            if est is not None and est.success_probability is not None:
                signal.quality, signal.has_q = est.success_probability, True
            signal.cost, signal.has_cost = 0.0, False
            if est is not None and est.estimated_cost is not None:
                signal.cost, signal.has_cost = est.estimated_cost, True


# ── Module helpers ──────────────────────────────────────────────────────────


def _cand_id(ref: ModelRef) -> tuple:
    from .candidates import candidate_identity

    return candidate_identity(ref)


def _factor_value(signal: _SignalSet, factor: str) -> tuple[float, bool, bool]:
    if factor == FACTOR_QUALITY:
        return signal.quality, signal.has_q, True
    if factor == FACTOR_LATENCY:
        return signal.latency, signal.has_lat, False
    if factor == FACTOR_COST:
        return signal.cost, signal.has_cost, False
    if factor == FACTOR_LOAD:
        return signal.load, True, False
    return 0.0, False, False


def _within_relative_tolerance(
    value: float, best: float, higher_is_better: bool, tolerance: float
) -> bool:
    margin = abs(best) * tolerance
    if higher_is_better:
        return value >= best - margin
    return value <= best + margin


def _normalize_direct(v: float, mn: float, mx: float) -> float:
    if mx - mn <= 0:
        return 0.5
    return (v - mn) / (mx - mn)


def _normalize_inverted(v: float, mn: float, mx: float) -> float:
    if mx - mn <= 0:
        return 0.5
    return 1.0 - (v - mn) / (mx - mn)


def _normalize_weights(w: MultiFactorWeights) -> None:
    w.kv_pressure, w.headroom, w.queue, w.cache_affinity = 0.0, 0.0, 0.0, 0.0
    factors = [w.quality, w.latency, w.cost, w.load]
    factors = [max(f, 0.0) for f in factors]
    w.quality, w.latency, w.cost, w.load = factors
    total = sum(factors)
    if total <= 0:
        w.quality, w.latency, w.cost, w.load = 0.25, 0.25, 0.25, 0.25
        return
    w.quality /= total
    w.latency /= total
    w.cost /= total
    w.load /= total


def _normalize_objective(objective: MultiFactorObjective) -> None:
    if (
        objective.strategy == OBJECTIVE_UTILITY
        and objective.value_per_success > 0
        and not math.isinf(objective.value_per_success)
    ):
        objective.priorities = []
        return
    objective.value_per_success = 0.0
    if objective.strategy != OBJECTIVE_LEXICOGRAPHIC:
        objective.strategy = OBJECTIVE_WEIGHTED
        objective.priorities = []
        return
    if len(objective.priorities) == 0:
        objective.priorities = [
            MultiFactorPriority(FACTOR_QUALITY),
            MultiFactorPriority(FACTOR_COST),
            MultiFactorPriority(FACTOR_LATENCY),
            MultiFactorPriority(FACTOR_LOAD),
        ]
    for priority in objective.priorities:
        priority.tolerance = max(0.0, min(1.0, priority.tolerance))


def _signal_extrema(signals: list[_SignalSet]) -> tuple[_Extrema, _Extrema]:
    mins = _Extrema()
    maxs = _Extrema()
    for s in signals:
        if s.has_q:
            mins.has_q = maxs.has_q = True
            mins.quality = min(mins.quality, s.quality)
            maxs.max_quality = max(maxs.max_quality, s.quality)
        if s.has_lat:
            mins.has_lat = maxs.has_lat = True
            mins.latency = min(mins.latency, s.latency)
            maxs.max_latency = max(maxs.max_latency, s.latency)
        if s.has_cost:
            mins.has_cost = maxs.has_cost = True
            mins.cost = min(mins.cost, s.cost)
            maxs.max_cost = max(maxs.max_cost, s.cost)
        mins.load = min(mins.load, s.load)
        maxs.max_load = max(maxs.max_load, s.load)
    return mins, maxs