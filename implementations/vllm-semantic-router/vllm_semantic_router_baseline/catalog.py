"""Model catalog: pricing, params and the quality evidence they carry.

Faithful re-implementation of the ``config.ModelPricing`` / ``config.ModelParams``
shapes and the multi_factor cost helpers of vllm-project/semantic-router, commit
``d4ff85168b96634507330dc241bc424283b89361``.

* ``ModelPricing`` mirrors ``config/model_config_types.go`` L78-85.
* ``ModelParams`` mirrors the subset of ``model_config_types.go`` L101-215 that
  multi_factor selection reads: pricing, the versioned quality index results
  (``IndexResults`` / ``IndexResultsByEffort``) and ``QualityIndex``. The
  ``EvidenceScoreAt`` resolution (L189-215) is reproduced as ``evidence_result_at``.
* ``estimated_request_cost`` / ``effective_cost_per_1m`` / ``model_pricing_configured``
  mirror ``pkg/selection/multi_factor.go`` L597-633; ``selection_token_counts``
  mirrors L635-640.

Fidelity boundary: Go's ``IndexResult`` carries a nullable score, a coverage
fraction and a ``Status`` string; the numeric behaviour is reproduced exactly,
but the full provider-catalog materialisation (reasoning families, tokenizers,
capability lists) is out of scope for the offline baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token pricing for one model (model_config_types.go L78-85)."""

    currency: str = ""
    prompt_per_1m: float = 0.0
    completion_per_1m: float = 0.0
    cached_input_per_1m: float = 0.0
    cache_write_per_1m: float | None = None
    cache_write_1h_per_1m: float | None = None

    @property
    def configured(self) -> bool:
        """Whether any pricing field was written (multi_factor.go L629-633)."""

        return bool(
            self.currency.strip()
            or self.prompt_per_1m != 0
            or self.completion_per_1m != 0
            or self.cached_input_per_1m != 0
            or self.cache_write_per_1m is not None
            or self.cache_write_1h_per_1m is not None
        )


@dataclass(frozen=True)
class IndexResult:
    """One versioned static model index result (catalog ``IndexResult``).

    ``score`` is ``None`` when unavailable; ``status`` is ``"available"`` only
    when a usable score exists. Mirrors how ``EvidenceResultAt`` checks
    ``Status == "available"`` and ``Score != nil`` (model_config_types.go L199-214).
    """

    score: float | None
    coverage: float = 0.0
    status: str = "available"

    @property
    def available(self) -> bool:
        return self.status == "available" and self.score is not None


@dataclass
class ModelParams:
    """Per-model selection inputs (model_config_types.go L101-215, subset)."""

    pricing: ModelPricing = field(default_factory=ModelPricing)
    index_results: dict[str, IndexResult] = field(default_factory=dict)
    index_results_by_effort: dict[str, dict[str, IndexResult]] = field(
        default_factory=dict
    )
    quality_index: str = ""
    # Deployment / preferred endpoints are the model@device mapping (the Go
    # ModelParams.Deployment / ModelParams.PreferredEndpoints fields, L102/L106);
    # they name the physical endpoint a selected candidate resolves to.
    deployment: str = ""
    preferred_endpoints: list[str] = field(default_factory=list)

    def evidence_result_at(self, index: str, reasoning_effort: str) -> IndexResult | None:
        """Resolve the evidence for an exact configured reasoning effort.

        Mirrors ``EvidenceResultAt`` (model_config_types.go L199-215): an empty
        effort uses the model's preferred result; results are never borrowed
        across efforts.
        """

        if reasoning_effort == "":
            return self.evidence_result(index)
        if index == "":
            index = self.quality_index
        results = self.index_results_by_effort.get(reasoning_effort)
        if not results:
            return None
        result = results.get(index)
        if result is None or not result.available:
            return None
        return result

    def evidence_result(self, index: str) -> IndexResult | None:
        """Resolve one available preferred-effort index result (L175-184)."""

        if index == "":
            index = self.quality_index
        result = self.index_results.get(index)
        if result is None or not result.available:
            return None
        return result


def selection_token_counts(input_tokens: int, expected_output_tokens: int) -> tuple[int, int]:
    """Non-negative token counts for cost estimation (multi_factor.go L635-640)."""

    return max(input_tokens, 0), max(expected_output_tokens, 0)


def estimated_request_cost(
    pricing: ModelPricing, input_tokens: int, expected_output_tokens: int
) -> float | None:
    """Estimated request cost, or ``None`` when pricing is unconfigured.

    Mirrors ``estimatedRequestCost`` (multi_factor.go L597-614).
    """

    if not pricing.configured:
        return None
    in_tok, out_tok = selection_token_counts(input_tokens, expected_output_tokens)
    if in_tok + out_tok > 0:
        return (
            in_tok * pricing.prompt_per_1m
            + out_tok * pricing.completion_per_1m
        ) / 1_000_000
    if pricing.prompt_per_1m > 0:
        return pricing.prompt_per_1m
    if pricing.completion_per_1m > 0:
        return pricing.completion_per_1m
    return 0.0


def effective_cost_per_1m(
    pricing: ModelPricing, input_tokens: int, expected_output_tokens: int
) -> float | None:
    """Blended per-1M rate for SLO comparison (multi_factor.go L616-627)."""

    if not pricing.configured:
        return None
    in_tok, out_tok = selection_token_counts(input_tokens, expected_output_tokens)
    total = in_tok + out_tok
    if total > 0:
        return (
            in_tok * pricing.prompt_per_1m
            + out_tok * pricing.completion_per_1m
        ) / total
    return estimated_request_cost(pricing, 0, 0)
