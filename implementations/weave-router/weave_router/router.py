"""Top-level router: observation + candidates -> chosen endpoint.

Faithful replica of ``weave-os/router``, commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``, wiring the deterministic
selection core (this package) around a pluggable classifier.

Source reference
----------------
- ``internal/router/hmm/selection/selector.go``: lines 30-128 (selection).
- ``docs/ROUTER_ARCHITECTURE.md``: lines 12-17 (serving vs router layer).
- ``docs/HMM_GO_SELECTION.md``: line 56 (cost-quality formula).

The serving-layer hard constraints (credentials, provider bindings, dispatch,
usage accounting) are intentionally **not** replicated: upstream they live
outside ``internal/router`` and are not part of the routing strategy. This
package takes already-filtered candidate roster ids, exactly like the
``router.Request`` a strategy receives.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable, Optional

from . import classifier as _classifier
from . import cost_gate as _cost_gate
from . import effort as _effort
from . import ordinal_tail as _ordinal_tail
from . import selection as _selection
from . import selector as _selector
from .roster import Roster


@dataclasses.dataclass
class Decision:
    """The router's decision for one turn."""

    endpoint: str          # chosen roster arm (``provider/model[:effort]``)
    group: str             # complexity band ("policy group") the arm came from
    fallback_depth: int    # how many higher-preference bands were skipped
    confidence: float      # classifier's most-likely-band probability
    effective_alpha: Optional[float]
    arm_scores: dict[str, dict[str, float]]
    ranked_fallback: list[_selector.FallbackGroup]
    effective_orders: dict[str, list[str]]
    predicted_label: str

    @property
    def endpoint_rank(self) -> list[str]:
        """Candidate endpoints flattened into global preference order.

        The chosen endpoint is index 0; later entries are the fallback path
        (band order, then within-band arm order) -- a convenient "ranking" of
        the candidate endpoints for the acceptance criterion.
        """
        ranked: list[str] = []
        seen: set[str] = set()
        for group in self.ranked_fallback:
            eligible = set(group.eligible_arms)
            for arm in self.effective_orders.get(group.group, []):
                if arm not in eligible:
                    continue
                base_id, _ = _effort.split_effort(arm)
                if base_id in seen:
                    continue
                seen.add(base_id)
                ranked.append(arm)
        return ranked


class Router:
    """A cost-quality router: prompt/classifier facts + candidates -> endpoint."""

    def __init__(
        self,
        roster: Roster,
        classifier: Optional[_classifier.Classifier] = None,
        cost_gate: Optional[_cost_gate.CostGateConfig] = None,
    ):
        self.roster = roster
        self.selector = _selector.Selector(roster)
        self.classifier: _classifier.Classifier = classifier or _classifier.HeuristicClassifier(
            roster.class_order or _classifier.CANONICAL_CLASS_ORDER
        )
        self.cost_gate = cost_gate or _cost_gate.CostGateConfig()

    # -- faithful core: route from explicit classifier facts -----------------

    def select(
        self,
        candidates: Iterable[str],
        class_order: Iterable[str],
        class_probabilities: dict[str, float],
        predicted_label: str = "",
        quality_bias: Optional[float] = None,
        harness: str = "",
        forced_group: Optional[str] = None,
        preferred_models: Optional[list[str]] = None,
        minimum_group: Optional[str] = None,
        unscorable: bool = False,
    ) -> Decision:
        """Select an endpoint from classifier facts.

        This is the faithful ``selector.Selector`` path; ``candidates`` are
        already-eligible roster arm base ids.
        """
        input_ = _selector.SelectionInput(
            class_order=list(class_order),
            class_probabilities=dict(class_probabilities),
            predicted_label=predicted_label,
            candidate_roster_ids=list(candidates),
            quality_bias=quality_bias,
            harness=harness,
            forced_group=forced_group,
            preferred_models=preferred_models,
            unscorable=unscorable,
            minimum_group=minimum_group,
        )
        pick = self.selector.select(input_)
        confidence = max(class_probabilities.values(), default=0.0)
        return Decision(
            endpoint=pick.arm,
            group=pick.group,
            fallback_depth=pick.fallback_depth,
            confidence=confidence,
            effective_alpha=pick.effective_alpha,
            arm_scores=pick.arm_scores_by_group,
            ranked_fallback=pick.ranked_fallback,
            effective_orders=pick.effective_orders,
            predicted_label=predicted_label or (pick.baseline_group or ""),
        )

    # -- convenience: route from a raw prompt --------------------------------

    def route(
        self,
        prompt: str,
        candidates: Iterable[str],
        quality_bias: Optional[float] = None,
        harness: str = "",
        estimated_tokens: int = 0,
        has_tools: bool = False,
        has_images: bool = False,
        forced_group: Optional[str] = None,
        preferred_models: Optional[list[str]] = None,
        pin: Optional[_cost_gate.Pin] = None,
    ) -> tuple[Decision, Optional[_cost_gate.AuthoritativeVerdict], Optional[_ordinal_tail.OrdinalTailShadow]]:
        """Route a raw prompt to an endpoint (classifier stand-in -> selection).

        Returns ``(decision, gate_verdict, ordinal_tail)``. ``gate_verdict``
        and ``ordinal_tail`` are ``None`` unless ``pin`` is supplied.
        """
        observation = _classifier.Observation(
            prompt_text=prompt,
            estimated_tokens=estimated_tokens,
            has_tools=has_tools,
            has_images=has_images,
        )
        facts = self.classifier.classify(observation)
        decision = self.select(
            candidates,
            facts.class_order,
            facts.class_probabilities,
            predicted_label=facts.predicted_label,
            quality_bias=quality_bias,
            harness=harness,
            forced_group=forced_group,
            preferred_models=preferred_models,
        )

        gate_verdict: Optional[_cost_gate.AuthoritativeVerdict] = None
        ordinal_tail: Optional[_ordinal_tail.OrdinalTailShadow] = None
        if pin is not None:
            fresh = _cost_gate.FreshDecision(
                model=decision.endpoint,
                policy_group=decision.group,
                chosen_score=facts.chosen_score,
            )
            gate_verdict = self.cost_gate.guards().judge(pin, True, fresh)
            ordinal_tail = _ordinal_tail.compute_ordinal_tail_shadow(
                stay_pin_model=pin.model,
                pin_policy_group=pin.policy_group,
                fresh_policy_group=decision.group,
                classifier_predicted_label=facts.predicted_label,
                classifier_probabilities=facts.class_probabilities,
            )
        return decision, gate_verdict, ordinal_tail