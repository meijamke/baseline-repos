"""Prompt -> band-probability classification.

The upstream ``weave-os/router`` keeps *classification* in an ML sidecar
(``policy_router_v5``, ``/v5/classify``) whose weights and feature pipeline are
**not in the Go repository**; the Go router consumes only its returned facts
(``class_order`` + ``class_probabilities`` + ``predicted_label``), see
``docs/HMM_GO_SELECTION.md`` ("Complexity classification (ML)" row, ``policy_router_v5``
contract). Commit ``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

This module therefore provides

* :class:`ClassifierOutput` -- the wire contract the Go selector expects, and
* :class:`HeuristicClassifier` -- a deterministic, offline *stand-in* so the
  replica runs end-to-end without a paid API or a network.

Fidelity boundary: :class:`HeuristicClassifier` is **not** the upstream
strategy. It is a labelled substitute that turns a prompt into a plausible band
distribution using an explicit length/complexity heuristic; real deployments
must swap in their own classifier implementing the same ``Classifier`` protocol
(their band probabilities then flow through the *faithful* selection core in
:mod:`weave_router.selection` unchanged).
"""

from __future__ import annotations

import math
from typing import Protocol

from . import escalation

CANONICAL_CLASS_ORDER = [escalation.LOW, escalation.MEDIUM, escalation.HIGH, escalation.MAXIMUM]

# Prototype "complexity" anchors (log2-token scale) for the four bands. These
# are part of the *stand-in only*, not of the upstream router.
_BAND_CENTERS = {
    escalation.LOW: 3.0,
    escalation.MEDIUM: 7.0,
    escalation.HIGH: 11.0,
    escalation.MAXIMUM: 15.0,
}
_SIGMA = 2.0


class ClassifierOutput:
    """Classifier facts (``policy_router_v5`` contract)."""

    def __init__(self, class_order: list[str], class_probabilities: dict[str, float], predicted_label: str):
        self.class_order = class_order
        self.class_probabilities = class_probabilities
        self.predicted_label = predicted_label

    @property
    def chosen_score(self) -> float:
        """``ChosenScore``: the most-likely band's probability (``DecisionConfidence``)."""
        return max(self.class_probabilities.values(), default=0.0)

    def __repr__(self) -> str:  # pragma: no cover
        return f"ClassifierOutput(predicted={self.predicted_label!r}, probs={self.class_probabilities})"


class Classifier(Protocol):
    """The classification port mirrored from ``policy_router_v5``."""

    def classify(self, observation: "Observation") -> ClassifierOutput: ...


class Observation:
    """A turn's observable facts: the prompt plus simple tabular flags."""

    def __init__(
        self,
        prompt_text: str = "",
        estimated_tokens: int = 0,
        has_tools: bool = False,
        has_images: bool = False,
    ):
        self.prompt_text = prompt_text
        self.has_tools = has_tools
        self.has_images = has_images
        if estimated_tokens > 0:
            self.estimated_tokens = estimated_tokens
        else:
            self.estimated_tokens = max(1, len(prompt_text) // 4)

    @property
    def complexity_score(self) -> float:
        """Deterministic complexity proxy used only by the stand-in."""
        return math.log2(1 + self.estimated_tokens) + (2.0 if self.has_tools else 0.0) + (1.5 if self.has_images else 0.0)


class HeuristicClassifier:
    """Deterministic offline stand-in for the ML classifier.

    Maps an :class:`Observation`'s complexity score to a softmax over the four
    band centers. Purely a fixture for offline runs; see the module docstring
    for the fidelity boundary.
    """

    def __init__(self, class_order: list[str] | None = None):
        self.class_order = list(class_order) if class_order else list(CANONICAL_CLASS_ORDER)

    def classify(self, observation: Observation) -> ClassifierOutput:
        score = observation.complexity_score
        logits = {
            label: -((score - _BAND_CENTERS[label]) ** 2) / (2 * _SIGMA * _SIGMA)
            for label in self.class_order
        }
        probabilities = _softmax(logits)
        predicted = max(probabilities, key=probabilities.get)
        return ClassifierOutput(list(self.class_order), probabilities, predicted)


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    max_logit = max(logits.values())
    exps = {k: math.exp(v - max_logit) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}