"""The selector registry and the shared ``select`` entry point.

Faithful Python re-implementation of the selector interface of
vllm-project/semantic-router, commit ``d4ff85168b96634507330dc241bc424283b89361``.

* ``SelectionMethod`` / ``AlgorithmTier`` / ``DependencyType`` / ``Dependency``
  mirror ``pkg/selection/selector.go`` L34-94.
* ``Selector`` (abstract base) mirrors the Go interface at selector.go L221-234:
  ``select``, ``method``, ``tier``, ``external_dependencies``.
* ``Registry`` mirrors selector.go L236-285.
* The module-level ``select`` mirrors the Go ``Select`` function (selector.go
  L303-335), including its fallback chain: unknown method → static, missing
  selector → first candidate with score/confidence 1.0.

Fidelity boundary: Go uses ``context.Context`` and a process-global atomic
registry; the offline baseline passes no context and keeps the registry as an
explicit object, without changing selection semantics.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

from .candidates import ModelRef
from .context import (
    SelectionContext,
    SelectionResult,
    validate_selection_context,
    validate_selection_result,
)

if TYPE_CHECKING:  # pragma: no cover - only for type hints
    from .multi_factor import MultiFactorSelector


class SelectionMethod:
    """Model-selection algorithm names (selector.go L34-56)."""

    STATIC = "static"
    MULTI_FACTOR = "multi_factor"
    RANDOM = "random"
    SYSTEMONE = "systemone"
    SESSION_AWARE = "session_aware"


class AlgorithmTier:
    """Production-readiness classification (selector.go L59-68)."""

    SUPPORTED = "supported"
    EXPERIMENTAL = "experimental"


class DependencyType:
    """External dependency classification (selector.go L72-76)."""

    EXTERNAL_SERVICE = "external_service"


class Dependency:
    """An external dependency required by an algorithm (selector.go L79-94)."""

    def __init__(
        self,
        name: str,
        type: str,
        description: str = "",
        health_url: str = "",
        required: bool = False,
    ) -> None:
        self.name = name
        self.type = type
        self.description = description
        self.health_url = health_url
        self.required = required


class Selector(abc.ABC):
    """Interface for model-selection algorithms (selector.go L221-234)."""

    @abc.abstractmethod
    def select(self, sel_ctx: SelectionContext) -> SelectionResult:
        """Choose the best candidate from ``sel_ctx``."""

    @abc.abstractmethod
    def method(self) -> str:
        """The selection method type."""

    @abc.abstractmethod
    def tier(self) -> str:
        """Production-readiness classification."""

    def external_dependencies(self) -> list[Dependency]:
        """External dependencies this algorithm requires."""

        return []


class Registry:
    """Maintains available selection methods and their configurations."""

    def __init__(self) -> None:
        self._selectors: dict[str, Selector] = {}

    def register(self, method: str, selector: Selector) -> None:
        self._selectors[method] = selector

    def get(self, method: str) -> Selector | None:
        return self._selectors.get(method)

    def __len__(self) -> int:
        return len(self._selectors)


_GLOBAL_REGISTRY: Registry | None = None


def get_global_registry() -> Registry:
    """Process-wide default registry (selector.go L287-296)."""

    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = Registry()
    return _GLOBAL_REGISTRY


def set_global_registry(registry: Registry) -> None:
    global _GLOBAL_REGISTRY
    _GLOBAL_REGISTRY = registry


def select(
    method: str, sel_ctx: SelectionContext, registry: Registry | None = None
) -> SelectionResult:
    """Use ``method`` to select a model, with the Go fallback chain.

    Mirrors ``Select`` (selector.go L304-335).
    """

    validate_selection_context(sel_ctx)
    registry = registry if registry is not None else get_global_registry()
    selector = registry.get(method)
    if selector is None:
        selector = registry.get(SelectionMethod.STATIC)
    if selector is None:
        first = sel_ctx.candidate_models[0]
        result = SelectionResult(
            selected_model=first.model,
            selected_candidate=first,
            lora_name=first.lora_name,
            score=1.0,
            confidence=1.0,
            method=SelectionMethod.STATIC,
            tier=AlgorithmTier.SUPPORTED,
            reasoning="No selector available, using first candidate",
        )
        return result
    result = selector.select(sel_ctx)
    validate_selection_result(sel_ctx, result)
    result.tier = selector.tier()
    return result
