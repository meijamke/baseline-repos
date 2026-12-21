"""A route: one routing decision backed by example utterances."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Route:
    """Maps example utterances to a target endpoint.

    A route is the observable side of one candidate endpoint: the router scores a
    query against the route's example ``utterances`` and, if the score clears the
    route's threshold, routes the query to ``target``.

    Args:
        name: Route name (used as the target when ``endpoint`` is omitted).
        utterances: Example queries that belong to this route.
        endpoint: The concrete target this route selects (tool / function /
            model / callback ...). Defaults to ``name``.
        threshold: Explicit per-route threshold. When ``None`` the router's
            default applies: the global ``score_threshold``, or the auto-computed
            dynamic threshold when the router runs in dynamic mode.
        metadata: Arbitrary extra information carried with the route.
    """

    name: str
    utterances: list[str] = field(default_factory=list)
    endpoint: str | None = None
    threshold: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("route name must be a non-empty string")
        self.utterances = [str(u) for u in self.utterances]

    @property
    def target(self) -> str:
        """The endpoint this route selects."""
        return self.endpoint if self.endpoint is not None else self.name