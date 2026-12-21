"""Routing outputs: the selected endpoint and the matches behind it."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MatchedUtterance:
    """One stored utterance that matched a query."""

    text: str
    score: float
    route: str


@dataclass
class RouteChoice:
    """One routing decision.

    ``name`` (and ``endpoint``) are ``None`` when no route cleared its threshold.
    """

    name: str | None
    endpoint: str | None
    score: float | None
    threshold: float | None
    matched: list[MatchedUtterance] = field(default_factory=list)

    @property
    def matched_flag(self) -> bool:
        """True when this choice actually selected an endpoint."""
        return self.name is not None