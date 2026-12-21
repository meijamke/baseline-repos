"""Escalation band taxonomy.

Faithful replica of the band ("policy group" / "complexity cluster") ordering in
``weave-os/router``, commit ``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

Source reference
----------------
``internal/router/escalation/escalation.go``

- Band constants ``low``/``medium``/``high``/``maximum``: lines 14-19.
- :func:`rank`: lines 30-42.

Fidelity note: the upstream classifies a turn into one of these four ordered
bands ("escalation groups"); the numeric rank here is used by the cost gate and
the ordinal-tail statistic. This module is a 1:1 port of that ordering.
"""

from __future__ import annotations

LOW = "low"
MEDIUM = "medium"
HIGH = "high"
MAXIMUM = "maximum"

_RANK = {
    LOW: 0,
    MEDIUM: 1,
    HIGH: 2,
    MAXIMUM: 3,
}


def rank(group: str) -> int:
    """Return the ordinal rank of a band label, or ``-1`` when unknown.

    Port of ``escalation.Rank`` (``escalation.go:30-42``).
    """
    return _RANK.get(group, -1)


def is_known(group: str) -> bool:
    """True when ``group`` is one of the four canonical band labels."""
    return rank(group) >= 0
