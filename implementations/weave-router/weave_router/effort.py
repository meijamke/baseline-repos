"""Effort suffix and roster-arm identity helpers.

Faithful replica of ``weave-os/router``, commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

Source reference
----------------
- ``internal/router/effort.go``

  - :func:`canonicalize_effort`: lines 13-24.
  - ``effortRank``: lines 45-61.
  - :func:`is_valid_effort`: lines 62-68.

- ``internal/router/armid/mapping.go``

  - :func:`split_effort`: lines 50-64.
"""

from __future__ import annotations

_LOW = "low"
_MEDIUM = "medium"
_HIGH = "high"
_MAX = "max"
_XHIGH = "xhigh"

_CANONICAL = {
    "fast": _LOW,
    "low": _LOW,
    "minimal": _LOW,
    "min": _LOW,
    "medium": _MEDIUM,
    "med": _MEDIUM,
    "high": _HIGH,
    "max": _MAX,
    "ultra": _XHIGH,
    "xhigh": _XHIGH,
}

_VALID = {_LOW, _MEDIUM, _HIGH, _MAX, _XHIGH}


def canonicalize_effort(level: str) -> str:
    """Normalize a reasoning-effort level string.

    Port of ``router.CanonicalizeEffort`` (``effort.go:13-24``). The switch is
    done on the lower-cased, whitespace-trimmed input, but the default branch
    returns the *original* string unchanged (this mirrors Go and matters for
    :func:`split_effort`).
    """
    return _CANONICAL.get(level.strip().lower(), level)


def is_valid_effort(level: str) -> bool:
    """True when ``level`` canonicalizes to a known effort level.

    Port of ``router.IsValidEffort`` (``effort.go:62-68``).
    """
    return canonicalize_effort(level) in _VALID


def split_effort(arm_id: str) -> tuple[str, str]:
    """Split a roster-arm id into ``(base_id, effort)``.

    Port of ``armid.SplitEffort`` (``armid/mapping.go:50-64``):

    * only a trailing ``:suffix`` whose suffix is a *canonical* effort level
      is split off (e.g. ``openai/gpt-5.6-sol:high`` -> ``("openai/gpt-5.6-sol",
      "high")``);
    * a recognized non-canonical alias (``fast``, ``med``, ``ultra``, ...) or an
      unknown suffix is left attached to the base id;
    * an id without ``:`` yields ``(id, "")``.
    """
    idx = arm_id.rfind(":")
    if idx > 0:
        suffix = arm_id[idx + 1 :]
        # Go: if CanonicalizeEffort(suffix) != suffix, the suffix is a
        # recognized-but-non-canonical alias and is NOT treated as effort.
        if canonicalize_effort(suffix) != suffix:
            return arm_id, ""
        if is_valid_effort(suffix):
            return arm_id[:idx], suffix
    return arm_id, ""


def effort_arm(base_id: str, effort: str) -> str:
    """Recombine a base id and effort suffix (``armid.EffortArm``)."""
    return base_id if effort == "" else f"{base_id}:{effort}"