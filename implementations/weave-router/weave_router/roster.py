"""Roster data model and validation.

Faithful replica of ``weave-os/router``, commit
``5d34380ac814a3ae076de12acd52ebce0c4298a5``.

Source reference
----------------
``internal/router/rosterdata/rosterdata.go``

- schema versions: lines 19-26.
- ``Roster`` struct: lines 39-52.
- ``Ranking`` struct: lines 74-90.
- ``ArmIndices`` struct: lines 98-101.
- ``Cluster`` struct: lines 103-114.
- ``validateSchema``: lines 231-278.
- ``validateDynamicCluster``: lines 358-407.

Fidelity note: the roster is *deployed configuration*, not source code. The
upstream ``hmm_router_cluster_roster_v7`` JSON (per-arm ``WII``/``WPI`` indices,
``alpha`` calibration and static ``arm_scores``) is not public, so this package
ships a synthetic, illustrative roster and reproduces only the parsing,
validation and scoring semantics. Every model name in the example is invented
for the fixture; real deployments substitute their own catalog data.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import Any, Mapping, Optional

# Schema versions that enable the dynamic WII/WPI scoring path. Port of
# ``rosterdata.SchemaVersion*`` plus ``isDynamicRoster``
# (``selection/selection.go:346-348``).
SCHEMA_V6 = "hmm_router_cluster_roster_v6"
SCHEMA_V7 = "hmm_router_cluster_roster_v7"
SCHEMA_V7_5C = "hmm_router_cluster_roster_v7_5c"
SCHEMA_POLICY_V1 = "hmm_go_selection_policy_v1"

_DYNAMIC_SCHEMAS = {SCHEMA_V7, SCHEMA_V7_5C, SCHEMA_POLICY_V1}

# Harness names (``rosterdata.Harness*``).
HARNESS_ALL = "*"


@dataclasses.dataclass
class ArmIndices:
    """Per-arm ``wii`` (quality) and ``wpi`` (price/work) indices.

    ``rosterdata.ArmIndices`` (``rosterdata.go:98-101``).
    """

    wii: float
    wpi: float


@dataclasses.dataclass
class Ranking:
    """Quality-bias -> alpha calibration.

    ``rosterdata.Ranking`` (``rosterdata.go:74-90``). ``alpha``/``alpha_min``/
    ``alpha_max`` are keyed by band label; ``quality_bias_neutral`` is the
    user-facing "neutral" dial position (upstream default ``0.70``).
    """

    alpha: dict[str, float]
    alpha_min: dict[str, float]
    alpha_max: dict[str, float]
    quality_bias_neutral: float = 0.70
    metric: str = ""
    wii_score_version: str = ""
    wii_normalization_sha256: str = ""
    wpi_score_version: str = ""
    wpi_normalization_sha256: str = ""
    fallback_metric: str = ""


@dataclasses.dataclass
class Cluster:
    """One complexity band ("cluster") and its ordered arms.

    ``rosterdata.Cluster`` (``rosterdata.go:103-114``).
    """

    complexity_label: str
    arms: list[str]
    cost_ref_usd: float
    latency_ref_ms: float
    arm_scores: dict[str, float]
    arm_indices: dict[str, ArmIndices] = dataclasses.field(default_factory=dict)
    arms_by_harness: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    membership_by_harness: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    manual_pins_by_harness: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    preferred_vendors_by_harness: dict[str, list[str]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Roster:
    """A parsed, validated routing roster. ``rosterdata.Roster``."""

    schema_version: str
    clusters: dict[str, Cluster]
    ranking: Ranking
    class_order: list[str] = dataclasses.field(default_factory=list)
    comment: str = ""
    manual_pins: dict[str, dict[str, list[str]]] = dataclasses.field(default_factory=dict)
    preferences: dict[str, float] = dataclasses.field(default_factory=dict)
    subscription_ladders: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    sha256: str = ""

    @property
    def is_dynamic(self) -> bool:
        """True for v7/v7.5c/policy-v1 rosters (``isDynamicRoster``)."""
        return self.schema_version in _DYNAMIC_SCHEMAS

    @property
    def quality_bias_neutral(self) -> float:
        return self.ranking.quality_bias_neutral

    @property
    def preferred_model_bonus(self) -> float:
        """``Preferences.PreferredModelBonus`` defaulting to 0.5 (``selection.go:285-288``)."""
        bonus = self.preferences.get("preferred_model_bonus", 0.0)
        return bonus if bonus != 0 else 0.5

    def all_arms(self) -> set[str]:
        """Every arm mentioned anywhere (``Roster.AllArms``)."""
        seen: set[str] = set()
        for cluster in self.clusters.values():
            seen.update(cluster.arms)
            for arms in cluster.arms_by_harness.values():
                seen.update(arms)
            for arms in cluster.membership_by_harness.values():
                seen.update(arms)
            for arms in cluster.manual_pins_by_harness.values():
                seen.update(arms)
            for arms in cluster.preferred_vendors_by_harness.values():
                seen.update(arms)
        for ladder in self.subscription_ladders.values():
            for arm in ladder.values():
                seen.add(arm)
        return seen


def _finite_unit(v: float) -> bool:
    return _finite_up_to(v, 1.0)


def _finite_up_to(v: float, maximum: float) -> bool:
    return (
        not math.isnan(v)
        and not math.isinf(v)
        and v >= 0.0
        and v <= maximum
    )


def parse(data: str | bytes) -> Roster:
    """Parse and structurally validate a roster JSON document.

    Port of the structural part of ``rosterdata.Parse`` +
    ``validateSchema`` + ``validateDynamicCluster`` (``rosterdata.go``).
    Raises ``ValueError`` on any structural violation.
    """
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    raw: Any = json.loads(data)
    return _from_mapping(raw, sha256=hashlib.sha256(data.encode("utf-8")).hexdigest())


def _from_mapping(raw: Mapping[str, Any], sha256: str) -> Roster:
    schema = raw.get("schema_version")
    if schema not in (SCHEMA_V6, SCHEMA_V7, SCHEMA_V7_5C, SCHEMA_POLICY_V1):
        raise ValueError(f"unsupported schema_version {schema!r}")

    clusters_raw = raw.get("clusters") or {}
    if not clusters_raw:
        raise ValueError("no clusters")

    ranking_raw = raw.get("ranking") or {}
    alpha = ranking_raw.get("alpha") or {}
    alpha_min = ranking_raw.get("alpha_min") or {}
    alpha_max = ranking_raw.get("alpha_max") or {}
    neutral = ranking_raw.get("quality_bias_neutral", 0.70)
    ranking = Ranking(
        alpha={str(k): float(v) for k, v in alpha.items()},
        alpha_min={str(k): float(v) for k, v in alpha_min.items()},
        alpha_max={str(k): float(v) for k, v in alpha_max.items()},
        quality_bias_neutral=float(neutral),
        metric=ranking_raw.get("metric", ""),
        wii_score_version=ranking_raw.get("wii_score_version", ""),
        wii_normalization_sha256=ranking_raw.get("wii_normalization_sha256", ""),
        wpi_score_version=ranking_raw.get("wpi_score_version", ""),
        wpi_normalization_sha256=ranking_raw.get("wpi_normalization_sha256", ""),
        fallback_metric=ranking_raw.get("fallback_metric", ""),
    )

    clusters: dict[str, Cluster] = {}
    for label, c_raw in clusters_raw.items():
        label = str(label)
        if not label.strip():
            raise ValueError("cluster has empty label")
        if c_raw.get("complexity_label") != label:
            raise ValueError(f"cluster {label!r} has mismatched complexity_label {c_raw.get('complexity_label')!r}")
        arms = [str(a) for a in (c_raw.get("arms") or [])]
        if not arms:
            raise ValueError(f"cluster {label!r} has no arms")
        if len(arms) != len(set(arms)):
            raise ValueError(f"cluster {label!r} contains a duplicate arm")
        cost_ref = float(c_raw.get("cost_ref_usd", 0))
        latency_ref = float(c_raw.get("latency_ref_ms", 0))
        if cost_ref <= 0:
            raise ValueError(f"cluster {label!r} has non-positive cost_ref_usd")
        if latency_ref <= 0:
            raise ValueError(f"cluster {label!r} has non-positive latency_ref_ms")
        arm_scores = {str(k): float(v) for k, v in (c_raw.get("arm_scores") or {}).items()}
        arm_indices = {
            str(k): ArmIndices(wii=float(v["wii_v1"]), wpi=float(v["wpi_v1"]))
            for k, v in (c_raw.get("arm_indices") or {}).items()
        }
        arms_by_harness = {str(k): [str(a) for a in v] for k, v in (c_raw.get("arms_by_harness") or {}).items()}
        membership_by_harness = {str(k): [str(a) for a in v] for k, v in (c_raw.get("membership_by_harness") or {}).items()}
        manual_pins_by_harness = {str(k): [str(a) for a in v] for k, v in (c_raw.get("manual_pins_by_harness") or {}).items()}
        preferred_vendors_by_harness = {str(k): [str(a) for a in v] for k, v in (c_raw.get("preferred_vendors_by_harness") or {}).items()}
        clusters[label] = Cluster(
            complexity_label=label,
            arms=arms,
            cost_ref_usd=cost_ref,
            latency_ref_ms=latency_ref,
            arm_scores=arm_scores,
            arm_indices=arm_indices,
            arms_by_harness=arms_by_harness,
            membership_by_harness=membership_by_harness,
            manual_pins_by_harness=manual_pins_by_harness,
            preferred_vendors_by_harness=preferred_vendors_by_harness,
        )

    roster = Roster(
        schema_version=schema,
        clusters=clusters,
        ranking=ranking,
        class_order=[str(x) for x in (raw.get("class_order") or [])],
        comment=raw.get("comment", ""),
        manual_pins={str(k): {str(k2): [str(a) for a in v2] for k2, v2 in v.items()} for k, v in (raw.get("manual_pins") or {}).items()},
        preferences={str(k): float(v) for k, v in (raw.get("preferences") or {}).items()},
        subscription_ladders={str(k): {str(k2): str(v2) for k2, v2 in v.items()} for k, v in (raw.get("subscription_ladders") or {}).items()},
        sha256=sha256,
    )

    _validate(roster)
    return roster


def load(path: str) -> Roster:
    """Read a roster JSON file and parse it (``rosterdata.Load``)."""
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    return parse(data)


def _validate(roster: Roster) -> None:
    """Structural validation mirroring ``validateSchema`` + ``validateDynamicCluster``."""
    ranking = roster.ranking

    # Per-cluster checks shared by all schema versions (rosterdata.go:247-276).
    for label, cluster in roster.clusters.items():
        if label not in ranking.alpha:
            raise ValueError(f"cluster {label!r} has no ranking.alpha entry")
        for arm in cluster.arms:
            if arm not in cluster.arm_scores:
                raise ValueError(f"cluster {label!r} arm {arm!r} has no arm_scores entry")

    if not roster.is_dynamic:
        return

    # Dynamic-roster checks (validateDynamicCluster, rosterdata.go:358-407).
    if not (ranking.wii_score_version and ranking.wii_normalization_sha256 and ranking.wpi_score_version and ranking.wpi_normalization_sha256):
        raise ValueError("v7 roster has incomplete WII/WPI provenance")
    neutral = ranking.quality_bias_neutral
    if not _finite_unit(neutral) or neutral <= 0 or neutral >= 1:
        raise ValueError("ranking.quality_bias_neutral must be inside (0,1)")
    for label, cluster in roster.clusters.items():
        default_alpha = ranking.alpha[label]
        min_alpha = ranking.alpha_min.get(label)
        max_alpha = ranking.alpha_max.get(label)
        if (
            min_alpha is None
            or max_alpha is None
            or not _finite_unit(min_alpha)
            or not _finite_unit(default_alpha)
            or not _finite_unit(max_alpha)
            or min_alpha > default_alpha
            or default_alpha > max_alpha
        ):
            raise ValueError(f"cluster {label!r} has invalid alpha calibration")
        global_pins = set(cluster.manual_pins_by_harness.get(HARNESS_ALL, []))
        for arm in cluster.arms:
            if arm not in cluster.arm_indices:
                if arm in global_pins:
                    continue
                raise ValueError(f"cluster {label!r} arm {arm!r} has no arm_indices entry")
            idx = cluster.arm_indices[arm]
            if not _finite_up_to(idx.wii, 100) or not _finite_up_to(idx.wpi, 100):
                raise ValueError(f"cluster {label!r} arm {arm!r} has invalid WII/WPI indices")