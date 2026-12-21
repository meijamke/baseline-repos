"""Tests for effort-suffix handling (ports of armid.SplitEffort / router.CanonicalizeEffort)."""

from weave_router.effort import (
    canonicalize_effort,
    effort_arm,
    is_valid_effort,
    split_effort,
)


def test_canonicalize_known_levels():
    assert canonicalize_effort("fast") == "low"
    assert canonicalize_effort("min") == "low"
    assert canonicalize_effort("med") == "medium"
    assert canonicalize_effort("high") == "high"
    assert canonicalize_effort("ultra") == "xhigh"
    assert canonicalize_effort("XHIGH") == "xhigh"
    # default returns the ORIGINAL string, not lower-cased (matches Go).
    assert canonicalize_effort("unknown") == "unknown"
    assert canonicalize_effort("Unknown") == "Unknown"


def test_is_valid_effort():
    assert is_valid_effort("low")
    assert is_valid_effort("max")
    # "fast" canonicalizes to "low", so IsValidEffort returns True (Go quirk:
    # only the SplitEffort guard treats non-canonical aliases as non-effort).
    assert is_valid_effort("fast")
    assert not is_valid_effort("bogus")


def test_split_effort_canonical_suffix():
    assert split_effort("openai/gpt-5.6-sol:high") == ("openai/gpt-5.6-sol", "high")
    assert split_effort("vendor-a/model-a1") == ("vendor-a/model-a1", "")
    assert split_effort("anthropic/claude-opus:max") == ("anthropic/claude-opus", "max")


def test_split_effort_alias_not_split():
    # "fast" is a recognized alias but non-canonical: left attached (Go quirk).
    assert split_effort("vendor-a/model-fast") == ("vendor-a/model-fast", "")
    assert split_effort("x-ai/grok:ultra") == ("x-ai/grok:ultra", "")


def test_effort_arm_roundtrip():
    assert effort_arm("openai/gpt-5.6-sol", "high") == "openai/gpt-5.6-sol:high"
    assert effort_arm("openai/gpt-5.6-sol", "") == "openai/gpt-5.6-sol"
