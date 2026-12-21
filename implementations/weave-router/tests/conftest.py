"""Shared pytest fixtures for the weave-router replica."""

import os

import pytest

from weave_router.roster import load

_EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples", "roster_v7.json")


@pytest.fixture
def roster():
    """The synthetic illustrative v7 roster."""
    return load(_EXAMPLES)


@pytest.fixture
def roster_path():
    return _EXAMPLES