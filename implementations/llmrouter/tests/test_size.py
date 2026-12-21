"""Tests for parse_size (faithful port of upstream)."""

from llmrouter_baseline import parse_size


def test_billions():
    assert parse_size("7B") == 7.0
    assert parse_size("49B") == 49.0
    assert parse_size("70B") == 70.0


def test_millions_and_thousands():
    assert parse_size("512M") == 0.512
    assert parse_size("1M") == 0.001
    assert parse_size("500K") == 0.0005


def test_trillions():
    assert parse_size("1T") == 1000.0


def test_raw_number_treated_as_billions():
    assert parse_size("13") == 13.0


def test_case_and_whitespace_insensitive():
    assert parse_size(" 7b ") == 7.0


def test_unparseable_returns_zero():
    assert parse_size("n/a") == 0.0
    assert parse_size("") == 0.0
    assert parse_size(None) == 0.0
