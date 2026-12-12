"""Tests for helpers in scripts/."""

import pytest

from scripts.fake_pipeline import ALL_RUNS, default_density, parse_runs


def test_parse_runs():
    assert parse_runs("real") == ["real"]
    assert parse_runs("real,injection") == list(ALL_RUNS)
    with pytest.raises(ValueError):
        parse_runs("bogus")


def test_default_density():
    # ~2.81M cleaned real dets in hp09413 (nside=32) -> ~1/32 real det density in injected dets.
    d = default_density(2_807_296, 32)
    assert 1500 < d < 2000, d
