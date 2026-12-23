"""Partial neighbour mean de-biased by long-run offsets (spec §3.5)."""

from __future__ import annotations

import pytest

from rtm_core.features import neighbor_mean, neighbor_offsets

VALUES = {"a": 19.0, "b": 20.0, "c": 21.0}
OFFSETS = {"a": -1.0, "b": 0.0, "c": 1.0}


def test_all_valid_is_the_plain_mean() -> None:
    assert neighbor_mean(VALUES, OFFSETS) == pytest.approx(20.0, abs=0.01)


@pytest.mark.parametrize("dropped", ["a", "b", "c"])
def test_dropping_any_one_leaves_the_mean(dropped: str) -> None:
    values = {k: (None if k == dropped else v) for k, v in VALUES.items()}
    assert neighbor_mean(values, OFFSETS) == pytest.approx(20.0, abs=0.01)


def test_none_only_when_no_neighbour_is_valid() -> None:
    assert neighbor_mean({"a": None, "b": None}, OFFSETS) is None
    assert neighbor_mean({}, OFFSETS) is None
    assert neighbor_mean({"a": None, "b": 20.0}, OFFSETS) == pytest.approx(20.0)


def test_missing_offset_counts_as_zero() -> None:
    assert neighbor_mean({"a": 19.0, "b": 21.0}, {}) == pytest.approx(20.0)


def test_non_finite_values_are_invalid() -> None:
    assert neighbor_mean({"a": float("nan"), "b": 20.0}, OFFSETS) == pytest.approx(20.0)


def test_offsets_are_mean_minus_all_valid_mean() -> None:
    hours = range(0, 40 * 24)
    series = {
        "a": {h * 3600: 18.0 + (h % 5) * 0.1 for h in hours},
        "b": {h * 3600: 20.0 + (h % 5) * 0.1 for h in hours},
        "c": {h * 3600: 22.0 + (h % 5) * 0.1 for h in hours},
    }
    offsets = neighbor_offsets(series)
    assert offsets["a"] == pytest.approx(-2.0, abs=1e-6)
    assert offsets["b"] == pytest.approx(0.0, abs=1e-6)
    assert offsets["c"] == pytest.approx(2.0, abs=1e-6)


def test_offsets_use_only_hours_where_all_are_valid_and_last_30_days() -> None:
    hours = range(0, 50 * 24)
    series = {
        # before day 20 the layout was different: must be ignored (30-day window)
        "a": {h * 3600: (10.0 if h < 20 * 24 else 19.0) for h in hours},
        # b only reports in the last 10 days of the window
        "b": {h * 3600: 21.0 for h in hours if h >= 40 * 24},
    }
    offsets = neighbor_offsets(series)
    assert offsets["a"] == pytest.approx(-1.0) and offsets["b"] == pytest.approx(1.0)


def test_offsets_without_common_hours_are_zero() -> None:
    assert neighbor_offsets({"a": {0: 19.0}, "b": {3600: 21.0}}) == {"a": 0.0, "b": 0.0}
    assert neighbor_offsets({"a": {0: 19.0}}) == {"a": 0.0}
    assert neighbor_offsets({}) == {}


def test_offsets_need_24_common_hours_else_keep_the_previous_ones() -> None:
    short = {
        "a": {h * 3600: 19.0 for h in range(23)},
        "b": {h * 3600: 21.0 for h in range(23)},
        "c": {h * 3600: 30.0 for h in range(23)},
    }
    previous = {"a": -0.5, "b": 0.5}
    # 23 common hours: not enough; a and b keep theirs, the new neighbour c gets 0
    assert neighbor_offsets(short, previous=previous) == {"a": -0.5, "b": 0.5, "c": 0.0}
    assert neighbor_offsets(short) == {"a": 0.0, "b": 0.0, "c": 0.0}
    enough = {k: {h * 3600: v for h in range(24)} for k, v in {"a": 19.0, "b": 21.0}.items()}
    assert neighbor_offsets(enough, previous=previous) == {"a": -1.0, "b": 1.0}
