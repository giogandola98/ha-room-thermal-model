"""Outdoor temperature along the horizon (spec §3.3): forecast → current → 24-h ring
mean → seasonal mean of the archive → none."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from rtm_core import ForecastPoint
from rtm_core.model import _curve, _interp_fn

NOW = datetime(2026, 1, 10, 6, 0, tzinfo=UTC)
T0 = NOW.timestamp()


def _fc(*pairs):
    return [ForecastPoint(NOW + timedelta(hours=h), v) for h, v in pairs]


def test_constant_and_empty():
    assert _curve(T0, None, []) == []
    f = _interp_fn(_curve(T0, 5.0, []), T0)
    assert f(0.0) == 5.0 and f(600.0) == 5.0


def test_linear_ramp_and_clamping():
    f = _interp_fn(_curve(T0, None, _fc((0, 8.0), (3, -1.0))), T0)
    assert f(0.0) == pytest.approx(8.0)
    assert f(90.0) == pytest.approx(3.5)
    assert f(180.0) == pytest.approx(-1.0)
    assert f(600.0) == pytest.approx(-1.0)  # held after the last point


def test_current_reading_anchors_start():
    # the forecast says 8 °C now, the sensor 6 °C: the sensor wins at now, the forecast later
    f = _interp_fn(_curve(T0, 6.0, _fc((0, 8.0), (2, 4.0))), T0)
    assert f(0.0) == pytest.approx(6.0)
    assert f(60.0) == pytest.approx(5.0)
    assert f(120.0) == pytest.approx(4.0)


def test_sources_through_the_facade(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    m = trained("radiator", 14)
    fc = [ForecastPoint(now + timedelta(hours=h), 5.0 - h) for h in range(4)]
    assert m.preheat(now, 17.0, 21.0, 5.0, fc).reason["outdoor_source"] == "forecast"
    assert m.preheat(now, 17.0, 21.0, 5.0).reason["outdoor_source"] == "current"
    empty = [ForecastPoint(now + timedelta(hours=1), None)]
    assert m.preheat(now, 17.0, 21.0, 5.0, empty).reason["outdoor_source"] == "current"
    assert m.preheat(now, 17.0, 21.0, None).reason["outdoor_source"] == "model_reference"
    m._outdoor_ref = None
    assert m.preheat(now, 17.0, 21.0, None).reason["status"] == "no_outdoor"


def test_seasonal_mean_from_the_archive(trained, run_of):
    from rtm_core.archive import HourlyArchive
    from rtm_core.types import HourRow

    now = run_of("radiator", 14).samples[-1].ts
    m = trained("radiator", 14)
    m._outdoor_ref = None
    a = HourlyArchive()
    year_ago = int(now.timestamp() - 365 * 86400) // 3600 * 3600
    a.extend(
        HourRow(year_ago + 3600 * i, 18.0, 18.0, 18.0, 3.0, None, None, 0.0, 0.0, None, 19.0, 60, 0)
        for i in range(48)
    )
    m.archive = a
    est = m.preheat(now, 17.0, 21.0, None)
    assert est.reason["outdoor_source"] == "seasonal_mean"
    assert est.outdoor_used_c == pytest.approx(3.0)
