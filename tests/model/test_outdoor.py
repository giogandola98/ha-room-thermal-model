"""Outdoor mode ``auto``: night offset, sun exposure, shade cap (spec §3.5, Task 7.1)."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.features import nan_array
from rtm_core.outdoor import (
    EXPOSED_EXCESS_K,
    OutdoorCalibration,
    day_stats,
    effective_outdoor,
    effective_series,
    shade_cap,
)
from rtm_core.sun import elevation_deg, elevations_deg

DAY = 86400.0
T0 = 1_736_121_600.0  # 2025-01-06 00:00 UTC, a solar midnight at longitude 0


# -- hand-written series -----------------------------------------------------------------
def _hand_day(day: int, sun_k: float, offset: float = 1.5, weather: float = 5.0):
    """One solar day at the synthetic site, every 15 min: the weather constant, the sensor
    ``offset`` above it, + ``sun_k`` while the sun is more than 10° up."""
    rows = []
    for i in range(96):
        ts = T0 + day * DAY + i * 900.0
        elev = elevation_deg(ts, *syn.SUN_SITE)
        sensor = weather + offset + (sun_k if elev > 10.0 else 0.0)
        rows.append((ts, sensor, weather, elev))
    return rows


def _feed(cal: OutdoorCalibration, rows) -> None:
    for ts, s, w, e in rows:
        cal.update(ts, s, w, e)


def test_offset_is_the_mean_night_difference():
    cal = OutdoorCalibration()
    assert cal.offset is None
    for d in range(3):
        _feed(cal, _hand_day(d, sun_k=8.0, offset=1.5))
    # daytime sun never enters the offset
    assert cal.offset == pytest.approx(1.5)


def test_exposed_after_three_clear_days():
    cal = OutdoorCalibration()
    _feed(cal, _hand_day(0, sun_k=1.0))  # overcast: excess 1 K
    _feed(cal, _hand_day(1, sun_k=10.0))
    _feed(cal, _hand_day(2, sun_k=10.0))
    assert not cal.exposed  # two clear days
    assert cal.sun_excess_k == pytest.approx(1.0)  # the third largest day
    third = _hand_day(3, sun_k=10.0)
    noon = next(i for i, r in enumerate(third) if r[3] > 10.0) + 4
    _feed(cal, third[: noon + 1])
    assert cal.exposed  # the third clear day, as soon as its sun shows
    assert cal.sun_excess_k == pytest.approx(10.0)
    assert cal.sun_excess_k > EXPOSED_EXCESS_K


def test_calibration_round_trips_and_forgets_after_two_weeks():
    cal = OutdoorCalibration()
    for d in range(4):
        _feed(cal, _hand_day(d, sun_k=10.0))
    back = OutdoorCalibration.from_dict(cal.to_dict())
    assert back.offset == pytest.approx(cal.offset)
    assert back.sun_excess_k == pytest.approx(cal.sun_excess_k)
    assert back.exposed
    assert OutdoorCalibration.from_dict({"version": 99}).offset is None
    assert OutdoorCalibration.from_dict({"version": 1, "days": {"x": 1}}).offset is None
    for d in range(4, 4 + 14):
        _feed(back, _hand_day(d, sun_k=0.0))
    assert not back.exposed  # the sunny days left the 14-day window


def test_shade_cap_is_the_sunrise_sunset_line_plus_1k():
    ts = np.arange(0.0, 24.0) * 3600.0
    c = np.full(24, 3.0)
    c[6], c[18] = 2.0, 8.0
    c[12] = 20.0  # the sun on the sensor
    cap = shade_cap(ts, c, [6 * 3600.0], [18 * 3600.0])
    assert cap[12] == pytest.approx(5.0 + 1.0)
    assert math.isinf(cap[5]) and math.isinf(cap[6]) and math.isinf(cap[19])
    # without a sunset reading the line leaves the sunrise reading with the given slope
    # (the projected one), without a slope there is no cap
    proj = shade_cap(ts[:13], c[:13], [6 * 3600.0], [18 * 3600.0], [0.5 / 3600.0])
    assert proj[12] == pytest.approx(2.0 + 3.0 + 1.0)
    assert math.isinf(shade_cap(ts[:13], c[:13], [6 * 3600.0], [18 * 3600.0])[12])


def test_effective_outdoor_by_mode():
    cal = OutdoorCalibration()
    for d in range(3):
        _feed(cal, _hand_day(d, sun_k=10.0))
    ts = T0 + 3 * DAY
    # the v0.5 modes are unchanged
    assert effective_outdoor("sensor", 9.0, 5.0, cal, ts, 20.0, None) == 9.0
    assert effective_outdoor("sensor", None, 5.0, cal, ts, 20.0, None) == 5.0
    assert effective_outdoor("weather", 9.0, 5.0, cal, ts, 20.0, None) == 5.0
    assert effective_outdoor("weather", 9.0, None, cal, ts, 20.0, None) == 9.0
    assert effective_outdoor("min", 9.0, 5.0, cal, ts, 20.0, None) == 5.0
    assert effective_outdoor("min", None, 5.0, cal, ts, 20.0, None) == 5.0
    # auto with a weather value: the weather calibrated on the sensor's nights
    assert effective_outdoor("auto", 16.0, 5.0, cal, ts, 20.0, None) == pytest.approx(6.5)
    assert effective_outdoor("auto", None, 5.0, None, ts, 20.0, None) == 5.0
    # auto, sensor only, exposed: capped by day, untouched at night
    anchor = (ts, 6.0, 0.0)  # (sunrise ts, sunrise reading, slope K/s)
    assert effective_outdoor("auto", 16.0, None, cal, ts + 3600, 20.0, anchor) == 7.0
    assert effective_outdoor("auto", 16.0, None, cal, ts + 3600, -5.0, anchor) == 16.0
    assert effective_outdoor("auto", 16.0, None, OutdoorCalibration(), ts, 20.0, anchor) == 16.0
    assert effective_outdoor("auto", None, None, cal, ts, 20.0, anchor) is None


def test_vectorised_elevation_equals_the_scalar_one():
    ts = T0 + np.arange(0, 400) * 3917.0
    vec = elevations_deg(ts, *syn.SUN_SITE)
    ref = [elevation_deg(float(t), *syn.SUN_SITE) for t in ts]
    assert np.allclose(vec, ref, atol=1e-9)


# -- synthetic rooms ---------------------------------------------------------------------
# a mild season (mean 12 °C), where the sun on the sensor matters most: +10 K at a clear
# midday, the local sensor 1 K above the weather source at night
SUNNY = {"sensor_sun_k": 10.0, "weather_offset_k": 1.0, "outdoor_mean": 12.0}


@cache
def _run(weather: bool, sun_k: float = 10.0, days: int = 30) -> syn.SyntheticRun:
    spec = syn.radiator_room(**{**SUNNY, "sensor_sun_k": sun_k}, weather=weather)
    return syn.generate(spec, days, windows=False)


@cache
def _fit(mode: str, weather: bool) -> tuple[float, bool, dict]:
    run = _run(weather)
    m = ZoneModel(ModelConfig(outdoor_mode=mode))
    m.set_site(*syn.SUN_SITE)
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    p = m.zone_params()
    assert p is not None
    return p.b_o, p.reliable, m.to_dict()


def _columns(run: syn.SyntheticRun):
    ts = np.array([s.ts.timestamp() for s in run.samples])
    s = np.array([np.nan if x.outdoor_c is None else x.outdoor_c for x in run.samples])
    w = np.array([np.nan if x.weather_c is None else x.weather_c for x in run.samples])
    return ts, s, w, elevations_deg(ts, *syn.SUN_SITE)


def test_a_sensor_in_the_sun_is_detected_and_a_shaded_one_is_not():
    for sun_k, expect in ((10.0, True), (0.0, False)):
        ts, s, w, e = _columns(_run(True, sun_k, days=14))
        cal = OutdoorCalibration()
        for row in zip(ts[::5], s[::5], w[::5], e[::5], strict=True):
            cal.update(row[0], row[1], None if np.isnan(row[2]) else row[2], row[3])
        assert cal.exposed is expect, cal.sun_excess_k
        # the night offset recovers the weather source's bias (hourly weather: ±0.3 K)
        assert cal.offset == pytest.approx(1.0, abs=0.3)


def test_live_and_fit_time_calibration_agree():
    run = _run(True, days=14)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    ring = m.ring
    ts = m._ring_ts(ring)
    s, w = nan_array(ring.outdoor), nan_array(ring.weather)
    e = elevations_deg(ts, *syn.SUN_SITE)
    cal = OutdoorCalibration()
    for row in zip(ts, s, w, e, strict=True):
        cal.update(*(None if isinstance(v, float) and np.isnan(v) else v for v in row))
    st = day_stats(ts, s, w, e)
    assert st["day_offset"][-1] == pytest.approx(cal.offset, abs=1e-9)
    measured = sorted(st["excess"][np.isfinite(st["excess"])], reverse=True)
    assert measured[2] == pytest.approx(cal.sun_excess_k, abs=1e-9)
    assert bool(st["live_exposed"][-1]) is cal.exposed is True


def test_auto_with_weather_recovers_the_outdoor_loss():
    b_o, reliable, _ = _fit("auto", True)
    assert reliable
    assert b_o == pytest.approx(0.10, rel=0.20), b_o


def test_auto_without_weather_recovers_the_outdoor_loss():
    b_o, reliable, _ = _fit("auto", False)
    assert reliable
    assert b_o == pytest.approx(0.10, rel=0.30), b_o


def test_mode_sensor_is_fooled_by_the_sun():
    b_o, _, _ = _fit("sensor", True)
    assert abs(b_o / 0.10 - 1.0) > 0.50, b_o


def test_switching_modes_changes_no_stored_column():
    _, _, state = _fit("sensor", True)
    m = ZoneModel.from_dict(state, ModelConfig(outdoor_mode="auto"))
    m.set_site(*syn.SUN_SITE)
    m.fit(_run(True).samples[-1].ts)
    after = m.to_dict()
    for key in ("outdoor_c100", "weather_c100", "indoor_c100", "start_ts"):
        assert after["ring"][key] == state["ring"][key], key
    assert after["archive"] == state["archive"]
    assert any(v is not None for v in after["ring"]["weather_c100"])
    # the mode is read when the data is read: the same rows give another outdoor
    a = m._archive_cols(None)
    assert not np.allclose(a["out"], a["out_sensor"], equal_nan=True)


def test_without_a_site_auto_reads_like_sensor():
    run = _run(True, days=14)
    m = ZoneModel(ModelConfig(outdoor_mode="auto"))
    m.load_history(run.samples, replace=True)
    out = m._measured_out(m.ring)
    assert np.array_equal(out, nan_array(m.ring.outdoor), equal_nan=True)


def test_effective_series_cost_over_two_years():
    # fit-time budget (Global Constraints: 100 ms per 730-day fit; this task ≤ ~20 ms)
    import time

    rng = np.random.default_rng(0)
    n = 730 * 24
    ts = T0 + 1800.0 + np.arange(n) * 3600.0
    w = 5.0 + rng.normal(0, 3, n)
    s = w + 1.0
    best = float("inf")
    for _ in range(5):
        t0 = time.process_time()
        e = elevations_deg(ts, *syn.SUN_SITE)
        effective_series("auto", ts, s, w, e)
        best = min(best, time.process_time() - t0)
    print(f"\n730 days auto: {best * 1000:.1f} ms CPU")
    assert best < 0.020, best


# -- fix round 1: sensor-only exposure, projected shade cap, repair hysteresis -------------
def _clear_day_profile(month: int, range_k: float, sun_k: float = 0.0, days: int = 20):
    """A shaded sensor without weather on clear days at the synthetic site (45° N): the
    air at its minimum at sunrise, rising to ``range_k`` above it at 14:30 solar time,
    then decaying (5 h); + ``sun_k`` while the sun is more than 10° up (on the sensor).
    Every 5 min from the 1st of ``month`` 2025."""
    import datetime as _dt

    t0 = _dt.datetime(2025, month, 1, tzinfo=_dt.UTC).timestamp()
    ts = t0 + np.arange(days * 288) * 300.0
    el = elevations_deg(ts, *syn.SUN_SITE)
    hour = (ts % DAY) / 3600.0
    day = ((ts - t0) // DAY).astype(int)
    rise = np.full(days, np.nan)
    for d in range(days):
        up = np.nonzero((day == d) & (el > 0.0))[0]
        rise[d] = hour[up[0]]
    r = rise[day]
    warm = range_k * 0.5 * (1.0 - np.cos(np.pi * (hour - r) / (14.5 - r)))
    cool = range_k * np.exp(-(hour - 14.5) / 5.0)
    air = np.where(hour < r, 0.0, np.where(hour < 14.5, warm, cool))
    return ts, air + sun_k * np.clip(el / 10.0, 0.0, 1.0), el


def _live(ts, s, el, w=None):
    cal = OutdoorCalibration()
    out = []
    for i, (t, v, e) in enumerate(zip(ts, s, el, strict=True)):
        wx = None if w is None or not np.isfinite(w[i]) else float(w[i])
        cal.update(float(t), float(v), wx, float(e))
        out.append(effective_outdoor("auto", float(v), wx, cal, float(t), float(e),
                                     cal.day_anchor(float(t))))  # fmt: skip
    return cal, np.array([np.nan if v is None else v for v in out])


@pytest.mark.parametrize("month", [1, 4, 7])
@pytest.mark.parametrize("range_k", [4.0, 6.0, 8.0, 12.0])
def test_a_shaded_sensor_without_weather_is_never_exposed(month, range_k):
    """The air itself warms after sunrise: a shaded sensor's sunrise–sunset excess is
    not sun on the sensor, in winter or summer."""
    ts, s, el = _clear_day_profile(month, range_k)
    w = np.full(len(ts), np.nan)
    st = day_stats(ts, s, w, el)
    assert not st["exposed"].any()
    cal, live = _live(ts, s, el)
    assert not cal.exposed
    assert not cal.sun_issue
    # uncapped: auto reads the sensor
    assert np.array_equal(effective_series("auto", ts, s, w, el), s)
    assert np.array_equal(live, s)


@pytest.mark.parametrize("month", [1, 4, 7])
def test_a_sun_heated_sensor_without_weather_is_exposed(month):
    ts, s, el = _clear_day_profile(month, 6.0, sun_k=10.0)
    w = np.full(len(ts), np.nan)
    st = day_stats(ts, s, w, el)
    assert st["live_exposed"][-1]
    cal, _ = _live(ts, s, el)
    assert cal.exposed and cal.sun_issue
    assert cal.sun_excess_k > EXPOSED_EXCESS_K
    # the cap takes the sun out (it may cut the air's own afternoon warming above the
    # shade line: the price of having no weather)
    air = _clear_day_profile(month, 6.0)[1]
    out = effective_series("auto", ts, s, w, el)
    day = (el > 10.0) & (ts > ts[0] + 14 * DAY)
    assert np.max(s[day] - air[day]) > 9.0
    assert np.max(out[day] - air[day]) < 1.5


def test_the_live_cap_projects_the_mean_slope_and_equals_the_fit_cap():
    """Today, before its sunset reading: today's sunrise reading carried along the mean
    sunrise→sunset slope of the last exposed days, the same live and at fit time."""
    ts, s, el = _clear_day_profile(1, 6.0, sun_k=10.0)
    # the series ends at 14:00 of its last day (no sunset reading yet), the evenings get
    # 0.2 K warmer every day (a rising sunrise→sunset slope)
    s = s + 0.2 * (ts - ts[0]) / DAY
    end = ts[-1] - 10 * 3600.0
    keep = ts <= end
    ts, s, el = ts[keep], s[keep], el[keep]
    w = np.full(len(ts), np.nan)
    cal, live = _live(ts, s, el)
    fit = effective_series("auto", ts, s, w, el)
    today = ts >= ts[-1] - 14 * 3600.0  # the last solar day
    assert np.allclose(live[today], fit[today], atol=1e-9)
    t0, c0, slope = cal.day_anchor(float(ts[-1]))
    assert slope > 0.0  # not flat
    noon = today & (el > 10.0)
    assert np.allclose(fit[noon], np.minimum(s[noon], c0 + slope * (ts[noon] - t0) + 1.0))


def test_no_cap_before_a_sunset_reading_without_exposed_days():
    cal = OutdoorCalibration()
    ts, s, el = _clear_day_profile(1, 6.0, sun_k=10.0, days=1)
    for t, v, e in zip(ts[:150], s[:150], el[:150], strict=True):
        cal.update(float(t), float(v), None, float(e))
    t0, c0, slope = cal.day_anchor(float(ts[149])) or (None, None, None)
    assert slope is None
    assert effective_outdoor("auto", 20.0, None, cal, float(ts[149]), 20.0, None) == 20.0


def test_a_missed_sunset_reading_leaves_the_day_unmeasured():
    """No sensor value within 2 h after the sunset: no line, no excess for that day (live
    and at fit time alike)."""
    ts, s, el = _clear_day_profile(1, 6.0, sun_k=10.0, days=4)
    s = s.copy()
    gap = np.zeros(len(ts), bool)
    for d in range(4):
        evening = (ts >= ts[0] + d * DAY) & (ts < ts[0] + (d + 1) * DAY) & (el <= 0.0)
        evening &= (ts % DAY) / 3600.0 > 12.0
        gap |= evening & ((ts % DAY) / 3600.0 < 19.0)
    s[gap] = np.nan
    w = np.full(len(ts), np.nan)
    st = day_stats(ts, s, w, el)
    assert not np.isfinite(st["excess"]).any()
    cal = OutdoorCalibration()
    for t, v, e in zip(ts, s, el, strict=True):
        cal.update(float(t), None if np.isnan(v) else float(v), None, float(e))
    assert cal.sun_excess_k is None
    assert all(d["set"] is None for d in cal.to_dict()["days"].values())


def test_the_offset_carries_like_at_fit_time_and_is_weighted_by_time():
    """A week without weather keeps the last night offset (live as at fit time), and a
    burst of readings counts for the time it covers, not for its number."""
    rows = []
    for d in range(3):
        rows += _hand_day(d, sun_k=0.0, offset=2.0)
    for d in range(3, 12):
        rows += [(t, s_, None, e) for t, s_, _w, e in _hand_day(d, sun_k=0.0)]
    cal = OutdoorCalibration()
    _feed(cal, rows)
    assert cal.offset == pytest.approx(2.0)  # carried (was None after 7 days)
    ts = np.array([r[0] for r in rows])
    st = day_stats(ts, np.array([r[1] for r in rows]),
                   np.array([np.nan if r[2] is None else r[2] for r in rows]),
                   np.array([r[3] for r in rows]))  # fmt: skip
    assert st["offset"][-1] == pytest.approx(cal.offset)
    # time weighting: one night at offset 1 K every 15 min, then a 10-reading burst at
    # 4 K within one minute: the burst covers 1 min of the night
    cal = OutdoorCalibration()
    night = [r for r in _hand_day(0, 0.0, offset=1.0) if r[3] < -3.0][:20]
    _feed(cal, night)
    t_last = night[-1][0]
    _feed(cal, [(t_last + 6.0 * (i + 1), 9.0, 5.0, night[-1][3]) for i in range(10)])
    assert cal.offset == pytest.approx(1.0, abs=0.05)


def test_the_repair_has_hysteresis():
    """Raised with the exposure (> 3 K on 3 days), kept while the sun excess stays above
    2 K, cleared after 3 consecutive days below it; the stored episode survives a
    restart."""
    cal = OutdoorCalibration()
    for d in range(3):
        _feed(cal, _hand_day(d, sun_k=10.0))
    assert cal.exposed and cal.sun_issue
    for d in range(3, 20):  # 2.5 K: not exposed any more, not released either
        _feed(cal, _hand_day(d, sun_k=2.5))
    assert not cal.exposed
    assert cal.sun_issue
    cal = OutdoorCalibration.from_dict(cal.to_dict())
    assert cal.sun_issue
    day = 20
    while cal.sun_excess_k is not None and cal.sun_excess_k >= 2.0:
        _feed(cal, _hand_day(day, sun_k=0.0))
        day += 1
    assert cal.sun_issue  # below 2 K, but not yet for 3 days
    for _ in range(2):
        _feed(cal, _hand_day(day, sun_k=0.0))
        day += 1
    assert cal.sun_issue
    _feed(cal, _hand_day(day, sun_k=0.0))
    _feed(cal, _hand_day(day + 1, sun_k=0.0)[:1])  # the next day starts: 3 days closed
    assert not cal.sun_issue


def test_the_evaluation_helpers_read_the_outdoor_by_the_mode():
    """``predict_heatups`` / ``evaluate_open_loop`` give the model the outdoor it reads
    (its mode applied to the raw columns), not the raw sensor column."""
    from rtm_core.evaluate import predict_heatups, ring_outdoor
    from rtm_core.ring import resample

    run = _run(True, days=14)
    ring = resample(run.samples, 5, 30, 180)
    m = ZoneModel(ModelConfig(outdoor_mode="weather"))
    m.set_site(*syn.SUN_SITE)
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    got = ring_outdoor(m, ring)
    k = next(i for i, (s, w) in enumerate(zip(ring.outdoor, ring.weather, strict=True))
             if s is not None and w is not None and abs(s - w) > 2.0)  # fmt: skip
    assert got[k] == pytest.approx(ring.weather[k])
    seen = []

    class Probe:
        def measured_outdoor(self, r):
            return m.measured_outdoor(r)

        def preheat(self, now, t0, target, outdoor_c, *a, **kw):
            seen.append(outdoor_c)
            return m.preheat(now, t0, target, outdoor_c)

    from rtm_core.evaluate import heatup_targets

    ups = heatup_targets(ring)[:3]
    assert ups
    predict_heatups(Probe(), ring, ups)  # type: ignore[arg-type]
    assert seen == [got[u.k0] for u in ups]
    # a model without measured_outdoor: the sensor, else the weather
    raw = ring_outdoor(None, ring)
    assert raw[k] == ring.outdoor[k]
