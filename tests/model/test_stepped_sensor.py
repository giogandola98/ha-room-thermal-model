"""Report-on-change ("staircase") room sensors, change-point interpolation, the facade's
row masks (window drops, heating without effect, the setpoint band)."""

from __future__ import annotations

from datetime import timedelta
from functools import cache

import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.episodes import learning_effort
from rtm_core.features import (
    band_throttles,
    ineffective_mask,
    interpolate_steps,
    window_mask,
)
from rtm_core.ring import FineRing, resample

DAYS = 21


def _rel(est: float, true: float) -> float:
    return abs(est - true) / true


@cache
def _slow_run(window_minutes: tuple[int, int] | None = None) -> syn.SyntheticRun:
    if window_minutes is None:
        return syn.generate(syn.slow_radiator_room(), DAYS, windows=False)
    spec = syn.slow_radiator_room(window_minutes=window_minutes, windows_per_week=2.0)
    return syn.generate(spec, DAYS, windows=True)


def _fit(samples) -> tuple[ZoneModel, dict]:
    model = ZoneModel(ModelConfig())
    model.load_history(samples, replace=True)
    return model, model.fit(samples[-1].ts)


def _ring(samples) -> FineRing:
    cfg = ModelConfig()
    return resample(samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)


# -- synthetic generator ------------------------------------------------------------------
def test_report_on_change_produces_a_staircase():
    run = syn.generate(syn.slow_radiator_room(), 7, windows=False, disturbances=False)
    stepped = syn.report_on_change(run, threshold_k=0.07, max_interval_min=60)
    assert len(stepped) == len(run.samples)
    changes = [
        (a, b)
        for a, b in zip(stepped, stepped[1:], strict=False)
        if b.indoor_c != a.indoor_c and b.indoor_c is not None and a.indoor_c is not None
    ]
    assert len(changes) < 0.1 * len(stepped)
    last_change = stepped[0].ts
    for a, b in changes:
        assert abs(b.indoor_c - a.indoor_c) >= 0.07 - 1e-9 or (
            b.ts - last_change >= timedelta(minutes=60)
        )
        last_change = b.ts
    assert [s.effort for s in stepped] == [s.effort for s in run.samples]


# -- fit on a staircase sensor ------------------------------------------------------------
def test_slow_room_with_report_on_change_sensor_is_reliable():
    spec = syn.slow_radiator_room()
    model, s = _fit(syn.report_on_change(_slow_run()))
    p = model.zone_params()
    assert p.reliable, s
    assert _rel(p.a, spec.a) <= 0.15
    assert _rel(1.0 / p.b_o, 1.0 / spec.b) <= 0.30
    assert s["quantum_k"] <= 0.1


def test_slow_room_climbs_are_not_taken_for_throttling():
    """An on/off thermostat on an undersized radiator: the whole climb lies in the
    setpoint band, yet it keeps its pace there; the band rule must not drop it."""
    ring = _ring(_slow_run().samples)
    learned = learning_effort(ring)
    band = [r is not None and k is None for r, k in zip(ring.effort, learned, strict=True)]
    assert sum(band) > 100
    assert not band_throttles(ring, band, ineffective_mask(ring))


def test_trv_band_is_throttling():
    run = syn.generate(syn.trv_room(), 14)
    ring = _ring(run.samples)
    learned = learning_effort(ring)
    band = [r is not None and k is None for r, k in zip(ring.effort, learned, strict=True)]
    assert band_throttles(ring, band, ineffective_mask(ring))


def test_boiler_off_days_are_heating_without_effect():
    run = syn.generate(syn.trv_room(), 14)  # boiler off on days 3–5
    ring = _ring(run.samples)
    dead = ineffective_mask(ring)
    t0 = run.start.timestamp()
    in_off = [
        k for k in range(len(ring)) if 3.2 <= (ring.ts(k) - t0) / 86400 < 4.8 and ring.effort[k]
    ]
    outside = [
        k for k in range(len(ring)) if (ring.ts(k) - t0) / 86400 >= 6 and (ring.effort[k] or 0) > 0
    ]
    assert sum(dead[k] for k in in_off) >= 0.8 * len(in_off)
    assert sum(dead[k] for k in outside) <= 0.02 * len(outside)


def test_dense_heat_ups_are_not_masked():
    run = syn.generate(syn.fast_radiator_room(), 14, windows=False, disturbances=False)
    ring = _ring(run.samples)
    model, _s = _fit(run.samples)
    assert not window_mask(ring, model.zone_params(), None).any()
    assert not any(ineffective_mask(ring))


def test_unflagged_window_openings_are_masked():
    run = _slow_run(window_minutes=(15, 15))
    assert len(run.windows) >= 3
    ring = _ring(run.samples)
    spec = run.spec
    model, s = _fit(run.samples)
    mask = window_mask(ring, model.zone_params(), None)
    for ts, drop in run.windows:
        if drop < 0.7:
            continue
        k = int((ts.timestamp() - ring.start_ts) // ring.step_s)
        assert any(mask[k : k + 6]), ts
    assert sum(mask) < 0.05 * len(mask)
    assert model.zone_params().reliable
    assert _rel(model.zone_params().a, spec.a) <= 0.15


# -- building blocks ----------------------------------------------------------------------
def test_interpolate_steps_between_change_points():
    ind = [20.0, 20.0, 20.0, 20.3, 20.3, 20.3, 20.3, 20.0]
    out = interpolate_steps(ind, [False] * len(ind), max_rows=36, max_jump=1.5)
    assert out[:4] == pytest.approx([20.0, 20.1, 20.2, 20.3])
    assert out[4:] == pytest.approx([20.225, 20.15, 20.075, 20.0])


def test_interpolate_steps_keeps_gaps_long_plateaus_and_glitches():
    exc = [False] * 8
    out = interpolate_steps([20.0, 20.0, None, 20.0, 20.3, 20.3], exc[:6], 36, 1.5)
    assert out == [20.0, 20.0, None, 20.0, 20.3, 20.3]
    out = interpolate_steps([20.0, 20.0, 20.0, 20.3], [False, True, False, False], 36, 1.5)
    assert out == [20.0, 20.0, 20.0, 20.3]
    out = interpolate_steps([20.0, 20.0, 20.0, 20.3], exc[:4], 2, 1.5)
    assert out == [20.0, 20.0, 20.0, 20.3]
    out = interpolate_steps([20.0, 20.0, 20.0, 24.0, 20.0], exc[:5], 36, 1.5)
    assert out == [20.0, 20.0, 20.0, 24.0, 20.0]
