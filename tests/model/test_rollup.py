"""Ring -> hourly archive roll-up: idempotent, gap-aware, duplicate-free, UTC-aligned."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from rtm_core.archive import HourlyArchive
from rtm_core.base import Sample
from rtm_core.features import glitch_mask, interpolate_steps, throttle_mask
from rtm_core.grid import Grid, resample  # via the deprecated shim on purpose
from rtm_core.ring import FineRing
from rtm_core.rollup import rollup
from rtm_core.types import F_EXCLUDED, F_GLITCH, F_THROTTLE, F_WINDOW

HOUR = 3600
EPOCH = 1_735_689_600  # 2025-01-01T00:00:00Z
STEP = 300
PER_H = HOUR // STEP


def make_ring(start: float, n: int, *, indoor=None, effort=None) -> FineRing:
    ring = FineRing(5, start)
    ring.indoor = [indoor(k) if indoor else 19.0 + 0.5 * math.sin(k / 40.0) for k in range(n)]
    ring.outdoor = [5.0 + math.sin(k / 100.0) for k in range(n)]
    ring.effort = [effort(k) if effort else float(k % 24 < 6) for k in range(n)]
    ring.excluded = [False] * n
    ring.setpoint = [20.0] * n
    ring.neighbor = [18.0] * n
    ring.weather = [6.0] * n
    ring.window = [False] * n
    return ring


def q_of(ring: FineRing) -> np.ndarray:
    return np.array([np.nan if e is None else e for e in ring.effort], dtype=float)


def test_shim_and_alias():
    assert Grid is FineRing
    assert FineRing(5).weather == [] and FineRing(5).window == []


def test_rollup_twice_gives_same_archive():
    ring = make_ring(EPOCH + 1200, 3 * 288)
    q = q_of(ring)
    a = rollup(ring, q, None, EPOCH + 10 * 86400, u=q)
    b = rollup(ring, q, None, EPOCH + 10 * 86400, u=q)
    assert a == b
    assert [r.ts for r in a] == [EPOCH + h * HOUR for h in range(1, 3 * 24)]
    arch = HourlyArchive()
    arch.extend(a)
    arch.extend(b)
    assert len(arch) == len(a)
    r = a[5]
    assert r.valid_min == 60 and r.out_weather == pytest.approx(6.0)
    assert r.nb_mean == pytest.approx(18.0) and r.setpoint == pytest.approx(20.0)
    assert r.u_mean == pytest.approx(r.q_mean) and r.sun is None
    # only complete hours below upto_ts
    short = rollup(ring, q, None, EPOCH + 5 * HOUR + 1, u=q)
    assert [r.ts for r in short] == [EPOCH + h * HOUR for h in range(1, 5)]


def test_rollup_keeps_the_heat_signal_before_the_lag_in_u_mean():
    ring = make_ring(EPOCH, 2 * 24 * PER_H)
    u = q_of(ring)
    q = np.full(len(ring), 0.25)  # whatever the lagged state is
    rows = rollup(ring, q, None, EPOCH + 2 * 86400, u=u)
    for r in rows:
        k0 = (r.ts - EPOCH) // STEP
        assert r.q_mean == pytest.approx(0.25)
        assert r.u_mean == pytest.approx(float(np.mean(u[k0 : k0 + PER_H])))
    with pytest.raises(ValueError):
        rollup(ring, q, None, EPOCH + 86400, u=u[:-1])


def test_hole_emits_no_rows():
    start = EPOCH
    ring = make_ring(start, 24 * PER_H)
    for k in range(10 * PER_H, 15 * PER_H):  # 10:00-15:00 empty
        ring.indoor[k] = None
        ring.effort[k] = None
    rows = rollup(ring, q_of(ring), None, EPOCH + 86400, u=q_of(ring))
    hours = {(r.ts - EPOCH) // HOUR for r in rows}
    assert hours == set(range(24)) - {10, 11, 12, 13, 14}
    # hour 9: boundary row missing -> t_end falls back to its last valid row
    r9 = next(r for r in rows if r.ts == EPOCH + 9 * HOUR)
    assert r9.t_end == pytest.approx(ring.indoor[10 * PER_H - 1])
    # half-covered hour (< 30 valid minutes) is dropped
    ring2 = make_ring(start, 3 * PER_H)
    for k in range(PER_H + 6, 2 * PER_H):
        ring2.indoor[k] = None
    rows2 = rollup(ring2, q_of(ring2), None, EPOCH + 3 * HOUR, u=q_of(ring2))
    assert [r.ts for r in rows2] == [EPOCH, EPOCH + HOUR, EPOCH + 2 * HOUR]  # 30 min: kept
    ring2.indoor[PER_H + 5] = None
    rows3 = rollup(ring2, q_of(ring2), None, EPOCH + 3 * HOUR, u=q_of(ring2))
    assert [r.ts for r in rows3] == [EPOCH, EPOCH + 2 * HOUR]  # 25 min: dropped


def test_out_of_order_and_clock_jump_never_duplicate():
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    minutes = list(range(0, 6 * 60, 2))
    # clock jumps back 90 minutes for a while, duplicates and shuffled delivery
    stamps = minutes + [m - 90 for m in minutes[60:100]] + minutes[30:50]
    samples = [Sample(t0 + timedelta(minutes=m), 19.0 + 0.001 * m, 5.0, 0.0) for m in stamps]
    samples.reverse()
    ring = resample(samples, 5, 15, 180)
    rows = rollup(ring, q_of(ring), None, EPOCH + 86400, u=q_of(ring))
    ts = [r.ts for r in rows]
    assert ts == sorted(set(ts))
    assert ts == [EPOCH + h * HOUR for h in (0, 1, 2, 3, 4)]
    # rolling a later, overlapping ring into the same archive keeps unique ordered hours
    arch = HourlyArchive()
    arch.extend(rows)
    arch.extend(rollup(ring, q_of(ring), None, EPOCH + 86400, u=q_of(ring)))
    assert list(arch.columns()["ts"]) == ts


def test_dst_days_are_24_utc_hours():
    # UTC day containing the EU spring-forward and autumn-back changes
    for day in (datetime(2025, 3, 30, tzinfo=UTC), datetime(2025, 10, 26, tzinfo=UTC)):
        start = day.timestamp()
        ring = make_ring(start, 288)
        rows = rollup(ring, q_of(ring), None, start + 86400, u=q_of(ring))
        assert [r.ts for r in rows] == [int(start) + h * HOUR for h in range(24)]
        assert all(r.ts % HOUR == 0 for r in rows)


def test_flags_or_over_the_hour():
    ring = make_ring(EPOCH, 2 * PER_H, indoor=lambda k: 19.0, effort=lambda k: 0.0)
    ring.window[3] = True
    ring.excluded[PER_H + 2] = True
    # hour 0: heating on while indoor sits within the setpoint band -> throttling
    for k in range(0, 8):
        ring.effort[k] = 1.0
    for k in range(5, 8):
        ring.indoor[k] = 19.8
    ring.indoor[9] = 25.0  # isolated spike
    rows = rollup(ring, q_of(ring), None, EPOCH + 2 * HOUR, u=q_of(ring))
    assert rows[0].flags & F_WINDOW and rows[0].flags & F_GLITCH and rows[0].flags & F_THROTTLE
    assert not rows[0].flags & F_EXCLUDED
    assert rows[1].flags & F_EXCLUDED and not rows[1].flags & (F_WINDOW | F_THROTTLE | F_GLITCH)


def test_features_helpers():
    assert glitch_mask([20.0, 20.0, 23.0, 20.0, 20.0]) == [False, False, True, False, False]
    assert glitch_mask([20.0, 23.0, 23.5, 20.0, 20.0]) == [False, True, True, False, False]
    # sustained jump (does not revert) and small step: not glitches
    assert not any(glitch_mask([20.0, 20.0, 23.0, 23.0, 23.0, 23.0]))
    assert not any(glitch_mask([20.0, 21.0, 20.0, 21.0]))
    assert not any(glitch_mask([20.0, None, 23.0, 20.0]))
    assert interpolate_steps([20.0, 20.0, 20.3], [False] * 3, 36, 1.5)[1] == pytest.approx(20.15)
    ring = make_ring(EPOCH, 10, indoor=lambda k: 19.0, effort=lambda k: 1.0)
    assert len(throttle_mask(ring)) == 10


def test_ring_weather_window_serialisation_and_old_dicts():
    ring = make_ring(EPOCH, 6)
    ring.weather[2] = None
    ring.window[1] = ring.window[4] = True
    d = ring.to_dict()
    assert d["weather_c100"][0] == 600 and d["window_rows"] == [1, 4]
    back = FineRing.from_dict(d)
    assert back.weather == ring.weather and back.window == ring.window
    old = {k: v for k, v in d.items() if k not in ("weather_c100", "window_rows")}
    legacy = FineRing.from_dict(old)
    assert legacy.weather == [None] * 6 and legacy.window == [False] * 6
    # every append/pad/trim/merge path keeps the columns the same length
    other = make_ring(EPOCH + 10 * STEP, 4)
    ring.append_rows(other)
    assert len(ring.weather) == len(ring.window) == len(ring.indoor) == 14
    ring.trim_before(EPOCH + 2 * STEP)
    merged = ring.merged(make_ring(EPOCH, 20))
    for r in (ring, merged, ring.head(3), ring.copy(), ring.snapshot()):
        assert len(r.weather) == len(r.window) == len(r.indoor)


def test_reroll_longer_ring_replaces_end_of_ring_fallback_hour():
    # Ring A ends exactly at the hour end: the last hour has no boundary row, so its t_end
    # is the last valid value inside the hour. A longer ring B (same grid) provides the
    # boundary row: rolling it replaces that hour in the archive instead of duplicating it.
    n_a = 2 * PER_H
    short = make_ring(EPOCH, n_a, indoor=lambda k: 19.0 + 0.01 * k)
    longer = make_ring(EPOCH, n_a + PER_H, indoor=lambda k: 19.0 + 0.01 * k)
    a = rollup(short, q_of(short), None, EPOCH + 10 * HOUR, u=q_of(short))
    b = rollup(longer, q_of(longer), None, EPOCH + 10 * HOUR, u=q_of(longer))
    assert [r.ts for r in a] == [EPOCH, EPOCH + HOUR]
    assert [r.ts for r in b] == [EPOCH, EPOCH + HOUR, EPOCH + 2 * HOUR]
    assert a[0] == b[0]
    fallback, boundary = a[1].t_end, b[1].t_end
    assert fallback == pytest.approx(19.0 + 0.01 * (2 * PER_H - 1))
    assert boundary == pytest.approx(19.0 + 0.01 * (2 * PER_H))
    arch = HourlyArchive()
    arch.extend(a)
    arch.extend(b)
    cols = arch.columns()
    assert list(cols["ts"]) == [EPOCH, EPOCH + HOUR, EPOCH + 2 * HOUR]
    assert cols["t_end"][1] == pytest.approx(boundary)


def test_rollup_rejects_start_off_the_step_grid():
    ring = make_ring(EPOCH + 100, 3 * PER_H)
    with pytest.raises(ValueError, match="step grid"):
        rollup(ring, q_of(ring), None, EPOCH + 10 * HOUR, u=q_of(ring))


def test_ring_from_dict_rejects_out_of_range_window_rows():
    d = make_ring(EPOCH, 6).to_dict()
    for bad in (6, -1):
        with pytest.raises(ValueError):
            FineRing.from_dict({**d, "window_rows": [bad]})


def test_ring_to_dict_omits_empty_optional_columns() -> None:
    ring = make_ring(EPOCH, 12)
    ring.weather = [None] * 12
    ring.window = [False] * 12
    data = ring.to_dict()
    assert "weather_c100" not in data
    assert "window_rows" not in data
    back = FineRing.from_dict(data)
    assert back.weather == [None] * 12
    assert back.window == [False] * 12
    assert back.indoor == pytest.approx(ring.indoor, abs=0.01)


def test_ring_to_dict_keeps_populated_optional_columns() -> None:
    ring = make_ring(EPOCH, 12)
    ring.weather = [None] * 12
    ring.weather[3] = 7.25
    ring.window[5] = True
    data = ring.to_dict()
    assert data["weather_c100"][3] == 725
    assert data["window_rows"] == [5]
    back = FineRing.from_dict(data)
    assert back.weather[3] == pytest.approx(7.25)
    assert back.window[5] is True
