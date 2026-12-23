"""Hourly archive: idempotent, ordered, compact, round-trippable."""

from __future__ import annotations

import json
import math
import random

import numpy as np
import pytest

from rtm_core.archive import HourlyArchive
from rtm_core.types import F_BACKFILL, F_EXCLUDED, F_LEGACY, HourRow

HOUR = 3600
EPOCH = 1_735_689_600  # 2025-01-01T00:00:00Z


def row(**kw) -> HourRow:
    base = {
        "ts": EPOCH,
        "t_start": 19.0,
        "t_end": 19.2,
        "t_mean": 19.1,
        "out_sensor": 5.0,
        "out_weather": 5.5,
        "nb_mean": 18.0,
        "u_mean": 0.5,
        "q_mean": 0.1,
        "sun": 0.0,
        "setpoint": 20.0,
        "valid_min": 60,
        "flags": 0,
    }
    base.update(kw)
    return HourRow(**base)


def synthetic_hours(days: int, seed: int = 1) -> list[HourRow]:
    """Deterministic plausible hourly rows: daily outdoor/sun cycle, on/off heating."""
    rng = random.Random(seed)
    rows: list[HourRow] = []
    t = 18.0
    for h in range(days * 24):
        hod = h % 24
        out = (
            6.0
            + 5.0 * math.sin((h / 24 - 0.3) * 2 * math.pi / 365 * 2)
            + 4.0 * math.sin((hod - 9) / 24 * 2 * math.pi)
        )
        out += rng.gauss(0, 0.2)
        sun = max(0.0, math.sin((hod - 6) / 12 * math.pi)) * 0.8
        u = 1.0 if (6 <= hod < 9 or 17 <= hod < 22) and rng.random() < 0.8 else 0.0
        t_start = t
        t = max(15.0, t + 0.9 * u - 0.08 * (t - out) + 0.3 * sun + rng.gauss(0, 0.05))
        rows.append(
            HourRow(
                ts=EPOCH + h * HOUR,
                t_start=round(t_start, 2),
                t_end=round(t, 2),
                t_mean=round((t_start + t) / 2, 2),
                out_sensor=round(out, 2),
                out_weather=round(out + rng.gauss(0, 0.3), 2),
                nb_mean=round(17.5 + rng.gauss(0, 0.2), 2),
                u_mean=u,
                q_mean=round(0.1 * u, 3),
                sun=round(sun, 3),
                setpoint=20.0 if u else 18.0,
                valid_min=60,
                flags=0,
            )
        )
    return rows


def test_archive_is_idempotent_and_ordered():
    a = HourlyArchive()
    a.append(row(ts=7200, t_start=19.0, t_end=19.4, valid_min=60))
    a.append(row(ts=3600, t_start=18.0, t_end=19.0, valid_min=60))
    a.append(row(ts=7200, t_start=0.0, t_end=0.0, valid_min=10))  # worse duplicate
    c = a.columns()
    assert list(c["ts"]) == [3600, 7200]
    assert c["t_end"][1] == pytest.approx(19.4)


def test_newer_wins_on_tie_and_on_more_valid_minutes():
    a = HourlyArchive()
    a.append(row(ts=3600, t_end=19.0, valid_min=30))
    a.append(row(ts=3600, t_end=20.0, valid_min=30))  # tie -> newest
    assert a.columns()["t_end"][0] == pytest.approx(20.0)
    a.extend([row(ts=3600, t_end=21.0, valid_min=50)])  # more valid -> replaces
    assert a.columns()["t_end"][0] == pytest.approx(21.0)
    assert len(a) == 1


def test_missing_values_are_nan_and_flags_kept():
    a = HourlyArchive()
    a.append(row(ts=3600, out_sensor=None, sun=None, flags=F_EXCLUDED | F_BACKFILL))
    c = a.columns()
    assert math.isnan(c["out_sensor"][0]) and math.isnan(c["sun"][0])
    assert c["flags"][0] == F_EXCLUDED | F_BACKFILL
    assert c["valid_min"].dtype.kind in "iu"


def test_empty_archive():
    a = HourlyArchive()
    assert len(a.columns()["ts"]) == 0
    assert a.coverage_by_month() == {}
    b = HourlyArchive.from_dict(json.loads(json.dumps(a.to_dict())))
    assert len(b) == 0
    a.trim(10)


def test_trim_drops_rows_older_than_max_days_from_newest():
    a = HourlyArchive()
    a.extend(synthetic_hours(days=10))
    a.trim(3)
    c = a.columns()
    newest = c["ts"][-1]
    assert c["ts"][0] >= newest - 3 * 86400
    assert len(c["ts"]) == 3 * 24 + 1


def test_coverage_by_month_utc():
    a = HourlyArchive()
    a.append(row(ts=EPOCH + 31 * 86400 - HOUR))  # 2025-01-31T23:00Z
    a.append(row(ts=EPOCH + 31 * 86400))  # 2025-02-01T00:00Z
    a.append(row(ts=EPOCH + 31 * 86400 + HOUR))
    assert a.coverage_by_month() == {"2025-01": 1, "2025-02": 2}


def test_archive_roundtrip_and_size():
    a = HourlyArchive()
    a.extend(synthetic_hours(days=730))
    blob = json.dumps(a.to_dict())
    assert len(blob) < 1_000_000
    compact = json.dumps(a.to_dict(), separators=(",", ":"))
    assert len(compact) < len(blob)
    print(f"730-day archive: {len(blob)} B default JSON, {len(compact)} B compact")
    b = HourlyArchive.from_dict(json.loads(blob))
    ca, cb = a.columns(), b.columns()
    np.testing.assert_allclose(ca["t_mean"], cb["t_mean"], atol=0.006)
    np.testing.assert_array_equal(ca["ts"], cb["ts"])
    np.testing.assert_allclose(ca["u_mean"], cb["u_mean"], atol=0.0006)
    np.testing.assert_allclose(ca["sun"], cb["sun"], atol=0.0006)


def test_roundtrip_preserves_none_and_flags():
    a = HourlyArchive()
    a.append(row(ts=3600, nb_mean=None, setpoint=None, u_mean=None, flags=5))
    d = json.loads(json.dumps(a.to_dict()))
    assert "version" in d
    b = HourlyArchive.from_dict(d)
    c = b.columns()
    assert (
        math.isnan(c["nb_mean"][0]) and math.isnan(c["setpoint"][0]) and math.isnan(c["u_mean"][0])
    )
    assert c["flags"][0] == 5


def test_roundtrip_keeps_the_q_lag_and_reads_old_stores_as_unknown():
    a = HourlyArchive()
    a.extend([row(ts=3600 * k, q_tau_min=15.0, q_d_min=10.0) for k in range(1, 4)])
    a.append(row(ts=3600 * 4))  # unknown lag
    a.extend([row(ts=3600 * k, q_tau_min=0.0, q_d_min=20.0) for k in range(5, 7)])
    d = json.loads(json.dumps(a.to_dict()))
    assert d["q_lag"] == [[3, 15.0, 10.0], [1, None, None], [2, 0.0, 20.0]]
    c = HourlyArchive.from_dict(d).columns()
    np.testing.assert_array_equal(c["q_tau_min"], [15, 15, 15, np.nan, 0, 0])
    np.testing.assert_array_equal(c["q_d_min"], [10, 10, 10, np.nan, 20, 20])
    old = {k: v for k, v in d.items() if k != "q_lag"}  # a store from before the column
    assert np.isnan(HourlyArchive.from_dict(old).columns()["q_tau_min"]).all()
    with pytest.raises(ValueError, match="q_lag"):
        HourlyArchive.from_dict({**d, "q_lag": [[2, 0.0, 20.0]]})


@pytest.mark.parametrize("col", ["t_mean", "flags", "valid_min", "sun"])
def test_from_dict_rejects_missing_or_short_columns(col):
    a = HourlyArchive()
    a.extend([row(ts=3600), row(ts=7200)])
    d = json.loads(json.dumps(a.to_dict()))
    short = {**d, col: d[col][:1]}
    with pytest.raises(ValueError, match=col):
        HourlyArchive.from_dict(short)
    missing = {k: v for k, v in d.items() if k != col}
    with pytest.raises(ValueError, match=col):
        HourlyArchive.from_dict(missing)
    with pytest.raises(ValueError, match="ts"):
        HourlyArchive.from_dict({k: v for k, v in d.items() if k != "ts"})


def test_columns_are_cached_and_invalidated_on_mutation():
    a = HourlyArchive()
    a.extend(synthetic_hours(730))
    first = a.columns()
    second = a.columns()
    # the second call returns the very same cached arrays (no rebuild)
    assert all(second[k] is first[k] for k in first)
    assert second is not first  # the dict itself is a fresh copy
    # returned arrays are the cached arrays themselves, read-only: mutating them is impossible
    assert not second["t_mean"].flags.writeable
    with pytest.raises(ValueError):
        second["t_mean"][0] = 99.0
    n = len(first["ts"])
    a.append(row(ts=int(first["ts"][-1]) + HOUR))
    assert len(a.columns()["ts"]) == n + 1
    a.extend([row(ts=int(first["ts"][-1]) + 2 * HOUR)])
    assert len(a.columns()["ts"]) == n + 2
    a.trim(30)
    assert len(a.columns()["ts"]) < n
    # replacement of an existing hour is visible
    ts0 = int(a.columns()["ts"][0])
    a.append(row(ts=ts0, t_mean=42.0))
    assert a.columns()["t_mean"][0] == 42.0


@pytest.mark.parametrize("bad", [1.5, "3600", True, None])
def test_from_dict_rejects_non_integer_timestamps(bad):
    """Ledger (Phase 1 review → Task 4.2): a stored ``ts`` that is not an integer is a
    broken document (ValueError, which the loader degrades to an empty archive), never
    float or string hour keys."""
    a = HourlyArchive()
    a.extend(synthetic_hours(1))
    d = a.to_dict()
    d["ts"][1] = bad
    with pytest.raises(ValueError):
        HourlyArchive.from_dict(d)


# -- Task 4.3: statistics back-fill against live rows ------------------------------------


def test_a_backfill_row_never_replaces_a_live_row():
    """Ledger (Phase 1 → 4.3): a row rebuilt from statistics (``F_BACKFILL``) never
    replaces an observed or migrated row, whatever its valid minutes."""
    a = HourlyArchive()
    a.append(row(ts=3600, t_end=19.0, valid_min=35))
    a.append(row(ts=3600, t_end=25.0, valid_min=60, flags=F_BACKFILL))
    assert a.rows()[0].t_end == pytest.approx(19.0) and a.rows()[0].flags == 0
    a.append(row(ts=7200, t_end=19.0, valid_min=40, flags=F_LEGACY))
    a.append(row(ts=7200, t_end=25.0, valid_min=60, flags=F_BACKFILL))
    assert a.rows()[1].flags == F_LEGACY


def test_a_live_row_always_replaces_a_backfill_row():
    a = HourlyArchive()
    a.append(row(ts=3600, t_end=25.0, valid_min=60, flags=F_BACKFILL))
    a.append(row(ts=3600, t_end=19.0, valid_min=31))
    assert a.rows()[0].t_end == pytest.approx(19.0) and a.rows()[0].flags == 0
    # a re-import replaces an older back-fill row by the valid-minute rule
    a.append(row(ts=7200, t_end=20.0, valid_min=60, flags=F_BACKFILL))
    a.append(row(ts=7200, t_end=21.0, valid_min=60, flags=F_BACKFILL))
    assert a.rows()[1].t_end == pytest.approx(21.0)
    assert len(a) == 2


def test_merge_backfill_adds_hours_and_fills_missing_inputs_of_live_rows():
    """Spec §3.8 step 2: migrated hours whose outdoor value v0.5 deleted get it back
    from the statistics; nothing else of a live row changes. Returns the new hours."""
    a = HourlyArchive()
    a.append(row(ts=3600, out_sensor=None, nb_mean=None, t_end=19.0, flags=F_LEGACY))
    a.append(row(ts=7200, out_sensor=4.0, nb_mean=17.0))
    stats = [
        row(ts=3600, out_sensor=3.0, nb_mean=16.5, t_end=30.0, flags=F_BACKFILL),
        row(ts=7200, out_sensor=9.0, nb_mean=9.0, t_end=30.0, flags=F_BACKFILL),
        row(ts=10800, out_sensor=2.0, flags=F_BACKFILL),
    ]
    assert a.merge_backfill(stats) == 1
    r1, r2, r3 = a.rows()
    assert (r1.out_sensor, r1.nb_mean, r1.t_end, r1.flags) == (3.0, 16.5, 19.0, F_LEGACY)
    assert (r2.out_sensor, r2.nb_mean, r2.flags) == (4.0, 17.0, 0)
    assert r3.flags == F_BACKFILL and r3.out_sensor == 2.0
    assert a.merge_backfill(stats) == 0  # idempotent
    assert len(a) == 3
