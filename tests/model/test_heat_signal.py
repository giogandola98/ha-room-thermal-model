"""Heat signal never on for 14 days in the heating season (spec §3.7 repairs, Review Focus 2)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from rtm_core import ModelConfig
from rtm_core.archive import HourlyArchive
from rtm_core.base import Sample
from rtm_core.evaluate import HEAT_SIGNAL_DAYS, heat_signal_check
from rtm_core.model import ZoneModel
from rtm_core.ring import FineRing
from rtm_core.types import HourRow

NOW = datetime(2026, 1, 20, 12, 0, tzinfo=UTC)
NOW_TS = NOW.timestamp()
STEP = 5.0


def _ring(days: float, outdoor: float, effort: float = 0.0, end_ts: float = NOW_TS) -> FineRing:
    n = int(days * 24 * 60 / STEP)
    start = end_ts - n * STEP * 60
    return FineRing(
        STEP,
        start,
        indoor=[18.0] * n,
        outdoor=[outdoor] * n,
        effort=[effort] * n,
        excluded=[False] * n,
        setpoint=[None] * n,
    )


def _hour(ts: float, out: float, u: float = 0.0) -> HourRow:
    return HourRow(int(ts), 18.0, 18.0, 18.0, out, None, None, u, u, None, None, 60, 0)


def _archive(start_ts: float, end_ts: float, out: float, u: float = 0.0) -> HourlyArchive:
    a = HourlyArchive()
    ts = start_ts
    while ts < end_ts:
        a.append(_hour(ts, out, u))
        ts += 3600
    return a


def test_cold_fortnight_without_heating_is_never_on() -> None:
    check = heat_signal_check(_ring(15, 5.0), {}, NOW_TS)
    assert check["never_on"] is True
    assert check["cold_days"] >= 12
    assert check["max_effort"] == 0.0


def test_summer_never_fires() -> None:
    assert heat_signal_check(_ring(15, 20.0), {}, NOW_TS)["never_on"] is False


def test_one_heating_spell_is_enough() -> None:
    ring = _ring(15, 5.0)
    k = len(ring) - 500
    ring.effort[k : k + 6] = [1.0] * 6
    check = heat_signal_check(ring, {}, NOW_TS)
    assert check["never_on"] is False
    assert check["max_effort"] == 1.0


def test_too_little_data_does_not_fire() -> None:
    assert heat_signal_check(_ring(5, 5.0), {}, NOW_TS)["never_on"] is False


def test_unknown_effort_is_not_never_on() -> None:
    ring = _ring(15, 5.0)
    ring.effort = [None] * len(ring)
    assert heat_signal_check(ring, {}, NOW_TS)["never_on"] is False


def test_archive_covers_the_days_before_the_ring() -> None:
    """A ring of 4 days plus 11 archived days: the archive and the ring together."""
    ring = _ring(4, 5.0)
    assert ring.start_ts is not None
    cols = _archive(NOW_TS - 16 * 86400, NOW_TS, 6.0).columns()  # overlaps the ring
    assert heat_signal_check(ring, cols, NOW_TS)["never_on"] is True
    # archived heating before the ring start counts
    heated = _archive(NOW_TS - 16 * 86400, ring.start_ts, 6.0, u=0.5).columns()
    assert heat_signal_check(ring, heated, NOW_TS)["never_on"] is False


def test_archive_heating_inside_the_ring_is_ignored() -> None:
    """The ring wins over its own hours in the archive (the roll-up copies them)."""
    ring = _ring(15, 5.0)
    cols = _archive(NOW_TS - 2 * 86400, NOW_TS, 6.0, u=1.0).columns()
    assert heat_signal_check(ring, cols, NOW_TS)["never_on"] is True


def test_zone_model_reports_never_on() -> None:
    model = ZoneModel(ModelConfig())
    start = NOW - timedelta(days=HEAT_SIGNAL_DAYS + 1)
    samples = [
        Sample(start + timedelta(minutes=5 * i), 18.0 + 0.1 * np.sin(i / 50), 4.0, 0.0)
        for i in range(int((HEAT_SIGNAL_DAYS + 1) * 288))
    ]
    model.load_history(samples)
    check = model.heat_signal_check(NOW)
    assert check is not None and check["never_on"] is True
