"""CPU-time guards of the predictions (the coordinator runs them every refresh)."""

from __future__ import annotations

import time
from datetime import timedelta

from rtm_core.base import ForecastPoint
from rtm_core.ring import dt_of


def _cpu(f, n=10):
    best = float("inf")
    for _ in range(n):
        t0 = time.process_time()  # CPU time: robust to a parallel run (-n 2) or load
        f()
        best = min(best, time.process_time() - t0)
    return best


def _setup(trained):
    m = trained("radiator", 14)
    now = dt_of(m.ring.end_ts)
    fc = [ForecastPoint(now + timedelta(hours=h), 5.0 - 0.1 * h) for h in range(24 * 7)]
    return m, now, fc


def test_latest_start_24h_is_fast(trained):
    m, now, fc = _setup(trained)
    arrival = now + timedelta(hours=24)
    t = _cpu(lambda: m.latest_start(now, 20.0, 21.0, arrival, 5.0, fc, None, quantile=0.8))
    print(f"\nlatest_start 24 h: {t * 1000:.1f} ms CPU")
    assert t < 0.020, t


def test_coast_24h_is_fast(trained):
    m, now, fc = _setup(trained)
    t = _cpu(lambda: m.coast(now, 20.0, 24 * 60, 5.0, fc))
    print(f"\ncoast 24 h: {t * 1000:.1f} ms CPU")
    assert t < 0.010, t
