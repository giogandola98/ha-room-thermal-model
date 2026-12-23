"""A slow radiator room whose reachable target needs more than the lead cap (spec §3.3
``max_preheat_minutes``) must still pre-heat (regression: the Phase 3 cap of 360 min
reported such rooms ``unreachable`` and never started them; v0.5 simulated 48 h).

Rules (Phase 4 review): the simulation runs up to 48 h; the cap only limits the lead
of preheat_start / preheat_now (start = arrival − cap, reason ``beyond_horizon``);
``preheat_minutes`` keeps the computed minutes with ``capped``; ``unreachable`` only
when the target is above the maximum reachable temperature.
"""

from __future__ import annotations

import time
from datetime import timedelta

import pytest

from rtm_core.base import SIM_HORIZON_MINUTES
from rtm_core.simulate import Plan, time_to_target

# a slow, well-insulated room: ~0.4 K/h of heat, ~70 h time constant, 50 min dead time
SLOW = dict(
    a=0.4, b_o=0.014, k_n=0.0, c=0.05, s=0.0, a1=0.0, tau_h_min=0.0, d_min=50,
    terms=(), reliable=True, reason=None,
)  # fmt: skip
# so slow that even 48 h are not enough, with a maximum far above the target
CRAWL = {**SLOW, "a": 0.05, "b_o": 0.001, "c": 0.0}


def _model(trained, params):
    m = trained("radiator", 14)
    m._params = m._params._replace(**params)
    return m


def _now(run_of):
    return run_of("radiator", 14).samples[-1].ts


def test_slow_room_small_heatup_reports_its_minutes_capped(trained, run_of):
    m, now = _model(trained, SLOW), _now(run_of)
    est = m.preheat(now, 17.0, 19.5, 5.0)
    assert est.max_reachable_c is not None and est.max_reachable_c > 30.0
    inp = m._inputs(m._params, lambda _m: 5.0, now=now)
    free = time_to_target(m._params, None, 17.0, inp, Plan(0.0), "frozen", 19.5, 48 * 60.0)
    assert free is not None and free > 360.0  # beyond the radiator lead cap
    assert est.reachable, est.reason
    assert est.reason["status"] == "ok"
    assert est.reason["capped"] is True
    assert est.minutes_full_power == pytest.approx(free)
    assert est.minutes is not None and est.minutes >= free * 0.9


def test_a_short_heatup_is_not_capped(trained, run_of):
    m, now = trained("radiator", 14), _now(run_of)
    est = m.preheat(now, 20.0, 20.5, 5.0)
    assert est.reason["status"] == "ok" and est.reason["capped"] is False


def test_beyond_48_hours_is_beyond_horizon_not_unreachable(trained, run_of):
    m, now = _model(trained, CRAWL), _now(run_of)
    est = m.preheat(now, 17.0, 21.0, 5.0)
    assert est.max_reachable_c is not None and est.max_reachable_c > 21.0
    assert est.reason["status"] == "beyond_horizon"
    assert est.reachable and est.minutes is None


def test_slow_room_starts_at_the_lead_cap(trained, run_of):
    """Arrival in 14 h, ~9–10 h needed: start = arrival − 360 min (not None)."""
    m, now = _model(trained, SLOW), _now(run_of)
    total = 14 * 60.0
    start = m.latest_start(now, 17.0, 19.5, now + timedelta(hours=14), 5.0)
    assert start is not None
    assert total - start == pytest.approx(m.config.preheat_cap_minutes)


def test_slow_room_arriving_soon_starts_now(trained, run_of):
    """Arrival in 2 h: the start is already past (lead = the cap, start < 0)."""
    m, now = _model(trained, SLOW), _now(run_of)
    start = m.latest_start(now, 17.0, 19.5, now + timedelta(hours=2), 5.0)
    assert start is not None and start < 0.0
    assert 120.0 - start == pytest.approx(m.config.preheat_cap_minutes)


def test_a_larger_option_cap_gives_the_full_lead(trained, run_of):
    m, now = _model(trained, SLOW), _now(run_of)
    m.config = type(m.config)(**{**m.config.__dict__, "max_preheat_minutes": 1440.0})
    start = m.latest_start(now, 17.0, 19.5, now + timedelta(hours=20), 5.0)
    assert start is not None and 360.0 < 20 * 60.0 - start < 1440.0


def test_the_crawling_room_starts_at_the_cap(trained, run_of):
    """Re-review (ruling (c) literally, changed on purpose: it was ``None``): a room
    that reaches the target only after 48 h still starts at arrival − cap."""
    m, now = _model(trained, CRAWL), _now(run_of)
    start = m.latest_start(now, 17.0, 21.0, now + timedelta(hours=14), 5.0)
    assert start is not None
    assert 14 * 60.0 - start == pytest.approx(m.config.preheat_cap_minutes)


def test_an_unreachable_target_far_ahead_keeps_the_lead_at_the_cap(trained, run_of):
    """Re-review I-new: an unreachable target (aimed at max − margin) with the arrival
    47.5 h ahead must not start now (48 h of heating): lead = the cap."""
    m, now = _model(trained, CRAWL), _now(run_of)
    est = m.preheat(now, 17.0, 25.0, 5.0, max_c=24.0)
    assert est.reason["status"] == "unreachable"
    total = 47.5 * 60.0
    start = m.latest_start(now, 17.0, 25.0, now + timedelta(minutes=total), 5.0, max_c=24.0)
    assert start is not None and start > 0.0
    assert total - start == pytest.approx(m.config.preheat_cap_minutes)


def test_the_horizon_is_48_hours():
    assert SIM_HORIZON_MINUTES == 48 * 60


def test_slow_latest_start_48h_is_fast(trained, run_of):
    m, now = _model(trained, SLOW), _now(run_of)
    arrival = now + timedelta(hours=48)
    best = float("inf")
    for _ in range(5):
        t0 = time.process_time()
        m.latest_start(now, 17.0, 19.5, arrival, 5.0, quantile=0.8)
        m.preheat(now, 17.0, 21.0, 5.0)
        best = min(best, time.process_time() - t0)
    assert best < 0.030, best
