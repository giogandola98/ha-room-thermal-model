"""Calibration of the pre-heat from the episode log (spec §3.6) through the facade: real
heat-ups, each with the minutes the parameters fitted before it predicted."""

from __future__ import annotations

from datetime import timedelta
from functools import cache

import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.ring import dt_of


@cache
def _state() -> dict:
    """A thermostatic valve with a proportional band and a cycling burner, refitted
    daily for 11 days after 10 days of history (as in production, hourly refits)."""
    run = syn.generate(syn.trv_cycling_room(), 21, windows=False)
    t0 = run.samples[0].ts
    model = ZoneModel(ModelConfig())
    first = [s for s in run.samples if s.ts < t0 + timedelta(days=10)]
    model.load_history(first, replace=True)
    model.fit(first[-1].ts)
    day = 10
    for s in run.samples[len(first) :]:
        model.add_sample(s)
        if s.ts >= t0 + timedelta(days=day + 1):
            day += 1
            model.fit(s.ts)
    return model.to_dict()


def _model() -> ZoneModel:
    return ZoneModel.from_dict(_state(), ModelConfig())


def _now(m: ZoneModel):
    return dt_of(m.ring.end_ts)


def test_trv_cycling_room_learns_the_calibration():
    m = _model()
    live = [ep for ep in m.log.entries if not ep.legacy]
    assert len(live) >= 8
    # full power reaches the target too early: the real heat-ups take longer
    ratios = sorted(ep.ratio for ep in live)
    assert ratios[len(ratios) // 2] > 1.0
    cal = m.last_fit_summary()["calibration"]
    assert cal["episodes"] == len(live)
    assert 1.0 < cal["p50"] <= cal["p80"] <= cal["p90"]
    est = m.preheat(_now(m), 17.5, 20.5, 5.0)
    assert est.minutes == pytest.approx(est.minutes_p50)
    assert est.minutes_full_power < est.minutes_p50 <= est.minutes_p80
    q = m.preheat(_now(m), 17.5, 20.5, 5.0, quantile=0.8)
    assert q.minutes == pytest.approx(est.minutes_p80)
    cov = m.quality().p80_coverage
    assert cov is not None and cov >= 0.6


def test_logged_predictions_were_made_with_earlier_data():
    m = _model()
    starts = [ep.ts for ep in m.log.entries if not ep.legacy]
    fitted = [end for end, _ in m._history]
    assert min(starts) >= min(fitted)  # nothing logged before the first fit's data end


def test_log_round_trip_is_lossless():
    m = _model()
    again = ZoneModel.from_dict(m.to_dict(), ModelConfig())
    assert [e.to_list() for e in again.log.entries] == [e.to_list() for e in m.log.entries]
    assert again.preheat(_now(m), 17.5, 20.5, 5.0) == m.preheat(_now(m), 17.5, 20.5, 5.0)


def test_hold_cost():
    m = _model()
    p = m.zone_params()
    loss, duty = m.hold_cost(20.0, 5.0)
    assert loss == pytest.approx(p.b_o * 15.0 - p.c)
    assert duty == pytest.approx(loss / p.a)
    assert ZoneModel(ModelConfig()).hold_cost(20.0, 5.0) is None
