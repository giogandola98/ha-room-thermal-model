"""Preheat / coast predictions of the facade against the simulated truth."""

from __future__ import annotations

import copy
import json
from datetime import timedelta
from functools import cache

import pytest

from rtm_core import ForecastPoint, ModelConfig, ZoneModel
from rtm_core import synthetic as syn

SCENARIOS = [
    (t0, target, tout)
    for t0 in (16.0, 17.0, 18.5)
    for target in (20.0, 21.0, 21.5)
    for tout in (-3.0, 4.0, 11.0)
]


def _errors(model, spec, now, scenarios=SCENARIOS):
    errs = []
    for t0, target, tout in scenarios:
        truth = syn.true_preheat_minutes(spec, t0, target, tout)
        if truth is None:
            continue
        est = model.preheat(now, t0, target, tout)
        assert est.reachable, (t0, target, tout)
        errs.append((est.minutes - truth, truth))
    return errs


@cache
def _floor_state() -> dict:
    run = syn.generate(syn.underfloor_room(), 14)
    m = ZoneModel(ModelConfig(emitter_type="floor"))
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    return m.to_dict()


@pytest.mark.parametrize("name", ["radiator", "fast_radiator"])
@pytest.mark.parametrize("windows", [False, True])
def test_preheat_mae_vs_truth(trained, run_of, name, windows):
    m = trained(name, 14, windows)
    now = run_of(name, 14, windows).samples[-1].ts
    errs = _errors(m, syn.ROOMS[name](), now)
    mae = sum(abs(e) for e, _ in errs) / len(errs)
    assert len(errs) >= 15
    assert mae < 5.0


def test_preheat_slow_underfloor_relative(run_of):
    m = ZoneModel.from_dict(_floor_state(), ModelConfig(emitter_type="floor"))
    now = run_of("underfloor", 14).samples[-1].ts
    spec = syn.underfloor_room()
    errs = []
    for t0, target, tout in SCENARIOS:
        truth = syn.true_preheat_minutes(spec, t0, target, tout)
        est = m.preheat(now, t0, target, tout)
        if truth is None or est.minutes is None:  # beyond the 12-h floor cap
            continue
        errs.append(abs(est.minutes - truth) / truth)
    assert len(errs) >= 15
    assert sum(errs) / len(errs) < 0.15


def test_no_outdoor_room_reports_no_outdoor(trained, run_of):
    """Without outdoor data v1 falls back to a seasonal profile (spec: "Neither: seasonal
    constant; status no_outdoor, wider band") and says so."""
    m = trained("no_outdoor", 14)
    now = run_of("no_outdoor", 14).samples[-1].ts
    est = m.preheat(now, 17.0, 21.0, None)
    assert est.minutes is not None
    assert est.reason["outdoor_source"] == "seasonal_constant"
    assert str(m.status(now)) == "no_outdoor"


def test_unreachable_on_very_cold_outdoor(trained, run_of):
    now = run_of("fast_radiator", 14).samples[-1].ts
    m = trained("fast_radiator", 14)
    est = m.preheat(now, 15.0, 21.0, -15.0)
    assert not est.reachable and est.minutes is None
    assert est.max_reachable_c < 21.1
    assert est.reason["status"] == "unreachable"
    assert syn.true_preheat_minutes(syn.fast_radiator_room(), 15.0, 21.0, -15.0) is None


def test_already_at_target_and_not_fitted(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    est = trained("radiator", 14).preheat(now, 21.0, 20.5, 5.0)
    assert est.minutes == 0.0 and est.reachable
    fresh = ZoneModel(ModelConfig())
    est = fresh.preheat(now, 17.0, 21.0, 5.0)
    assert est.minutes is None and est.reason["status"] == "not_fitted"
    assert fresh.coast(now, 20.0, 60, 5.0) is None


def test_reason_and_new_estimate_fields(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    est = trained("radiator", 14).preheat(now, 17.0, 21.0, 5.0)
    for key in (
        "model",
        "a_k_per_h",
        "b_o_per_h",
        "k_n_per_h",
        "c_k_per_h",
        "terms",
        "emitter_lag_minutes",
        "time_constant_h",
        "outdoor_source",
        "calibration",
        "status",
    ):
        assert key in est.reason, key
    assert est.outdoor_used_c == 5.0
    assert est.minutes == pytest.approx(est.minutes_p50)
    assert est.minutes_p50 <= est.minutes_p80 <= est.minutes_p90
    assert est.minutes_full_power is not None
    assert est.scenario == "frozen"  # no house model enabled
    assert est.minutes_alone is None and est.minutes_together is None
    assert est.confidence in ("high", "medium", "low")
    q = trained("radiator", 14).preheat(now, 17.0, 21.0, 5.0, quantile=0.8)
    assert q.minutes == pytest.approx(est.minutes_p80)


def test_preheat_with_forecast(trained, run_of):
    run = run_of("radiator", 14)
    now = run.samples[-1].ts
    m = trained("radiator", 14)
    spec = syn.radiator_room()
    # front arriving: −3 °C/h for 3 hours
    fc = [ForecastPoint(now + timedelta(hours=h), 8.0 - 3.0 * h) for h in range(0, 4)]
    est = m.preheat(now, 16.0, 21.0, 8.0, fc)
    flat = m.preheat(now, 16.0, 21.0, 8.0)
    assert est.minutes > flat.minutes
    assert est.reason["outdoor_source"] == "forecast"

    def tout(t_min: float) -> float:
        return max(-1.0, 8.0 - 3.0 * t_min / 60.0)

    truth = syn.true_preheat_minutes(spec, 16.0, 21.0, tout)
    assert abs(est.minutes - truth) < 10.0


def test_outdoor_fallbacks(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    m = trained("radiator", 14)
    assert m.preheat(now, 17.0, 21.0, 5.0).reason["outdoor_source"] == "current"
    est = m.preheat(now, 17.0, 21.0, None)
    assert est.reachable and est.reason["outdoor_source"] == "model_reference"


def test_coast_vs_truth(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    m = trained("radiator", 14)
    spec = syn.radiator_room()
    later = now + timedelta(hours=2)  # the heat of the last samples has arrived
    for t0, minutes, tout in [(21.0, 120, 0.0), (20.0, 360, 8.0), (19.0, 30, -5.0)]:
        pred = m.coast(later, t0, minutes, tout)
        assert abs(pred - syn.true_coast(spec, t0, minutes, tout)) < 0.3
    assert m.coast(later, 21.0, 0, 5.0) == pytest.approx(21.0)


def test_queries_do_not_mutate(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    m = trained("radiator", 14)
    before = copy.deepcopy(m.to_dict())
    fc = [ForecastPoint(now + timedelta(hours=1), 2.0)]
    m.preheat(now, 17.0, 21.0, 5.0, fc)
    m.coast(now, 21.0, 120, 5.0, fc)
    m.latest_start(now, 17.0, 21.0, now + timedelta(hours=5), 5.0, fc)
    m.parameters()
    m.quality()
    m.status()
    assert m.to_dict() == before


def test_json_round_trip_identical_outputs(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    m = trained("radiator", 14)
    text = json.dumps(m.to_dict())
    m2 = ZoneModel.from_dict(json.loads(text), ModelConfig())
    fc = [ForecastPoint(now + timedelta(hours=h), 5.0 - h) for h in range(4)]
    for args in [(17.0, 21.0, 5.0), (16.0, 20.5, None), (18.0, 21.0, -2.0)]:
        a = m.preheat(now, *args, fc)
        b = m2.preheat(now, *args, fc)
        assert a == b
    assert m.coast(now, 21.0, 90, 3.0) == m2.coast(now, 21.0, 90, 3.0)
    arrival = now + timedelta(hours=6)
    assert m.latest_start(now, 17.0, 21.0, arrival, 5.0) == m2.latest_start(
        now, 17.0, 21.0, arrival, 5.0
    )
    assert m.parameters() == m2.parameters()
    assert m.quality() == m2.quality()
    assert m.status() == m2.status()
    assert m2.to_dict() == m.to_dict()
    assert len(text) < 400_000


def test_from_dict_tolerates_garbage_and_reset(trained):
    with pytest.raises(ValueError):
        ZoneModel.from_dict({"version": 999}, ModelConfig())
    with pytest.raises(ValueError):
        ZoneModel.from_dict("garbage", ModelConfig())  # type: ignore[arg-type]
    m = trained("radiator", 14)
    m.reset()
    assert m.parameters() is None and m.quality().samples == 0
    assert len(m.archive) == 0


def test_max_reachable_is_capped(trained, run_of):
    now = run_of("radiator", 14).samples[-1].ts
    m = trained("radiator", 14)
    est = m.preheat(now, 17.0, 21.0, 5.0)
    capped = m.preheat(now, 17.0, 21.0, 5.0, max_c=24.0)
    assert capped.max_reachable_c == 24.0 < est.max_reachable_c
    assert capped.minutes == pytest.approx(est.minutes)  # dynamics unchanged
    over = m.preheat(now, 17.0, 25.0, 5.0, max_c=24.0)
    assert not over.reachable and over.minutes is None
    assert over.reason["status"] == "unreachable"


def test_floor_cap_is_twelve_hours():
    """Phase 4 review (changed on purpose): the cap limits only the lead of
    preheat_start / preheat_now; the simulations look 48 h ahead whatever the cap."""
    from rtm_core.base import SIM_HORIZON_MINUTES

    assert SIM_HORIZON_MINUTES == 48 * 60 > ModelConfig(emitter_type="floor").preheat_cap_minutes
    assert ModelConfig().preheat_cap_minutes == 360
    assert ModelConfig(emitter_type="floor").preheat_cap_minutes == 720
    assert ModelConfig(max_preheat_minutes=200).preheat_cap_minutes == 200
