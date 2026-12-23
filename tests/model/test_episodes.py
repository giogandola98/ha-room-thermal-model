"""Thermostatic valves, eco/comfort setpoints, learning effort and plausibility."""

from __future__ import annotations

import dataclasses

import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.episodes import APPROACH_BAND_K, SETPOINT_BAND_K, learning_effort
from rtm_core.grid import Grid

SCENARIOS = [
    (t0, target, tout)
    for t0 in (16.0, 17.0, 18.5)
    for target in (20.0, 21.0)
    for tout in (4.0, 11.0)
]


def _grid(indoor, effort):
    n = len(indoor)
    return Grid(5.0, 0.0, list(indoor), [10.0] * n, list(effort), [False] * n)


def test_learning_effort_drops_on_off_approach_band():
    # on/off effort: the last APPROACH_BAND_K below the top may be a throttling valve
    indoor = [18.0, 18.0, 18.4, 18.8, 19.2, 19.6, 19.8, 19.9, 18.0]
    effort = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert APPROACH_BAND_K == 0.7  # top 19.9: rows from 19.2 up are not learnt from
    eff = learning_effort(_grid(indoor, effort))
    assert eff == [0.0, 1.0, 1.0, 1.0, None, None, None, None, 0.0]
    # a measured valve opening reports the throttling itself: kept
    measured = [0.0, 1.0, 0.9, 0.8, 0.6, 0.4, 0.3, 0.2, 0.0]
    assert learning_effort(_grid(indoor, measured)) == measured


def _fit(spec, days=21.0, *, use_setpoint=True):
    run = syn.generate(spec, days, windows=False)
    model = ZoneModel(ModelConfig())
    model.load_history(run.samples if use_setpoint else _strip(run.samples), replace=True)
    summary = model.fit(run.samples[-1].ts)
    return run, model, summary


def _strip(samples):
    return [dataclasses.replace(s, setpoint_c=None) for s in samples]


def _full_power_rel(spec, model, now):
    """Mean relative error of the full-power pre-heat vs the truth (fully open valve)."""
    rel = []
    for t0, target, tout in SCENARIOS:
        truth = syn.true_preheat_minutes(spec, t0, target, tout)
        est = model.preheat(now, t0, target, tout)
        assert truth is not None and est.minutes_full_power is not None
        rel.append(abs(est.minutes_full_power - truth) / truth)
    return sum(rel) / len(rel)


def test_trv_room_heating_rate_and_preheat():
    """Boiler off for days, a throttling valve inside its band: neither is learnt."""
    spec = syn.trv_room()
    run, model, _ = _fit(spec)
    p = model.zone_params()
    assert p.reliable
    assert abs(p.a - spec.a) / spec.a < 0.08
    assert abs(p.b_o - spec.b) / spec.b < 0.15
    assert abs(p.d_min - spec.dead_time_minutes) <= 10
    assert _full_power_rel(spec, model, run.samples[-1].ts) < 0.05
    assert model.quality().maturity > 0


def test_trv_room_without_setpoint_stays_close():
    """The run-top band of :func:`learning_effort` without a setpoint column."""
    spec = syn.trv_room()
    run, model, _ = _fit(spec, use_setpoint=False)
    p = model.zone_params()
    assert p.reliable
    assert abs(p.a - spec.a) / spec.a < 0.20
    assert abs(p.b_o - spec.b) / spec.b < 0.20
    assert _full_power_rel(spec, model, run.samples[-1].ts) < 0.16


@pytest.mark.parametrize("seed", [1, 3, 5])
def test_eco_comfort_rooms_are_fitted(seed):
    """Overnight eco → morning comfort: the room regulates at a setpoint nearly every
    time it heats; the open-loop score uses each run up to its first throttled row."""
    spec = syn.trv_eco_comfort_room(seed=seed)
    run, model, summary = _fit(spec)
    p = model.zone_params()
    assert summary["status"] == "ok" and p is not None and p.reliable
    assert abs(p.a - spec.a) / spec.a < 0.06
    now = run.samples[-1].ts
    truth = syn.true_preheat_minutes(spec, 17.0, 21.0, 2.0)
    est = model.preheat(now, 17.0, 21.0, 2.0)
    assert truth is not None and est.minutes_full_power is not None
    assert abs(est.minutes_full_power - truth) / truth < 0.08


def test_eco_comfort_without_setpoint_is_usable():
    spec = syn.trv_eco_comfort_room(seed=1)
    run, model, _ = _fit(spec, use_setpoint=False)
    p = model.zone_params()
    assert p is not None and p.reliable
    assert abs(p.a - spec.a) / spec.a < 0.15


def test_unreliable_parameters_give_no_preheat():
    run, model, _ = _fit(syn.trv_room(), 10.0)
    model._params = model._params._replace(reliable=False, reason="implausible")
    est = model.preheat(run.samples[-1].ts, 18.0, 20.0, 10.0)
    assert est.minutes is None and not est.reachable
    assert est.max_reachable_c is None
    assert est.reason["status"] == "unreliable"


def test_v05_state_without_reliable_flag_is_usable():
    import baseline_v05

    run = syn.generate(syn.trv_room(), 10.0, windows=False)
    old = baseline_v05.RCThermalModel(baseline_v05.ModelConfig())
    old.load_history(run.samples, replace=True)
    old.fit(run.samples[-1].ts)
    state = old.to_dict()
    state["params"].pop("reliable")
    restored = ZoneModel.from_dict(state, ModelConfig())
    est = restored.preheat(run.samples[-1].ts, 18.0, 20.0, 10.0)
    assert est.reason["status"] != "unreliable"


def _grid_sp(indoor, effort, setpoint):
    """Grid with an explicit per-row setpoint column."""
    n = len(indoor)
    return Grid(5.0, 0.0, list(indoor), [10.0] * n, list(effort), [False] * n, list(setpoint))


def test_learning_effort_uses_setpoint_band_not_run_top():
    # One long reported-heating run: eco regulation around 17 (throttled against sp=17),
    # then the morning target jumps to 21 and the room climbs. A band around the run top
    # (21) would keep the throttled eco rows; the setpoint band drops exactly them.
    indoor = [16.9, 16.9, 16.9, 17.3, 18.3, 19.3, 20.3, 20.7, 20.9]
    effort = [1.0] * 9
    setpoint = [17.0, 17.0, 17.0, 21.0, 21.0, 21.0, 21.0, 21.0, 21.0]
    assert SETPOINT_BAND_K == 0.6
    eff = learning_effort(_grid_sp(indoor, effort, setpoint))
    # eco rows (>= 17 - 0.6 = 16.4 while sp=17) are throttling -> None;
    # the climb 17.3..20.3 is full power -> kept; 20.7, 20.9 (>= 21 - 0.6 = 20.4) throttling.
    assert eff == [None, None, None, 1.0, 1.0, 1.0, 1.0, None, None]


def test_learning_effort_without_setpoint_falls_back_to_run_top():
    # Same shape but no setpoint column: must behave exactly like before (run-top band).
    indoor = [16.9, 16.9, 16.9, 17.3, 18.3, 19.3, 20.3, 20.7, 20.9]
    effort = [1.0] * 9
    # top 20.9, APPROACH_BAND_K 0.7 -> cut 20.2: only the last three rows dropped.
    eff = learning_effort(_grid(indoor, effort))
    assert eff == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, None, None, None]
