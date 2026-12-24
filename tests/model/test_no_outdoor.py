"""A zone with neither an outdoor sensor nor a weather entity (spec §3.5: "Neither:
seasonal constant; status ``no_outdoor``, wider band")."""

from __future__ import annotations

import copy
import dataclasses
from datetime import timedelta
from functools import cache

import baseline_v05
import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.evaluate import Status
from rtm_core.ring import dt_of


@cache
def _run(days: int = 14) -> syn.SyntheticRun:
    return syn.generate(syn.no_outdoor_room(), days, windows=False)


@cache
def _state(days: int = 14) -> dict:
    run = _run(days)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    return m.to_dict()


def _model() -> ZoneModel:
    return ZoneModel.from_dict(_state(), ModelConfig())


def test_seasonal_constant_outdoor_gives_a_reliable_fit():
    m = _model()
    spec = syn.no_outdoor_room()
    p = m.zone_params()
    assert m.last_fit_summary()["status"] == "ok"
    assert p is not None and p.reliable, p
    assert p.a == pytest.approx(spec.a, rel=0.1)
    # the unmeasured outdoor still biases b upwards (0.148 here; 0.235 with a plain
    # constant, 0.12 with the outdoor measured)
    assert p.b_o == pytest.approx(spec.b, rel=0.3)
    summary = m.last_fit_summary()
    assert summary["outdoor_mode"] == "seasonal_constant"
    assert summary["seasonal_outdoor_c"] == pytest.approx(m.seasonal_outdoor_c, abs=5e-4)
    assert abs(p.c) < 0.05  # the constant carries the internal gains: c ≈ 0


def test_preheat_uses_the_seasonal_constant_and_reports_no_outdoor():
    m = _model()
    now = dt_of(m.ring.end_ts)
    est = m.preheat(now, 17.0, 21.0, None)
    assert est.reachable and est.minutes is not None and est.minutes > 0
    assert est.reason["outdoor_source"] == "seasonal_constant"
    # the profile at now: level + daily cycle + the newest day's level
    assert est.outdoor_used_c == pytest.approx(float(m._seasonal_at(m.ring.end_ts)))
    assert m.status(now) == Status.NO_OUTDOOR
    assert est.confidence == "low"
    # the truth at the real (unmeasured) outdoor of the ring end: a cold front (the last
    # day 4 K below the run mean); the newest day level carries it (truth at the run
    # mean: 123 min)
    spec = syn.no_outdoor_room()
    truth = syn.true_preheat_minutes(spec, 17.0, 21.0, _run().outdoor[-1])
    assert truth is not None
    assert est.minutes_full_power == pytest.approx(truth, rel=0.1)


def test_the_band_is_wider_without_outdoor():
    from rtm_core.model import NO_OUTDOOR_BAND, P50, P80, P90

    m = _model()
    now = dt_of(m.ring.end_ts)
    est = m.preheat(now, 17.0, 21.0, None)
    cal = m._calibration
    assert est.reason["band_widened_by"] == NO_OUTDOOR_BAND > 1.0
    for q, minutes in ((P80, est.minutes_p80), (P90, est.minutes_p90)):
        spread = cal.quantile(q) - cal.quantile(P50)
        assert spread > 0
        assert minutes / est.minutes_full_power == pytest.approx(
            cal.quantile(P50) + NO_OUTDOOR_BAND * spread
        )
    # with measured outdoor data the band is the calibration's own (a zone on the profile
    # uses it even when given a reading: its parameters were fitted on the profile)
    assert m._mult(P80, False) == pytest.approx(cal.quantile(P80))
    assert m.preheat(now, 17.0, 21.0, 5.0).reason["outdoor_source"] == "seasonal_constant"


def test_lead_and_coast_work_without_outdoor():
    m = _model()
    now = dt_of(m.ring.end_ts)
    assert m.coast(now, 20.0, 240.0, None) is not None
    start = m.latest_start(now, 18.0, 21.0, now + timedelta(hours=8), None)
    assert start is not None and 0.0 < start < 8 * 60


def test_seasonal_constant_round_trips():
    m = _model()
    again = ZoneModel.from_dict(m.to_dict(), ModelConfig())
    assert again.seasonal_outdoor_c == pytest.approx(m.seasonal_outdoor_c)
    now = dt_of(m.ring.end_ts)
    assert again.preheat(now, 17.0, 21.0, None) == m.preheat(now, 17.0, 21.0, None)


def test_a_zone_with_an_outdoor_sensor_has_no_seasonal_constant(trained):
    m = trained("radiator", 14)
    assert m.seasonal_outdoor_c is None
    assert m.last_fit_summary()["outdoor_mode"] == "measured"


@cache
def _v05_state() -> dict:
    run = syn.generate(syn.no_outdoor_room(), 14, windows=False)
    old = baseline_v05.RCThermalModel(baseline_v05.ModelConfig())
    old.load_history(run.samples, replace=True)
    old.fit(run.samples[-1].ts)
    state = old.to_dict()
    assert state["params"]["use_outdoor"] is False
    return state


def test_migrated_v05_zone_without_outdoor_keeps_a_preheat():
    state = copy.deepcopy(_v05_state())
    m = ZoneModel.from_dict(state, ModelConfig())
    now = dt_of(m.ring.end_ts)
    p = m.zone_params()
    assert p is not None and p.reliable and p.reason is None
    assert m.seasonal_outdoor_c is not None
    est = m.preheat(now, 17.0, 21.0, None)  # first refresh, before any refit
    assert est.reason["status"] == "ok" and est.minutes is not None
    assert est.reason["outdoor_source"] == "seasonal_constant"
    assert m.status(now) == Status.NO_OUTDOOR
    # the same minutes as v0.5 (the constant carries v0.5's c / b)
    old = baseline_v05.RCThermalModel.from_dict(
        copy.deepcopy(_v05_state()), baseline_v05.ModelConfig()
    )
    v05 = old.preheat(now, 17.0, 21.0, None)
    assert est.minutes_full_power == pytest.approx(v05.minutes, rel=0.05)
    # the refit stays in the mode
    m.fit(now + timedelta(hours=1))
    assert m.zone_params().reliable and m.seasonal_outdoor_c is not None


def test_a_no_outdoor_zone_with_the_evidence_gets_the_stability_rule():
    """Fix round 2: status no_outdoor comes before ready, so the zone was never READY and
    its refits were never rate-limited. With the readiness evidence (heat-ups, held-out
    error) apart from outdoor data, ``limit_step`` applies."""
    run = _run()
    now = run.samples[-1].ts
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    m.fit(now)
    assert m.status(now) == Status.NO_OUTDOOR
    assert m._was_ready
    free_a = m.zone_params().a
    m._params = m._params._replace(a=free_a * 0.98)
    m._params_fit_ts = now.timestamp() - 0.05 * 86400.0
    m.fit(now)
    assert m.last_fit_summary()["better_by"] < 0.10
    assert m.zone_params().a == pytest.approx(free_a * 0.98 * 1.01, rel=1e-6)


def test_a_preheat_during_the_fit_sees_the_old_profile_with_the_old_params(monkeypatch):
    """Fix round 2: the fit runs in the executor while preheat runs on the event loop.
    The seasonal profile the fit learns is published together with the parameters, so
    a preheat in between never pairs a new ``T_c`` with the old parameters."""
    import rtm_core.model as model_mod

    m = ZoneModel.from_dict(copy.deepcopy(_v05_state()), ModelConfig())
    now = dt_of(m.ring.end_ts)
    before = (m.seasonal_outdoor_c, m.zone_params())
    seen = []
    real = model_mod.select_model

    def spy(*args, **kwargs):
        seen.append((m.seasonal_outdoor_c, m.zone_params()))
        return real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "select_model", spy)
    m.fit(now + timedelta(hours=1))
    assert seen and all(s == before for s in seen)
    assert m.seasonal_outdoor_c != before[0]  # the refit learned its own profile


@cache
def _v05_partial_state() -> dict:
    """A v0.5 zone fitted without outdoor (``use_outdoor=False``: the outdoor sensor
    came late, for under half of the history) whose ring does hold outdoor values."""
    run = syn.generate(syn.no_outdoor_room(has_outdoor=True), 14, windows=False)
    cut = run.samples[0].ts + timedelta(days=10)
    samples = [s if s.ts >= cut else dataclasses.replace(s, outdoor_c=None) for s in run.samples]
    old = baseline_v05.RCThermalModel(baseline_v05.ModelConfig())
    old.load_history(samples, replace=True)
    old.fit(samples[-1].ts)
    state = old.to_dict()
    assert state["params"]["use_outdoor"] is False
    return state


def test_a_migrated_partial_outdoor_zone_uses_its_constant_until_the_refit():
    """Fix round 2: v0.5's no-outdoor parameters (``dT = a·u − b·T + c``) migrate to
    ``T_c = c/b``, ``c = 0``. Until the first refit a measured outdoor must not replace
    ``T_c``: with ``c = 0`` it drops the internal gains (and v0.5's c/b is no outdoor
    temperature)."""
    m = ZoneModel.from_dict(copy.deepcopy(_v05_partial_state()), ModelConfig())
    now = dt_of(m.ring.end_ts)
    assert m.seasonal_outdoor_c is not None
    est = m.preheat(now, 17.0, 21.0, 4.0)
    assert est.reason["outdoor_source"] == "seasonal_constant"
    old = baseline_v05.RCThermalModel.from_dict(
        copy.deepcopy(_v05_partial_state()), baseline_v05.ModelConfig()
    )
    # v0.5's own full-power minutes (its ``minutes`` carries its episode correction)
    assert est.minutes_full_power == pytest.approx(
        old.preheat(now, 17.0, 21.0, 4.0).minutes_full_power, rel=0.05
    )
    # the refit sees the outdoor sensor: measured mode
    m.fit(now + timedelta(hours=1))
    assert m.seasonal_outdoor_c is None
    assert m.preheat(now, 17.0, 21.0, 4.0).reason["outdoor_source"] == "current"


def test_the_day_levels_use_the_shared_window_residual(monkeypatch):
    """Phase 3 review M4: the seasonal day levels and window_sse score the windows with
    one residual (all the model's terms), not a copy of the balance."""
    import rtm_core.model as model_mod

    calls = []
    real = model_mod.window_residuals
    monkeypatch.setattr(model_mod, "window_residuals", lambda p, w: calls.append(1) or real(p, w))
    run = _run()
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    assert calls


def test_the_episode_log_records_the_outdoor_the_prediction_used():
    """Phase 3 review M7: an episode's ``out_c`` is the outdoor its prediction was made
    with (here the seasonal profile), not the raw sensor column (empty here)."""
    run = _run()
    m = ZoneModel(ModelConfig())
    end = run.samples[-1].ts
    cut = end - timedelta(days=5)
    m.load_history([x for x in run.samples if x.ts < cut], replace=True)
    m.fit(cut)
    for x in run.samples:
        if x.ts >= cut:
            m.add_sample(x)
    m.fit(end)
    eps = [e for e in m.log.entries if not e.legacy]
    assert eps
    assert all(e.out_c is not None for e in eps), [e.out_c for e in eps]
