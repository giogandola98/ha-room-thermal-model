"""v1 acceptance on the simulator (spec §4.2, Task 8.1): one test per row and check,
parametrised over seeds 1–5, 60-day scenarios unless the row says otherwise.

The truth is richer than the model (:mod:`rtm_core.synthetic`): a 2-node envelope and an
emitter node in the new rooms (``syn.ENVELOPE``), neighbour rooms simulated as rooms
(:func:`~rtm_core.synthetic.generate_house`). Rows that already had a scenario test in
Phases 3–7 reuse that test module's generator and scoring helpers (imported, not copied).

Heat-up errors use the rolling protocol with live feeding
(``evaluate_model(..., "rolling", live=True)``): refits every 4 days on all earlier data,
and the samples up to each heat-up start fed to the model before it predicts, as a live
zone has them. ``rel_mae`` = MAE / mean duration.

Markers: every test is ``acceptance``; seeds 4–5 (and the 5-seed counts) are also
``slow``. Pull requests run the 3-seed subset (``-m "acceptance and not slow"``), the
nightly and tag workflow runs everything. A row the model does not meet yet is an
``xfail(strict=True)`` with its measured numbers in the reason (spec: thresholds are not
weakened); the task report lists what each would take.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import cache

import numpy as np
import pytest
import test_house as house
import test_solar as solar
import test_window as win

from rtm_core import ForecastPoint, ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.evaluate import (
    Status,
    evaluate_model,
    evaluate_open_loop,
    heatup_targets,
    ring_outdoor,
)
from rtm_core.features import window_mask
from rtm_core.model import STATE_MAX_AGE_S
from rtm_core.outdoor import OutdoorCalibration
from rtm_core.ring import FineRing, dt_of, resample
from rtm_core.sun import elevations_deg

pytestmark = pytest.mark.acceptance

DAYS = 60
SEEDS = (1, 2, 3, 4, 5)
PR_SEEDS = (1, 2, 3)

# Rows the current model does not meet: (row, seed) -> measured numbers. Seed None = the
# whole row. Filled from the measured values (task report: per-row table, what it takes).
KNOWN_FAILING: dict[tuple[str, int | None], str] = {
    ("floor_mae", 1): "rel_mae 0.228 (n 31) > 0.20",
    ("floor_mae", 2): "rel_mae 0.299 (n 26) > 0.20",
    ("sparse_mae", 1): "rel_mae 0.237 (n 45) > 0.20",
    ("sparse_mae", 3): "rel_mae 0.234 (n 36) > 0.20",
    ("sparse_reliable", 1): "first rolling fold unreliable (then provisional, ready)",
    ("sparse_reliable", 3): "folds 2, 5 and 6 of 13 unreliable",
    ("unheated", None): "no open-loop origin scored (n 0): the unheated zone has no "
    "reliable fit without heating contrast (README, Limitations)",
    ("long_fit_time", None): "hourly fit 650-730 ms of CPU on CI > 250 ms budget",
    ("long_winter", 3): "second-winter error 0.072 > first winter 0.068 (n 47 / 50); the "
    "parameters fitted before each winter are the same (a 2.17 / 2.15 K/h, b_o 0.043 / "
    "0.042 /h): year-to-year noise of the heat-ups, not the summer",
}


def seeds(row: str, only: tuple[int, ...] = SEEDS) -> list:
    """Seed parameters of ``row``: seeds outside the PR subset are ``slow``; a known
    failing (row, seed) is a strict xfail with its numbers."""
    out = []
    for s in only:
        marks = [] if s in PR_SEEDS else [pytest.mark.slow]
        why = KNOWN_FAILING.get((row, s)) or KNOWN_FAILING.get((row, None))
        if why:
            marks.append(pytest.mark.xfail(strict=True, reason=why))
        out.append(pytest.param(s, marks=marks, id=f"seed{s}"))
    return out


def seed_sets(row: str) -> list:
    """For checks over seeds ("in ≥ 4 of 5 seeds"): the PR subset and all five (slow)."""
    out = []
    for ids, sel, slow in (("seeds1-3", PR_SEEDS, False), ("seeds1-5", SEEDS, True)):
        marks = [pytest.mark.slow] if slow else []
        why = KNOWN_FAILING.get((row, None))
        if why:
            marks.append(pytest.mark.xfail(strict=True, reason=why))
        out.append(pytest.param(sel, marks=marks, id=ids))
    return out


def _ring(samples) -> FineRing:
    cfg = ModelConfig()
    return resample(samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)


def _fit(samples, cfg: ModelConfig | None = None, now: datetime | None = None) -> ZoneModel:
    m = ZoneModel(cfg or ModelConfig())
    m.load_history(samples, replace=True)
    m.fit(now or samples[-1].ts)
    return m


def _rolling(run: syn.SyntheticRun, cfg: ModelConfig) -> dict:
    """Live rolling heat-up errors with the p80 coverage, and the status of every fold
    model after its fit."""
    models: list[ZoneModel] = []

    def factory() -> ZoneModel:
        models.append(ZoneModel(cfg))
        return models[-1]

    res = evaluate_model(factory, run, "rolling", live=True, quantile=0.8)
    return res | {"statuses": [str(m.status()) for m in models]}


def _rest_now(m: ZoneModel) -> datetime:
    """A time far enough after the model's newest sample that the emitter is idle (a
    pre-heat from rest)."""
    return dt_of((m._last_sample_ts or 0.0) + STATE_MAX_AGE_S + 60.0)


def _report(row: str, seed, **values) -> None:
    txt = ", ".join(
        f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in values.items()
    )
    print(f"\n[{row}] seed {seed}: {txt}")


# ----- row 1: radiator, on/off, report-on-change 0.1 K ---------------------------------
@cache
def _radiator(seed: int) -> dict:
    spec = syn.envelope_radiator_room(seed=seed)
    run = syn.generate(spec, DAYS)
    run = replace(run, samples=syn.report_on_change(run, threshold_k=0.1))
    p = _fit(run.samples).zone_params()
    return {"spec": spec, "params": p, "eval": _rolling(run, ModelConfig())}


@pytest.mark.parametrize("seed", seeds("radiator_params"))
def test_radiator_parameters_are_recovered_within_15_percent(seed):
    case = _radiator(seed)
    spec, p = case["spec"], case["params"]
    _report("radiator", seed, a=p.a, a_true=spec.a, b_o=p.b_o, b_true=spec.b)
    assert p.reliable
    assert abs(p.a / spec.a - 1.0) <= 0.15
    assert abs(p.b_o / spec.b - 1.0) <= 0.15


@pytest.mark.parametrize("seed", seeds("radiator_mae"))
def test_radiator_heat_up_mae_is_at_most_12_percent(seed):
    ev = _radiator(seed)["eval"]
    _report("radiator", seed, rel_mae=ev["rel_mae"], n=ev["n"], p80_coverage=ev["coverage"])
    assert ev["n"] >= 40
    assert ev["rel_mae"] <= 0.12


# ----- row 2: slow radiator, sparse sensor (30–60 min, 0.2 K) ---------------------------
@cache
def _sparse(seed: int) -> dict:
    spec = syn.sparse_slow_radiator_room(seed=seed)
    run = syn.generate(spec, DAYS)
    run = replace(run, samples=syn.periodic_reports(run, (30.0, 60.0), seed=seed))
    return {"spec": spec, "eval": _rolling(run, ModelConfig())}


@pytest.mark.parametrize("seed", seeds("sparse_mae"))
def test_sparse_slow_radiator_heat_up_mae_is_at_most_20_percent(seed):
    ev = _sparse(seed)["eval"]
    _report("sparse", seed, rel_mae=ev["rel_mae"], n=ev["n"], p80_coverage=ev["coverage"])
    assert ev["n"] >= 20
    assert ev["rel_mae"] <= 0.20


@pytest.mark.parametrize("seed", seeds("sparse_reliable"))
def test_sparse_slow_radiator_is_never_unreliable(seed):
    st = _sparse(seed)["eval"]["statuses"]
    _report("sparse", seed, statuses=st)
    assert Status.UNRELIABLE.value not in st


# ----- row 3: floor heating -------------------------------------------------------------
FLOOR = ModelConfig(emitter_type="floor")
OVERSHOOT_H = 8  # the slab keeps heating after the switch-off for hours


@cache
def _floor(seed: int) -> dict:
    spec = syn.floor_heating_room(seed=seed)
    run = syn.generate(spec, DAYS, sample_minutes=5)
    return {"spec": spec, "run": run, "params": _fit(run.samples, FLOOR).zone_params()}


@pytest.mark.parametrize("seed", seeds("floor_lag"))
def test_floor_lag_is_found_within_0_6_to_1_6_of_the_truth(seed):
    case = _floor(seed)
    spec, p = case["spec"], case["params"]
    truth = spec.emitter_tau_minutes + spec.dead_time_minutes
    ratio = (p.tau_h_min + p.d_min) / truth
    _report("floor", seed, lag=(p.tau_h_min, p.d_min), truth=truth, ratio=ratio)
    assert p.reliable
    assert 0.6 <= ratio <= 1.6


@pytest.mark.parametrize("seed", seeds("floor_mae"))
def test_floor_heat_up_mae_is_at_most_20_percent(seed):
    ev = _rolling(_floor(seed)["run"], FLOOR)
    _report("floor", seed, rel_mae=ev["rel_mae"], n=ev["n"], p80_coverage=ev["coverage"])
    assert ev["n"] >= 15
    assert ev["rel_mae"] <= 0.20


@cache
def _overshoot(seed: int) -> dict:
    """Every switch-off after ≥ 2 h of heating followed by ``OVERSHOOT_H`` hours without
    heat in the second half of the run: the overshoot (peak of the true temperature over
    those hours − the temperature at the switch-off) against the one the model fitted on
    the first half predicts (peak of ``coast`` every 15 min, fed up to the switch-off)."""
    case = _floor(seed)
    run = case["run"]
    cut = run.start + timedelta(days=DAYS // 2)
    m = _fit([s for s in run.samples if s.ts < cut], FLOOR, cut)
    eff = np.asarray(run.effort)
    true = np.asarray(run.true_temp)
    pos = sum(1 for s in run.samples if s.ts < cut)
    n_min = OVERSHOOT_H * 60
    errs, sizes = [], []
    for k in range(DAYS // 2 * 1440 + 120, len(eff) - n_min):
        if not (eff[k - 1] > 0 and eff[k] == 0 and eff[k - 120 : k].all()):
            continue
        if eff[k : k + n_min].any():
            continue
        now = run.start + timedelta(minutes=k)
        while pos < len(run.samples) and run.samples[pos].ts <= now:
            m.add_sample(run.samples[pos])
            pos += 1
        t0 = float(true[k])
        out = float(run.outdoor[k])
        fc = [
            ForecastPoint(now + timedelta(hours=h), float(run.outdoor[k + 60 * h]))
            for h in range(OVERSHOOT_H)
        ]
        pred = [m.coast(now, t0, mins, out, fc) for mins in range(15, n_min + 1, 15)]
        if any(v is None for v in pred):
            continue
        errs.append((max(pred) - t0) - (float(true[k : k + n_min].max()) - t0))
        sizes.append(float(true[k : k + n_min].max()) - t0)
    return {"errs": np.array(errs), "sizes": np.array(sizes)}


@pytest.mark.parametrize("seed", seeds("floor_overshoot"))
def test_floor_overshoot_after_switch_off_is_predicted_within_0_3_k(seed):
    r = _overshoot(seed)
    errs = r["errs"]
    _report(
        "floor",
        seed,
        events=len(errs),
        overshoot_mean=float(r["sizes"].mean()) if len(errs) else math.nan,
        err_mae=float(np.abs(errs).mean()) if len(errs) else math.nan,
        err_max=float(np.abs(errs).max()) if len(errs) else math.nan,
    )
    assert len(errs) >= 5
    assert float(np.abs(errs).mean()) <= 0.3


# ----- row 4: heat pump, weather-compensated --------------------------------------------
@cache
def _heat_pump(seed: int) -> dict:
    spec = syn.heat_pump_room(seed=seed)
    run = syn.generate(spec, DAYS, sample_minutes=5)
    m = _fit(run.samples)
    now = _rest_now(m)
    errs = {}
    for out in (-5.0, 10.0):
        rel = []
        for start in (16.0, 17.0, 18.0):
            est = m.preheat(now, start, 21.0, out)
            truth = syn.true_heatup_minutes(spec, start, 21.0, out)
            rel.append(math.inf if est.minutes is None else abs(est.minutes - truth) / truth)
        errs[out] = float(np.mean(rel))
    return {"params": m.zone_params(), "errs": errs}


@pytest.mark.parametrize("sel", seed_sets("heat_pump_a1"))
def test_heat_pump_selects_the_a1_term_in_all_seeds_but_one(sel):
    picked = [s for s in sel if "cold_gain" in _heat_pump(s)["params"].terms]
    _report("heat_pump", sel, a1_selected=picked)
    assert len(picked) >= len(sel) - 1  # ≥ 4 of 5


@pytest.mark.parametrize("seed", seeds("heat_pump_mae"))
@pytest.mark.parametrize("outdoor", [-5.0, 10.0])
def test_heat_pump_heat_up_mae_is_at_most_15_percent(seed, outdoor):
    case = _heat_pump(seed)
    _report("heat_pump", seed, outdoor=outdoor, rel_mae=case["errs"][outdoor])
    assert case["errs"][outdoor] <= 0.15


# ----- row 5: TRV throttling, boiler cycling, boiler off for days -----------------------
TRV_ROOMS = ("trv_room", "trv_cycling_room", "trv_eco_comfort_room")


@pytest.mark.parametrize("seed", seeds("trv"))
@pytest.mark.parametrize("name", TRV_ROOMS)
def test_trv_rooms_learn_the_full_power_within_20_percent(name, seed):
    spec = getattr(syn, name)(seed=seed)
    p = _fit(syn.generate(spec, DAYS, sample_minutes=5).samples).zone_params()
    _report("trv", seed, room=name, a=p.a, a_true=spec.a, ratio=p.a / spec.a)
    assert p.reliable
    assert abs(p.a / spec.a - 1.0) <= 0.20


# ----- row 6: outdoor sensor in the sun -------------------------------------------------
@cache
def _sunny(seed: int, weather: bool) -> syn.SyntheticRun:
    spec = syn.radiator_room(**{**_outdoor_sunny(), "weather": weather, "seed": seed})
    return syn.generate(spec, DAYS, windows=False)


def _outdoor_sunny() -> dict:
    import test_outdoor

    return dict(test_outdoor.SUNNY)


@cache
def _sunny_b_o(seed: int, weather: bool) -> tuple[float, bool]:
    run = _sunny(seed, weather)
    m = ZoneModel(ModelConfig(outdoor_mode="auto"))
    m.set_site(*syn.SUN_SITE)
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    p = m.zone_params()
    return p.b_o, p.reliable


@pytest.mark.parametrize("seed", seeds("outdoor_sun"))
@pytest.mark.parametrize(("weather", "tol"), [(True, 0.20), (False, 0.30)])
def test_auto_outdoor_recovers_b_o_with_a_sensor_in_the_sun(seed, weather, tol):
    b_o, reliable = _sunny_b_o(seed, weather)
    _report("outdoor_sun", seed, weather=weather, b_o=b_o, ratio=b_o / 0.10)
    assert reliable
    assert abs(b_o / 0.10 - 1.0) <= tol


@pytest.mark.parametrize("seed", seeds("outdoor_sun_issue"))
def test_a_sensor_in_the_sun_raises_the_exposure_issue(seed):
    """The calibration the coordinator keeps live (its ``exposed`` flag raises the
    sun-exposure repair issue, ``repairs.sun_exposure_issue_id``)."""
    run = _sunny(seed, True)
    ts = np.array([s.ts.timestamp() for s in run.samples])
    elev = elevations_deg(ts, *syn.SUN_SITE)
    cal = OutdoorCalibration()
    for s, e in zip(run.samples[::5], elev[::5], strict=True):
        cal.update(s.ts.timestamp(), s.outdoor_c, s.weather_c, float(e))
    _report("outdoor_sun", seed, exposed=cal.exposed, excess=cal.sun_excess_k)
    assert cal.exposed is True


# ----- row 7: neighbours, together / alone ---------------------------------------------
TRAIN = 30


@pytest.mark.parametrize("seed", seeds("neighbours_together"))
def test_neighbours_together_within_15_percent_and_frozen_worse(seed):
    case = house._preheat_case(seed, DAYS, TRAIN)
    tog = house._score(case["together"], case["t_true"])
    frozen = house._score(case["frozen"], case["t_true"])
    _report("neighbours", seed, together=tog["mae"], frozen=frozen["mae"], n=tog["n"])
    assert tog["n"] >= 20 and tog["failures"] == 0
    assert tog["mae"] <= 0.15
    assert frozen["mae"] > tog["mae"]


@pytest.mark.parametrize("seed", seeds("neighbours_alone"))
def test_neighbours_alone_within_15_percent_and_frozen_worse(seed):
    case = house._preheat_case(seed, DAYS, TRAIN)
    alone = house._score(case["alone_pub"], case["a_true"])
    frozen = house._score(case["frozen"], case["a_true"])
    _report(
        "neighbours",
        seed,
        alone=alone["mae"],
        signed=alone["signed"],
        frozen=frozen["mae"],
        failures=alone["failures"],
    )
    assert alone["n"] >= 20 and alone["failures"] == 0
    assert alone["mae"] <= 0.15
    assert frozen["mae"] > alone["mae"]


# ----- row 8: unheated room -------------------------------------------------------------
@pytest.mark.parametrize("seed", seeds("unheated"))
def test_unheated_room_12_h_arrival_temperature_rmse_is_at_most_0_4_k(seed):
    """Room C of the house (no source). "No pre-heat entities" is the coordinator's
    (tests/integration/test_zone_wiring.py ``test_unheated_zone_publishes_the_coast_only``);
    here the 12-h coast of the model fitted on its own data."""
    h = house._house(seed, days=DAYS)

    def factory() -> ZoneModel:
        m = ZoneModel(ModelConfig())
        m.set_house_signal(h.heat_signal([0, 1]))
        return m

    r = evaluate_open_loop(factory, h.rooms[2], 12)
    _report("unheated", seed, n=r["n"], rmse=r["rmse"], persistence=r["persistence_rmse"])
    assert r["n"] >= 100
    assert r["rmse"] <= 0.4


# ----- row 9: solar gains ---------------------------------------------------------------
SOLAR_FIT = DAYS - solar.TEST_DAYS


@cache
def _solar(seed: int, gain: float = 1.5) -> dict:
    run = solar._run(seed, gain, DAYS)
    with_sun = solar._model(run, True, fit_days=SOLAR_FIT)
    without = solar._model(run, False, fit_days=SOLAR_FIT)
    ring = solar._test_ring(run, SOLAR_FIT)
    p = with_sun.zone_params()
    out = {"params": p, "r0": solar._daytime_rmse(without, ring)}
    out["r1"] = solar._daytime_rmse(with_sun, ring) if "solar" in p.terms else out["r0"]
    return out


@pytest.mark.parametrize("seed", seeds("solar"))
def test_solar_is_selected_and_improves_the_daytime_6_h_rmse_by_15_percent(seed):
    case = _solar(seed)
    p = case["params"]
    gain = 1.0 - case["r1"] / case["r0"]
    _report("solar", seed, terms=p.terms, rmse=case["r1"], without=case["r0"], gain=gain)
    assert "solar" in p.terms
    assert gain >= 0.15


# ----- row 10: open windows 2/week, unflagged ------------------------------------------
@cache
def _windows(seed: int) -> dict:
    run = win._windowed(seed, DAYS)
    m = win._fitted(seed, True, DAYS)
    ring = _ring(run.samples)
    hit, total = win._hits(ring, window_mask(ring, m.zone_params(), None), run)
    return {"hit": hit, "total": total, "b_o": m.zone_params().b_o, "b": run.spec.b}


@pytest.mark.parametrize("seed", seeds("windows_masked"))
def test_at_least_80_percent_of_the_openings_are_masked(seed):
    r = _windows(seed)
    _report("windows", seed, masked=r["hit"], openings=r["total"])
    assert r["total"] >= 10
    assert r["hit"] >= 0.8 * r["total"]


@pytest.mark.parametrize("seed", seeds("windows_b_o"))
def test_b_o_bias_with_unflagged_openings_is_at_most_10_percent(seed):
    r = _windows(seed)
    _report("windows", seed, b_o=r["b_o"], ratio=r["b_o"] / r["b"])
    assert abs(r["b_o"] / r["b"] - 1.0) <= 0.10


# ----- row 11: two-week absence, heating off -------------------------------------------
def _walk(m: ZoneModel, samples, t_from: datetime, t_to: datetime, refit_h: float | None) -> list:
    """Feed ``samples`` in ``[t_from, t_to]`` to ``m`` as a live zone gets them: the
    hourly roll-up and a refit every ``refit_h`` hours (``None``: no refit). Returns the
    statuses."""
    nxt = datetime.max.replace(tzinfo=UTC) if refit_h is None else t_from + timedelta(hours=refit_h)
    statuses = []
    for s in samples:
        if s.ts < t_from:
            continue
        if s.ts > t_to:
            break
        if s.ts >= nxt:
            m.roll_up()
            m.fit(nxt)
            statuses.append(str(m.status()))
            nxt += timedelta(hours=refit_h or 0.0)
        m.add_sample(s)
    return statuses


@cache
def _absence(seed: int) -> dict:
    spec = syn.absence_room(seed=seed)
    run = syn.generate(spec, DAYS, sample_minutes=5)
    lo, hi = (run.start + timedelta(days=d) for d in spec.absence_days)
    m = _fit([s for s in run.samples if s.ts < lo], now=lo)
    before = m.zone_params()
    _walk(m, run.samples, lo, hi, 6.0)
    after = m.zone_params()
    ring = _ring(run.samples)
    up = next(u for u in heatup_targets(ring) if ring.ts(u.k0) >= hi.timestamp() - 600)
    t = dt_of(ring.ts(up.k0))
    _walk(m, run.samples, hi, t, None)  # fed up to the recovery start, no refit
    est = m.preheat(t, ring.indoor[up.k0], up.target_c, ring_outdoor(m, ring)[up.k0])
    k_lo, k_hi = (int(d * 1440) for d in spec.absence_days)
    return {
        "before": before,
        "after": after,
        "start_c": ring.indoor[up.k0],
        "min_c": min(run.true_temp[k_lo:k_hi]),
        "actual": up.actual_min,
        "pred": est.minutes,
    }


@pytest.mark.parametrize("seed", seeds("absence_params"))
def test_parameters_after_the_absence_are_within_15_percent_of_before(seed):
    r = _absence(seed)
    b, a = r["before"], r["after"]
    _report("absence", seed, a_before=b.a, a_after=a.a, b_before=b.b_o, b_after=a.b_o)
    assert a is not None and a.reliable
    assert abs(a.a / b.a - 1.0) <= 0.15
    assert abs(a.b_o / b.b_o - 1.0) <= 0.15


@pytest.mark.parametrize("seed", seeds("absence_recovery"))
def test_recovery_heat_up_error_after_the_absence_is_at_most_25_percent(seed):
    r = _absence(seed)
    err = math.inf if r["pred"] is None else (r["pred"] - r["actual"]) / r["actual"]
    _report(
        "absence",
        seed,
        start_c=r["start_c"],
        min_c=r["min_c"],
        actual=r["actual"],
        pred=r["pred"],
        err=err,
    )
    assert abs(err) <= 0.25


# ----- row 12: long history -------------------------------------------------------------
LONG_DAYS = 400
LONG_START = datetime(2025, 11, 3, tzinfo=UTC)  # a Monday; summer in the middle
WINTER_DAYS = (8, 36)  # scored days of the first winter (the second: 364 days later)
FIT_BUDGET_S = 0.250 if os.environ.get("CI") else 0.100  # CI runners: ~2.5× slower


@cache
def _long_run(seed: int) -> syn.SyntheticRun:
    return syn.generate(syn.seasonal_room(seed=seed), LONG_DAYS, LONG_START, sample_minutes=5)


def _winter_errors(run: syn.SyntheticRun, first_day: int, last_day: int) -> dict:
    """Heat-ups of ``[first_day, last_day)`` predicted live by a model fitted on all
    earlier data and refitted every 4 days (the rolling protocol of ``evaluate_model``,
    one model walked forward)."""
    t0 = run.start + timedelta(days=first_day)
    t1 = run.start + timedelta(days=last_day)
    m = _fit([s for s in run.samples if s.ts < t0], now=t0)
    ring = _ring([s for s in run.samples if t0 - timedelta(days=1) <= s.ts < t1])
    ups = [u for u in heatup_targets(ring) if ring.ts(u.k0) >= t0.timestamp()]
    out = ring_outdoor(m, ring)
    pred, actual = [], []
    cursor, nxt = t0, t0 + timedelta(days=4)
    for u in ups:
        t = dt_of(ring.ts(u.k0))
        while nxt <= t:
            _walk(m, run.samples, cursor, nxt, None)
            m.roll_up()
            m.fit(nxt)
            cursor, nxt = nxt + timedelta(seconds=1), nxt + timedelta(days=4)
        _walk(m, run.samples, cursor, t, None)
        cursor = t + timedelta(seconds=1)
        est = m.preheat(t, ring.indoor[u.k0], u.target_c, out[u.k0])
        if est.minutes is not None:
            pred.append(est.minutes)
            actual.append(u.actual_min)
    err = np.abs(np.array(pred) - np.array(actual))
    return {"n": len(pred), "n_heatups": len(ups), "rel_mae": float(err.mean() / np.mean(actual))}


@cache
def _long(seed: int) -> dict:
    run = _long_run(seed)
    end = run.samples[-1].ts
    m = _fit(run.samples)
    for h in range(1, 3):  # the first refits after a load do extra work
        m.fit(end + timedelta(hours=h))
    times = []
    for h in range(3, 8):
        t = time.process_time()
        m.fit(end + timedelta(hours=h))
        times.append(time.process_time() - t)
    archive_bytes = len(json.dumps(m.archive.to_dict()))
    first = _winter_errors(run, *WINTER_DAYS)
    # 364 days later: the same weekdays (the same heating schedule) and, unlike 365 days
    # (whose window ended past the 400-day run), all of it inside the run
    second = _winter_errors(run, 364 + WINTER_DAYS[0], 364 + WINTER_DAYS[1])
    return {
        "archive_bytes": archive_bytes,
        "archive_rows": len(m.archive),
        "fit_s": float(np.median(times)),
        "first": first,
        "second": second,
    }


@pytest.mark.parametrize("seed", seeds("long_archive"))
def test_long_history_archive_is_at_most_1_mb(seed):
    r = _long(seed)
    _report("long", seed, archive_bytes=r["archive_bytes"], rows=r["archive_rows"])
    assert r["archive_bytes"] <= 1_000_000


@pytest.mark.parametrize("seed", seeds("long_fit_time"))
def test_long_history_hourly_fit_is_within_the_budget(seed):
    """Median CPU time of five ordinary hourly refits of the zone on 400 days (archive
    and ring): ≤ 100 ms on a developer machine, 250 ms on CI (shared runners ~2.5×
    slower, as in test_house's budget test)."""
    r = _long(seed)
    _report("long", seed, fit_ms=r["fit_s"] * 1000, budget_ms=FIT_BUDGET_S * 1000)
    assert r["fit_s"] <= FIT_BUDGET_S


@pytest.mark.parametrize("seed", seeds("long_winter"))
def test_winter_error_after_a_summer_is_not_worse_than_the_first_winter(seed):
    r = _long(seed)
    a, b = r["first"], r["second"]
    _report("long", seed, first=a["rel_mae"], second=b["rel_mae"], n1=a["n"], n2=b["n"])
    assert a["n"] >= 30 and b["n"] >= 30
    assert b["rel_mae"] <= a["rel_mae"]


# ----- row 13: cold start ---------------------------------------------------------------
@cache
def _cold_start(seed: int) -> dict:
    """The radiator room of row 1 from an empty model: a fresh fit on the first ``n``
    days for n = 1..14, its status, and while ``provisional`` every heat-up of the next
    day predicted live (pre-heat / truth)."""
    run = syn.generate(syn.envelope_radiator_room(seed=seed), 15)
    run = replace(run, samples=syn.report_on_change(run, threshold_k=0.1))
    ring = _ring(run.samples)
    ups = heatup_targets(ring)
    statuses, ratios = {}, []
    for day in range(1, 15):
        t = run.start + timedelta(days=day)
        m = _fit([s for s in run.samples if s.ts < t], now=t)
        st = m.status(t)
        statuses[day] = str(st)
        if st is not Status.PROVISIONAL:
            continue
        out = ring_outdoor(m, ring)
        cursor = t
        for u in ups:
            tu = dt_of(ring.ts(u.k0))
            if not t <= tu < t + timedelta(days=1):
                continue
            _walk(m, run.samples, cursor, tu, None)
            cursor = tu + timedelta(seconds=1)
            est = m.preheat(tu, ring.indoor[u.k0], u.target_c, out[u.k0])
            ratios.append(math.inf if est.minutes is None else est.minutes / u.actual_min)
    return {"statuses": statuses, "ratios": ratios}


@pytest.mark.parametrize("seed", seeds("cold_start_sequence"))
def test_cold_start_status_goes_learning_provisional_ready(seed):
    st = _cold_start(seed)["statuses"]
    _report("cold_start", seed, statuses=[st[d] for d in (1, 3, 7, 14)])
    order = [Status.LEARNING.value, Status.PROVISIONAL.value, Status.READY.value]
    seq = [st[d] for d in range(1, 15)]
    assert all(s in order for s in seq)
    ranks = [order.index(s) for s in seq]
    assert ranks == sorted(ranks)  # never back, never skipping provisional
    assert st[1] == Status.LEARNING.value
    assert Status.PROVISIONAL.value in seq
    assert st[14] == Status.READY.value


@pytest.mark.parametrize("seed", seeds("cold_start_short"))
def test_no_provisional_pre_heat_is_shorter_than_half_the_truth(seed):
    r = _cold_start(seed)["ratios"]
    _report("cold_start", seed, n=len(r), min_ratio=min(r) if r else math.nan)
    assert r
    assert min(r) >= 0.5
