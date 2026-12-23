"""Companion node of the rest of the house and the house scenarios (Task 6.2, spec §3.1
"Rest of the house", §3.3 house scenario, §4.2 row "neighbours").

The synthetic house (:func:`rtm_core.synthetic.generate_house`): three coupled rooms,
one unheated. Zone A (room 0) is the zone under test: an inner room coupled strongly
to the others, so the rest of the house matters for its heat-ups. Room B (1) is a
heated sibling with its own schedule; room C (2) is unheated. A's neighbour sensor is
the mean of B and C; its house signal ``q_h`` is the emitter state of its heated
sibling B.

Truth: the generator continued from the true state of the house at the origin
(:meth:`HouseRun.continue_from`): pre-heat ``together`` = A and B at full heat,
``alone`` = A only, coasting = nobody heats.
"""

from __future__ import annotations

import json
import math
import time
from datetime import timedelta
from functools import cache

import numpy as np
import pytest

from rtm_core import ForecastPoint, ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.estimate import fit_house, validate_house
from rtm_core.features import HouseData, house_windows
from rtm_core.model import HOUSE_HORIZONS_H
from rtm_core.types import HouseParams

DAYS = 42
TRAIN_DAYS = 30
TARGET_C = 20.5
# A's conductances to B and C differ (0.135 vs 0.115 1/h): the exchange is not
# k_n·(T − mean) as the zone model assumes. The `alone` error grows with that difference
# (equal: ~6 %, 0.14/0.11: ~14 %, 0.15/0.10: ~21 %; Task 6.2 report)
COUPLING = [[0.0, 0.135, 0.115], [0.135, 0.0, 0.06], [0.115, 0.06, 0.0]]
REL_MAE_MAX = 0.15  # spec §4.2 "neighbours": together / alone errors each ≤ 15 %


def _specs() -> list[syn.RoomSpec]:
    a = syn.RoomSpec(
        name="inner",
        a=3.0,
        b=0.06,
        c=0.1,
        dead_time_minutes=15.0,
        emitter_tau_minutes=20.0,
        eco_c=16.0,
        comfort_c=21.0,
        seed=31,
    )
    b = syn.RoomSpec(
        name="sibling",
        a=3.0,
        b=0.08,
        c=0.1,
        dead_time_minutes=10.0,
        emitter_tau_minutes=30.0,
        eco_c=16.0,
        comfort_c=21.0,
        weekday_comfort=((6.0, 9.0), (17.5, 23.0)),
        weekend_comfort=((8.5, 22.5),),
        seed=32,
    )
    c = syn.RoomSpec(
        name="unheated",
        a=0.0,
        b=0.10,
        c=0.2,
        dead_time_minutes=0.0,
        forced_effort=0.0,
        seed=33,
    )
    return [a, b, c]


@cache
def _house(seed: int) -> syn.HouseRun:
    return syn.generate_house(_specs(), COUPLING, DAYS, seed)


def _minute_ts(h: syn.HouseRun, m: int):
    return h.start + timedelta(minutes=int(m))


def _upto(samples, ts):
    return [s for s in samples if s.ts <= ts]


@cache
def _trained_state(seed: int) -> dict:
    h = _house(seed)
    end = _minute_ts(h, TRAIN_DAYS * 1440)
    m = ZoneModel(ModelConfig())
    m.load_history(_upto(h.rooms[0].samples, end), replace=True)
    m.set_house_signal(h.heat_signal([1]))
    m.fit(end)
    return m.to_dict()


def _trained(seed: int) -> ZoneModel:
    return ZoneModel.from_dict(_trained_state(seed), ModelConfig())


def _forecast(h: syn.HouseRun, m: int) -> list[ForecastPoint]:
    return [
        ForecastPoint(
            _minute_ts(h, m + 60 * k), float(h.outdoor[min(m + 60 * k, len(h.outdoor) - 1)])
        )
        for k in range(49)
    ]


def _true_minutes(traj: np.ndarray, target: float) -> float | None:
    hit = np.flatnonzero(traj >= target)
    if not len(hit):
        return None
    k = int(hit[0])
    if k == 0:
        return 0.0
    return k - 1 + (target - traj[k - 1]) / (traj[k] - traj[k - 1])


def _walk(model: ZoneModel, samples, upto_ts, pos: int) -> int:
    """Feed the samples after ``pos`` up to ``upto_ts`` (no refit); new position."""
    while pos < len(samples) and samples[pos].ts <= upto_ts:
        model.add_sample(samples[pos])
        pos += 1
    return pos


def _rel_mae(pred: list[float], true: list[float]) -> float:
    return float(np.mean(np.abs(np.array(pred) - np.array(true))) / np.mean(true))


@cache
def _preheat_case(seed: int) -> dict:
    """Pre-heat from 03:00 (A at its eco setpoint) to 20.5 °C on every evaluation day:
    model minutes (full power) under together / alone / frozen against both truths."""
    h = _house(seed)
    m = _trained(seed)
    samples = h.rooms[0].samples
    pos = sum(1 for s in samples if s.ts <= _minute_ts(h, TRAIN_DAYS * 1440))
    rows: dict[str, list[float]] = {
        k: [] for k in ("together", "alone", "frozen", "t_true", "a_true")
    }
    for day in range(TRAIN_DAYS, DAYS - 1):
        origin = day * 1440 + 3 * 60
        now = _minute_ts(h, origin)
        pos = _walk(m, samples, now, pos)
        start_c = float(h.temps[origin, 0])
        t_true = _true_minutes(h.continue_from(origin, (1.0, 1.0, 0.0), 1440)[:, 0], TARGET_C)
        a_true = _true_minutes(h.continue_from(origin, (1.0, 0.0, 0.0), 1440)[:, 0], TARGET_C)
        fc = _forecast(h, origin)
        pred = {
            s: m.preheat(now, start_c, TARGET_C, float(h.outdoor[origin]), fc, scenario=s)
            for s in ("together", "alone", "frozen")
        }
        if (
            t_true is None
            or a_true is None
            or any(p.minutes_full_power is None for p in pred.values())
        ):
            continue
        for s, p in pred.items():
            rows[s].append(p.minutes_full_power)
        rows["t_true"].append(t_true)
        rows["a_true"].append(a_true)
    return {"model": m, **rows}


def _coast_rmse(seed: int) -> dict[str, float]:
    """24-h coasting RMSE of zone A (nobody heats) from every 6 h of the evaluation
    days: with the fitted node forced on at every horizon (``"companion"``), as
    published (``"published"``: frozen where not validated) and frozen (``"frozen"``)."""
    h = _house(seed)
    m = _trained(seed)
    hp = m.house
    assert hp is not None
    arms = {"companion": hp._replace(horizons_ok=HOUSE_HORIZONS_H), "published": hp, "frozen": None}
    samples = h.rooms[0].samples
    pos = sum(1 for s in samples if s.ts <= _minute_ts(h, TRAIN_DAYS * 1440))
    errs: dict[str, list[float]] = {k: [] for k in arms}
    for origin in range(TRAIN_DAYS * 1440, (DAYS - 1) * 1440, 360):
        now = _minute_ts(h, origin)
        pos = _walk(m, samples, now, pos)
        true = h.continue_from(origin, (0.0, 0.0, 0.0), 1440)[1440, 0]
        for k, house in arms.items():
            m.house = house
            pred = m.coast(
                now, float(h.temps[origin, 0]), 1440, float(h.outdoor[origin]), _forecast(h, origin)
            )
            assert pred is not None
            errs[k].append(pred - true)
    return {k: float(math.sqrt(np.mean(np.square(e)))) for k, e in errs.items()} | {
        "n": len(errs["frozen"])
    }


# ----- the generator ------------------------------------------------------------------
def test_house_generator_couples_the_rooms_and_reports_the_neighbour_mean():
    h = _house(1)
    assert h.temps.shape == (DAYS * 1440, 3)
    assert not h.u[:, 2].any()  # the unheated room never heats
    s = h.rooms[0].samples[100]
    others = [h.rooms[j].samples[100].indoor_c for j in (1, 2)]
    assert s.neighbor_c == pytest.approx(np.mean(others), abs=0.011)
    # continuing the run with the recorded signals reproduces it (exact physics)
    m = 20 * 1440 + 3 * 60
    recorded = h.u[m]
    if (h.u[m : m + 120] == recorded).all():
        np.testing.assert_allclose(
            h.continue_from(m, tuple(recorded), 120), h.temps[m : m + 121], atol=1e-9
        )
    # heating the sibling warms the zone
    alone = h.continue_from(m, (1.0, 0.0, 0.0), 360)[:, 0]
    together = h.continue_from(m, (1.0, 1.0, 0.0), 360)[:, 0]
    assert together[-1] > alone[-1] + 0.3


def test_house_signal_is_the_hourly_emitter_state_of_the_siblings():
    h = _house(1)
    sig = h.heat_signal([1])
    assert sig.shape == (DAYS * 24, 2)
    assert sig[1, 0] - sig[0, 0] == 3600.0
    assert sig[5, 1] == pytest.approx(h.emitter[300:360, 1].mean())


# ----- the companion fit ---------------------------------------------------------------
def _two_node(a_h=1.2, b_h=0.05, k_z=0.08, c_h=0.15, hours=40 * 24, seed=3) -> HouseData:
    """Hourly means of an exact 5-minute simulation of a room and a rest of the house
    that obeys the companion equation."""
    rng = np.random.default_rng(seed)
    n = hours * 12
    t_min = np.arange(n) * 5.0
    out = (
        5.0
        + 4.0 * np.sin(2 * np.pi * t_min / 1440.0)
        + np.repeat(rng.normal(0, 2, hours // 48 + 1), 576)[:n]
    )
    sched = (rng.random(hours) < 0.35).repeat(12).astype(float)
    q_h = np.convolve(sched, np.ones(6) / 6, mode="full")[:n]
    q = np.roll(q_h, 24)
    T, nb = 17.0, 16.0
    Ts, nbs = np.empty(n), np.empty(n)
    dt = 5.0 / 60.0
    for k in range(n):
        dT = 2.0 * q[k] - 0.06 * (T - out[k]) - 0.1 * (T - nb) + 0.05
        dN = a_h * q_h[k] - b_h * (nb - out[k]) - k_z * (nb - T) + c_h
        T, nb = T + dT * dt, nb + dN * dt
        Ts[k], nbs[k] = T, nb

    def hourly(x):
        return x.reshape(hours, 12).mean(axis=1)

    ts = 1_700_000_000.0 - (1_700_000_000 % 3600) + np.arange(hours) * 3600.0
    return HouseData(
        ts=ts,
        t=hourly(Ts),
        nb=hourly(nbs),
        out=hourly(out),
        q=hourly(q),
        q_h=hourly(q_h),
        sun=np.zeros(hours),
        w=np.ones(hours),
    )


def test_fit_house_recovers_a_companion_truth_on_six_hour_windows():
    data = _two_node()
    win = house_windows(data)
    assert np.all(win.hours == 6.0)
    hp = fit_house(win)
    assert isinstance(hp, HouseParams)
    assert hp.enabled is False and hp.horizons_ok == ()  # validation decides
    assert hp.a_h == pytest.approx(1.2, rel=0.15)
    assert hp.b_h == pytest.approx(0.05, rel=0.25)
    assert hp.k_z == pytest.approx(0.08, rel=0.25)
    assert hp.c_h == pytest.approx(0.15, abs=0.08)


def test_fit_house_without_a_house_signal_has_no_heat_term():
    data = _two_node()._replace(q_h=np.zeros(40 * 24))
    hp = fit_house(house_windows(data))
    assert hp.a_h == 0.0
    assert hp.b_h >= 0.0 and hp.k_z >= 0.0 and abs(hp.c_h) <= 0.5


def test_fit_house_with_too_few_windows_is_a_disabled_zero_node():
    win = house_windows(_two_node(hours=48))  # 48 hours: 43 six-hour windows
    assert 0 < len(win.y) < 48
    assert fit_house(win) == HouseParams(0.0, 0.0, 0.0, 0.0, False, ())


# ----- the 3-room house: scenarios -----------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2])
def test_the_companion_is_switched_on_where_it_beats_frozen_neighbours(seed):
    m = _trained(seed)
    p = m.zone_params()
    assert p is not None and p.reliable and "neighbor" in p.terms
    hp = m.house
    assert hp is not None and hp.enabled is True, m.last_fit_summary().get("house")
    print(f"\nseed {seed}: {hp}  {m.last_fit_summary()['house']}")
    assert set(hp.horizons_ok) <= set(HOUSE_HORIZONS_H)
    # the phase 6 gate: at least as good as frozen at 12 h and 24 h where switched on
    scores = m.last_fit_summary()["house"]["rmse"]
    for hz in hp.horizons_ok:
        assert scores[str(hz)]["companion"] <= scores[str(hz)]["frozen"]


@pytest.mark.parametrize("seed", [1, 2])
def test_preheat_together_and_alone_are_within_fifteen_percent(seed):
    case = _preheat_case(seed)
    n = len(case["t_true"])
    assert n >= 8, n
    together = _rel_mae(case["together"], case["t_true"])
    alone = _rel_mae(case["alone"], case["a_true"])
    frozen = _rel_mae(case["frozen"], case["t_true"])
    print(
        f"\nseed {seed}, n {n}: together {together:.3f}, alone {alone:.3f}, "
        f"frozen vs together truth {frozen:.3f}; true together {np.mean(case['t_true']):.0f} "
        f"min, alone {np.mean(case['a_true']):.0f} min"
    )
    assert together <= REL_MAE_MAX
    assert alone <= REL_MAE_MAX
    # the frozen-neighbour baseline is shown worse in the together truth
    assert frozen > together


@pytest.mark.parametrize("seed", [1, 2])
def test_coasting_24h_rmse_with_the_companion_is_not_worse_than_frozen(seed):
    assert _trained(seed).house is not None and _trained(seed).house.enabled
    r = _coast_rmse(seed)
    print(
        f"\nseed {seed}, n {r['n']}: 24 h coast RMSE companion {r['companion']:.3f} K, "
        f"frozen {r['frozen']:.3f} K, published {r['published']:.3f} K"
    )
    assert r["companion"] <= r["frozen"]
    assert r["published"] <= r["frozen"] + 1e-9


# ----- a neighbour the companion cannot predict ---------------------------------------
@cache
def _random_walk_state() -> dict:
    """Zone A coupled to a neighbour whose temperature is a random walk (it exchanges
    heat with the room, so ``k_n`` is real, but nothing in the data predicts it)."""
    rng = np.random.default_rng(7)
    hours = DAYS * 24 + 2
    steps = rng.normal(0.0, 0.15, hours)
    walk = np.empty(hours)
    x = 0.0
    for i, s in enumerate(steps):
        x = x * math.exp(-1.0 / 240.0) + s  # 10-day reversion
        walk[i] = 18.0 + x
    knots = np.arange(hours) * 60.0

    def nb(m: float) -> float:
        return float(np.interp(m, knots, walk))

    specs = [
        _specs()[0],
        syn.RoomSpec(name="walk", a=0.0, b=0.1, c=0.0, dead_time_minutes=0.0, forced_effort=0.0),
    ]
    h = syn.generate_house(specs, [[0.0, 0.25], [0.25, 0.0]], DAYS, 5, exogenous={1: nb})
    end = _minute_ts(h, TRAIN_DAYS * 1440)
    m = ZoneModel(ModelConfig())
    m.load_history(_upto(h.rooms[0].samples, end), replace=True)
    m.set_house_signal(None)  # no heated sibling
    m.fit(end)
    return m.to_dict()


def test_a_companion_that_cannot_beat_frozen_neighbours_stays_off():
    m = ZoneModel.from_dict(_random_walk_state(), ModelConfig())
    p = m.zone_params()
    assert p is not None and p.reliable and "neighbor" in p.terms  # the node was tried
    hp = m.house
    print(f"\nrandom walk: {hp}  {m.last_fit_summary().get('house')}")
    assert hp is not None
    assert hp.enabled is False
    assert hp.horizons_ok == ()


def test_a_disabled_companion_gives_byte_identical_frozen_results():
    m = ZoneModel.from_dict(_random_walk_state(), ModelConfig())
    ref = ZoneModel.from_dict(_random_walk_state(), ModelConfig())
    ref.house = None
    assert m.house is not None and not m.house.enabled
    now = syn.DEFAULT_START + timedelta(days=TRAIN_DAYS)
    for scen in ("auto", "together", "alone", "frozen"):
        a = m.preheat(now, 16.0, 20.5, 4.0, (), None, 0.8, scenario=scen)
        b = ref.preheat(now, 16.0, 20.5, 4.0, (), None, 0.8, scenario="frozen")
        assert repr(a) == repr(b), scen
        la = m.latest_start(now, 16.0, 20.5, now + timedelta(hours=9), 4.0, scenario=scen)
        lb = ref.latest_start(now, 16.0, 20.5, now + timedelta(hours=9), 4.0, scenario="frozen")
        assert la == lb, scen
    for minutes in (180, 720, 1440):
        assert m.coast(now, 20.0, minutes, 4.0) == ref.coast(now, 20.0, minutes, 4.0)


# ----- the simulated horizon decides --------------------------------------------------
def test_preheat_uses_the_companion_only_within_its_validated_horizon():
    """Ledger (Phase 4 re-review, routed): the scenario is validated over the horizon
    the simulation actually covers. A heat-up longer than the validated horizons is
    simulated with frozen neighbours."""
    m = _trained(1)
    assert m.house is not None
    now = syn.DEFAULT_START + timedelta(days=TRAIN_DAYS, hours=3)
    m.house = m.house._replace(enabled=True, horizons_ok=HOUSE_HORIZONS_H)
    # the neighbours are warm now (≈ 17 °C): frozen ≈ together, `alone` (they cool) differs
    on = m.preheat(now, 16.0, 20.5, 4.0, scenario="alone").minutes_full_power
    frozen = m.preheat(now, 16.0, 20.5, 4.0, scenario="frozen").minutes_full_power
    assert on is not None and frozen is not None and on > frozen + 5.0
    assert on > 180.0  # the heat-up is longer than 3 h
    m.house = m.house._replace(horizons_ok=(3,))
    short = m.preheat(now, 16.0, 20.5, 4.0, scenario="alone")
    assert short.minutes_full_power == frozen
    assert short.minutes_alone == frozen


def test_an_explicit_frozen_scenario_is_honoured():
    m = _trained(1)
    assert m.house is not None and m.house.enabled
    now = syn.DEFAULT_START + timedelta(days=TRAIN_DAYS, hours=3)
    est = m.preheat(now, 16.0, 20.5, 4.0, scenario="frozen")
    assert est.scenario == "frozen"
    ref = _trained(1)
    ref.house = None
    assert est.minutes_full_power == ref.preheat(now, 16.0, 20.5, 4.0).minutes_full_power


# ----- persistence ---------------------------------------------------------------------
def test_the_companion_node_is_persisted_as_new_model_keys():
    state = _trained_state(1)
    json.dumps(state)  # the store writes it as JSON (the fit summary's scores included)
    assert state["version"] == 5  # a new optional key, not a new state version
    hd = state["house"]
    assert set(hd) >= {"a_h", "b_h", "k_z", "c_h", "enabled", "horizons_ok"}
    m = ZoneModel.from_dict(state, ModelConfig())
    assert m.house is not None
    assert m.house == HouseParams(
        hd["a_h"], hd["b_h"], hd["k_z"], hd["c_h"], hd["enabled"], tuple(hd["horizons_ok"])
    )
    old = {k: v for k, v in state.items() if k != "house"}
    assert ZoneModel.from_dict(old, ModelConfig()).house is None
    bad = {**state, "house": {"a_h": "x"}}
    assert ZoneModel.from_dict(bad, ModelConfig()).house is None


def test_the_house_signal_is_the_only_coupling_point():
    m = ZoneModel(ModelConfig())
    m.set_house_signal(None)
    m.set_house_signal(np.array([[3600.0, 0.5], [7200.0, 0.0]]))
    with pytest.raises(ValueError):
        m.set_house_signal(np.array([0.5, 0.0]))  # not (ts, q) rows
    assert "house_signal" not in m.to_dict()  # set again by the caller before each fit


# ----- budget --------------------------------------------------------------------------
def _cpu(f, n=3):
    best = math.inf
    for _ in range(n):
        t0 = time.process_time()
        f()
        best = min(best, time.process_time() - t0)
    return best


def test_companion_fit_and_validation_on_730_days_is_within_the_fit_budget():
    base = _two_node(hours=42 * 24)
    reps = 730 // 42 + 1
    n = 730 * 24

    def tile(x, step=0.0):
        return np.concatenate([x + i * step for i in range(reps)])[:n]

    data = HouseData(
        ts=base.ts[0] + np.arange(n) * 3600.0,
        t=tile(base.t),
        nb=tile(base.nb),
        out=tile(base.out),
        q=tile(base.q),
        q_h=tile(base.q_h),
        sun=np.zeros(n),
        w=np.ones(n),
    )
    p = _trained(1).zone_params()

    def run():
        win = house_windows(data)
        validate_house(p, data, win, fit_house(win))

    t = _cpu(run)
    print(f"\ncompanion fit + blocked-CV validation, 730 days: {t * 1000:.1f} ms CPU")
    assert t < 0.100
