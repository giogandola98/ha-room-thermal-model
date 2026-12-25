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

import dataclasses
import json
import math
import os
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
# A's conductances to B and C differ (0.15 vs 0.10 1/h): the exchange is not
# k_n·(T − mean) as the zone model assumes (the truth is richer than the model)
COUPLING = [[0.0, 0.15, 0.10], [0.15, 0.0, 0.06], [0.10, 0.06, 0.0]]
SEEDS = [1, 2, 3]
REL_MAE_MAX = 0.15  # spec §4.2 "neighbours": together / alone errors each ≤ 15 %
TRUTH_MIN = 2880  # the truth is followed as far as the model simulates (48 h)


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
def _house(seed: int, coupling=None, duty: float = 1.0, days: int = DAYS) -> syn.HouseRun:
    """The 3-room house over ``days``; ``coupling`` (tuple rows) replaces ``COUPLING``,
    ``duty`` is the sibling's part load when its thermostat calls for heat."""
    specs = _specs()
    specs[1] = dataclasses.replace(specs[1], burner_duty=duty)
    k = COUPLING if coupling is None else [list(r) for r in coupling]
    return syn.generate_house(specs, k, days, seed)


def _minute_ts(h: syn.HouseRun, m: int):
    return h.start + timedelta(minutes=int(m))


def _upto(samples, ts):
    return [s for s in samples if s.ts <= ts]


@cache
def _trained_state(
    seed: int, coupling=None, duty: float = 1.0, days: int = DAYS, train: int = TRAIN_DAYS
) -> dict:
    h = _house(seed, coupling, duty, days)
    end = _minute_ts(h, train * 1440)
    m = ZoneModel(ModelConfig())
    m.load_history(_upto(h.rooms[0].samples, end), replace=True)
    m.set_house_signal(h.heat_signal([1]))
    m.fit(end)
    return m.to_dict()


def _trained(
    seed: int, coupling=None, duty: float = 1.0, days: int = DAYS, train: int = TRAIN_DAYS
) -> ZoneModel:
    return ZoneModel.from_dict(_trained_state(seed, coupling, duty, days, train), ModelConfig())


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
def _preheat_case(seed: int, days: int = DAYS, train: int = TRAIN_DAYS) -> dict:
    """Pre-heat from 03:00 (A at its eco setpoint) to 20.5 °C on every evaluation day
    (none dropped: a missing prediction is a failure), against both truths. Per row:
    ``together`` = the scenario's own minutes (``minutes_together``), ``together_pub`` =
    the published minutes under ``together``, ``alone_pub`` = published under ``alone``
    (bias-corrected), ``alone_raw`` = the same without the correction, ``frozen``; NaN =
    no prediction."""
    h = _house(seed, days=days)
    m = _trained(seed, days=days, train=train)
    m.set_house_signal(h.heat_signal([1]))  # not persisted: the caller sets it again
    samples = h.rooms[0].samples
    pos = sum(1 for s in samples if s.ts <= _minute_ts(h, train * 1440))
    keys = ("together", "together_pub", "alone_pub", "alone_raw", "frozen", "t_true", "a_true")
    rows: dict[str, list[float]] = {k: [] for k in keys}
    hp = m.house
    assert hp is not None
    for day in range(train, days - 1):
        origin = day * 1440 + 3 * 60
        now = _minute_ts(h, origin)
        pos = _walk(m, samples, now, pos)
        start_c = float(h.temps[origin, 0])
        tr = h.continue_from(origin, (1.0, 1.0, 0.0), TRUTH_MIN)[:, 0]
        ar = h.continue_from(origin, (1.0, 0.0, 0.0), TRUTH_MIN)[:, 0]
        fc = _forecast(h, origin)
        out = float(h.outdoor[origin])

        def pre(s: str, now=now, start_c=start_c, out=out, fc=fc):
            return m.preheat(now, start_c, TARGET_C, out, fc, scenario=s)

        tog, alone, frozen = pre("together"), pre("alone"), pre("frozen")
        m.house = hp._replace(alone_rate=())
        alone_raw = pre("alone")
        m.house = hp
        vals = (
            tog.minutes_together,
            tog.minutes_full_power,
            alone.minutes_full_power,
            alone_raw.minutes_full_power,
            frozen.minutes_full_power,
            _true_minutes(tr, TARGET_C),
            _true_minutes(ar, TARGET_C),
        )
        for k, v in zip(keys, vals, strict=True):
            rows[k].append(math.nan if v is None else float(v))
    return {"model": m, **{k: np.array(v) for k, v in rows.items()}}


def _score(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Relative MAE and signed error over the rows whose truth reaches the target; a row
    without a prediction there is a failure (counted, never dropped)."""
    reach = np.isfinite(true)
    fail = int((reach & ~np.isfinite(pred)).sum())
    ok = reach & np.isfinite(pred)
    mean_true = float(true[reach].mean())
    return {
        "n": int(reach.sum()),
        "failures": fail,
        "mae": float(np.abs(pred[ok] - true[ok]).mean() / mean_true) if ok.any() else math.inf,
        "signed": float((pred[ok] - true[ok]).mean() / mean_true) if ok.any() else math.nan,
    }


def _coast_rmse(seed: int, node: HouseParams | None = None) -> dict[str, float]:
    """24-h coasting RMSE of zone A (nobody heats) from every 6 h of the evaluation
    days: with the fitted node forced on at every horizon (``"companion"``), as
    published (``"published"``: frozen where not validated) and frozen (``"frozen"``:
    no node at all, the Phase 5 simulation). ``node`` replaces the fitted node."""
    h = _house(seed)
    m = _trained(seed)
    hp = m.house if node is None else node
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
            pred = m.coast(  # the zone model's branch: the node only acts there
                now,
                float(h.temps[origin, 0]),
                1440,
                float(h.outdoor[origin]),
                _forecast(h, origin),
                branch="model",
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
@pytest.mark.parametrize("seed", SEEDS)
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


@pytest.mark.parametrize("seed", SEEDS)
def test_preheat_together_is_within_fifteen_percent_and_beats_frozen(seed):
    case = _preheat_case(seed)
    tog = _score(case["together"], case["t_true"])
    frozen = _score(case["frozen"], case["t_true"])
    print(f"\nseed {seed}: together {tog}, frozen vs together truth {frozen}")
    assert tog["n"] >= 8 and tog["failures"] == 0
    assert tog["mae"] <= REL_MAE_MAX
    # the frozen-neighbour baseline is shown worse in the together truth
    assert frozen["mae"] > tog["mae"]
    # the published `together` is the scenario's own minutes (no frozen floor: review
    # round 2), within 15 % of its truth like them
    pub = case["together_pub"]
    assert np.allclose(pub, case["together"], equal_nan=True)
    assert _score(pub, case["t_true"])["mae"] <= REL_MAE_MAX


@pytest.mark.parametrize("seed", SEEDS)
def test_preheat_alone_is_reported_and_its_published_value_is_bias_corrected(seed):
    """Task 6.2 review I1 ruling: the `alone` row is reported, not gating (with unequal
    conductances the fitted zone + node heat too fast when the siblings stay off: raw
    ~21 % short on seeds 1-3, see the report), and the published `alone` minutes carry
    the held-out time ratio of `alone`-like runs (``HouseParams.alone_rate``), which only
    lengthens them (~15-17 % short on seeds 1-3: the data hold few such runs)."""
    case = _preheat_case(seed)
    raw = _score(case["alone_raw"], case["a_true"])
    pub = _score(case["alone_pub"], case["a_true"])
    print(f"\nseed {seed}: alone raw {raw}, alone published (bias-corrected) {pub}")
    assert raw["n"] >= 8
    a, b = case["alone_pub"], case["alone_raw"]
    ok = np.isfinite(a) & np.isfinite(b)
    assert np.all(a[ok] >= b[ok] - 1e-9)  # the correction only lengthens
    assert pub["signed"] >= raw["signed"] - 1e-9
    assert pub["mae"] < raw["mae"]  # the held-out rate moves it towards the truth
    assert pub["failures"] <= raw["failures"]


def _together_vs_duty(duty: float, signal: bool = True, state=None) -> dict[str, np.ndarray]:
    """Published `together` minutes of a house whose sibling heats at ``duty`` part load,
    against the truth with the sibling at that load from the pre-heat start. ``signal``:
    the house signal is set again after loading (else: a restart, only the persisted
    node); ``state`` replaces the trained state."""
    h = _house(1, None, duty)
    st = _trained_state(1, None, duty) if state is None else state
    m = ZoneModel.from_dict(st, ModelConfig())
    if signal:
        m.set_house_signal(h.heat_signal([1]))  # not persisted: the caller sets it again
    samples = h.rooms[0].samples
    pos = sum(1 for s in samples if s.ts <= _minute_ts(h, TRAIN_DAYS * 1440))
    pred, true, p80 = [], [], []
    for day in range(TRAIN_DAYS, DAYS - 1):
        o = day * 1440 + 180
        now = _minute_ts(h, o)
        pos = _walk(m, samples, now, pos)
        e = m.preheat(
            now,
            float(h.temps[o, 0]),
            TARGET_C,
            float(h.outdoor[o]),
            _forecast(h, o),
            scenario="together",
        )
        v = _true_minutes(h.continue_from(o, (1.0, duty, 0.0), TRUTH_MIN)[:, 0], TARGET_C)
        pred.append(math.nan if e.minutes_full_power is None else e.minutes_full_power)
        p80.append(math.nan if e.minutes_p80 is None else e.minutes_p80)
        true.append(math.nan if v is None else v)
    return {"pred": np.array(pred), "true": np.array(true), "p80": np.array(p80)}


@pytest.mark.parametrize("duty", [1.0, 0.7, 0.5, 0.3])
def test_together_uses_the_siblings_recent_duty(duty):
    """Review round 2: `together` simulates the siblings at this zone's heat times their
    recent duty while heating (from the house signal). Siblings that heat at part load:
    the published minutes are within 10 % of the truth and never more than 10 % short;
    the cautious quantile is never below them."""
    r = _together_vs_duty(duty)
    pred, true = r["pred"], r["true"]
    assert np.isfinite(true).sum() >= 8
    assert np.all(np.isfinite(pred[np.isfinite(true)]))  # no failure
    ok = np.isfinite(true)
    rel = (pred[ok] - true[ok]) / true[ok]
    print(
        f"\nduty {duty}: true {true[ok].mean():.0f} pred {pred[ok].mean():.0f} "
        f"signed {np.mean(rel):+.3f} worst {rel.min():+.3f}"
    )
    assert abs(float(np.mean(rel))) <= 0.10
    assert rel.min() >= -0.10
    assert np.all(r["p80"][ok] >= pred[ok] - 1e-9)


@pytest.mark.parametrize("duty", [0.5, 0.3])
def test_after_a_restart_together_uses_the_persisted_duty(duty):
    """Review round 3: the duty is fitted with the node and persisted; after a restart
    (no signal set) `together` is as good as with the signal set."""
    st = _trained_state(1, None, duty)
    assert st["house"]["duty"] is not None and 0.0 < st["house"]["duty"] <= 1.0
    live = _together_vs_duty(duty, signal=True)
    cold = _together_vs_duty(duty, signal=False)
    ok = np.isfinite(cold["true"])
    rel = (cold["pred"][ok] - cold["true"][ok]) / cold["true"][ok]
    print(f"\nrestart, duty {duty}: signed {np.mean(rel):+.3f} worst {rel.min():+.3f}")
    assert abs(float(np.mean(rel))) <= 0.10 and rel.min() >= -0.10
    assert np.allclose(cold["pred"], live["pred"], rtol=0.03, equal_nan=True)


def test_an_old_state_without_a_duty_keeps_together_at_or_above_frozen():
    """Review round 3: a node persisted without a duty (older state) and no signal: the
    published `together` is floored at frozen until a fit or a signal gives a duty."""
    st = _trained_state(1, None, 0.3)
    old = {**st, "house": {k: v for k, v in st["house"].items() if k != "duty"}}
    m = ZoneModel.from_dict(old, ModelConfig())
    assert m.house is not None and m.house.duty is None
    h = _house(1, None, 0.3)
    o = TRAIN_DAYS * 1440 + 180
    now = _minute_ts(h, o)
    args = (now, float(h.temps[o, 0]), TARGET_C, float(h.outdoor[o]), _forecast(h, o))
    tog = m.preheat(*args, scenario="together")
    fr = m.preheat(*args, scenario="frozen")
    assert tog.minutes_full_power >= fr.minutes_full_power - 1e-9
    # (at duty 1 the siblings would make it shorter: the floor holds it at frozen)
    assert tog.minutes_full_power == pytest.approx(fr.minutes_full_power)
    m.set_house_signal(h.heat_signal([1]))  # a signal gives the duty: no floor
    ref = ZoneModel.from_dict(st, ModelConfig())
    ref.set_house_signal(h.heat_signal([1]))
    want = ref.preheat(*args, scenario="together").minutes_full_power
    assert m.preheat(*args, scenario="together").minutes_full_power == pytest.approx(want)
    assert want > fr.minutes_full_power  # the siblings at 0.3: longer than frozen


@pytest.mark.parametrize("day", [30, 34, 35, 36])
def test_a_target_the_simulation_reaches_is_never_unreachable(day):
    """Review round 2 (M4): on cold mornings of a house with equal conductances the
    `alone` heat-up reaches the target in the model's own simulation while the frozen
    steady state is below it; the simulation decides, not the steady state."""
    k = ((0.0, 0.125, 0.125), (0.125, 0.0, 0.06), (0.125, 0.06, 0.0))
    h = _house(1, k)
    m = _trained(1, k)
    samples = h.rooms[0].samples
    o = day * 1440 + 180
    now = _minute_ts(h, o)
    _walk(m, samples, now, sum(1 for s in samples if s.ts <= _minute_ts(h, TRAIN_DAYS * 1440)))
    e = m.preheat(
        now,
        float(h.temps[o, 0]),
        TARGET_C,
        float(h.outdoor[o]),
        _forecast(h, o),
        scenario="alone",
    )
    assert e.reason["status"] == "ok", (e.reason["status"], e.max_reachable_c)
    assert e.minutes_full_power is not None and e.reachable
    a_true = _true_minutes(h.continue_from(o, (1.0, 0.0, 0.0), TRUTH_MIN)[:, 0], TARGET_C)
    assert a_true is not None
    assert abs(e.minutes_full_power - a_true) / a_true <= 0.15


@pytest.mark.parametrize("seed", SEEDS)
def test_coasting_24h_rmse_with_the_companion_is_not_worse_than_frozen(seed):
    assert _trained(seed).house is not None and _trained(seed).house.enabled
    r = _coast_rmse(seed)
    print(
        f"\nseed {seed}, n {r['n']}: 24 h coast RMSE companion {r['companion']:.3f} K, "
        f"frozen {r['frozen']:.3f} K, published {r['published']:.3f} K"
    )
    assert r["companion"] <= r["frozen"]
    assert r["published"] <= r["frozen"] + 1e-9


def test_the_coast_gate_fails_for_a_wrong_node():
    """Phase 6 review M2(b): the 24-h comparison above can fail. A node that keeps the
    rest of the house warming (c_h at its clip, no loss) is worse than frozen
    neighbours against the same truth and the same frozen comparator."""
    bad = HouseParams(0.0, 0.0, 0.02, 0.5, True, HOUSE_HORIZONS_H)
    r = _coast_rmse(1, bad)
    print(f"\nwrong node: companion {r['companion']:.3f} K, frozen {r['frozen']:.3f} K")
    assert r["companion"] > r["frozen"]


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
    m.set_house_signal(np.empty((0, 2)))  # no heated sibling (explicit, review I2)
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
    simulated with frozen neighbours, never shorter than the horizon the node did
    validate (review M3), and its maximum reachable temperature is the frozen one (M4)."""
    m = _trained(1)
    assert m.house is not None
    now = syn.DEFAULT_START + timedelta(days=TRAIN_DAYS, hours=3)
    m.house = m.house._replace(enabled=True, horizons_ok=HOUSE_HORIZONS_H, alone_rate=())
    # a cold start: the scenarios differ (review M7: together / auto covered too)
    args = (15.0, 21.0, 0.0)
    on = {s: m.preheat(now, *args, scenario=s) for s in ("together", "auto", "alone")}
    frozen = m.preheat(now, *args, scenario="frozen")
    f_min = frozen.minutes_full_power
    assert f_min is not None and f_min > 180.0  # longer than 3 h
    assert on["auto"].scenario == "together"
    assert abs(on["together"].minutes_together - f_min) > 5.0
    assert abs(on["alone"].minutes_full_power - f_min) > 5.0
    assert on["auto"].minutes_together == on["together"].minutes_together
    m.house = m.house._replace(horizons_ok=(3,))
    for s in ("together", "auto", "alone"):
        short = m.preheat(now, *args, scenario=s)
        assert short.minutes_full_power == f_min, s
        assert short.minutes_together == f_min and short.minutes_alone == f_min, s
        assert short.max_reachable_c == frozen.max_reachable_c, s


def test_the_fallback_is_never_shorter_than_the_validated_horizon():
    """Review M3: when the node is valid up to 6 h and its heat-up is longer, the frozen
    fallback cannot be shorter than 6 h (the node said the target is not reached by
    then)."""
    m = _trained(1)
    now = syn.DEFAULT_START + timedelta(days=TRAIN_DAYS, hours=3)
    m.house = m.house._replace(enabled=True, horizons_ok=(3, 6), alone_rate=())
    full = m.house._replace(horizons_ok=HOUSE_HORIZONS_H)
    keep = m.house
    m.house = full
    node = m.preheat(now, 15.0, 21.0, 0.0, scenario="alone").minutes_full_power
    m.house = keep
    frozen = m.preheat(now, 15.0, 21.0, 0.0, scenario="frozen").minutes_full_power
    got = m.preheat(now, 15.0, 21.0, 0.0, scenario="alone").minutes_full_power
    assert node is not None and node > 360.0 and frozen is not None
    assert got == max(frozen, 360.0)


def test_an_explicit_frozen_scenario_is_honoured():
    m = _trained(1)
    assert m.house is not None and m.house.enabled
    now = syn.DEFAULT_START + timedelta(days=TRAIN_DAYS, hours=3)
    est = m.preheat(now, 16.0, 20.5, 4.0, scenario="frozen")
    assert est.scenario == "frozen"
    ref = _trained(1)
    ref.house = None
    assert est.minutes_full_power == ref.preheat(now, 16.0, 20.5, 4.0).minutes_full_power


def test_a_clearly_worse_node_is_never_switched_on(monkeypatch):
    """Review M2: a node with the wrong sign (heat in the siblings cools the house) is
    clearly worse than frozen neighbours held out: off, no horizon kept."""
    import rtm_core.estimate as est

    data = _two_node()
    win = house_windows(data)
    p = (
        _trained(1)
        .zone_params()
        ._replace(a=2.0, b_o=0.06, k_n=0.1, c=0.05, tau_h_min=0.0, d_min=0, terms=("neighbor",))
    )
    good, good_scores = validate_house(p, data, win, fit_house(win))
    assert good.enabled  # the honest node is switched on
    monkeypatch.setattr(est, "_house_params", lambda th: HouseParams(-1.2, 0.05, 0.08, 0.15, False))
    bad, scores = validate_house(p, data, win, fit_house(win))
    print(f"\nwrong-sign node: {scores}")
    assert bad.enabled is False and bad.horizons_ok == ()
    assert scores["reason"] == "not_better_than_frozen"
    for v in scores["rmse"].values():
        assert v["companion"] > v["frozen"]


def test_a_wrong_sign_neighbour_keeps_only_the_horizons_it_wins():
    """Review M2, data side: a neighbour that cools when the zone heats (the signal says
    the siblings heat with it). The sign-constrained node cannot follow it; whatever the
    validation keeps is no worse than frozen there."""
    d = _two_node()
    rng = np.random.default_rng(5)
    nb = 19.0 - 3.0 * np.convolve(d.q, np.ones(4) / 4, mode="same") + rng.normal(0, 0.05, len(d.t))
    data = d._replace(nb=nb, q_h=d.q)
    win = house_windows(data)
    p = (
        _trained(1)
        .zone_params()
        ._replace(a=2.0, b_o=0.06, k_n=0.1, c=0.05, tau_h_min=0.0, d_min=0, terms=("neighbor",))
    )
    hp, scores = validate_house(p, data, win, fit_house(win))
    assert hp.a_h == 0.0
    for hz in hp.horizons_ok:
        assert scores["rmse"][str(hz)]["companion"] <= scores["rmse"][str(hz)]["frozen"]


@pytest.mark.parametrize("seed", SEEDS)
def test_the_alone_rate_is_a_time_ratio_clipped_to_one_and_a_half(seed):
    """Review round 2 minors: ``alone_rate`` is held-out true / simulated minutes (to
    half the true rise of an `alone`-like run), within [1, 1.5]."""
    m = _trained(seed)
    rates = dict(m.house.alone_rate)
    assert rates and all(1.0 <= r <= 1.5 for r in rates.values())
    cv = m.last_fit_summary()["house"]["alone_bias"]
    for hz, r in rates.items():
        assert cv[str(hz)]["time_ratio"] is not None
        assert r == min(1.5, max(1.0, cv[str(hz)]["time_ratio"]))


def test_blocked_cv_holds_out_the_longest_horizon_after_each_block():
    """Review M1: a held-out run starting at a block's end runs up to the longest horizon
    into the next block; the windows there are held out too."""
    from rtm_core.estimate import house_held

    day = 86400.0
    wts = np.arange(0.0, 6 * day, 3600.0)
    wend = wts + 6 * 3600.0
    held = house_held(wts, wend, np.array([day]), day, 24 * 3600.0)
    # overlap of [1 d, 3 d): windows ending after 1 d and starting before 3 d
    assert np.array_equal(held, (wend > day) & (wts < 3 * day))
    assert not house_held(wts, wend, np.array([]), day, 0.0).any()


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
        hd["a_h"],
        hd["b_h"],
        hd["k_z"],
        hd["c_h"],
        hd["enabled"],
        tuple(hd["horizons_ok"]),
        tuple((int(h), b) for h, b in hd["alone_rate"]),
        hd["duty"],
        hd["fit_ts"],
    )
    old = {k: v for k, v in state.items() if k != "house"}
    assert ZoneModel.from_dict(old, ModelConfig()).house is None
    bad = {**state, "house": {"a_h": "x"}}
    assert ZoneModel.from_dict(bad, ModelConfig()).house is None


def test_an_unset_house_signal_is_unknown_and_an_empty_one_is_no_heated_sibling():
    """Review I2: never calling ``set_house_signal`` is not "no heated sibling": the node
    is not fitted (and stays off); an explicit empty signal is no heated sibling."""
    h = _house(1)
    end = _minute_ts(h, TRAIN_DAYS * 1440)
    m = ZoneModel(ModelConfig())
    m.load_history(_upto(h.rooms[0].samples, end), replace=True)
    m.fit(end)
    assert m.zone_params().reliable and "neighbor" in m.zone_params().terms
    assert m.house is None
    assert m.last_fit_summary()["house"] is None
    now = _minute_ts(h, TRAIN_DAYS * 1440 + 180)
    assert m.preheat(now, 16.0, 20.5, 4.0, scenario="alone").scenario == "frozen"
    m.set_house_signal(np.empty((0, 2)))
    m.fit(end + timedelta(hours=1))
    assert m.house is not None and m.house.a_h == 0.0  # fitted, no heat term


def test_ring_hours_get_their_solar_index_like_the_archive_hours():
    """Review M6: one solar source for the archive hours and the ring hours of the
    companion data (the facade records none: NaN = unknown, never a zero gain)."""
    m = _trained(1)
    ring = m.ring.snapshot()
    cols = m._fit_archive_cols(ring.start_ts)
    m.set_house_signal(np.empty((0, 2)))
    d = m._house_data(ring, cols, m.zone_params())
    assert np.isnan(d.sun).all()
    m._sun = lambda r: np.full(len(r), 0.25)
    d = m._house_data(ring, cols, m.zone_params())
    ring_hours = d.ts >= ring.start_ts
    assert ring_hours.any()
    assert np.allclose(d.sun[ring_hours & np.isfinite(d.t)], 0.25)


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
    # The budget is 100 ms on a developer machine (measured ~50 ms). Shared CI
    # runners are about 2.5x slower and noisy, so they get a wider bound that
    # still catches an order-of-magnitude regression.
    budget = 0.250 if os.environ.get("CI") else 0.100
    assert t < budget
