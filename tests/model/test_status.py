"""Status, maturity and the rolling-origin evaluation (spec §3.6)."""

from __future__ import annotations

import numpy as np
import pytest
from ring_helpers import ring_from

from rtm_core import synthetic as syn
from rtm_core.estimate import fit_zone
from rtm_core.evaluate import (
    Status,
    cooling_exposure,
    derive_status,
    heatup_targets,
    maturity,
    rolling_origin,
    skill,
    status_reasons,
)
from rtm_core.features import windows_from_ring
from rtm_core.lag import lowpass
from rtm_core.simulate import Inputs, trajectory
from rtm_core.types import ZoneParams

GOOD = {
    "rmse_3h": 0.3,
    "persistence_rmse_3h": 1.0,
    "n_3h": 40,
    "heatup_mae": 10.0,
    "heatup_mean_min": 100.0,
    "n_heatups": 8,
    "blocks": 2,
}
NOTHING = dict.fromkeys(GOOD) | {"n_3h": 0, "n_heatups": 0, "blocks": 0}


def _arr(col) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in col], dtype=float)


def _p(**kw) -> ZoneParams:
    base = {
        "a": 2.0,
        "b_o": 0.04,
        "k_n": 0.0,
        "c": 0.1,
        "s": 0.0,
        "a1": 0.0,
        "tau_h_min": 0.0,
        "d_min": 0,
        "terms": (),
        "reliable": True,
        "reason": None,
    }
    base.update(kw)
    return ZoneParams(**base)


# ----- maturity -----------------------------------------------------------------------
def test_maturity_is_the_minimum_of_three_questions_and_names_the_limit():
    assert maturity(8, 60.0, 3, GOOD) == (1.0, "heating")  # tie: first factor
    assert maturity(100, 600.0, 30, GOOD) == (1.0, "heating")  # capped at 1
    assert maturity(1, 100.0, 5, GOOD) == (0.125, "heating")
    assert maturity(8, 30.0, 5, GOOD) == (0.5, "cooling")  # off hours
    v, name = maturity(8, 100.0, 1, GOOD)  # one night only
    assert name == "cooling" and v == pytest.approx(1 / 3)
    assert maturity(8, 60.0, 3, {**GOOD, "rmse_3h": 0.8}) == (pytest.approx(0.5), "skill")


def test_skill_is_one_at_the_good_edges_and_zero_at_parity():
    ok = {**GOOD, "rmse_3h": 0.6, "heatup_mae": 25.0}
    assert skill(ok) == 1.0
    assert skill({**ok, "rmse_3h": 1.0}) == 0.0  # parity with persistence
    assert skill({**ok, "rmse_3h": 1.5}) == 0.0  # worse
    assert skill({**ok, "heatup_mae": 50.0}) == 0.0
    assert skill({**ok, "heatup_mae": 37.5}) == pytest.approx(0.5)
    assert skill({**ok, "rmse_3h": 0.8}) == pytest.approx(0.5)
    # the smaller of the two parts
    assert skill({**ok, "rmse_3h": 0.9, "heatup_mae": 31.25}) == pytest.approx(0.25)


def test_skill_ignores_what_was_not_scored_and_is_zero_maturity_when_nothing_was():
    only_rmse = {**GOOD, "heatup_mae": None, "heatup_mean_min": None}
    assert skill(only_rmse) == 1.0
    assert skill(NOTHING) is None
    # an unscored skill is left out of the minimum (ready gates on held-out evidence)
    assert maturity(8, 60.0, 3, NOTHING) == (1.0, "heating")
    assert maturity(1, 100.0, 5, NOTHING) == (0.125, "heating")
    assert maturity(8, 30.0, 5, NOTHING) == (0.5, "cooling")


def test_maturity_is_monotone_in_each_input():
    prev = 0.0
    for h in range(0, 12):
        v, _ = maturity(h, 60.0, 3, GOOD)
        assert v >= prev
        prev = v
    prev = 0.0
    for r in (1.0, 0.9, 0.8, 0.7, 0.6, 0.4):
        v, _ = maturity(8, 60.0, 3, {**GOOD, "rmse_3h": r})
        assert v >= prev
        prev = v


# ----- status table -------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kw", "params", "expected"),
    [
        ({}, None, Status.LEARNING),
        ({}, _p(reliable=False, reason="too_few_windows"), Status.LEARNING),
        ({}, _p(reliable=False, reason="no_heating_contrast"), Status.LEARNING),
        ({}, _p(reliable=False, reason="implausible"), Status.UNRELIABLE),
        ({}, _p(reliable=False, reason="neighbor_lost"), Status.UNRELIABLE),
        ({"heatups": 4}, _p(), Status.PROVISIONAL),
        ({"heatups": 9, "rolling": NOTHING}, _p(), Status.PROVISIONAL),
        ({"heatups": 9, "rolling": {**GOOD, "rmse_3h": 1.0}}, _p(), Status.PROVISIONAL),
        ({"heatups": 9, "rolling": {**GOOD, "n_3h": 3}}, _p(), Status.PROVISIONAL),
        ({"heatups": 5}, _p(), Status.READY),
        ({"heatups": 9, "has_temperature": False}, _p(), Status.NO_TEMPERATURE),
        ({"heatups": 9, "data_age_s": 7 * 86400.0}, _p(), Status.STALE),
        ({"heatups": 9, "data_age_s": 7 * 86400.0 - 1}, _p(), Status.READY),
        ({"heatups": 9, "window_open": True}, _p(), Status.WINDOW_OPEN),
        ({"heatups": 9, "has_outdoor": False}, _p(), Status.NO_OUTDOOR),
        # precedence: stale (had data) > no temperature > window_open > no_outdoor >
        # unreliable (Phase 3 review M9 ruling: stale was unreachable behind
        # no_temperature, which is for a zone that never had any data)
        (
            {"has_temperature": False, "data_age_s": 1e9, "window_open": True},
            _p(reliable=False, reason="implausible"),
            Status.STALE,
        ),
        (
            {"has_temperature": False, "had_temperature": False, "data_age_s": 1e9},
            _p(),
            Status.NO_TEMPERATURE,
        ),
        ({"data_age_s": 1e9, "window_open": True}, _p(), Status.STALE),
        ({"window_open": True, "has_outdoor": False}, _p(), Status.WINDOW_OPEN),
        ({"has_outdoor": False}, _p(reliable=False, reason="implausible"), Status.NO_OUTDOOR),
    ],
)
def test_status_table(kw, params, expected):
    kw = {"heatups": 0, "rolling": GOOD} | kw
    assert derive_status(params, **kw) is expected


def test_the_eight_statuses_are_the_enum_options():
    assert [s.value for s in Status] == [
        "learning",
        "provisional",
        "ready",
        "stale",
        "unreliable",
        "no_temperature",
        "no_outdoor",
        "window_open",
    ]


def test_status_reasons_tell_a_lost_neighbour_from_a_short_ring():
    assert status_reasons(None) == ()
    assert status_reasons(_p()) == ()
    assert status_reasons(_p(reliable=False, reason="implausible")) == ("implausible",)
    lost = _p(k_n=0.02, dropped_inputs=("neighbor",))
    assert status_reasons(lost) == ("neighbor_lost",)
    short = _p(k_n=0.02, dropped_inputs=("neighbor",), neighbor_ring_short=True)
    assert status_reasons(short) == ("neighbor_ring_short",)
    short_bad = short._replace(reliable=False, reason="implausible")
    assert status_reasons(short_bad) == ("implausible", "neighbor_ring_short")
    lost_bad = lost._replace(reliable=False, reason="neighbor_lost")
    assert status_reasons(lost_bad) == ("neighbor_lost",)
    # a room that never had a neighbour sensor has nothing to report
    assert status_reasons(_p(dropped_inputs=("neighbor",))) == ()


# ----- rolling origin -----------------------------------------------------------------
def _cold_room(seed: int, days: int):
    spec = syn.radiator_room(seed=seed)
    run = syn.generate(spec, days, sample_minutes=5, windows=False)
    return spec, ring_from(run)


def _fit_for(spec):
    d_rows = round(spec.dead_time_minutes / 5.0)

    def fit(cols, ring):
        if len(ring) < 12:
            return None
        q = lowpass(_arr(ring.effort), 0.0, d_rows, 5.0)
        w = windows_from_ring(ring, q, _arr(ring.outdoor), None, None)
        p = fit_zone(w, (), quantum=spec.quantum, d_min=int(spec.dead_time_minutes))
        return p if p.reliable else None

    return fit


def _simulate(params, ring, k, minutes, plan):
    out = _arr(ring.outdoor)
    out = np.where(np.isnan(out), np.nanmean(out), out)
    q0 = ring.effort[k - 1] or 0.0
    inp = Inputs(lambda m: float(out[min(k + int(m // 5), len(out) - 1)]), None, None, q0, None)
    return trajectory(params, None, ring.indoor[k], inp, plan, minutes, "frozen")


def test_rolling_origin_never_lets_the_fit_see_the_block_it_scores():
    spec, ring = _cold_room(3, 14)
    ts = np.arange(0, 14 * 24) * 3600.0 + ring.start_ts
    seen = []
    inner = _fit_for(spec)

    def fit(cols, before):
        seen.append((float(cols["ts"].max()), before.start_ts + len(before) * 300.0))
        return inner(cols, before)

    res = rolling_origin({"ts": ts, "u_mean": np.zeros(len(ts))}, ring, fit, _simulate)
    assert seen and res["blocks"] >= 1
    cut = ring.start_ts + 2 * 86400.0
    for last_archive_ts, ring_end in seen:
        # archive hours that ended before the block start only (ts is the hour start)
        assert last_archive_ts + 3600.0 <= ring_end
        assert ring_end >= cut and ring_end <= ring.start_ts + len(ring) * 300.0


def test_rolling_origin_with_a_perfect_predictor_scores_zero_and_persistence_does_not():
    spec, ring = _cold_room(3, 14)

    def perfect(params, ring_, k, minutes, plan):
        n = round(minutes / 5) + 1
        return np.array([ring_.indoor[min(k + j, len(ring_) - 1)] for j in range(n)], float)

    ts = ring.start_ts + np.arange(14 * 24) * 3600.0
    inner = _fit_for(spec)
    used = []

    def fit(cols, before):
        used.append(len(cols["ts"]))
        assert len(cols["u_mean"]) == len(cols["ts"])
        return inner(cols, before)

    cols = {"ts": ts, "u_mean": np.zeros(len(ts))}
    res = rolling_origin(cols, ring, fit, perfect)
    assert used and all(n >= 48 - 1 for n in used)  # the archive columns reach the fit
    assert res["n_3h"] > 0 and res["n_heatups"] > 0
    assert res["rmse_3h"] == pytest.approx(0.0, abs=1e-9)
    assert res["persistence_rmse_3h"] > 0.5
    assert res["heatup_mae"] <= 5.0  # sampling of the crossing only


def test_never_reached_heatups_are_counted_as_censored():
    spec, ring = _cold_room(3, 14)

    def cold(params, ring_, k, minutes, plan):
        return np.full(round(minutes / 5) + 1, -50.0)  # never reaches any target

    res = rolling_origin({"ts": np.array([])}, ring, _fit_for(spec), cold)
    assert res["n_heatups"] == 0 and res["heatup_mae"] is None
    assert res["censored_heatups"] > 0
    ok = rolling_origin({"ts": np.array([])}, ring, _fit_for(spec), _simulate)
    assert ok["n_heatups"] + ok["censored_heatups"] == res["censored_heatups"]


def test_excluded_and_window_rows_are_not_scored_as_origins():
    _, ring = _cold_room(3, 14)
    fixed = lambda cols, before: _p()  # noqa: E731  (a fit that ignores the data)
    base = rolling_origin({"ts": np.array([])}, ring, fixed, _simulate)
    assert base["n_3h"] > 0
    bad = ring.copy()
    bad.excluded = [True] * len(bad)
    assert rolling_origin({"ts": np.array([])}, bad, fixed, _simulate)["n_3h"] == 0
    bad = ring.copy()
    bad.window = [True] * len(bad)
    assert rolling_origin({"ts": np.array([])}, bad, fixed, _simulate)["n_3h"] == 0
    # an excluded row spoils only the origins whose 3 h contain it
    some = ring.copy()
    for k in range(len(some) - 1500, len(some), 40):
        some.excluded[k] = True
    part = rolling_origin({"ts": np.array([])}, some, fixed, _simulate)
    assert 0 < part["n_3h"] < base["n_3h"]


def test_rolling_origin_blocks_are_capped_and_skip_unfittable_blocks():
    spec, ring = _cold_room(3, 14)
    calls = []

    def fit(cols, before):
        calls.append(len(before))
        return None

    res = rolling_origin({"ts": np.array([])}, ring, fit, _simulate)
    assert res["blocks"] == 0 and res["rmse_3h"] is None and res["heatup_mae"] is None
    assert len(calls) == 2  # 14 days: first 2 days train only, then two weekly blocks
    calls.clear()
    rolling_origin({"ts": np.array([])}, ring, fit, _simulate, blocks=1)
    assert len(calls) == 1
    assert rolling_origin({}, ring.head(0), fit, _simulate)["blocks"] == 0


def test_cooling_exposure_counts_off_hours_and_nights():
    _, ring = _cold_room(3, 7)
    hours, nights = cooling_exposure(ring)
    assert 80 < hours < 168 and 4 <= nights <= 7
    assert cooling_exposure(ring.head(0)) == (0.0, 0)


# ----- cold start ---------------------------------------------------------------------
def _cold_start(seed: int):
    spec = syn.radiator_room(seed=seed)
    run = syn.generate(spec, 14, sample_minutes=5, windows=False)
    full = ring_from(run)
    fit = _fit_for(spec)
    d_rows = round(spec.dead_time_minutes / 5.0)
    out = []
    for days in (1, 3, 7, 14):
        ring = full.head(days * 288)
        q = lowpass(_arr(ring.effort), 0.0, d_rows, 5.0)
        w = windows_from_ring(ring, q, _arr(ring.outdoor), None, None)
        p = fit_zone(w, (), quantum=spec.quantum, d_min=int(spec.dead_time_minutes))
        rolling = rolling_origin({"ts": np.array([])}, ring, fit, _simulate)
        heatups = len(heatup_targets(ring))
        hours, nights = cooling_exposure(ring)
        out.append(
            (
                derive_status(p, heatups=heatups, rolling=rolling),
                maturity(heatups, hours, nights, rolling),
            )
        )
    return out


def test_cold_start_statuses_follow_learning_provisional_ready():
    run = _cold_start(3)
    statuses = [s for s, _ in run]
    assert statuses[0] is Status.LEARNING
    assert statuses[1] is Status.PROVISIONAL
    assert statuses[2] in (Status.PROVISIONAL, Status.READY)
    assert statuses[3] is Status.READY
    mats = [m for _, (m, _) in run]
    assert mats == sorted(mats) and mats[-1] > mats[0]


@pytest.mark.parametrize("seed", [1, 2])
def test_cold_start_other_seeds_never_skip_ahead(seed):
    # on seeds 1-2 three days hold fewer than 24 heating windows (no_heating_contrast):
    # still learning, the estimator's own rule; the order and the end state hold
    run = _cold_start(seed)
    order = [Status.LEARNING, Status.PROVISIONAL, Status.READY]
    ranks = [order.index(s) for s, _ in run]
    assert ranks == sorted(ranks) and ranks[0] == 0 and ranks[-1] == 2
    assert run[1][0] in (Status.LEARNING, Status.PROVISIONAL)
    mats = [m for _, (m, _) in run]
    assert mats == sorted(mats)


def test_a_single_heatup_limits_maturity_by_heating():
    spec = syn.radiator_room(seed=3)
    run = syn.generate(spec, 14, sample_minutes=5, windows=False)
    ring = ring_from(run)
    # keep the first heat-up only: the room never heats again afterwards
    ups = heatup_targets(ring)
    cut = ups[0].k0 + 60
    tail = ring.head(len(ring))
    tail.effort = [e if k < cut else 0.0 for k, e in enumerate(tail.effort)]
    assert len(heatup_targets(tail)) == 1
    hours, nights = cooling_exposure(tail)
    value, name = maturity(1, hours, nights, GOOD)
    assert (value, name) == (0.125, "heating")
    rolling = rolling_origin({"ts": np.array([])}, tail, _fit_for(spec), _simulate)
    value, name = maturity(1, hours, nights, rolling)
    assert (value, name) == (0.125, "heating")
