"""Forward simulator (spec §3.3): trajectory, time to target, latest start."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rtm_core.emitter import OpenLoopData, lowpass, open_loop_sse
from rtm_core.simulate import (
    STEP_MIN,
    HouseParams,
    Inputs,
    Plan,
    latest_start,
    time_to_target,
    trajectory,
)
from rtm_core.types import ZoneParams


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


def _inp(out=5.0, nb0=None, sun=None, q0=0.0, floor_c=None) -> Inputs:
    return Inputs(out=lambda m: out, nb0=nb0, sun=sun, q0=q0, floor_c=floor_c)


# ----- closed forms of the first-order room ------------------------------------------
def test_time_to_target_matches_the_closed_form():
    p = _p()
    t0, target, out = 16.0, 20.0, 5.0
    t_inf = out + (p.a + p.c) / p.b_o
    tau_min = 60.0 / p.b_o
    expected = tau_min * math.log((t_inf - t0) / (t_inf - target))
    got = time_to_target(p, None, t0, _inp(out), Plan(0.0), "frozen", target, 720.0)
    assert got is not None and abs(got - expected) <= 1.0, (got, expected)


def test_coasting_trajectory_is_the_exponential_decay():
    p = _p()
    t0, out = 21.0, 5.0
    traj = trajectory(p, None, t0, _inp(out), None, 24 * 60, "frozen")
    assert len(traj) == 24 * 12 + 1  # t = 0, 5, ..., 1440 min
    t = np.arange(len(traj)) * STEP_MIN / 60.0
    t_eq = out + p.c / p.b_o
    np.testing.assert_allclose(traj, t_eq + (t0 - t_eq) * np.exp(-p.b_o * t), atol=0.01)


def test_the_setback_floor_holds_the_coasting_room():
    p = _p(b_o=0.1)
    traj = trajectory(p, None, 20.0, _inp(0.0, floor_c=17.0), None, 48 * 60, "frozen")
    assert traj.min() >= 17.0
    assert traj[-1] == pytest.approx(17.0)  # it would fall to 1 K without the floor


def test_trajectory_length_rounds_partial_steps_up():
    assert len(trajectory(_p(), None, 20.0, _inp(), None, 12.0, "frozen")) == 4


# ----- emitter state ------------------------------------------------------------------
def test_dead_time_and_lag_delay_the_heat():
    p0 = _p()
    p = _p(tau_h_min=30.0, d_min=20)
    inp = _inp()
    fast = trajectory(p0, None, 18.0, inp, Plan(0.0), 120, "frozen")
    slow = trajectory(p, None, 18.0, inp, Plan(0.0), 120, "frozen")
    coast = trajectory(p, None, 18.0, inp, None, 120, "frozen")
    # nothing arrives during the 20-minute dead time (4 rows), then less than without lag
    np.testing.assert_allclose(slow[:5], coast[:5], atol=1e-12)
    assert (slow[5:] < fast[5:]).all() and (slow[5:] > coast[5:]).all()


def test_the_emitter_keeps_emitting_from_its_initial_state():
    p = _p(tau_h_min=30.0)
    warm = trajectory(p, None, 18.0, _inp(q0=1.0), None, 60, "frozen")
    cold = trajectory(p, None, 18.0, _inp(q0=0.0), None, 60, "frozen")
    assert (warm[1:] > cold[1:]).all()
    # q0 = 1 with tau 0 is ignored: u = 0 from now on
    np.testing.assert_allclose(
        trajectory(_p(), None, 18.0, _inp(q0=1.0), None, 60, "frozen"),
        trajectory(_p(), None, 18.0, _inp(q0=0.0), None, 60, "frozen"),
    )


def test_a_plan_starting_inside_a_step_heats_part_of_it():
    p = _p()
    inp = _inp()
    whole = trajectory(p, None, 18.0, inp, Plan(5.0), 10, "frozen")
    part = trajectory(p, None, 18.0, inp, Plan(7.5), 10, "frozen")
    none = trajectory(p, None, 18.0, inp, Plan(10.0), 10, "frozen")
    assert none[2] < part[2] < whole[2]
    half = trajectory(p, None, 18.0, inp, Plan(0.0, u=0.5), 10, "frozen")
    assert none[1] < half[1] < whole[2]


# ----- one implementation of the dynamics (ruling 1) ----------------------------------
@pytest.mark.parametrize(("tau", "d", "on"), [(0.0, 0, True), (15.0, 10, True), (30.0, 20, False)])
def test_simulation_agrees_with_the_estimators_open_loop_score(tau, d, on):
    """The 3-hour open-loop score of the lag search / selection and the simulator are the
    same dynamics: per-step squared errors agree to 1e-9 on the same inputs."""
    rng = np.random.default_rng(7)
    n, s, h = 200, 100, 36
    out = 4.0 + 3.0 * np.sin(np.arange(n) / 17.0)
    sun = np.clip(np.sin(np.arange(n) / 23.0), 0.0, None)
    nb = np.full(n, 18.5)
    t = 19.0 + rng.normal(0.0, 0.3, n)
    # history before row s: off (q0 0) for a heat-up, on for a coast-down (q0 1)
    plan_start = 30.0
    rows = np.arange(n)
    if on:
        u_full = (rows >= s + plan_start / STEP_MIN).astype(float)
        plan, q0 = Plan(plan_start), 0.0
    else:
        u_full = (rows < s).astype(float)
        plan, q0 = None, 1.0
    q_full = lowpass(u_full, tau, int(round(d / STEP_MIN)), STEP_MIN)
    p = _p(
        a=1.8,
        b_o=0.03,
        k_n=0.02,
        c=0.15,
        s=0.7,
        a1=0.01,
        tau_h_min=tau,
        d_min=d,
        terms=("neighbor", "solar", "cold_gain"),
    )
    inp = Inputs(
        out=lambda m: float(out[s + int(round(m / STEP_MIN))]),
        nb0=18.5,
        sun=lambda m: float(sun[s + int(round(m / STEP_MIN))]),
        q0=q0,
        floor_c=None,
    )
    traj = trajectory(p, None, float(t[s]), inp, plan, h * STEP_MIN, "frozen")
    sim_err = (traj[1:] - t[s + 1 : s + h + 1]) ** 2

    def sse(rows_h: int) -> float:
        data = OpenLoopData(t, out, nb, sun, np.array([s]), np.array([0.0]), rows_h, STEP_MIN)
        return open_loop_sse(p, q_full, data)[0]

    ol = np.diff([0.0] + [sse(k) for k in range(1, h + 1)])
    np.testing.assert_allclose(sim_err, ol, rtol=0, atol=1e-9)
    assert sim_err.sum() == pytest.approx(sse(h), abs=1e-9)


# ----- k_n invariant (ruling 2) --------------------------------------------------------
def test_k_n_enters_only_with_the_neighbour_term():
    inp = _inp(nb0=12.0)
    off = trajectory(_p(k_n=0.0), None, 20.0, inp, Plan(0.0), 240, "frozen")
    retained = _p(k_n=0.05, terms=(), dropped_inputs=("neighbor",))
    np.testing.assert_array_equal(
        trajectory(retained, None, 20.0, inp, Plan(0.0), 240, "frozen"), off
    )
    used = trajectory(_p(k_n=0.05, terms=("neighbor",)), None, 20.0, inp, Plan(0.0), 240, "frozen")
    assert (used[1:] < off[1:]).all()  # neighbours at 12 °C cool the room
    # the same with a companion node
    house = HouseParams(a_h=1.0, b_h=0.02, k_z=0.02, c_h=0.0, enabled=True)
    np.testing.assert_array_equal(
        trajectory(retained, house, 20.0, inp, Plan(0.0), 240, "together"), off
    )


@pytest.mark.parametrize("nb0", [None, float("nan")])
def test_unknown_neighbour_mean_is_frozen_at_the_room_temperature(nb0):
    p = _p(k_n=0.05, terms=("neighbor",))
    np.testing.assert_array_equal(
        trajectory(p, None, 20.0, _inp(nb0=nb0), Plan(0.0), 120, "frozen"),
        trajectory(p, None, 20.0, _inp(nb0=20.0), Plan(0.0), 120, "frozen"),
    )
    house = HouseParams(a_h=1.0, b_h=0.02, k_z=0.02, c_h=0.0, enabled=True)
    np.testing.assert_array_equal(
        trajectory(p, house, 20.0, _inp(nb0=nb0), Plan(0.0), 120, "together"),
        trajectory(p, house, 20.0, _inp(nb0=20.0), Plan(0.0), 120, "together"),
    )


def test_non_finite_values_are_unreachable():
    p, inp, nan, inf = _p(), _inp(), float("nan"), float("inf")
    for t0, target, cap in ((nan, 21.0, 360.0), (18.0, nan, 360.0), (18.0, 21.0, nan)):
        assert time_to_target(p, None, t0, inp, None, "frozen", target, cap) is None
        assert latest_start(p, None, t0, inp, "frozen", 300.0, target, cap) is None
    for arrival in (nan, inf):
        assert latest_start(p, None, 18.0, inp, "frozen", arrival, 21.0, 360.0) is None
    assert latest_start(p, None, 18.0, inp, "frozen", 300.0, 21.0, inf) is None


def test_plan_none_coasts_in_trajectory_and_heats_in_time_to_target():
    p = _p()
    coast = trajectory(p, None, 18.0, _inp(), None, 60, "frozen")
    assert coast[-1] < 18.0
    heat = time_to_target(p, None, 18.0, _inp(), None, "frozen", 19.0, 360.0)
    assert heat == time_to_target(p, None, 18.0, _inp(), Plan(0.0), "frozen", 19.0, 360.0)


def test_house_params_enabled_has_no_default():
    with pytest.raises(TypeError):
        HouseParams(a_h=1.0, b_h=0.02, k_z=0.02, c_h=0.0)  # type: ignore[call-arg]


# ----- house scenarios -----------------------------------------------------------------
def test_a_still_companion_node_is_the_frozen_neighbour():
    p = _p(k_n=0.03, terms=("neighbor",), tau_h_min=15.0, d_min=10)
    inp = _inp(nb0=17.0, q0=0.3)
    still = HouseParams(a_h=0.0, b_h=0.0, k_z=0.0, c_h=0.0, enabled=True)
    frozen = trajectory(p, None, 19.0, inp, Plan(20.0), 360, "frozen")
    for scenario in ("together", "alone"):
        np.testing.assert_allclose(
            trajectory(p, still, 19.0, inp, Plan(20.0), 360, scenario), frozen, atol=1e-9
        )


def test_a_disabled_companion_node_or_frozen_scenario_freezes_the_neighbours():
    p = _p(k_n=0.03, terms=("neighbor",))
    inp = _inp(nb0=17.0)
    house = HouseParams(a_h=1.0, b_h=0.02, k_z=0.02, c_h=0.0, enabled=True)
    frozen = trajectory(p, None, 19.0, inp, Plan(0.0), 240, "frozen")
    np.testing.assert_array_equal(trajectory(p, house, 19.0, inp, Plan(0.0), 240, "frozen"), frozen)
    np.testing.assert_array_equal(
        trajectory(p, house._replace(enabled=False), 19.0, inp, Plan(0.0), 240, "together"),
        frozen,
    )


def test_heating_together_is_faster_than_alone():
    p = _p(k_n=0.03, terms=("neighbor",), tau_h_min=15.0)
    house = HouseParams(a_h=1.5, b_h=0.03, k_z=0.01, c_h=0.0, enabled=True)
    inp = _inp(nb0=16.0)
    together = time_to_target(p, house, 16.0, inp, Plan(0.0), "together", 20.0, 720.0)
    alone = time_to_target(p, house, 16.0, inp, Plan(0.0), "alone", 20.0, 720.0)
    assert together is not None and alone is not None
    assert together < alone


def test_coupled_update_is_exact():
    """Both states with constant inputs relax to the steady state of the 2×2 system."""
    p = _p(k_n=0.03, terms=("neighbor",))
    house = HouseParams(a_h=1.0, b_h=0.02, k_z=0.01, c_h=0.05, enabled=True)
    out = 5.0
    M = np.array([[-(p.b_o + p.k_n), p.k_n], [house.k_z, -(house.b_h + house.k_z)]])
    g = np.array([p.a + p.c + p.b_o * out, house.a_h + house.c_h + house.b_h * out])
    steady = np.linalg.solve(M, -g)
    traj = trajectory(p, house, 15.0, _inp(out, nb0=14.0), Plan(0.0), 100 * 24 * 60, "together")
    assert traj[-1] == pytest.approx(steady[0], abs=1e-6)
    # one 5-minute step against the matrix exponential by eigendecomposition
    w, V = np.linalg.eig(M * STEP_MIN / 60.0)
    phi = (V @ np.diag(np.exp(w)) @ np.linalg.inv(V)).real
    x0 = np.array([15.0, 14.0])
    x1 = steady + phi @ (x0 - steady)
    assert traj[1] == pytest.approx(x1[0], abs=1e-12)


# ----- time to target, latest start ----------------------------------------------------
def test_already_at_target_takes_no_time():
    assert time_to_target(_p(), None, 21.0, _inp(), Plan(0.0), "frozen", 20.0, 360.0) == 0.0


def test_unreachable_target_is_none():
    p = _p()  # steady rise (a + c)/b_o = 52.5 K above 5 °C, so 60 °C is never reached
    assert time_to_target(p, None, 18.0, _inp(), Plan(0.0), "frozen", 60.0, 720.0) is None
    # reachable, but not within the cap
    assert time_to_target(p, None, 18.0, _inp(), Plan(0.0), "frozen", 22.0, 30.0) is None
    assert latest_start(p, None, 18.0, _inp(), "frozen", 120.0, 60.0, 720.0) is None
    assert latest_start(p, None, 18.0, _inp(), "frozen", 600.0, 22.0, 30.0) is None


@pytest.mark.parametrize(
    ("p", "inp"),
    [
        (_p(), _inp()),
        (_p(tau_h_min=30.0, d_min=20), _inp()),
        (_p(a=4.0, b_o=0.08), _inp(0.0, floor_c=17.0)),
    ],
)
def test_latest_start_reaches_the_target_at_arrival(p, inp):
    t0, target, arrival = 20.0, 21.0, 8 * 60.0
    start = latest_start(p, None, t0, inp, "frozen", arrival, target, 360.0)
    assert start is not None and 0.0 < start < arrival
    coast = trajectory(p, None, t0, inp, None, start, "frozen")
    t_start = float(np.interp(start, np.arange(len(coast)) * STEP_MIN, coast))
    # from the coasted state (q stays 0 while coasting from q0 0); constant outdoor
    ttt = time_to_target(p, None, t_start, inp, Plan(0.0), "frozen", target, 360.0)
    assert ttt is not None
    assert abs(start + ttt - arrival) <= STEP_MIN, (start, ttt)


def test_latest_start_is_zero_when_late_and_arrival_when_no_heat_is_needed():
    p = _p()
    # needs ~120 min of heat, arrival in 30 min: should already have started
    assert latest_start(p, None, 18.0, _inp(), "frozen", 30.0, 21.0, 360.0) == 0.0
    # the room coasts above the target until arrival: start at arrival (no pre-heat)
    assert latest_start(p, None, 22.0, _inp(), "frozen", 30.0, 21.0, 360.0) == 30.0


def test_latest_start_is_bounded_by_the_cap():
    p = _p()
    # arrival far away: the search starts at arrival - cap and still finds the start
    start = latest_start(p, None, 20.0, _inp(), "frozen", 1000.0, 21.0, 360.0)
    assert start is not None and 640.0 <= start < 1000.0


def test_lowpass_from_a_known_state():
    u = np.ones(6)
    q = lowpass(u, 15.0, 2, STEP_MIN, q0=0.4)
    alpha = 1.0 - math.exp(-STEP_MIN / 15.0)
    # no start taint; the two delayed rows hold q0, then the lag starts from q0
    np.testing.assert_allclose(q[:2], 0.4)
    np.testing.assert_allclose(q[2:], 1.0 - 0.6 * (1.0 - alpha) ** np.arange(1, 5))
    # an unknown input still taints the following rows
    u[1] = np.nan
    assert np.isnan(lowpass(u, 15.0, 0, STEP_MIN, q0=0.4)[1:5]).all()
    # without q0 the old behaviour: start tainted
    assert np.isnan(lowpass(np.ones(6), 15.0, 0, STEP_MIN)[:3]).all()


def _reference_latest_start(p, t0, inp, arrival_min, target_c, max_minutes):
    """The bisection of :func:`latest_start` with one full simulation per candidate
    (the implementation before the batched one): the batched search must agree."""
    arrival = max(0.0, float(arrival_min))

    def ok(start):
        traj = trajectory(p, None, t0, inp, Plan(start), arrival, "frozen")
        return float(np.interp(arrival, np.arange(len(traj)) * STEP_MIN, traj)) >= target_c

    lo, hi = max(0.0, arrival - float(max_minutes)), arrival
    if ok(hi):
        return hi
    if not ok(lo):
        if lo > 0.0:
            return None
        late = time_to_target(p, None, t0, inp, Plan(0.0), "frozen", target_c, max_minutes)
        return None if late is None else 0.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


@pytest.mark.parametrize("seed", range(40))
def test_the_batched_latest_start_is_the_bisection(seed):
    rng = np.random.default_rng(seed)
    p = _p(
        a=float(rng.uniform(0.5, 5.0)),
        b_o=float(rng.uniform(0.0, 0.3)),
        c=float(rng.uniform(-0.3, 0.5)),
        tau_h_min=float(rng.choice([0.0, 20.0, 90.0])),
        d_min=int(rng.choice([0, 10, 25])),
        a1=float(rng.uniform(0.0, 0.05)),
        terms=("cold_gain",) if seed % 3 == 0 else (),
    )
    d_rows = int(round(p.d_min / STEP_MIN))
    transit = tuple(float(v) for v in rng.uniform(0, 1, d_rows)) if seed % 2 and d_rows else None
    slope = float(rng.uniform(-0.01, 0.01))
    inp = Inputs(
        out=lambda m: 4.0 + slope * m,
        nb0=None,
        sun=None,
        q0=float(rng.uniform(0, 1)),
        floor_c=float(rng.uniform(15.0, 19.5)) if seed % 4 == 1 else None,
        u_transit=transit,
    )
    t0 = float(rng.uniform(16.0, 21.0))
    target = float(rng.uniform(19.0, 23.0))
    arrival = float(rng.choice([0.0, 3.0, 47.0, 300.0, 722.5, 1441.0, 2880.0]))
    cap = float(rng.choice([180.0, 720.0]))
    want = _reference_latest_start(p, t0, inp, arrival, target, cap)
    got = latest_start(p, None, t0, inp, "frozen", arrival, target, cap)
    if want is None:
        assert got is None
    else:
        assert got == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_the_one_run_scan_is_the_row_loop(seed):
    """One run (the simulator) uses a vectorised scan; several runs the row loop."""
    from rtm_core.emitter import room_rollout

    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 2100))
    p = _p(a=float(rng.uniform(0.5, 5)), b_o=float(rng.uniform(0.001, 2.0)), c=0.2)
    q = rng.uniform(0, 1, n) * (rng.uniform(0, 1, n) > 0.5)
    out = rng.uniform(-10, 15, n)
    floor = float(rng.uniform(12, 20)) if seed % 2 else None
    t0 = float(rng.uniform(10, 22))
    one = room_rollout(p, t0, q, out, None, None, 5.0, floor)
    loop = room_rollout(
        p, np.array([t0, t0]), np.vstack([q, q]), np.vstack([out, out]), None, None, 5.0, floor
    )[0]
    np.testing.assert_allclose(one, loop, rtol=0, atol=1e-9)
