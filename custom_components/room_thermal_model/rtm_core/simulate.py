"""Forward simulator (spec §3.3): one 5-minute simulation answers every question.

- :func:`trajectory`: room temperature every 5 minutes under a heating :class:`Plan`
  (``None`` = coast, ``u = 0``), not below the setback floor.
- :func:`time_to_target`: minutes until the simulated room reaches the target.
- :func:`latest_start`: the latest start that still reaches the target at the arrival
  (bisection on the start over the coast trajectory).

Dynamics (spec §3.1), states ``q`` (emitter), ``T`` (room) and, with a companion node,
``T_nb`` (rest of the house)::

    dq/dt    = (u(t − d) − q) / τ_h
    dT/dt    = (a + a1·(T_ref − T_out))·q − b_o·(T − T_out) − k_n·(T − T_nb) + c + s·I_sun
    dT_nb/dt = a_h·q_h − b_h·(T_nb − T_out) − k_z·(T_nb − T) + c_h

The emitter state is :func:`rtm_core.lag.lowpass` of the plan (the estimator's, started
from the known ``q0``); with frozen neighbours the room update is
:func:`rtm_core.emitter.room_rollout`, the estimator's open-loop score: simulation and
scoring are one implementation. With a companion node ``T`` and ``T_nb`` advance
together by the exact 2×2 exponential update. Inputs are held over each 5-minute step
(outdoor and sun at the start of the step, ``q`` = the state of the step, as in the
estimator).

House scenarios: ``together`` — siblings pre-heat with this zone, ``q_h`` = this zone's
``q``; ``alone`` — ``q_h = 0``; ``frozen`` — ``T_nb`` stays at its current value. Without
an enabled companion node every scenario is ``frozen``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal, NamedTuple

import numpy as np

from .emitter import room_drive, room_rollout, room_terms
from .lag import lowpass
from .types import HouseParams, Plan, ZoneParams

__all__ = [
    "STEP_MIN",
    "HouseParams",
    "Inputs",
    "Plan",
    "Scenario",
    "latest_start",
    "time_to_target",
    "trajectory",
]

STEP_MIN = 5.0
BISECT_STEPS = 8  # 2 end checks + 8 halvings = 10 simulations; ≤ 720/256 ≈ 2.8 min

Scenario = Literal["together", "alone", "frozen"]


class Inputs(NamedTuple):
    """Inputs along the horizon.

    ``out(m)`` / ``sun(m)``: outdoor temperature (°C) / solar index ``m`` minutes from
    now (``sun`` ``None`` = no sun). ``nb0``: neighbour mean now (``None`` or NaN =
    unknown: imputed as the room temperature now, held frozen, so the exchange starts at
    0). ``q0``: emitter state now (0..1). ``floor_c``: setback floor the thermostat holds
    (``None`` = none). ``u_transit``: the inputs of the last ``d`` minutes (one per
    5-minute step, oldest first), still on their way (:func:`rtm_core.lag.transit_state`);
    then ``q0`` is the lag state before them. ``None`` (or a length other than the dead
    time in steps): the input in transit is taken as the steady input of state ``q0``.
    """

    out: Callable[[float], float]
    nb0: float | None
    sun: Callable[[float], float] | None
    q0: float
    floor_c: float | None
    u_transit: tuple[float, ...] | None = None


def _rows(minutes: float) -> int:
    return max(0, math.ceil(float(minutes) / STEP_MIN - 1e-9))


def _plan_u(plan: Plan | None, n: int) -> np.ndarray:
    """Mean heat signal of each step: ``plan.u`` times the part of the step after the
    start."""
    if plan is None:
        return np.zeros(n)
    lo = np.arange(n) * STEP_MIN
    part = np.clip((lo + STEP_MIN - float(plan.start_min)) / STEP_MIN, 0.0, 1.0)
    return float(plan.u) * part


def _expm(A: np.ndarray) -> np.ndarray:
    """Matrix exponential of a small matrix (scaling and squaring, Taylor to 1e-16)."""
    norm = float(np.abs(A).sum(axis=1).max())
    k = max(0, math.ceil(math.log2(norm / 0.5))) if norm > 0.5 else 0
    X = A / (2.0**k)
    E = np.eye(len(A))
    term = np.eye(len(A))
    for i in range(1, 20):
        term = term @ X / i
        E = E + term
    for _ in range(k):
        E = E @ E
    return E


def _coupled(
    p: ZoneParams,
    house: HouseParams,
    t0_c: float,
    nb0: float,
    q: np.ndarray,
    q_h: np.ndarray,
    out: np.ndarray,
    sun: np.ndarray,
    floor_c: float | None,
) -> np.ndarray:
    """``T`` after each step, with ``T_nb`` simulated by the companion node."""
    k_n, _, _ = room_terms(p)
    M = np.array([[-(p.b_o + k_n), k_n], [house.k_z, -(house.b_h + house.k_z)]], dtype=float)
    dt = STEP_MIN / 60.0
    aug = np.zeros((4, 4))
    aug[:2, :2] = M * dt
    aug[:2, 2:] = np.eye(2) * dt
    E = _expm(aug)
    phi, gam = E[:2, :2], E[:2, 2:]  # x+ = Φ·x + Γ·g, Γ = ∫₀^dt e^{M s} ds
    g_T = room_drive(p, q, out, sun) + p.b_o * out
    g_nb = house.a_h * q_h + house.c_h + house.b_h * out
    x = np.array([t0_c, nb0], dtype=float)
    res = np.empty(len(q))
    for j in range(len(q)):
        x = phi @ x + gam @ np.array([g_T[j], g_nb[j]])
        if floor_c is not None and x[0] < floor_c:
            x[0] = floor_c
        res[j] = x[0]
    return res


def trajectory(
    p: ZoneParams,
    house: HouseParams | None,
    t0_c: float,
    inp: Inputs,
    plan: Plan | None,
    minutes: float,
    scenario: Scenario,
) -> np.ndarray:
    """Room temperature at ``0, 5, …`` minutes up to ``minutes`` (rounded up to a whole
    step): ``ceil(minutes/5) + 1`` values, the first one ``t0_c``.

    ``plan`` ``None`` = **coast**: no heat (``u = 0``) over the whole horizon (unlike
    :func:`time_to_target`, where ``None`` means heating from now). ``k_n`` enters only
    with ``"neighbor"`` in ``p.terms``; an unknown ``inp.nb0`` is imputed as ``t0_c``.
    The companion node is used only when ``house`` is enabled, the exchange is used and
    ``scenario`` is not ``"frozen"``.
    """
    n = _rows(minutes)
    k_n, s, _ = room_terms(p)
    nb0 = inp.nb0
    if nb0 is None or not math.isfinite(nb0):  # unknown: frozen at the room temperature
        nb0 = float(t0_c)
    m = np.arange(n) * STEP_MIN
    out = np.array([inp.out(float(v)) for v in m], dtype=float)
    sun = (
        np.array([inp.sun(float(v)) for v in m], dtype=float)
        if (s > 0 and inp.sun is not None)
        else np.zeros(n)
    )
    d_rows = int(round(p.d_min / STEP_MIN))
    u = _plan_u(plan, n)
    h = inp.u_transit
    if d_rows and h is not None and len(h) == d_rows:
        q = lowpass(np.r_[np.asarray(h, dtype=float), u], p.tau_h_min, d_rows, STEP_MIN, q0=inp.q0)
        q = q[d_rows:]
    else:
        q = lowpass(u, p.tau_h_min, d_rows, STEP_MIN, q0=inp.q0)
    if n == 0:
        return np.array([float(t0_c)])
    coupled = house is not None and house.enabled and k_n > 0 and scenario in ("together", "alone")
    if coupled:
        assert house is not None
        q_h = q if scenario == "together" else np.zeros(n)
        T = _coupled(p, house, t0_c, nb0, q, q_h, out, sun, inp.floor_c)
    else:
        nb = np.full(n, float(nb0))
        T = room_rollout(p, float(t0_c), q, out, nb, sun, STEP_MIN, inp.floor_c)
    return np.r_[float(t0_c), T]


def crossing(traj: np.ndarray, target_c: float) -> float | None:
    """Minutes (linear between steps) of the first value ≥ ``target_c``."""
    hit = np.flatnonzero(traj >= target_c)
    if len(hit) == 0:
        return None
    k = int(hit[0])
    if k == 0:
        return 0.0
    lo, hi = float(traj[k - 1]), float(traj[k])
    return (k - 1 + (target_c - lo) / (hi - lo)) * STEP_MIN


def time_to_target(
    p: ZoneParams,
    house: HouseParams | None,
    t0_c: float,
    inp: Inputs,
    plan: Plan | None,
    scenario: Scenario,
    target_c: float,
    max_minutes: float,
) -> float | None:
    """Minutes from now until the simulated room reaches ``target_c`` under ``plan``;
    ``0.0`` when already there, ``None`` when not within ``max_minutes`` (the horizon
    cap) or when ``t0_c``, ``target_c`` or ``max_minutes`` is not finite.

    ``plan`` ``None`` = ``Plan(0.0)``: **heat at u = 1 from now** (unlike
    :func:`trajectory`, where ``None`` means coasting).
    """
    if not all(math.isfinite(float(v)) for v in (t0_c, target_c, max_minutes)):
        return None
    traj = trajectory(p, house, t0_c, inp, plan or Plan(0.0), max_minutes, scenario)
    hit = crossing(traj, target_c)
    return None if hit is None or hit > max_minutes else hit


def _at(traj: np.ndarray, minutes: float) -> float:
    return float(np.interp(minutes, np.arange(len(traj)) * STEP_MIN, traj))


def latest_start(
    p: ZoneParams,
    house: HouseParams | None,
    t0_c: float,
    inp: Inputs,
    scenario: Scenario,
    arrival_min: float,
    target_c: float,
    max_minutes: float,
) -> float | None:
    """Latest start (minutes from now) of full heating that still has the room at
    ``target_c`` at ``arrival_min``; the room coasts (not below the floor) until then.

    ``arrival_min`` when coasting already arrives warm enough; ``0.0`` when it should
    already have started (heating now still reaches the target within ``max_minutes``);
    ``None`` when unreachable — not reachable within ``max_minutes`` from now, or the
    heat needed before the arrival is longer than ``max_minutes`` — or when ``t0_c``,
    ``target_c``, ``arrival_min`` or ``max_minutes`` is not finite. An arrival in the
    past counts as now. Bisection over at
    most 10 simulations, resolution ≤ 3 minutes for a 720-minute cap; the returned start
    is on the side that reaches the target.
    """
    if not all(math.isfinite(float(v)) for v in (t0_c, target_c, arrival_min, max_minutes)):
        return None
    arrival = max(0.0, float(arrival_min))

    def ok(start: float) -> bool:
        traj = trajectory(p, house, t0_c, inp, Plan(start), arrival, scenario)
        return _at(traj, arrival) >= target_c

    lo, hi = max(0.0, arrival - float(max_minutes)), arrival
    if ok(hi):
        return hi
    if not ok(lo):
        if lo > 0.0:
            return None
        late = time_to_target(p, house, t0_c, inp, Plan(0.0), scenario, target_c, max_minutes)
        return None if late is None else 0.0
    for _ in range(BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo
