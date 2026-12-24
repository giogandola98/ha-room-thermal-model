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
    ``duty_h``: the siblings' recent duty while heating (0..1); under ``together`` the
    house signal is ``q_h = q·duty_h`` (:meth:`rtm_core.model.ZoneModel.sibling_duty`).
    """

    out: Callable[[float], float]
    nb0: float | None
    sun: Callable[[float], float] | None
    q0: float
    floor_c: float | None
    u_transit: tuple[float, ...] | None = None
    duty_h: float = 1.0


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
    phi, gam = step_matrices(p, house, STEP_MIN)  # x+ = Φ·x + Γ·g, Γ = ∫₀^dt e^{M s} ds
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


def step_matrices(
    p: ZoneParams, house: HouseParams, step_min: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(Φ, Γ)`` of the coupled room / rest-of-house update over ``step_min`` minutes:
    ``x+ = Φ·x + Γ·g`` with ``x = (T, T_nb)`` and the drives ``g`` held over the step."""
    k_n, _, _ = room_terms(p)
    M = np.array([[-(p.b_o + k_n), k_n], [house.k_z, -(house.b_h + house.k_z)]], dtype=float)
    dt = step_min / 60.0
    aug = np.zeros((4, 4))
    aug[:2, :2] = M * dt
    aug[:2, 2:] = np.eye(2) * dt
    E = _expm(aug)
    return E[:2, :2], E[:2, 2:]


def hourly_rollouts(
    p: ZoneParams,
    house: HouseParams | None,
    T0: np.ndarray,
    nb0: np.ndarray,
    q: np.ndarray,
    q_h: np.ndarray,
    out: np.ndarray,
    sun: np.ndarray,
) -> np.ndarray:
    """Room temperature after each 1-hour step of many runs at once (the companion
    node's held-out comparison, :func:`rtm_core.estimate.validate_house`): ``T0`` /
    ``nb0`` ``(runs,)``, inputs ``(runs, steps)`` held over each step; ``house`` ``None``
    = the neighbours frozen at ``nb0``, else ``T_nb`` simulated by the companion node
    with the house signal ``q_h`` (whatever ``house.enabled`` says: the comparison
    decides it). Returns ``(runs, steps)``."""
    k_n, _, _ = room_terms(p)
    drive = room_drive(p, q, out, sun)
    T = np.array(T0, dtype=float)
    res = np.empty(q.shape)
    if house is None:
        loss = p.b_o + k_n
        decay = math.exp(-loss)
        for j in range(q.shape[1]):
            teq = (p.b_o * out[:, j] + k_n * nb0 + drive[:, j]) / loss
            T = teq + (T - teq) * decay
            res[:, j] = T
        return res
    phi, gam = step_matrices(p, house, 60.0)
    nb = np.array(nb0, dtype=float)
    g_T = drive + p.b_o * out
    g_nb = house.a_h * q_h + house.c_h + house.b_h * out
    for j in range(q.shape[1]):
        T, nb = (
            phi[0, 0] * T + phi[0, 1] * nb + gam[0, 0] * g_T[:, j] + gam[0, 1] * g_nb[:, j],
            phi[1, 0] * T + phi[1, 1] * nb + gam[1, 0] * g_T[:, j] + gam[1, 1] * g_nb[:, j],
        )
        res[:, j] = T
    return res


def series(fn: Callable[[float], float], m: np.ndarray) -> np.ndarray:
    """``fn`` at the minutes ``m``, as an array: one vectorised call when ``fn`` takes an
    array (the model's outdoor curves do), else one call per value."""
    try:
        v = np.asarray(fn(m), dtype=float)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        v = None
    if v is not None and v.shape in ((), m.shape):
        return np.broadcast_to(v, m.shape).astype(float)
    return np.array([fn(float(x)) for x in m], dtype=float)


def _drivers(p: ZoneParams, inp: Inputs, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Outdoor and sun of the ``n`` steps (at the start of each step)."""
    _, s, _ = room_terms(p)
    m = np.arange(n) * STEP_MIN
    out = series(inp.out, m)
    sun = series(inp.sun, m) if (s > 0 and inp.sun is not None) else np.zeros(n)
    return out, sun


def _emitter(p: ZoneParams, inp: Inputs, u: np.ndarray, q0: float | None = None) -> np.ndarray:
    """Emitter state of the steps under the heat signal ``u``, from ``inp``'s state now
    (``q0`` overrides it: 0 for the response to ``u`` alone, without the transit)."""
    d_rows = int(round(p.d_min / STEP_MIN))
    if q0 is not None:
        return lowpass(u, p.tau_h_min, d_rows, STEP_MIN, q0=q0)
    h = inp.u_transit
    if d_rows and h is not None and len(h) == d_rows:
        q = lowpass(np.r_[np.asarray(h, dtype=float), u], p.tau_h_min, d_rows, STEP_MIN, q0=inp.q0)
        return q[d_rows:]
    return lowpass(u, p.tau_h_min, d_rows, STEP_MIN, q0=inp.q0)


def _coupled_used(p: ZoneParams, house: HouseParams | None, scenario: Scenario) -> bool:
    k_n, _, _ = room_terms(p)
    return house is not None and house.enabled and k_n > 0 and scenario in ("together", "alone")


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
    nb0 = inp.nb0
    if nb0 is None or not math.isfinite(nb0):  # unknown: frozen at the room temperature
        nb0 = float(t0_c)
    out, sun = _drivers(p, inp, n)
    q = _emitter(p, inp, _plan_u(plan, n))
    if n == 0:
        return np.array([float(t0_c)])
    if _coupled_used(p, house, scenario):
        assert house is not None
        q_h = q * inp.duty_h if scenario == "together" else np.zeros(n)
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
    past counts as now. Bisection (8 halvings of ``[arrival − max_minutes, arrival]``,
    resolution ≤ 3 minutes for a 720-minute cap); the returned start is on the side that
    reaches the target.

    Without the companion node every candidate of the bisection grid (257 starts) is
    simulated at once: the coast is simulated once, and each candidate's heat is the
    coast's emitter state plus the (linear, shift-invariant) response of the lag to the
    plan, rolled out from the coast state only over the rows from the earliest start.
    The bisection then reads the precomputed answers: the result is the one of a
    simulation per candidate, at a cost that does not grow with the arrival.
    """
    if not all(math.isfinite(float(v)) for v in (t0_c, target_c, arrival_min, max_minutes)):
        return None
    arrival = max(0.0, float(arrival_min))
    lo, hi = max(0.0, arrival - float(max_minutes)), arrival
    if _coupled_used(p, house, scenario):

        def ok(start: float) -> bool:
            traj = trajectory(p, house, t0_c, inp, Plan(start), arrival, scenario)
            return _at(traj, arrival) >= target_c

    else:
        base, span, last = lo, hi - lo, 2**BISECT_STEPS
        hits = _reaches(p, t0_c, inp, arrival, target_c, base + span * np.arange(last + 1) / last)

        def ok(start: float) -> bool:  # the bisection's points are on the grid
            return bool(hits[int(round((start - base) / span * last)) if span > 0 else 0])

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


def _reaches(
    p: ZoneParams,
    t0_c: float,
    inp: Inputs,
    arrival: float,
    target_c: float,
    starts: np.ndarray,
) -> np.ndarray:
    """Whether full heating from each of ``starts`` has the room at ``target_c`` at
    ``arrival`` (frozen neighbours): :func:`trajectory` per start, batched."""
    n = _rows(arrival)
    if n == 0:
        return np.full(len(starts), float(t0_c) >= target_c)
    nb0 = inp.nb0
    if nb0 is None or not math.isfinite(nb0):
        nb0 = float(t0_c)
    out, sun = _drivers(p, inp, n)
    nb = np.full(n, float(nb0))
    q_coast = _emitter(p, inp, np.zeros(n))
    coast = np.r_[
        float(t0_c), room_rollout(p, float(t0_c), q_coast, out, nb, sun, STEP_MIN, inp.floor_c)
    ]
    # response of the lag (from rest, delayed) to heat from row 0, and to row 0 alone
    step = _emitter(p, inp, np.ones(n), q0=0.0)
    pulse = _emitter(p, inp, np.r_[1.0, np.zeros(n - 1)], q0=0.0)
    r = np.floor(starts / STEP_MIN + 1e-12).astype(int)  # the row each start falls in
    part = np.clip((r * STEP_MIN + STEP_MIN - starts) / STEP_MIN, 0.0, 1.0)
    r0 = int(min(r.min(), n))  # rows before it coast for every start
    rows = np.arange(r0, n)
    lag = rows[None, :] - r[:, None]
    on = lag >= 0
    li = np.clip(lag, 0, n - 1)
    dq = np.where(on, step[li] - (1.0 - part[:, None]) * pulse[li], 0.0)
    q = q_coast[None, r0:] + dq
    k = len(starts)
    tail = room_rollout(
        p,
        np.full(k, coast[r0]),
        q,
        np.broadcast_to(out[r0:], q.shape),
        np.broadcast_to(nb[r0:], q.shape),
        np.broadcast_to(sun[r0:], q.shape),
        STEP_MIN,
        inp.floor_c,
    )
    # trajectory values n − 1 and n (the arrival lies between them)
    full = np.concatenate([np.broadcast_to(coast[: r0 + 1], (k, r0 + 1)), tail], axis=1)
    x = (arrival - (n - 1) * STEP_MIN) / STEP_MIN
    at = full[:, n - 1] + (full[:, n] - full[:, n - 1]) * x
    return at >= target_c
