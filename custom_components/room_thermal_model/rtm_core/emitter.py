"""Emitter state: the heat a radiator or slab actually releases, from the heat signal.

``q`` is the first-order lag (time constant ``τ_h``) of the delivered heat signal ``u``
after a pure transport delay ``d`` (spec §3.1)::

    dq/dt = (u(t − d) − q) / τ_h

- :func:`rtm_core.lag.lowpass` (re-exported here): ``q`` on the 5-minute grid.
- :func:`open_loop_data` / :func:`open_loop_sse`: the 3-hour open-loop score shared by the
  lag search and model selection (:func:`rtm_core.estimate.select_model`).
- :func:`room_rollout`: the room update of that score, also the forward simulator's
  (:mod:`rtm_core.simulate`), so that both are one implementation of the dynamics.
- :func:`search_lag`: ``(τ_h, d)`` on a small grid per emitter type, scored by the 3-hour
  open-loop error over the ring's heating windows (spec §3.2).
- :func:`measured_dead_time`: per-cycle time to the first +0.1 K (cross-check / prior).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import numpy as np

from .features import COLD_REF_C, RingPrep, Windows, nan_array, prepare_ring
from .lag import lowpass
from .ring import FineRing
from .types import ZoneParams

# ----- lag search ---------------------------------------------------------------------
EmitterKind = Literal["radiator", "convector", "floor"]
# (τ_h grid, d grid) in minutes per emitter type (spec §3.1 ranges)
LAG_GRIDS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "radiator": ((0, 15, 30, 60), (0, 10, 20)),
    "convector": ((0, 10), (0, 5, 10)),
    "floor": ((30, 60, 120, 240, 360), (0, 30, 60, 120, 180)),
}
LAG_WIN_REL = 0.02  # a larger lag must lower the open-loop error by 2 %
OPEN_LOOP_H = 3.0  # horizon of the open-loop score
OPEN_LOOP_STRIDE_MIN = 30.0  # one open-loop run every 30 minutes
HEATING_U = 0.05  # a 3-hour run sees heat when some row has u above this (see the heating
# thresholds note in rtm_core.estimate)


def _pick_lag(
    cands: Sequence[tuple[float, int]],
    scores: Sequence[float],
    incumbent: tuple[float, int] | None = None,
) -> tuple[float, int] | None:
    """Walk ``cands`` in increasing lag: a candidate replaces the current best only when its
    score is at least 2 % lower. Non-finite scores never win.

    Hysteresis: when ``incumbent`` (the lag in use) is a candidate with a finite score,
    the winner must also be ≥ 2 % better than the incumbent, else the incumbent stays.
    No finite score at all: no evidence, the incumbent is returned (``None`` without one).
    """
    best = None
    for i, sc in enumerate(scores):
        if not math.isfinite(sc):
            continue
        if best is None or sc <= (1.0 - LAG_WIN_REL) * scores[best]:
            best = i
    if best is None:
        return incumbent
    if incumbent is not None and incumbent in cands:
        inc = scores[list(cands).index(incumbent)]
        if math.isfinite(inc) and scores[best] > (1.0 - LAG_WIN_REL) * inc:
            return incumbent
    return cands[best]


class OpenLoopData(NamedTuple):
    """Ring inputs of the 3-hour open-loop score (:func:`open_loop_sse`).

    ``t`` = measured indoor (interpolated staircase, NaN on missing / excluded / window /
    glitch / throttled rows), ``out`` / ``nb`` / ``sun`` per-row inputs (``nb``, ``sun``
    may be ``None``), ``starts`` = rows the runs start from (every 30 minutes, heat in the
    3 hours, known ``t`` at the start), ``start_ts`` their epoch seconds, ``h_rows`` the
    horizon in rows, ``step_min`` the row length.
    """

    t: np.ndarray
    out: np.ndarray
    nb: np.ndarray | None
    sun: np.ndarray | None
    starts: np.ndarray
    start_ts: np.ndarray
    h_rows: int
    step_min: float


def open_loop_data(
    ring: FineRing,
    *,
    out: np.ndarray | None = None,
    nb: np.ndarray | None = None,
    sun: np.ndarray | None = None,
    prep: RingPrep | None = None,
    qs: Sequence[np.ndarray] = (),
    require: Sequence[str] = (),
) -> OpenLoopData:
    """:class:`OpenLoopData` of ``ring``: heating starts every 30 minutes (``u`` > 0.05 in
    some row of the 3 hours, known measured ``T`` at the start, no window opening in the
    3 hours).

    A start is kept only when every ``q`` in ``qs`` is known over its 3 hours and, for each
    input named in ``require`` (``"neighbor"`` → ``nb``, ``"solar"`` → ``sun``), that input
    too: scores of different lags or term sets then compare the same starts.
    ``out`` / ``nb`` default to the ring's outdoor (sensor, else weather) / neighbour
    columns; ``prep`` to
    :func:`rtm_core.features.prepare_ring`.
    """
    n = len(ring)
    step = ring.step_minutes
    h_rows = int(round(OPEN_LOOP_H * 60.0 / step))
    if out is None:  # the raw sensor, else the weather (callers pass the mode's outdoor)
        s_a, w_a = nan_array(ring.outdoor), nan_array(ring.weather)
        out_a = np.where(np.isfinite(s_a), s_a, w_a)
    else:
        out_a = np.asarray(out, dtype=float)
    nb_a = nan_array(ring.neighbor) if nb is None else np.asarray(nb, dtype=float)
    sun_a = None if sun is None else np.asarray(sun, dtype=float)
    if prep is None:
        prep = prepare_ring(ring)
    t = np.where(prep.point_bad | prep.window | prep.throttled, np.nan, prep.t)
    empty = np.zeros(0, dtype=np.int64)
    if n <= h_rows or ring.start_ts is None:
        return OpenLoopData(t, out_a, nb_a, sun_a, empty, empty.astype(float), h_rows, step)
    u = nan_array(ring.effort)
    stride = max(1, int(round(OPEN_LOOP_STRIDE_MIN / step)))
    starts = np.arange(0, n - h_rows, stride)
    idx = starts[:, None] + np.arange(h_rows)[None, :]
    keep = (np.nan_to_num(u)[idx] > HEATING_U).any(axis=1) & np.isfinite(t[starts])
    # a window opening inside the 3 hours: its loss is not modelled, the rest of the
    # trajectory would carry it
    keep &= ~np.asarray(prep.window, dtype=bool)[idx].any(axis=1)
    for q in qs:
        keep &= np.isfinite(np.asarray(q)[idx]).all(axis=1)
    for name, arr in (("neighbor", nb_a), ("solar", sun_a)):
        if name in require:
            keep &= np.isfinite(arr[idx]).all(axis=1) if arr is not None else np.zeros_like(keep)
    starts = starts[keep]
    return OpenLoopData(
        t, out_a, nb_a, sun_a, starts, ring.start_ts + starts * ring.step_s, h_rows, step
    )


def room_terms(p: ZoneParams) -> tuple[float, float, float]:
    """``(k_n, s, a1)`` as they drive the dynamics: a coefficient whose term is not in
    ``p.terms`` is 0 (the :class:`ZoneParams` invariant; a retained ``k_n`` of a dead
    neighbour never enters a prediction)."""
    k_n = p.k_n if "neighbor" in p.terms else 0.0
    s = p.s if "solar" in p.terms else 0.0
    a1 = p.a1 if "cold_gain" in p.terms else 0.0
    return k_n, s, a1


def room_drive(p: ZoneParams, q: np.ndarray, out: np.ndarray, sun: np.ndarray) -> np.ndarray:
    """Heat input of the room equation without the losses, K/h:
    ``(a + a1·(T_ref − T_out))·q + c + s·I_sun`` (only the terms in ``p.terms``). Shared
    by :func:`room_rollout` and the coupled update of :mod:`rtm_core.simulate`."""
    _, s, a1 = room_terms(p)
    return (p.a + a1 * (COLD_REF_C - out)) * q + p.c + s * sun


def room_rollout(
    p: ZoneParams,
    T0: np.ndarray | float,
    q: np.ndarray,
    out: np.ndarray,
    nb: np.ndarray | None,
    sun: np.ndarray | None,
    step_min: float,
    floor_c: float | None = None,
) -> np.ndarray:
    """Room temperature after each row, from ``T0``: the room dynamics of the open-loop
    score (:func:`open_loop_sse`) and of the forward simulator (:mod:`rtm_core.simulate`)
    with the neighbour mean given (measured, or frozen).

    Exact exponential update of
    ``dT/dt = (a + a1·(T_ref − T_out))·q − b_o·(T − T_out) − k_n·(T − T_nb) + c + s·I_sun``
    (only the terms in ``p.terms``, :func:`room_terms`) with the inputs held over each
    row. ``q`` / ``out`` / ``nb`` / ``sun`` are ``(runs, rows)`` (or ``(rows,)`` for one
    run, then ``T0`` is a scalar); ``nb`` / ``sun`` may be ``None`` only when their term
    is not used. ``floor_c``: the room is held at or above it (setback floor). Returns
    ``(runs, rows)`` (``(rows,)`` for one run).
    """
    q = np.asarray(q, dtype=float)
    one = q.ndim == 1
    q2 = q[None, :] if one else q
    out2 = np.asarray(out, dtype=float).reshape(q2.shape)
    k_n, s, _ = room_terms(p)
    zero = np.zeros_like(q2)
    nb2 = np.asarray(nb, dtype=float).reshape(q2.shape) if k_n > 0 else zero
    sun2 = np.asarray(sun, dtype=float).reshape(q2.shape) if s > 0 else zero
    T = np.array(T0, dtype=float).reshape(-1).copy()
    dt = step_min / 60.0
    loss = p.b_o + k_n
    decay = math.exp(-loss * dt)
    if one and loss > 0:  # one run (the forward simulator): a vectorised scan
        drive = room_drive(p, q, out2[0], sun2[0])
        teq = (p.b_o * out2[0] + k_n * nb2[0] + drive) / loss
        return _scan(float(T[0]), teq, decay, floor_c)
    res = np.empty_like(q2)
    for j in range(q2.shape[1]):
        o = out2[:, j]
        drive = room_drive(p, q2[:, j], o, sun2[:, j])
        if loss > 0:
            teq = (p.b_o * o + k_n * nb2[:, j] + drive) / loss
            T = teq + (T - teq) * decay
        else:
            T = T + (drive - p.b_o * (T - o)) * dt
        if floor_c is not None:
            T = np.maximum(T, floor_c)
        res[:, j] = T
    return res[0] if one else res


SCAN_BLOCK_EXP = 10.0  # e^10: the block's powers of 1/decay stay well inside float range


def _scan(T0: float, teq: np.ndarray, decay: float, floor_c: float | None) -> np.ndarray:
    """``T_j = teq_j + (T_{j−1} − teq_j)·decay`` (held at or above ``floor_c``) for every
    ``j``, without a Python loop per row: in closed form over blocks
    (``T_k = d^k·(T_0 + (1 − d)·Σ_{i ≤ k} d^{−i}·teq_i)``); a floor contact restarts the
    scan from the floor at the first row the room leaves it (``teq > floor``)."""
    n = len(teq)
    res = np.empty(n)
    log_inv = -math.log(decay) if decay > 0 else math.inf
    block = n if log_inv <= 0 else max(1, min(n, int(SCAN_BLOCK_EXP / log_inv)))
    j, x = 0, float(T0)
    while j < n:
        e = min(n, j + block)
        k = np.arange(1, e - j + 1, dtype=float)
        if block > 1:
            pw = decay**k
            seg = pw * (x + (1.0 - decay) * np.cumsum(teq[j:e] / pw))
        else:
            seg = np.array([teq[j] + (x - teq[j]) * decay])
        if floor_c is not None and seg.min() < floor_c:
            i = int(np.argmax(seg < floor_c))
            res[j : j + i] = seg[:i]
            j += i
            # at the floor until the drive lifts the room above it
            up = np.flatnonzero(teq[j:] > floor_c)
            stay = len(teq) - j if len(up) == 0 else int(up[0])
            stay = max(stay, 1)
            res[j : j + stay] = floor_c
            j += stay
            x = float(floor_c)
            continue
        res[j:e] = seg
        j, x = e, float(seg[-1])
    return res


def open_loop_sse(
    p: ZoneParams, q: np.ndarray, data: OpenLoopData, starts: np.ndarray | None = None
) -> tuple[float, int]:
    """Open-loop simulation from the measured ``T`` at each start over ``data.h_rows`` rows.

    Room state ``T`` advances row by row with :func:`room_rollout` (exact exponential
    update, inputs held over each row: ``q`` = the emitter state of the row, the
    measured-effort :func:`lowpass`; measured outdoor, neighbour, sun; only the terms in
    ``p.terms``). Returns ``(sum of squared errors, number of points)`` against the
    measured ``T`` at rows ``start+1 .. start+h_rows``, each run up to its first
    non-finite measured ``T``; runs with a non-finite input are skipped. ``starts``
    defaults to ``data.starts``.
    """
    starts = data.starts if starts is None else starts
    h_rows = data.h_rows
    if len(starts) == 0:
        return 0.0, 0
    t, out = data.t, data.out
    idx = starts[:, None] + np.arange(h_rows + 1)[None, :]
    k_n, s, _ = room_terms(p)
    zero = np.zeros_like(out)
    nb_a = data.nb if (data.nb is not None and k_n > 0) else zero
    sun_a = data.sun if (data.sun is not None and s > 0) else zero
    ok = np.isfinite(t[idx[:, 0]])
    for arr in (q, out, nb_a, sun_a):
        ok &= np.isfinite(arr[idx[:, :-1]]).all(axis=1)
    idx = idx[ok]
    if not len(idx):
        return 0.0, 0
    rows = idx[:, :-1]
    T = room_rollout(p, t[idx[:, 0]], q[rows], out[rows], nb_a[rows], sun_a[rows], data.step_min)
    # each run is scored up to its first unusable measured T (missing, excluded, window,
    # throttled): the rows after it are not the free response the simulation describes.
    # Requiring complete runs instead leaves a room that regulates at a setpoint nearly
    # every time it heats (eco → comfort on a valve) without any score.
    meas = t[idx[:, 1:]]
    valid = np.cumprod(np.isfinite(meas), axis=1).astype(bool)
    err = np.where(valid, T - np.nan_to_num(meas), 0.0)
    return float((err**2).sum()), int(valid.sum())


def window_residuals(p: ZoneParams, windows: Windows) -> tuple[np.ndarray, np.ndarray]:
    """Residuals ``y − predicted`` of the windows' temperature change under the integral
    balance of ``p`` (``a·Iq − b_o·Iout − k_n·Inb + c·hours + s·Isun + a1·Iq_cold``,
    only the terms in ``p.terms``) and the windows' weights, with the weight set to 0
    where a needed value is not finite. Shared by :func:`window_sse` and the seasonal
    day levels of :class:`rtm_core.model.ZoneModel`."""
    k_n, s, a1 = room_terms(p)
    pred = p.a * windows.Iq - p.b_o * windows.Iout + p.c * windows.hours
    if k_n > 0:
        pred = pred - k_n * windows.Inb
    if s > 0:
        pred = pred + s * windows.Isun
    if a1 > 0:
        pred = pred + a1 * windows.Iq_cold
    e = np.asarray(windows.y, dtype=float) - pred
    w = np.asarray(windows.w, dtype=float)
    ok = np.isfinite(e) & np.isfinite(w) & (w > 0)
    return np.where(ok, e, 0.0), np.where(ok, w, 0.0)


def window_sse(p: ZoneParams, windows: Windows) -> tuple[float, float]:
    """Weighted squared error of the windows' temperature change predicted by the
    integral balance of ``p`` (:func:`window_residuals`): ``(Σ w·e², Σ w)`` over the
    windows with every needed value finite. Used by :func:`search_lag` to score archive
    hours, which have no 5-minute rows for an open-loop run."""
    e, w = window_residuals(p, windows)
    return float((w * e**2).sum()), float(w.sum())


def lag_candidates(emitter: EmitterKind) -> list[tuple[float, int]]:
    """The grid of ``emitter`` in increasing lag (``τ_h + d``, then ``d``)."""
    if emitter not in LAG_GRIDS:
        raise ValueError(f"unknown emitter type: {emitter!r}")
    taus, ds = LAG_GRIDS[emitter]
    return sorted(
        ((float(tau), int(d)) for tau in taus for d in ds), key=lambda c: (c[0] + c[1], c[1])
    )


def search_lag(
    ring: FineRing,
    fit: Callable[[float, int], ZoneParams],
    emitter: EmitterKind,
    *,
    out: np.ndarray | None = None,
    nb: np.ndarray | None = None,
    sun: np.ndarray | None = None,
    prep: RingPrep | None = None,
    incumbent: tuple[float, int] | None = None,
    archive: Callable[[float, int], Windows] | None = None,
) -> tuple[float, int] | None:
    """Emitter lag ``(τ_h min, d min)`` on the grid of ``emitter`` (:data:`LAG_GRIDS`).

    For every grid point ``fit(τ_h, d)`` returns the zone parameters fitted with that lag;
    each is scored by the 3-hour open-loop RMSE (:func:`open_loop_sse`) from the ring's
    heating starts (:func:`open_loop_data`), the same starts for every candidate (those
    where every candidate's ``q`` is known). Candidates are walked in increasing lag and a
    larger lag must be ≥ 2 % better than the best smaller one; a fit that is unreliable
    for a data reason (too few windows, no heating contrast) is never chosen, an
    implausible one is scored (the term that makes it plausible is chosen afterwards).
    ``incumbent`` (the lag in use) is kept unless the winner is ≥ 2 % better than it too
    (hysteresis: near-ties on a slab, e.g. (120, 60) vs (240, 30) within 1–4 %,
    must not flip the lag at every refit). No usable start or no reliable fit: no
    evidence, the incumbent is returned, or ``None`` without one.

    ``out`` / ``nb`` / ``sun``: per-row inputs (default: the ring's outdoor and
    neighbour columns, no sun). ``prep``: :func:`rtm_core.features.prepare_ring` of the
    ring, computed here when not given.

    ``archive(τ_h, d)``: the archive windows at that lag (recomputed ``q`` with its
    error-bounded weights, :func:`rtm_core.features.windows_from_archive`). Their
    weighted squared error of the hourly temperature change (:func:`window_sse`) joins
    the ring's open-loop squared errors: the score is then
    ``sqrt((SSE_ring + Σw·e²) / (n_ring + Σw))``. A 14-day ring alone cannot tell
    close radiator lags apart (the coupled synthetic room lands on (0, 10) for (0, 20)).
    """
    cands = lag_candidates(emitter)
    inc = None if incumbent is None else (float(incumbent[0]), int(incumbent[1]))
    u = nan_array(ring.effort)
    step = ring.step_minutes
    qs = [lowpass(u, tau, int(round(d / step)), step) for tau, d in cands]
    data = open_loop_data(ring, out=out, nb=nb, sun=sun, prep=prep, qs=qs)
    if len(data.starts) == 0:
        return inc
    scores: list[float] = []
    for (tau, d), q in zip(cands, qs, strict=True):
        p = fit(tau, d)
        # an implausible fit is still scored (same rule as select_terms): the base model
        # of a room coupled to its neighbours is implausible at the true lag (the exchange
        # sits in c, b_o alone gives a rise ~85 K) and must not lose to a wrong lag
        if not p.reliable and p.reason != "implausible":
            scores.append(math.inf)
            continue
        sse, cnt = open_loop_sse(p, q, data)
        n = float(cnt)
        if archive is not None:
            a_sse, a_w = window_sse(p, archive(tau, d))
            sse, n = sse + a_sse, n + a_w
        scores.append(math.sqrt(sse / n) if cnt and n > 0 else math.inf)
    return _pick_lag(cands, scores, inc)


# ----- measured dead time -------------------------------------------------------------
DEAD_RISE_K = 0.1  # first rise above the pre-start trend that counts as "heat arrived"
DEAD_PRE_MIN = 30.0  # pre-start detrending window
DEAD_CYCLES = 6  # median over the last cycles
DEAD_MIN_CYCLES = 3
DEAD_MAX_MIN = 480.0
ON_U = 0.5  # a dead-time cycle starts at u >= 0.5 (heating thresholds: rtm_core.estimate)


def measured_dead_time(ring: FineRing) -> float | None:
    """Median over the last 6 heat-up cycles of the time from switch-on to the first
    reading +0.1 K above the pre-start trend (SmartPI), in minutes; ``None`` with fewer
    than 3 measurable cycles.

    A cycle starts at a row with ``u ≥ 0.5`` after 30 minutes of ``u < 0.5``; the trend is
    the least-squares line through the reported (staircase, not interpolated: the
    interpolation would anticipate the next step) indoor values of those 30 minutes and
    the start row, extrapolated. The scan stops at a missing or excluded reading, at a
    window opening or after 480 minutes; a cycle without a +0.1 K rise is not counted.

    Not used by the estimator yet: a cross-check of ``d`` for diagnostics, unused until
    the facade (spec §3.4, Phase 3) exposes it there.
    """
    n = len(ring)
    step = ring.step_minutes
    pre = int(round(DEAD_PRE_MIN / step))
    max_scan = int(round(DEAD_MAX_MIN / step))
    u = np.array([np.nan if v is None else v for v in ring.effort], dtype=float)
    t = np.array([np.nan if v is None else v for v in ring.indoor], dtype=float)
    bad = np.array(ring.excluded, dtype=bool) | np.array(ring.window, dtype=bool)
    t[bad] = np.nan
    on = u >= ON_U
    off = u < ON_U  # NaN is neither
    found: list[float] = []
    x = np.arange(-pre, 1, dtype=float)
    for k in range(pre, n):
        if not on[k] or not off[k - pre : k].all():
            continue
        seg = t[k - pre : k + 1]
        if not np.isfinite(seg).all():
            continue
        slope, icpt = np.polyfit(x, seg, 1)
        for j in range(k + 1, min(n, k + max_scan + 1)):
            if not math.isfinite(t[j]):
                break
            if t[j] - (icpt + slope * (j - k)) >= DEAD_RISE_K - 1e-9:
                found.append((j - k) * step)
                break
    if len(found) < DEAD_MIN_CYCLES:
        return None
    return float(np.median(found[-DEAD_CYCLES:]))
