"""Emitter state: the heat a radiator or slab actually releases, from the heat signal.

``q`` is the first-order lag (time constant ``τ_h``) of the delivered heat signal ``u``
after a pure transport delay ``d`` (spec §3.1)::

    dq/dt = (u(t − d) − q) / τ_h

- :func:`rtm_core.lag.lowpass` (re-exported here): ``q`` on the 5-minute grid.
- :func:`open_loop_data` / :func:`open_loop_sse`: the 3-hour open-loop score shared by the
  lag search and model selection (:func:`rtm_core.estimate.select_model`).
- :func:`search_lag`: ``(τ_h, d)`` on a small grid per emitter type, scored by the 3-hour
  open-loop error over the ring's heating windows (spec §3.2).
- :func:`measured_dead_time`: per-cycle time to the first +0.1 K (cross-check / prior).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import numpy as np

from .features import COLD_REF_C, RingPrep, nan_array, prepare_ring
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
    some row of the 3 hours, known measured ``T`` at the start).

    A start is kept only when every ``q`` in ``qs`` is known over its 3 hours and, for each
    input named in ``require`` (``"neighbor"`` → ``nb``, ``"solar"`` → ``sun``), that input
    too: scores of different lags or term sets then compare the same starts.
    ``out`` / ``nb`` default to the ring's outdoor / neighbour columns; ``prep`` to
    :func:`rtm_core.features.prepare_ring`.
    """
    n = len(ring)
    step = ring.step_minutes
    h_rows = int(round(OPEN_LOOP_H * 60.0 / step))
    out_a = nan_array(ring.outdoor) if out is None else np.asarray(out, dtype=float)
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
    for q in qs:
        keep &= np.isfinite(np.asarray(q)[idx]).all(axis=1)
    for name, arr in (("neighbor", nb_a), ("solar", sun_a)):
        if name in require:
            keep &= np.isfinite(arr[idx]).all(axis=1) if arr is not None else np.zeros_like(keep)
    starts = starts[keep]
    return OpenLoopData(
        t, out_a, nb_a, sun_a, starts, ring.start_ts + starts * ring.step_s, h_rows, step
    )


def open_loop_sse(
    p: ZoneParams, q: np.ndarray, data: OpenLoopData, starts: np.ndarray | None = None
) -> tuple[float, int]:
    """Open-loop simulation from the measured ``T`` at each start over ``data.h_rows`` rows.

    Room state ``T`` advances row by row with the exact exponential update of
    ``dT/dt = (a + a1·(T_ref − T_out))·q − b_o·(T − T_out) − k_n·(T − T_nb) + c + s·I_sun``
    (only the terms in ``p.terms``), inputs held over each row (``q`` = the emitter state
    of the row, the measured-effort :func:`lowpass`; measured outdoor, neighbour, sun).
    Returns ``(sum of squared errors, number of points)`` against the measured ``T`` at
    rows ``start+1 .. start+h_rows``. Runs with a non-finite needed value are skipped.
    ``starts`` defaults to ``data.starts``.
    """
    starts = data.starts if starts is None else starts
    h_rows = data.h_rows
    if len(starts) == 0:
        return 0.0, 0
    t, out = data.t, data.out
    idx = starts[:, None] + np.arange(h_rows + 1)[None, :]
    T = t[starts].copy()
    dt = data.step_min / 60.0
    k_n = p.k_n if "neighbor" in p.terms else 0.0
    s = p.s if "solar" in p.terms else 0.0
    a1 = p.a1 if "cold_gain" in p.terms else 0.0
    loss = p.b_o + k_n
    decay = math.exp(-loss * dt)
    zero = np.zeros_like(out)
    nb_a = data.nb if (data.nb is not None and k_n > 0) else zero
    sun_a = data.sun if (data.sun is not None and s > 0) else zero
    ok = np.isfinite(t[idx]).all(axis=1)
    for arr in (q, out, nb_a, sun_a):
        ok &= np.isfinite(arr[idx[:, :-1]]).all(axis=1)
    idx, T = idx[ok], T[ok]
    sse = 0.0
    for j in range(h_rows):
        r = idx[:, j]
        o = out[r]
        drive = (p.a + a1 * (COLD_REF_C - o)) * q[r] + p.c + s * sun_a[r]
        if loss > 0:
            teq = (p.b_o * o + k_n * nb_a[r] + drive) / loss
            T = teq + (T - teq) * decay
        else:
            T = T + (drive - p.b_o * (T - o)) * dt
        sse += float(((T - t[idx[:, j + 1]]) ** 2).sum())
    return sse, int(ok.sum()) * h_rows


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
        scores.append(math.sqrt(sse / cnt) if cnt else math.inf)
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
