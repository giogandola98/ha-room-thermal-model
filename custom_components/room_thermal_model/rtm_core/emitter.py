"""Emitter state: the heat a radiator or slab actually releases, from the heat signal.

``q`` is the first-order lag (time constant ``τ_h``) of the delivered heat signal ``u``
after a pure transport delay ``d`` (spec §3.1)::

    dq/dt = (u(t − d) − q) / τ_h

- :func:`lowpass`: ``q`` on the 5-minute grid; :func:`hourly_state`: the hour mean of ``q``
  from hourly means of ``u`` (archive rows).
- :func:`search_lag`: ``(τ_h, d)`` on a small grid per emitter type, scored by the 3-hour
  open-loop error over the ring's heating windows (spec §3.2).
- :func:`measured_dead_time`: per-cycle time to the first +0.1 K (cross-check / prior).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from .features import COLD_REF_C, RingPrep, prepare_ring
from .ring import FineRing
from .types import ZoneParams

TAINT_TAUS = 3.0  # after an unknown input the state is unknown for this many time constants


_BLOCK = 64


def _first_order(v: np.ndarray, alpha: float) -> np.ndarray:
    """``s_k = s_{k−1} + α·(v_k − s_{k−1})`` from ``s_{−1} = v_0``, vectorised in blocks of
    64 rows (a small lower-triangular matrix product per block, a short loop over the
    blocks for the carried state)."""
    m = len(v)
    beta = 1.0 - alpha
    nb = -(-m // _BLOCK)
    V = np.zeros(nb * _BLOCK)
    V[:m] = v
    V = V.reshape(nb, _BLOCK)
    i = np.arange(_BLOCK)
    lag = i[:, None] - i[None, :]
    L = np.where(lag >= 0, alpha * beta ** np.maximum(lag, 0), 0.0)
    C = V @ L.T  # C[b, i] = Σ_{j≤i} α β^{i−j} v_{bB+j}
    P = beta ** (i + 1.0)
    S = np.empty(nb)
    state = float(v[0])
    for b in range(nb):
        S[b] = state
        state = P[-1] * state + C[b, -1]
    return (C + S[:, None] * P[None, :]).reshape(-1)[:m]


def lowpass(u: np.ndarray, tau_min: float, d_rows: int, step_min: float = 5.0) -> np.ndarray:
    """Emitter state ``q`` on the row grid of ``u`` (one value per row, NaN = unknown).

    - ``tau_min`` ≤ 0: no lag, ``q = u``. Otherwise the exact discretisation of the
      first-order lag with ``u`` held over each row: ``q_k = q_{k−1} + α·(u_k − q_{k−1})``,
      ``α = 1 − exp(−step/τ)``; ``q_k`` is the state at the end of row ``k``.
    - An unknown input (NaN) makes that row NaN and, with a lag, the next
      ``ceil(3·τ/step)`` rows too (the state is not known again until the unknown heat has
      faded); the state is held across the unknown row. The initial state is the first
      known input, and the first ``ceil(3·τ/step)`` rows are NaN for the same reason.
    - ``d_rows`` > 0 shifts the result by that many rows (transport delay); the first
      ``d_rows`` rows are NaN (input before the start is unknown).
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 1:
        raise ValueError("lowpass: u must be one-dimensional")
    if d_rows < 0:
        raise ValueError("lowpass: d_rows must be >= 0")
    n = len(u)
    if tau_min <= 0:
        q = u.copy()
    else:
        alpha = 1.0 - math.exp(-step_min / tau_min)
        taint = math.ceil(TAINT_TAUS * tau_min / step_min - 1e-9)
        q = np.full(n, np.nan)
        known = np.isfinite(u)
        if known.any():
            # unknown rows do not update the state: filter the known rows only, then mark
            # the first ``taint`` known rows after an unknown one (or the start) unknown
            q[known] = _first_order(u[known], alpha)
            idx = np.arange(n)
            last_unknown = np.maximum.accumulate(np.where(known, -1, idx))
            q[idx - last_unknown <= taint] = np.nan
    if d_rows:
        out = np.full(n, np.nan)
        if d_rows < n:
            out[d_rows:] = q[: n - d_rows]
        return out
    return q


def hourly_state(u_mean: np.ndarray, tau_min: float, d_min: float) -> np.ndarray:
    """Hour mean of the emitter state from hourly means of ``u`` (consecutive hours).

    ``u`` is taken as constant inside each hour. The delay ``d`` shifts it by
    ``m = floor(d/60)`` whole hours plus a fraction ``f``: hour ``k`` then sees
    ``(1 − f)·u[k−m] + f·u[k−m−1]`` (exact for hour-constant ``u``). The lag uses the exact
    discretisation on the hour grid (:func:`lowpass`, ``step`` 60 min, same NaN rules) and
    returns the *mean* of the state over each hour, ``u + (s − u)·(τ/H)·(1 − e^{−H/τ})``
    with ``s`` the state at the start of the hour.
    """
    u = np.asarray(u_mean, dtype=float)
    if d_min < 0:
        raise ValueError("hourly_state: d_min must be >= 0")
    m, f = divmod(float(d_min) / 60.0, 1.0)
    m = int(m)
    n = len(u)
    ud = np.full(n, np.nan)
    if m < n:
        ud[m:] = u[: n - m]
    if f > 1e-9:
        prev = np.full(n, np.nan)
        if m + 1 < n:
            prev[m + 1 :] = u[: n - m - 1]
        ud = (1.0 - f) * ud + f * prev
    if tau_min <= 0:
        return ud
    end = lowpass(ud, tau_min, 0, step_min=60.0)
    start = np.r_[np.nan, end[:-1]]
    g = (tau_min / 60.0) * (1.0 - math.exp(-60.0 / tau_min))
    return ud + (start - ud) * g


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
HEATING_U = 0.05  # a 3-hour window is a heating window when some row has u above this


def _pick_lag(cands: Sequence[tuple[float, int]], scores: Sequence[float]) -> tuple[float, int]:
    """Walk ``cands`` in increasing lag: a candidate replaces the current best only when its
    score is at least 2 % lower. Non-finite scores never win; all non-finite → first."""
    best = None
    for i, sc in enumerate(scores):
        if not math.isfinite(sc):
            continue
        if best is None or sc <= (1.0 - LAG_WIN_REL) * scores[best]:
            best = i
    return cands[0] if best is None else cands[best]


def _open_loop(
    p: ZoneParams,
    q: np.ndarray,
    t: np.ndarray,
    out: np.ndarray,
    nb: np.ndarray | None,
    sun: np.ndarray | None,
    starts: np.ndarray,
    h_rows: int,
    step_min: float,
) -> tuple[float, int]:
    """Open-loop simulation from the measured ``t`` at each start row over ``h_rows`` rows.

    Room state ``T`` advances row by row with the exact exponential update of
    ``dT/dt = (a + a1·(T_ref − T_out))·q − b_o·(T − T_out) − k_n·(T − T_nb) + c + s·I_sun``,
    inputs held over each row (``q`` = the emitter state of the row, measured outdoor,
    neighbour and sun); the emitter state itself is the measured-effort :func:`lowpass`.
    Returns ``(sum of squared errors, number of points)`` against ``t`` at rows
    ``start+1 .. start+h_rows``. Starts with a non-finite needed input are skipped.
    """
    if len(starts) == 0:
        return 0.0, 0
    idx = starts[:, None] + np.arange(h_rows + 1)[None, :]
    T = t[starts].copy()
    dt = step_min / 60.0
    k_n = p.k_n if "neighbor" in p.terms else 0.0
    s = p.s if "solar" in p.terms else 0.0
    a1 = p.a1 if "cold_gain" in p.terms else 0.0
    loss = p.b_o + k_n
    decay = math.exp(-loss * dt)
    zero = np.zeros_like(out)
    nb_a = nb if (nb is not None and k_n > 0) else zero
    sun_a = sun if (sun is not None and s > 0) else zero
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


def search_lag(
    ring: FineRing,
    fit: Callable[[float, int], ZoneParams],
    emitter: EmitterKind,
    *,
    out: np.ndarray | None = None,
    nb: np.ndarray | None = None,
    sun: np.ndarray | None = None,
    prep: RingPrep | None = None,
) -> tuple[float, int]:
    """Emitter lag ``(τ_h min, d min)`` on the grid of ``emitter`` (:data:`LAG_GRIDS`).

    For every grid point ``fit(τ_h, d)`` returns the zone parameters fitted with that lag;
    each is scored by the open-loop error (:func:`_open_loop`, RMSE over 3 hours) from
    every 30-minute start on the ring whose 3 hours contain heat (``u`` > 0.05 in some
    row) and no excluded / window / glitch / throttled row. All candidates are scored on
    the same starts (those valid for every candidate's ``q``). Candidates are walked in
    increasing lag (``τ_h + d``, then ``d``) and a larger lag must be ≥ 2 % better than
    the best smaller one (:func:`_pick_lag`); an unreliable fit is never chosen. With no
    usable start or no reliable fit the smallest lag is returned.

    ``out`` / ``nb`` / ``sun``: per-row inputs (default: the ring's outdoor and
    neighbour columns, no sun). ``prep``: :func:`rtm_core.features.prepare_ring` of the
    ring, computed here when not given.
    """
    if emitter not in LAG_GRIDS:
        raise ValueError(f"unknown emitter type: {emitter!r}")
    taus, ds = LAG_GRIDS[emitter]
    cands = sorted(
        ((float(tau), int(d)) for tau in taus for d in ds), key=lambda c: (c[0] + c[1], c[1])
    )
    n = len(ring)
    step = ring.step_minutes
    h_rows = int(round(OPEN_LOOP_H * 60.0 / step))
    if n <= h_rows:
        return cands[0]
    u = np.array([np.nan if v is None else v for v in ring.effort], dtype=float)
    out_a = (
        np.array([np.nan if v is None else v for v in ring.outdoor], dtype=float)
        if out is None
        else np.asarray(out, dtype=float)
    )
    nb_a = (
        np.array([np.nan if v is None else v for v in ring.neighbor], dtype=float)
        if nb is None
        else np.asarray(nb, dtype=float)
    )
    sun_a = None if sun is None else np.asarray(sun, dtype=float)
    if prep is None:
        prep = prepare_ring(ring)
    t = np.where(prep.point_bad | prep.window | prep.throttled, np.nan, prep.t)
    qs = [lowpass(u, tau, int(round(d / step)), step) for tau, d in cands]
    stride = max(1, int(round(OPEN_LOOP_STRIDE_MIN / step)))
    starts = np.arange(0, n - h_rows, stride)
    idx = starts[:, None] + np.arange(h_rows)[None, :]
    heat = (np.nan_to_num(u)[idx] > HEATING_U).any(axis=1)
    known = np.isfinite(t[starts])
    for q in qs:
        known &= np.isfinite(q[idx]).all(axis=1)
    starts = starts[heat & known]
    scores: list[float] = []
    for (tau, d), q in zip(cands, qs, strict=True):
        p = fit(tau, d)
        if not p.reliable:
            scores.append(math.inf)
            continue
        sse, cnt = _open_loop(p, q, t, out_a, nb_a, sun_a, starts, h_rows, step)
        scores.append(math.sqrt(sse / cnt) if cnt else math.inf)
    return _pick_lag(cands, scores)


# ----- measured dead time -------------------------------------------------------------
DEAD_RISE_K = 0.1  # first rise above the pre-start trend that counts as "heat arrived"
DEAD_PRE_MIN = 30.0  # pre-start detrending window
DEAD_CYCLES = 6  # median over the last cycles
DEAD_MIN_CYCLES = 3
DEAD_MAX_MIN = 480.0
ON_U = 0.5


def measured_dead_time(ring: FineRing) -> float | None:
    """Median over the last 6 heat-up cycles of the time from switch-on to the first
    reading +0.1 K above the pre-start trend (SmartPI), in minutes; ``None`` with fewer
    than 3 measurable cycles.

    A cycle starts at a row with ``u ≥ 0.5`` after 30 minutes of ``u < 0.5``; the trend is
    the least-squares line through the reported (staircase, not interpolated: the
    interpolation would anticipate the next step) indoor values of those 30 minutes and
    the start row, extrapolated. The scan stops at a missing or excluded reading, at a
    window opening or after 480 minutes; a cycle without a +0.1 K rise is not counted.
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
