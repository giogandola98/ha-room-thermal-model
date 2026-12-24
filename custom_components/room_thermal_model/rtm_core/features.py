"""Per-row feature helpers on the fine ring: staircase interpolation and row masks.

- :func:`interpolate_steps`: linear interpolation of the indoor staircase.
- :func:`throttle_mask`: rows whose reported effort is not the heat delivered (valve
  throttling near the setpoint, derived from :func:`rtm_core.episodes.learning_effort`
  and checked against the room's climbs by :func:`band_throttles`).
- :func:`glitch_mask`: isolated indoor jumps that revert within two rows.
- :func:`ineffective_mask` (part of the throttle mask): heating runs without effect.
- :func:`window_drop_mask`: unflagged window openings (a fast fall), the facade's guard
  (:func:`archive_window_mask`: the same for archive hours)
  until the open-window detector (spec §3.5).
- :func:`windows_from_ring` / :func:`windows_from_archive`: integral heat-balance windows
  (spec §3.2) for :func:`rtm_core.estimate.fit_zone`; :func:`archive_weights`.
- :func:`neighbor_mean` / :func:`neighbor_offsets`: the mean of the neighbours that are
  valid, each de-biased by its long-run offset (spec §3.5), live and in the back-fill.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from .episodes import heat_runs, learning_effort
from .lag import hourly_state, lowpass
from .ring import FineRing
from .types import F_EXCLUDED, F_GLITCH, F_THROTTLE, F_WINDOW

GLITCH_JUMP_K = 1.5  # an isolated jump larger than this between consecutive rows is a glitch
MAX_INTERP_HOURS = 3.0  # longest plateau bridged by the change-point interpolation
GLITCH_MAX_ROWS = 2  # ...if the value is back within GLITCH_JUMP_K of the baseline by then
INEFFECTIVE_ROWS = 36  # 3 h of reported heating ...
INEFFECTIVE_BELOW_K = 1.5  # ... starting this far below the setpoint ...
INEFFECTIVE_SHARE = 0.4  # ... rising less than this share of the room's own climbs
FULL_EFFORT_ON = 0.99  # reported full heat
BAND_RATE_SHARE = 0.6  # the setpoint band throttles when the climb slows below this share
BAND_MIN_ROWS = 72  # full-heat rows (6 h) needed inside and outside the band to tell
DROP_K = 0.6  # window-drop guard: a fall of this much ...
DROP_ROWS = 3  # ... within this many rows (15 min) ...
DROP_REL = 1.5  # ... and by more than this × the room's 99th-percentile 15-minute fall
DROP_HOLD_ROWS = 24  # rows marked after the lowest point (2 h)
ARCHIVE_DROP_HOLD_H = 2  # archive hours marked after an hour with a suspected opening
ARCHIVE_DROP_MIN_HOURS = 48  # hours needed for the room's own percentile
COLD_REF_C = 20.0  # T_ref of the cold-gain term a1·q·(T_ref − T_out) (spec §3.1)
ARCHIVE_HALF_LIFE_D = 60.0  # archive weight max(floor, 0.5^(age / half-life))
ARCHIVE_WEIGHT_FLOOR = 0.15
ARCHIVE_DROP_FLAGS = F_EXCLUDED | F_WINDOW | F_GLITCH  # F_THROTTLE: kept, marked throttled
HOUR_S = 3600
SWITCH_DQ = 0.05  # a row-to-row change of q larger than this is a heat switch
SWITCH_WEIGHT = 0.2  # weight of a ring window that contains a heat switch
SWITCH_HOUR_U = (0.05, 0.95)  # archive hour with u_mean strictly inside: a switch inside
# recomputed-q error scale, weight 1 / (1 + (err / σ_q)²) of a recomputed archive hour
# (err = recompute_error). Fixed, not tuned per room: chosen so that about half of the
# recomputed heating evidence survives on radiator rooms (synthetic radiator, 14-day ring
# + 730-day recomputed archive: 41-48 % at the lag found, seeds 1-3, just under the 50 %
# aimed at). The neighbour exchange, which needs the sub-hour timing, is not fitted on
# the archive at all (rtm_core.estimate.fit_zone), so this weight only has to keep a,
# b_o, c, s, a1 honest.
RECOMPUTE_SIGMA_Q = 0.15
_SUB = 12  # 5-minute rows per hour (recompute error bound)
_SUB_MIN = 60.0 / _SUB
# (heating thresholds: see the note in rtm_core.estimate)


def interpolate_steps(
    indoor: list[float | None],
    excluded: list[bool],
    max_rows: int,
    max_jump: float,
) -> list[float | None]:
    """Linear interpolation of the indoor staircase between consecutive change points.

    A change point is a row whose value differs from the previous row. Between two change
    points ``p < q`` the rows are replaced by the straight line from ``indoor[p]`` to
    ``indoor[q]`` when the stretch has no missing/excluded row, ``q − p ≤ max_rows`` and
    the jump is at most ``max_jump`` (a larger jump is a glitch: leaving it as a single
    step keeps it visible to the glitch guard). Longer plateaus stay flat.
    """
    out = list(indoor)
    p: int | None = None
    prev: float | None = None
    for k, v in enumerate(indoor):
        if v is None or excluded[k]:
            p = prev = None
            continue
        if prev is None or v != prev:
            if p is not None and k - p <= max_rows:
                v0 = indoor[p]
                assert v0 is not None
                if abs(v - v0) <= max_jump:
                    span = k - p
                    for i in range(p + 1, k):
                        out[i] = v0 + (v - v0) * (i - p) / span
            p = k
        prev = v
    return out


def ineffective_mask(ring: FineRing) -> list[bool]:
    """Reported heating that delivers no heat (boiler idle, heating season not started
    while the thermostat calls for heat): the reported effort is not the heat delivered.

    Every stretch of ``INEFFECTIVE_ROWS`` (3 h) inside a heating run
    (:func:`rtm_core.episodes.heat_runs`: effort > 0.5, pauses up to 15 min bridged) that
    starts at least
    ``INEFFECTIVE_BELOW_K`` (1.5 K) below the setpoint (rows without a setpoint: any) is a
    full-power climb; its rise is compared with the room's own climbs: a stretch rising
    less than ``INEFFECTIVE_SHARE`` (40 %) of the median over the runs of each run's best
    stretch is marked (per run, so that two days of boiler off — one long run — do not
    outweigh the daily climbs; a room warmed only by the weather rises too, but far slower
    than its heated climbs). A stretch starting in the first 3 h of a run is marked only
    when the stretch 3 h later is weak too (a floor rises little while its slab warms).
    A room whose climbs are all slow (floor heating) is not affected; a ring holding only
    climbs without heat cannot tell them apart (nothing marked).

    A room at full heat that settles below its setpoint (an undersized emitter in hard
    frost) is marked too. On ``radiator_room(a=1.6, outdoor_mean=0, front_amp=8)``, 21
    days, 42 % of the heating rows go and the fit stays within 1 % (a 1.587 vs 1.6,
    b 0.1002 vs 0.1). Those rows are the ones nearest the steady state, so a bias is
    possible where they carry what the rest lacks; it was not observed. The marks are
    not restricted to flat or falling stretches, because a room without heat still
    rises with the weather and its gains. Restricted to rises ≤ 0.2 K / 3 h,
    ``radiator_room`` with 3 days of boiler off fits a 2.06 against 4.0 (unrestricted:
    3.93), and ``trv_room`` with 2 × 2 days off fits a 2.10 against 3.0 (2.85)."""
    n = len(ring)
    mask = [False] * n
    ind = ring.indoor
    sp = ring.setpoint if len(ring.setpoint) == n else [None] * n
    span = INEFFECTIVE_ROWS
    stretches: list[tuple[int, float, int]] = []
    run_best: list[float] = []
    for k, j in heat_runs(ring):
        best = None
        for i in range(k, j - span + 2):
            t0 = ind[i]
            if t0 is None or (sp[i] is not None and t0 > sp[i] - INEFFECTIVE_BELOW_K):
                continue
            seg = [t for t in ind[i : i + span] if t is not None]
            rise = max(seg) - t0
            stretches.append((i, rise, k))
            best = rise if best is None else max(best, rise)
        if best is not None:
            run_best.append(best)
    if not stretches:
        return mask
    run_best.sort()
    ref = run_best[len(run_best) // 2]
    cut = INEFFECTIVE_SHARE * ref
    weak = {i for i, rise, _ in stretches if rise < cut}
    for i, _rise, k in stretches:
        # a stretch starting in the first 3 h of a run may be the emitter's lag (a floor
        # rises little in its first hours): marked only when the stretch 3 h later is weak
        # too
        if i in weak and (i >= k + span or i + span in weak):
            for r in range(i, i + span):
                mask[r] = True
    return mask


def band_throttles(ring: FineRing, band: list[bool], dead: list[bool]) -> bool:
    """Whether the room's heating really slows down in the setpoint band (a valve that
    throttles) or keeps its pace up to the setpoint (an on/off thermostat whose heat is
    the full heat, e.g. an undersized radiator whose whole climb lies in the band).

    Compares the mean rise per hour of the reported-full-heat rows (effort ≥ 0.99) inside
    the band (``band``) with the one outside it (rows of ``dead`` heating runs, window
    openings, glitches and excluded rows left out):
    a band rate below ``BAND_RATE_SHARE`` (60 %) of the outside rate, or too few rows of
    either (``BAND_MIN_ROWS``), keeps the band rule."""
    n = len(ring)
    max_rows = int(round(MAX_INTERP_HOURS * 60.0 / ring.step_minutes))
    t = _as_float(interpolate_steps(ring.indoor, ring.excluded, max_rows, GLITCH_JUMP_K), n)
    t[np.asarray(glitch_mask(ring.indoor), dtype=bool)] = np.nan
    eff = nan_array(ring.effort)
    on = np.nan_to_num(eff) >= FULL_EFFORT_ON
    rise = np.r_[t[1:] - t[:-1], np.nan]
    ok = on & np.isfinite(rise) & ~np.asarray(dead, dtype=bool)
    ok &= ~np.asarray(ring.window, dtype=bool) & ~np.asarray(ring.excluded, dtype=bool)
    inside = ok & np.asarray(band, dtype=bool)
    outside = ok & ~np.asarray(band, dtype=bool)
    if inside.sum() < BAND_MIN_ROWS or outside.sum() < BAND_MIN_ROWS:
        return True
    rate_in, rate_out = float(rise[inside].mean()), float(rise[outside].mean())
    return rate_out <= 0 or rate_in < BAND_RATE_SHARE * rate_out


def throttle_mask(ring: FineRing) -> list[bool]:
    """True where the ring's reported effort is not the heat delivered: rows dropped by
    :func:`learning_effort` (valve throttling near the setpoint), unless the room's climbs
    keep their pace in that band (:func:`band_throttles`), and heating runs without
    effect (:func:`ineffective_mask`).

    Only rows that *have* an effort count (a missing effort is "unknown", not throttling).
    Regulation plateaus are not included.
    """
    learned = learning_effort(ring)
    dead = ineffective_mask(ring)
    band = [
        raw is not None and kept is None for raw, kept in zip(ring.effort, learned, strict=True)
    ]
    if not band_throttles(ring, band, dead):
        band = [False] * len(band)
    return [
        raw is not None and (b or off) for raw, b, off in zip(ring.effort, band, dead, strict=True)
    ]


def archive_window_mask(cols: dict[str, np.ndarray]) -> np.ndarray:
    """Archive hours with a suspected (unflagged) window opening, for the fit's copy of
    the archive columns (the archive keeps the sensor flags only).

    The hour's drop is its fall ``t_start − t_end``, or twice its dip below both ends
    ``min(t_start, t_end) − t_mean`` (an opening that recovered within the hour),
    whichever is larger. Like :func:`window_drop_mask`, an hour is marked when its drop
    exceeds ``DROP_K`` (0.6 K) and ``DROP_REL`` (1.5) × the room's own 99th-percentile
    hourly drop; the hours that start within ``ARCHIVE_DROP_HOLD_H`` (2) hours after it
    are marked too (by timestamp: a gap in the archive ends the hold). With fewer than
    ``ARCHIVE_DROP_MIN_HOURS`` hours that have a drop value, nothing is marked."""
    n = len(cols.get("ts", ()))
    mark = np.zeros(n, dtype=bool)
    if n == 0:
        return mark
    ts = np.asarray(cols["ts"], dtype=float)
    t0 = np.asarray(cols["t_start"], dtype=float)
    t1 = np.asarray(cols["t_end"], dtype=float)
    tm = np.asarray(cols["t_mean"], dtype=float)
    drop = np.maximum(t0 - t1, 2.0 * (np.minimum(t0, t1) - tm))
    fin = drop[np.isfinite(drop)]
    if fin.size < ARCHIVE_DROP_MIN_HOURS:
        return mark
    cut = max(DROP_K, DROP_REL * float(np.percentile(fin, 99)))
    hit = np.flatnonzero(np.isfinite(drop) & (drop > cut))
    hold = ARCHIVE_DROP_HOLD_H * 3600.0 + 1.0
    for i in hit:
        j = int(np.searchsorted(ts, ts[i] + hold, "left"))
        mark[i:j] = True
    return mark


def window_drop_mask(ring: FineRing) -> list[bool]:
    """Suspected window openings that nobody flagged: the room falls within ``DROP_ROWS``
    rows (15 min) by at least ``DROP_K`` (0.6 K, 2.4 K/h) and by more than
    ``DROP_REL`` (1.5) × the room's own 99th-percentile 15-minute fall (a leaky room
    cools that fast through its envelope after every heat-up); the rows from the fall
    until ``DROP_HOLD_ROWS`` (2 h) after its lowest point are marked (the walls cooled
    less than the air: the recovery is not the room's dynamics either). Glitches (an
    isolated jump that reverts, :func:`glitch_mask`) are left out. A minimal guard until
    the open-window detector of spec §3.5."""
    n = len(ring)
    mask = [False] * n
    glitch = glitch_mask(ring.indoor)
    ind = [None if g else v for v, g in zip(ring.indoor, glitch, strict=True)]
    t = nan_array(ind)
    if n <= DROP_ROWS:
        return mask
    falls = t[:-DROP_ROWS] - t[DROP_ROWS:]
    falls = falls[np.isfinite(falls)]
    cut = DROP_K
    if falls.size:
        cut = max(DROP_K, DROP_REL * float(np.percentile(falls, 99)))
    k = 0
    while k < n:
        t0 = ind[k]
        if t0 is None:
            k += 1
            continue
        fall = None
        for j in range(k + 1, min(n, k + DROP_ROWS + 1)):
            v = ind[j]
            if v is not None and t0 - v >= cut:
                fall = j
                break
        if fall is None:
            k += 1
            continue
        low, low_t = fall, ind[fall]
        j = fall + 1
        while j < n and (v := ind[j]) is not None and low_t is not None and v <= low_t + 0.05:
            if v < low_t:
                low, low_t = j, v
            j += 1
        stop = min(n, low + DROP_HOLD_ROWS + 1)
        for i in range(k, stop):
            mask[i] = True
        k = stop
    return mask


def glitch_mask(
    indoor: list[float | None],
    jump_k: float = GLITCH_JUMP_K,
    max_rows: int = GLITCH_MAX_ROWS,
) -> list[bool]:
    """Flag isolated indoor jumps: a step of more than ``jump_k`` between consecutive valid
    rows that reverts (back within ``jump_k`` of the pre-jump value) within ``max_rows`` rows.

    The flagged rows are the excursion itself (the rows between the jump and the return);
    a jump that persists, or a gap inside the excursion, is not a glitch.
    """
    n = len(indoor)
    mask = [False] * n
    for k in range(1, n):
        base, v = indoor[k - 1], indoor[k]
        if base is None or v is None or abs(v - base) <= jump_k:
            continue
        for length in range(1, max_rows + 1):
            back = indoor[k + length] if k + length < n else None
            if back is None:
                break  # missing row: cannot tell whether it reverted
            if indoor[k + length - 1] is None:
                break
            if abs(back - base) <= jump_k:
                for i in range(k, k + length):
                    mask[i] = True
                break
    return mask


class Windows(NamedTuple):
    """Integral heat-balance windows, one entry per window (all arrays the same length).

    For a window ``[t, t + H]`` the room equation integrates to (spec §3.2)::

        y = T(t+H) − T(t) = a·Iq − b_o·Iout − k_n·Inb + c·hours + s·Isun + a1·Iq_cold

    - ``Iq`` = ∫q, ``Iout`` = ∫(T − T_out), ``Inb`` = ∫(T − T_nb), ``Isun`` = ∫I_sun,
      ``Iq_cold`` = ∫q·(T_ref − T_out) with ``T_ref`` = :data:`COLD_REF_C` (the optional
      weather-compensation term ``a1``), all in hours × unit;
    - ``hours`` = H, ``w`` = weight, ``ts`` = window start (UTC epoch s);
    - ``throttled``: True where the reported heat is not the delivered heat (valve
      throttling). Such windows count for the heating-contrast check (the heat *signal*
      is what the check is about) but are never fitted. ``None`` = no window throttled.
    - ``recomputed``: True for archive hours whose ``q`` was recomputed from ``u_mean``
      (:func:`windows_from_archive`; an hour with its stored ``q_mean`` and every ring
      window is False); ``None`` = none. The neighbour exchange ``k_n`` is fitted on the
      windows that are not recomputed only (:func:`rtm_core.estimate.fit_zone`).

    ``Inb`` / ``Isun`` are NaN where the neighbour mean / solar index is unknown: such a
    window is only dropped when the fit uses that term.
    """

    y: np.ndarray
    Iq: np.ndarray
    Iout: np.ndarray
    Inb: np.ndarray
    Isun: np.ndarray
    Iq_cold: np.ndarray
    hours: np.ndarray
    w: np.ndarray
    ts: np.ndarray
    throttled: np.ndarray | None = None
    recomputed: np.ndarray | None = None


class RingPrep(NamedTuple):
    """Row features of a ring that do not depend on the emitter lag (computed once, shared
    by the window builds of a lag search): ``t`` the interpolated indoor staircase (NaN =
    missing), ``point_bad`` = missing indoor / excluded / glitch, ``window`` = window
    opening, ``throttled`` = :func:`throttle_mask`."""

    t: np.ndarray
    point_bad: np.ndarray
    window: np.ndarray
    throttled: np.ndarray


def prepare_ring(ring: FineRing) -> RingPrep:
    """:class:`RingPrep` of ``ring`` (pass it to :func:`windows_from_ring` and
    :func:`rtm_core.emitter.search_lag` when building windows for several lags)."""
    n = len(ring)
    max_rows = int(round(MAX_INTERP_HOURS * 60.0 / ring.step_minutes))
    t = _as_float(interpolate_steps(ring.indoor, ring.excluded, max_rows, GLITCH_JUMP_K), n)
    excluded = np.array(ring.excluded, dtype=bool).reshape(n)
    glitch = np.array(glitch_mask(ring.indoor), dtype=bool).reshape(n)
    return RingPrep(
        t=t,
        point_bad=np.isnan(t) | excluded | glitch,
        window=np.array(ring.window, dtype=bool).reshape(n),
        throttled=np.array(throttle_mask(ring), dtype=bool).reshape(n),
    )


def nan_array(values: list[float | None] | np.ndarray) -> np.ndarray:
    """Float array of a ring column, ``None`` → NaN (the one helper for that): numpy's
    float conversion maps ``None`` to NaN, with no Python pass per value (the fit calls
    it on ring columns and on arrays already numeric, e.g. the solar proxy)."""
    return np.array(values, dtype=float)


def _as_float(col: list[float | None] | np.ndarray | None, n: int) -> np.ndarray:
    if col is None:
        return np.full(n, np.nan)
    arr = nan_array(col)
    if arr.shape != (n,):
        raise ValueError(f"column has {arr.shape} values, expected ({n},)")
    return arr


def _csum(x: np.ndarray) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(x, dtype=float)))


def windows_from_ring(
    ring: FineRing,
    q: np.ndarray,
    out: np.ndarray,
    nb: np.ndarray | None,
    sun: np.ndarray | None,
    h_rows: int = 12,
    stride: int = 3,
    switch_weight: float = SWITCH_WEIGHT,
    prep: RingPrep | None = None,
) -> Windows:
    """Windows of ``h_rows`` rows every ``stride`` rows over the fine ring.

    ``q`` is the emitter state per row (:func:`rtm_core.emitter.lowpass` of the delivered
    heat, NaN = unknown), ``out`` the outdoor temperature to use, ``nb`` the neighbour
    mean and ``sun`` the solar index per row (``None`` = not available → NaN columns).

    Indoor values are the change-point-interpolated staircase (:func:`interpolate_steps`).
    The window starting at row ``k`` uses the points ``k .. k+H`` (temperatures, trapezoid
    rule) and the intervals ``k .. k+H−1`` (``q``, sun, flags; row values are interval
    means). It is dropped when a point has no indoor/outdoor value or is excluded or a
    glitch, or an interval is excluded, a window opening, a glitch or has an unknown
    ``q``. A window with a throttling interval (:func:`throttle_mask`) is kept with
    ``throttled`` = True (contrast check only, never fitted). ``prep``: the ring's
    lag-independent row features (:func:`prepare_ring`), computed here when not given.

    Weight 1, except ``switch_weight`` (0.2) for a window that contains a heat switch
    (``|q[i+1] − q[i]| > SWITCH_DQ`` between two of its intervals). Around a switch the
    row-level ``q`` is misaligned with the heat that really arrived (switch inside a
    5-minute row, dead time rounded to rows): an error on ``Iq`` that follows the
    heating schedule, which the ``c`` and neighbour terms absorb (``k_n`` +25–35 % on
    the synthetic rooms). Dropping those windows removes more of the bias, but with an
    oversized emitter on a cycling (TPI/PWM) thermostat, whose duty rarely reaches 1,
    nearly every heating window contains a switch and none would be left (``a`` could
    not be estimated); down-weighting keeps them.
    """
    n = len(ring)
    q = np.asarray(q, dtype=float)
    out = np.asarray(out, dtype=float)
    if q.shape != (n,) or out.shape != (n,):
        raise ValueError("windows_from_ring: q and out must have one value per ring row")
    nb_a = _as_float(nb, n)
    sun_a = _as_float(sun, n)
    empty = np.empty(0)
    if n <= h_rows or ring.start_ts is None:
        return Windows(*([empty] * 9))
    step_h = ring.step_minutes / 60.0
    if prep is None:
        prep = prepare_ring(ring)
    t = prep.t
    point_bad = prep.point_bad | np.isnan(out)
    interval_bad = point_bad | prep.window | np.isnan(q)
    ks = np.arange(0, n - h_rows, stride)
    c_pt, c_iv = _csum(point_bad), _csum(interval_bad)
    ok = (c_pt[ks + h_rows + 1] - c_pt[ks] == 0) & (c_iv[ks + h_rows] - c_iv[ks] == 0)
    ks = ks[ok]
    ke = ks + h_rows
    c_thr = _csum(prep.throttled)
    throttled = c_thr[ke] - c_thr[ks] > 0
    jump = np.abs(np.diff(np.nan_to_num(q))) > SWITCH_DQ  # jump[i]: between rows i, i+1
    c_sw = _csum(jump)
    switch = c_sw[ke - 1] - c_sw[ks] > 0

    def trapz(x: np.ndarray) -> np.ndarray:
        """∫ over the points k..k+H (trapezoid), NaN where a point is NaN."""
        c, c_nan = _csum(np.nan_to_num(x)), _csum(np.isnan(x))
        val = (c[ke + 1] - c[ks] - 0.5 * (np.nan_to_num(x[ks]) + np.nan_to_num(x[ke]))) * step_h
        return np.where(c_nan[ke + 1] - c_nan[ks] > 0, np.nan, val)

    def left(x: np.ndarray) -> np.ndarray:
        """∫ over the intervals k..k+H−1 (row values are interval means)."""
        c, c_nan = _csum(np.nan_to_num(x)), _csum(np.isnan(x))
        return np.where(c_nan[ke] - c_nan[ks] > 0, np.nan, (c[ke] - c[ks]) * step_h)

    hours = np.full(len(ks), h_rows * step_h)
    return Windows(
        y=t[ke] - t[ks],
        Iq=left(q),
        Iout=trapz(t - out),
        Inb=trapz(t - nb_a),
        Isun=left(sun_a),
        Iq_cold=left(q * (COLD_REF_C - out)),
        hours=hours,
        w=np.where(switch, switch_weight, 1.0),
        ts=ring.start_ts + ks * ring.step_s,
        throttled=throttled,
    )


def archive_weights(ts: np.ndarray, valid_min: np.ndarray) -> np.ndarray:
    """Weight of each archive row: ``max(0.15, 0.5^(age / 60 d)) · valid_min / 60``.

    ``age`` is measured from the newest row (``ts`` in UTC epoch seconds).
    """
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0:
        return np.empty(0)
    age_d = (ts.max() - ts) / 86400.0
    decay = np.maximum(ARCHIVE_WEIGHT_FLOOR, 0.5 ** (age_d / ARCHIVE_HALF_LIFE_D))
    return decay * np.clip(np.asarray(valid_min, dtype=float) / 60.0, 0.0, 1.0)


def recompute_error(full_u: np.ndarray, tau_h_min: float, d_min: float) -> np.ndarray:
    """Bound on the error of the hour mean of ``q`` recomputed from hourly ``u`` means
    (consecutive-hour grid, NaN = unknown).

    Only the hour means of ``u`` are known, not when inside the hour the heat was on. The
    bound is the spread of the hour mean of ``q`` between the two extreme placements:
    every hour's ``u`` delivered as one block at the start of the hour (``[0, u]``) or
    at its end (``[1 − u, 1]``), each run through the emitter lag ``(τ_h, d)`` on the
    5-minute grid (:func:`rtm_core.lag.lowpass`). 0 where ``u`` is 0 or 1 over every
    hour that reaches the hour through the lag; NaN where the state is unknown.
    """
    u = np.asarray(full_u, dtype=float)
    n = len(u)
    if n == 0:
        return np.empty(0)
    lo = np.arange(_SUB) / _SUB
    p = u[:, None]
    early = np.clip((p - lo) * _SUB, 0.0, 1.0)  # on during [0, u]
    late = np.clip((lo + 1.0 / _SUB - (1.0 - p)) * _SUB, 0.0, 1.0)  # on during [1 − u, 1]
    d_rows = int(round(float(d_min) / _SUB_MIN))
    q = [
        lowpass(np.where(np.isfinite(p), x, np.nan).reshape(-1), tau_h_min, d_rows, _SUB_MIN)
        .reshape(n, _SUB)
        .mean(axis=1)
        for x in (early, late)
    ]
    return np.abs(q[0] - q[1])


def archive_q(
    cols: dict[str, np.ndarray], tau_h_min: float, d_min: float, *, error: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(q, same, err)`` of each archive hour at the emitter lag ``(τ_h, d)``: the stored
    ``q_mean`` where the hour was rolled up with that lag (``same``), else the hour mean
    of the state recomputed from ``u_mean`` (:func:`rtm_core.lag.hourly_state` on the
    consecutive-hour grid) with its error bound ``err`` (:func:`recompute_error`; 0 where
    ``same``; all 0 with ``error`` False, which skips the bound's cost)."""
    ts = np.asarray(cols["ts"])
    n = len(ts)
    qm = np.asarray(cols["q_mean"], dtype=float)
    q_tau = np.asarray(cols.get("q_tau_min", np.full(n, np.nan)), dtype=float)
    q_d = np.asarray(cols.get("q_d_min", np.full(n, np.nan)), dtype=float)
    same = (q_tau == float(tau_h_min)) & (q_d == float(d_min))  # NaN: unknown lag
    err = np.zeros(n)
    if n and not same.all():
        pos = ((ts - ts.min()) // HOUR_S).astype(np.int64)
        full = np.full(int(pos.max()) + 1, np.nan)
        full[pos] = np.asarray(cols["u_mean"], dtype=float)
        qm = np.where(same, qm, hourly_state(full, tau_h_min, d_min)[pos])
        if error:
            err = np.where(same, 0.0, recompute_error(full, tau_h_min, d_min)[pos])
    return qm, same, err


def windows_from_archive(
    cols: dict[str, np.ndarray],
    out: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    *,
    tau_h_min: float | None = None,
    d_min: float = 0.0,
    switch_weight: float = SWITCH_WEIGHT,
    sigma_q: float = RECOMPUTE_SIGMA_Q,
) -> Windows:
    """One window per archive hour (``H`` = 1 h, ``y = t_end − t_start``).

    ``cols`` is :meth:`HourlyArchive.columns`; ``out`` the outdoor column to use (default:
    ``cols["out"]`` when present, the outdoor by the outdoor mode, else ``out_sensor``,
    falling back to ``out_weather`` where the sensor is missing);
    ``weights`` per row (default: :func:`archive_weights`, computed over all rows before
    filtering). Hour means stand in for the integrals (``Iout = t_mean − out``,
    ``Iq = q``, ``Iq_cold = q·(T_ref − out)``, …).

    ``q`` of the hour: the stored ``q_mean`` when ``tau_h_min`` is ``None`` or when the row
    was rolled up with that lag (``q_tau_min`` / ``q_d_min`` equal to ``(τ_h, d)``: the
    5-minute state, the most accurate); otherwise (lag searched since, or unknown) the hour
    mean of the emitter state recomputed from ``u_mean`` with ``(τ_h, d)``
    (:func:`rtm_core.lag.hourly_state` on the consecutive-hour grid, ``d`` as a fraction
    of the hour; a missing hour is unknown heat and taints the next 3·τ_h — on a gappy
    archive a slow emitter pays for it: with τ_h 360 min every missing hour costs the 18
    hours after it). Recomputing
    takes ``u`` constant inside the hour: on the synthetic radiator ``a`` +3–6 %. Where
    ``u`` changes between the hours a recomputed hour depends on, the switch time inside
    the hour is unknown and that error follows the heating schedule, which ``k_n`` and
    ``c`` absorb (``k_n`` ≈ 2× on the coupled synthetic room with ``d`` = 20 min). Each
    recomputed hour is weighted by ``1 / (1 + (err / σ_q)²)``, ``err`` the bound of
    :func:`recompute_error` at the lag asked for and ``σ_q`` = ``sigma_q``
    (:data:`RECOMPUTE_SIGMA_Q`; ``inf`` = no error weighting).

    Rows flagged ``F_EXCLUDED`` / ``F_WINDOW`` / ``F_GLITCH``, rows with no valid minutes
    and rows missing ``t_start`` / ``t_end`` / ``t_mean`` / outdoor / ``q`` are dropped;
    ``F_THROTTLE`` rows are kept with ``throttled`` = True (contrast check only); a missing
    neighbour mean or sun index stays NaN. Hour rows carry no switch timing: an hour whose
    ``u_mean`` is strictly between 0.05 and 0.95 is taken to contain a switch and gets
    ``switch_weight`` (×0.2), like a ring window with a switch.

    ``archive`` is True for hours whose ``q`` is not the stored one at the asked lag
    (recomputed, or no lag asked for): ``k_n`` is fitted without them (stage 1 of
    :func:`rtm_core.estimate.fit_zone`). An hour rolled up with the asked lag has the
    exact 5-minute ``q`` and joins stage 1 like a ring window.
    """
    ts = np.asarray(cols["ts"])
    if out is None and "out" in cols:
        out = cols["out"]  # the outdoor by the outdoor mode (ZoneModel._archive_cols)
    if out is None:
        out = np.where(np.isfinite(cols["out_sensor"]), cols["out_sensor"], cols["out_weather"])
    out = np.asarray(out, dtype=float)
    if weights is None:
        weights = archive_weights(ts, cols["valid_min"])
    weights = np.asarray(weights, dtype=float)
    u = np.asarray(cols["u_mean"], dtype=float)
    qm = np.asarray(cols["q_mean"], dtype=float)
    recomputed = np.ones(len(ts), dtype=bool)  # q of the hour not known at the asked lag
    if tau_h_min is not None and len(ts):
        qm, same, err = archive_q(cols, tau_h_min, d_min)
        recomputed = ~same
        if not same.all():
            w_err = 1.0 / (1.0 + (err / sigma_q) ** 2)  # NaN: unknown state
            weights = np.where(same, weights, weights * np.nan_to_num(w_err))
    lo, hi = SWITCH_HOUR_U
    weights = np.where((u > lo) & (u < hi), weights * switch_weight, weights)
    t0, t1, tm = cols["t_start"], cols["t_end"], cols["t_mean"]
    keep = (
        ((cols["flags"] & ARCHIVE_DROP_FLAGS) == 0)
        & (cols["valid_min"] > 0)
        & np.isfinite(t0)
        & np.isfinite(t1)
        & np.isfinite(tm)
        & np.isfinite(out)
        & np.isfinite(qm)
        & (weights > 0)
    )
    tm_k, out_k, q_k = tm[keep], out[keep], qm[keep]
    return Windows(
        y=t1[keep] - t0[keep],
        Iq=q_k.copy(),
        Iout=tm_k - out_k,
        Inb=tm_k - cols["nb_mean"][keep],
        Isun=cols["sun"][keep].astype(float),
        Iq_cold=q_k * (COLD_REF_C - out_k),
        hours=np.ones(len(q_k)),
        w=weights[keep],
        ts=ts[keep].astype(float),
        throttled=(cols["flags"][keep] & F_THROTTLE) != 0,
        recomputed=recomputed[keep],
    )


def concat_windows(*parts: Windows) -> Windows:
    """Windows of several sources (archive hours, ring windows) in one set, in order.

    A part without ``throttled`` counts as not throttled, one without ``archive`` as ring
    windows.
    """
    fields = [f for f in Windows._fields if f not in ("throttled", "recomputed")]
    cols = {
        f: np.concatenate([np.asarray(getattr(p, f), dtype=float) for p in parts]) for f in fields
    }

    def flags(name: str) -> np.ndarray:
        return np.concatenate(
            [
                np.zeros(len(p.y), dtype=bool)
                if getattr(p, name) is None
                else np.asarray(getattr(p, name), bool)
                for p in parts
            ]
        )

    return Windows(**cols, throttled=flags("throttled"), recomputed=flags("recomputed"))


HOUSE_WINDOW_H = 6  # companion node windows (Task 6.2: 1-hour windows drift at 24 h)


class HouseData(NamedTuple):
    """Hourly data of a zone for its companion node, on a consecutive UTC-hour grid
    (``ts`` steps of 3600 s; NaN = missing): hour means of the room ``t``, the neighbour
    mean ``nb``, the outdoor ``out``, the zone's emitter state ``q`` (at the lag of its
    parameters), the house signal ``q_h`` (the lagged mean heat signal of the heated
    sibling zones; 0 when unknown), the solar index ``sun`` (0 = none) and the archive
    weight ``w`` of each hour (:func:`archive_weights`)."""

    ts: np.ndarray
    t: np.ndarray
    nb: np.ndarray
    out: np.ndarray
    q: np.ndarray
    q_h: np.ndarray
    sun: np.ndarray
    w: np.ndarray


def house_windows(data: HouseData, hours: int = HOUSE_WINDOW_H, stride: int = 1) -> Windows:
    """Integral windows of the companion equation (spec §3.1)::

        dT_nb/dt = a_h·q_h − b_h·(T_nb − T_out) − k_z·(T_nb − T) + c_h

    over ``hours`` (6) hours, one starting every ``stride`` hours, mapped on
    :class:`Windows` so that the same normal equations fit it (``a``→``a_h``,
    ``b_o``→``b_h``, ``k_n``→``k_z``, ``c``→``c_h``): ``y = nb[k+H] − nb[k]``, ``Iq`` =
    ∫q_h, ``Iout`` = ∫(T_nb − T_out), ``Inb`` = ∫(T_nb − T), trapezoid over the ``H + 1``
    hour means (the difference of two hour means is the mean of the ``H``-hour changes
    starting inside the first hour, and so are the trapezoid integrals). A window needs
    every hour ``k..k+H`` with ``t``, ``nb``, ``out``, ``q_h`` and a weight > 0; its
    weight is the mean of theirs. ``Isun`` / ``Iq_cold`` are NaN (not used)."""
    n = len(data.ts)
    if n <= hours:
        return Windows(*([np.empty(0)] * 9))
    t, nb, out, qh, w = (
        np.asarray(x, dtype=float) for x in (data.t, data.nb, data.out, data.q_h, data.w)
    )
    ok = np.isfinite(t) & np.isfinite(nb) & np.isfinite(out) & np.isfinite(qh) & (w > 0)
    c_ok = _csum(~ok)
    ks = np.arange(0, n - hours, stride)
    ks = ks[c_ok[ks + hours + 1] - c_ok[ks] == 0]
    ke = ks + hours

    def trapz(x: np.ndarray) -> np.ndarray:
        c = _csum(np.where(ok, x, 0.0))
        return c[ke + 1] - c[ks] - 0.5 * (x[ks] + x[ke])

    m = len(ks)
    c_w = _csum(np.where(ok, w, 0.0))
    return Windows(
        y=nb[ke] - nb[ks],
        Iq=trapz(qh),
        Iout=trapz(nb - out),
        Inb=trapz(nb - t),
        Isun=np.full(m, np.nan),
        Iq_cold=np.full(m, np.nan),
        hours=np.full(m, float(hours)),
        w=(c_w[ke + 1] - c_w[ks]) / (hours + 1),
        ts=np.asarray(data.ts, dtype=float)[ks],
    )


OFFSET_DAYS = 30  # neighbour offsets: the mean over this many days of data


def neighbor_mean(values: Mapping[str, float | None], offsets: Mapping[str, float]) -> float | None:
    """Mean of the valid neighbours, each minus its offset (``None``: none is valid).

    A neighbour's offset is its long-run mean minus the mean of all neighbours, so the
    result stays where the all-neighbour mean would be when some of them drop out.
    A neighbour without a known offset counts with 0.
    """
    valid = [
        v - offsets.get(k, 0.0) for k, v in values.items() if v is not None and math.isfinite(v)
    ]
    return sum(valid) / len(valid) if valid else None


OFFSET_MIN_HOURS = 24  # common all-valid hours needed to (re)compute the offsets


def neighbor_offsets(
    series: Mapping[str, Mapping[int, float]],
    days: int = OFFSET_DAYS,
    previous: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Offset of each neighbour: its mean minus the all-valid mean over the last ``days``.

    ``series`` maps each neighbour to ``{hour start (epoch s): temperature}``. Only the
    hours where every neighbour has a value count, within ``days`` of the newest such
    hour. With fewer than ``OFFSET_MIN_HOURS`` of them there is no basis to re-estimate:
    the ``previous`` offsets are kept for the neighbours that have one, 0 for the others.
    """
    if not series:
        return {}
    kept = {k: float((previous or {}).get(k, 0.0)) for k in series}
    common = set.intersection(*(set(s) for s in series.values()))
    hours = sorted(h for h in common if all(math.isfinite(s[h]) for s in series.values()))
    if hours:
        hours = [h for h in hours if h > hours[-1] - days * 86400]
    if len(hours) < OFFSET_MIN_HOURS:
        return kept
    means = {k: sum(s[h] for h in hours) / len(hours) for k, s in series.items()}
    overall = sum(means.values()) / len(means)
    return {k: m - overall for k, m in means.items()}
