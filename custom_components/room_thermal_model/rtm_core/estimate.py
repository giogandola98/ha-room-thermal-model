"""Integral-balance estimator (numpy only): small NNLS, the per-zone fit and the
companion node of the rest of the house."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np

from .emitter import OpenLoopData, open_loop_data, open_loop_sse, room_terms
from .features import HouseData, RingPrep, Windows
from .ring import FineRing
from .simulate import hourly_rollouts
from .types import HouseParams, ZoneParams

MAX_COLUMNS = 7


def nnls_small(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    free: Sequence[int] = (),
) -> np.ndarray:
    """Exact weighted least squares with sign constraints, for at most 7 columns.

    Columns listed in ``free`` are unconstrained; all others must be ``>= 0``. Every subset
    of the constrained columns is tried as the active (non-zero) set, with the free columns
    always included; infeasible (negative component) and rank-deficient subsets are skipped
    and the feasible one with the lowest weighted SSE wins. Excluded columns are exactly 0.

    The weighted system is reduced once to its Gram matrix ``G = AᵀA`` and ``b = Aᵀy``
    (``A``, ``y`` scaled by ``sqrt(w)``); each subset ``S`` is solved on ``G[S, S]`` and
    scored by ``SSE = yᵀy − 2xᵀb + xᵀGx``, so the cost per subset does not depend on the
    number of rows. The rank check runs on ``G[S, S]``, whose condition number is the
    square of the columns': **callers should standardise the columns** (comparable scales)
    or a badly scaled but full-rank subset may be skipped as rank-deficient. When every
    subset is rank-deficient or infeasible (and no free column exists) the result is all
    zeros.

    Rows must be finite: callers filter, non-finite input raises ``ValueError``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(f"shape mismatch: X {X.shape}, y {y.shape}")
    n, p = X.shape
    if p > MAX_COLUMNS:
        raise ValueError(f"at most {MAX_COLUMNS} columns supported, got {p}")
    free_set = {int(i) for i in free}
    if any(i < 0 or i >= p for i in free_set):
        raise ValueError(f"free column index out of range: {sorted(free_set)}")
    if w is not None:
        w = np.asarray(w, dtype=float)
        if w.shape != (n,):
            raise ValueError(f"shape mismatch: w {w.shape}, expected ({n},)")
        if not np.isfinite(w).all():
            raise ValueError("w contains non-finite values")
        if (w < 0).any():
            raise ValueError("negative weights")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X or y contains non-finite values")

    if w is None:
        G, b, yy = X.T @ X, X.T @ y, float(y @ y)
    else:
        Xw = X * w[:, None]
        G, b, yy = Xw.T @ X, Xw.T @ y, float((y * w) @ y)
    return _nnls_gram(G, b, yy, free_set)


def _nnls_gram(G: np.ndarray, b: np.ndarray, yy: float, free_set: set[int]) -> np.ndarray:
    """The subset enumeration of :func:`nnls_small` on ``G = XᵀWX``, ``b = XᵀWy``,
    ``yy = yᵀWy``."""
    p = len(b)
    fixed = sorted(free_set)
    optional = [i for i in range(p) if i not in free_set]
    best = np.zeros(p)
    best_sse = yy if not fixed else np.inf
    for k in range(len(optional) + 1):
        for extra in combinations(optional, k):
            cols = sorted(fixed + list(extra))
            if not cols:
                continue
            Gs = G[np.ix_(cols, cols)]
            if np.linalg.matrix_rank(Gs, hermitian=True) < len(cols):
                continue
            sol = np.linalg.solve(Gs, b[cols])
            if any(sol[j] < 0 for j, c in enumerate(cols) if c not in free_set):
                continue
            sse = yy - 2.0 * float(sol @ b[cols]) + float(sol @ Gs @ sol)
            if sse < best_sse:
                best_sse = sse
                best = np.zeros(p)
                best[cols] = sol
    return best


TERMS = ("neighbor", "solar", "cold_gain")
MIN_WINDOWS = 48
C_MAX = 0.5  # K/h, |c| clip (Global Constraints)
CONTRAST_MIN_STD = 0.02  # std of the windows' mean heat signal Iq/hours
CONTRAST_MIN_HEATING = 24  # heating windows (Iq > 0.3·hours) needed for contrast
# Heating thresholds, four different questions: HEATING_SHARE (a fit window is a heating
# window: mean q > 0.3), emitter.HEATING_U (a 3-hour open-loop start sees heat: some u >
# 0.05), emitter.ON_U (a dead-time cycle starts: u >= 0.5), features.SWITCH_HOUR_U (an
# archive hour contains a switch: 0.05 < u_mean < 0.95).
HEATING_SHARE = 0.3  # a window is "heating" when Iq > 0.3·hours (SmartPI acceptance)
QUANT_MAX_REL = 0.25  # ...and is dropped when quantum·sqrt(n/6)/|ΔT| exceeds this
RISE_RANGE_K = (3.0, 80.0)
LOSS_RANGE_PER_H = (0.002, 1.0)


def plausible(p: ZoneParams) -> tuple[bool, str | None]:
    """Spec §3.2 publication check: steady-state rise ``a/(b_o+k_n)`` in [3, 80] K and
    ``b_o + k_n`` in [1/500, 1] per hour. Returns ``(ok, what_failed)``."""
    loss = p.b_o + p.k_n
    if not (LOSS_RANGE_PER_H[0] <= loss <= LOSS_RANGE_PER_H[1]):
        return False, "loss_rate"
    rise = p.a / loss
    if not (RISE_RANGE_K[0] <= rise <= RISE_RANGE_K[1]):
        return False, "steady_rise"
    return True, None


class _Gram(NamedTuple):
    """Weighted normal equations of a window set: ``G = XᵀWX``, ``b = XᵀWy``, ``yy = yᵀWy``,
    ``wsum = Σw``. Additive over disjoint window sets (cross-validation folds)."""

    G: np.ndarray
    b: np.ndarray
    yy: float
    wsum: float

    @classmethod
    def of(cls, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> _Gram:
        Xw = X * w[:, None]
        return cls(Xw.T @ X, Xw.T @ y, float((y * w) @ y), float(w.sum()))

    def __sub__(self, other: _Gram) -> _Gram:  # type: ignore[override]
        return _Gram(self.G - other.G, self.b - other.b, self.yy - other.yy, self.wsum - other.wsum)

    def sse(self, theta: np.ndarray) -> float:
        return self.yy - 2.0 * float(theta @ self.b) + float(theta @ self.G @ theta)


def _solve(g: _Gram, free: Sequence[int]) -> np.ndarray:
    """NNLS on columns standardised to unit weighted RMS (signs unchanged)."""
    scale = np.sqrt(np.clip(np.diag(g.G), 0.0, None) / max(g.wsum, 1e-300))
    scale[~(scale > 0)] = 1.0
    Gs = g.G / scale[:, None] / scale[None, :]
    return _nnls_gram(Gs, g.b / scale, g.yy, {int(i) for i in free}) / scale


class _Design(NamedTuple):
    X: np.ndarray  # columns in ``names`` order
    y: np.ndarray
    w: np.ndarray
    names: list[str]
    usable: np.ndarray  # finite in every used column, w > 0, hours > 0
    fit: np.ndarray  # usable, not throttled, passing the acceptance test
    heating: np.ndarray  # Iq > 0.3·hours
    rate: np.ndarray  # Iq / hours
    ring: np.ndarray | None  # ring window (not archive); None = no archive window at all


def _design(
    windows: Windows, terms: Sequence[str], quantum: float, mask_terms: Sequence[str] = ()
) -> _Design:
    """Design matrix of the integral balance for ``terms``. ``mask_terms`` (a superset of
    ``terms``) also requires their columns to be finite, so that fits with different terms
    can be compared on the same windows."""
    bad = [t for t in (*terms, *mask_terms) if t not in TERMS]
    if bad:
        raise ValueError(f"unknown terms: {bad}")
    used = tuple(t for t in TERMS if t in terms)
    y = np.asarray(windows.y, dtype=float)
    iq = np.asarray(windows.Iq, dtype=float)
    hours = np.asarray(windows.hours, dtype=float)
    w = np.asarray(windows.w, dtype=float)
    cols: list[np.ndarray] = [iq, -np.asarray(windows.Iout, dtype=float), hours]
    names = ["a", "b_o", "c"]
    extra = {
        "neighbor": ("k_n", -np.asarray(windows.Inb, dtype=float)),
        "solar": ("s", np.asarray(windows.Isun, dtype=float)),
        "cold_gain": ("a1", np.asarray(windows.Iq_cold, dtype=float)),
    }
    for term in used:
        name, col = extra[term]
        cols.append(col)
        names.append(name)
    X = np.column_stack(cols) if len(y) else np.empty((0, len(cols)))
    usable = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(w) & (w > 0) & (hours > 0)
    for term in mask_terms:
        usable &= np.isfinite(extra[term][1])
    fit = usable.copy()
    if windows.throttled is not None:
        fit &= ~np.asarray(windows.throttled, dtype=bool)
    heating = iq > HEATING_SHARE * hours
    if quantum > 0:
        with np.errstate(divide="ignore"):
            rel = quantum * math.sqrt(1.0 / 6.0) / np.abs(y)
        fit &= ~(heating & (rel > QUANT_MAX_REL))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = iq / hours
    ring = None
    if windows.recomputed is not None and np.asarray(windows.recomputed, dtype=bool).any():
        ring = ~np.asarray(windows.recomputed, dtype=bool)
    return _Design(X, y, w, names, usable, fit, heating, rate, ring)


def _estimate(g: _Gram, names: list[str]) -> np.ndarray:
    """NNLS with ``c`` free; ``c`` outside ±0.5 K/h is clipped and the rest refitted."""
    ci = names.index("c")
    theta = _solve(g, free=(ci,))
    if abs(theta[ci]) > C_MAX:
        c = math.copysign(C_MAX, theta[ci])
        rest = [j for j in range(len(names)) if j != ci]
        sub_g = _Gram(
            g.G[np.ix_(rest, rest)],
            g.b[rest] - c * g.G[rest, ci],
            g.yy - 2.0 * c * g.b[ci] + c * c * g.G[ci, ci],
            g.wsum,
        )
        sub = _solve(sub_g, free=())
        theta = np.zeros(len(names))
        theta[rest] = sub
        theta[ci] = c
    return theta


def _estimate_kn_ring(g: _Gram, g_ring: _Gram | None, names: list[str]) -> np.ndarray:
    """:func:`_estimate`, with ``k_n`` (when fitted) from the ring windows only.

    The neighbour exchange needs the sub-hour timing of the heat, which archive hours
    recomputed from hourly ``u`` do not have (``k_n`` ≈ 2× on the coupled synthetic room).
    Stage 1: the full model on the ring Gram ``g_ring`` gives ``k_n``. Stage 2: the
    other parameters on all windows (``g``) with ``k_n`` fixed, its column moved to the
    right-hand side (``y + k_n·Inb``). ``g_ring`` ``None`` (no archive window): one fit.
    """
    if g_ring is None or "k_n" not in names:
        return _estimate(g, names)
    k = names.index("k_n")
    kn = float(_estimate(g_ring, names)[k])
    rest = [j for j in range(len(names)) if j != k]
    sub = _Gram(
        g.G[np.ix_(rest, rest)],
        g.b[rest] - kn * g.G[rest, k],
        g.yy - 2.0 * kn * g.b[k] + kn * kn * g.G[k, k],
        g.wsum,
    )
    theta = np.zeros(len(names))
    theta[rest] = _estimate(sub, [names[j] for j in rest])
    theta[k] = kn
    return theta


def _grams(D: _Design, ok: np.ndarray) -> tuple[_Gram, _Gram | None]:
    g = _Gram.of(D.X[ok], D.y[ok], D.w[ok])
    if D.ring is None:
        return g, None
    r = ok & D.ring
    return g, _Gram.of(D.X[r], D.y[r], D.w[r])


def ring_supports_neighbor(
    windows: Windows,
    *,
    quantum: float,
    terms: Sequence[str] = ("neighbor",),
    mask_terms: Sequence[str] = (),
    train: np.ndarray | None = None,
) -> bool:
    """Whether the ring windows can identify ``k_n`` (stage 1 of :func:`fit_zone`): at
    least 48 fitted ring windows with a neighbour value, 24 of them heating. Always True
    without archive windows (then the one fit's own checks apply).

    The windows counted are the ones stage 1 fits: the fit mask of ``terms`` (plus
    ``mask_terms``, as :func:`open_loop_cv` compares term sets on the same windows),
    restricted to ``train`` (a cross-validation fold's training windows) when given.
    """
    D = _design(windows, tuple(dict.fromkeys(("neighbor", *terms))), quantum, mask_terms)
    if D.ring is None:
        return True
    r = D.fit & D.ring
    if train is not None:
        r &= np.asarray(train, dtype=bool)
    return int(r.sum()) >= MIN_WINDOWS and int(D.heating[r].sum()) >= CONTRAST_MIN_HEATING


def fit_zone(
    windows: Windows,
    terms: Sequence[str],
    *,
    quantum: float,
    tau_h_min: float = 0.0,
    d_min: int = 0,
) -> ZoneParams:
    """Weighted NNLS of the integral balance over ``windows`` (spec §3.2).

    Base columns ``a·Iq − b_o·Iout + c·hours``; ``terms`` adds ``−k_n·Inb`` ("neighbor"),
    ``s·Isun`` ("solar"), ``a1·Iq_cold`` ("cold_gain"). ``a, b_o, k_n, s, a1 ≥ 0``; ``c``
    is free, and when it lands outside ±0.5 K/h it is clipped and the others refitted
    with ``c`` fixed.

    Windows with a non-finite value in a column the fit uses, or a zero weight, are
    dropped; throttled windows (``windows.throttled``) are dropped after the contrast
    check. Heating windows (``Iq > 0.3·hours``) whose quantisation uncertainty
    ``quantum·sqrt(n/6)/|ΔT|`` exceeds 25 % are dropped too (SmartPI acceptance test; every
    window is one difference of two readings, ``n`` = 1; ``quantum`` = sensor resolution
    in K, required; 0 disables the test).

    Reliability (parameters are returned in every case, ``reliable`` gates publication):
    fewer than 48 usable windows (throttled ones included) → ``"too_few_windows"``; heat
    signal without contrast over those windows (std of ``Iq/hours`` < 0.02, or fewer than
    24 heating windows ``Iq > 0.3·hours``) → ``"no_heating_contrast"``; fewer than 24
    heating windows left among the fitted windows (after the throttle drop and the
    acceptance test) → ``"no_heating_contrast"`` too; fewer than 48 fitted windows →
    ``"too_few_windows"``; :func:`plausible` fails → ``"implausible"``.
    ``tau_h_min`` / ``d_min`` (the emitter lag ``Iq`` was built with) are echoed.

    With recomputed archive windows (``windows.recomputed``) and ``"neighbor"`` in
    ``terms``, ``k_n`` comes from the other windows only and the rest from all windows
    with ``k_n`` fixed (:func:`_estimate_kn_ring`); when the ring cannot identify it
    (:func:`ring_supports_neighbor`) the fit is ``"too_few_windows"``
    (:func:`select_model` then treats the neighbour as lost).
    """
    used = tuple(t for t in TERMS if t in terms)
    D = _design(windows, terms, quantum)
    ok = D.usable
    n_usable = int(ok.sum())

    reason: str | None = None
    if n_usable < MIN_WINDOWS:
        reason = "too_few_windows"
    else:
        n_heating = int(D.heating[ok].sum())
        if float(D.rate[ok].std()) < CONTRAST_MIN_STD or n_heating < CONTRAST_MIN_HEATING:
            reason = "no_heating_contrast"
    ok = D.fit
    n_fit = int(ok.sum())
    if reason is None and int(D.heating[ok].sum()) < CONTRAST_MIN_HEATING:
        reason = "no_heating_contrast"
    if reason is None and n_fit < MIN_WINDOWS:
        reason = "too_few_windows"

    if (
        reason is None
        and "neighbor" in used
        and not ring_supports_neighbor(windows, quantum=quantum, terms=used)
    ):
        reason = "too_few_windows"
    theta = np.zeros(len(D.names))
    if n_fit >= len(D.names):
        theta = _estimate_kn_ring(*_grams(D, ok), D.names)
    p = _theta_params(theta, D.names, used, tau_h_min, d_min)._replace(n_windows=n_fit)
    if reason is None and not plausible(p)[0]:
        reason = "implausible"
    return p._replace(reliable=reason is None, reason=reason)


# ----- model selection ----------------------------------------------------------------
TERM_KEEP_REL = 0.03  # a term is kept when it lowers the blocked-CV error by 3 %
CV_BLOCK_DAYS = 3.0
CV_FOLDS = 5
INPUT_RECENT_DAYS = 14.0  # an input is offered when it covers half of the last 14 days
INPUT_MIN_SHARE = 0.5
_INPUT_COLUMNS = (("neighbor", "Inb"), ("solar", "Isun"))


def _cv_folds(
    ts: np.ndarray,
    block_days: float = CV_BLOCK_DAYS,
    k: int = CV_FOLDS,
    origin: float | None = None,
) -> np.ndarray:
    """Fold of each timestamp: consecutive ``block_days`` blocks from ``origin`` (default:
    the oldest ``ts``) go to folds ``0, 1, …, k−1, 0, 1, …`` in turn, so a block is never
    split and neighbouring blocks are held out separately."""
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0:
        return np.zeros(0, dtype=int)
    t0 = float(ts.min()) if origin is None else float(origin)
    block = ((ts - t0) // (block_days * 86400.0)).astype(np.int64)
    return (block % k).astype(int)


def _theta_params(
    theta: np.ndarray, names: list[str], terms: Sequence[str], tau_h_min: float, d_min: int
) -> ZoneParams:
    est = dict.fromkeys(("a", "b_o", "k_n", "c", "s", "a1"), 0.0)
    for name, v in zip(names, theta, strict=True):
        est[name] = float(v)
    return ZoneParams(
        **est,
        tau_h_min=float(tau_h_min),
        d_min=int(d_min),
        terms=tuple(t for t in TERMS if t in terms),
        reliable=True,
        reason=None,
    )


def open_loop_cv(
    windows: Windows,
    terms: Sequence[str],
    *,
    quantum: float,
    data: OpenLoopData,
    q: np.ndarray,
    candidates: Sequence[str] = TERMS,
    block_days: float = CV_BLOCK_DAYS,
    folds: int = CV_FOLDS,
) -> float:
    """Blocked cross-validated 3-hour open-loop RMSE of the model with ``terms`` (spec §3.1).

    Time is cut into ``block_days`` (3-day) blocks from the oldest window or start, dealt
    round-robin to ``folds`` folds. For each fold, the ring's heating starts in its blocks
    (``data``, :func:`rtm_core.emitter.open_loop_data`) are simulated open loop
    (:func:`rtm_core.emitter.open_loop_sse`, ``q`` = the ring's emitter state) with the
    integral-balance fit (same filters, NNLS and ``c`` clip as :func:`fit_zone`) on every
    window — archive hours and ring windows — that neither starts nor ends inside the
    held-out blocks containing those starts, i.e. the archive plus the remaining ring
    blocks (a 3-hour run that starts near the end of a held-out block reaches up to 3 h
    into the next block, whose windows stay in training). The fits are Gram
    updates (all windows minus the held-out ones). Only windows usable by every term in
    ``candidates`` are fitted, and ``data`` should require their inputs, so scores of
    different term sets compare the same data. A fold that would leave fewer than 48
    training windows is skipped, and so is one whose training ring windows cannot fit
    ``k_n`` (:func:`ring_supports_neighbor` on the fold, the gate of stage 1; with
    ``"neighbor"`` in ``terms`` and archive windows); ``inf`` without any start or when
    fewer than 2 folds are scored.
    """
    D = _design(windows, terms, quantum, mask_terms=candidates)
    ok = D.fit
    wts = np.asarray(windows.ts, dtype=float)
    sts = np.asarray(data.start_ts, dtype=float)
    if sts.size == 0 or not ok.any():
        return math.inf
    origin = min(float(wts.min()), float(sts.min()))
    day = block_days * 86400.0
    wblock = ((wts - origin) // day).astype(np.int64)
    # a window that ends inside a held-out block is held out too (no boundary leak)
    wend = wts + np.asarray(windows.hours, dtype=float) * 3600.0
    wblock_end = ((np.maximum(wend - 1.0, wts) - origin) // day).astype(np.int64)
    sblock = ((sts - origin) // day).astype(np.int64)
    sfold = (sblock % folds).astype(int)
    total, total_ring = _grams(D, ok)
    n_ok = int(ok.sum())
    fold_gate = "neighbor" in terms and D.ring is not None
    sse = 0.0
    cnt = 0
    scored = 0
    for f in range(folds):
        sel = sfold == f
        if not sel.any():
            continue
        blocks = np.unique(sblock[sel])
        held = ok & (np.isin(wblock, blocks) | np.isin(wblock_end, blocks))
        if n_ok - int(held.sum()) < MIN_WINDOWS:
            continue
        if fold_gate and not ring_supports_neighbor(
            windows, quantum=quantum, terms=terms, mask_terms=candidates, train=ok & ~held
        ):
            continue  # stage 1 of this fold has too few ring windows for k_n
        g_held, g_held_ring = _grams(D, held)
        g_ring = None if total_ring is None or g_held_ring is None else total_ring - g_held_ring
        theta = _estimate_kn_ring(total - g_held, g_ring, D.names)
        p = _theta_params(theta, D.names, terms, 0.0, 0)
        s_, n_ = open_loop_sse(p, q, data, data.starts[sel])
        sse += s_
        cnt += n_
        scored += 1 if n_ else 0
    return math.sqrt(sse / cnt) if cnt and scored >= 2 else math.inf


def missing_inputs(
    windows: Windows,
    recent_days: float = INPUT_RECENT_DAYS,
    min_share: float = INPUT_MIN_SHARE,
) -> tuple[str, ...]:
    """Optional inputs (``"neighbor"``, ``"solar"``) whose value is missing in more than
    half of the windows of the last ``recent_days`` (14) days: not offered to model
    selection (Review Focus 1: a neighbour sensor that dies mid-season must not pin the
    fit to the windows from before it died). No window at all → both missing."""
    ts = np.asarray(windows.ts, dtype=float)
    if ts.size == 0:
        return tuple(t for t, _ in _INPUT_COLUMNS)
    recent = ts >= ts.max() - recent_days * 86400.0
    dropped = []
    for term, field in _INPUT_COLUMNS:
        share = float(np.isfinite(np.asarray(getattr(windows, field))[recent]).mean())
        if share < min_share:
            dropped.append(term)
    return tuple(dropped)


def select_terms(
    build: Callable[[Sequence[str]], ZoneParams],
    score: Callable[[ZoneParams], float],
    *,
    candidates: Sequence[str] = TERMS,
    dropped_inputs: Sequence[str] = (),
    incumbent_terms: Sequence[str] | None = None,
    fixed_terms: Sequence[str] = (),
) -> ZoneParams:
    """Forward selection of the optional terms (spec §3.1, [Bacher & Madsen 2011]).

    Starts from the base model ``build(())``; at each step every remaining candidate is
    added in turn (``build(terms + (t,))``) and scored (``score(params)``, lower is better:
    normally :func:`open_loop_cv`, via :func:`select_model`). The best one is
    kept when it lowers the current error by at least 3 %; otherwise selection stops.
    Candidates whose fit is not ``reliable`` (or scores non-finite) are skipped; an
    implausible base model is still scored as the reference (a missing term can be what
    makes it implausible), but is returned only when no term is kept. Terms in
    ``dropped_inputs`` are never tried; they are reported in ``dropped_inputs``, and each
    tried term's last relative gain in ``selection`` (NaN = its fit was not usable).

    Hysteresis: ``incumbent_terms`` (the structure in use) is kept unless the selected
    set's score is ≥ 3 % lower than the incumbent's, the same margin a term needs to
    enter. A borderline term (gain near 3 %) then does not toggle at every refit: it
    enters at +3 % and leaves only when the set without it is 3 % better. An incumbent
    that uses a term no longer offered (an input dropped), or whose fit is unusable, does
    not hold: the structure change is forced.

    ``"solar"`` (spec §3.5: ships behind model selection at zero cost when rejected) is
    not scored when its fit puts ``s`` at 0: that is the model without the term, its gain
    is 0.

    ``fixed_terms`` (offered candidates the caller keeps without re-scoring them, e.g.
    ``"solar"`` between its daily checks) start the selection: the base is
    ``build(fixed)``, only the other candidates are tried on top of it, and the fixed
    terms get no ``selection`` entry. A fixed base that is not usable (unreliable, or
    ``s`` at 0 for solar) does not hold: the full selection runs instead.
    """
    dropped = tuple(dropped_inputs)
    pool = [t for t in TERMS if t in candidates and t not in dropped]
    current = tuple(t for t in TERMS if t in fixed_terms and t in pool)
    best = build(current)
    if current and (not best.reliable or ("solar" in current and best.s <= 0.0)):
        current = ()
        best = build(current)
    pool = [t for t in pool if t not in current]
    if not best.reliable and best.reason != "implausible":
        return best._replace(dropped_inputs=dropped)
    # an implausible base is still the reference: a missing term can be why it is
    # implausible (e.g. the neighbour loss absorbed into c leaves b_o alone too small)
    best_score = score(best)
    gains: dict[str, float] = {}
    while pool and math.isfinite(best_score) and best_score > 0:
        trial: list[tuple[float, str, ZoneParams]] = []
        for t in pool:
            p = build((*current, t))
            if t == "solar" and p.reliable and p.s <= 0.0:
                # fitted at s = 0 (s ≥ 0): the very model without the term, no gain;
                # its held-out score (the costly part) is not computed
                gains[t] = 0.0
                continue
            sc = score(p) if p.reliable else math.inf
            if not math.isfinite(sc):
                gains[t] = math.nan  # not usable (unreliable fit or no score)
                continue
            gain = 1.0 - sc / best_score
            gains[t] = gain
            trial.append((gain, t, p))
        if not trial:
            break
        gain, t, p = max(trial, key=lambda x: x[0])
        if gain < TERM_KEEP_REL:
            break
        current = tuple(x for x in TERMS if x in (*current, t))
        pool.remove(t)
        best, best_score = p, best_score * (1.0 - gain)
    if incumbent_terms is not None:
        inc = tuple(t for t in TERMS if t in incumbent_terms)
        offered = {t for t in TERMS if t in candidates and t not in dropped}
        if inc != best.terms and set(inc) <= offered:
            p_inc = build(inc)
            s_inc = score(p_inc) if p_inc.reliable else math.inf
            if math.isfinite(s_inc) and (
                not best.reliable
                or not math.isfinite(best_score)
                or best_score > (1.0 - TERM_KEEP_REL) * s_inc
            ):
                best = p_inc
    return best._replace(
        dropped_inputs=dropped, selection=tuple((t, gains[t]) for t in TERMS if t in gains)
    )


def _had_input(windows: Windows, term: str) -> bool:
    field = dict(_INPUT_COLUMNS)[term]
    return bool(np.isfinite(np.asarray(getattr(windows, field), dtype=float)).any())


def select_model(
    windows: Windows,
    ring: FineRing,
    q: np.ndarray,
    *,
    quantum: float,
    tau_h_min: float,
    d_min: int,
    out: np.ndarray | None = None,
    nb: np.ndarray | None = None,
    sun: np.ndarray | None = None,
    prep: RingPrep | None = None,
    old: ZoneParams | None = None,
    incumbent_terms: Sequence[str] | None = None,
    skip_terms: Sequence[str] = (),
    fixed_terms: Sequence[str] = (),
) -> ZoneParams:
    """Model selection at one emitter lag: candidates, score and the dead-neighbour rule.

    - Candidates = :data:`TERMS` minus :func:`missing_inputs` of ``windows`` (an input
      without data in the last 14 days, or never given — e.g. no sun column — is simply
      not offered) and minus an input the ring lacks at more than half of its heating
      starts (the score runs on the ring); the starts require the inputs of every
      candidate, so every term set is scored on the same starts.
    - :func:`select_terms` with ``build`` = :func:`fit_zone` on ``windows`` and ``score``
      = :func:`open_loop_cv` (3-day blocks, 3-hour open-loop RMSE on the ring's held-out
      heating starts; ``q`` = the ring's emitter state at this lag), with
      ``incumbent_terms`` (the structure in use) held by a 3 % hysteresis.
    - **Neighbour lost** (``"neighbor"`` dropped although some windows had a neighbour
      value: the sensor died; Review Focus 1). The exchange ``k_n·(T − T_nb)`` with
      neighbours at their usual offset to the room is then absorbed by ``c`` (it is
      ``k_n·offset``, a constant), so the fit stays a good predictor, but ``b_o`` alone
      understates the loss and the rise check can fail. With ``old`` (the last good set)
      that carries a neighbour exchange — fitted with the term, or itself a set that
      already kept it after the loss (``"neighbor"`` in ``old.dropped_inputs``) and
      ``old.k_n > 0`` — ``k_n`` keeps ``old.k_n``, across any number of refits: the term
      stays out of ``terms`` (no neighbour input to drive it, its mean effect is in
      ``c``), and the plausibility check uses ``b_o + k_n``. Without such an ``old``, an
      implausible fit is reported as ``"neighbor_lost"`` instead of ``"implausible"``.
      Once the sensor reports again (half of the last 14 days), ``"neighbor"`` is a
      candidate again and selection decides as usual.
    - ``skip_terms``: terms not tried this time although their inputs exist (the caller
      re-checks a rejected ``"solar"`` once a day); unlike a dropped input they are not
      reported in ``dropped_inputs``. ``fixed_terms``: offered terms kept without
      re-scoring them (a selected ``"solar"`` between its daily checks; see
      :func:`select_terms`).
    - **Ring too short for k_n** (:func:`ring_supports_neighbor`; ``k_n`` is fitted on
      ring windows only when there are archive windows): handled like a lost neighbour,
      but flagged ``neighbor_ring_short`` and never reported as ``"neighbor_lost"``.
    """
    dropped = list(missing_inputs(windows))
    data = open_loop_data(ring, out=out, nb=nb, sun=sun, prep=prep, qs=(q,))
    for term, arr in (("neighbor", data.nb), ("solar", data.sun)):
        # the open-loop score needs the input on the ring too (it may be in the archive
        # windows only): missing in more than half of the ring's starts → not offered
        if term in dropped:
            continue
        have = 0.0
        if arr is not None and len(data.starts):
            have = float(np.isfinite(arr[data.starts]).mean())
        if have < INPUT_MIN_SHARE:
            dropped.append(term)
    ring_short = False
    gate_mask = tuple(t for t in TERMS if t not in dropped)  # candidates before the gate
    if "neighbor" not in dropped and not ring_supports_neighbor(
        windows, quantum=quantum, mask_terms=gate_mask
    ):
        # k_n is identified on the ring windows only: a ring too short for it is handled
        # like a lost neighbour (last good k_n kept, else the term is not offered), but
        # the sensor works: ``neighbor_ring_short`` keeps it apart from a lost one
        dropped.append("neighbor")
        ring_short = True
    dropped = [t for t in TERMS if t in dropped]
    cands = tuple(t for t in TERMS if t not in dropped and t not in skip_terms)
    require = tuple(t for t in cands if t in ("neighbor", "solar"))
    if require:
        data = open_loop_data(ring, out=out, nb=nb, sun=sun, prep=prep, qs=(q,), require=require)
    p = select_terms(
        lambda terms: fit_zone(windows, terms, quantum=quantum, tau_h_min=tau_h_min, d_min=d_min),
        lambda m: open_loop_cv(windows, m.terms, quantum=quantum, data=data, q=q, candidates=cands),
        candidates=cands,
        dropped_inputs=tuple(dropped),
        incumbent_terms=incumbent_terms,
        fixed_terms=fixed_terms,
    )
    if "neighbor" in dropped and _had_input(windows, "neighbor"):
        carries_kn = (
            old is not None
            and old.k_n > 0
            and ("neighbor" in old.terms or "neighbor" in old.dropped_inputs)
        )
        if carries_kn:
            assert old is not None
            p = p._replace(k_n=float(old.k_n))
            if p.reason in (None, "implausible"):
                ok = plausible(p)[0]
                p = p._replace(reliable=ok, reason=None if ok else "implausible")
        elif p.reason == "implausible" and not ring_short:
            p = p._replace(reason="neighbor_lost")
    return p._replace(neighbor_ring_short=ring_short)


# ----- stability ----------------------------------------------------------------------
STEP_REL_PER_DAY = 0.20  # published parameters move ≤ 20 % per day once ready
STEP_FREE_BETTER = 0.10  # ...unless the new set's held-out error is ≥ 10 % better
# scale of a parameter whose old value is (near) 0: the 20 % applies to max(|old|, this)
STEP_FLOOR = {"a": 0.1, "b_o": 0.002, "k_n": 0.002, "c": 0.05, "s": 0.05, "a1": 0.001}


def limit_step(
    new: ZoneParams, old: ZoneParams | None, days: float, better_by: float
) -> ZoneParams:
    """Stability rule (spec §3.2): limit how far a refit moves the published parameters.

    Each of ``a, b_o, k_n, c, s, a1`` may move at most ``0.2 · days`` × its old magnitude
    (``max(|old|, floor)`` with a small per-parameter floor, so that a parameter at 0 can
    leave it; ``a, b_o, k_n, s, a1`` stay ≥ 0). ``new`` is returned unchanged when there
    is no ``old`` set, when ``new`` is not reliable (it is not published anyway), when
    its held-out error is better by ``better_by`` ≥ 0.10, or when the terms changed (the
    parameters mean other things and are not comparable; term changes are rate-limited
    upstream by the 3 % hysteresis of :func:`select_terms`, and a forced one — an input
    lost — must pass). A change of the emitter lag
    alone is clamped like any refit: a near-tie between two slab lags moves ``a`` by
    ~50 % and must not pass on its own. If the clamped mix fails :func:`plausible` it is
    marked ``"implausible"``. ``days`` = time since ``old`` was fitted.
    """
    if old is None or not new.reliable or better_by >= STEP_FREE_BETTER or new.terms != old.terms:
        return new
    rel = STEP_REL_PER_DAY * max(0.0, float(days))
    upd: dict[str, float] = {}
    for name, floor in STEP_FLOOR.items():
        o, v = float(getattr(old, name)), float(getattr(new, name))
        span = rel * max(abs(o), floor)
        v = min(max(v, o - span), o + span)
        if name != "c":
            v = max(0.0, v)
        upd[name] = v
    p = new._replace(**upd)
    if not plausible(p)[0]:
        return p._replace(reliable=False, reason="implausible")
    return p


# ----- companion node of the rest of the house (Task 6.2) ------------------------------
HOUSE_HORIZONS_H = (3, 6, 12, 24)  # horizons the companion node is validated on
HOUSE_ORIGIN_STRIDE_H = 3  # one held-out run every 3 hours
ALONE_Q_MIN = 0.3  # an `alone`-like run: the zone's mean q over its first 3 h at least this
ALONE_QH_MAX = 0.3  # ... and the siblings' mean q over the horizon at most this
ALONE_RISE_MIN_K = 0.5  # ... and for the heat-up rate, a true rise of at least this
ALONE_RATE_MAX = 1.5  # the published `alone` minutes are lengthened by at most this
ALONE_MIN_RUNS = 8  # held-out rising `alone`-like runs needed for a horizon's rate
HOUSE_MIN_ORIGINS = 20  # held-out runs needed at a horizon before it can be switched on
_HOUSE_NAMES = ["a_h", "b_h", "k_z", "c"]  # "c": the free, clipped constant of _estimate


def _house_design(windows_nb: Windows) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(X, y, w, usable)`` of the companion equation's windows (:func:`house_windows`)."""
    X = (
        np.column_stack(
            [
                np.asarray(windows_nb.Iq, dtype=float),
                -np.asarray(windows_nb.Iout, dtype=float),
                -np.asarray(windows_nb.Inb, dtype=float),
                np.asarray(windows_nb.hours, dtype=float),
            ]
        )
        if len(windows_nb.y)
        else np.empty((0, 4))
    )
    y = np.asarray(windows_nb.y, dtype=float)
    w = np.asarray(windows_nb.w, dtype=float)
    usable = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    return X, y, w, usable


def _house_params(theta: np.ndarray) -> HouseParams:
    a_h, b_h, k_z, c_h = (float(v) for v in theta)
    return HouseParams(a_h, b_h, k_z, c_h, False, ())


def fit_house(windows_nb: Windows) -> HouseParams:
    """Weighted NNLS of the companion equation over its 6-hour windows
    (:func:`rtm_core.features.house_windows`, spec §3.1)::

        dT_nb/dt = a_h·q_h − b_h·(T_nb − T_out) − k_z·(T_nb − T) + c_h

    ``a_h, b_h, k_z ≥ 0``; ``c_h`` free, clipped to ±0.5 K/h with the others refitted
    (the room fit's rule). A house signal that is 0 everywhere (no heated sibling) leaves
    ``a_h`` at 0. Fewer than 48 usable windows: the zero node. The result is never
    ``enabled``: :func:`validate_house` decides that against frozen neighbours.
    """
    X, y, w, ok = _house_design(windows_nb)
    if int(ok.sum()) < MIN_WINDOWS:
        return HouseParams(0.0, 0.0, 0.0, 0.0, False, ())
    return _house_params(_estimate(_Gram.of(X[ok], y[ok], w[ok]), list(_HOUSE_NAMES)))


def _alone_time_ratio(
    t: np.ndarray, ks: np.ndarray, traj: np.ndarray, hz: int
) -> tuple[float | None, int]:
    """Held-out `alone`-like runs from origins ``ks`` with simulated hourly trajectories
    ``traj`` (runs × hours, hour ``j + 1`` in column ``j``): Σ true / Σ simulated hours to
    half the true rise at ``hz`` hours (linear between the hours), over the runs that
    rise by more than ``ALONE_RISE_MIN_K`` and whose simulation gets there within ``hz``;
    ``(None, 0)`` without such runs. > 1: the simulation heats too fast."""

    if not len(ks):
        return None, 0
    true = t[ks[:, None] + np.arange(hz + 1)[None, :]]
    sim = np.column_stack([true[:, 0], traj[:, :hz]])
    rise = true[:, -1] - true[:, 0]
    ok = np.isfinite(true).all(axis=1) & np.isfinite(sim).all(axis=1) & (rise > ALONE_RISE_MIN_K)
    level = true[:, 0] + 0.5 * rise

    def cross(path: np.ndarray) -> np.ndarray:
        """Hours to ``level`` per run (linear between the hours), NaN when not reached."""
        hit = path >= level[:, None]
        k = np.argmax(hit, axis=1)
        got = hit.any(axis=1)
        r = np.arange(len(path))
        lo = path[r, np.maximum(k - 1, 0)]
        hi = path[r, k]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(hi > lo, (level - lo) / (hi - lo), 1.0)
        out = np.where(k == 0, 0.0, k - 1 + frac)
        return np.where(got, out, np.nan)

    a, b = cross(true), cross(sim)
    ok &= np.isfinite(a) & np.isfinite(b) & (b > 0)
    n = int(ok.sum())
    if not n or b[ok].sum() <= 0:
        return None, n
    return float(a[ok].sum() / b[ok].sum()), n


def house_held(
    wts: np.ndarray, wend: np.ndarray, block_lo: np.ndarray, day_s: float, reach_s: float
) -> np.ndarray:
    """Windows ``[wts, wend)`` held out of a fold: those that overlap a held-out block
    ``[lo, lo + day_s)`` or the ``reach_s`` after it (a held-out run that starts near a
    block's end runs up to the longest horizon into the next block; review M1).
    ``block_lo`` sorted."""
    lo = np.asarray(block_lo, dtype=float)
    if not len(lo):
        return np.zeros(len(wts), dtype=bool)
    hi = lo + day_s + reach_s
    a = np.minimum(np.searchsorted(hi, wts, side="right"), len(lo) - 1)
    return (wts < hi[a]) & (wend > lo[a])


def validate_house(
    p: ZoneParams,
    data: HouseData,
    windows_nb: Windows,
    house: HouseParams,
    *,
    horizons: Sequence[int] = HOUSE_HORIZONS_H,
    block_days: float = CV_BLOCK_DAYS,
    folds: int = CV_FOLDS,
) -> tuple[HouseParams, dict[str, Any]]:
    """Blocked-CV comparison of the companion node with frozen neighbours per horizon
    (spec §3.3 "Honest limit": the node is used only where its held-out error beats
    frozen neighbours for that zone and horizon).

    Held-out runs start every 3 hours on the hourly ``data`` (an hour with the room and
    neighbour means and every input up to the longest horizon). Time is cut into 3-day
    blocks dealt round-robin to 5 folds; for each fold the node is refitted on the
    windows that neither start nor end in the fold's blocks (Gram updates, as
    :func:`open_loop_cv`), and each run of the fold is simulated hour by hour
    (:func:`rtm_core.simulate.hourly_rollouts`, the inputs of a step = the mean of the
    two hour means it spans) with the zone's parameters ``p`` and the recorded heat,
    outdoor, sun and house signal: once with the neighbours frozen at the start, once
    with the node. The room's error at each horizon gives one RMSE per horizon and arm.

    ``p`` is fitted on all the data (the same for both arms: the comparison is of the
    neighbour treatment). ``horizons_ok`` = the horizons with ≥ 20 runs where the node's
    RMSE is not above the frozen one; ``enabled`` = one of them improves by ≥ 3 % (the
    rule of every candidate term, spec §3.1). A zone without the neighbour term (``k_n``
    not used) has nothing to choose: not enabled. Returns the node (``house``, with
    ``enabled`` / ``horizons_ok`` set; ``()`` when not enabled) and the scores.
    """
    off = house._replace(enabled=False, horizons_ok=())
    k_n, s, _ = room_terms(p)
    if k_n <= 0 or not p.reliable:
        return off, {"reason": "no_neighbor_term"}
    ts = np.asarray(data.ts, dtype=float)
    n = len(ts)
    H = int(max(horizons))
    t, nb, out, q, qh = (
        np.asarray(x, dtype=float) for x in (data.t, data.nb, data.out, data.q, data.q_h)
    )
    # the solar index only where the zone uses it; then an hour without it is unknown input
    sun = np.asarray(data.sun, dtype=float) if s > 0 else np.zeros(n)
    inputs_ok = np.isfinite(out) & np.isfinite(q) & np.isfinite(qh) & np.isfinite(sun)
    c_bad = np.concatenate(([0], np.cumsum(~inputs_ok)))
    ks = np.arange(0, max(0, n - H), HOUSE_ORIGIN_STRIDE_H)
    ks = ks[(c_bad[ks + H + 1] - c_bad[ks] == 0) & np.isfinite(t[ks]) & np.isfinite(nb[ks])]
    X, y, w, ok = _house_design(windows_nb)
    scores: dict[str, Any] = {"origins": int(len(ks))}
    if len(ks) < HOUSE_MIN_ORIGINS or int(ok.sum()) < MIN_WINDOWS:
        return off, {**scores, "reason": "too_few_runs"}
    # step j of a run from k: the mean of the hour means k + j and k + j + 1
    idx = ks[:, None] + np.arange(H)[None, :]

    def mid(x: np.ndarray) -> np.ndarray:
        return 0.5 * (x[idx] + x[idx + 1])

    q_s, qh_s, out_s, sun_s = mid(q), mid(qh), mid(out), mid(sun)
    truth = t[ks[:, None] + np.asarray(horizons)[None, :]]  # (runs, horizons)
    hcol = np.asarray(horizons) - 1
    frozen = hourly_rollouts(p, None, t[ks], nb[ks], q_s, qh_s, out_s, sun_s)[:, hcol]
    node = np.full_like(frozen, np.nan)
    traj = np.full((len(ks), H), np.nan)  # the held-out node runs, hour by hour
    wts = np.asarray(windows_nb.ts, dtype=float)
    origin = min(float(ts[ks].min()), float(wts.min()) if len(wts) else math.inf)
    day = block_days * 86400.0
    rblock = ((ts[ks] - origin) // day).astype(np.int64)
    rfold = rblock % folds
    wend = wts + np.asarray(windows_nb.hours, dtype=float) * 3600.0
    total = _Gram.of(X[ok], y[ok], w[ok])
    scored = 0
    for f in range(folds):
        sel = rfold == f
        if not sel.any():
            continue
        blocks = np.unique(rblock[sel])
        held = ok & house_held(wts, wend, origin + blocks * day, day, H * 3600.0)
        if int(ok.sum()) - int(held.sum()) < MIN_WINDOWS:
            continue
        g = total - _Gram.of(X[held], y[held], w[held])
        hf = _house_params(_estimate(g, list(_HOUSE_NAMES)))
        traj[sel] = hourly_rollouts(
            p, hf, t[ks[sel]], nb[ks[sel]], q_s[sel], qh_s[sel], out_s[sel], sun_s[sel]
        )
        node[sel] = traj[sel][:, hcol]
        scored += 1
    rmse: dict[str, dict[str, Any]] = {}
    good: list[int] = []
    best_gain = -math.inf
    for i, hz in enumerate(horizons):
        use = np.isfinite(truth[:, i]) & np.isfinite(node[:, i])
        cnt = int(use.sum())
        if cnt == 0:
            rmse[str(hz)] = {"companion": None, "frozen": None, "n": 0}
            continue
        e_c = math.sqrt(float(np.mean((node[use, i] - truth[use, i]) ** 2)))
        e_f = math.sqrt(float(np.mean((frozen[use, i] - truth[use, i]) ** 2)))
        rmse[str(hz)] = {"companion": round(e_c, 4), "frozen": round(e_f, 4), "n": cnt}
        if scored >= 2 and cnt >= HOUSE_MIN_ORIGINS and e_c <= e_f:
            good.append(int(hz))
            if e_f > 0:
                best_gain = max(best_gain, 1.0 - e_c / e_f)
    # held-out runs like an `alone` pre-heat: the zone heats from the start, the siblings
    # stay off over the horizon; the node's signed error there (K, + = too warm) and, on
    # the runs that rise, simulated / true rise (> 1: the node heats too fast)
    alone_bias: dict[str, dict[str, Any]] = {}
    heat0 = q_s[:, : min(3, H)].mean(axis=1) >= ALONE_Q_MIN
    for i, hz in enumerate(horizons):
        like = heat0 & (qh_s[:, :hz].mean(axis=1) <= ALONE_QH_MAX)
        use = like & np.isfinite(truth[:, i]) & np.isfinite(node[:, i])
        cnt = int(use.sum())
        b = float(np.mean(node[use, i] - truth[use, i])) if cnt else None
        # time domain: true / simulated hours to half the true rise of the horizon
        ratio, n_up = _alone_time_ratio(t, ks[use], traj[use], hz)
        alone_bias[str(hz)] = {
            "bias": None if b is None else round(b, 4),
            "time_ratio": None if ratio is None else round(ratio, 4),
            "n": cnt,
            "n_rise": n_up,
        }
    scores.update({"rmse": rmse, "folds": scored, "alone_bias": alone_bias})
    if not good or best_gain < TERM_KEEP_REL:
        return off, {**scores, "reason": "not_better_than_frozen"}
    rate = tuple(
        (int(hz), min(ALONE_RATE_MAX, max(1.0, float(v["time_ratio"]))))
        for hz, v in ((int(k), alone_bias[k]) for k in alone_bias)
        if hz in good and v["n_rise"] >= ALONE_MIN_RUNS and v["time_ratio"] is not None
    )
    return house._replace(enabled=True, horizons_ok=tuple(good), alone_rate=rate), scores
