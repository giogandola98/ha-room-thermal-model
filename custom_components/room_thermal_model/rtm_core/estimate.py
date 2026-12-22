"""Integral-balance estimator (numpy only): small NNLS and the per-zone fit."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations

import numpy as np

from .features import Windows
from .types import ZoneParams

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


def _solve(X: np.ndarray, y: np.ndarray, w: np.ndarray, free: Sequence[int]) -> np.ndarray:
    """``nnls_small`` on columns standardised to unit weighted RMS (signs unchanged)."""
    scale = np.sqrt((w[:, None] * X * X).sum(axis=0) / max(float(w.sum()), 1e-300))
    scale[~(scale > 0)] = 1.0
    return nnls_small(X / scale, y, w, free) / scale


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
    24 heating windows ``Iq > 0.3·hours``) → ``"no_heating_contrast"``; fewer than 48
    windows after the throttle drop and the acceptance test → ``"too_few_windows"``;
    :func:`plausible` fails → ``"implausible"``.
    ``tau_h_min`` / ``d_min`` (the emitter lag ``Iq`` was built with) are echoed.
    """
    bad = [t for t in terms if t not in TERMS]
    if bad:
        raise ValueError(f"unknown terms: {bad}")
    used = tuple(t for t in TERMS if t in terms)
    y = np.asarray(windows.y, dtype=float)
    iq = np.asarray(windows.Iq, dtype=float)
    hours = np.asarray(windows.hours, dtype=float)
    w = np.asarray(windows.w, dtype=float)
    cols: list[np.ndarray] = [iq, -np.asarray(windows.Iout, dtype=float), hours]
    names = ["a", "b_o", "c"]
    for term, field, name, sign in (
        ("neighbor", windows.Inb, "k_n", -1.0),
        ("solar", windows.Isun, "s", 1.0),
        ("cold_gain", windows.Iq_cold, "a1", 1.0),
    ):
        if term in used:
            cols.append(sign * np.asarray(field, dtype=float))
            names.append(name)
    X = np.column_stack(cols) if len(y) else np.empty((0, len(cols)))
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(w) & (w > 0) & (hours > 0)
    n_usable = int(ok.sum())

    reason: str | None = None
    if n_usable < MIN_WINDOWS:
        reason = "too_few_windows"
    else:
        rate = iq[ok] / hours[ok]
        n_heating = int((rate > HEATING_SHARE).sum())
        if float(rate.std()) < CONTRAST_MIN_STD or n_heating < CONTRAST_MIN_HEATING:
            reason = "no_heating_contrast"
    if windows.throttled is not None:
        ok &= ~np.asarray(windows.throttled, dtype=bool)
    if quantum > 0:
        with np.errstate(divide="ignore"):
            rel = quantum * math.sqrt(1.0 / 6.0) / np.abs(y)
        ok &= ~((iq > HEATING_SHARE * hours) & (rel > QUANT_MAX_REL))
    n_fit = int(ok.sum())
    if reason is None and n_fit < MIN_WINDOWS:
        reason = "too_few_windows"

    est = dict.fromkeys(("a", "b_o", "k_n", "c", "s", "a1"), 0.0)
    if n_fit >= len(names):
        Xf, yf, wf = X[ok], y[ok], w[ok]
        ci = names.index("c")
        theta = _solve(Xf, yf, wf, free=(ci,))
        if abs(theta[ci]) > C_MAX:
            c = math.copysign(C_MAX, theta[ci])
            rest = [j for j in range(len(names)) if j != ci]
            sub = _solve(Xf[:, rest], yf - c * Xf[:, ci], wf, free=())
            theta = np.zeros(len(names))
            theta[rest] = sub
            theta[ci] = c
        for name, v in zip(names, theta, strict=True):
            est[name] = float(v)
    p = ZoneParams(
        a=est["a"],
        b_o=est["b_o"],
        k_n=est["k_n"],
        c=est["c"],
        s=est["s"],
        a1=est["a1"],
        tau_h_min=float(tau_h_min),
        d_min=int(d_min),
        terms=used,
        reliable=False,
        reason=reason,
        n_windows=n_fit,
    )
    if reason is None and not plausible(p)[0]:
        reason = "implausible"
    return p._replace(reliable=reason is None, reason=reason)
