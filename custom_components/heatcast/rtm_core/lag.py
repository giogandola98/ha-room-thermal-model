"""Emitter state ``q`` from the heat signal ``u`` (numpy only, no other core imports).

``q`` is the first-order lag (time constant ``τ_h``) of ``u`` after a pure transport
delay ``d`` (spec §3.1): ``dq/dt = (u(t − d) − q) / τ_h``. A leaf module, so that both the
window builders (:mod:`rtm_core.features`) and the lag search (:mod:`rtm_core.emitter`)
can import it.
"""

from __future__ import annotations

import math

import numpy as np

TAINT_TAUS = 3.0  # after an unknown input the state is unknown for this many time constants


_BLOCK = 64


def _first_order(v: np.ndarray, alpha: float, s0: float | None = None) -> np.ndarray:
    """``s_k = s_{k−1} + α·(v_k − s_{k−1})`` from ``s_{−1} = s0`` (default ``v_0``),
    vectorised in blocks of 64 rows (a small lower-triangular matrix product per block, a
    short loop over the blocks for the carried state)."""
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
    state = float(v[0]) if s0 is None else float(s0)
    for b in range(nb):
        S[b] = state
        state = P[-1] * state + C[b, -1]
    return (C + S[:, None] * P[None, :]).reshape(-1)[:m]


def lowpass(
    u: np.ndarray,
    tau_min: float,
    d_rows: int,
    step_min: float = 5.0,
    *,
    q0: float | None = None,
) -> np.ndarray:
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
    - ``q0`` (forward simulation, :mod:`rtm_core.simulate`): the state is known at the
      start. The filter starts from ``q0`` instead of the first input, the start is not
      tainted, and the first ``d_rows`` rows of the delayed result are ``q0`` (the input
      still in transit is taken as the steady input of state ``q0``). Unknown inputs are
      handled as above.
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
            q[known] = _first_order(u[known], alpha, q0)
            idx = np.arange(n)
            start = -1 if q0 is None else -(taint + 1)  # a known start is not tainted
            last_unknown = np.maximum.accumulate(np.where(known, start, idx))
            q[idx - last_unknown <= taint] = np.nan
    if d_rows:
        out = np.full(n, np.nan if q0 is None else float(q0))
        if d_rows < n:
            out[d_rows:] = q[: n - d_rows]
        return out
    return q


def transit_state(
    u: np.ndarray,
    tau_min: float,
    d_rows: int,
    k: int,
    step_min: float = 5.0,
    *,
    undelayed: np.ndarray | None = None,
) -> tuple[float, tuple[float, ...]] | None:
    """Emitter state for a forward simulation that starts at row ``k`` of ``u`` (rows
    ``< k`` are the past): the undelayed lag state after row ``k − d_rows − 1`` and the
    inputs of rows ``k − d_rows .. k − 1``, still in transit (they arrive over the first
    ``d_rows`` rows of the simulation). ``None`` when one of them is unknown or the past
    is too short. ``undelayed``: ``lowpass(u, tau_min, 0)`` when already computed.
    """
    u = np.asarray(u, dtype=float)
    if d_rows < 0 or k - d_rows < 1 or k > len(u):
        return None
    h = u[k - d_rows : k]
    if not np.isfinite(h).all():
        return None
    f = lowpass(u[: k - d_rows], tau_min, 0, step_min) if undelayed is None else undelayed
    q0 = float(f[k - d_rows - 1])
    if not math.isfinite(q0):
        return None
    return q0, tuple(float(x) for x in h)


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
