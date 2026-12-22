"""Emitter state: the heat a radiator or slab actually releases, from the heat signal.

``q`` is the first-order lag (time constant ``τ_h``) of the delivered heat signal ``u``
after a pure transport delay ``d`` (spec §3.1)::

    dq/dt = (u(t − d) − q) / τ_h

The lag search over ``(τ_h, d)`` lives here too (Task 2.3).
"""

from __future__ import annotations

import math

import numpy as np

TAINT_TAUS = 3.0  # after an unknown input the state is unknown for this many time constants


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
        state = math.nan
        unknown_left = taint
        for k in range(n):
            v = u[k]
            if not math.isfinite(v):
                unknown_left = taint
                continue
            if state != state:  # first known input
                state = v
            else:
                state += alpha * (v - state)
            if unknown_left > 0:
                unknown_left -= 1
            else:
                q[k] = state
    if d_rows:
        out = np.full(n, np.nan)
        if d_rows < n:
            out[d_rows:] = q[: n - d_rows]
        return out
    return q
