"""Integral-balance estimator building blocks (numpy only)."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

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
