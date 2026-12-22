"""Per-row feature helpers on the fine ring: staircase interpolation and row masks.

- :func:`interpolate_steps`: linear interpolation of the indoor staircase (moved here from
  ``fit.py``, which re-exports it).
- :func:`throttle_mask`: rows whose reported effort is not the heat delivered (valve
  throttling near the setpoint), derived from :func:`rtm_core.episodes.learning_effort`.
- :func:`glitch_mask`: isolated indoor jumps that revert within two rows.
"""

from __future__ import annotations

from .episodes import learning_effort
from .ring import FineRing

GLITCH_JUMP_K = 1.5  # an isolated jump larger than this between consecutive rows is a glitch
MAX_INTERP_HOURS = 3.0  # longest plateau bridged by the change-point interpolation
GLITCH_MAX_ROWS = 2  # ...if the value is back within GLITCH_JUMP_K of the baseline by then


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


def throttle_mask(ring: FineRing) -> list[bool]:
    """True where the ring's reported effort is dropped by :func:`learning_effort`.

    Only rows that *have* an effort count (a missing effort is "unknown", not throttling).
    Regulation plateaus are not included: this is the valve-throttling criterion alone.
    """
    learned = learning_effort(ring)
    return [
        raw is not None and kept is None for raw, kept in zip(ring.effort, learned, strict=True)
    ]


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
