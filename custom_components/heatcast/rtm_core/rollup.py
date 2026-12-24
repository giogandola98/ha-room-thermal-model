"""Roll the fine 5-minute ring up into hourly archive rows.

:func:`rollup` is a pure function of the ring: calling it again on the same ring (or on a
later, overlapping ring) yields the same rows for the same hours, so feeding the result to
:class:`~rtm_core.archive.HourlyArchive` (idempotent per ``ts``) can never duplicate or
reorder an hour, whatever the clock did while the data were collected (HA down for days,
DST, clock jumping backwards: the ring is a regular grid in UTC epoch seconds).
"""

from __future__ import annotations

import math

import numpy as np

from .features import (
    GLITCH_JUMP_K,
    MAX_INTERP_HOURS,
    glitch_mask,
    interpolate_steps,
    throttle_mask,
)
from .ring import FineRing
from .types import F_EXCLUDED, F_GLITCH, F_THROTTLE, F_WINDOW, HourRow

HOUR_S = 3600
MIN_VALID_MIN = 30  # an hour with fewer minutes of indoor data is not emitted


def _mean(values: list[float | None] | np.ndarray) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else None


def rollup(
    ring: FineRing,
    q: np.ndarray,
    sun: np.ndarray | None,
    upto_ts: float,
    u: np.ndarray,
    q_lag: tuple[float, float] | None = None,
) -> list[HourRow]:
    """Hourly rows for every complete UTC hour of ``ring`` that ends at or before ``upto_ts``.

    ``q`` is the per-row heat effort (0..1, NaN = missing) and ``sun`` the per-row solar
    index (or ``None``), both aligned with the ring rows. Hours are UTC-aligned
    (``ts`` % 3600 == 0); an hour is emitted only when the ring covers all of it and at
    least ``MIN_VALID_MIN`` minutes have an indoor value (``valid_min`` counts those
    minutes). Rows come back in increasing ``ts`` order, one per hour.

    Per hour:

    - ``t_start`` / ``t_end``: indoor staircase, linearly interpolated between change
      points (``interpolate_steps``), at the hour's first row and at the first row of the
      next hour (the hour boundary); if the boundary row is missing (end of the ring, a gap)
      the first/last valid interpolated value inside the hour is used. ``t_mean`` is the mean
      of the interpolated rows.
    - ``out_sensor`` / ``out_weather`` / ``nb_mean`` / ``setpoint``: means of the ring's
      outdoor, weather, neighbour and setpoint columns (``None`` when no row has a value).
    - ``q_mean``: the mean of ``q``; ``u_mean``: the mean of ``u`` (the delivered heat
      signal before the emitter lag, from which the archive windows recompute ``q`` when
      the searched lag differs); ``q_tau_min`` / ``q_d_min``: ``q_lag``, the ``(τ_h, d)``
      in minutes ``q`` was computed with (``None`` = unknown).
    - ``sun``: mean of ``sun`` (``None`` when not given); ``cloud``: mean of the ring's
      cloud column (``None`` when no row has a value).
    - ``flags`` (OR-ed over the hour): ``F_WINDOW`` from ``ring.window``, ``F_EXCLUDED``
      from ``ring.excluded``, ``F_THROTTLE`` from :func:`~rtm_core.features.throttle_mask`,
      ``F_GLITCH`` from :func:`~rtm_core.features.glitch_mask`.

    Rows flagged ``F_GLITCH`` / ``F_EXCLUDED`` / ``F_WINDOW`` / ``F_THROTTLE`` are *not*
    removed or masked: their samples stay in the means and in ``valid_min``. The flags are
    information for the consumer, which filters on them (the archive keeps everything).

    Raises ``ValueError`` when ``ring.start_ts`` is not on the step grid (a multiple of the
    step in UTC epoch seconds): row indices of an hour would not be well defined.
    """
    n = len(ring)
    if len(q) != n or (sun is not None and len(sun) != n) or len(u) != n:
        raise ValueError("rollup: q, u and sun must have one value per ring row")
    start = ring.start_ts
    if start is None or n == 0:
        return []
    step_s = ring.step_s
    if abs(start / step_s - round(start / step_s)) > 1e-6:
        raise ValueError("rollup: ring.start_ts is not on the step grid")
    per_hour = HOUR_S / step_s
    if per_hour != int(per_hour):
        raise ValueError("rollup: ring step must divide one hour")
    per = int(per_hour)

    end = min(ring.end_ts or start, upto_ts)
    h = math.ceil(start / HOUR_S - 1e-9) * HOUR_S
    max_rows = int(round(MAX_INTERP_HOURS * 60.0 / ring.step_minutes))
    cloud = ring.cloud_col()
    stair = interpolate_steps(ring.indoor, ring.excluded, max_rows, GLITCH_JUMP_K)
    throttle = throttle_mask(ring)
    glitch = glitch_mask(ring.indoor)

    rows: list[HourRow] = []
    while h + HOUR_S <= end + 1e-6:
        k0 = int(round((h - start) / step_s))
        k1 = k0 + per
        sl = slice(k0, k1)
        valid = [v for v in stair[sl] if v is not None]
        valid_min = round(sum(1 for v in ring.indoor[sl] if v is not None) * ring.step_minutes)
        if valid and valid_min >= MIN_VALID_MIN:
            first = stair[k0] if stair[k0] is not None else valid[0]
            boundary = stair[k1] if k1 < n else None
            last = boundary if boundary is not None else valid[-1]
            flags = 0
            if any(ring.window[sl]):
                flags |= F_WINDOW
            if any(ring.excluded[sl]):
                flags |= F_EXCLUDED
            if any(throttle[sl]):
                flags |= F_THROTTLE
            if any(glitch[sl]):
                flags |= F_GLITCH
            q_mean = _mean(q[sl])
            rows.append(
                HourRow(
                    ts=int(h),
                    t_start=float(first),
                    t_end=float(last),
                    t_mean=sum(valid) / len(valid),
                    out_sensor=_mean(ring.outdoor[sl]),
                    out_weather=_mean(ring.weather[sl]),
                    nb_mean=_mean(ring.neighbor[sl]),
                    u_mean=_mean(u[sl]),
                    q_mean=q_mean,
                    sun=None if sun is None else _mean(sun[sl]),
                    setpoint=_mean(ring.setpoint[sl]),
                    valid_min=int(valid_min),
                    flags=flags,
                    q_tau_min=None if q_lag is None else float(q_lag[0]),
                    q_d_min=None if q_lag is None else float(q_lag[1]),
                    cloud=_mean(cloud[sl]),
                )
            )
        h += HOUR_S
    return rows
