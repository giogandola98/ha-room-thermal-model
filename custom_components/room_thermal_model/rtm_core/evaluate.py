"""Shared evaluation metrics: heat-up targets, error summary, open-loop errors.

Pure functions on the 5-minute grid (``Grid``), used by tests and benchmarks to compare
model versions on the same footing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .grid import Grid

EFFORT_ON = 0.5  # effort above this counts as heating
MIN_IDLE_ROWS = 12  # idle rows needed before a heat-up (1 h at 5 min)
MAX_PAUSE_ROWS = 3  # heating pauses up to this long are merged into one heat-up
MIN_RISE_K = 0.8  # the heat-up must lift the room at least this much
TARGET_MARGIN_K = 0.3  # target = min(setpoint max, top) - margin
TOP_LOOKAHEAD_ROWS = 6  # indoor keeps rising a little after the effort stops
LATE_MIN = 30.0  # "late" = predicted this many minutes too early/late (actual - pred > this)


@dataclass(frozen=True)
class HeatUp:
    k0: int  # first heating row
    target_c: float
    actual_min: float  # minutes from the start of row k0 until indoor reaches target_c
    t0_c: float  # indoor temperature at row k0


def _heating(ring: Grid, k: int) -> bool:
    e = ring.effort[k]
    return e is not None and e > EFFORT_ON


def _heat_runs(ring: Grid) -> list[tuple[int, int]]:
    """(first, last) heating rows of each run, pauses of <= MAX_PAUSE_ROWS merged."""
    runs: list[list[int]] = []
    for k in range(len(ring)):
        if not _heating(ring, k):
            continue
        if runs and k - runs[-1][1] - 1 <= MAX_PAUSE_ROWS:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    return [(a, b) for a, b in runs]


def heatup_targets(ring: Grid) -> list[HeatUp]:
    """Heat-ups with their reference target and the real time taken to reach it.

    A heat-up starts at effort > 0.5 after at least ``MIN_IDLE_ROWS`` idle rows, rises the
    room by >= 0.8 K, and the target is ``min(setpoint_max, top) - 0.3`` (``top`` = highest
    indoor value during and shortly after the heating run). Heat-ups whose target is never
    reached, or with gaps in the indoor data, are skipped.
    """
    out: list[HeatUp] = []
    n = len(ring)
    prev_end = -(10**9)
    for first, last in _heat_runs(ring):
        idle_before = first - prev_end - 1
        prev_end = last
        if idle_before < MIN_IDLE_ROWS or first == 0:
            continue
        end = min(n - 1, last + TOP_LOOKAHEAD_ROWS)
        window = ring.indoor[first : end + 1]
        if any(v is None for v in window):
            continue
        vals: list[float] = [v for v in window if v is not None]
        t0, top = vals[0], max(vals)
        if top - t0 < MIN_RISE_K:
            continue
        sps = [s for s in ring.setpoint[first : end + 1] if s is not None]
        ref = min(max(sps), top) if sps else top
        target = ref - TARGET_MARGIN_K
        if target <= t0:
            continue
        for j in range(1, len(vals)):
            if vals[j] >= target:
                frac = (target - vals[j - 1]) / (vals[j] - vals[j - 1])
                minutes = (j - 1 + frac) * ring.step_minutes
                if minutes > 0:
                    out.append(HeatUp(first, target, minutes, t0))
                break
    return out


def summarize(pred_min: Sequence[float | None], actual_min: Sequence[float]) -> dict[str, Any]:
    """Error summary of predicted vs actual heat-up minutes (pairs with no prediction skipped).

    ``bias`` = mean(pred - actual) (negative: predicted too early, i.e. the room is late),
    ``mae`` = mean |pred - actual|, ``rel_mae`` = mae / mean(actual),
    ``late30_share`` = share of heat-ups reached more than 30 min after the prediction.
    """
    pairs = [(p, a) for p, a in zip(pred_min, actual_min, strict=True) if p is not None]
    n = len(pairs)
    if not n:
        return {"n": 0, "bias": None, "mae": None, "rel_mae": None, "late30_share": None}
    errs = [p - a for p, a in pairs]
    mae = sum(abs(e) for e in errs) / n
    mean_actual = sum(a for _, a in pairs) / n
    return {
        "n": n,
        "bias": sum(errs) / n,
        "mae": mae,
        "rel_mae": mae / mean_actual if mean_actual > 0 else None,
        "late30_share": sum(1 for e in errs if -e > LATE_MIN) / n,
    }


def _err_stats(errs: list[float]) -> dict[str, Any]:
    n = len(errs)
    if not n:
        return {"n": 0, "bias": None, "mae": None, "rmse": None}
    return {
        "n": n,
        "bias": sum(errs) / n,
        "mae": sum(abs(e) for e in errs) / n,
        "rmse": math.sqrt(sum(e * e for e in errs) / n),
    }


def open_loop_errors(
    predict: Callable[[int, int], float | None],
    ring: Grid,
    horizons_h: Sequence[float] = (3, 6, 12, 24),
) -> dict[tuple[str, int], dict[str, Any]]:
    """Indoor-temperature error of an open-loop forecast, per kind and horizon.

    ``predict(k, n_steps)`` returns the forecast indoor temperature at row ``k + n_steps``
    given the data up to row ``k`` (``None`` = no forecast). Origins are every hour. Kind
    ``"coast"``: no heating in rows ``k..k+n``; kind ``"heat"``: heating at row ``k``.
    Rows with missing indoor data are skipped. The same origins scored with the
    persistence forecast (``indoor[k]``) are reported under ``"coast_persist"`` /
    ``"heat_persist"``. Error = forecast - actual (K); horizon key is whole hours.
    """
    per_h = round(60.0 / ring.step_minutes)
    n = len(ring)
    res: dict[tuple[str, int], dict[str, Any]] = {}
    for h in horizons_h:
        steps = round(h * per_h)
        errs: dict[str, list[float]] = {"coast": [], "heat": [], "coast_p": [], "heat_p": []}
        for k in range(0, n - steps, per_h):
            now, then = ring.indoor[k], ring.indoor[k + steps]
            if now is None or then is None:
                continue
            if _heating(ring, k):
                kind = "heat"
            elif not any(_heating(ring, i) for i in range(k, k + steps + 1)):
                kind = "coast"
            else:
                continue
            errs[kind + "_p"].append(now - then)
            p = predict(k, steps)
            if p is not None:
                errs[kind].append(p - then)
        for kind in ("coast", "heat"):
            res[(kind, int(h))] = _err_stats(errs[kind])
            res[(kind + "_persist", int(h))] = _err_stats(errs[kind + "_p"])
    return res
