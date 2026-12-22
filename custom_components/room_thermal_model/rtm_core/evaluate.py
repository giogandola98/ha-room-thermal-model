"""Shared evaluation metrics: heat-up targets, error summary, open-loop errors.

Pure functions on the 5-minute grid (``Grid``), used by tests and benchmarks to compare
model versions on the same footing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .base import ModelConfig, Sample, ThermalModel
from .grid import Grid, dt_of, resample

if TYPE_CHECKING:
    from .synthetic import SyntheticRun

EFFORT_ON = 0.5  # effort above this counts as heating
MIN_IDLE_ROWS = 12  # idle rows needed before a heat-up (1 h at 5 min)
MAX_PAUSE_ROWS = 3  # heating pauses up to this long are merged into one heat-up
MIN_RISE_K = 0.8  # the heat-up must lift the room at least this much
TARGET_MARGIN_K = 0.3  # target = min(setpoint max, top) - margin
TOP_LOOKAHEAD_ROWS = 6  # indoor keeps rising a little after the effort stops
WARMUP_DAYS = 8.0  # rolling protocol: data the model has before the first scored heat-up
BLOCK_DAYS = 3.0  # block protocol: length of the held-out block
REFIT_DAYS = 4.0  # rolling protocol: refit interval (fits dominate the test runtime)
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
    prev_end = -1  # rows before the ring count as idle only as far as they exist
    for first, last in _heat_runs(ring):
        idle_before = first - prev_end - 1
        prev_end = last
        if idle_before < MIN_IDLE_ROWS or first == 0:
            continue
        end = min(n - 1, last + TOP_LOOKAHEAD_ROWS)
        window = ring.indoor[first : end + 1]
        if any(v is None for v in window) or any(ring.excluded[first : end + 1]):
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
    if any(isinstance(h, bool) or h != int(h) or h <= 0 for h in horizons_h):
        raise ValueError(f"horizons must be whole positive hours, got {list(horizons_h)}")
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


def _predict_with(
    factory: Callable[[], ThermalModel],
    train: Sequence[Sample],
    fit_ts: float,
    ring: Grid,
    ups: Sequence[HeatUp],
) -> list[float | None]:
    """Preheat minutes of a fresh model fitted on ``train`` (fit time ``fit_ts``)."""
    model = factory()
    model.load_history(train, replace=True)
    model.fit(dt_of(fit_ts))
    return predict_heatups(model, ring, ups)


def predict_heatups(model: ThermalModel, ring: Grid, ups: Sequence[HeatUp]) -> list[float | None]:
    """Central preheat minutes of ``model`` at each heat-up's first row (None = no estimate)."""
    out: list[float | None] = []
    for u in ups:
        t0 = ring.indoor[u.k0]
        if t0 is None:
            out.append(None)
            continue
        est = model.preheat(dt_of(ring.ts(u.k0)), t0, u.target_c, ring.outdoor[u.k0])
        out.append(est.minutes if est.reachable else None)
    return out


def evaluate_model(
    factory: Callable[[], ThermalModel],
    run: SyntheticRun,
    protocol: Literal["rolling", "block"],
) -> dict[str, Any]:
    """Preheat accuracy of a model on one synthetic run (``summarize`` of the heat-ups).

    Each heat-up (``heatup_targets``) is predicted at its first heating row with the
    central ``preheat`` estimate for the same start temperature, outdoor temperature and
    target, then compared with the time the room really took. Protocols, always trained
    without the scored heat-up's own data:

    - ``"rolling"`` (rolling origin): after ``WARMUP_DAYS`` the model is refitted every
      ``REFIT_DAYS`` on all earlier data and predicts the heat-ups of the following interval;
    - ``"block"`` (block CV): the run is cut into consecutive ``BLOCK_DAYS`` blocks; each
      block's heat-ups are predicted by a model fitted on all the other blocks (data on both
      sides), never on rows inside the block.

    Heat-ups the model cannot predict (unfitted, unreachable) are counted in
    ``n_heatups`` but not in ``n``.
    """
    if protocol not in ("rolling", "block"):
        raise ValueError(f"unknown protocol {protocol!r}")
    cfg = ModelConfig()
    ring = resample(run.samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)
    ups = heatup_targets(ring)
    if ring.start_ts is None or not ups:
        return {"protocol": protocol, "n_heatups": len(ups), **summarize([], [])}
    t_start, t_end = ring.start_ts, ring.end_ts or ring.start_ts
    stamped = [(s.ts.timestamp(), s) for s in run.samples]
    pred: list[float | None] = []
    actual: list[float] = []
    if protocol == "block":
        length = BLOCK_DAYS * 86400.0
        folds = [
            (t_start + i * length, t_start + (i + 1) * length)
            for i in range(math.ceil((t_end - t_start) / length))
        ]
    else:
        step = REFIT_DAYS * 86400.0
        first = t_start + WARMUP_DAYS * 86400.0
        folds = [
            (first + i * step, first + (i + 1) * step)
            for i in range(max(0, math.ceil((t_end - first) / step)))
        ]
    for lo, hi in folds:
        chunk = [u for u in ups if lo <= ring.ts(u.k0) < hi]
        if not chunk:
            continue
        if protocol == "block":
            train = [(t, s) for t, s in stamped if not lo <= t < hi]
            fit_ts = max((t for t, _ in train), default=lo)
        else:
            train = [(t, s) for t, s in stamped if t < lo]
            fit_ts = lo
        if not train:
            continue
        pred += _predict_with(factory, [s for _, s in train], fit_ts, ring, chunk)
        actual += [u.actual_min for u in chunk]
    return {"protocol": protocol, "n_heatups": len(ups), **summarize(pred, actual)}
