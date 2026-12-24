"""Shared evaluation metrics: heat-up targets, error summary, open-loop errors.

Pure functions on the 5-minute grid (``Grid``), used by tests and benchmarks to compare
model versions on the same footing. The second half (spec §3.6) is the product side:
:class:`Status`, :func:`rolling_origin` (held-out error of the v1 model), :func:`maturity`
and :func:`derive_status`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .base import ForecastPoint, ModelConfig, Sample, ThermalModel
from .episodes import (  # noqa: F401  (re-exported: the one heat-up rule)
    EFFORT_ON,
    MERGE_PAUSE_MINUTES,
    MIN_IDLE_ROWS,
    MIN_RISE_K,
    TARGET_MARGIN_K,
    TOP_LOOKAHEAD_ROWS,
    HeatUp,
    detect_heatups,
    heating_row,
)
from .ring import Grid, dt_of, resample
from .simulate import crossing
from .types import Plan, ZoneParams

if TYPE_CHECKING:
    from .synthetic import SyntheticRun

WARMUP_DAYS = 8.0  # rolling protocol: data the model has before the first scored heat-up
BLOCK_DAYS = 3.0  # block protocol: length of the held-out block
REFIT_DAYS = 4.0  # rolling protocol: refit interval (fits dominate the test runtime)
LATE_MIN = 30.0  # "late" = predicted this many minutes too early/late (actual - pred > this)


heatup_targets = detect_heatups  # the metrics use the episode log's heat-up rule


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
            if heating_row(ring, k):
                kind = "heat"
            elif not any(heating_row(ring, i) for i in range(k, k + steps + 1)):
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
    feed: Sequence[tuple[float, Sample]] = (),
    quantile: float | None = None,
) -> list[tuple[float | None, float | None]]:
    """(central, ``quantile``) preheat minutes of a fresh model fitted on ``train`` (fit
    time ``fit_ts``) for each heat-up of ``ups`` (:func:`_estimates`). ``feed``: samples
    given to the model (``add_sample``, no refit) up to each heat-up's start before it is
    predicted."""
    model = factory()
    model.load_history(train, replace=True)
    model.fit(dt_of(fit_ts))
    if not feed:
        return _estimates(model, ring, ups, quantile)
    out: list[tuple[float | None, float | None]] = []
    fed = 0
    for u in ups:
        while fed < len(feed) and feed[fed][0] <= ring.ts(u.k0):
            model.add_sample(feed[fed][1])
            fed += 1
        out += _estimates(model, ring, [u], quantile)
    return out


def ring_outdoor(model: ThermalModel | None, ring: Grid) -> list[float | None]:
    """The outdoor per row of ``ring`` as ``model`` reads it (its outdoor mode applied to
    the raw sensor and weather columns, ``ZoneModel.measured_outdoor``); a model without
    one gets the sensor, else the weather."""
    measured = getattr(model, "measured_outdoor", None)
    if measured is not None:
        vals = np.asarray(measured(ring), dtype=float)
        return [float(v) if math.isfinite(v) else None for v in vals]
    return [s if s is not None else w for s, w in zip(ring.outdoor, ring.weather, strict=True)]


def predict_heatups(model: ThermalModel, ring: Grid, ups: Sequence[HeatUp]) -> list[float | None]:
    """Central preheat minutes of ``model`` at each heat-up's first row (None = no estimate),
    with the outdoor of that row as the model reads it (:func:`ring_outdoor`)."""
    return [c for c, _ in _estimates(model, ring, ups, None)]


def _estimates(
    model: ThermalModel, ring: Grid, ups: Sequence[HeatUp], quantile: float | None
) -> list[tuple[float | None, float | None]]:
    """(central, ``quantile``) minutes per heat-up (:func:`predict_heatups`); the second
    is ``None`` without a ``quantile``."""
    out: list[tuple[float | None, float | None]] = []
    outdoor = ring_outdoor(model, ring) if ups else []
    for u in ups:
        t0 = ring.indoor[u.k0]
        if t0 is None:
            out.append((None, None))
            continue
        now = dt_of(ring.ts(u.k0))
        est = model.preheat(now, t0, u.target_c, outdoor[u.k0])
        q = None
        if quantile is not None:
            est_q = model.preheat(now, t0, u.target_c, outdoor[u.k0], quantile=quantile)
            q = est_q.minutes if est_q.reachable else None
        out.append((est.minutes if est.reachable else None, q))
    return out


def _folds(protocol: str, t_start: float, t_end: float) -> list[tuple[float, float]]:
    """Scored intervals ``[lo, hi)`` of a protocol (see :func:`evaluate_model`)."""
    if protocol == "block":
        length = BLOCK_DAYS * 86400.0
        return [
            (t_start + i * length, t_start + (i + 1) * length)
            for i in range(math.ceil((t_end - t_start) / length))
        ]
    step = REFIT_DAYS * 86400.0
    first = t_start + WARMUP_DAYS * 86400.0
    return [
        (first + i * step, first + (i + 1) * step)
        for i in range(max(0, math.ceil((t_end - first) / step)))
    ]


def evaluate_open_loop(
    factory: Callable[[], ThermalModel],
    run: SyntheticRun,
    horizon_h: int = 6,
) -> dict[str, Any]:
    """Open-loop coasting error ``horizon_h`` hours ahead on one synthetic run, rolling
    protocol (the folds of :func:`evaluate_model`: after ``WARMUP_DAYS`` a model fitted
    on all earlier data predicts the origins of the next ``REFIT_DAYS``). The samples up
    to each origin are fed to the model (``add_sample``, no refit) before it predicts, so
    the state it starts from (emitter heat still on its way, current neighbour) is the
    origin's.

    Origins are every hour whose next ``horizon_h`` hours have no heating (the
    ``"coast"`` origins of :func:`open_loop_errors`); the prediction is ``model.coast`` from the
    measured indoor temperature, with the recorded outdoor temperature of those hours as
    an hourly forecast (both models get the same outdoor knowledge). Returns ``n``,
    ``bias``, ``mae``, ``rmse`` (K) of predicted − actual and the persistence ``rmse``
    on the same origins (``persistence_rmse``).
    """
    cfg = ModelConfig()
    ring = resample(run.samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)
    empty = {"n": 0, "bias": None, "mae": None, "rmse": None, "persistence_rmse": None}
    if ring.start_ts is None:
        return empty
    per_h = round(60.0 / ring.step_minutes)
    stamped = [(s.ts.timestamp(), s) for s in run.samples]
    errs: list[float] = []
    pers: list[float] = []
    for lo, hi in _folds("rolling", ring.start_ts, ring.end_ts or ring.start_ts):
        k_lo = max(0, math.ceil((lo - ring.start_ts) / ring.step_s - 1e-9))
        k_hi = min(len(ring), math.ceil((hi - ring.start_ts) / ring.step_s - 1e-9))
        if k_lo >= k_hi:
            continue
        train = [s for t, s in stamped if t < lo]
        if not train:
            continue
        model = factory()
        model.load_history(train, replace=True)
        model.fit(dt_of(lo))
        feed = [(t, s) for t, s in stamped if lo <= t < hi]
        fed = 0
        outdoor = ring_outdoor(model, ring)  # by the model's outdoor mode
        steps = horizon_h * per_h
        for k in range(k_lo - k_lo % per_h, k_hi, per_h):
            if k < k_lo:
                continue
            while fed < len(feed) and feed[fed][0] <= ring.ts(k):  # the state up to k
                model.add_sample(feed[fed][1])
                fed += 1
            t0 = ring.indoor[k]
            then_k = k + steps
            if t0 is None or then_k >= len(ring) or (t1 := ring.indoor[then_k]) is None:
                continue
            if any(heating_row(ring, i) for i in range(k, then_k + 1)):
                continue
            fc = [
                ForecastPoint(dt_of(ring.ts(j)), v)
                for j in range(k, min(len(ring), then_k + 1), per_h)
                if (v := outdoor[j]) is not None
            ]
            p = model.coast(dt_of(ring.ts(k)), t0, steps * ring.step_minutes, outdoor[k], fc)
            if p is None:
                continue
            errs.append(p - t1)
            pers.append(t0 - t1)
    if not errs:
        return empty
    n = len(errs)
    return {
        "n": n,
        "bias": sum(errs) / n,
        "mae": sum(abs(e) for e in errs) / n,
        "rmse": math.sqrt(sum(e * e for e in errs) / n),
        "persistence_rmse": math.sqrt(sum(e * e for e in pers) / n),
    }


def evaluate_model(
    factory: Callable[[], ThermalModel],
    run: SyntheticRun,
    protocol: Literal["rolling", "block"],
    *,
    live: bool = False,
    quantile: float | None = None,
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

    ``live`` (rolling only): before each heat-up the model is given the fold's samples up
    to its start (``add_sample``, no refit), as a live zone would have them: the heat
    still in the emitter (a slab), the current readings. Without it the model predicts
    from the state at the fold start.

    ``quantile``: each heat-up is also predicted at that quantile; ``coverage`` = share of
    the ``n_coverage`` heat-ups with such a prediction finished within it (spec §4.1
    quantile coverage). Without it the result has no coverage keys.

    Heat-ups the model cannot predict (unfitted, unreachable) are counted in
    ``n_heatups`` but not in ``n``.
    """
    if protocol not in ("rolling", "block"):
        raise ValueError(f"unknown protocol {protocol!r}")
    if live and protocol != "rolling":
        raise ValueError("live feeding needs the rolling protocol")
    cfg = ModelConfig()
    ring = resample(run.samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)
    ups = heatup_targets(ring)
    if ring.start_ts is None or not ups:
        res = {"protocol": protocol, "n_heatups": len(ups), **summarize([], [])}
        return res | ({"n_coverage": 0, "coverage": None} if quantile is not None else {})
    t_start, t_end = ring.start_ts, ring.end_ts or ring.start_ts
    stamped = [(s.ts.timestamp(), s) for s in run.samples]
    pred: list[float | None] = []
    pred_q: list[float | None] = []
    actual: list[float] = []
    for lo, hi in _folds(protocol, t_start, t_end):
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
        feed = [(t, s) for t, s in stamped if lo <= t < hi] if live else []
        pairs = _predict_with(factory, [s for _, s in train], fit_ts, ring, chunk, feed, quantile)
        pred += [c for c, _ in pairs]
        pred_q += [q for _, q in pairs]
        actual += [u.actual_min for u in chunk]
    res = {"protocol": protocol, "n_heatups": len(ups), **summarize(pred, actual)}
    if quantile is not None:
        hits = [a <= q for q, a in zip(pred_q, actual, strict=True) if q is not None]
        res["n_coverage"] = len(hits)
        res["coverage"] = sum(hits) / len(hits) if hits else None
    return res


# ----- status and maturity (spec §3.6) -----------------------------------------------
class Status(StrEnum):
    """Single thing automations gate on (``model_status`` sensor options)."""

    LEARNING = "learning"  # no usable parameters yet
    PROVISIONAL = "provisional"  # parameters, but < 5 heat-ups or no better than persistence
    READY = "ready"
    STALE = "stale"  # no usable data for 7 days
    UNRELIABLE = "unreliable"  # plausibility failed
    NO_TEMPERATURE = "no_temperature"
    NO_OUTDOOR = "no_outdoor"
    WINDOW_OPEN = "window_open"


READY_MIN_HEATUPS = 5
READY_MIN_SCORED = 10  # held-out 3-h origins needed before "better than persistence" counts
STALE_AFTER_S = 7 * 86400.0
HEATUPS_FOR_FULL = 8  # maturity: enough heating seen
OFF_HOURS_FOR_FULL = 60.0  # maturity: enough cooling seen...
NIGHTS_FOR_FULL = 3  # ...across at least this many nights
SKILL_RMSE_GOOD, SKILL_RMSE_ZERO = 0.6, 1.0  # 3-h RMSE / persistence RMSE
SKILL_MAE_GOOD, SKILL_MAE_ZERO = 0.25, 0.5  # heat-up MAE / mean duration

ROLLING_BLOCKS = 8  # weekly blocks scored
ROLLING_BLOCK_DAYS = 7.0
ROLLING_MIN_TRAIN_DAYS = 2.0  # data before the first scored block
ROLLING_HORIZON_STEPS = 36  # 3 h on the 5-minute grid
ROLLING_MAX_HEATUP_MIN = 360.0
NIGHT_MIN_OFF_ROWS = 48  # an off run of 4 h counts as a night
_DAY_S = 86400.0

RollingSim = Callable[[ZoneParams, Grid, int, float, "Plan | None"], np.ndarray]


def empty_rolling() -> dict[str, Any]:
    return {
        "rmse_3h": None,
        "persistence_rmse_3h": None,
        "n_3h": 0,
        "heatup_mae": None,
        "heatup_mean_min": None,
        "n_heatups": 0,
        "censored_heatups": 0,
        "blocks": 0,
    }


def rolling_origin(
    archive_cols: Mapping[str, np.ndarray],
    ring: Grid,
    fit: Callable[[dict[str, np.ndarray], Grid], ZoneParams | None],
    simulate: RollingSim,
    blocks: int = ROLLING_BLOCKS,
) -> dict[str, Any]:
    """Rolling-origin evaluation of a fitted model (spec §3.6).

    The scored span of the ring (after ``ROLLING_MIN_TRAIN_DAYS``) is cut into up to
    ``blocks`` weekly blocks, counted back from the newest data. While the ring is
    short the newest block is ``min(7 d, (span − 2 d)/2)``, so its training data (the
    rest of the ring) grows with the ring instead of staying at the first 2 days. For each block
    ``fit(cols, ring_before)`` is called with the archive columns (``archive_cols``,
    ``"ts"`` = hour start) and the ring rows from before the block only; ``None`` or an
    unreliable fit skips the block. The returned parameters are scored on the block:

    - **3-h error**: every hourly origin whose next 3 h are either pure coast, or heated
      in every row (plan ``u`` = the mean effort). ``simulate(params, ring, k, minutes,
      plan)`` returns the room temperature at ``0, 5, …`` minutes from row ``k`` (the
      callback reads the recorded outdoor/neighbour/sun from the ring: open loop with
      measured inputs, as in :func:`open_loop_errors`). Error = predicted - actual; the
      same origins scored with persistence (``indoor[k]``) give the reference.
    - **heat-up error**: each :func:`heatup_targets` of the block, simulated from its
      first row with full heating (``Plan(0, 1)``, up to 360 min); one that never reaches
      the target is not scored.

    Keys: ``rmse_3h``, ``persistence_rmse_3h``, ``n_3h``, ``heatup_mae`` (minutes),
    ``heatup_mean_min`` (mean real duration of the scored heat-ups), ``n_heatups``,
    ``censored_heatups`` (simulated heat-ups that never reached the target within 360
    min: left out of the MAE, which is therefore optimistic when this is not 0, so
    callers should show it), ``blocks`` (blocks fitted); ``None`` where nothing was
    scored. Origins with an excluded or window-open row in their 3 h are skipped. Archive
    rows enter a block's fit only when their hour ended before the block started.
    """
    res = empty_rolling()
    n = len(ring)
    if ring.start_ts is None or n == 0 or blocks < 1:
        return res
    step_s = ring.step_s
    t_first = ring.start_ts + ROLLING_MIN_TRAIN_DAYS * _DAY_S
    t_end = ring.start_ts + n * step_s
    block_s = ROLLING_BLOCK_DAYS * _DAY_S
    if t_end <= t_first:
        return res
    first_s = min(block_s, 0.5 * (t_end - t_first))  # the newest block
    older = math.ceil((t_end - first_s - t_first) / block_s - 1e-9)
    n_blocks = min(blocks, 1 + max(0, older))
    per_h = round(60.0 / ring.step_minutes)
    steps = ROLLING_HORIZON_STEPS
    ups = heatup_targets(ring)
    ts_col = np.asarray(archive_cols.get("ts", ()), dtype=float)
    se: list[float] = []
    se_p: list[float] = []
    pred: list[float] = []
    actual: list[float] = []
    for i in range(n_blocks):
        hi = t_end if i == 0 else t_end - first_s - (i - 1) * block_s
        lo = max(t_first, hi - (first_s if i == 0 else block_s))
        k_cut = math.ceil((lo - ring.start_ts) / step_s - 1e-9)
        k_hi = n if i == 0 else math.ceil((hi - ring.start_ts) / step_s - 1e-9)
        mask = ts_col + 3600.0 <= lo  # hours that ended before the block
        cols = {
            name: np.asarray(col)[mask]
            for name, col in archive_cols.items()
            if len(col) == len(ts_col)
        }
        params = fit(cols, ring.head(k_cut))
        if params is None or not params.reliable:
            continue
        res["blocks"] += 1
        for k in range(-(-k_cut // per_h) * per_h, min(k_hi, n - steps), per_h):
            now, then = ring.indoor[k], ring.indoor[k + steps]
            if now is None or then is None:
                continue
            if any(ring.excluded[k : k + steps + 1]) or any(ring.window[k : k + steps + 1]):
                continue
            hot = [heating_row(ring, j) for j in range(k, k + steps + 1)]
            if all(hot[:steps]):
                effort = [ring.effort[j] for j in range(k, k + steps)]
                plan: Plan | None = Plan(0.0, float(np.mean([e for e in effort if e is not None])))
            elif not any(hot):
                plan = None
            else:
                continue
            traj = simulate(params, ring, k, steps * ring.step_minutes, plan)
            se.append((float(traj[steps]) - then) ** 2)
            se_p.append((now - then) ** 2)
        for u in ups:
            if not lo <= ring.ts(u.k0) < hi:
                continue
            traj = simulate(params, ring, u.k0, ROLLING_MAX_HEATUP_MIN, Plan(0.0, 1.0))
            minutes = crossing(np.asarray(traj, dtype=float), u.target_c)
            if minutes is None:
                res["censored_heatups"] += 1
            else:
                pred.append(minutes)
                actual.append(u.actual_min)
    if se:
        res["n_3h"] = len(se)
        res["rmse_3h"] = math.sqrt(sum(se) / len(se))
        res["persistence_rmse_3h"] = math.sqrt(sum(se_p) / len(se_p))
    if pred:
        res["n_heatups"] = len(pred)
        res["heatup_mae"] = sum(abs(p - a) for p, a in zip(pred, actual, strict=True)) / len(pred)
        res["heatup_mean_min"] = sum(actual) / len(actual)
    return res


def _ramp(x: float, good: float, zero: float) -> float:
    """1 at or below ``good``, 0 at or above ``zero``, linear between."""
    return min(1.0, max(0.0, (zero - x) / (zero - good)))


def skill(rolling: Mapping[str, Any]) -> float | None:
    """Held-out skill 0..1 from a :func:`rolling_origin` result: 1 when the 3-h RMSE is
    ≤ 0.6 × persistence and the heat-up MAE ≤ 25 % of the mean duration, linear down to
    0 at parity (RMSE = persistence) / 50 %. The smaller of the two. A part that was not
    scored is left out; ``None`` when neither was."""
    parts: list[float] = []
    rmse, persist = rolling.get("rmse_3h"), rolling.get("persistence_rmse_3h")
    if rmse is not None and persist is not None and persist > 0:
        parts.append(_ramp(rmse / persist, SKILL_RMSE_GOOD, SKILL_RMSE_ZERO))
    mae, dur = rolling.get("heatup_mae"), rolling.get("heatup_mean_min")
    if mae is not None and dur is not None and dur > 0:
        parts.append(_ramp(mae / dur, SKILL_MAE_GOOD, SKILL_MAE_ZERO))
    return min(parts) if parts else None


def maturity(
    heatups: int, off_hours: float, nights: int, rolling: Mapping[str, Any]
) -> tuple[float, str]:
    """Maturity 0..1 and the name of the limiting factor (spec §3.6).

    The minimum of three plain questions: ``"heating"`` = ``heatups / 8``; ``"cooling"``
    = ``min(off_hours / 60, nights / 3)``; ``"skill"`` = :func:`skill` of the rolling
    result, each capped at 1; a tie names the first of heating, cooling, skill. When
    nothing was held out yet (:func:`skill` is ``None``) the skill factor is left out of
    the minimum: ``READY`` is what gates on held-out evidence (:func:`derive_status`).
    """
    s = skill(rolling)
    factors = [
        ("heating", heatups / HEATUPS_FOR_FULL),
        ("cooling", min(off_hours / OFF_HOURS_FOR_FULL, nights / NIGHTS_FOR_FULL)),
    ]
    if s is not None:  # nothing held out yet: no skill factor (``ready`` gates on it)
        factors.append(("skill", s))
    name, value = min(((n, min(1.0, max(0.0, v))) for n, v in factors), key=lambda f: f[1])
    return value, name


def cooling_exposure(ring: Grid) -> tuple[float, int]:
    """(hours of clean cooling, nights) seen in the ring, for :func:`maturity`.

    A cooling row has indoor data, effort known and ≤ 0.5, and is neither excluded nor a
    window opening. A night is a 24-hour span cut at 12:00 UTC holding a run of at
    least 4 h of cooling rows. The core has no time zone, so this is an approximation:
    the cut is noon UTC, not local noon (a zone far from UTC can split one night in two
    or merge two) and a run counts at its middle, whatever the hour of day.
    """
    n = len(ring)
    if ring.start_ts is None or n == 0:
        return 0.0, 0
    off = [
        ring.indoor[k] is not None
        and ring.effort[k] is not None
        and not heating_row(ring, k)
        and not ring.excluded[k]
        and not ring.window[k]
        for k in range(n)
    ]
    nights: set[int] = set()
    run = 0
    for k in range(n + 1):
        if k < n and off[k]:
            run += 1
            continue
        if run >= NIGHT_MIN_OFF_ROWS:
            mid = ring.ts(k - run) + run * ring.step_s / 2.0  # middle of the run
            nights.add(math.floor((mid - 12 * 3600.0) / _DAY_S))
        run = 0
    return sum(off) * ring.step_minutes / 60.0, len(nights)


def status_reasons(params: ZoneParams | None) -> tuple[str, ...]:
    """Why parameters are limited, for the status attributes.

    ``params.reason`` (``too_few_windows``, ``no_heating_contrast``, ``implausible``,
    ``neighbor_lost``) plus the neighbour input: ``"neighbor_ring_short"`` when the
    neighbour sensor works but the fine ring is too short to fit ``k_n``;
    ``"neighbor_lost"`` when the sensor was lost (a retained ``k_n`` with the input
    dropped). A room that never had a neighbour sensor reports neither.
    """
    if params is None:
        return ()
    out: list[str] = []
    if params.reason:
        out.append(params.reason)
    if "neighbor" in params.dropped_inputs:
        if params.neighbor_ring_short:
            out.append("neighbor_ring_short")
        elif params.k_n > 0:
            out.append("neighbor_lost")
    return tuple(dict.fromkeys(out))


def derive_status(
    params: ZoneParams | None,
    *,
    heatups: int,
    rolling: Mapping[str, Any],
    has_temperature: bool = True,
    had_temperature: bool = True,
    has_outdoor: bool = True,
    window_open: bool = False,
    data_age_s: float = 0.0,
) -> Status:
    """The zone's status (spec §3.6), first match wins:

    ``stale`` (the zone had room temperature data, but no usable data for 7 days) →
    ``no_temperature`` (no room sensor value now, or never had one: ``had_temperature``
    False) →
    ``window_open`` → ``no_outdoor`` (neither outdoor sensor nor weather) →
    ``unreliable`` (the plausibility check failed: reason ``implausible``, or
    ``neighbor_lost`` = implausible after the neighbour sensor died) → ``learning`` (no reliable
    parameters yet) → ``provisional`` (fewer than 5 heat-ups, or the held-out 3-h error
    not better than persistence, or too few held-out origins (10) to tell) → ``ready``.

    The 10-origin minimum (``READY_MIN_SCORED``) is a deliberate addition to the spec: one
    or two held-out origins cannot show "better than persistence".
    """
    if had_temperature and data_age_s >= STALE_AFTER_S:
        return Status.STALE
    if not has_temperature or not had_temperature:
        return Status.NO_TEMPERATURE
    if window_open:
        return Status.WINDOW_OPEN
    if not has_outdoor:
        return Status.NO_OUTDOOR
    if (
        params is not None
        and not params.reliable
        and params.reason in ("implausible", "neighbor_lost")
    ):
        return Status.UNRELIABLE
    if params is None or not params.reliable:
        return Status.LEARNING
    rmse, persist = rolling.get("rmse_3h"), rolling.get("persistence_rmse_3h")
    better = (
        rmse is not None
        and persist is not None
        and rolling.get("n_3h", 0) >= READY_MIN_SCORED
        and rmse < persist
    )
    if heatups < READY_MIN_HEATUPS or not better:
        return Status.PROVISIONAL
    return Status.READY


# ----- heat signal never on (spec §3.7 repairs, Review Focus 2) ---------------------------
HEAT_SIGNAL_DAYS = 14
HEAT_SIGNAL_COLD_C = 12.0  # a day colder than this (daily mean outdoor) is a heating day
HEAT_SIGNAL_MIN_COLD_DAYS = 12  # of the 14: covered cold days needed (one or two missing)
HEAT_SIGNAL_DAY_MIN_HOURS = 12.0  # a day counts with at least this many hours of effort
HEAT_SIGNAL_ON = 0.01  # an effort above this is "on"


def heat_signal_check(
    ring: Grid,
    archive_cols: Mapping[str, np.ndarray],
    now_ts: float,
    days: int = HEAT_SIGNAL_DAYS,
    cold_c: float = HEAT_SIGNAL_COLD_C,
    ring_out: np.ndarray | None = None,
) -> dict[str, Any]:
    """Whether the heat signal stayed off through the last ``days`` days of the heating
    season (spec §3.7: the repair "heat signal never on for 14 days").

    The fine ring gives its own rows; the archive gives the hours before the ring start
    (the roll-up copies ring hours into the archive: inside the ring the ring wins). A
    "day" is a rolling 24-hour block counted back from ``now_ts`` (not a calendar day);
    it is a *cold day* when it has at least
    ``HEAT_SIGNAL_DAY_MIN_HOURS`` hours with a known effort and its mean outdoor is below
    ``cold_c``. ``never_on``: at least ``HEAT_SIGNAL_MIN_COLD_DAYS`` cold days and no effort
    above ``HEAT_SIGNAL_ON`` anywhere in the window. A summer (warm days), a short or
    patchy history, an unknown effort or a single heating spell never give ``never_on``.
    The outdoor: ``ring_out`` per ring row and the archive's ``out`` column when given
    (the outdoor by the outdoor mode), else the raw sensor, then the weather.
    """
    start = now_ts - days * 86400.0
    ts_l: list[np.ndarray] = []
    u_l: list[np.ndarray] = []
    out_l: list[np.ndarray] = []
    w_l: list[np.ndarray] = []
    ring_start = ring.start_ts if ring.start_ts is not None and len(ring) else None
    a_ts = archive_cols.get("ts")
    if a_ts is not None and len(a_ts):
        ts = np.asarray(a_ts, dtype=float)
        sel = (ts >= start) & (ts < now_ts)
        if ring_start is not None:
            sel &= ts < ring_start
        if sel.any():

            def col(name: str) -> np.ndarray:
                c = archive_cols.get(name)
                return np.full(len(ts), np.nan) if c is None else np.asarray(c, dtype=float)

            o_s, o_w = col("out_sensor")[sel], col("out_weather")[sel]
            ts_l.append(ts[sel])
            u_l.append(col("u_mean")[sel])
            out_l.append(
                col("out")[sel] if "out" in archive_cols else np.where(np.isfinite(o_s), o_s, o_w)
            )
            w_l.append(np.ones(int(sel.sum())))
    if ring_start is not None:
        n = len(ring)
        ts = ring_start + np.arange(n) * ring.step_s
        sel = (ts >= start) & (ts < now_ts)
        if sel.any():
            u = np.array([np.nan if v is None else v for v in ring.effort], dtype=float)
            if ring_out is not None:
                o = np.asarray(ring_out, dtype=float)
            else:
                o_s = np.array([np.nan if v is None else v for v in ring.outdoor], dtype=float)
                o_w = np.array([np.nan if v is None else v for v in ring.weather], dtype=float)
                o = np.where(np.isfinite(o_s), o_s, o_w)
            ts_l.append(ts[sel])
            u_l.append(u[sel])
            out_l.append(o[sel])
            w_l.append(np.full(int(sel.sum()), ring.step_minutes / 60.0))
    if not ts_l:
        return {"cold_days": 0, "covered_days": 0, "max_effort": None, "never_on": False}
    ts_a, u_a, out_a, w_a = (np.concatenate(x) for x in (ts_l, u_l, out_l, w_l))
    day = np.floor((ts_a - start) / 86400.0).astype(int)
    known = np.isfinite(u_a)
    covered = cold = 0
    for d in range(days):
        m = day == d
        hours = float(w_a[m & known].sum())
        if hours < HEAT_SIGNAL_DAY_MIN_HOURS:
            continue
        covered += 1
        mo = m & np.isfinite(out_a)
        if mo.any() and float(np.average(out_a[mo], weights=w_a[mo])) < cold_c:
            cold += 1
    max_u = float(u_a[known].max()) if known.any() else None
    never_on = cold >= HEAT_SIGNAL_MIN_COLD_DAYS and max_u is not None and max_u <= HEAT_SIGNAL_ON
    return {
        "cold_days": cold,
        "covered_days": covered,
        "max_effort": max_u,
        "never_on": bool(never_on),
    }
