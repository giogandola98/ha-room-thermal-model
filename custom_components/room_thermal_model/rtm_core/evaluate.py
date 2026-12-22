"""Shared evaluation metrics: heat-up targets, error summary, open-loop errors.

Pure functions on the 5-minute grid (``Grid``), used by tests and benchmarks to compare
model versions on the same footing. The second half (spec §3.6) is the product side:
:class:`Status`, :func:`rolling_origin` (held-out error of the v1 model), :func:`maturity`
and :func:`derive_status`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .base import ModelConfig, Sample, ThermalModel
from .ring import Grid, dt_of, resample
from .simulate import crossing
from .types import Plan, ZoneParams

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


def _empty_rolling() -> dict[str, Any]:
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
    ``blocks`` weekly blocks, counted back from the newest data. For each block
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
    res = _empty_rolling()
    n = len(ring)
    if ring.start_ts is None or n == 0 or blocks < 1:
        return res
    step_s = ring.step_s
    t_first = ring.start_ts + ROLLING_MIN_TRAIN_DAYS * _DAY_S
    t_end = ring.start_ts + n * step_s
    block_s = ROLLING_BLOCK_DAYS * _DAY_S
    n_blocks = min(blocks, math.ceil((t_end - t_first) / block_s - 1e-9)) if t_end > t_first else 0
    if n_blocks < 1:
        return res
    per_h = round(60.0 / ring.step_minutes)
    steps = ROLLING_HORIZON_STEPS
    ups = heatup_targets(ring)
    ts_col = np.asarray(archive_cols.get("ts", ()), dtype=float)
    se: list[float] = []
    se_p: list[float] = []
    pred: list[float] = []
    actual: list[float] = []
    for i in range(n_blocks):
        hi = t_end - i * block_s
        lo = max(t_first, t_end - (i + 1) * block_s)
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
            hot = [_heating(ring, j) for j in range(k, k + steps + 1)]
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
        and not _heating(ring, k)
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
    has_outdoor: bool = True,
    window_open: bool = False,
    data_age_s: float = 0.0,
) -> Status:
    """The zone's status (spec §3.6), first match wins:

    ``no_temperature`` (no room sensor value) → ``stale`` (no usable data for 7 days) →
    ``window_open`` → ``no_outdoor`` (neither outdoor sensor nor weather) →
    ``unreliable`` (the plausibility check failed: reason ``implausible``, or
    ``neighbor_lost`` = implausible after the neighbour sensor died) → ``learning`` (no reliable
    parameters yet) → ``provisional`` (fewer than 5 heat-ups, or the held-out 3-h error
    not better than persistence, or too few held-out origins (10) to tell) → ``ready``.

    The 10-origin minimum (``READY_MIN_SCORED``) is a deliberate addition to the spec: one
    or two held-out origins cannot show "better than persistence".
    """
    if not has_temperature:
        return Status.NO_TEMPERATURE
    if data_age_s >= STALE_AFTER_S:
        return Status.STALE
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
