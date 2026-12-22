"""RC (single thermal capacity + dead time) implementation of :class:`ThermalModel`."""

from __future__ import annotations

import bisect
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from .base import (
    ForecastPoint,
    ModelConfig,
    PreheatEstimate,
    QualityReport,
    Sample,
    ThermalModel,
    ThermalParameters,
)
from .cooling import CoolingEstimate, cooling_tau
from .deadtime import DeadTimeEstimate, tangent_dead_time
from .episodes import EpisodeRate, episode_heating_rate, learning_effort, regulation_mask
from .fit import Dataset, FitResult, build_dataset, fit_rc, outdoor_pair
from .forecast import mean_over, outdoor_curve, solve_duration
from .physics import coast_temperature, equilibrium, max_reachable, preheat_minutes
from .quality import (
    HOLDOUT_FRACTION,
    LONG_HORIZON_MIN,
    STRIDE_MIN,
    Correction,
    EpisodeError,
    Params,
    bad_rows,
    correction_from,
    decision_errors,
    evaluate,
    experience_hours,
    heat_up_episodes,
    leave_one_out,
    maturity,
    merge_errors,
    step_temperature,
)
from .ring import Grid, ceil_ts, dt_of, floor_ts, resample, ts_of

# v2 adds the per-sample setpoint column (grid + pending rows). v1 snapshots still load:
# their setpoint is taken as None, so the learnt state is kept and the valve-throttling
# detection simply falls back to the run-top band until new data carries a setpoint.
# v3 adds ``episode_errors`` (measured vs predicted minutes of real heat-ups, the preheat
# correction); v2 snapshots load with an empty list (no correction until it is rebuilt
# at the next fit from the stored grid).
# v4 adds the neighbour column (grid + pending rows) and ``neighbor_weight`` /
# ``neighbor_ref`` (coupling with the neighbouring rooms); older snapshots load without it.
STATE_VERSION = 4
SUPPORTED_STATE_VERSIONS = frozenset({1, 2, 3, 4})
MIN_FIT_HOURS = 3.0  # usable data needed before the first fit
MIN_QUALITY_HOURS = 12.0  # usable data needed for a holdout evaluation
REFIT_SECONDS = 3600.0
WEAK_EXCITATION_HOURS = 3.0
OUTDOOR_REF_HOURS = 24.0
EPISODE_DISAGREEMENT = 0.3  # relative gap between fitted and episode ``a`` that triggers it
PLAUSIBLE_MAX_RISE_K = 150.0  # full-effort equilibrium above outdoor (well-insulated: >50 K)
NO_OUTDOOR_MEAN_C = 15.0  # no outdoor data: c absorbs b·mean(Tout); allow for it
# Neighbour coupling: the loss term b·(T − Tout) + k·(T − Tn) is written as
# b'·(T − Tenv) with Tenv = (1 − w)·Tout + w·Tn, w = k/(b + k): the regression keeps its
# three parameters and w is chosen by grid search (4-h forecast, neighbours frozen).
NEIGHBOR_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
NEIGHBOR_MIN_COVERAGE = 0.5  # share of outdoor rows that need a neighbour value
NEIGHBOR_MIN_HOURS = 24.0  # usable rows with a neighbour value needed to learn w
NEIGHBOR_MIN_GAIN = 0.02  # relative 4-h forecast gain needed to prefer a larger w
NEIGHBOR_MIN_WINDOWS = 24  # 4-h forecast windows needed to score a weight
NEIGHBOR_CURRENT_MAX_AGE_S = 3 * 3600.0  # newest neighbour value still "current"


def _r(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(v, nd)


def blend_grid(grid: Grid, weight: float, require_neighbor: bool = False) -> Grid:
    """Copy of ``grid`` whose outdoor column is the environment temperature
    ``(1 − weight)·Tout + weight·Tn`` (None when a needed value is missing).

    ``require_neighbor`` drops the outdoor value of rows without a neighbour value even
    for ``weight`` 0, so that every candidate weight is scored on the same rows.
    """
    if weight <= 0.0 and not require_neighbor:
        return grid
    out: list[float | None] = []
    for to, tn in zip(grid.outdoor, grid.neighbor, strict=True):
        if to is None or tn is None:
            out.append(None)
        else:
            out.append((1.0 - weight) * to + weight * tn)
    blended = grid.copy()
    blended.outdoor = out
    return blended


def held_neighbor_rmse(
    grid: Grid,
    res: FitResult,
    weight: float,
    bad: list[bool],
    effort: list[float | None],
    horizon_min: float = LONG_HORIZON_MIN,
) -> tuple[float | None, int]:
    """Open-loop RMSE ``horizon_min`` ahead with the neighbours frozen at the window start.

    The environment is ``(1 − weight)·Tout + weight·Tn[k0]``; windows with a bad row, an
    unknown learning effort or a missing outdoor/neighbour value are skipped.
    """
    step = grid.step_minutes
    h = int(round(horizon_min / step))
    stride = max(1, int(round(STRIDE_MIN / step)))
    dt_h = step / 60.0
    ind, out, nb = grid.indoor, grid.outdoor, grid.neighbor
    n = len(ind)
    se = 0.0
    cnt = 0
    k = res.d_steps
    while k + h < n:
        tn = nb[k]
        t = ind[k]
        ok = tn is not None and t is not None and not any(bad[k : k + h + 1])
        if ok:
            assert t is not None and tn is not None
            for j in range(k, k + h):
                u = effort[j - res.d_steps]
                to = outdoor_pair(out[j], out[j + 1])
                if u is None or to is None:
                    ok = False
                    break
                env = (1.0 - weight) * to + weight * tn
                t = step_temperature(t, u, env, res.a, res.b, res.c, dt_h)
            if ok:
                obs = ind[k + h]
                assert obs is not None
                se += (t - obs) ** 2
                cnt += 1
        k += stride if ok else 1
    return (math.sqrt(se / cnt) if cnt else None), cnt


@dataclass
class _FitOutcome:
    res: FitResult
    ds: Dataset
    effort: list[float | None]
    regulation: list[bool]
    bad: list[bool]
    heat_h: float
    cool_h: float
    fixed: dict[int, float]
    fallbacks: list[str]
    cool: CoolingEstimate | None
    tangent: DeadTimeEstimate | None
    episode: EpisodeRate | None


class RCThermalModel(ThermalModel):
    """Lumped RC room model ``T[k+1] − T[k] = Δt·(a·u[k−d] − b·(T[k] − Tout[k]) + c)``.

    Keeps a bounded 5-min grid of the last ``history_days`` (plus a short tail of raw
    samples not yet gridded), fits (a, b, c, d) with robust weighted least squares and
    answers preheat / coast questions in closed form.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self.reset()

    # -- data ingestion -----------------------------------------------------------------
    @property
    def _step_s(self) -> float:
        return self.config.step_minutes * 60.0

    @property
    def _lookback_s(self) -> float:
        cfg = self.config
        return max(cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes) * 60.0

    @property
    def _history_s(self) -> float:
        return self.config.history_days * 86400.0

    def reset(self) -> None:
        self._grid = Grid(self.config.step_minutes)
        self._pending: list[tuple[float, Sample]] = []
        self._last_sample_ts: float | None = None
        self._params: dict[str, Any] | None = None
        self._outdoor_ref: float | None = None
        self._neighbor_ref: float | None = None
        self._quality: dict[str, Any] | None = None
        self._last_fit_ts: float | None = None
        self._data_end_at_fit: float | None = None
        self._summary: dict[str, Any] = {}
        self._episode_errors: list[EpisodeError] = []
        self._correction: Correction = correction_from([])

    def reset_parameters(self) -> None:
        """Forget the learnt parameters and quality, keep the data (a fit becomes due)."""
        self._params = None
        self._quality = None
        self._last_fit_ts = None
        self._data_end_at_fit = None
        self._summary = {}

    def load_history(self, samples: Iterable[Sample], replace: bool = False) -> None:
        rows = sorted(samples, key=lambda s: s.ts)
        if replace:
            self._grid = Grid(self.config.step_minutes)
            self._pending = []
            self._last_sample_ts = None
        if not rows:
            return
        cfg = self.config
        new = resample(rows, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)
        if len(new):
            # history wins where it has an indoor value (the recorder has the real change
            # times and the full input set); the stored grid keeps everything else
            self._grid = new if not len(self._grid) else new.merged(self._grid)
        latest = ts_of(rows[-1].ts)
        if self._last_sample_ts is None or latest > self._last_sample_ts:
            self._last_sample_ts = latest
        end = self._grid.end_ts
        horizon = (end if end is not None else latest) - self._lookback_s
        merged = self._pending + [(ts_of(s.ts), s) for s in rows if ts_of(s.ts) >= horizon]
        merged.sort(key=lambda p: p[0])
        self._pending = [p for p in merged if p[0] >= horizon]
        self._advance()
        self._trim()

    def add_sample(self, sample: Sample) -> None:
        t = ts_of(sample.ts)
        end = self._grid.end_ts
        if end is not None and t < end - self._lookback_s:
            return  # too old to matter: rows up to ``end`` are final
        if not self._pending or t >= self._pending[-1][0]:
            self._pending.append((t, sample))
        else:
            bisect.insort(self._pending, (t, sample), key=lambda p: p[0])
        if self._last_sample_ts is None or t > self._last_sample_ts:
            self._last_sample_ts = t
        self._advance()

    def _advance(self) -> None:
        """Build grid rows fully covered by the pending samples."""
        if not self._pending:
            return
        step = self._step_s
        latest = self._pending[-1][0]
        if self._grid.start_ts is None or ((self._grid.end_ts or 0.0) < latest - self._history_s):
            first = max(self._pending[0][0], latest - self._history_s)
            self._grid = Grid(self.config.step_minutes, ceil_ts(first, step))
        end = self._grid.end_ts
        assert end is not None
        new_end = floor_ts(latest, step)
        if new_end - end < step - 1e-6:
            return
        cfg = self.config
        chunk = resample(
            (s for _, s in self._pending),
            cfg.step_minutes,
            cfg.max_gap_minutes,
            cfg.outdoor_max_gap_minutes,
            start_ts=end,
            end_ts=new_end,
        )
        self._grid.append_rows(chunk)
        horizon = new_end - self._lookback_s
        if self._pending[0][0] < horizon:
            idx = bisect.bisect_left(self._pending, horizon, key=lambda p: p[0])
            del self._pending[:idx]
        if len(self._grid) * step > self._history_s + 86400.0:
            self._trim()

    def _trim(self) -> None:
        if self._last_sample_ts is not None:
            self._grid.trim_before(self._last_sample_ts - self._history_s)

    # -- input changes ------------------------------------------------------------------
    def drop_outdoor(self, before_ts: float, keep: Callable[[float], bool]) -> int:
        """Forget the outdoor value of rows before ``before_ts`` where ``keep(ts)`` is False.

        After a change of outdoor source the rows older than the recorder history still
        carry the old source: the integration keeps them only where both sources agree
        (at night, a sun-warmed sensor reads like the weather). Returns the rows cleared.
        """
        grid = self._grid
        if grid.start_ts is None:
            return 0
        cleared = 0
        for k in range(len(grid)):
            ts = grid.ts(k)
            if ts >= before_ts:
                break
            if grid.outdoor[k] is not None and not keep(ts):
                grid.outdoor[k] = None
                cleared += 1
        return cleared

    def fill_neighbor(
        self, points: Sequence[tuple[float, float]], before_ts: float, max_gap_s: float = 7200.0
    ) -> int:
        """Fill missing neighbour values of rows before ``before_ts`` from coarse points.

        ``points`` are (epoch s, °C), e.g. hourly means of the long-term statistics, linearly
        interpolated when at most ``max_gap_s`` apart. Rows with a value keep it. Returns
        the rows filled.
        """
        grid = self._grid
        pts = sorted(points)
        if grid.start_ts is None or len(pts) < 2:
            return 0
        times = [p[0] for p in pts]
        filled = 0
        for k in range(len(grid)):
            ts = grid.ts(k)
            if ts >= before_ts:
                break
            if grid.neighbor[k] is not None:
                continue
            i = bisect.bisect_right(times, ts)
            if i == 0 or i == len(pts):
                continue
            (t0, v0), (t1, v1) = pts[i - 1], pts[i]
            if t1 - t0 > max_gap_s or t1 <= t0:
                continue
            grid.neighbor[k] = v0 + (v1 - v0) * (ts - t0) / (t1 - t0)
            filled += 1
        return filled

    # -- fitting ------------------------------------------------------------------------
    def fit_due(self, now: datetime) -> bool:
        if self._last_sample_ts is None or self._grid.end_ts is None:
            return False
        if self._last_fit_ts is None:
            return self._usable_hours() >= MIN_FIT_HOURS
        if ts_of(now) - self._last_fit_ts < REFIT_SECONDS:
            return False
        return self._data_end_at_fit is None or self._grid.end_ts > self._data_end_at_fit

    def _usable_hours(self) -> float:
        return self._grid.valid_indoor_count() * self.config.step_minutes / 60.0

    def _fit_grid(
        self,
        grid: Grid,
        now_ts: float,
        use_outdoor: bool | None = None,
        d_candidates: list[int] | None = None,
    ) -> _FitOutcome | None:
        """Regression plus the fallbacks (cooling τ, tangent dead time, episode rate)."""
        cfg = self.config
        regulation = regulation_mask(grid)
        ds = build_dataset(grid, cfg, now_ts, use_outdoor=use_outdoor, skip=regulation)
        if len(ds) * ds.dt_h < MIN_FIT_HOURS:
            return None
        effort = learning_effort(grid, regulation)
        res = fit_rc(ds, effort, cfg, d_candidates=d_candidates)
        if res is None:
            return None

        bad = bad_rows(grid, cfg.max_step_delta_k)
        heat_h, cool_h = experience_hours(grid, bad)
        step = cfg.step_minutes
        dmax = int(round(cfg.max_dead_time_minutes / step))

        # cross-checks (Ecronika/ha-preheat): fallbacks when excitation is weak
        cool = cooling_tau(grid, skip_minutes=max(30.0, (res.d_steps + 1) * step))
        if not ds.use_outdoor:
            cool = None  # needs an outdoor reference
        tangent = tangent_dead_time(grid)
        fixed: dict[int, float] = {}
        fallbacks: list[str] = []
        weak = heat_h < WEAK_EXCITATION_HOURS or cool_h < WEAK_EXCITATION_HOURS
        d_steps = res.d_steps
        if weak and tangent is not None and d_candidates is None:
            d_steps = min(dmax, max(0, round(tangent.minutes / step)))
            fallbacks.append("dead_time_from_tangent")
        b_unidentified = "b" in res.projected
        if (weak or b_unidentified) and cool is not None:
            fixed[1] = 1.0 / cool.tau_hours
            fallbacks.append("loss_rate_from_cooling")
        if fallbacks:
            res = self._refit(ds, effort, res, d_steps, fixed)

        # full-effort heating rate measured on real heat-up episodes
        episode = episode_heating_rate(grid, res.b, res.c, res.d_steps, ds.use_outdoor)
        if episode is not None and episode.a_k_per_h > 0:
            gap = abs(res.a - episode.a_k_per_h) / episode.a_k_per_h
            if gap > EPISODE_DISAGREEMENT:
                fixed[0] = episode.a_k_per_h
                if "b" not in res.projected:
                    # keep an identified b; one stuck on a bound stays free (and, if
                    # projected again, unreliable)
                    fixed[1] = res.b
                fallbacks.append("heating_rate_from_episodes")
                res = self._refit(ds, effort, res, res.d_steps, fixed)
        return _FitOutcome(
            res,
            ds,
            effort,
            regulation,
            bad,
            heat_h,
            cool_h,
            fixed,
            fallbacks,
            cool,
            tangent,
            episode,
        )

    def fit(self, now: datetime) -> dict[str, Any]:
        t_start = time.perf_counter()
        cfg = self.config
        now_ts = ts_of(now)
        self._last_fit_ts = now_ts
        # fit runs in an executor while samples keep arriving: work on a snapshot
        raw_grid = self._grid.snapshot()
        self._data_end_at_fit = raw_grid.end_ts
        weight, weight_search = self._neighbor_weight(raw_grid, now_ts)
        grid = blend_grid(raw_grid, weight)
        out = self._fit_grid(grid, now_ts)
        if out is None:
            rows = len(build_dataset(grid, cfg, now_ts, skip=regulation_mask(grid)))
            self._summary = {"status": "insufficient_data", "rows": rows}
            return dict(self._summary)
        res, ds, effort, regulation = out.res, out.ds, out.effort, out.regulation
        bad, heat_h, cool_h = out.bad, out.heat_h, out.cool_h
        fixed, fallbacks, cool, tangent, episode = (
            out.fixed,
            out.fallbacks,
            out.cool,
            out.tangent,
            out.episode,
        )
        step = cfg.step_minutes
        reliable, unreliable_reason = self._plausible(res, ds.use_outdoor, fixed)

        # holdout evaluation with parameters fitted on the first 80 % only: the
        # regression *and* its fallbacks (cooling τ, episode rate) see only training rows
        evaluation = None
        n = len(ds)
        if n * ds.dt_h >= MIN_QUALITY_HOURS:
            k_hold = ds.k[int((1.0 - HOLDOUT_FRACTION) * n)]
            train = grid.head(k_hold)
            out_tr = self._fit_grid(
                train, now_ts, use_outdoor=ds.use_outdoor, d_candidates=[res.d_steps]
            )
            if out_tr is not None:
                r_tr = out_tr.res
                p_tr = Params(r_tr.a, r_tr.b, r_tr.c, r_tr.d_steps, ds.use_outdoor)
                evaluation = evaluate(grid, p_tr, bad, k_hold, effort=effort)

        self._params = {
            "a": res.a,
            "b": res.b,
            "c": res.c,
            "d_minutes": res.d_steps * step,
            "use_outdoor": ds.use_outdoor,
            "reliable": reliable,
            "neighbor_weight": weight,
        }
        self._outdoor_ref = self._recent_mean(self._grid.outdoor)
        self._neighbor_ref = self._recent_mean(self._grid.neighbor)
        rmse = evaluation.rmse if evaluation else None
        base = evaluation.baseline_rmse if evaluation else None
        # real heat-ups: measured vs predicted (final parameters) -> preheat correction
        p_final = Params(res.a, res.b, res.c, res.d_steps, ds.use_outdoor)
        fresh = decision_errors(grid, p_final, bad)
        self._episode_errors = merge_errors(
            self._episode_errors, fresh, grid.start_ts if grid.start_ts is not None else 0.0
        )
        self._correction = self._correction_of(self._episode_errors)
        loo = leave_one_out(self._episode_errors) if self._correction.active else None
        mat = maturity(heat_h, cool_h, rmse, base, loo) if reliable else 0.0
        self._quality = {
            "maturity": mat,
            "samples": grid.valid_indoor_count(),
            "heating_hours": heat_h,
            "cooling_hours": cool_h,
            "rmse_c": rmse,
            "baseline_rmse_c": base,
            "rmse_4h_c": evaluation.rmse_4h if evaluation else None,
            "baseline_rmse_4h_c": evaluation.baseline_rmse_4h if evaluation else None,
            "duration_mae_minutes": evaluation.duration_mae if evaluation else None,
            "episodes": evaluation.episodes if evaluation else 0,
            "episode_bias_minutes": loo["bias_min"] if loo else None,
            "p80_coverage": loo["p80_coverage"] if loo else None,
        }
        cross: dict[str, Any] = {}
        if cool is not None:
            cross["cooling_tau_h"] = round(cool.tau_hours, 3)
            cross["cooling_segments"] = cool.segments
            cross["tau_ratio"] = round(cool.tau_hours * res.b, 3)
        if tangent is not None:
            cross["tangent_dead_time_min"] = round(tangent.minutes, 1)
            cross["tangent_edges"] = tangent.edges
        self._summary = {
            "status": "ok",
            "mode": "outdoor" if ds.use_outdoor else "no_outdoor",
            **self._fit_dict(res),
            "time_constant_h": round(1.0 / res.b, 3),
            "neighbor_weight": weight,
            "neighbor_search": weight_search,
            "outdoor_time_constant_h": (
                round(1.0 / (res.b * (1.0 - weight)), 3) if weight < 1.0 else None
            ),
            "neighbor_coupling_per_h": round(res.b * weight, 5),
            "fallbacks": fallbacks,
            "reliable": reliable,
            "unreliable_reason": unreliable_reason,
            "regulation_rows_skipped": sum(regulation),
            "episode_heating_rate": (
                {
                    "a_k_per_h": round(episode.a_k_per_h, 4),
                    "episodes": episode.episodes,
                    "rates": episode.rates,
                }
                if episode is not None
                else None
            ),
            "cross_check": cross,
            "quality": {k: _r(v) if isinstance(v, float) else v for k, v in self._quality.items()},
            "evaluation_windows": evaluation.windows if evaluation else 0,
            "heat_up_episodes_total": len(heat_up_episodes(grid, bad, 0, res.d_steps + 1)),
            "episode_errors_min": evaluation.episode_errors if evaluation else [],
            "preheat_correction": self._correction_dict(),
            "preheat_correction_loo": (
                {k: _r(v, 3) if isinstance(v, float) else v for k, v in loo.items()}
                if loo
                else None
            ),
            "fit_seconds": round(time.perf_counter() - t_start, 3),
        }
        return dict(self._summary)

    @staticmethod
    def _correction_of(errors: list[EpisodeError]) -> Correction:
        return correction_from([e.ratio for e in errors], [e.duty for e in errors])

    def _correction_dict(self) -> dict[str, Any]:
        corr = self._correction
        return {
            "active": corr.active,
            "episodes": corr.episodes,
            "factor": round(corr.factor, 3),
            "p80_factor": round(corr.p80, 3),
            "mean_duty": _r(corr.duty, 3),
        }

    def _refit(
        self,
        ds: Dataset,
        effort: list[float | None],
        res: FitResult,
        d_steps: int,
        fixed: dict[int, float],
    ) -> FitResult:
        """Refit with some parameters fixed, keeping the dead-time diagnostics."""
        res2 = fit_rc(ds, effort, self.config, d_candidates=[d_steps], fixed=fixed, mask=res.masked)
        if res2 is None:
            return res
        res2.criterion, res2.flatness = res.criterion, res.flatness
        return res2

    def _plausible(
        self, res: FitResult, use_outdoor: bool, fixed: dict[int, float]
    ) -> tuple[bool, str | None]:
        """Physical sanity of the fitted parameters (an unreliable model gives no preheat)."""
        if "b" in res.projected and 1 not in fixed:
            return False, "loss_rate_unidentified"
        # (a + c)/b: how far above the outdoor (or the learnt mean) full heating settles
        if equilibrium(0.0, res.a, res.b, res.c) > PLAUSIBLE_MAX_RISE_K + (
            0.0 if use_outdoor else NO_OUTDOOR_MEAN_C
        ):
            return False, "max_reachable_implausible"
        return True, None

    def _fit_dict(self, res: FitResult) -> dict[str, Any]:
        d = res.as_dict(self.config.step_minutes)
        d["criterion"] = {
            str(int(k * self.config.step_minutes)): round(v, 5) for k, v in res.criterion.items()
        }
        return d

    def _neighbor_weight(self, grid: Grid, now_ts: float) -> tuple[float, dict[str, float]]:
        """Weight of the neighbouring rooms in the environment temperature (0 = none).

        Every candidate weight is fitted on the rows that have both an outdoor and a
        neighbour value (dead time of the weight-0 fit) and scored by its open-loop
        ``LONG_HORIZON_MIN`` forecast error on the same data, with the neighbours held at
        their temperature at the start of each window (as the preheat and coast
        predictions do: the future neighbour temperatures are unknown). A one-step
        residual, or a forecast with the observed neighbours, rewards a strong coupling
        that follows the neighbours but drifts once they change. A larger weight must
        lower the error by ``NEIGHBOR_MIN_GAIN`` to be preferred.
        """
        cfg = self.config
        both = sum(
            1
            for i, o, n in zip(grid.indoor, grid.outdoor, grid.neighbor, strict=True)
            if i is not None and o is not None and n is not None
        )
        indoor = sum(1 for i in grid.indoor if i is not None)
        hours = both * cfg.step_minutes / 60.0
        # the main fit must run in outdoor mode (≥ half of the rows with an outdoor value)
        if both < NEIGHBOR_MIN_COVERAGE * indoor or hours < NEIGHBOR_MIN_HOURS:
            return 0.0, {}
        regulation = regulation_mask(grid)
        effort = learning_effort(grid, regulation)
        bad = bad_rows(grid, cfg.max_step_delta_k)
        scores: dict[float, float] = {}
        d_fixed: list[int] | None = None
        for w in NEIGHBOR_WEIGHTS:
            blended = blend_grid(grid, w, require_neighbor=True)
            ds = build_dataset(blended, cfg, now_ts, use_outdoor=True, skip=regulation)
            res = fit_rc(ds, effort, cfg, d_candidates=d_fixed)
            if res is None or "b" in res.projected:
                continue
            if d_fixed is None:
                d_fixed = [res.d_steps]
            rmse, windows = held_neighbor_rmse(grid, res, w, bad, effort)
            if rmse is not None and windows >= NEIGHBOR_MIN_WINDOWS:
                scores[w] = rmse
        if 0.0 not in scores:
            return 0.0, {}
        lowest = min(scores.values())
        best = min(w for w, s in scores.items() if s <= lowest * (1.0 + NEIGHBOR_MIN_GAIN))
        if scores[best] > scores[0.0] * (1.0 - NEIGHBOR_MIN_GAIN):
            best = 0.0
        return best, {f"{w:.1f}": round(s, 4) for w, s in scores.items()}

    def _recent_mean(self, column: list[float | None]) -> float | None:
        n = int(OUTDOOR_REF_HOURS * 60 / self.config.step_minutes)
        vals = [v for v in column[-n:] if v is not None]
        return sum(vals) / len(vals) if vals else None

    def _current_neighbor(self) -> float | None:
        """Newest neighbour temperature (pending samples, else the grid), else the 24-h mean."""
        latest = self._last_sample_ts
        for t, s in reversed(self._pending):
            if s.neighbor_c is not None:
                if latest is None or latest - t <= NEIGHBOR_CURRENT_MAX_AGE_S:
                    return s.neighbor_c
                break
        n = int(NEIGHBOR_CURRENT_MAX_AGE_S / self._step_s)
        for v in reversed(self._grid.neighbor[-n:]):
            if v is not None:
                return v
        return self._neighbor_ref

    # -- queries ------------------------------------------------------------------------
    def parameters(self) -> ThermalParameters | None:
        p = self._params
        if p is None:
            return None
        return ThermalParameters(
            p["a"],
            p["b"],
            p["c"],
            p["d_minutes"],
            bool(p.get("reliable", True)),
            float(p.get("neighbor_weight", 0.0)),
        )

    def last_fit_summary(self) -> dict[str, Any]:
        """Summary of the last fit (diagnostics)."""
        return dict(self._summary)

    def _outdoor_function(
        self, now: datetime, outdoor_c: float | None, forecast: Sequence[ForecastPoint]
    ) -> tuple[Any, str]:
        """(minutes → mean environment temperature, source) or (None, reason).

        With a neighbour weight ``w`` the environment is ``(1 − w)·outdoor + w·Tn``, the
        neighbouring rooms held at their current temperature.
        """
        p = self._params
        assert p is not None
        if not p["use_outdoor"]:
            return (lambda _m: 0.0), "not_used"
        outdoor_for, source = self._pure_outdoor_function(now, outdoor_c, forecast)
        w = float(p.get("neighbor_weight", 0.0))
        if outdoor_for is None or w <= 0.0:
            return outdoor_for, source
        tn = self._current_neighbor()
        if tn is None:
            return None, "no_neighbor"
        return (lambda m: (1.0 - w) * outdoor_for(m) + w * tn), source

    def _pure_outdoor_function(
        self, now: datetime, outdoor_c: float | None, forecast: Sequence[ForecastPoint]
    ) -> tuple[Any, str]:
        pts = outdoor_curve(forecast, now, outdoor_c)
        if forecast and pts:
            source = "forecast"
        elif pts:
            source = "current"
        elif self._outdoor_ref is not None:
            pts = [(ts_of(now), self._outdoor_ref)]
            source = "model_reference"
        else:
            return None, "no_outdoor"
        t0 = ts_of(now)
        return (lambda m: mean_over(pts, t0, t0 + m * 60.0)), source

    def preheat(
        self,
        now: datetime,
        start_c: float,
        target_c: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
        max_c: float | None = None,
        quantile: float | None = None,
    ) -> PreheatEstimate:
        p = self._params
        if p is None:
            return PreheatEstimate(
                None, False, target_c, start_c, None, None, {"status": "not_fitted"}
            )
        a, b, c, d = p["a"], p["b"], p["c"], p["d_minutes"]
        outdoor_for, source = self._outdoor_function(now, outdoor_c, forecast)
        reason: dict[str, Any] = {
            "model": "rc",
            "mode": "outdoor" if p["use_outdoor"] else "no_outdoor",
            "a_k_per_h": a,
            "b_per_h": b,
            "c_k_per_h": c,
            "dead_time_minutes": d,
            "time_constant_h": 1.0 / b,
            "outdoor_source": source,
        }
        if not p.get("reliable", True):
            reason["status"] = "unreliable"
            reason["unreliable_reason"] = self._summary.get("unreliable_reason")
            return PreheatEstimate(None, False, target_c, start_c, None, None, reason)
        w = float(p.get("neighbor_weight", 0.0))
        tn = self._current_neighbor() if w > 0.0 else None
        if w > 0.0:
            reason["neighbor_weight"] = w
            reason["neighbor_c"] = tn
        if outdoor_for is None:
            reason["status"] = source if source == "no_neighbor" else "no_outdoor"
            return PreheatEstimate(None, False, target_c, start_c, None, None, reason)

        def minutes_for(tout: float) -> float | None:
            return preheat_minutes(start_c, target_c, tout, a, b, c, d, max_c)[0]

        minutes, tout_eff, info = solve_duration(minutes_for, outdoor_for)
        _, pinfo = preheat_minutes(start_c, target_c, tout_eff, a, b, c, d, max_c)
        t_inf = equilibrium(tout_eff, a, b, c)
        reason.update(pinfo)
        reason["solve"] = info
        reason["status"] = "ok" if minutes is not None else "unreachable"
        corr = self._correction
        reason["correction"] = self._correction_dict()
        full = minutes
        p50 = p80 = None
        if full is not None:
            p50, p80 = full * corr.factor, full * corr.p80
            minutes = full * corr.at(quantile) if quantile is not None else p50
        return PreheatEstimate(
            minutes=minutes,
            minutes_full_power=full,
            minutes_p50=p50,
            minutes_p80=p80,
            reachable=minutes is not None,
            target_c=target_c,
            start_c=start_c,
            outdoor_used_c=(
                (tout_eff - w * tn) / (1.0 - w)
                if p["use_outdoor"] and tn is not None and w < 1.0
                else (tout_eff if p["use_outdoor"] else None)
            ),
            max_reachable_c=max_reachable(t_inf, max_c),
            reason=reason,
        )

    def coast(
        self,
        now: datetime,
        start_c: float,
        minutes: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
        floor_c: float | None = None,
    ) -> float | None:
        p = self._params
        if p is None or not p.get("reliable", True):
            return None
        outdoor_for, _ = self._outdoor_function(now, outdoor_c, forecast)
        if outdoor_for is None:
            return None
        tout = outdoor_for(max(0.0, minutes))
        temp = coast_temperature(start_c, max(0.0, minutes), tout, p["b"], p["c"])
        if floor_c is not None and floor_c < start_c:
            temp = max(temp, floor_c)
        return temp

    def hold_cost(self, target_c: float, outdoor_c: float | None) -> tuple[float, float] | None:
        p = self._params
        if p is None or not p.get("reliable", True):
            return None
        if p["use_outdoor"]:
            tout = outdoor_c if outdoor_c is not None else self._outdoor_ref
            if tout is None:
                return None
            w = float(p.get("neighbor_weight", 0.0))
            if w > 0.0:
                tn = self._current_neighbor()
                if tn is None:
                    return None
                tout = (1.0 - w) * tout + w * tn
        else:
            tout = 0.0
        loss = max(0.0, p["b"] * (target_c - tout) - p["c"])
        return loss, min(1.0, loss / p["a"]) if p["a"] > 0 else 1.0

    def quality(self) -> QualityReport:
        q = self._quality
        samples = self._grid.valid_indoor_count()
        if q is None:
            return QualityReport(0.0, samples, 0.0, 0.0, None, None, None, 0)
        return QualityReport(
            maturity=q["maturity"],
            samples=samples,
            heating_hours=q["heating_hours"],
            cooling_hours=q["cooling_hours"],
            rmse_c=q["rmse_c"],
            baseline_rmse_c=q["baseline_rmse_c"],
            duration_mae_minutes=q["duration_mae_minutes"],
            episodes=q["episodes"],
            rmse_4h_c=q.get("rmse_4h_c"),
            baseline_rmse_4h_c=q.get("baseline_rmse_4h_c"),
            episode_bias_minutes=q.get("episode_bias_minutes"),
            p80_coverage=q.get("p80_coverage"),
        )

    # -- persistence --------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "model": "rc",
            "config": asdict(self.config),
            "grid": self._grid.to_dict(),
            "pending": [
                [t, s.indoor_c, s.outdoor_c, s.effort, int(s.excluded), s.setpoint_c, s.neighbor_c]
                for t, s in self._pending
            ],
            "last_sample_ts": self._last_sample_ts,
            "params": dict(self._params) if self._params else None,
            "outdoor_ref": self._outdoor_ref,
            "neighbor_ref": self._neighbor_ref,
            "quality": dict(self._quality) if self._quality else None,
            "last_fit_ts": self._last_fit_ts,
            "data_end_at_fit": self._data_end_at_fit,
            "summary": self._summary,
            "episode_errors": [e.to_list() for e in self._episode_errors],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], config: ModelConfig) -> RCThermalModel:
        if not isinstance(data, dict) or data.get("version") not in SUPPORTED_STATE_VERSIONS:
            raise ValueError("unsupported model state")
        model = cls(config)
        params = data.get("params")
        if params:
            model._params = {
                "a": float(params["a"]),
                "b": float(params["b"]),
                "c": float(params["c"]),
                "d_minutes": float(params["d_minutes"]),
                "use_outdoor": bool(params["use_outdoor"]),
                "reliable": bool(params.get("reliable", True)),
                "neighbor_weight": float(params.get("neighbor_weight", 0.0)),
            }
        model._outdoor_ref = data.get("outdoor_ref")
        model._neighbor_ref = data.get("neighbor_ref")
        model._quality = data.get("quality")
        model._last_fit_ts = data.get("last_fit_ts")
        model._data_end_at_fit = data.get("data_end_at_fit")
        model._summary = data.get("summary") or {}
        # v1/v2: no episode errors yet (rebuilt from the grid at the next fit)
        try:
            model._episode_errors = [
                EpisodeError.from_list(row) for row in data.get("episode_errors") or []
            ]
        except (IndexError, TypeError, ValueError):
            model._episode_errors = []
        model._episode_errors = [e for e in model._episode_errors if e.predicted_min > 0]
        model._correction = model._correction_of(model._episode_errors)
        model._last_sample_ts = data.get("last_sample_ts")
        grid_data = data.get("grid")
        if grid_data and float(grid_data.get("step_minutes", 0)) == config.step_minutes:
            try:
                model._grid = Grid.from_dict(grid_data)
            except (KeyError, ValueError, TypeError):
                model._grid = Grid(config.step_minutes)
            for row in data.get("pending", []):
                # v1 rows have no setpoint (5 fields); v2 rows carry it as the 6th, v4
                # rows the neighbour temperature as the 7th.
                t, ind, out, eff, exc = row[:5]
                sp = row[5] if len(row) > 5 else None
                nb = row[6] if len(row) > 6 else None
                model._pending.append((t, Sample(dt_of(t), ind, out, eff, bool(exc), sp, nb)))
        model._trim()
        return model
