"""``ZoneModel``: the v1 facade over the integral-balance estimator (spec §3.9).

It keeps the :class:`~rtm_core.base.ThermalModel` contract the coordinator uses and wires
the v1 pipeline:

- **data**: live and historical samples on the 5-minute fine ring (14 days,
  :class:`~rtm_core.ring.FineRing`); hours that leave the ring are rolled up
  (:func:`~rtm_core.rollup.rollup`) into the permanent hourly archive
  (:class:`~rtm_core.archive.HourlyArchive`, 730 days).
- **fit** (:meth:`ZoneModel.fit`): episode log update with the parameters in use →
  emitter-lag search on the ring with the archive in the score
  (:func:`~rtm_core.emitter.search_lag`) → model selection at that lag, dead-neighbour
  rule with the last good set (:func:`~rtm_core.estimate.select_model`) → stability rule
  once ``ready`` (:func:`~rtm_core.estimate.limit_step`) → plausibility → rolling-origin
  evaluation (:func:`~rtm_core.evaluate.rolling_origin`) → calibration
  (:class:`~rtm_core.calibrate.Calibration`) → with the neighbour term, the companion
  node of the rest of the house (:func:`~rtm_core.estimate.fit_house` on 6-hour
  windows, switched on per horizon by :func:`~rtm_core.estimate.validate_house`).
- **predictions**: one forward simulator (:mod:`rtm_core.simulate`) for ``preheat``,
  ``coast`` and ``latest_start``; the minutes are calibrated by the logged
  ``actual / predicted`` ratios.

Persistence: :meth:`to_dict` writes model state version 5 (``"model": "ib"``);
:meth:`from_dict` also reads the v0.5 states 1–4 through
:func:`rtm_core.migrate.migrate_state_v4`.
"""

from __future__ import annotations

import bisect
import contextlib
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Any

import numpy as np

from .archive import HourlyArchive
from .base import (
    SIM_HORIZON_MINUTES,
    UNREACHABLE_MARGIN_K,
    ForecastPoint,
    ModelConfig,
    PreheatEstimate,
    QualityReport,
    Sample,
    ThermalModel,
    ThermalParameters,
)
from .calibrate import Calibration
from .emitter import (
    LAG_WIN_REL,
    EmitterKind,
    lag_candidates,
    measured_dead_time,
    open_loop_data,
    open_loop_sse,
    room_rollout,
    room_terms,
    search_lag,
    window_residuals,
    window_sse,
)
from .episodes import (
    TOP_LOOKAHEAD_ROWS,
    Episode,
    EpisodeLog,
    HeatUp,
    detect_heatups,
    heatup_episodes,
)
from .estimate import (
    C_MAX,
    HOUSE_HORIZONS_H,
    TERMS,
    fit_house,
    fit_zone,
    limit_step,
    open_loop_cv,
    select_model,
    validate_house,
)
from .evaluate import (
    Status,
    cooling_exposure,
    derive_status,
    empty_rolling,
    heat_signal_check,
    maturity,
    rolling_origin,
    status_reasons,
)
from .features import (
    ARCHIVE_DROP_FLAGS,
    COLD_REF_C,
    HouseData,
    RingPrep,
    Windows,
    archive_q,
    archive_weights,
    archive_window_mask,
    concat_windows,
    house_windows,
    nan_array,
    prepare_ring,
    window_mask,
    windows_from_archive,
    windows_from_ring,
)
from .hybrid import (
    LEGACY,
    MODEL,
    LegacyCooling,
    branch_at,
    choose,
    coast_scores,
    fit_legacy,
    legacy_sample,
    new_legacy_model,
    ring_legacy_samples,
)
from .lag import lowpass, transit_state
from .outdoor import effective_series
from .ring import FineRing, ceil_ts, dt_of, floor_ts, resample, ts_of
from .rollup import rollup
from .simulate import STEP_MIN, Inputs, Plan, Scenario, time_to_target, trajectory
from .simulate import latest_start as sim_latest_start
from .solar import DIRECTIONS, solar_index
from .sun import elevations_deg, positions_deg
from .types import F_WINDOW, HourRow, HouseParams, ZoneParams

STATE_VERSION = 5
MODEL_NAME = "ib"  # integral balance
SUPPORTED_STATE_VERSIONS = frozenset({1, 2, 3, 4, 5})
RING_DAYS = 14.0  # fine ring (spec §3)
ARCHIVE_DAYS = 730  # the default of ModelConfig.archive_days
CONTEXT_DAYS = 14  # outdoor ``auto``: archive days before the ring read with the ring
MIN_FIT_HOURS = 3.0  # usable data needed before the first fit
REFIT_SECONDS = 3600.0
LEGACY_REFIT_S = 6 * 3600.0  # the 0.5 coasting branch is refitted at most this often
COAST_LOG = 64  # logged refits of both coasting branches (16 days at LEGACY_REFIT_S)
# a rejected solar term (spec §3.5) is tried again by the first fit a day after: its
# held-out score is the costly part of selection, and a day adds one day of sun
SOLAR_RECHECK_S = 86400.0
# the forecast cloud attenuates the predicted sun only when at least this share of the
# fit's weighted data carried cloud (else s was fitted mostly on the clear-sky proxy)
CLOUD_FIT_SHARE = 0.5
HOUSE_KEEP_MAX_S = 7 * 86400.0  # a node kept without a house signal expires after this
PLATEAU_ROWS = 6  # 30 min: a room that holds its temperature while it reports heat ...
PLATEAU_SLOPE_K_H = 0.3  # ... (|dT/dt| below this) receives only the heat it loses ...
PLATEAU_SETPOINT_K = 0.4  # ... when it is this close to its setpoint (a valve holding it)
STATE_MAX_AGE_S = 1800.0  # newest data older than this: the emitter state is unknown
DEFAULT_QUANTUM = 0.1  # sensor resolution (K) when the ring cannot tell
OUTDOOR_REF_HOURS = 24.0
SEASON_DAYS = 15  # archive seasonal outdoor mean: rows within ± this many days of year
NEIGHBOR_CURRENT_MAX_AGE_S = 3 * 3600.0
PARAM_HISTORY = 24  # fits kept to predict a heat-up with the data before it
P50, P80, P90 = 0.5, 0.8, 0.9
# no outdoor sensor and no weather entity (spec §3.5 "Neither: seasonal constant; status
# no_outdoor, wider band"): the outdoor temperature is a level the fit learns ...
SEASONAL_MEAN_C = 10.0  # first guess: a mid-latitude northern climate ...
SEASONAL_AMP_K = 8.0  # ... coldest around 20 January
SEASONAL_COLDEST_DOY = 20.0
SEASONAL_ITERATIONS = 8  # constant refits until c ≈ 0 (the constant carries the gains)
SEASONAL_C_TOL = 0.01  # K/h
# ... plus a daily cycle of the learnt amplitude, warmest at 15:00 UTC (the core has no
# time zone: 1–2 h early in central Europe); without it the night cooling, faster than
# the mean outdoor explains, doubles b on the synthetic rooms (0.235 vs 0.12)
DIURNAL_PEAK_UTC_H = 15.0
DIURNAL_AMPS_K = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
# ... and a level per UTC day (weather fronts), estimated from the windows' residuals;
# a prediction carries the newest day's level
DAY_LEVEL_ITERATIONS = 3
NO_OUTDOOR_BAND = 2.0  # quantile spread (p80 − p50, p90 − p50) × this without outdoor
# arrival_temperature band (spec §3.3/§3.7, Task 6.3): a p10–p90 band around the coast,
# σ(h) = σ_3h·√(h/3 h) with σ_3h the rolling-origin 3-hour RMSE, a prior before it
COAST_BAND_Z = 1.2816  # half-width of the central 80 % of a normal error
# K: a deliberately wide prior (√-scaled it gives ≈ 0.4 K at 12 h, the top of the
# prototype's 12-h coast RMSE 0.25–0.37 K); calibrating the band is routed to Task 8.1
COAST_SIGMA_3H_PRIOR = 0.2
LOW_CONFIDENCE_MINUTES = 24 * 60.0  # predictions beyond 24 h are low_confidence
CONFIDENCE = {Status.READY: "high", Status.PROVISIONAL: "medium"}
# the live open-window state (spec §3.5): the detector on the newest rows of the ring,
# with the emitter lag's warm-up (3 τ + the dead time) before them
WINDOW_LIVE_ROWS = 36  # 3 h


# the seasonal outdoor profile: (T_c or None = measured outdoor, daily amplitude K,
# per-day level offsets)
type Season = tuple[float | None, float, dict[int, float]]
type HousePub = tuple[HouseParams | None, dict[str, Any]]  # node, its fit scores


def _params_to_dict(p: ZoneParams | None) -> dict[str, Any] | None:
    if p is None:
        return None
    d = p._asdict()
    d["terms"] = list(p.terms)
    d["dropped_inputs"] = list(p.dropped_inputs)
    d["selection"] = [[t, None if not math.isfinite(g) else round(g, 5)] for t, g in p.selection]
    return d


def _params_from_dict(d: Any) -> ZoneParams | None:
    if not isinstance(d, dict):
        return None
    try:
        return ZoneParams(
            a=float(d["a"]),
            b_o=float(d["b_o"]),
            k_n=float(d["k_n"]),
            c=float(d["c"]),
            s=float(d.get("s", 0.0)),
            a1=float(d.get("a1", 0.0)),
            tau_h_min=float(d.get("tau_h_min", 0.0)),
            d_min=int(d.get("d_min", 0)),
            terms=tuple(str(t) for t in d.get("terms", ())),
            reliable=bool(d.get("reliable", False)),
            reason=d.get("reason"),
            n_windows=int(d.get("n_windows", 0)),
            dropped_inputs=tuple(str(t) for t in d.get("dropped_inputs", ())),
            selection=tuple(
                (str(t), math.nan if g is None else float(g)) for t, g in d.get("selection", ())
            ),
            neighbor_ring_short=bool(d.get("neighbor_ring_short", False)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _house_to_dict(h: HouseParams | None) -> dict[str, Any] | None:
    if h is None:
        return None
    return {
        "a_h": h.a_h,
        "b_h": h.b_h,
        "k_z": h.k_z,
        "c_h": h.c_h,
        "enabled": bool(h.enabled),
        "horizons_ok": [int(x) for x in h.horizons_ok],
        "alone_rate": [[int(hz), float(r)] for hz, r in h.alone_rate],
        "duty": None if h.duty is None else float(h.duty),
        "fit_ts": None if h.fit_ts is None else float(h.fit_ts),
    }


def _house_from_dict(d: Any) -> HouseParams | None:
    """The persisted companion node (state key ``"house"``, written from Task 6.2 on;
    older cores ignore the key, so a downgrade drops the node, never the state)."""
    if not isinstance(d, dict):
        return None
    try:
        vals = [float(d[k]) for k in ("a_h", "b_h", "k_z", "c_h")]
        if not all(math.isfinite(v) for v in vals):
            return None
        ok = tuple(int(x) for x in d.get("horizons_ok", ()) if int(x) in HOUSE_HORIZONS_H)
        rate = tuple(
            (int(hz), max(1.0, float(r)))
            for hz, r in d.get("alone_rate", ())
            if int(hz) in ok and math.isfinite(float(r))
        )
        duty = d.get("duty")
        duty = (
            float(min(1.0, max(0.0, duty)))
            if isinstance(duty, (int, float)) and math.isfinite(duty)
            else None
        )
        fit_ts = d.get("fit_ts")
        fit_ts = (
            float(fit_ts) if isinstance(fit_ts, (int, float)) and math.isfinite(fit_ts) else None
        )
        return HouseParams(*vals, bool(d.get("enabled", False)), ok, rate, duty, fit_ts)
    except (KeyError, TypeError, ValueError):
        return None


def _curve(
    now_ts: float, outdoor_c: float | None, forecast: Sequence[ForecastPoint]
) -> list[tuple[float, float]]:
    """Sorted (epoch s, °C) breakpoints; the current reading anchors ``now``."""
    pts = sorted((ts_of(p.ts), float(p.outdoor_c)) for p in forecast if p.outdoor_c is not None)
    if outdoor_c is not None:
        pts = [(now_ts, float(outdoor_c))] + [(t, v) for t, v in pts if t > now_ts]
    return pts


def _interp_fn(pts: list[tuple[float, float]], now_ts: float) -> Callable[[float], float]:
    """``m`` minutes from now → °C, linear between the points, clamped outside; ``m``
    may be an array (one vectorised call in ``simulate.series``)."""
    xs = np.array([t for t, _ in pts], dtype=float)
    ys = np.array([v for _, v in pts], dtype=float)
    return lambda m: np.interp(now_ts + np.asarray(m, dtype=float) * 60.0, xs, ys)


def estimate_quantum(ring: FineRing) -> float:
    """Sensor resolution (K) from the ring: the smallest step between consecutive
    reported indoor values (rounded to 0.01 K, clipped to [0.01, 0.5]); 0.1 K when the
    ring has no step."""
    vals = np.array([np.nan if v is None else v for v in ring.indoor], dtype=float)
    d = np.abs(np.diff(vals))
    d = np.round(d[np.isfinite(d)], 3)
    d = d[d >= 0.005]
    if d.size == 0:
        return DEFAULT_QUANTUM
    return float(min(0.5, max(0.01, round(float(d.min()), 2))))


def _alone_factor(house: HouseParams, minutes: float) -> float:
    """The held-out `alone` rate factor (≥ 1) for a heat-up of ``minutes``: that of the
    longest horizon with one not beyond the heat-up, else of the shortest; 1 without."""
    pairs = sorted(house.alone_rate)
    if not pairs:
        return 1.0
    hours = max(0.0, float(minutes)) / 60.0
    below = [r for hz, r in pairs if hz <= hours + 1e-9]
    return below[-1] if below else pairs[0][1]


def effective_scenario(house: HouseParams | None, minutes: float, scenario: Scenario) -> Scenario:
    """The scenario the simulator may use for a prediction ``minutes`` ahead: the
    companion node only where it beat frozen neighbours (``house.horizons_ok``, spec
    §3.3): the smallest validated horizon ≥ the prediction's must be in it, else
    ``"frozen"``. Without an enabled node every scenario is ``"frozen"``."""
    if house is None or not house.enabled or scenario == "frozen":
        return "frozen"
    hours = max(0.0, float(minutes)) / 60.0
    grid = [h for h in HOUSE_HORIZONS_H if h >= hours - 1e-9]
    if not grid or grid[0] not in house.horizons_ok:
        return "frozen"
    return scenario


DUTY_WINDOW_S = 14 * 86400.0  # the siblings' recent duty: over the last 14 days
DUTY_HEATING_REL = 0.5  # heating hours: q_h ≥ this share of the window's 95th percentile
DUTY_Q_MIN = 0.05  # ... and above this


class ZoneModel(ThermalModel):
    """Per-zone v1 model: fine ring + hourly archive, integral-balance estimator,
    forward simulator, episode-log calibration and status (module docstring)."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        # the house signal q_h of the sibling zones (set_house_signal), not persisted
        self._house_signal: np.ndarray | None = None
        # the site (latitude, longitude) of the outdoor mode ``auto`` (set_site), not
        # persisted; memo of the sun's elevation per row and of the archive's outdoor
        self._site: tuple[float, float] | None = None
        self._elev_memo: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._az_memo: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._arch_out_memo: tuple[Any, np.ndarray, np.ndarray] | None = None
        self._arch_sun_memo: tuple[Any, np.ndarray, np.ndarray] | None = None
        self.reset()

    def set_site(self, latitude: float | None, longitude: float | None) -> None:
        """The zone's site, for the sun's elevation of the outdoor mode ``auto``
        (:mod:`rtm_core.outdoor`: night offset, sun exposure, shade cap). Not persisted
        (no location in the stores or diagnostics): the caller sets it after every
        construction or restore. Without it ``auto`` reads like ``sensor`` and there is
        no solar proxy (the term ``"solar"`` is not offered to model selection)."""
        site = (
            None if latitude is None or longitude is None else (float(latitude), float(longitude))
        )
        if site != self._site:
            if self._site is not None:
                # the site moved: the solar check was made for another sun (a restored
                # model starts without a site and keeps its check: see _solar_fresh)
                self._solar_check = None
            self._site = site
            self._elev_memo, self._arch_out_memo = {}, None
            self._az_memo, self._arch_sun_memo = {}, None

    # -- state ----------------------------------------------------------------------------
    @property
    def _step_s(self) -> float:
        return self.config.step_minutes * 60.0

    @property
    def _lookback_s(self) -> float:
        cfg = self.config
        return max(cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes) * 60.0

    @property
    def _history_s(self) -> float:
        return RING_DAYS * 86400.0

    @property
    def emitter(self) -> EmitterKind:
        kind = self.config.emitter_type
        return kind if kind in ("radiator", "convector", "floor") else "radiator"  # type: ignore[return-value]

    @property
    def ring(self) -> FineRing:
        """The fine ring (5-minute rows of the last 14 days)."""
        return self._ring

    @property
    def _params(self) -> ZoneParams | None:
        """The published parameters (``_published[0]``)."""
        return self._published[0]

    @_params.setter
    def _params(self, value: ZoneParams | None) -> None:
        # tests and parameter-only edits: the profile stays (one assignment)
        self._published = (value, self._published[1], self._house_pub)

    @property
    def _house_pub(self) -> HousePub:
        pub = self._published
        return pub[2] if len(pub) > 2 else (None, {})  # type: ignore[misc]

    @property
    def house(self) -> HouseParams | None:
        """The published companion node of the rest of the house (``None``: none)."""
        return self._house_pub[0]

    @house.setter
    def house(self, value: HouseParams | None) -> None:
        # tests and node-only edits: parameters and profile stay (one assignment)
        self._published = (self._published[0], self._published[1], (value, self._house_pub[1]))

    @property
    def _house_scores(self) -> dict[str, Any]:
        return self._house_pub[1]

    @property
    def _seasonal_c(self) -> float | None:
        return self._published[1][0]

    @property
    def _seasonal_amp(self) -> float:
        return self._published[1][1]

    @property
    def _seasonal_days(self) -> dict[int, float]:
        return self._published[1][2]

    def reset(self) -> None:
        self._ring = FineRing(self.config.step_minutes)
        self.archive = HourlyArchive()
        self._pending: list[tuple[float, Sample]] = []
        self._last_sample_ts: float | None = None
        self._last_indoor_ts: float | None = None
        self._last_outdoor_ts: float | None = None
        self.log = EpisodeLog()
        # the 0.5 model beside this one, fed the same samples: the coasting branch's data
        # (rtm_core.hybrid); data, so not cleared by ``reset_parameters``
        self._legacy_model = new_legacy_model(self.config)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Forget the learnt parameters and evaluation, keep the data and the episode log."""
        # the published parameters and the seasonal outdoor profile ``(T_c, amplitude,
        # day offsets)`` they were fitted with: one tuple, replaced by one assignment, so
        # a reader never pairs new parameters with the old profile
        # and the companion node with its scores, published with them (Task 6.2 review M5)
        self._published: tuple[ZoneParams | None, Season, HousePub] = (
            None,
            (None, 0.0, {}),
            (None, {}),
        )
        self._last_good: ZoneParams | None = None
        self._params_fit_ts: float | None = None
        # the last fit that scored "solar" (full selection): (epoch s, its gain, the
        # window direction it was scored with); persisted, so a restart does not re-run
        # the costly check
        self._solar_check: tuple[float, float | None, str | None] | None = None
        self._history: list[tuple[float, ZoneParams]] = []
        self._last_fit_ts: float | None = None
        self._data_end_at_fit: float | None = None
        self._summary: dict[str, Any] = {}
        self._rolling: dict[str, Any] = empty_rolling()
        self._exposure: tuple[float, int] = (0.0, 0)
        self._heatups = 0
        self._was_ready = False
        self._outdoor_ref: float | None = None
        # the 0.5 coasting branch and the branch chosen per horizon (rtm_core.hybrid)
        self._legacy: LegacyCooling | None = None
        self._legacy_ts: float | None = None
        self._coast_scores: dict[int, tuple[float, float, int]] = {}
        self._coast_choice: dict[int, str] = {}
        # (data end, zone parameters, 0.5 parameters) at each 0.5 refit: the
        # out-of-sample coasting scores of both branches
        self._coast_log: list[tuple[float, ZoneParams | None, LegacyCooling | None]] = []
        self._p80_memo: tuple[tuple[Any, ...], float | None] | None = None
        self._fit_ring: FineRing | None = None
        self._fit_cols: dict[str, np.ndarray] = {}
        # the profile the running fit works with (published with its parameters)
        self._fit_season: tuple[float | None, float, dict[int, float]] | None = None
        self._calibration = Calibration.from_log(self.log, 0.0)

    def set_house_signal(self, q_h: np.ndarray | None) -> None:
        """The house signal ``q_h`` of the companion node (spec §3.1): the lagged mean heat
        signal of the zone's *heated* sibling zones (other zones whose room sensor is
        among this zone's neighbours; unheated siblings, whose signal is always 0, are left
        out of the mean so that ``together`` — the siblings heat with this zone — is
        ``q_h = q``), as ``(n, 2)`` rows ``(UTC epoch s of the hour start, hour mean
        0..1)``: the siblings' *actual* hourly heat, their archive ``q_mean`` as it is
        (Task 6.3 passes it unscaled: the duty ``together`` uses is derived here, see
        :meth:`sibling_duty`; the signal is not persisted, so it is set again after a
        restart; until then ``together`` uses the duty fitted with the node). An
        empty array (0 rows): there is no heated sibling, ``q_h = 0``. ``None`` (the
        default, never set): unknown, the companion node is not fitted (it stays off).
        An hour missing from a non-empty signal is unknown. Used by the next fits; not
        persisted (the caller sets it before each fit). The only coupling between
        zones."""
        if q_h is None:
            self._house_signal = None
            return
        arr = np.asarray(q_h, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("set_house_signal: expected (n, 2) rows of (ts, q_h)")
        self._house_signal = arr[np.argsort(arr[:, 0], kind="stable")].copy()

    # -- data ingestion -------------------------------------------------------------------
    def load_history(self, samples: Iterable[Sample], replace: bool = False) -> None:
        rows = sorted(samples, key=lambda s: s.ts)
        if replace:
            self._ring = FineRing(self.config.step_minutes)
            self._pending = []
            self._last_sample_ts = None
        self._legacy_model.load_history([legacy_sample(s) for s in rows], replace=replace)
        if not rows:
            return
        cfg = self.config
        new = resample(rows, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)
        if len(new):
            # history wins where it has an indoor value (real change times, full inputs)
            self._ring = new if not len(self._ring) else new.merged(self._ring)
        for s in rows:
            self._note(s)
        end = self._ring.end_ts
        latest = ts_of(rows[-1].ts)
        horizon = (end if end is not None else latest) - self._lookback_s
        merged = self._pending + [(ts_of(s.ts), s) for s in rows if ts_of(s.ts) >= horizon]
        merged.sort(key=lambda p: p[0])
        self._pending = [p for p in merged if p[0] >= horizon]
        self._advance()
        self._trim()

    def _note(self, s: Sample) -> None:
        t = ts_of(s.ts)
        if self._last_sample_ts is None or t > self._last_sample_ts:
            self._last_sample_ts = t
        if s.indoor_c is not None and (self._last_indoor_ts is None or t > self._last_indoor_ts):
            self._last_indoor_ts = t
        has_out = s.outdoor_c is not None or s.weather_c is not None
        if has_out and (self._last_outdoor_ts is None or t > self._last_outdoor_ts):
            self._last_outdoor_ts = t

    def add_sample(self, sample: Sample) -> None:
        t = ts_of(sample.ts)
        end = self._ring.end_ts
        if end is not None and t < end - self._lookback_s:
            return  # too old to matter: rows up to ``end`` are final
        if not self._pending or t >= self._pending[-1][0]:
            self._pending.append((t, sample))
        else:
            bisect.insort(self._pending, (t, sample), key=lambda p: p[0])
        self._note(sample)
        self._advance()
        self._legacy_model.add_sample(legacy_sample(sample))

    def _advance(self) -> None:
        """Build ring rows fully covered by the pending samples."""
        if not self._pending:
            return
        step = self._step_s
        latest = self._pending[-1][0]
        ring = self._ring
        if ring.start_ts is None or ((ring.end_ts or 0.0) < latest - self._history_s):
            if ring.start_ts is not None:
                self._roll_up(ring, ring.end_ts or ring.start_ts)  # keep it in the archive
            first = max(self._pending[0][0], latest - self._history_s)
            self._ring = FineRing(self.config.step_minutes, ceil_ts(first, step))
        end = self._ring.end_ts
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
        self._ring.append_rows(chunk)
        horizon = new_end - self._lookback_s
        if self._pending[0][0] < horizon:
            idx = bisect.bisect_left(self._pending, horizon, key=lambda p: p[0])
            del self._pending[:idx]
        if len(self._ring) * step > self._history_s + 86400.0:
            self._trim()

    def _lag(self) -> tuple[float, int] | None:
        p = self._params
        return None if p is None else (p.tau_h_min, p.d_min)

    def _q(self, ring: FineRing, lag: tuple[float, int] | None) -> np.ndarray:
        u = nan_array(ring.effort)
        if lag is None:
            return u
        return lowpass(u, lag[0], int(round(lag[1] / ring.step_minutes)), ring.step_minutes)

    def _roll_up(self, ring: FineRing, upto_ts: float) -> None:
        """Hours of ``ring`` that end by ``upto_ts`` into the archive (q at the lag in use)."""
        if ring.start_ts is None or not len(ring):
            return
        lag = self._lag()
        try:
            # the solar proxy is derived when read (from the stored cloud coverage)
            rows = rollup(ring, self._q(ring, lag), None, upto_ts, nan_array(ring.effort), lag)
        except ValueError:  # ring start off the step grid (old stores): nothing to keep
            return
        self.archive.extend(rows)
        self.archive.trim(self.config.archive_days)

    def roll_up(self) -> int:
        """Every complete UTC hour of the ring into the archive (the hourly timer of the
        integration). Idempotent per hour: an hour rolled up again replaces its row
        (:class:`HourlyArchive`), so a restart or a repeated call never duplicates an
        hour; the incomplete current hour waits until it ends. Returns the number of
        new archive hours."""
        ring = self._ring
        if ring.start_ts is None or ring.end_ts is None or not len(ring):
            return 0
        n0 = len(self.archive)
        self._roll_up(ring, math.floor(ring.end_ts / 3600.0) * 3600.0)
        return len(self.archive) - n0

    def import_backfill(self, rows: Iterable[HourRow]) -> int:
        """Hours rebuilt from the long-term statistics (``F_BACKFILL``) into the archive
        (:meth:`HourlyArchive.merge_backfill`: never over an observed or migrated hour,
        whose missing outdoor / neighbour values they fill). Idempotent per hour; returns
        the number of new archive hours. Hours inside the ring are never fitted from the
        archive (:meth:`_archive_cols`), and the roll-up replaces them."""
        added = self.archive.merge_backfill(rows)
        self.archive.trim(self.config.archive_days)
        return added

    def _flag_windows(self, ring: FineRing) -> RingPrep | None:
        """Mark the open windows in the window column of ``ring``, the fit's snapshot
        (:func:`rtm_core.features.window_mask` with the published parameters: the
        sensor flags OR-ed with the unflagged openings); flags are only ever added, and
        the windows that contain a marked row are not fitted. The live ring, the store
        and the archive keep the sensor flags only: the detector depends on the
        parameters of each fit (before the first, :meth:`_provisional_params`).
        Returns the ring's :func:`prepare_ring` with the marks (the fit's windows reuse
        it; its throttle mask saw the sensor flags only)."""
        if not len(ring):
            return None
        prep = prepare_ring(ring)
        p, mask_prep = self._params, prep
        if p is None:
            p = self._provisional_params(ring, prep)  # None: the detector's floor only
            # its lag is a guess: the loss alone sets the threshold, not the heat
            mask_prep = prep._replace(throttled=np.ones(len(ring), dtype=bool))
        nb = nan_array(ring.neighbor) if p is not None and "neighbor" in p.terms else None
        sun = self._sun(ring) if p is not None and "solar" in p.terms else None
        out = self._out(ring) if p is not None else None
        mask = window_mask(
            ring, p, ring.window, out=out, nb=nb, sun=sun, prep=mask_prep, fast_air=self._fast_air
        )
        ring.window = mask.tolist()
        return prep._replace(window=mask)

    def _trim(self) -> None:
        if self._last_sample_ts is None or self._ring.start_ts is None:
            return
        cutoff = self._last_sample_ts - self._history_s
        if self._ring.start_ts < cutoff:
            hour = math.floor(cutoff / 3600.0) * 3600.0
            self._roll_up(self._ring, hour)
            self._ring.trim_before(hour)

    # -- input changes --------------------------------------------------------------------
    def fill_neighbor(
        self, points: Sequence[tuple[float, float]], before_ts: float, max_gap_s: float = 7200.0
    ) -> int:
        """Fill missing neighbour values of ring rows (and archive hours, at mid-hour)
        before ``before_ts`` from coarse points linearly interpolated when at most
        ``max_gap_s`` apart. Returns the rows filled."""
        pts = sorted(points)
        if len(pts) < 2:
            return 0
        times = [p[0] for p in pts]

        def at(ts: float) -> float | None:
            i = bisect.bisect_right(times, ts)
            if i == 0 or i == len(pts):
                return None
            (t0, v0), (t1, v1) = pts[i - 1], pts[i]
            if t1 - t0 > max_gap_s or t1 <= t0:
                return None
            return v0 + (v1 - v0) * (ts - t0) / (t1 - t0)

        ring = self._ring
        filled = 0
        if ring.start_ts is not None:
            for k in range(len(ring)):
                ts = ring.ts(k)
                if ts >= before_ts:
                    break
                if ring.neighbor[k] is None and (v := at(ts)) is not None:
                    ring.neighbor[k] = v
                    filled += 1
        new = [
            r._replace(nb_mean=v)
            for r in self.archive.rows()
            if r.ts < before_ts and r.nb_mean is None and (v := at(r.ts + 1800.0)) is not None
        ]
        self.archive.extend(new)  # same ts and valid_min: each replaces its row
        return filled + len(new)

    # -- fitting --------------------------------------------------------------------------
    def fit_due(self, now: datetime) -> bool:
        if self._last_sample_ts is None or self._ring.end_ts is None:
            return False
        if self._last_fit_ts is None:
            return self._ring.valid_indoor_count() * self.config.step_minutes / 60.0 >= (
                MIN_FIT_HOURS
            )
        if ts_of(now) - self._last_fit_ts < REFIT_SECONDS:
            return False
        return self._data_end_at_fit is None or self._ring.end_ts > self._data_end_at_fit

    def _archive_cols(self, before_ts: float | None) -> dict[str, np.ndarray]:
        """Archive columns of the hours that ended by ``before_ts`` (the ring start: the
        ring covers the rest; an hour is never fitted twice), with ``out``: the outdoor
        the model reads by the outdoor mode (:meth:`_archive_out`), and ``sun``: the
        solar proxy (:meth:`_archive_sun`, with a site; derived, never stored)."""
        cols = self.archive.columns()
        if len(cols["ts"]):
            cols = {**cols, "out": self._archive_out(cols)}
            if (sun := self._archive_sun(cols)) is not None:
                cols["sun"] = sun
        if before_ts is None or not len(cols["ts"]):
            return cols
        keep = cols["ts"] + 3600 <= before_ts
        return {k: np.asarray(v)[keep] for k, v in cols.items()}

    def _fit_archive_cols(self, before_ts: float) -> dict[str, np.ndarray]:
        """:meth:`_archive_cols` for a fit: a copy with the hours of suspected window
        openings flagged (:func:`rtm_core.features.archive_window_mask`); the archive
        itself keeps the sensor flags only."""
        cols = self._archive_cols(before_ts)
        if not len(cols["ts"]):
            return cols
        flags = np.asarray(cols["flags"], dtype=np.int64).copy()
        flags[archive_window_mask(cols)] |= F_WINDOW
        return {**cols, "flags": flags}

    @property
    def seasonal_outdoor_c(self) -> float | None:
        """The constant outdoor temperature of a zone with neither an outdoor sensor nor a
        weather entity (``None`` when outdoor data exists)."""
        return self._seasonal_c

    @property
    def seasonal_outdoor_amp(self) -> float:
        """Daily amplitude (K) of the seasonal outdoor profile."""
        return self._seasonal_amp

    def _seasonal_at(
        self,
        ts: np.ndarray | float,
        tc: float | None = None,
        amp: float | None = None,
        days: dict[int, float] | None = None,
    ):
        """The seasonal outdoor profile at epoch seconds ``ts`` (default: the published
        one)."""
        tc = self._seasonal_c if tc is None else tc
        amp = self._seasonal_amp if amp is None else amp
        days = self._seasonal_days if days is None else days
        assert tc is not None
        t = np.asarray(ts, dtype=float)
        h = (t / 3600.0) % 24.0
        v = tc + amp * np.sin(2.0 * np.pi * (h - DIURNAL_PEAK_UTC_H + 6.0) / 24.0)
        if days:
            keys = np.array(sorted(days), dtype=float)
            vals = np.array([days[int(k)] for k in keys], dtype=float)
            i = np.searchsorted(keys, np.floor(t / 86400.0), "right") - 1
            v = v + vals[np.clip(i, 0, len(keys) - 1)]
        return v

    def _ring_ts(self, ring: FineRing) -> np.ndarray:
        return float(ring.start_ts or 0.0) + ring.step_s * np.arange(len(ring), dtype=float)

    def _elevations(self, ts: np.ndarray, slot: str) -> np.ndarray | None:
        """The sun's elevation at the sorted epoch seconds ``ts`` (degrees; ``None``
        without a site). Kept per ``slot`` (``ring``, ``archive``, ``context``): only the
        timestamps the slot did not have yet are computed (an hourly refit adds one
        archive hour and twelve ring rows)."""
        if self._site is None:
            return None
        ts = np.asarray(ts, dtype=float)
        old = self._elev_memo.get(slot)
        if old is not None and len(old[0]):
            i = np.clip(np.searchsorted(old[0], ts), 0, len(old[0]) - 1)
            hit = old[0][i] == ts
            if hit.all():
                elev = old[1][i]
            else:
                elev = np.empty(len(ts))
                elev[hit] = old[1][i[hit]]
                elev[~hit] = elevations_deg(ts[~hit], *self._site)
        else:
            elev = elevations_deg(ts, *self._site)
        self._elev_memo[slot] = (ts, elev)
        return elev

    def _azimuths(self, ts: np.ndarray, slot: str) -> np.ndarray | None:
        """The sun's azimuth at the sorted epoch seconds ``ts``, memoised per ``slot``
        like :meth:`_elevations` (only with a site)."""
        if self._site is None:
            return None
        ts = np.asarray(ts, dtype=float)
        old = self._az_memo.get(slot)
        if old is not None and len(old[0]):
            i = np.clip(np.searchsorted(old[0], ts), 0, len(old[0]) - 1)
            hit = old[0][i] == ts
            az = np.empty(len(ts))
            az[hit] = old[1][i[hit]]
            if not hit.all():
                az[~hit] = positions_deg(ts[~hit], *self._site)[1]
        else:
            az = positions_deg(ts, *self._site)[1]
        self._az_memo[slot] = (ts, az)
        return az

    @property
    def window_direction(self) -> str | None:
        """The zone's main window direction (one of :data:`rtm_core.solar.DIRECTIONS`),
        ``None`` when not set (or not one of them)."""
        d = self.config.window_direction
        return d if d in DIRECTIONS else None

    def _solar(self, ts: np.ndarray, cloud: np.ndarray, slot: str) -> np.ndarray | None:
        """The solar proxy ``I_sun`` (:func:`rtm_core.solar.solar_index`) at the epoch
        seconds ``ts`` with the cloud coverage ``cloud`` (%, NaN = unknown → clear
        sky); ``None`` without a site."""
        elev = self._elevations(ts, slot)
        if elev is None:
            return None
        direction = self.window_direction
        az = self._azimuths(ts, slot) if direction is not None else None
        return solar_index(elev, cloud, az, direction)

    def _sun(self, ring: FineRing) -> np.ndarray | None:
        """Per-row solar proxy of ``ring`` at mid-row (spec §3.5): clear-sky irradiance ×
        the cloud factor of the ring's cloud column × the facade projection; ``None``
        without a site. Derived when read, never stored: a new window direction or site
        applies to all the data. Memoised for the fit's snapshot; a head of it (rolling
        origin) is a slice of it."""
        if self._site is None or ring.start_ts is None or not len(ring):
            return None
        fit = self._fit_ring
        if ring is fit and "sun" in self._fit_cols:
            return self._fit_cols["sun"]
        if (
            fit is not None
            and ring is not fit
            and ring.start_ts == fit.start_ts
            and len(ring) <= len(fit)
            and ring.step_s == fit.step_s
        ):
            full = self._sun(fit)
            return None if full is None else full[: len(ring)]
        ts = self._ring_ts(ring) + 0.5 * ring.step_s
        # another ring (diagnostics, a held-out ring) has its own slot: the fit ring's
        # positions stay memoised for the next refit
        sun = self._solar(ts, nan_array(ring.cloud_col()), "sun" if ring is fit else "sun_other")
        if ring is fit and sun is not None:
            self._fit_cols["sun"] = sun
        return sun

    def _archive_sun(self, cols: dict[str, np.ndarray]) -> np.ndarray | None:
        """The solar proxy per archive hour (the sun at mid-hour, the hour's mean cloud
        coverage); memoised per archive state, site and window direction."""
        if self._site is None:
            return None
        memo = self._arch_sun_memo
        key = (self._site, self.window_direction)
        if memo is not None and memo[0] == key and memo[1] is cols["ts"]:
            return memo[2]
        ts = np.asarray(cols["ts"], dtype=float) + 1800.0
        sun = self._solar(ts, np.asarray(cols["cloud"], dtype=float), "archive")
        assert sun is not None
        self._arch_sun_memo = (key, cols["ts"], sun)
        return sun

    def _effective(
        self, ts: np.ndarray, sensor: np.ndarray, weather: np.ndarray, elev
    ) -> np.ndarray:
        lon = self._site[1] if self._site is not None else 0.0
        return effective_series(self.config.outdoor_mode, ts, sensor, weather, elev, lon)

    def measured_outdoor(self, ring: FineRing) -> np.ndarray:
        """The outdoor per row of ``ring`` (this model's or any ring of the same zone) as
        the model reads it: by the outdoor mode, from the raw sensor and weather columns
        (NaN where neither has a value)."""
        return self._measured_out(ring)

    def _measured_out(self, ring: FineRing) -> np.ndarray:
        """The outdoor per ring row by the outdoor mode, from the raw sensor and weather
        columns (:func:`rtm_core.outdoor.effective_series`); NaN where neither has a
        value."""
        fit_ring = ring is self._fit_ring
        if fit_ring and "measured_out" in self._fit_cols:
            return self._fit_cols["measured_out"]
        out = nan_array(ring.outdoor)
        wx = nan_array(ring.weather)
        if self.config.outdoor_mode != "auto" or self._site is None or not len(ring):
            return self._effective(np.zeros(0), out, wx, None)
        fit = self._fit_ring
        if (
            fit is not None
            and not fit_ring
            and ring.start_ts == fit.start_ts
            and len(ring) <= len(fit)
            and ring.step_s == fit.step_s
        ):
            # a head of the fit's ring (rolling origin): the outdoor is an input known
            # in advance, read with the whole ring
            return self._measured_out(fit)[: len(ring)]
        ts = self._ring_ts(ring)
        elev = self._elevations(ts, "ring")
        assert elev is not None
        # the archive hours of the 14 days before the ring: the trailing offset and
        # exposure windows of the ring's first days
        cols = self.archive.columns()
        a_ts = np.asarray(cols["ts"], dtype=float)
        start = float(ring.start_ts or 0.0)
        sel = (a_ts + 3600.0 <= start) & (a_ts >= start - CONTEXT_DAYS * 86400.0)
        if not sel.any():
            eff = self._effective(ts, out, wx, elev)
        else:
            c_ts = a_ts[sel] + 1800.0
            c_el = self._elevations(c_ts, "context")
            assert c_el is not None
            eff = self._effective(
                np.concatenate((c_ts, ts)),
                np.concatenate((np.asarray(cols["out_sensor"], dtype=float)[sel], out)),
                np.concatenate((np.asarray(cols["out_weather"], dtype=float)[sel], wx)),
                np.concatenate((c_el, elev)),
            )[int(sel.sum()) :]
        if fit_ring:
            self._fit_cols["measured_out"] = eff
        return eff

    def _archive_out(self, cols: dict[str, np.ndarray]) -> np.ndarray:
        """The outdoor per archive hour by the outdoor mode (the sun at mid-hour);
        memoised per archive state (the column cache is rebuilt on every change)."""
        memo = self._arch_out_memo
        key = (self.config.outdoor_mode, self._site)
        # the memo holds the ts array it was computed for (no id reuse)
        if memo is not None and memo[0] == key and memo[1] is cols["ts"]:
            return memo[2]
        o_s = np.asarray(cols["out_sensor"], dtype=float)
        o_w = np.asarray(cols["out_weather"], dtype=float)
        ts = np.asarray(cols["ts"], dtype=float) + 1800.0
        elev = self._elevations(ts, "archive") if self.config.outdoor_mode == "auto" else None
        out = self._effective(ts, o_s, o_w, elev)
        self._arch_out_memo = (key, cols["ts"], out)
        return out

    def _season(self, ring: FineRing | None) -> tuple[float | None, float, dict[int, float]]:
        """``(T_c, amplitude, day levels)`` for ``ring``: the running fit's own profile
        for its snapshot, else the published one (``T_c`` None = measured outdoor)."""
        if ring is not None and ring is self._fit_ring and self._fit_season is not None:
            return self._fit_season
        return self._seasonal_c, self._seasonal_amp, self._seasonal_days

    def _out(self, ring: FineRing) -> np.ndarray:
        """Outdoor per ring row: the sensor, else the weather; a ring without either in
        seasonal-constant mode gets the profile (:meth:`_season`)."""
        out = self._measured_out(ring)
        tc, amp, days = self._season(ring)
        if tc is not None and not np.isfinite(out).any():
            return np.asarray(self._seasonal_at(self._ring_ts(ring), tc, amp, days), dtype=float)
        return out

    def _col(self, ring: FineRing, name: str) -> np.ndarray:
        """``indoor`` / ``effort`` / ``out`` of ``ring`` as a float array. Memoised for
        the fit's snapshot (:attr:`_fit_ring`, unchanged while the fit runs): rolling
        origin and the episode log read them per origin. Never memoised for the live
        ring, which changes."""
        if ring is not self._fit_ring:
            return self._out(ring) if name == "out" else nan_array(getattr(ring, name))
        if name not in self._fit_cols:
            self._fit_cols[name] = (
                self._out(ring) if name == "out" else nan_array(getattr(ring, name))
            )
        return self._fit_cols[name]

    def _seasonal_cols(
        self, cols: dict[str, np.ndarray], season: tuple[float | None, float, dict[int, float]]
    ) -> dict[str, np.ndarray]:
        """Archive columns with the seasonal profile ``season`` as the outdoor sensor
        (mid-hour)."""
        tc, amp, days = season
        if tc is None or not len(cols.get("ts", ())):
            return cols
        ts = np.asarray(cols["ts"], dtype=float) + 1800.0
        prof = np.asarray(self._seasonal_at(ts, tc, amp, days), dtype=float)
        return {**cols, "out_sensor": prof, "out": prof}

    def _learn_seasonal(
        self, ring: FineRing, quantum: float, now_ts: float
    ) -> tuple[float, float, dict[int, float]]:
        """The seasonal outdoor profile ``(T_c, amplitude, day levels)`` of a zone without
        outdoor data.

        With an outdoor profile known up to its level ``T_c`` the balance holds
        ``b·T_c + c``: only the sum is identified. ``T_c`` is chosen so that ``c ≈ 0`` (it
        then carries the internal gains too, as v0.5's ``use_outdoor=False`` fit did) and
        ``c`` never hits its ±0.5 K/h clip: refits moving ``T_c`` by ``c / b``. The daily
        amplitude is the one of :data:`DIURNAL_AMPS_K` with the lowest error of the ring
        windows (:func:`rtm_core.emitter.window_sse`). Then a level per UTC day (weather
        fronts): the windows' weighted mean residual of the day / ``b``, refitted
        :data:`DAY_LEVEL_ITERATIONS` times. Without the daily cycle and the day levels the
        unmeasured outdoor biases ``b`` (0.235 vs 0.12 on the synthetic room, seed 1).
        All at the emitter grid's middle lag, from a mid-latitude seasonal curve: a
        function of the data and the date only. With the incumbent lag and the previous
        ``T_c`` as the start, a refit on the same data landed elsewhere on the poorly
        identified ``b``/``T_c`` ridge (no_outdoor_room: b 0.148 → 0.082, T_c 10.9 →
        4.1), which the post-selection shift then carried."""
        doy = (now_ts / 86400.0) % 365.25
        tc0 = SEASONAL_MEAN_C - SEASONAL_AMP_K * math.cos(
            2.0 * math.pi * (doy - SEASONAL_COLDEST_DOY) / 365.25
        )
        cands = lag_candidates(self.emitter)
        tau, d = cands[len(cands) // 2]
        q = self._q(ring, (tau, d))
        prep = prepare_ring(ring)
        ts = self._ring_ts(ring)
        best: tuple[float, float, float] | None = None  # (rmse, tc, amp)
        flat: dict[int, float] = {}
        for amp in DIURNAL_AMPS_K:
            tc = tc0
            p = None
            for _ in range(SEASONAL_ITERATIONS):
                out = np.asarray(self._seasonal_at(ts, tc, amp, flat), dtype=float)
                w = windows_from_ring(ring, q, out, None, None, prep=prep)
                p = fit_zone(w, (), quantum=quantum, tau_h_min=tau, d_min=d)
                if p.b_o <= 0 or p.reason in ("too_few_windows", "no_heating_contrast"):
                    p = None
                    break
                tc += p.c / p.b_o
                if abs(p.c) < SEASONAL_C_TOL:
                    break
            if p is None:
                continue
            out = np.asarray(self._seasonal_at(ts, tc, amp, flat), dtype=float)
            w = windows_from_ring(ring, q, out, None, None, prep=prep)
            sse, n = window_sse(p._replace(c=0.0), w)
            if n > 0 and (best is None or math.sqrt(sse / n) < best[0]):
                best = (math.sqrt(sse / n), tc, amp)
        if best is None:
            return float(tc0), 0.0, {}
        _, tc, amp = best
        if not DAY_LEVEL_ITERATIONS:
            return float(tc), float(amp), {}
        # a level per day: the windows' mean residual of the day / b (a level δ lowers
        # ∫(T − T_out) by δ·hours, i.e. raises the predicted change by b·δ·hours)
        days: dict[int, float] = {}
        for _ in range(DAY_LEVEL_ITERATIONS):
            out = np.asarray(self._seasonal_at(ts, tc, amp, days), dtype=float)
            w = windows_from_ring(ring, q, out, None, None, prep=prep)
            p = fit_zone(w, (), quantum=quantum, tau_h_min=tau, d_min=d)
            if p.b_o <= 0 or not len(w.y):
                break
            e, wt = window_residuals(p, w)
            hrs = np.asarray(w.hours, dtype=float)
            ok = wt > 0
            day = np.floor(np.asarray(w.ts, dtype=float) / 86400.0).astype(int)
            new = dict(days)
            for dd in np.unique(day[ok]):
                sel = ok & (day == dd)
                den = p.b_o * float((wt[sel] * hrs[sel] ** 2).sum())
                if den > 0:
                    num = float((wt[sel] * e[sel] * hrs[sel]).sum())
                    new[int(dd)] = days.get(int(dd), 0.0) + num / den
            mean = sum(new.values()) / len(new) if new else 0.0
            tc += mean + p.c / p.b_o
            days = {k: v - mean for k, v in new.items()}
        return float(tc), float(amp), days

    def _pipeline(
        self,
        ring: FineRing,
        cols: dict[str, np.ndarray],
        quantum: float,
        prep: RingPrep | None = None,
    ):
        """Window builders of ``ring`` + archive ``cols`` per lag (memoised); ``prep``:
        the ring's :func:`prepare_ring` when the caller has it."""
        out = self._col(ring, "out")
        nb_a = nan_array(ring.neighbor)
        nb = nb_a if np.isfinite(nb_a).any() else None
        sun = self._sun(ring)
        if prep is None:
            prep = prepare_ring(ring)
        u = self._col(ring, "effort")
        step = ring.step_minutes
        has_archive = len(cols.get("ts", ())) > 0
        memo_q: dict[tuple[float, int], np.ndarray] = {}
        memo_a: dict[tuple[float, int], Windows] = {}
        memo_w: dict[tuple[float, int], Windows] = {}

        def q(tau: float, d: int) -> np.ndarray:
            if (tau, d) not in memo_q:
                memo_q[tau, d] = lowpass(u, tau, int(round(d / step)), step)
            return memo_q[tau, d]

        def arch(tau: float, d: int) -> Windows:
            if (tau, d) not in memo_a:
                memo_a[tau, d] = windows_from_archive(cols, tau_h_min=tau, d_min=d)
            return memo_a[tau, d]

        def windows(tau: float, d: int) -> Windows:
            if (tau, d) not in memo_w:
                ring_w = windows_from_ring(ring, q(tau, d), out, nb, sun, prep=prep)
                memo_w[tau, d] = concat_windows(arch(tau, d), ring_w) if has_archive else ring_w
            return memo_w[tau, d]

        def fit(tau: float, d: int, terms: tuple[str, ...] = ()) -> ZoneParams:
            return fit_zone(windows(tau, d), terms, quantum=quantum, tau_h_min=tau, d_min=d)

        return out, nb, sun, prep, q, (arch if has_archive else None), windows, fit

    def _better_by(
        self,
        ring: FineRing,
        out: np.ndarray,
        nb: np.ndarray | None,
        prep,
        new: ZoneParams,
        out_old: np.ndarray | None = None,
        sun: np.ndarray | None = None,
    ) -> float:
        """Relative 3-h open-loop improvement of ``new`` over the published set on the
        ring (the newest data, partly unseen by the published set). ``out_old``: the
        outdoor the published set goes with (its seasonal profile), default ``out``."""
        old = self._params
        if old is None:
            return 1.0
        q_new, q_old = self._q(ring, (new.tau_h_min, new.d_min)), self._q(ring, self._lag())
        if "solar" not in new.terms and "solar" not in old.terms:
            sun = None  # (unused: the scores without the term do not read it)
        data = open_loop_data(ring, out=out, nb=nb, sun=sun, prep=prep, qs=(q_new, q_old))
        data_old = data
        if out_old is not None and out_old is not out:
            data_old = open_loop_data(
                ring, out=out_old, nb=nb, sun=sun, prep=prep, qs=(q_new, q_old)
            )
        s_new, n_new = open_loop_sse(new, q_new, data)
        s_old, n_old = open_loop_sse(old, q_old, data_old)
        if not n_new or not n_old or s_old <= 0:
            return 0.0
        return 1.0 - math.sqrt(s_new / n_new) / math.sqrt(s_old / n_old)

    @staticmethod
    def _wins_held_out(
        ring: FineRing,
        windows: Callable[[float, int], Windows],
        q: Callable[[float, int], np.ndarray],
        quantum: float,
        out: np.ndarray,
        nb: np.ndarray | None,
        sun: np.ndarray,
        prep: RingPrep,
        base: tuple[tuple[float, int], ZoneParams],
        alt: tuple[tuple[float, int], ZoneParams],
    ) -> bool:
        """``alt`` (lag, selected set) beats ``base`` on held-out data: its blocked-CV
        3-h open-loop RMSE (:func:`rtm_core.estimate.open_loop_cv`) is ``LAG_WIN_REL``
        lower on the ring starts both lags score, both fitted on the windows usable by
        the union of their terms."""
        (lag0, p0), (lag1, p1) = base, alt
        q0, q1 = q(*lag0), q(*lag1)
        cands = tuple(t for t in TERMS if t in p0.terms or t in p1.terms)
        need = tuple(t for t in cands if t in ("neighbor", "solar"))
        data = open_loop_data(ring, out=out, nb=nb, sun=sun, prep=prep, qs=(q0, q1), require=need)
        s0 = open_loop_cv(
            windows(*lag0), p0.terms, quantum=quantum, data=data, q=q0, candidates=cands
        )
        s1 = open_loop_cv(
            windows(*lag1), p1.terms, quantum=quantum, data=data, q=q1, candidates=cands
        )
        return math.isfinite(s1) and (not math.isfinite(s0) or s1 <= (1.0 - LAG_WIN_REL) * s0)

    @property
    def _solar_key(self) -> str | None:
        """What a solar check depends on besides the site: the window direction."""
        return self.window_direction

    def _solar_fresh(self, now_ts: float) -> bool:
        """A solar check under a day old for this window direction (the site is not
        persisted: a restored check is taken as made for the site set after the restore;
        a later site change drops it)."""
        c = self._solar_check
        return (
            c is not None
            and self._site is not None
            and c[2] == self._solar_key
            and 0.0 <= now_ts - c[0] < SOLAR_RECHECK_S
        )

    def _selection_summary(self, p: ZoneParams, skip: Sequence[str]) -> dict[str, Any]:
        """Each tried term's relative gain (``None``: not usable); a ``"solar"`` not scored
        between its daily checks shows the gain of the last check."""
        sel = {t: (None if not math.isfinite(g) else round(g, 4)) for t, g in p.selection}
        if "solar" in skip and "solar" not in sel and self._solar_check is not None:
            g = self._solar_check[1]
            sel["solar"] = None if g is None or not math.isfinite(g) else round(g, 4)
        return {t: sel[t] for t in TERMS if t in sel}

    def allow_free_step(self) -> None:
        """Let the next fit replace the parameters without the 20 %/day limit (the input
        signal changed meaning, e.g. a re-merge through a new heat-signal adapter). The
        data, the episode log and the maturity counters stay."""
        self._free_step = True

    def fit(self, now: datetime, *, keep_house: bool = True) -> dict[str, Any]:
        """Refit (CPU-bound). ``keep_house``: with the house signal unset (a restart, the
        siblings not loaded yet) the published companion node and its duty stay as they
        are, while the zone parameters refit (within ``limit_step``); False drops it, as
        an unset signal means "unknown" (review 6.3 I1)."""
        try:
            return self._fit(now, keep_house)
        finally:
            self._fit_ring, self._fit_cols, self._fit_season = None, {}, None

    def _fit(self, now: datetime, keep_house: bool = True) -> dict[str, Any]:
        t_start = time.perf_counter()
        # consumed by this fit whatever it does (an early return included)
        free, self._free_step = getattr(self, "_free_step", False), False
        now_ts = ts_of(now)
        self._last_fit_ts = now_ts
        ring = self._ring.snapshot()  # samples keep arriving while the executor runs
        self._fit_ring, self._fit_cols = ring, {}
        # the fit's own copy: never the live ring or the archive
        prep0 = self._flag_windows(ring)
        self._data_end_at_fit = ring.end_ts
        if ring.start_ts is None or not len(ring):
            self._summary = {"status": "insufficient_data", "rows": 0}
            return dict(self._summary)
        cols = self._fit_archive_cols(ring.start_ts)
        quantum = estimate_quantum(ring)
        no_outdoor = not np.isfinite(self._measured_out(ring)).any() and not any(
            np.isfinite(np.asarray(cols.get(k, ()), dtype=float)).any()
            for k in ("out_sensor", "out_weather")
        )
        # the profile stays local to the fit until it is published with the parameters:
        # a preheat in between never pairs a new T_c with the old parameters
        old_season = self._season(None)
        if no_outdoor:
            self._fit_season = self._learn_seasonal(ring, quantum, now_ts)
            cols = self._seasonal_cols(cols, self._fit_season)
        else:
            self._fit_season = (None, 0.0, {})
        self._fit_cols.pop("out", None)
        self._log_heatups(ring)
        out, nb, sun, prep, q, arch, windows, fit_at = self._pipeline(ring, cols, quantum, prep0)
        old = self._params
        # "solar" is decided once a day (fit budget): between two checks a rejected term
        # is not tried and a selected one is kept without re-scoring the set without it
        solar_fresh = sun is not None and self._solar_fresh(now_ts)
        solar_kept = solar_fresh and old is not None and "solar" in old.terms

        def lag_search(with_solar: bool) -> tuple[float, int] | None:
            """The lag search with the base terms, or with ``solar`` (fitted and scored
            with the sun: under a strong sun the base terms can pick a wrong lag, Phase 7
            review I1)."""
            return search_lag(
                ring,
                (lambda tau, d: fit_at(tau, d, ("solar",))) if with_solar else fit_at,
                self.emitter,
                out=out,
                nb=nb,
                sun=sun if with_solar else None,
                prep=prep,
                incumbent=self._lag(),
                archive=arch,
            )

        lag = lag_search(solar_kept)
        if lag is None:
            self._hybrid_refresh(ring, None, now_ts)
            self._summary = {
                "status": "insufficient_data",
                "rows": ring.valid_indoor_count(),
                "archive_rows": len(cols["ts"]) if "ts" in cols else 0,
                "fit_seconds": round(time.perf_counter() - t_start, 3),
            }
            return dict(self._summary)
        tau, d = lag
        skip: tuple[str, ...] = ()
        fixed: tuple[str, ...] = ()
        if solar_fresh:
            if solar_kept:
                fixed = ("solar",)
            else:
                skip = ("solar",)

        def select_at(tau: float, d: int) -> ZoneParams:
            return select_model(
                windows(tau, d),
                ring,
                q(tau, d),
                quantum=quantum,
                tau_h_min=tau,
                d_min=d,
                out=out,
                nb=nb,
                sun=sun,
                prep=prep,
                old=self._last_good,
                incumbent_terms=None if old is None else old.terms,
                skip_terms=skip,
                fixed_terms=fixed,
            )

        new = select_at(tau, d)
        if sun is not None and not solar_fresh:
            # the daily solar check: the lag searched again with the term; that lag and
            # its selection win only on held-out data (blocked-CV 3-h open-loop error on
            # the starts both lags score, ``LAG_WIN_REL`` better) and with solar selected
            lag_s = lag_search(True)
            if lag_s is not None and lag_s != (tau, d):
                alt = select_at(*lag_s)
                if "solar" in alt.terms and self._wins_held_out(
                    ring, windows, q, quantum, out, nb, sun, prep, ((tau, d), new), (lag_s, alt)
                ):
                    (tau, d), new = lag_s, alt
        if sun is not None and "solar" in dict(new.selection):
            # scored this time (a full check, or a fixed solar that no longer held)
            self._solar_check = (now_ts, dict(new.selection)["solar"], self._solar_key)
        tc, amp, sdays = self._fit_season
        if tc is not None and new.b_o > 0 and abs(new.c) < C_MAX - 1e-9:
            # the profile's level only trades with c (b·ΔT_c): the same model with c = 0;
            # c at its clip is not a pure level offset, so it is left alone
            self._fit_season = (tc + new.c / new.b_o, amp, sdays)
            new = new._replace(c=0.0)
            self._fit_cols.pop("out", None)
            out = self._col(ring, "out")
            cols = self._seasonal_cols(cols, self._fit_season)
        # the parameters in use are scored with the profile they were fitted with
        out_old = out
        if (
            old_season != self._fit_season
            and old_season[0] is not None
            and not np.isfinite(self._measured_out(ring)).any()
        ):
            out_old = np.asarray(self._seasonal_at(self._ring_ts(ring), *old_season), dtype=float)
        better_by = self._better_by(ring, out, nb, prep, new, out_old, sun)
        days = 0.0 if self._params_fit_ts is None else (now_ts - self._params_fit_ts) / 86400.0
        if self._was_ready and not free:  # the 20 %/day rule applies once the zone is ready
            new = limit_step(new, old, days, better_by)
        if keep_house and self._house_signal is None and self.house is not None:
            # no signal yet (a restart): keep the node fitted with one, and its duty,
            # under the same guards as a fit (review M4) and for at most
            # HOUSE_KEEP_MAX_S (N1: then dropped, frozen neighbours)
            house, house_scores = self._kept_house(new, nb, now_ts)
        else:
            house, house_scores = self._fit_house(ring, cols, new, nb, prep)
        self._published = (new, self._fit_season, (house, house_scores))
        self._params_fit_ts = now_ts
        if new.reliable:
            self._last_good = new
            self._history.append((float(ring.end_ts or now_ts), new))
            self._history = self._history[-PARAM_HISTORY:]
        self._outdoor_ref = self._recent_mean(self._out(ring))
        # held-out evaluation, calibration, maturity
        self._rolling = (
            rolling_origin(cols, ring, self._rolling_fit(new, quantum), self._rolling_sim)
            if new.reliable
            else empty_rolling()
        )
        self._calibration = Calibration.from_log(self.log, now_ts)
        self._exposure = cooling_exposure(ring)
        self._heatups = max(len(detect_heatups(ring)), len(self.log))
        status = self._status(now)
        # the 20 %/day rule needs the readiness evidence; a zone on the seasonal profile
        # (status no_outdoor, which comes first) has it when it would be ready otherwise
        self._was_ready = status == Status.READY or (
            status == Status.NO_OUTDOOR
            and self._seasonal_c is not None
            and self._status(now, outdoor_known=True) == Status.READY
        )
        mat, limiting = self._maturity()
        self._hybrid_refresh(ring, new, now_ts)
        self._summary = {
            "status": "ok",
            "model": MODEL_NAME,
            "emitter": self.emitter,
            "lag": {"tau_h_min": tau, "d_min": d},
            "terms": list(new.terms),
            "dropped_inputs": list(new.dropped_inputs),
            "selection": self._selection_summary(new, (*skip, *fixed)),
            "params": {
                k: round(float(getattr(new, k)), 5) for k in ("a", "b_o", "k_n", "c", "s", "a1")
            },
            "reliable": new.reliable,
            "reason": new.reason,
            "status_reasons": list(status_reasons(new)),
            "neighbor_ring_short": new.neighbor_ring_short,
            "n_windows": new.n_windows,
            "quantum_k": quantum,
            "better_by": round(better_by, 4),
            "measured_dead_time_min": measured_dead_time(ring),
            "outdoor_mode": "seasonal_constant" if self._seasonal_c is not None else "measured",
            "seasonal_outdoor_c": (
                None if self._seasonal_c is None else round(self._seasonal_c, 3)
            ),
            "seasonal_outdoor_amp_k": self._seasonal_amp,
            "rolling": {
                k: (round(v, 4) if isinstance(v, float) else v) for k, v in self._rolling.items()
            },
            "calibration": self._calibration_dict(),
            "episodes": len(self.log),
            "maturity": round(mat, 3),
            "maturity_limit": limiting,
            "model_status": str(status),
            "ring_rows": len(ring),
            "archive_rows": len(cols["ts"]) if "ts" in cols else 0,
            "house": self._house_summary(),
            "coasting": self._hybrid_summary(),
            "fit_seconds": round(time.perf_counter() - t_start, 3),
        }
        return dict(self._summary)

    # -- coasting branches ----------------------------------------------------------------
    def _hybrid_refresh(self, ring: FineRing, p: ZoneParams | None, now_ts: float) -> None:
        """At most every ``LEGACY_REFIT_S``: refit the 0.5 coasting branch, log both
        branches' parameters and choose, per horizon, the branch with the lower
        out-of-sample coasting error on the ring (:mod:`rtm_core.hybrid`)."""
        if self._legacy_ts is None or now_ts - self._legacy_ts >= LEGACY_REFIT_S:
            lm = self._legacy_model
            if not lm._grid.valid_indoor_count():  # noqa: SLF001 - restored without it
                lm.load_history(ring_legacy_samples(ring, self._col(ring, "out")))
            self._legacy = fit_legacy(lm, now_ts)
            self._legacy_ts = now_ts
            end = float(ring.end_ts if ring.end_ts is not None else now_ts)
            good = p if p is not None and p.reliable else None
            if good is not None or self._legacy is not None:
                self._coast_log.append((end, good, self._legacy))
            start = ring.start_ts if ring.start_ts is not None else end
            self._coast_log = [e for e in self._coast_log if e[0] >= start][-COAST_LOG:]
            self._coast_scores = self._prequential_scores(ring)
            self._coast_choice = choose(self._coast_scores, self._legacy is not None)

    def _prequential_scores(self, ring: FineRing) -> dict[int, tuple[float, float, int]]:
        """:func:`rtm_core.hybrid.coast_scores` with each origin predicted by the logged
        parameters of the newest entry whose data ended by it."""
        log = self._coast_log
        if not log or ring.start_ts is None or not len(ring):
            return {}
        ends = np.array([e[0] for e in log], dtype=float)
        step = ring.step_minutes
        start = float(ring.start_ts)
        out = self._col(ring, "out")
        t = nan_array(ring.indoor)
        nb = nan_array(ring.neighbor)
        qs: dict[tuple[float, float], np.ndarray] = {}
        sun_c: list[np.ndarray | None] = []

        def entry(ks: np.ndarray) -> np.ndarray:
            return np.searchsorted(ends, start + ks * step * 60.0, side="right") - 1

        def runs(ks: np.ndarray, rows: int) -> np.ndarray:
            res = np.full(len(ks), np.nan)
            ei = entry(ks)
            for i in np.unique(ei[ei >= 0]):
                p = log[int(i)][1]
                if p is None:
                    continue
                sel = ei == i
                kk = ks[sel]
                lag = (p.tau_h_min, p.d_min)
                if lag not in qs:
                    qs[lag] = self._q(ring, lag)
                sun = None
                if "solar" in p.terms:
                    if not sun_c:
                        sun_c.append(self._sun(ring))
                    sun = sun_c[0]
                idx = kk[:, None] + np.arange(rows)[None, :]
                nb0 = np.where(np.isfinite(nb[kk]), nb[kk], t[kk])
                nb_r = np.repeat(nb0[:, None], rows, axis=1)
                sun_r = None if sun is None else np.nan_to_num(sun[idx])
                temp = room_rollout(p, t[kk], qs[lag][idx], out[idx], nb_r, sun_r, step)
                res[sel] = temp[:, -1]
            return res

        def legacy_of(ks: np.ndarray) -> list[LegacyCooling | None]:
            return [log[int(i)][2] if i >= 0 else None for i in entry(ks)]

        return coast_scores(ring, out, runs, legacy_of)

    def _hybrid_summary(self) -> dict[str, Any]:
        lc = self._legacy
        return {
            "legacy": None
            if lc is None
            else {k: round(v, 5) if isinstance(v, float) else v for k, v in lc.to_dict().items()},
            "choice": {str(h): b for h, b in self._coast_choice.items()},
            "scores": {
                str(h): [None if not math.isfinite(x) else round(x, 4) for x in v[:2]] + [v[2]]
                for h, v in self._coast_scores.items()
            },
        }

    def _legacy_coast_at(
        self,
        now: datetime,
        minutes: float,
        start_c: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint],
        floor_c: float | None,
        *,
        model_usable: bool = True,
    ) -> float | None:
        """The 0.5 branch's coasting forecast (the 0.5 model's own, as 0.5.0 computed it)
        when it is the chosen one at ``minutes``, or whenever the zone model has no usable
        parameters."""
        if self._legacy is None or (
            model_usable and branch_at(self._coast_choice, minutes) != LEGACY
        ):
            return None
        out = outdoor_c if outdoor_c is not None and math.isfinite(outdoor_c) else None
        return self._legacy_model.coast(
            now, start_c, max(0.0, float(minutes)), out, forecast, floor_c=floor_c
        )

    # -- companion node -------------------------------------------------------------------
    def _house_data(
        self,
        ring: FineRing,
        cols: dict[str, np.ndarray],
        p: ZoneParams,
        prep: RingPrep | None = None,
    ) -> HouseData | None:
        """The zone's hours for the companion node: the archive hours before the ring and
        the ring's complete hours (hour means of the change-point-interpolated room, the
        neighbour and outdoor readings and ``q`` at the lag of ``p``; an hour with an
        excluded, glitch or window row has no room value), on one consecutive-hour grid,
        with the house signal aligned to it. ``None`` without measured outdoor (a zone on
        the seasonal profile has no companion node). ``prep``: the fit's
        :func:`~rtm_core.features.prepare_ring` of ``ring``."""
        lag = (p.tau_h_min, p.d_min)
        parts: list[dict[str, np.ndarray]] = []
        if len(cols.get("ts", ())):
            q, _, _ = archive_q(cols, *lag, error=False)
            bad = (np.asarray(cols["flags"], dtype=np.int64) & ARCHIVE_DROP_FLAGS) != 0
            parts.append(
                {
                    "ts": np.asarray(cols["ts"], dtype=float),
                    "t": np.where(bad, np.nan, np.asarray(cols["t_mean"], dtype=float)),
                    "nb": np.asarray(cols["nb_mean"], dtype=float),
                    "out": np.asarray(cols["out"], dtype=float),
                    "q": q,
                    "sun": np.asarray(cols["sun"], dtype=float),
                    "valid_min": np.asarray(cols["valid_min"], dtype=float),
                }
            )
        hgrid = self._ring_hour_grid(ring)
        if hgrid is not None:
            prep = prep or prepare_ring(ring)
            ts = self._ring_ts(ring)
            sl, hours, per = hgrid

            def mean(x: np.ndarray, g: tuple[slice, int, int] = hgrid) -> np.ndarray:
                return self._ring_hour_means(x, g)

            t_rows = np.where(prep.point_bad | prep.window, np.nan, prep.t)
            bad = (prep.point_bad | prep.window)[sl].reshape(hours, per).any(axis=1)
            valid = np.isfinite(nan_array(ring.indoor)[sl].reshape(hours, per)).sum(axis=1)
            parts.append(
                {
                    "ts": ts[sl][::per],
                    "t": np.where(bad, np.nan, mean(t_rows)),
                    "nb": mean(nan_array(ring.neighbor)),
                    "out": mean(self._col(ring, "out")),
                    "q": mean(self._q(ring, lag)),
                    "sun": mean(sun)
                    if (sun := self._sun(ring)) is not None
                    else np.full(hours, np.nan),
                    "valid_min": valid * ring.step_minutes,
                }
            )
        if not parts:
            return None
        cat = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
        if not np.isfinite(cat["out"]).any():
            return None
        t0 = float(cat["ts"].min())
        pos = np.round((cat["ts"] - t0) / 3600.0).astype(np.int64)
        n = int(pos.max()) + 1
        grid = {k: np.full(n, np.nan) for k in cat if k != "ts"}
        for k, v in grid.items():
            v[pos] = cat[k]
        w = np.zeros(n)
        w[pos] = archive_weights(cat["ts"], cat["valid_min"])
        if self._house_signal is None or not len(self._house_signal):
            q_h = np.zeros(n)  # (unset never gets here: _fit_house)
        else:
            sig = self._house_signal
            q_h = np.full(n, np.nan)
            hp = np.round((sig[:, 0] - t0) / 3600.0).astype(np.int64)
            on = (hp >= 0) & (hp < n) & (np.abs(sig[:, 0] - (t0 + hp * 3600.0)) < 1.0)
            q_h[hp[on]] = sig[on, 1]
        return HouseData(
            ts=t0 + np.arange(n) * 3600.0,
            t=grid["t"],
            nb=grid["nb"],
            out=grid["out"],
            q=grid["q"],
            q_h=q_h,
            sun=grid["sun"],  # NaN = unknown
            w=w,
        )

    @staticmethod
    def _ring_hour_grid(ring: FineRing) -> tuple[slice, int, int] | None:
        """``(rows, hours, rows per hour)`` of the ring's complete UTC hours; ``None``
        when it has none (or its step does not divide an hour)."""
        per = int(round(60.0 / ring.step_minutes))
        if ring.start_ts is None or len(ring) < per or 60.0 % ring.step_minutes != 0:
            return None
        k0 = int((-ring.start_ts % 3600.0) // ring.step_s)  # first row of a full hour
        hours = (len(ring) - k0) // per
        if hours <= 0:
            return None
        return slice(k0, k0 + hours * per), hours, per

    @staticmethod
    def _ring_hour_means(x: Any, grid: tuple[slice, int, int]) -> np.ndarray:
        """Hour means of the ring column ``x`` on ``grid`` (:meth:`_ring_hour_grid`):
        the mean of the finite rows, NaN for an hour without one. Shared by the
        companion data (:meth:`_house_data`) and :meth:`heat_hours`."""
        sl, hours, per = grid
        v = np.asarray(x, dtype=float)[sl].reshape(hours, per)
        cnt = np.isfinite(v).sum(axis=1)
        with np.errstate(invalid="ignore"):
            return np.where(cnt > 0, np.nansum(v, axis=1) / np.maximum(cnt, 1), np.nan)

    def heat_hours(self) -> np.ndarray:
        """This zone's hourly emitter state, for the house signal of the zones that have it
        as a sibling (Task 6.3, :meth:`set_house_signal`): ``(n, 2)`` rows ``(UTC epoch s
        of the hour start, hour mean of q)``, the archive hours before the ring and the
        ring's complete hours, exactly the ``q`` the zone fits itself with
        (:meth:`_house_data`: at the emitter lag of the published parameters; without
        parameters the stored ``q_mean`` and the raw effort). An hour without data is
        NaN. Unscaled: the receiving zone derives the siblings' duty itself."""
        p = self._params
        lag = None if p is None else (p.tau_h_min, p.d_min)
        ring = self._ring
        ts_parts: list[np.ndarray] = []
        q_parts: list[np.ndarray] = []
        cols = self._archive_cols(ring.start_ts)
        if len(cols.get("ts", ())):
            if lag is None:
                q = np.asarray(cols["q_mean"], dtype=float)
            else:
                q, _, _ = archive_q(cols, *lag, error=False)
            ts_parts.append(np.asarray(cols["ts"], dtype=float))
            q_parts.append(np.asarray(q, dtype=float))
        grid = self._ring_hour_grid(ring)
        if grid is not None:
            sl, _, per = grid
            ts_parts.append(self._ring_ts(ring)[sl][::per])
            q_parts.append(self._ring_hour_means(self._q(ring, lag), grid))
        if not ts_parts:
            return np.empty((0, 2))
        out = np.column_stack([np.concatenate(ts_parts), np.concatenate(q_parts)])
        return out[np.argsort(out[:, 0], kind="stable")]

    def _house_blocked(self, p: ZoneParams, nb: np.ndarray | None) -> str | None:
        """Why the parameters ``p`` can have no companion node (``None``: they can): no
        neighbour data or term, unreliable parameters, or the seasonal outdoor profile."""
        if nb is None or not p.reliable or room_terms(p)[0] <= 0:
            return "no_neighbor_term"
        if self._fit_season is not None and self._fit_season[0] is not None:
            return "no_outdoor"
        return None

    def _kept_house(
        self, p: ZoneParams, nb: np.ndarray | None, now_ts: float
    ) -> tuple[HouseParams | None, dict[str, Any]]:
        """The published node kept by a fit without a house signal: dropped when ``p``
        can have none (:meth:`_house_blocked`) or after ``HOUSE_KEEP_MAX_S`` since it
        was fitted with a signal (an older node without a fit time starts its clock
        now)."""
        h = self.house
        assert h is not None
        blocked = self._house_blocked(p, nb)
        if blocked is not None:
            return None, {"reason": blocked}
        if h.fit_ts is None:
            h = h._replace(fit_ts=now_ts)
        elif now_ts - h.fit_ts > HOUSE_KEEP_MAX_S:
            return None, {"reason": "no_house_signal", "expired": True}
        return h, {**self._house_scores, "kept": True}

    def _fit_house(
        self,
        ring: FineRing,
        cols: dict[str, np.ndarray],
        p: ZoneParams,
        nb: np.ndarray | None,
        prep: RingPrep | None = None,
    ) -> tuple[HouseParams | None, dict[str, Any]]:
        """The companion node for the parameters ``p`` about to be published: ``None``
        when there is nothing to choose (no neighbour term or sensor, ``p`` not reliable,
        no measured outdoor), else the fitted node, switched on per horizon by the
        held-out comparison."""
        blocked = self._house_blocked(p, nb)
        if blocked == "no_neighbor_term":
            return None, {}
        if self._house_signal is None:
            return None, {"reason": "no_house_signal"}  # unset: unknown, not "no sibling"
        if blocked is not None:
            return None, {"reason": blocked}  # the archive carries the seasonal profile
        data = self._house_data(ring, cols, p, prep)
        if data is None:
            return None, {"reason": "no_outdoor"}
        win = house_windows(data)
        house = fit_house(win)
        house, scores = validate_house(p, data, win, house)
        # the siblings' duty at the end of the data, kept with the node (review round 3)
        house = house._replace(duty=self._signal_duty(ring.end_ts), fit_ts=ring.end_ts)
        return house, {**scores, "windows": int(len(win.y))}

    def _house_summary(self) -> dict[str, Any] | None:
        h = self.house
        if h is None:
            return None
        return {**_house_to_dict(h), **self._house_scores, "signal": self._house_signal is not None}

    def _rolling_fit(self, chosen: ZoneParams, quantum: float):
        """``fit(cols, ring_before)`` of :func:`rolling_origin`: the selected structure
        (lag and terms) refitted on the data before a block."""
        tau, d = chosen.tau_h_min, chosen.d_min

        def fit(cols: dict[str, np.ndarray], ring_b: FineRing) -> ZoneParams | None:
            if ring_b.start_ts is None or len(ring_b) < 2:
                return None
            q = self._q(ring_b, (tau, d))
            nb_a = nan_array(ring_b.neighbor)
            nb = nb_a if np.isfinite(nb_a).any() else None
            sun = self._sun(ring_b) if "solar" in chosen.terms else None
            win = windows_from_ring(ring_b, q, self._out(ring_b), nb, sun)
            if len(cols.get("ts", ())):
                win = concat_windows(windows_from_archive(cols, tau_h_min=tau, d_min=d), win)
            p = fit_zone(win, chosen.terms, quantum=quantum, tau_h_min=tau, d_min=d)
            return p if p.reliable else None

        return fit

    def _rolling_sim(
        self, p: ZoneParams, ring: FineRing, k: int, minutes: float, plan: Plan | None
    ) -> np.ndarray:
        """``simulate(params, ring, k, minutes, plan)`` of :func:`rolling_origin`: open loop
        from row ``k`` with the recorded outdoor, the neighbours frozen at row ``k`` and
        the emitter state of the ring at row ``k``."""
        out = self._col(ring, "out")
        n = len(ring)
        t0 = ring.indoor[k]
        assert t0 is not None
        q0, h = self._transit(p, self._col(ring, "effort"), k, ring)
        fwd = out[k:]
        known = np.flatnonzero(np.isfinite(fwd))
        if known.size == 0:
            return np.full(int(math.ceil(minutes / 5.0)) + 1, float(t0))
        idx = np.arange(len(fwd))
        filled = np.interp(idx, known, fwd[known])  # gaps bridged, held at the ends

        def out_fn(m: float) -> float:
            j = min(len(filled) - 1, int(m // ring.step_minutes))
            return float(filled[j])

        nb0 = ring.neighbor[k] if k < n else None
        inp = Inputs(out_fn, nb0, self._ring_sun_fn(p, ring, k), q0, None, h or None)
        return trajectory(p, None, float(t0), inp, plan, minutes, "frozen")

    def _ring_sun_fn(self, p: ZoneParams, ring: FineRing, k: int) -> Callable[[Any], Any] | None:
        """The recorded solar proxy of ``ring`` from row ``k`` (minutes → index, held
        after the ring end), for a simulation over the ring; ``None`` when ``p`` has no
        solar term (the simulator then reads no sun)."""
        if room_terms(p)[1] <= 0:
            return None
        sun = self._sun(ring)
        if sun is None or k >= len(sun):
            return None
        # a view, no copy: the index is always finite (an unknown cloud reads as clear
        # sky) and the rolling evaluation simulates from every start of the ring
        fwd = sun[k:]
        step = ring.step_minutes

        def fn(m: Any) -> Any:
            j = np.minimum(len(fwd) - 1, (np.asarray(m, dtype=float) // step).astype(int))
            return fwd[j]

        return fn

    def _cloud_now(self, now_ts: float) -> float | None:
        """The newest cloud coverage (pending samples, else the ring) at most the outdoor
        gap older than ``now_ts``; ``None`` when unknown."""
        oldest = now_ts - self.config.outdoor_max_gap_minutes * 60.0
        for t, s in reversed(self._pending):
            if t < oldest:
                break
            if s.cloud_pct is not None:
                return float(s.cloud_pct)
        ring = self._ring
        cloud = ring.cloud_col()
        for k in range(len(cloud) - 1, -1, -1):
            if ring.ts(k) < oldest:
                break
            if cloud[k] is not None:
                return float(cloud[k])
        return None

    def _fit_cloud_share(self) -> float:
        """Share of the fit's data carrying a cloud value: the archive hours weighted as
        in the fit (:func:`archive_weights`), else the ring's rows."""
        cols = self.archive.columns()
        ts = cols.get("ts")
        if ts is None or not len(ts):
            cloud = self._ring.cloud_col()
            return sum(v is not None for v in cloud) / len(cloud) if cloud else 0.0
        w = archive_weights(ts, cols["valid_min"])
        total = float(w.sum())
        return float((w * np.isfinite(cols["cloud"])).sum()) / total if total > 0 else 0.0

    def _sun_fn(
        self, p: ZoneParams, now_ts: float, forecast: Sequence[ForecastPoint]
    ) -> Callable[[Any], Any] | None:
        """The solar proxy along the horizon (spec §3.3): the sun's position from now ×
        the cloud factor of the forecast ``cloud_coverage`` (linear between the points,
        the newest observed cloud anchoring now, held outside) × the facade projection.
        Clear sky when no cloud is known, or while most of the fit's (weighted) data
        carry none (:data:`CLOUD_FIT_SHARE`; the gain was then fitted mostly on the
        clear-sky proxy, e.g. the archive before the cloud column existed). ``None`` when
        ``p`` has no solar term or there is no site."""
        if room_terms(p)[1] <= 0 or self._site is None:
            return None
        pts: list[tuple[float, float]] = []
        if self._fit_cloud_share() >= CLOUD_FIT_SHARE:
            pts = sorted(
                (ts_of(f.ts), float(f.cloud_pct)) for f in forecast if f.cloud_pct is not None
            )
            now_cloud = self._cloud_now(now_ts)
            if now_cloud is not None:
                pts = [(now_ts, now_cloud)] + [(t, v) for t, v in pts if t > now_ts]
        xs = np.array([t for t, _ in pts], dtype=float)
        ys = np.array([v for _, v in pts], dtype=float)
        half = 0.5 * STEP_MIN * 60.0  # the sun at mid-step, as at mid-row in the fit

        def fn(m: Any) -> Any:
            ts = now_ts + np.atleast_1d(np.asarray(m, dtype=float)) * 60.0 + half
            cloud = np.interp(ts, xs, ys) if len(xs) else np.full(len(ts), np.nan)
            v = self._solar(ts, cloud, "live")
            assert v is not None
            return v if np.ndim(m) else float(v[0])

        return fn

    def _log_heatups(self, ring: FineRing) -> None:
        """New real heat-ups of the ring into the episode log, each with the prediction of
        the newest parameters fitted on data before its start (spec §3.6)."""
        if not self._history:
            return
        last = max((ep.ts for ep in self.log.entries if not ep.legacy), default=None)
        # the newest logged heat-up is re-evaluated (it may have been in progress)
        since = self._history[0][0] if last is None else max(float(last), self._history[0][0])
        out = self._col(ring, "out")
        step = ring.step_minutes
        u_ring = self._col(ring, "effort")

        def predict(up: HeatUp) -> tuple[float, str | None, float] | None:
            if up.k0 + up.actual_min / step + TOP_LOOKAHEAD_ROWS >= len(ring):
                return None  # still climbing at the ring end: logged at a later fit
            ts = ring.ts(up.k0)
            p = next((p for end, p in reversed(self._history) if end <= ts), None)
            if p is None:
                return None
            q0, h = self._transit(p, u_ring, up.k0, ring)
            o = float(out[up.k0]) if math.isfinite(out[up.k0]) else self._outdoor_ref
            if o is None:
                return None
            sun_fn = self._ring_sun_fn(p, ring, up.k0)
            inp = Inputs(lambda _m, o=o: o, ring.neighbor[up.k0], sun_fn, q0, None, h or None)
            m = time_to_target(
                p, None, up.t0_c, inp, Plan(0.0), "frozen", up.target_c, SIM_HORIZON_MINUTES
            )
            return None if m is None or m <= 0 else (m, "frozen", o)

        self.log.merge(heatup_episodes(ring, predict, since_ts=since))

    def _recent_mean(self, column: np.ndarray) -> float | None:
        n = int(OUTDOOR_REF_HOURS * 60 / self.config.step_minutes)
        vals = column[-n:]
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else None

    # -- status and quality ---------------------------------------------------------------
    def status_reasons(self) -> tuple[str, ...]:
        """Why the parameters are limited (:func:`rtm_core.evaluate.status_reasons`)."""
        return status_reasons(self._params)

    def heat_signal_check(self, now: datetime | None = None) -> dict[str, Any] | None:
        """The heat signal over the last 14 days of ring and archive
        (:func:`rtm_core.evaluate.heat_signal_check`); None without data."""
        ref = ts_of(now) if now is not None else self._last_sample_ts
        if ref is None:
            return None
        return heat_signal_check(
            self._ring, self._archive_cols(None), ref, ring_out=self._out(self._ring)
        )

    def window_suspected(self) -> bool | None:
        """A window open now (spec §3.5): reported by a window sensor in the newest
        sample, OR an unflagged opening still running on the newest rows of the ring
        (:func:`rtm_core.features.window_mask` with the published parameters), with or
        without a sensor (another window, a contact that missed it); None without
        data."""
        if self._ring.end_ts is None and not self._pending:
            return None
        return self._window_now()

    def _provisional_params(self, ring: FineRing, prep: RingPrep) -> ZoneParams | None:
        """The first fit's parameters for its open-window mask: the base terms fitted on
        the ring at the middle lag of the emitter's grid (one NNLS, the sensor flags
        only). The detector's floor alone (1.5 K/h, no model) takes a leaky room's
        normal cooling for openings (fast_radiator_room: 10 % of the rows, its heat-up
        MAE out of bounds), and no mask at all lets the openings into the first fit.
        None when the ring cannot tell (too few windows, no loss): the floor then."""
        cands = lag_candidates(self.emitter)
        tau, d = cands[len(cands) // 2]
        out = self._out(ring)
        w = windows_from_ring(ring, self._q(ring, (tau, d)), out, None, None, prep=prep)
        p = fit_zone(w, (), quantum=estimate_quantum(ring), tau_h_min=tau, d_min=d)
        if p.reason == "too_few_windows" or p.b_o <= 0:
            return None
        return p

    @property
    def _fast_air(self) -> bool:
        """A convector heats the air directly: its switch-off cools fast for a while
        (:func:`rtm_core.features.window_mask`)."""
        return self.emitter == "convector"

    def _window_now(self) -> bool:
        """:meth:`window_suspected`: the newest sample's window sensor OR the detector
        (:func:`rtm_core.features.window_mask` without the reported flags) on the newest
        rows. A detected opening that starts while (or right after) the sensor reported
        open is that opening: once the sensor says closed it does not hold the state.
        Memoised per ring end and parameters (the status reads it on every update; the
        ring grows by one row per 5 min)."""
        if self._pending and self._pending[-1][1].window_open:
            return True
        ring, p = self._ring, self._params
        key = (ring.start_ts, len(ring))
        memo = getattr(self, "_window_memo", None)
        if memo is not None and memo[0] == key and memo[1] is p:  # (holds p: no id reuse)
            return memo[2]
        open_now = False
        if len(ring) > 2:
            warm = 0
            if p is not None:
                warm = int(math.ceil((3.0 * p.tau_h_min + p.d_min) / ring.step_minutes))
            tail = ring.tail(WINDOW_LIVE_ROWS + warm)
            nb = nan_array(tail.neighbor) if p is not None and "neighbor" in p.terms else None
            out = self._out(tail) if p is not None else None
            # No sun: the gain only lowers the threshold, the live check stays cautious.
            # The tail is too short for band_throttles (72 rows), so a TRV zone's band
            # rows count as throttled here, unlike in the fit's mask: only a lower heat,
            # a higher threshold (no false openings on the synthetic TRV rooms).
            mask = window_mask(tail, p, None, out=out, nb=nb, fast_air=self._fast_air)
            n = len(mask)
            k = n - 1 if mask[-1] else n - 2 if mask[-2] else -1  # (the last row: no fall)
            if k >= 0:
                while k > 0 and mask[k - 1]:
                    k -= 1  # the episode's first row
                reported = np.flatnonzero(np.asarray(tail.window, dtype=bool))
                open_now = not (len(reported) and k <= reported[-1] + 1)
        self._window_memo = (key, p, open_now)
        return open_now

    def status(self, now: datetime | None = None) -> Status:
        """The zone's status (spec §3.6, :func:`rtm_core.evaluate.derive_status`); ``now``
        defaults to the newest sample."""
        return self._status(now, window=True)

    def _status(
        self, now: datetime | None = None, *, outdoor_known: bool = False, window: bool = False
    ) -> Status:
        """:meth:`status`; ``outdoor_known`` = as if outdoor data existed (the readiness
        evidence of a zone on the seasonal profile); ``window``: report ``window_open``
        (the published status; the readiness evidence and the preheat's confidence
        ignore a window open now)."""
        ref = ts_of(now) if now is not None else self._last_sample_ts
        cfg = self.config
        # the room sensor has a value now (the newest samples carry one)
        has_temp = (
            ref is not None
            and self._last_indoor_ts is not None
            and ref - self._last_indoor_ts <= cfg.max_gap_minutes * 60.0
        )
        # an outdoor value is known: recent samples, else the model's references
        recent_out = (
            ref is not None
            and self._last_outdoor_ts is not None
            and ref - self._last_outdoor_ts <= max(cfg.outdoor_max_gap_minutes * 60.0, 86400.0)
        )
        # (a zone on the seasonal constant has none: status no_outdoor)
        has_out = (
            outdoor_known
            or recent_out
            or (
                self._params is not None
                and self._outdoor_ref is not None
                and self._seasonal_c is None
            )
        )
        # usable data = a ring row with an indoor value that is not excluded
        last_ok = None
        ring = self._ring
        for k in range(len(ring) - 1, -1, -1):
            if ring.indoor[k] is not None and not ring.excluded[k]:
                last_ok = ring.ts(k) + ring.step_s
                break
        if last_ok is None:
            # no usable ring row (the ring restarted after a long outage with a dead
            # sensor): the age of the last indoor sample, so the zone goes stale
            last_ok = self._last_indoor_ts
        age = 0.0 if ref is None or last_ok is None else max(0.0, ref - last_ok)
        return derive_status(
            self._params,
            heatups=self._heatups,
            rolling=self._rolling,
            has_temperature=has_temp,
            had_temperature=self._last_indoor_ts is not None,
            has_outdoor=has_out,
            window_open=window and has_temp and self._window_now(),
            data_age_s=age,
        )

    def _maturity(self) -> tuple[float, str]:
        if self._params is None or not self._params.reliable:
            return 0.0, "heating"
        off_h, nights = self._exposure
        return maturity(self._heatups, off_h, nights, self._rolling)

    def _mult(self, q: float, wide: bool) -> float:
        """Calibrated duration multiplier at quantile ``q``; ``wide`` (no outdoor data)
        widens its distance from the median by ``NO_OUTDOOR_BAND``."""
        c = self._calibration
        m = c.quantile(q)
        if not wide:
            return m
        mid = c.quantile(P50)
        return max(0.0, mid + NO_OUTDOOR_BAND * (m - mid))

    def _calibration_dict(self) -> dict[str, Any]:
        c = self._calibration
        return {
            "episodes": c.episodes,
            "p50": round(c.quantile(P50), 3),
            "p80": round(c.quantile(P80), 3),
            "p90": round(c.quantile(P90), 3),
        }

    def _p80_coverage(self) -> float | None:
        """Leave-one-out share of logged heat-ups done within their calibrated p80.
        Memoised on the log's content (it changes only when a fit or a migration logs
        heat-ups; :meth:`quality` runs every refresh)."""
        eps = [ep for ep in self.log.entries if not ep.legacy and ep.ratio is not None]
        eps = eps[-60:]
        key = tuple((ep.ts, ep.ratio) for ep in eps)
        if self._p80_memo is not None and self._p80_memo[0] == key:
            return self._p80_memo[1]
        value = self._p80_loo(eps)
        self._p80_memo = (key, value)
        return value

    @staticmethod
    def _p80_loo(eps: list[Episode]) -> float | None:
        if len(eps) < 2:
            return None
        hits = 0
        for i, ep in enumerate(eps):
            others = EpisodeLog()
            others.merge(e for j, e in enumerate(eps) if j != i)
            mult = Calibration.from_log(others, ep.ts).quantile(P80)
            ratio = ep.ratio
            hits += 1 if ratio is not None and ratio <= mult else 0
        return hits / len(eps)

    def quality(self) -> QualityReport:
        ring = self._ring
        samples = ring.valid_indoor_count()
        if self._params is None:
            return QualityReport(0.0, samples, 0.0, 0.0, None, None, None, 0)
        step_h = ring.step_minutes / 60.0
        heat_h = sum(1 for e in ring.effort if e is not None and e > 0.5) * step_h
        r = self._rolling
        return QualityReport(
            maturity=self._maturity()[0],
            samples=samples,
            heating_hours=heat_h,
            cooling_hours=self._exposure[0],
            rmse_c=r.get("rmse_3h"),
            baseline_rmse_c=r.get("persistence_rmse_3h"),
            duration_mae_minutes=r.get("heatup_mae"),
            episodes=len(self.log),
            p80_coverage=self._p80_coverage(),
        )

    def parameters(self) -> ThermalParameters | None:
        p = self._params
        if p is None:
            return None
        k_n = room_terms(p)[0]
        loss = p.b_o + k_n
        return ThermalParameters(
            heating_rate_k_per_h=p.a,
            loss_rate_per_h=loss,
            gains_k_per_h=p.c,
            dead_time_minutes=float(p.d_min),
            reliable=p.reliable,
            neighbor_weight=k_n / loss if loss > 0 else 0.0,
            emitter_lag_minutes=float(p.tau_h_min),
        )

    def zone_params(self) -> ZoneParams | None:
        """The published v1 parameters (diagnostics)."""
        return self._params

    def last_fit_summary(self) -> dict[str, Any]:
        """Summary of the last fit (diagnostics)."""
        return dict(self._summary)

    # -- predictions ----------------------------------------------------------------------
    def _current_neighbor(self) -> float | None:
        """Newest neighbour temperature (pending samples, else the ring)."""
        latest = self._last_sample_ts
        for t, s in reversed(self._pending):
            if s.neighbor_c is not None:
                if latest is None or latest - t <= NEIGHBOR_CURRENT_MAX_AGE_S:
                    return s.neighbor_c
                break
        n = int(NEIGHBOR_CURRENT_MAX_AGE_S / self._step_s)
        for v in reversed(self._ring.neighbor[-n:]):
            if v is not None:
                return v
        return None

    def _effort_now(self) -> np.ndarray:
        """Effort per row from the ring start up to the newest sample: the ring, then the
        pending samples (each held until the next) on the rows after the ring end."""
        ring = self._ring
        u = nan_array(ring.effort)
        end, latest = ring.end_ts, self._last_sample_ts
        if end is None or latest is None or latest <= end:
            return u
        rows = int((latest - end) // self._step_s) + 1
        gap = np.full(rows, np.nan)
        held = u[-1] if len(u) else np.nan
        pend = [(t, s.effort) for t, s in self._pending if t >= end - self._step_s]
        j = 0
        for r in range(rows):
            t_end = end + (r + 1) * self._step_s
            while j < len(pend) and pend[j][0] < t_end:
                held = np.nan if pend[j][1] is None else float(pend[j][1])
                j += 1
            gap[r] = held
        return np.r_[u, gap]

    def _transit(
        self, p: ZoneParams, u: np.ndarray, k: int, ring: FineRing | None = None
    ) -> tuple[float, tuple[float, ...]]:
        """``(q0, u_transit)`` for a simulation from row ``k`` of the effort ``u`` of
        ``ring`` (default: the live ring; ``u`` may run past its end with the pending
        samples) (:func:`rtm_core.lag.transit_state`); unknown → the delayed state,
        nothing in transit. Capped by :meth:`_plateau_heat`."""
        d_rows = int(round(p.d_min / self.config.step_minutes))
        st = transit_state(u, p.tau_h_min, d_rows, k, self.config.step_minutes)
        if st is None:
            q = lowpass(u[:k], p.tau_h_min, d_rows, self.config.step_minutes)
            fin = q[np.isfinite(q)]
            st = (float(fin[-1]) if fin.size else 0.0), ()
        cap = self._plateau_heat(p, u, k, self._ring if ring is None else ring)
        if cap is None:
            return st
        q0, h = st
        return min(q0, cap), tuple(min(v, cap) for v in h)

    def _plateau_heat(self, p: ZoneParams, u: np.ndarray, k: int, ring: FineRing) -> float | None:
        """The heat delivered by a room that holds its setpoint while it reports heating.

        This applies when every one of the ``PLATEAU_ROWS`` (30 min) ring rows before row
        ``k`` reports heat, the newest row is within ``PLATEAU_SETPOINT_K`` (0.4 K) of its
        recorded setpoint, and the indoor temperature moves less than
        ``PLATEAU_SLOPE_K_H`` (0.3 K/h, least squares). A valve that holds the setpoint
        delivers only what the room loses, whatever effort it reports::

            q = (b·(T − T_out) + k_n·(T − T_nb) − c) / (a + a1·(T_ref − T_out))

        clipped to [0, 1] (``k_n`` / ``a1`` only when fitted; the neighbour term without
        a neighbour value is left out). The solar term is left out: leaving out a gain
        only raises the cap, towards the reported heat. ``None`` otherwise: the reported
        heat stands. Without a recorded setpoint there is no evidence of a held setpoint.

        The setpoint gate keeps the cap off a slow room's heat-up, which can start flat
        at full heat far below the setpoint while its emitter warms (underfloor_room: 62
        such heating rows over 30 days before the gate, full-power pre-heats +50 %).

        The emitter state and the heat in transit are capped at this value. Without the
        cap, a coast that starts at the switch-off runs 10–15 min of full heat too warm
        (``trv_cycling_room``, seed 1: +0.3 K after 6 h)."""
        n = min(k, len(ring))
        w = PLATEAU_ROWS
        if p.a <= 0 or n < w or k < w:
            return None
        if not (np.nan_to_num(np.asarray(u[k - w : k], dtype=float)) > 0).all():
            return None
        temp = self._col(ring, "indoor")[n - w : n]
        out = self._col(ring, "out")[n - w : n]
        if not (np.isfinite(temp).all() and np.isfinite(out).all()):
            return None
        sp = ring.setpoint[n - 1] if len(ring.setpoint) == len(ring) else None
        if sp is None or abs(float(sp) - float(temp[-1])) > PLATEAU_SETPOINT_K:
            return None
        hours = np.arange(w) * ring.step_minutes / 60.0
        if abs(float(np.polyfit(hours, temp, 1)[0])) > PLATEAU_SLOPE_K_H:
            return None
        k_n, _s, a1 = room_terms(p)
        t_mean, o_mean = float(np.mean(temp)), float(np.mean(out))
        loss = p.b_o * (t_mean - o_mean) - p.c
        nb = nan_array(ring.neighbor[n - w : n])
        if k_n > 0 and np.isfinite(nb).all():
            loss += k_n * (t_mean - float(np.mean(nb)))
        a_eff = p.a + a1 * (COLD_REF_C - o_mean)
        if a_eff <= 0:
            return None
        return min(1.0, max(0.0, loss / a_eff))

    def _seasonal_outdoor(self, now_ts: float) -> float | None:
        cols = self._archive_cols(None)
        if not len(cols["ts"]):
            return None
        out = cols["out"]
        doy = (np.asarray(cols["ts"], dtype=float) / 86400.0) % 365.25
        now_doy = (now_ts / 86400.0) % 365.25
        dist = np.abs(((doy - now_doy) + 182.625) % 365.25 - 182.625)
        sel = (dist <= SEASON_DAYS) & np.isfinite(out)
        return float(out[sel].mean()) if sel.any() else None

    def _outdoor_fn(
        self, now: datetime, outdoor_c: float | None, forecast: Sequence[ForecastPoint]
    ) -> tuple[Callable[[float], float] | None, str]:
        """Outdoor along the horizon (spec §3.3, §3.5): the seasonal profile when the
        published parameters were fitted on it (a zone without outdoor data, or a
        migrated v0.5 ``use_outdoor=False`` zone until its first refit: with ``c = 0``
        a measured outdoor would drop the gains the profile carries), else forecast →
        current → 24-h ring mean → seasonal mean of the archive."""
        now_ts = ts_of(now)
        tc, amp, days = self._published[1]
        if tc is not None:
            days = dict(days)

            def seasonal(m: float) -> float:
                # an array of minutes gives an array (vectorised ``simulate.series``)
                return self._seasonal_at(now_ts + 60.0 * np.asarray(m, dtype=float), tc, amp, days)

            return seasonal, "seasonal_constant"
        pts = _curve(now_ts, outdoor_c, forecast)
        if pts:
            used = any(t > now_ts for t, _ in pts) or outdoor_c is None
            return _interp_fn(pts, now_ts), ("forecast" if used else "current")
        for value, source in (
            (self._outdoor_ref, "model_reference"),
            (self._seasonal_outdoor(now_ts), "seasonal_mean"),
        ):
            if value is not None:
                return (lambda _m, v=value: v), source
        return None, "no_outdoor"

    def _inputs(
        self,
        p: ZoneParams,
        out_fn: Callable[[float], float],
        floor_c: float | None = None,
        now: datetime | None = None,
        forecast: Sequence[ForecastPoint] = (),
    ) -> Inputs:
        """Simulation inputs from ``now``: the emitter state and the heat in transit of
        the newest data, when it is recent (within ``STATE_MAX_AGE_S`` of ``now``); an
        older state is not the state now: the emitter is taken as idle. The sun along the
        horizon from ``forecast``'s cloud coverage (:meth:`_sun_fn`, only with a solar
        term)."""
        latest = self._last_sample_ts
        ref = ts_of(now) if now is not None else latest
        duty = self.sibling_duty(ref)
        duty = 1.0 if duty is None else duty  # (unknown: preheat floors at frozen)
        sun = None if ref is None else self._sun_fn(p, ref, forecast)
        if now is not None and (latest is None or ts_of(now) - latest > STATE_MAX_AGE_S):
            return Inputs(out_fn, self._current_neighbor(), sun, 0.0, floor_c, None, duty)
        u = self._effort_now()
        q0, h = self._transit(p, u, len(u))
        return Inputs(out_fn, self._current_neighbor(), sun, q0, floor_c, h or None, duty)

    def sibling_duty(self, now_ts: float | None) -> float | None:
        """The siblings' duty while heating at ``now_ts``: the live one from the house
        signal when it is set (:meth:`_signal_duty`), else the one fitted with the node
        (``HouseParams.duty``, review round 3: after a restart), else ``None`` (unknown:
        ``together`` is then floored at frozen)."""
        if self._house_signal is not None:
            return self._signal_duty(now_ts)  # set: what it shows, also "nobody heated"
        h = self.house
        return None if h is None else h.duty

    def _signal_duty(self, now_ts: float | None) -> float | None:
        """The siblings' recent duty while heating (review round 2): the mean of the house
        signal over its heating hours (``q_h`` at least ``DUTY_HEATING_REL`` of the
        window's 95th percentile and above ``DUTY_Q_MIN``) of the ``DUTY_WINDOW_S``
        before ``now_ts``, clipped to [0, 1]; ``None`` without a signal or without such
        hours (an empty signal, siblings switched off: nobody heated, so ``together``
        is floored at frozen; Phase 6 review I1). ``together`` simulates the siblings
        at ``q·duty``: the caller passes the siblings' hourly ``q`` itself, the duty is
        derived here."""
        sig = self._house_signal
        if sig is None or now_ts is None:
            return None
        if not len(sig):
            return None
        sel = (sig[:, 0] < now_ts) & (sig[:, 0] >= now_ts - DUTY_WINDOW_S)
        q = sig[sel, 1]
        q = q[np.isfinite(q)]
        if not len(q):
            return None
        ref = float(np.percentile(q, 95))
        on = q[(q >= DUTY_HEATING_REL * ref) & (q > DUTY_Q_MIN)]
        if not len(on):
            return None
        return float(min(1.0, max(0.0, on.mean())))

    def _max_reachable(
        self,
        p: ZoneParams,
        out_c: float,
        max_c: float | None,
        scenario: Scenario = "frozen",
        minutes: float | None = None,
        duty: float = 1.0,
    ) -> float | None:
        """Steady state at full heat with the outdoor ``out_c``: with the neighbours now
        (``scenario`` ``"frozen"``, or without an enabled companion node), else with the
        rest of the house at its own steady state under the scenario (``together``: the
        siblings heat too, ``q_h = 1``; ``alone``: ``q_h = 0``). The coupled steady state
        only when the node is validated over ``minutes`` (the time to the target, review
        M4; ``None``: not known, frozen)."""
        if minutes is None or effective_scenario(self.house, minutes, scenario) != scenario:
            scenario = "frozen"
        k_n, s, a1 = room_terms(p)
        del s
        nb = self._current_neighbor()
        if nb is None:
            k_n = 0.0
        loss = p.b_o + k_n
        if loss <= 0:
            return None
        a_eff = p.a + a1 * (COLD_REF_C - out_c)
        t_inf = (a_eff + p.b_o * out_c + k_n * (nb or 0.0) + p.c) / loss
        h = self.house
        if scenario != "frozen" and h is not None and h.enabled and k_n > 0:
            # 0 = M·x + g with x = (T, T_nb): the coupled steady state
            m11, m12, m21, m22 = -loss, k_n, h.k_z, -(h.b_h + h.k_z)
            g1 = a_eff + p.b_o * out_c + p.c
            g2 = h.a_h * (duty if scenario == "together" else 0.0) + h.c_h + h.b_h * out_c
            det = m11 * m22 - m12 * m21
            if det > 1e-12:  # a stable house (else: the neighbours now)
                t_inf = (-g1 * m22 + m12 * g2) / det
        return min(t_inf, max_c) if max_c is not None else t_inf

    def _scenarios(self, scenario: str) -> Scenario:
        if self.house is None or not self.house.enabled:
            return "frozen"  # nothing to choose without an enabled companion node
        if scenario in ("together", "alone", "frozen"):
            return scenario  # type: ignore[return-value]
        return "together"

    def _status_estimate(
        self, start_c: float | None, target_c: float, status: str, reason: dict[str, Any]
    ) -> PreheatEstimate:
        reason["status"] = status
        return PreheatEstimate(None, False, target_c, start_c, None, None, reason)

    def preheat(
        self,
        now: datetime,
        start_c: float,
        target_c: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
        max_c: float | None = None,
        quantile: float | None = None,
        scenario: str = "auto",
    ) -> PreheatEstimate:
        p = self._params
        if p is None:
            return self._status_estimate(start_c, target_c, "not_fitted", {})
        reason: dict[str, Any] = {
            "model": MODEL_NAME,
            "a_k_per_h": p.a,
            "b_o_per_h": p.b_o,
            "k_n_per_h": room_terms(p)[0],
            "c_k_per_h": p.c,
            "terms": list(p.terms),
            "emitter_lag_minutes": {"tau_h": p.tau_h_min, "d": p.d_min},
            "time_constant_h": 1.0 / (p.b_o + room_terms(p)[0]) if p.b_o > 0 else None,
        }
        if not p.reliable:
            reason["unreliable_reason"] = p.reason
            return self._status_estimate(start_c, target_c, "unreliable", reason)
        out_fn, source = self._outdoor_fn(now, outdoor_c, forecast)
        reason["outdoor_source"] = source
        if out_fn is None:
            return self._status_estimate(start_c, target_c, "no_outdoor", reason)
        cap = self.config.preheat_cap_minutes
        inp = self._inputs(p, out_fn, now=now, forecast=forecast)
        scen = self._scenarios(scenario)

        h = self.house
        node_on = h is not None and h.enabled and bool(h.horizons_ok)

        def ttt(sc: Scenario, goal: float) -> float | None:
            return time_to_target(p, h, start_c, inp, Plan(0.0), sc, goal, SIM_HORIZON_MINUTES)

        frozen_min = ttt("frozen", target_c)

        def raw(s: Scenario) -> tuple[float | None, Scenario]:
            """Minutes under ``s`` and the scenario simulated: the companion node only
            where it was validated over the horizon the heat-up covers (the time to the
            target), else frozen neighbours, never shorter than a validated horizon the
            node did not reach the target in (review M3). `alone`: times the node's
            held-out `alone` rate (``HouseParams.alone_rate``)."""
            if s == "frozen" or not node_on:
                return frozen_min, "frozen"
            assert h is not None
            m = ttt(s, target_c)
            if m is not None and s == "alone":
                m = m * _alone_factor(h, m)
            if m is not None and effective_scenario(h, m, s) == s:
                return m, s
            # the node says: not there within these validated horizons
            reached = [hz * 60.0 for hz in h.horizons_ok if m is None or hz * 60.0 < m]
            if frozen_min is None or not reached:
                return frozen_min, "frozen"
            return max(frozen_min, max(reached)), "frozen"

        alone = together = None
        if node_on:
            (alone, a_used), (together, t_used) = raw("alone"), raw("together")
        if node_on and scen == "alone":
            full, used = alone, a_used
        elif node_on and scen == "together":
            # the siblings at their duty (Inputs.duty_h): no frozen floor, unless the duty
            # is unknown (an old node, no signal: review round 3)
            full, used = together, t_used
        else:
            full, used = raw(scen)
        cautious = together  # the cautious quantiles never below `together`
        if node_on and self.sibling_duty(ts_of(now)) is None and frozen_min is not None:
            if together is not None:
                together = cautious = max(together, frozen_min)
            if scen == "together" and full is not None:
                full = max(full, frozen_min)
        out_used = out_fn(0.0)
        t_max = self._max_reachable(p, out_used, max_c, used, full, inp.duty_h)
        # a target the simulation reaches is reachable (review round 2, M4): only the cap
        # (max setpoint) holds it below; the steady state decides only when it does not
        capped_below = max_c is not None and target_c > max_c + 1e-9
        if full is not None and full > 0 and capped_below:
            full = None
        wide = source == "seasonal_constant"
        reason["calibration"] = self._calibration_dict()
        if wide:
            reason["band_widened_by"] = NO_OUTDOOR_BAND
        p50 = p80 = p90 = minutes = None
        if full is not None:
            p50, p80, p90 = (full * self._mult(q, wide) for q in (P50, P80, P90))
            if cautious is not None:  # the cautious quantiles never below `together`
                p80, p90 = max(p80, cautious), max(p90, cautious)
            minutes = full * self._mult(quantile, wide) if quantile is not None else p50
            if cautious is not None and quantile is not None and quantile >= P80:
                minutes = max(minutes, cautious)
        # "unreachable" only above the maximum reachable temperature; a target the room
        # reaches only after the 48-hour simulation is "beyond_horizon"; minutes above
        # the lead cap are published with "capped" (the start is limited, not them)
        above = capped_below or (full is None and t_max is not None and target_c > t_max + 1e-9)
        if minutes is not None:
            reason["status"] = "ok"
        else:
            reason["status"] = "unreachable" if above else "beyond_horizon"
        reason["capped"] = minutes is not None and minutes > cap
        reason["lead_cap_minutes"] = cap
        status = self._status()
        return PreheatEstimate(
            minutes=minutes,
            reachable=not above,
            target_c=target_c,
            start_c=start_c,
            outdoor_used_c=out_used,
            max_reachable_c=t_max,
            reason=reason,
            minutes_full_power=full,
            minutes_p50=p50,
            minutes_p80=p80,
            minutes_p90=p90,
            minutes_alone=alone,
            minutes_together=together,
            # the scenario simulated: frozen without an enabled node or beyond the
            # validated horizons (Task 6.2 concern 7), else the request
            scenario=used,
            confidence="low" if wide else CONFIDENCE.get(status, "low"),
        )

    def coast(
        self,
        now: datetime,
        start_c: float,
        minutes: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
        floor_c: float | None = None,
        *,
        branch: str | None = None,
    ) -> float | None:
        """The room ``minutes`` from now with the heating off, not below ``floor_c``: the
        branch chosen for that horizon (:mod:`rtm_core.hybrid`; the 0.5 one also while
        the zone model has no reliable parameters). ``branch`` (``"model"`` or
        ``"legacy"``) forces one; ``None`` when that branch has no forecast."""
        p = self._params
        out_fn, _ = self._outdoor_fn(now, outdoor_c, forecast)
        if out_fn is None:
            return None
        m = max(0.0, float(minutes))
        floor = floor_c if floor_c is not None and floor_c < start_c else None
        usable = p is not None and p.reliable
        if branch != MODEL:
            legacy = self._legacy_coast_at(
                now,
                m,
                start_c,
                outdoor_c,
                forecast,
                floor,
                model_usable=usable and branch != LEGACY,
            )
            if legacy is not None or branch == LEGACY:
                return legacy
        if p is None or not p.reliable:
            return None
        scen = effective_scenario(self.house, m, self._scenarios("auto"))
        traj = trajectory(
            p, self.house, start_c, self._inputs(p, out_fn, floor, now, forecast), None, m, scen
        )
        return float(np.interp(m, np.arange(len(traj)) * 5.0, traj))

    def coast_band(
        self,
        now: datetime,
        minutes: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
    ) -> float | None:
        """Half-width (K) of the p10–p90 band of the coast ``minutes`` ahead (spec §3.3:
        a horizon-dependent band; Task 6.3): ``COAST_BAND_Z · σ_3h · √(minutes / 180)``,
        ``σ_3h`` the rolling-origin 3-hour RMSE (``COAST_SIGMA_3H_PRIOR`` before there is
        one), × ``NO_OUTDOOR_BAND`` on the seasonal outdoor profile. ``None`` when
        :meth:`coast` has no value."""
        p = self._params
        if p is None or not p.reliable:
            return None
        _, source = self._outdoor_fn(now, outdoor_c, forecast)
        sigma = self._rolling.get("rmse_3h")
        if not isinstance(sigma, (int, float)) or not math.isfinite(sigma):
            sigma = COAST_SIGMA_3H_PRIOR
        half = COAST_BAND_Z * float(sigma) * math.sqrt(max(0.0, float(minutes)) / 180.0)
        return half * (NO_OUTDOOR_BAND if source == "seasonal_constant" else 1.0)

    def arrival_with_preheat(
        self,
        now: datetime,
        start_c: float,
        target_c: float,
        arrival: datetime,
        start_min: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
        max_c: float | None = None,
        scenario: str = "auto",
        *,
        floor_c: float | None = None,
    ) -> float | None:
        """Room temperature at ``arrival`` when full heating starts ``start_min`` minutes
        from now (the pre-heat start; ≤ 0: now) and the thermostat then holds the target
        (Task 6.3, spec §3.7 ``with_preheat_c``): the simulated heat-up, not above the
        target (``max_c`` caps it too), never below the coast (a room that coasts above
        the target is not cooled). Same scenario rule as :meth:`latest_start`. ``None``
        without usable parameters or outdoor data."""
        p = self._params
        if p is None or not p.reliable:
            return None
        out_fn, _ = self._outdoor_fn(now, outdoor_c, forecast)
        if out_fn is None:
            return None
        total = max(0.0, (arrival - now).total_seconds() / 60.0)
        scen = effective_scenario(self.house, total, self._scenarios(scenario))
        floor = floor_c if floor_c is not None and floor_c < start_c else None
        inp = self._inputs(p, out_fn, floor, now, forecast)

        def at_arrival(plan: Plan | None) -> float:
            traj = trajectory(p, self.house, start_c, inp, plan, total, scen)
            return float(np.interp(total, np.arange(len(traj)) * 5.0, traj))

        # without the preheat: the 0.5 coast where that branch is chosen (as :meth:`coast`)
        legacy = self._legacy_coast_at(now, total, start_c, outdoor_c, forecast, floor)
        t_cool = legacy if legacy is not None else at_arrival(None)
        t_heat = at_arrival(Plan(max(0.0, float(start_min))))
        hold = target_c if max_c is None else min(target_c, max_c)
        return max(t_cool, min(t_heat, hold))

    def latest_start(
        self,
        now: datetime,
        start_c: float,
        target_c: float,
        arrival: datetime,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
        max_c: float | None = None,
        quantile: float | None = None,
        scenario: str = "auto",
        *,
        floor_c: float | None = None,
        margin_k: float = UNREACHABLE_MARGIN_K,
    ) -> float | None:
        """Latest start (minutes from ``now``) of full heating that has the room at the
        target at ``arrival`` (spec §3.3): bisection over the simulated coast trajectory
        (:func:`rtm_core.simulate.latest_start`), not below ``floor_c``. The heat-up it
        leaves (``arrival − start``) is calibrated like the pre-heat minutes (the
        ``quantile`` of the logged ratios, the median when None). An unreachable target
        is replaced by the maximum reachable temperature − ``margin_k``. ``None`` without
        usable parameters or outdoor data.

        Negative starts (intended, a deviation from the plan's "0 = start now"): when the
        heat-up should already have started, the lead is the calibrated heat-up from
        now and the start is ``arrival − lead``, which is in the past. The caller's lead
        (``arrival − start``) is then the full heat-up from now, as in v0.5, instead of
        the shorter time left until the arrival.

        The lead never exceeds ``config.preheat_cap_minutes`` (the ``max_preheat_minutes``
        option): a heat-up that needs more starts at ``arrival − cap`` (the caller reports
        ``beyond_horizon``), also when heating would not reach it within the 48-hour
        simulation (``SIM_HORIZON_MINUTES``) or the target is unreachable and the room
        already near its maximum."""
        p = self._params
        if p is None or not p.reliable:
            return None
        out_fn, source = self._outdoor_fn(now, outdoor_c, forecast)
        if out_fn is None:
            return None
        total = (arrival - now).total_seconds() / 60.0
        cap = self.config.preheat_cap_minutes
        goal = target_c
        # the simulation runs from now to the arrival (coast, then heat-up): that horizon
        # must be validated for the companion node, not only the pre-heat cap
        scen = effective_scenario(self.house, max(total, 0.0), self._scenarios(scenario))
        floor = floor_c if floor_c is not None and floor_c < start_c else None
        inp = self._inputs(p, out_fn, floor, now, forecast)
        t_max = self._max_reachable(
            p, out_fn(max(0.0, total)), max_c, scen, max(total, 0.0), inp.duty_h
        )
        if t_max is not None and goal > t_max:
            # the steady state decides only when heating from now does not reach the goal
            # in the simulation (review round 2, M4), or above the cap (max setpoint)
            capped_below = max_c is not None and goal > max_c + 1e-9
            if capped_below or (
                time_to_target(
                    p, self.house, start_c, inp, Plan(0.0), scen, goal, SIM_HORIZON_MINUTES
                )
                is None
            ):
                goal = t_max - margin_k
        mult = self._mult(quantile if quantile is not None else P50, source == "seasonal_constant")

        def heat_up(sc: Scenario) -> float | None:
            """The uncalibrated heat-up before the arrival under ``sc`` (from now when
            it should already have started); ``None``: more than the lead cap (also an
            unreachable target already near the maximum, or beyond the 48-hour
            simulation)."""
            start = sim_latest_start(p, self.house, start_c, inp, sc, total, goal, cap)
            if start is None:
                return None
            if start <= 0.0 or total <= 0.0:
                return time_to_target(
                    p, self.house, start_c, inp, Plan(0.0), sc, goal, SIM_HORIZON_MINUTES
                )
            return max(0.0, total) - start

        lead = heat_up(scen)
        h = self.house
        if lead is not None and scen == "alone" and h is not None:
            lead *= _alone_factor(h, lead)  # as the pre-heat minutes (Phase 6 review I2)
        if scen == "together" and self.sibling_duty(ts_of(now)) is None:
            # the siblings' duty unknown: never shorter than frozen (as the pre-heat)
            frozen = heat_up("frozen")
            lead = None if lead is None or frozen is None else max(lead, frozen)
        if lead is None:
            # start at arrival − cap (beyond_horizon), never "now" for a far arrival
            return total - cap
        return total - min(lead * mult, cap)

    def hold_cost(self, target_c: float, outdoor_c: float | None) -> tuple[float, float] | None:
        p = self._params
        if p is None or not p.reliable:
            return None
        tout = outdoor_c if outdoor_c is not None else self._outdoor_ref
        if tout is None:
            return None
        k_n, _, a1 = room_terms(p)
        nb = self._current_neighbor()
        exchange = k_n * (target_c - nb) if nb is not None else 0.0
        loss = max(0.0, p.b_o * (target_c - tout) + exchange - p.c)
        a_eff = p.a + a1 * (COLD_REF_C - tout)
        return loss, min(1.0, loss / a_eff) if a_eff > 0 else 1.0

    # -- persistence ----------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "model": MODEL_NAME,
            "config": asdict(self.config),
            "ring": self._ring.to_dict(),
            "pending": [
                [
                    t,
                    s.indoor_c,
                    s.outdoor_c,
                    s.effort,
                    int(s.excluded),
                    s.setpoint_c,
                    s.neighbor_c,
                    s.weather_c,
                    s.cloud_pct,
                    None if s.window_open is None else int(s.window_open),
                ]
                for t, s in self._pending
            ],
            "last_sample_ts": self._last_sample_ts,
            "last_indoor_ts": self._last_indoor_ts,
            "last_outdoor_ts": self._last_outdoor_ts,
            "archive": self.archive.to_dict(),
            "params": _params_to_dict(self._params),
            "house": _house_to_dict(self.house),
            "last_good": _params_to_dict(self._last_good),
            "params_fit_ts": self._params_fit_ts,
            "history": [[end, _params_to_dict(p)] for end, p in self._history],
            "last_fit_ts": self._last_fit_ts,
            "data_end_at_fit": self._data_end_at_fit,
            "outdoor_ref": self._outdoor_ref,
            "seasonal_outdoor_c": self._seasonal_c,
            "seasonal_outdoor_amp": self._seasonal_amp,
            "seasonal_outdoor_days": [[k, v] for k, v in sorted(self._seasonal_days.items())],
            "rolling": dict(self._rolling),
            "exposure": list(self._exposure),
            "heatups": self._heatups,
            "was_ready": self._was_ready,
            "episodes": self.log.to_list(),
            "summary": self._summary,
            "solar_check": None if self._solar_check is None else list(self._solar_check),
            "coasting": {
                "legacy": None if self._legacy is None else self._legacy.to_dict(),
                "legacy_ts": self._legacy_ts,
                "choice": {str(h): b for h, b in self._coast_choice.items()},
                "log": [
                    [
                        end,
                        None if p is None else _params_to_dict(p),
                        None if lc is None else lc.to_dict(),
                    ]
                    for end, p, lc in self._coast_log
                ],
                "model": self._legacy_model.to_dict(),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], config: ModelConfig) -> ZoneModel:
        if not isinstance(data, dict) or data.get("version") not in SUPPORTED_STATE_VERSIONS:
            raise ValueError("unsupported model state")
        if data["version"] < STATE_VERSION:
            from .migrate import migrate_state_v4

            data = migrate_state_v4(data)
        model = cls(config)
        ring_data = data.get("ring")
        if isinstance(ring_data, dict) and float(ring_data.get("step_minutes", 0)) == (
            config.step_minutes
        ):
            try:
                model._ring = FineRing.from_dict(ring_data)
            except (KeyError, ValueError, TypeError):
                model._ring = FineRing(config.step_minutes)
            for row in data.get("pending") or []:
                try:
                    t, ind, out, eff, exc = row[:5]
                    sp = row[5] if len(row) > 5 else None
                    nb = row[6] if len(row) > 6 else None
                    wx = row[7] if len(row) > 7 else None
                    cl = row[8] if len(row) > 8 else None
                    win = None if len(row) <= 9 or row[9] is None else bool(row[9])
                    model._pending.append(
                        (
                            float(t),
                            Sample(dt_of(float(t)), ind, out, eff, bool(exc), sp, nb, wx, cl, win),
                        )
                    )
                except (TypeError, ValueError, IndexError):
                    continue
        try:
            if isinstance(data.get("archive"), dict):
                model.archive = HourlyArchive.from_dict(data["archive"])
        except (KeyError, ValueError, TypeError):
            model.archive = HourlyArchive()
        model._last_sample_ts = data.get("last_sample_ts")
        model._last_indoor_ts = data.get("last_indoor_ts", model._last_sample_ts)
        model._last_outdoor_ts = data.get("last_outdoor_ts", model._last_sample_ts)
        model.log = EpisodeLog.from_list(data.get("episodes"))
        params = _params_from_dict(data.get("params"))
        model._last_good = _params_from_dict(data.get("last_good"))
        model._params_fit_ts = data.get("params_fit_ts")
        hist: list[tuple[float, ZoneParams]] = []
        for item in data.get("history") or []:
            try:
                end, pd = item
                hp = _params_from_dict(pd)
                if hp is not None:
                    hist.append((float(end), hp))
            except (TypeError, ValueError):
                continue
        model._history = hist[-PARAM_HISTORY:]
        model._last_fit_ts = data.get("last_fit_ts")
        model._data_end_at_fit = data.get("data_end_at_fit")
        model._outdoor_ref = data.get("outdoor_ref")
        sc = data.get("seasonal_outdoor_c")
        try:
            sdays = {int(k): float(v) for k, v in data.get("seasonal_outdoor_days") or []}
        except (TypeError, ValueError):
            sdays = {}
        amp = data.get("seasonal_outdoor_amp")
        model._published = (
            params,
            (
                float(sc) if isinstance(sc, (int, float)) and math.isfinite(sc) else None,
                float(amp) if isinstance(amp, (int, float)) and math.isfinite(amp) else 0.0,
                sdays,
            ),
        )
        rolling = data.get("rolling")
        model._rolling = (
            {**empty_rolling(), **rolling} if isinstance(rolling, dict) else (empty_rolling())
        )
        try:
            off_h, nights = data.get("exposure") or (0.0, 0)
            model._exposure = (float(off_h), int(nights))
        except (TypeError, ValueError):
            model._exposure = (0.0, 0)
        model._heatups = int(data.get("heatups") or 0)
        model._was_ready = bool(data.get("was_ready", False))
        coasting = data.get("coasting") if isinstance(data.get("coasting"), dict) else {}
        model._legacy = LegacyCooling.from_dict(coasting.get("legacy"))
        clog: list[tuple[float, ZoneParams | None, LegacyCooling | None]] = []
        for item in coasting.get("log") or []:
            try:
                end, pd, ld = item
                clog.append((float(end), _params_from_dict(pd), LegacyCooling.from_dict(ld)))
            except (TypeError, ValueError):
                continue
        model._coast_log = clog[-COAST_LOG:]
        # without it the 0.5 model is refilled from the ring at the next fit
        with contextlib.suppress(KeyError, TypeError, ValueError):
            model._legacy_model = type(model._legacy_model).from_dict(
                coasting["model"], model._legacy_model.config
            )
        lts = coasting.get("legacy_ts")
        model._legacy_ts = float(lts) if isinstance(lts, (int, float)) else None
        choice = coasting.get("choice") if isinstance(coasting.get("choice"), dict) else {}
        model._coast_choice = {
            int(h): b for h, b in choice.items() if str(h).isdigit() and b in (LEGACY, MODEL)
        }
        model._summary = data.get("summary") or {}
        model.house = _house_from_dict(data.get("house"))
        model._solar_check = _solar_check_from(data.get("solar_check"))
        model._calibration = Calibration.from_log(
            model.log, model._last_fit_ts or model._last_sample_ts or 0.0
        )
        model._trim()
        return model


def _solar_check_from(raw: Any) -> tuple[float, float | None, str | None] | None:
    """The persisted solar check (absent in older documents, or unreadable: None)."""
    try:
        ts, gain, key = raw
        return (
            float(ts),
            None if gain is None else float(gain),
            None if key is None else str(key),
        )
    except (TypeError, ValueError):
        return None


__all__ = ["ZoneModel", "effective_scenario", "estimate_quantum", "lag_candidates"]
