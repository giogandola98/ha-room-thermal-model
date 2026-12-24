"""Thermal model contract shared by the Home Assistant glue and model implementations.

Pure standard-library Python: never import Home Assistant here or anywhere in
``rtm_core``. Only relative imports inside the package. All datetimes are timezone-aware.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from typing import Any

UNREACHABLE_MARGIN_K = 0.5  # an unreachable target becomes max reachable − this
LEAD_MAX_ITERATIONS = 10
LEAD_TOLERANCE_MINUTES = 0.5


@dataclass(frozen=True)
class ModelConfig:
    """Tunable parameters (mirrors the options flow)."""

    step_minutes: float = 5.0
    half_life_days: float = 21.0
    max_dead_time_minutes: float = 90.0
    max_gap_minutes: float = 15.0
    max_step_delta_k: float = 1.5
    history_days: float = 30.0
    # Outdoor temperature changes slowly and is often reported sparsely (weather entity):
    # its last value is carried forward for longer than indoor/effort values.
    outdoor_max_gap_minutes: float = 180.0
    # v1 (ZoneModel): emitter type of the zone (lag grid of the emitter search:
    # "radiator", "convector", "floor") and the pre-heat horizon cap in minutes (None =
    # 360, 720 for floor heating; spec §3.3)
    emitter_type: str = "radiator"
    max_preheat_minutes: float | None = None
    # retention of the hourly archive in days (option; spec §3: 730)
    archive_days: float = 730.0
    # how the outdoor sensor and the weather entity are combined when the model reads
    # them (spec §3.5): "sensor", "weather", "min" or "auto" (rtm_core.outdoor)
    outdoor_mode: str = "sensor"
    # main window direction of the zone (spec §3.5): one of the eight compass points
    # "n" … "nw" of rtm_core.solar.DIRECTIONS, None (or "none") = not set; the solar
    # proxy is then multiplied by the facade projection
    window_direction: str | None = None

    @classmethod
    def from_mapping(cls, data: Any) -> ModelConfig:
        """Config from a stored or dumped ``asdict`` mapping: keys this version does not
        know (or a value of the wrong kind) are dropped, so a document of another version
        still gives a config."""
        if not isinstance(data, dict):
            return cls()
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in data.items() if k in known}
        try:
            return cls(**kw)
        except (TypeError, ValueError):
            return cls()

    @property
    def preheat_cap_minutes(self) -> float:
        """Horizon cap of the pre-heat simulation (spec §3.3)."""
        if self.max_preheat_minutes is not None:
            return float(self.max_preheat_minutes)
        return 720.0 if self.emitter_type == "floor" else 360.0


# How far the pre-heat simulations look (v0.5 used 48 h too). ``preheat_cap_minutes``
# is not a horizon: it only limits the lead of preheat_start / preheat_now.
SIM_HORIZON_MINUTES = 48 * 60.0


@dataclass(frozen=True)
class Sample:
    """One observation, already resampled on the model grid by the caller or the model.

    ``effort`` is the heating effort in [0, 1] (None = unknown). ``outdoor_c`` may be None
    when no outdoor source is configured or the value is missing. ``excluded`` marks
    periods that must not be used for learning (e.g. climate unavailable). ``setpoint_c``
    is the climate target temperature at this instant (None when the climate has no
    ``temperature`` attribute); it lets the model detect a thermostatic valve throttling
    as "the room is close below its current setpoint" instead of "close to a run's top".
    ``neighbor_c`` is the mean temperature of the rooms next to this one (None when no
    neighbour sensor is configured or one of them has no value): the model learns how
    much heat the room exchanges with them instead of only with the outdoor air.
    ``outdoor_c`` is the raw outdoor sensor and ``weather_c`` the raw temperature of the
    weather entity (None when none is configured or it has no value): the ring stores
    both side by side and the outdoor mode combines them when the model reads them
    (:mod:`rtm_core.outdoor`), so changing the mode never rewrites the data.
    """

    ts: datetime
    indoor_c: float | None
    outdoor_c: float | None
    effort: float | None
    excluded: bool = False
    setpoint_c: float | None = None
    neighbor_c: float | None = None
    weather_c: float | None = None
    # the weather entity's ``cloud_coverage`` in % (None = not reported): the cloud
    # factor of the solar proxy (rtm_core.solar)
    cloud_pct: float | None = None
    # a window / door sensor of the zone reports open (None = none configured or unknown)
    window_open: bool | None = None


@dataclass(frozen=True)
class ForecastPoint:
    """Outdoor temperature forecast point (``cloud_pct``: the forecast ``cloud_coverage``
    in %, None when the weather entity gives none)."""

    ts: datetime
    outdoor_c: float
    cloud_pct: float | None = None


@dataclass(frozen=True)
class ThermalParameters:
    """Learnt parameters of the RC model."""

    heating_rate_k_per_h: float  # a
    loss_rate_per_h: float  # b (time constant = 1/b)
    gains_k_per_h: float  # c
    dead_time_minutes: float  # d
    reliable: bool = True  # False: implausible fit (no preheat, parameters not shown)
    # share of the losses going to the neighbouring rooms instead of outdoors (0..1)
    neighbor_weight: float = 0.0
    # emitter lag (time constant of the emitter, minutes); None = not modelled
    emitter_lag_minutes: float | None = None

    @property
    def time_constant_hours(self) -> float:
        return 1.0 / self.loss_rate_per_h if self.loss_rate_per_h > 0 else float("inf")


@dataclass
class PreheatEstimate:
    """Output of ``ThermalModel.preheat``."""

    minutes: float | None  # None when unreachable or model not usable
    reachable: bool
    target_c: float
    start_c: float | None
    outdoor_used_c: float | None  # effective (forecast-averaged) outdoor temperature
    max_reachable_c: float | None  # T_infinity at full effort, capped (max setpoint)
    reason: dict[str, Any] = field(default_factory=dict)
    # ``minutes`` is the central estimate, corrected on real heat-ups (valve band, burner
    # cycling), or the requested quantile; these are the full-power value and quantiles
    minutes_full_power: float | None = None
    minutes_p50: float | None = None
    minutes_p80: float | None = None
    # v1: calibrated p90, the house scenario used and the minutes under each scenario
    # (None without a companion node: nothing to choose), and a confidence word
    # ("high" = ready, "medium" = provisional, "low" otherwise)
    minutes_p90: float | None = None
    minutes_alone: float | None = None
    minutes_together: float | None = None
    scenario: str | None = None
    confidence: str | None = None


@dataclass
class QualityReport:
    """How well the model knows this zone."""

    maturity: float  # 0..1
    samples: int
    heating_hours: float
    cooling_hours: float
    rmse_c: float | None  # 60-min-ahead simulated forecast RMSE
    baseline_rmse_c: float | None  # persistence baseline RMSE
    duration_mae_minutes: float | None  # observed heat-up episodes
    episodes: int = 0
    rmse_4h_c: float | None = None  # 4-h-ahead simulated forecast RMSE
    baseline_rmse_4h_c: float | None = None
    episode_bias_minutes: float | None = None  # corrected preheat − measured, leave-one-out
    p80_coverage: float | None = None  # share of real heat-ups done within the p80


class ThermalModel(ABC):
    """Abstract per-zone thermal model.

    Lifecycle used by the integration:
      1. ``load_history`` on bootstrap / retrain (raw samples, any spacing; the model
         resamples to its grid). ``replace=False`` merges with what is already stored
         (the history wins where it has data).
      2. ``add_sample`` for every live observation (any spacing).
      3. ``fit_due`` / ``fit`` periodically (fit is CPU work: caller runs it in an executor).
      4. ``preheat`` / ``coast`` / ``parameters`` / ``quality`` (pure, cheap).
      5. ``to_dict`` / ``from_dict`` (JSON-safe) for persistence.
    """

    @abstractmethod
    def load_history(self, samples: Iterable[Sample], replace: bool = False) -> None:
        """Ingest historical samples."""

    @abstractmethod
    def add_sample(self, sample: Sample) -> None:
        """Ingest one live sample (cheap)."""

    @abstractmethod
    def fit_due(self, now: datetime) -> bool:
        """True when a refit is worthwhile (new data since last fit, ≥ 1 h)."""

    @abstractmethod
    def fit(self, now: datetime) -> dict[str, Any]:
        """Refit parameters and quality; returns a short summary. CPU-bound."""

    @abstractmethod
    def parameters(self) -> ThermalParameters | None:
        """Current parameters, or None before the first successful fit."""

    @abstractmethod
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
        """Minutes of heating (starting now at full effort) to reach ``target_c``.

        ``max_c`` caps the maximum reachable temperature (e.g. the climate's
        ``max_temp``); the model applies its own default ceiling when None. ``minutes`` is
        the central estimate, or the ``quantile`` (e.g. 0.8: done in time 4 times out of
        5) when given. ``scenario``: the house scenario (``together`` / ``alone``;
        ``auto`` = the model's choice); models without a companion node ignore it.
        """

    @abstractmethod
    def coast(
        self,
        now: datetime,
        start_c: float,
        minutes: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
        floor_c: float | None = None,
    ) -> float | None:
        """Predicted temperature after ``minutes`` without heating.

        ``floor_c``: the thermostat holds this setpoint (a setback), so the room does not
        cool below it. None when the model is not usable (not fitted, unreliable).
        """

    def coast_band(
        self,
        now: datetime,
        minutes: float,
        outdoor_c: float | None,
        forecast: Sequence[ForecastPoint] = (),
    ) -> float | None:
        """Half-width (K) of the band around :meth:`coast` ``minutes`` ahead; ``None``
        when the model has none (this default)."""
        return None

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
        """Temperature at ``arrival`` with full heating from ``start_min`` minutes from
        now; ``None`` when the model cannot simulate it (this default)."""
        return None

    def heat_hours(self) -> Any:
        """The zone's hourly emitter state as ``(n, 2)`` rows ``(hour start, q)`` for its
        siblings' house signal; ``None`` when the model keeps none (this default)."""
        return None

    def roll_up(self) -> int:
        """Move the complete hours of the fine data into the long-term archive (hourly,
        idempotent per hour). Returns the number of archive hours written; models
        without an archive return 0."""
        return 0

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
        max_iterations: int = LEAD_MAX_ITERATIONS,
        tolerance_minutes: float = LEAD_TOLERANCE_MINUTES,
    ) -> float | None:
        """Latest start of full heating, in minutes from ``now``, that still has the room
        at ``target_c`` at ``arrival``; ``None`` when no start can be determined (no
        outdoor data, unreliable model). ``arrival − start`` is the lead (the heat-up
        time): a start ≤ 0 means it should already have started, ``−x`` = ``x`` minutes
        ago (the lead is then the full heat-up from now, as in v0.5).

        The room coasts until the start, not below ``floor_c`` (a setback the thermostat
        holds). An unreachable target is replaced by the maximum reachable temperature
        minus ``margin_k``. ``quantile`` selects the duration quantile (None = central).

        This default works on any model through :meth:`preheat` and :meth:`coast` (the
        v0.5 fixed point: lead → start temperature after coasting → new duration, at
        most ``max_iterations``, until it moves less than ``tolerance_minutes``).
        :class:`rtm_core.model.ZoneModel` overrides it with the forward simulator (and
        has no such arguments); the default is kept for models without a simulator, the
        integration tests' ``FakeModel``.
        """
        total = (arrival - now).total_seconds() / 60.0
        estimate = self.preheat(
            now, start_c, target_c, outdoor_c, forecast, max_c, scenario=scenario
        )
        goal = target_c
        if estimate.minutes is None:
            if (
                estimate.reachable
                or estimate.reason.get("status") in ("no_outdoor", "unreliable")
                or estimate.max_reachable_c is None
            ):
                return None
            goal = estimate.max_reachable_c - margin_k
            estimate = self.preheat(
                now, start_c, goal, outdoor_c, forecast, max_c, scenario=scenario
            )
            if estimate.minutes is None:
                return 0.0  # already near the maximum: start now
        if quantile is not None:
            estimate = self.preheat(
                now, start_c, goal, outdoor_c, forecast, max_c, quantile, scenario
            )
            if estimate.minutes is None:
                return None
        assert estimate.minutes is not None
        lead = max(0.0, estimate.minutes)
        # From a future start the forecast describes the outdoor temperature; the value
        # measured now would wrongly anchor the curve there.
        future_outdoor = None if any(p.outdoor_c is not None for p in forecast) else outdoor_c
        for _ in range(max_iterations):
            wait = total - lead
            if wait <= 0:
                break
            t_start = self.coast(now, start_c, wait, outdoor_c, forecast, floor_c=floor_c)
            if t_start is None:
                break
            nxt = self.preheat(
                now + timedelta(minutes=wait),
                t_start,
                goal,
                future_outdoor,
                forecast,
                max_c,
                quantile=quantile,
            ).minutes
            if nxt is None:
                break
            converged = abs(nxt - lead) < tolerance_minutes
            lead = nxt
            if converged:
                break
        return total - lead

    def hold_cost(self, target_c: float, outdoor_c: float | None) -> tuple[float, float] | None:
        """(K/h lost while holding ``target_c``, share of full power needed) or None."""
        return None

    @abstractmethod
    def quality(self) -> QualityReport:
        """Return the quality / maturity report."""

    def status(self, now: datetime | None = None) -> str:
        """The zone's status, one of :class:`rtm_core.evaluate.Status` (spec §3.6).
        Default for models without the v1 evidence: ``learning`` without reliable
        parameters, else ``provisional``."""
        p = self.parameters()
        return "learning" if p is None or not p.reliable else "provisional"

    def status_reasons(self) -> tuple[str, ...]:
        """Why the parameters are limited (e.g. ``no_heating_contrast``); default none."""
        return ()

    def heat_signal_check(self, now: datetime | None = None) -> dict[str, Any] | None:
        """The heat signal over the last 14 days (``never_on`` among the keys); None when
        the model keeps no such data."""
        return None

    def window_suspected(self) -> bool | None:
        """A suspected window opening now; None when unknown."""
        return None

    @abstractmethod
    def reset(self) -> None:
        """Forget everything learnt."""

    def fill_neighbor(
        self, points: Sequence[tuple[float, float]], before_ts: float, max_gap_s: float = 7200.0
    ) -> int:
        """Fill old missing neighbour values from coarse points; default: nothing stored."""
        return 0

    def reset_parameters(self) -> None:
        """Forget the learnt parameters but keep the data (default: forget everything)."""
        self.reset()

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable state."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict[str, Any], config: ModelConfig) -> ThermalModel:
        """Restore from ``to_dict`` output."""
