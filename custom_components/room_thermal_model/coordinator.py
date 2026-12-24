"""Per-zone coordinator: live samples, periodic fit, preheat estimate, persistence.

Concurrency rules:

* the model is never used concurrently: every model call holds ``self._lock``. Cheap
  calls (``add_sample``, ``fit_due``) run in the event loop; CPU work (``fit``,
  ``load_history``, the predictions, ``roll_up``, ``to_dict``, ``from_dict``,
  ``reset``) runs in the executor while the lock is held. A cancelled caller (an update
  or a retrain cancelled at unload) keeps the lock until its executor job has finished,
  so two jobs never touch the model at once;
* the lock is held only around model calls (never around recorder reads or service
  calls such as the weather forecast);
* live samples are queued by state listeners (callbacks) and flushed into the model by
  one task under the lock, so a running fit only delays them.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import reduce
from typing import Any

import numpy as np
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import (
    CALLBACK_TYPE,
    CoreState,
    Event,
    EventStateChangedData,
    HomeAssistant,
    State,
    callback,
)
from homeassistant.exceptions import ConfigEntryError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.event import (
    async_call_later,
    async_track_point_in_utc_time,
    async_track_state_change_event,
    async_track_time_interval,
    async_track_utc_time_change,
)
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .adapters import Adapter, AdapterCache
from .const import (
    ADAPTER_MERGE_VERSION,
    ARCHIVE_SAVE_DELAY_SECONDS,
    ARCHIVE_SAVE_MARGIN_SECONDS,
    ARRIVAL_MISSING_UPDATES,
    BACKFILL_DAYS,
    BACKUP_KEEP_HOURS,
    CONF_ARCHIVE_DAYS,
    CONF_ARRIVAL_HOLD_MINUTES,
    CONF_HALF_LIFE_DAYS,
    CONF_HISTORY_DAYS,
    CONF_HOUSE_SCENARIO,
    CONF_LEAD_QUANTILE,
    CONF_MAX_PREHEAT_MINUTES,
    CONF_MAX_SENSOR_AGE_MINUTES,
    CONF_PREHEAT_PRESET,
    CONF_TARGET_ENTITY,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_UPDATE_INTERVAL_MINUTES,
    CONF_ZONE_NAME,
    DEFAULT_ARCHIVE_DAYS,
    DEFAULT_ARRIVAL_HOLD_MINUTES,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_HISTORY_DAYS,
    DEFAULT_HOUSE_SCENARIO,
    DEFAULT_LEAD_QUANTILE,
    DEFAULT_MAX_SENSOR_AGE_MINUTES,
    DEFAULT_PREHEAT_PRESET,
    DEFAULT_TARGET_MODE,
    DEFAULT_TARGET_TEMPERATURE,
    DEFAULT_UPDATE_INTERVAL_MINUTES,
    DOMAIN,
    HISTORY_MERGE_VERSION,
    ISSUE_AFTER_HOURS,
    ISSUE_HEAT_SIGNAL_NEVER_ON,
    ISSUE_INPUT_MISSING,
    ISSUE_SETPOINT_BELOW_CURRENT,
    ISSUE_STORAGE_NEWER_VERSION,
    OUTDOOR_MODE_AUTO,
    PREHEAT_HOLD_MINUTES,
    REASON_SIBLING_UNAVAILABLE,
    SAMPLE_DEBOUNCE_S,
    SAMPLE_INTERVAL_MINUTES,
    SAVE_DELAY_SECONDS,
    SIBLING_FIT_DELAY_S,
    SIBLING_UNAVAILABLE_S,
    SNAPSHOT_MIN_INTERVAL_S,
    STATUS_AT_TARGET,
    STATUS_BEYOND_HORIZON,
    STATUS_LEARNING,
    STATUS_NO_OUTDOOR,
    STATUS_NO_TEMPERATURE,
    STATUS_OK,
    STATUS_SETPOINT_BELOW_CURRENT,
    STATUS_UNHEATED,
    STATUS_UNREACHABLE,
    STATUS_UNRELIABLE,
    TARGET_MODE_CLIMATE,
    TARGET_MODE_CLIMATE_PRESET,
    TARGET_MODE_ENTITY,
)
from .forecast import WeatherForecast
from .history import (
    StatisticsReadError,
    async_load_neighbor_offsets,
    async_load_neighbor_statistics,
    async_load_statistics_rows,
    async_load_zone_history,
)
from .inputs import (
    INVALID_STATES,
    WINDOW_TOKEN,
    GapTracker,
    ZoneInputs,
    build_sample,
    climate_max_temp,
    climate_preset_temperature,
    climate_target,
    entity_celsius,
)
from .registry import async_get_registry, same_arrival
from .repairs import (
    async_update_heat_signal_issue,
    async_update_input_issues,
    async_update_sun_exposure_issue,
)
from .rtm_core import ZoneModel, create_model
from .rtm_core.archive import HourlyArchive
from .rtm_core.base import (
    UNREACHABLE_MARGIN_K,
    ForecastPoint,
    ModelConfig,
    PreheatEstimate,
    QualityReport,
    Sample,
    ThermalModel,
    ThermalParameters,
)
from .rtm_core.evaluate import Status
from .rtm_core.model import LOW_CONFIDENCE_MINUTES
from .rtm_core.outdoor import OutdoorCalibration, effective_outdoor
from .rtm_core.sun import elevation_deg
from .storage import (
    ARCHIVE_SCHEMA,
    STORAGE_SCHEMA,
    RTMStorage,
    StorageNewerVersionError,
    StoredData,
)

_LOGGER = logging.getLogger(__name__)

type RTMConfigEntry = ConfigEntry[RTMCoordinator]

MODEL_ERRORS = (ArithmeticError, KeyError, TypeError, ValueError)
# heat_signal_never_on check (see RTMCoordinator._heat_check_mode)
HEAT_CHECK_RUN, HEAT_CHECK_HOLD, HEAT_CHECK_SKIP = "run", "hold", "skip"
# the house signal could not be built (a heated sibling not loaded, no common hour): the
# model's signal is left as it is (never set: unset, the companion node is not fitted)
KEEP_SIGNAL = object()
_GATHER = object()  # _async_fit_if_due: gather the house signal itself


def signal_hash(signal: np.ndarray | None) -> str | None:
    """A digest of a house signal (``None``: unset), to tell an unchanged one."""
    if signal is None:
        return None
    arr = np.ascontiguousarray(signal, dtype=float)
    return hashlib.sha1(repr(arr.shape).encode() + arr.tobytes()).hexdigest()


def combine_house_signal(parts: list[np.ndarray]) -> np.ndarray | None:
    """The house signal of the heated siblings (Task 6.2 contract): the mean of their
    raw hourly ``q`` (``(n, 2)`` rows ``(hour start, q)``, unscaled) over the hours every
    one of them has (an hour one of them lacks is unknown, never 0). ``None`` when no
    hour is common."""
    clean: list[np.ndarray] = []
    for part in parts:
        arr = np.asarray(part, dtype=float).reshape(-1, 2)
        arr = arr[np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])]
        _, first = np.unique(arr[:, 0], return_index=True)
        clean.append(arr[first])
    if not clean:
        return None
    common = reduce(np.intersect1d, [c[:, 0] for c in clean])
    if not len(common):
        return None
    q = np.mean([c[np.searchsorted(c[:, 0], common), 1] for c in clean], axis=0)
    return np.column_stack([common, q])


@dataclass
class ZoneData:
    """Result of one update (read by entities)."""

    updated_at: datetime
    indoor_c: float | None
    outdoor_c: float | None
    effort: float | None
    target_c: float
    target_source: str  # "fixed" / "climate" (falls back to fixed without a climate target)
    status: str
    preheat: PreheatEstimate | None
    parameters: ThermalParameters | None
    quality: QualityReport
    forecast_used: bool = False
    forecast_type: str | None = None
    arrival: datetime | None = None  # valid future arrival only
    preheat_start: datetime | None = None
    coast_c: float | None = None  # temperature at arrival without heating
    floor_c: float | None = None  # setback setpoint the room does not coast below
    latched: bool = False  # preheat_now held on (hysteresis)
    arrival_at_latch: datetime | None = None  # arrival when preheat_now latched
    hold_until: datetime | None = None  # latched: off at this time (arrival passed)
    lead_minutes: float | None = None
    lead_quantile: float | None = None
    hold_cost: tuple[float, float] | None = None  # (K/h lost holding the target, duty)
    last_fit: datetime | None = None
    # v1 (spec §3.6–3.7): the model status (one of rtm_core.evaluate.Status), why the
    # parameters are limited, the inputs gone from the entity registry, the heat-signal
    # check of the last 14 days, the outdoor sources and the window diagnostic
    model_status: str = "learning"
    status_reasons: tuple[str, ...] = ()
    missing_inputs: tuple[str, ...] = ()
    heat_signal: dict[str, Any] | None = None
    outdoor_sensor_c: float | None = None
    outdoor_weather_c: float | None = None
    # the outdoor calibration (spec §3.5): night offset sensor − weather, sun excess and
    # exposure of the outdoor sensor (None without an outdoor sensor)
    outdoor_offset_k: float | None = None
    sun_excess_k: float | None = None
    sun_exposed: bool | None = None
    window_suspected: bool | None = None
    # v1 (Task 6.3, spec §3.3/§3.7): the p10–p90 band of the arrival temperature, the
    # arrival temperature with the planned pre-heat, an arrival beyond 24 h, and the
    # house scenario requested from the model (the option, ``auto`` resolved)
    coast_low_c: float | None = None
    coast_high_c: float | None = None
    with_preheat_c: float | None = None
    low_confidence: bool | None = None
    scenario_requested: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        """True when the model has learnt parameters."""
        return self.parameters is not None

    @property
    def preheat_minutes(self) -> float | None:
        """Minutes of heating needed (None when unknown or unreachable)."""
        return self.preheat.minutes if self.preheat is not None else None

    def preheat_now(self, now: datetime) -> bool | None:
        """On from the preheat start until the arrival; unknown without a start.

        Once on it is held (``latched``), so it neither drops when the room reaches the
        target early nor flickers while heating, nor on a single update without arrival.
        After the arrival time it stays on until ``hold_until`` (``arrival_hold_minutes``,
        nobody arrived yet). The coordinator releases the latch (see :class:`Latch`).
        """
        if self.latched:
            return self.hold_until is None or now < self.hold_until
        if self.arrival is None or self.arrival <= now:
            return False
        if self.preheat_start is None:
            return None
        return now >= self.preheat_start


@dataclass
class Latch:
    """State of a latched ``preheat_now`` (persisted: it survives a restart).

    Released when the arrival moves later than ``arrival_at_latch`` by more than
    ``PREHEAT_HOLD_MINUTES`` (cumulative, so an estimate that keeps slipping cannot hold
    it for hours), when the arrival is missing for more than ``ARRIVAL_MISSING_UPDATES``
    updates before its time (someone arrived, the estimate was withdrawn), or
    ``arrival_hold_minutes`` after the last known arrival time has passed.
    """

    arrival_at_latch: datetime
    last_arrival: datetime
    missing: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "arrival_at_latch": self.arrival_at_latch.isoformat(),
            "last_arrival": self.last_arrival.isoformat(),
            "missing": self.missing,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Latch | None:
        if not isinstance(data, dict):
            return None
        at = _parse_dt(data.get("arrival_at_latch"))
        last = _parse_dt(data.get("last_arrival")) or at
        if at is None or last is None:
            return None
        return cls(at, last, int(data.get("missing") or 0))

    def update(self, arrival: datetime | None, now: datetime, hold: timedelta) -> bool:
        """Advance with the current arrival; False when the latch is released."""
        if arrival is not None:
            self.missing = 0
            self.last_arrival = arrival
            return arrival <= self.arrival_at_latch + timedelta(minutes=PREHEAT_HOLD_MINUTES)
        if now < self.last_arrival:
            self.missing += 1
            return self.missing <= ARRIVAL_MISSING_UPDATES
        return now < self.last_arrival + hold


def parse_arrival(state: State | None, now: datetime) -> datetime | None:
    """Arrival timestamp from a timestamp sensor, only when valid and in the future."""
    if state is None or state.state in INVALID_STATES:
        return None
    parsed = dt_util.parse_datetime(state.state)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt_util.get_default_time_zone())
    parsed = dt_util.as_utc(parsed)
    return parsed if parsed > now else None


def _parse_dt(value: Any) -> datetime | None:
    return dt_util.parse_datetime(value) if isinstance(value, str) and value else None


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class RTMCoordinator(DataUpdateCoordinator[ZoneData]):
    """Coordinate one zone (one config entry)."""

    config_entry: RTMConfigEntry

    def __init__(self, hass: HomeAssistant, entry: RTMConfigEntry) -> None:
        """Initialize the coordinator."""
        options = entry.options
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=f"{DOMAIN}_{entry.entry_id}",
            update_interval=timedelta(
                minutes=float(
                    options.get(CONF_UPDATE_INTERVAL_MINUTES, DEFAULT_UPDATE_INTERVAL_MINUTES)
                )
            ),
        )
        self.zone_name: str = str(entry.data.get(CONF_ZONE_NAME) or entry.title)
        self.inputs = ZoneInputs.from_data(entry.data)
        self.target_mode: str = options.get(CONF_TARGET_MODE, DEFAULT_TARGET_MODE)
        self.fixed_target: float = float(
            options.get(CONF_TARGET_TEMPERATURE, DEFAULT_TARGET_TEMPERATURE)
        )
        self.history_days: float = float(options.get(CONF_HISTORY_DAYS, DEFAULT_HISTORY_DAYS))
        self.arrival_hold = timedelta(
            minutes=float(options.get(CONF_ARRIVAL_HOLD_MINUTES, DEFAULT_ARRIVAL_HOLD_MINUTES))
        )
        self.latch: Latch | None = None
        self.preheat_preset: str = str(
            options.get(CONF_PREHEAT_PRESET) or DEFAULT_PREHEAT_PRESET
        ).strip()
        self.target_entity: str | None = options.get(CONF_TARGET_ENTITY) or None
        self.max_age = timedelta(
            minutes=float(options.get(CONF_MAX_SENSOR_AGE_MINUTES, DEFAULT_MAX_SENSOR_AGE_MINUTES))
        )
        self._gap_entities = frozenset(
            e for e in (self.inputs.indoor_entity, *self.inputs.neighbor_sensors) if e
        )
        # the heat-signal adapter, resolved once the climate is valid (state restored
        # from the store in _async_setup)
        self.adapters = AdapterCache(self.inputs)
        self.house_scenario: str = str(
            options.get(CONF_HOUSE_SCENARIO)
            or entry.data.get(CONF_HOUSE_SCENARIO)
            or DEFAULT_HOUSE_SCENARIO
        )
        self.gaps = GapTracker()  # learnt reporting interval of the indoor / neighbour sensors
        # neighbour offsets (30-day mean minus the all-valid mean): persisted and rebuilt
        # from the long-term statistics, so a restart never resets them
        self.neighbor_offsets: dict[str, float] = {}
        self._offsets_at: datetime | None = None
        self.lead_quantile: float = float(options.get(CONF_LEAD_QUANTILE, DEFAULT_LEAD_QUANTILE))
        self._below_since: datetime | None = None  # setpoint_below_current with arrival
        # input_missing: inputs gone from the entity registry (checked once HA runs)
        self.missing_inputs: tuple[str, ...] = ()
        # heat_signal_never_on: checked once per hour (the archive changes hourly)
        self._heat_check_hour: int | None = None
        self.heat_signal: dict[str, Any] | None = None
        self.model_config = ModelConfig(
            step_minutes=float(SAMPLE_INTERVAL_MINUTES),
            half_life_days=float(options.get(CONF_HALF_LIFE_DAYS, DEFAULT_HALF_LIFE_DAYS)),
            history_days=self.history_days,
            max_preheat_minutes=_float_or_none(options.get(CONF_MAX_PREHEAT_MINUTES)),
            emitter_type=self.inputs.emitter_type,
            archive_days=float(options.get(CONF_ARCHIVE_DAYS) or DEFAULT_ARCHIVE_DAYS),
            outdoor_mode=self.inputs.outdoor_mode,
            window_direction=self.inputs.window_direction,
        )
        self.model: ThermalModel = create_model(self.model_config)
        self._set_site()
        # the live night offset and sun exposure of the outdoor sensor (spec §3.5),
        # persisted with the zone; the longitude only places the solar day
        self.outdoor_cal = OutdoorCalibration(hass.config.longitude)
        self.forecast: WeatherForecast | None = (
            WeatherForecast(hass, self.inputs.weather) if self.inputs.weather else None
        )
        self.storage = RTMStorage(hass, entry.entry_id)
        self.snapshot: dict[str, Any] | None = None  # model state without the archive
        self.archive_snapshot: StoredData | None = None  # the archive store document
        self._archive_save_at: datetime | None = None
        self.backfill_end_ts: float | None = None
        self.v1_backup_at: datetime | None = None
        self.backup_ok_hours: int | None = None  # good hourly runs since the upgrade
        self._hourly_task: asyncio.Task[None] | None = None
        self._store_extra: dict[str, Any] = {}  # keys of a newer 2.x minor, kept
        self.last_fit: datetime | None = None
        self.last_fit_summary: dict[str, Any] | None = None
        self.bootstrapped = False
        self.bootstrapping = False
        # a bootstrap or history merge is scheduled or running: it fits when it is done,
        # so the refreshes before do not (Phase 4 review M6: two full fits in a row at
        # the first start after an upgrade)
        self._retrain_pending = False
        self.history_merged = 0
        self._sample_at: dict[str, datetime] = {}  # last state-change sample per entity
        self._last_sample_at: datetime | None = None
        self._deferred: dict[str, CALLBACK_TYPE] = {}
        self._lock = asyncio.Lock()
        self._retrain_lock = asyncio.Lock()
        self._pending: list[Sample] = []
        self._flush_task: asyncio.Task[None] | None = None
        self._dirty = False
        self._snapshot_at: datetime | None = None
        self._save_scheduled_at: datetime | None = None
        self._unsubs: list[CALLBACK_TYPE] = []
        self._unsub_stop: CALLBACK_TYPE | None = None
        self._unsub_timers: list[CALLBACK_TYPE] = []
        self._unloading = False
        # house scenarios: the debounced refit after a sibling registered, and since when
        # a configured heated sibling is not loaded (status reason sibling_unavailable)
        self._sibling_fit_unsub: CALLBACK_TYPE | None = None
        self._sibling_missing_since: datetime | None = None
        self._sibling_missing_logged = False
        self._signal_hash: str | None = None  # of the house signal last set in the model

    # ------------------------------------------------------------------ helpers

    @property
    def system_unit(self) -> str:
        """Temperature unit of climate attributes."""
        return self.hass.config.units.temperature_unit

    def _states(self) -> dict[str, State | None]:
        return {e: self.hass.states.get(e) for e in self.inputs.state_entities}

    def _climate_state(self) -> State | None:
        return self.hass.states.get(self.inputs.climate) if self.inputs.climate else None

    @property
    def adapter(self) -> Adapter:
        """The zone's heat-signal adapter (resolved from the current states if needed)."""
        return self.adapters.get(self._states())

    def current_sample(self, ts: datetime | None = None) -> Sample:
        """Sample built from the current states of the inputs."""
        states = self._states()
        return build_sample(
            self.inputs,
            states,
            ts or dt_util.utcnow(),
            self.system_unit,
            self.max_age,
            self.gaps,
            self.neighbor_offsets,
            self.adapters.get(states),
        )

    async def _async_model_job(self, func: Any, *args: Any) -> Any:
        """Run one CPU-bound model call in the executor under the lock."""
        async with self._lock:
            return await self._async_locked_job(func, *args)

    async def _async_locked_job(self, func: Any, *args: Any) -> Any:
        """Run ``func`` in the executor; the caller holds ``self._lock``.

        The executor job cannot be stopped: when the calling task is cancelled, this
        still waits for the job to finish before the cancellation goes on (and the lock
        is released), so no other model call starts while it touches the model.
        """
        job = self.hass.async_add_executor_job(func, *args)
        cancelled = False
        while not job.done():
            try:
                await asyncio.shield(job)
            except asyncio.CancelledError:
                cancelled = True  # the caller was cancelled: wait for the job first
            except BaseException:  # noqa: BLE001 - the job's own error, raised below
                break
        if cancelled:
            raise asyncio.CancelledError
        return job.result()

    # ------------------------------------------------------------------ setup

    async def _async_setup(self) -> None:
        """Restore the stored model, subscribe, schedule the bootstrap."""
        self.config_entry.async_on_unload(self._async_unsubscribe)
        issue_id = f"{ISSUE_STORAGE_NEWER_VERSION}_{self.config_entry.entry_id}"
        try:
            stored, archive = await self.storage.async_load()
        except StorageNewerVersionError as err:
            # downgrade guard (Review Focus 5): never read it as ours, never overwrite it
            _LOGGER.error("Stored data of %s is from a newer release: %s", self.zone_name, err)
            ir.async_create_issue(
                self.hass,
                DOMAIN,
                issue_id,
                is_fixable=False,
                is_persistent=False,
                severity=ir.IssueSeverity.ERROR,
                translation_key=ISSUE_STORAGE_NEWER_VERSION,
                translation_placeholders={"zone": self.zone_name, "file": err.key},
            )
            raise ConfigEntryError(
                translation_domain=DOMAIN,
                translation_key=ISSUE_STORAGE_NEWER_VERSION,
                translation_placeholders={"zone": self.zone_name, "file": err.key},
            ) from err
        ir.async_delete_issue(self.hass, DOMAIN, issue_id)
        self._store_extra = {k: v for k, v in stored.items() if k not in self._store_data()}
        self.backfill_end_ts = _float_or_none(stored.get("backfill_end_ts"))
        self._restore_neighbor_offsets(stored.get("neighbor_offsets"))
        # the learnt reporting gaps: a restart keeps the adaptive staleness (README)
        self.gaps = GapTracker.from_dict(stored.get("gaps"), self._gap_entities)
        self.adapters = AdapterCache(self.inputs, stored.get("adapter"))
        self.v1_backup_at = _parse_dt(stored.get("v1_backup_at"))
        ok = stored.get("backup_ok_hours")
        self.backup_ok_hours = ok if isinstance(ok, int) and not isinstance(ok, bool) else None
        model_data = stored.get("model")
        if isinstance(model_data, dict) and archive is not None:
            # the model state as ZoneModel.from_dict reads it: main + archive store
            model_data = {**model_data, "archive": archive["archive"]}
        self.outdoor_cal = OutdoorCalibration.from_dict(
            stored.get("outdoor_calibration"), self.hass.config.longitude
        )
        stored_inputs = stored.get("inputs")
        current_inputs = self.inputs.signature
        learnt_window = stored.get("inputs_window")
        if not isinstance(learnt_window, str):
            # stored before the window direction joined the signature (0.6.0b0 kept it in
            # the entry, but the model did not use it): the stored parameters did not
            # depend on it, so an upgrade adopts the current direction without a reset
            current_inputs = [x for x in current_inputs if not x.startswith(WINDOW_TOKEN)]
        elif (
            learnt_window
            and isinstance(stored_inputs, list)
            and not any(str(x).startswith(WINDOW_TOKEN) for x in stored_inputs)
        ):
            # the key is the direction the parameters were learnt with; a signature
            # without the token was rewritten by an older core after a downgrade (it
            # carries unknown keys): the direction is the key's
            stored_inputs = [*stored_inputs, f"{WINDOW_TOKEN}{learnt_window}"]
        inputs_changed = stored_inputs is not None and stored_inputs != current_inputs
        # (an outdoor-source change keeps the stored outdoor columns: they hold the raw
        # sensor and weather, the outdoor mode is applied when the model reads them)
        # neighbour sensors: rebuild their column of older data from long-term statistics
        backfill_neighbors = inputs_changed and bool(self.inputs.neighbor_sensors)
        if isinstance(model_data, dict) and model_data:
            try:
                self.model = await self.hass.async_add_executor_job(
                    type(self.model).from_dict, model_data, self.model_config
                )
            except MODEL_ERRORS as err:
                _LOGGER.warning("Discarding unreadable model of %s: %s", self.zone_name, err)
            else:
                self._set_site()
                self.snapshot = stored.get("model")
                self.archive_snapshot = archive
        if self.snapshot is None and archive is not None and isinstance(self.model, ZoneModel):
            # no model restored (none stored, empty, unreadable): the zone starts afresh,
            # the archived hours stay (the next snapshot must not write an empty archive)
            try:
                self.model.archive = await self.hass.async_add_executor_job(
                    HourlyArchive.from_dict, archive["archive"]
                )
            except MODEL_ERRORS:
                _LOGGER.warning("Discarding unreadable archive of %s", self.zone_name)
        self.last_fit = _parse_dt(stored.get("last_fit"))
        self.bootstrapped = bool(stored.get("bootstrapped")) and self.snapshot is not None
        self.history_merged = int(stored.get("history_merged") or 0)
        # an unheated zone never pre-heats: a stored latch is dropped
        self.latch = (
            Latch.from_dict(stored.get("latch"))
            if self.inputs.arrival_sensor and not self.inputs.unheated
            else None
        )
        if self.latch is None and stored.get("latch"):
            self._dirty = True
        if inputs_changed and self.snapshot is not None:
            # the data stays (and the recorder history of the new inputs is merged over
            # it below); only the parameters learnt from the old inputs are dropped
            _LOGGER.info(
                "Inputs of %s changed since the model was learnt: refitting its parameters",
                self.zone_name,
            )
            await self._async_model_job(self.model.reset_parameters)
            self.last_fit = None
            self.history_merged = 0
            self._dirty = True
        # the companion node's house signal, once the model is restored (Task 6.2
        # contract: set at setup, then before every fit)
        signal = await self._async_house_signal()
        if signal is not KEEP_SIGNAL:
            await self._async_model_job(self._set_signal, signal)
        self._async_subscribe()
        # a bootstrap or a history merge reads the offsets itself first: only one read
        retrain_scheduled = not self.bootstrapped or self.history_merged < HISTORY_MERGE_VERSION
        if (
            len(self.inputs.neighbor_sensors) > 1
            and not self.neighbor_offsets
            and not retrain_scheduled
        ):
            self.config_entry.async_create_background_task(
                self.hass, self._async_refresh_neighbor_offsets(), f"{DOMAIN}_nb_offsets"
            )
        self._queue_sample(dt_util.utcnow())
        if not self.bootstrapped:
            self.bootstrapping = True
            self._retrain_pending = True
            self.config_entry.async_create_background_task(
                self.hass, self.async_retrain(bootstrap=True), f"{DOMAIN}_bootstrap"
            )
        elif self.history_merged < HISTORY_MERGE_VERSION:
            # data merged before the adapters learnt their signal through hvac_action
            # (VTherm): re-merged through the adapter, then refitted once without the
            # 20 %/day limit (rows older than the recorder keep their old effort)
            # (after an input change the parameters are reset anyway: a normal refit)
            free_refit = (
                not inputs_changed
                and self.history_merged < ADAPTER_MERGE_VERSION
                and self.snapshot is not None
            )
            # one-off merge of the recorder history after an upgrade (fills the setpoint
            # column of old data) or an input change; a pending statistics back-fill
            # (after the v0.5 upgrade) runs inside it
            self._retrain_pending = True
            self.config_entry.async_create_background_task(
                self.hass,
                self.async_retrain(
                    backfill_neighbors=backfill_neighbors,
                    free_refit=free_refit,
                ),
                f"{DOMAIN}_history_merge",
            )
        elif self.backfill_end_ts is not None:
            self.config_entry.async_create_background_task(
                self.hass, self.async_backfill_statistics(), f"{DOMAIN}_backfill"
            )

    def _restore_neighbor_offsets(self, raw: Any) -> None:
        """Stored offsets of the current neighbour sensors (anything else is dropped)."""
        self.neighbor_offsets = {}
        if not isinstance(raw, dict):
            return
        for entity in self.inputs.neighbor_sensors:
            value = _float_or_none(raw.get(entity))
            if value is not None:
                self.neighbor_offsets[entity] = value

    async def _async_refresh_neighbor_offsets(self, max_age: timedelta | None = None) -> None:
        """Recompute the neighbour offsets from the last 30 days of statistics (at most
        every ``max_age``; a failed or empty read keeps the stored ones)."""
        now = dt_util.utcnow()
        if (
            len(self.inputs.neighbor_sensors) < 2
            or self._unloading
            or (
                max_age is not None
                and self._offsets_at is not None
                and now - self._offsets_at < max_age
            )
        ):
            return
        offsets = await async_load_neighbor_offsets(
            self.hass, self.inputs, now, self.neighbor_offsets
        )
        if offsets is None:
            return
        self._offsets_at = now
        if offsets != self.neighbor_offsets:
            self.neighbor_offsets = offsets
            self._dirty = True
            self._schedule_save(now)

    @callback
    def _async_subscribe(self) -> None:
        self._unsubs.append(
            async_track_state_change_event(
                self.hass, self.inputs.all_entities, self._async_handle_state_event
            )
        )
        self._unsubs.append(
            async_track_time_interval(
                self.hass,
                self._async_grid_sample,
                timedelta(minutes=SAMPLE_INTERVAL_MINUTES),
                name=f"{DOMAIN} grid sample",
            )
        )
        self._unsubs.append(
            async_track_utc_time_change(self.hass, self._async_hourly, minute=1, second=0)
        )
        self._unsub_stop = self.hass.bus.async_listen_once(
            EVENT_HOMEASSISTANT_STOP, self._async_handle_stop
        )
        inputs = frozenset(self.inputs.all_entities)

        @callback
        def _is_input(data: er.EventEntityRegistryUpdatedData) -> bool:
            return data["entity_id"] in inputs or data.get("old_entity_id") in inputs

        # an input deleted or renamed in the entity registry: checked at once
        self._unsubs.append(
            self.hass.bus.async_listen(
                er.EVENT_ENTITY_REGISTRY_UPDATED,
                self._async_refresh_soon,
                event_filter=_is_input,
            )
        )
        if self.hass.state is not CoreState.running:
            # input_missing is checked only once HA has started (inputs load in any
            # order at startup): the first check right then
            self._unsubs.append(async_at_started(self.hass, self._async_refresh_soon))

    @callback
    def _async_unsubscribe(self) -> None:
        """Remove every listener (idempotent)."""
        for unsub in self._unsubs:
            unsub()
        self._unsubs.clear()
        for unsub in self._deferred.values():
            unsub()
        self._deferred.clear()
        if self._sibling_fit_unsub is not None:
            self._sibling_fit_unsub()
            self._sibling_fit_unsub = None
        self._cancel_timers()
        if self._unsub_stop:
            self._unsub_stop()
            self._unsub_stop = None

    @callback
    def _cancel_timers(self) -> None:
        for unsub in self._unsub_timers:
            unsub()
        self._unsub_timers.clear()

    async def _async_handle_stop(self, _event: Event) -> None:
        """HA stops: snapshot now; Store writes both delayed saves on its final write."""
        self._unsub_stop = None
        await self._async_flush_samples()
        await self._async_snapshot(force=True)
        self.storage.async_schedule_save(self._store_data)
        if self.archive_snapshot is not None:
            self.storage.async_schedule_save_archive(self._archive_data)

    async def async_unload(self) -> None:
        """Stop listening, stop the hourly job, persist the model (both stores)."""
        self._unloading = True
        self._async_unsubscribe()
        task, self._hourly_task = self._hourly_task, None
        if task is not None and not task.done():
            task.cancel()  # a model job in it finishes first (_async_locked_job)
            try:
                await task
            except asyncio.CancelledError:
                # the hourly job's own cancel is expected; a cancel of the unload is not
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
        await self._async_flush_samples()
        await self._async_snapshot(force=True)
        await self.storage.async_save(self._store_data())
        if self.archive_snapshot is not None:
            await self.storage.async_save_archive(self._archive_data())

    @callback
    def _async_hourly(self, now: datetime) -> None:
        if self._unloading or (self._hourly_task is not None and not self._hourly_task.done()):
            return
        self._hourly_task = self.config_entry.async_create_background_task(
            self.hass, self._async_hourly_job(), f"{DOMAIN}_hourly"
        )

    async def _async_hourly_job(self) -> None:
        """Hourly: complete hours into the archive (then snapshot + delayed saves). The
        v1 backup goes after ``BACKUP_KEEP_HOURS`` successful runs (spec §3.8: 30 days
        of successful operation; HA switched off does not count), counted in the main
        store."""
        await self._async_flush_samples()
        try:
            await self._async_model_job(self.model.roll_up)
        except MODEL_ERRORS:
            _LOGGER.warning("Hourly roll-up of %s failed", self.zone_name, exc_info=True)
            return
        self._dirty = True
        if self.backup_ok_hours is not None:
            self.backup_ok_hours += 1
        await self._async_snapshot(force=True)
        if self._unloading:
            return
        try:
            await self._async_refresh_neighbor_offsets(timedelta(hours=24))
        except Exception:  # noqa: BLE001 - never let the offsets stop the hourly job
            _LOGGER.warning("Neighbour offsets of %s not refreshed", self.zone_name, exc_info=True)
        if self.backup_ok_hours is not None and self.backup_ok_hours >= BACKUP_KEEP_HOURS:
            await self.storage.async_remove_backup()
            _LOGGER.info("Removed the v1 backup of %s", self.zone_name)
            self.backup_ok_hours = None
            self._schedule_save(dt_util.utcnow(), force=True)

    # ------------------------------------------------------------------ samples

    @callback
    def _async_refresh_soon(self, _event: Any = None) -> None:
        """Check the inputs now (an input removed or renamed, HA started): the issues at
        once, the entities at the next (debounced) refresh when the result changed."""
        if self._unloading:
            return
        before = self.missing_inputs
        self._async_update_input_issues()
        if self.missing_inputs != before:
            self.config_entry.async_create_background_task(
                self.hass, self.async_request_refresh(), f"{DOMAIN}_input_refresh"
            )

    @callback
    def _async_update_input_issues(self) -> None:
        """input_missing: one issue per input gone (only once HA runs)."""
        self.missing_inputs = self._missing_inputs()
        if self.hass.state is CoreState.running:
            async_update_input_issues(
                self.hass, self.config_entry.entry_id, self.zone_name, self.missing_inputs
            )

    @callback
    def _async_handle_state_event(self, event: Event[EventStateChangedData]) -> None:
        if self._unloading:
            return
        if event.data["new_state"] is None:
            self._async_refresh_soon()  # an input removed: the input_missing check
            return
        if event.data["old_state"] is None:
            self._async_refresh_soon()  # an input (re)added, e.g. its integration reloaded
        entity_id = event.data["entity_id"]
        if entity_id in self._gap_entities:
            self.gaps.update(entity_id, event.data["new_state"].last_updated)  # O(1)
        if entity_id != self.inputs.arrival_sensor:
            self._debounced_sample(entity_id, event.data["new_state"].last_updated)
        # Debounced by the coordinator (immediate first call, then 10 s cooldown).
        self.config_entry.async_create_background_task(
            self.hass, self.async_request_refresh(), f"{DOMAIN}_state_refresh"
        )

    @callback
    def _debounced_sample(self, entity_id: str, ts: datetime) -> None:
        """At most one state-change sample per entity per ``SAMPLE_DEBOUNCE_S``.

        Thermostats publish bursts of attribute updates (hundreds per hour); a change
        inside the window is not lost: one sample with the latest states is taken when
        the window ends.
        """
        last = self._sample_at.get(entity_id)
        if last is None or (ts - last).total_seconds() >= SAMPLE_DEBOUNCE_S:
            self._sample_at[entity_id] = ts
            self._queue_sample(ts)
            return
        if entity_id in self._deferred:
            return

        @callback
        def _fire(_now: datetime) -> None:
            self._deferred.pop(entity_id, None)
            if self._unloading:
                return
            now = dt_util.utcnow()
            self._sample_at[entity_id] = now
            self._queue_sample(now)

        delay = SAMPLE_DEBOUNCE_S - (ts - last).total_seconds()
        self._deferred[entity_id] = async_call_later(self.hass, max(1.0, delay), _fire)

    @callback
    def _async_grid_sample(self, now: datetime) -> None:
        if not self._unloading:
            self._queue_sample(dt_util.utcnow())

    @callback
    def _queue_sample(self, ts: datetime) -> None:
        """Build a sample from the current states and queue it for the model."""
        self._pending.append(self._calibrated(self.current_sample(ts)))
        self._last_sample_at = ts
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = self.config_entry.async_create_background_task(
                self.hass, self._async_flush_samples(), f"{DOMAIN}_flush_samples"
            )

    async def _async_flush_samples(self) -> None:
        """Feed queued samples to the model (cheap calls, under the lock)."""
        if not self._pending:
            return
        async with self._lock:
            pending, self._pending = self._pending, []
            for sample in pending:
                self.model.add_sample(sample)
            self._dirty = True

    # ------------------------------------------------------------------ update

    def _target(self) -> tuple[float, str]:
        if self.target_mode == TARGET_MODE_CLIMATE:
            target = climate_target(self._climate_state(), self.system_unit)
            if target is not None:
                return target, TARGET_MODE_CLIMATE
        if self.target_mode == TARGET_MODE_CLIMATE_PRESET:
            target = climate_preset_temperature(
                self._climate_state(), self.preheat_preset, self.system_unit
            )
            if target is not None:
                return target, TARGET_MODE_CLIMATE_PRESET
        if self.target_mode == TARGET_MODE_ENTITY and self.target_entity:
            target = entity_celsius(self.hass.states.get(self.target_entity), self.system_unit)
            if target is not None:
                return target, TARGET_MODE_ENTITY
        return self.fixed_target, "fixed"

    @callback
    def _update_setpoint_issue(self, status: str, now: datetime) -> None:
        """Repair issue: following a setback setpoint never asks for a preheat."""
        issue_id = f"{ISSUE_SETPOINT_BELOW_CURRENT}_{self.config_entry.entry_id}"
        if (
            self.target_mode == TARGET_MODE_CLIMATE
            and self.inputs.arrival_sensor
            and status == STATUS_SETPOINT_BELOW_CURRENT
        ):
            if self._below_since is None:
                self._below_since = now
            if now - self._below_since >= timedelta(hours=ISSUE_AFTER_HOURS):
                ir.async_create_issue(
                    self.hass,
                    DOMAIN,
                    issue_id,
                    is_fixable=False,
                    severity=ir.IssueSeverity.WARNING,
                    translation_key=ISSUE_SETPOINT_BELOW_CURRENT,
                    translation_placeholders={"zone": self.zone_name},
                )
            return
        if status != STATUS_SETPOINT_BELOW_CURRENT or self.target_mode != TARGET_MODE_CLIMATE:
            self._below_since = None
            ir.async_delete_issue(self.hass, DOMAIN, issue_id)

    def _missing_inputs(self) -> tuple[str, ...]:
        """Inputs gone: no state and no entity registry entry (deleted or renamed).

        An input with a registry entry but no state is not loaded (its integration starts
        later, failed, or the entity is disabled): not reported. Nothing is checked
        before HA has started (inputs load in any order then): the last result stays.
        """
        if self.hass.state is not CoreState.running:
            return self.missing_inputs
        registry = er.async_get(self.hass)
        return tuple(
            e
            for e in dict.fromkeys(self.inputs.all_entities)
            if self.hass.states.get(e) is None and registry.async_get(e) is None
        )

    def _heat_check_mode(self, climate_state: State | None) -> str:
        """heat_signal_never_on is checked only where silence means a broken signal.

        ``skip`` (no result, issue deleted): an unheated zone; the ``climate_fallback``
        adapter (the effort is inferred from the target against the room, so it proves
        nothing); a climate whose HVAC mode the user switched off (a holiday, the heating
        off on purpose; only the current mode: the ring keeps no HVAC mode).
        ``hold`` (the last result and its issue stay, nothing is checked): a climate
        ``off`` by itself while the user's mode is on (Versatile Thermostat auto
        start/stop: ``requested_state.hvac_mode`` not off, or ``hvac_off_reason``
        ``auto_start_stop``). ``run`` otherwise."""
        if self.inputs.unheated:
            return HEAT_CHECK_SKIP
        adapter = self.adapters.adapter
        if adapter is not None and adapter.name == "climate_fallback":
            return HEAT_CHECK_SKIP
        if climate_state is None or climate_state.state != "off":
            return HEAT_CHECK_RUN
        attrs = climate_state.attributes
        requested = attrs.get("requested_state")
        user_mode = requested.get("hvac_mode") if isinstance(requested, dict) else None
        if isinstance(user_mode, str) and user_mode:
            return HEAT_CHECK_HOLD if user_mode != "off" else HEAT_CHECK_SKIP
        if attrs.get("hvac_off_reason") == "auto_start_stop":
            return HEAT_CHECK_HOLD
        return HEAT_CHECK_SKIP

    def _set_site(self) -> None:
        """The home's location for the outdoor mode ``auto`` (the sun's elevation); not
        stored with the model (no location in the stores or diagnostics)."""
        set_site = getattr(self.model, "set_site", None)
        if set_site is not None:
            set_site(self.hass.config.latitude, self.hass.config.longitude)

    def _elevation(self, ts: float) -> float:
        return elevation_deg(ts, self.hass.config.latitude, self.hass.config.longitude)

    def _calibrated(self, sample: Sample) -> Sample:
        """Feed one live sample to the outdoor calibration (zones with an outdoor
        sensor); returns the sample unchanged."""
        if self.inputs.outdoor_sensor:
            ts = sample.ts.timestamp()
            self.outdoor_cal.update(ts, sample.outdoor_c, sample.weather_c, self._elevation(ts))
        return sample

    def _effective_outdoor(self, sample: Sample) -> float | None:
        """The outdoor temperature the model uses now (spec §3.5, by the outdoor mode)."""
        ts = sample.ts.timestamp()
        return effective_outdoor(
            self.inputs.outdoor_mode,
            sample.outdoor_c,
            sample.weather_c,
            self.outdoor_cal,
            ts,
            self._elevation(ts),
            self.outdoor_cal.day_anchor(ts),
        )

    def _calibrated_forecast(self, forecast: list[ForecastPoint]) -> list[ForecastPoint]:
        """``auto`` with an outdoor sensor: the weather forecast + the night offset (the
        forecast source calibrated on the local sensor, like the current weather)."""
        offset = self.outdoor_cal.offset
        if self.inputs.outdoor_mode != OUTDOOR_MODE_AUTO or not offset or not forecast:
            return forecast
        return [replace(p, outdoor_c=p.outdoor_c + offset) for p in forecast]

    async def _async_get_forecast(self, now: datetime) -> list[ForecastPoint]:
        if self.forecast is None:
            return []
        try:
            return await self.forecast.async_get(now)
        except Exception:  # a broken weather integration must not stop the zone
            _LOGGER.warning("Forecast of %s failed", self.inputs.weather, exc_info=True)
            return []

    # ------------------------------------------------------------------ house

    def scenario_request(self) -> str:
        """The house scenario asked of the model (spec §3.3): the ``house_scenario``
        option; ``auto`` = ``together`` when a heated sibling (a loaded zone whose room
        sensor is one of this zone's neighbours) shares this zone's arrival sensor, else
        ``alone``. (An unheated sibling never pre-heats, so it does not count.) The model
        reports the scenario it actually simulated: ``frozen`` while it has no enabled
        companion node."""
        option = self.house_scenario
        if option in ("together", "alone"):
            return option
        for sibling in async_get_registry(self.hass).siblings_of(self):
            if (
                not sibling.inputs.unheated
                and not sibling.heating_switched_off()
                and same_arrival(self, sibling)
            ):
                return "together"
        return "alone"

    def heating_switched_off(self) -> bool:
        """The user switched this zone's heating off (its climate ``off`` and not an
        automatic stop, :meth:`_heat_check_mode`): it pre-heats with nobody (Phase 6
        review I1)."""
        state = self._climate_state()
        return (
            state is not None
            and state.state == "off"
            and self._heat_check_mode(state) == HEAT_CHECK_SKIP
        )

    def _siblings_not_loaded(self) -> list[str]:
        """Titles of the configured, enabled, heated zones whose room sensor is one of
        this zone's neighbours but that are not loaded (yet): their heat is unknown."""
        neighbours = set(self.inputs.neighbor_sensors)
        if not neighbours:
            return []
        me = self.config_entry.entry_id
        loaded = {c.config_entry.entry_id for c in async_get_registry(self.hass).siblings_of(self)}
        missing = []
        for entry in self.hass.config_entries.async_entries(DOMAIN):
            if entry.entry_id == me or entry.entry_id in loaded or entry.disabled_by:
                continue
            other = ZoneInputs.from_data(entry.data)
            if other.indoor_entity in neighbours and not other.unheated:
                missing.append(entry.title)
        return missing

    @callback
    def async_sibling_registered(self) -> None:
        """A sibling zone was registered (it loaded): refresh now (``auto`` may become
        ``together``, review 6.3 M7) and, ``SIBLING_FIT_DELAY_S`` after the last such
        call, re-gather the house signal and refit once (zones that load together give
        one fit each; the first fit after a restart may have run without the signal)."""
        if self._unloading:
            return
        self.config_entry.async_create_background_task(
            self.hass, self.async_request_refresh(), f"{DOMAIN}_sibling_refresh"
        )
        if self._sibling_fit_unsub is not None:
            self._sibling_fit_unsub()

        @callback
        def _fire(_now: datetime) -> None:
            self._sibling_fit_unsub = None
            if not self._unloading:
                self.config_entry.async_create_background_task(
                    self.hass, self._async_sibling_fit(), f"{DOMAIN}_sibling_fit"
                )

        self._sibling_fit_unsub = async_call_later(self.hass, SIBLING_FIT_DELAY_S, _fire)

    async def _async_sibling_fit(self) -> None:
        """The refit after a sibling registered (after a running bootstrap or merge),
        only when the re-gathered house signal differs from the one the model has
        (Phase 6 review M5)."""
        async with self._retrain_lock:
            if self._unloading:
                return
            signal = await self._async_house_signal()
            if signal is KEEP_SIGNAL or signal_hash(signal) == self._signal_hash:
                return
            fitted = await self._async_fit_if_due(dt_util.utcnow(), force=True, signal=signal)
            if fitted:
                await self._async_snapshot(force=True)
        if fitted and not self._unloading:
            await self.async_request_refresh()

    @callback
    def _sibling_reason(self, now: datetime) -> bool:
        """True when a configured heated sibling has not been loaded for more than
        ``SIBLING_UNAVAILABLE_S`` (logged at debug once per such period)."""
        missing = self._siblings_not_loaded()
        if not missing:
            self._sibling_missing_since = None
            self._sibling_missing_logged = False
            return False
        if self._sibling_missing_since is None:
            self._sibling_missing_since = now
        if (now - self._sibling_missing_since).total_seconds() <= SIBLING_UNAVAILABLE_S:
            return False
        if not self._sibling_missing_logged:
            self._sibling_missing_logged = True
            _LOGGER.debug(
                "%s: sibling zone(s) %s not loaded for over an hour; the house signal "
                "keeps its last value",
                self.zone_name,
                ", ".join(missing),
            )
        return True

    async def async_heat_hours(self) -> np.ndarray | None:
        """This zone's hourly heat for its siblings' house signal, read under this
        zone's own lock (``None``: the model keeps none)."""
        return await self._async_model_job(self.model.heat_hours)

    async def _async_house_signal(self) -> Any:
        """The house signal of the companion node (Task 6.2 contract): the raw hourly
        ``q`` of the heated siblings (:func:`combine_house_signal`), unscaled; an empty
        array when there is no heated sibling (only unheated ones, neighbours that are
        no zone, no neighbours); :data:`KEEP_SIGNAL` when it is unknown: a configured
        heated sibling not loaded (siblings load in any order) or unloading, or one
        that has no hourly heat yet.

        Never called with this zone's lock held: each sibling's hours are read under
        that sibling's own lock (:meth:`async_heat_hours`), so two zones gathering each
        other's hours at once cannot deadlock."""
        if not isinstance(self.model, ZoneModel):
            return KEEP_SIGNAL
        siblings = async_get_registry(self.hass).siblings_of(self)  # (registered or not)
        if self._siblings_not_loaded():
            return KEEP_SIGNAL  # a heated sibling not loaded (yet): unknown
        parts: list[np.ndarray] = []
        for sibling in siblings:
            if sibling.inputs.unheated:
                continue  # its q is 0 by design: not in the mean (Task 6.2)
            if sibling._unloading:
                return KEEP_SIGNAL
            try:
                hours = await sibling.async_heat_hours()
            except MODEL_ERRORS:
                _LOGGER.warning(
                    "House signal of %s: no hours from %s",
                    self.zone_name,
                    sibling.zone_name,
                    exc_info=True,
                )
                return KEEP_SIGNAL
            if hours is None:
                return KEEP_SIGNAL
            parts.append(hours)
        if not parts:
            return np.empty((0, 2))
        signal = await self.hass.async_add_executor_job(combine_house_signal, parts)
        return KEEP_SIGNAL if signal is None else signal

    def _set_signal(self, signal: np.ndarray) -> None:
        """Set the house signal in the model (executor, under the lock) and its hash."""
        self.model.set_house_signal(signal)  # type: ignore[attr-defined]
        self._signal_hash = signal_hash(signal)

    def _fit_with_signal(self, now: datetime, signal: Any) -> Any:
        """One executor job: set the house signal (unless ``KEEP_SIGNAL``), then fit."""
        if signal is not KEEP_SIGNAL:
            self._set_signal(signal)
        return self.model.fit(now)

    async def _async_fit_if_due(
        self, now: datetime, force: bool = False, signal: Any = _GATHER
    ) -> bool:
        """Refit in the executor when due. Returns True when a fit succeeded.

        The house signal is gathered first, with no lock of this zone held (the
        siblings' locks only), then set right before the fit under this zone's lock.
        While a bootstrap or history merge is pending only a forced fit runs (the merge
        fits itself once its data is in)."""
        if not force and self._retrain_pending:
            return False
        if not force:
            async with self._lock:
                if not self.model.fit_due(now):
                    return False
        if signal is _GATHER:
            signal = await self._async_house_signal()
        async with self._lock:
            if not force and not self.model.fit_due(now):
                return False
            try:
                summary = await self._async_locked_job(self._fit_with_signal, now, signal)
            except MODEL_ERRORS:
                _LOGGER.warning("Fit of %s failed", self.zone_name, exc_info=True)
                return False
        self.last_fit = now
        self.last_fit_summary = summary if isinstance(summary, dict) else None
        self._dirty = True
        _LOGGER.debug("Fit of %s: %s", self.zone_name, summary)
        return True

    async def _async_update_data(self) -> ZoneData:
        now = dt_util.utcnow()
        # Every poll feeds the current values too (the model treats indoor/effort older
        # than max_gap_minutes as missing; the grid timer covers long update intervals),
        # unless a sample was just taken (state-change bursts refresh every few seconds).
        if (
            self._last_sample_at is None
            or (now - self._last_sample_at).total_seconds() >= SAMPLE_DEBOUNCE_S
        ):
            self._pending.append(self._calibrated(self.current_sample(now)))
            self._last_sample_at = now
        await self._async_flush_samples()
        fitted = await self._async_fit_if_due(now)
        forecast = self._calibrated_forecast(await self._async_get_forecast(now))
        current = self.current_sample(now)
        target_c, target_source = self._target()
        arrival_state = (
            self.hass.states.get(self.inputs.arrival_sensor) if self.inputs.arrival_sensor else None
        )
        arrival = parse_arrival(arrival_state, now)
        indoor = current.indoor_c
        outdoor = self._effective_outdoor(current)
        climate_state = self._climate_state()
        # the climate's max setpoint caps the maximum reachable temperature
        max_c = climate_max_temp(climate_state, self.system_unit)
        # a setback setpoint below the room: the thermostat holds it, the room does not
        # coast below it before the preheat
        setpoint = climate_target(climate_state, self.system_unit)
        # (an HVAC mode "off" holds nothing, whatever its temperature attribute says)
        holding = climate_state is not None and climate_state.state not in ("off", *INVALID_STATES)
        floor_c = (
            setpoint
            if holding and setpoint is not None and indoor is not None and setpoint < indoor
            else None
        )
        lead_quantile = self.lead_quantile
        unheated = self.inputs.unheated
        scenario = self.scenario_request()
        hour = int(now.timestamp() // 3600)
        # never for an unheated zone (no heat signal by design), nor while it cannot
        # tell anything (heating switched off on purpose, an inferred effort)
        heat_mode = self._heat_check_mode(climate_state)
        heat_check_on = heat_mode != HEAT_CHECK_SKIP
        if not heat_check_on:
            self._heat_check_hour, self.heat_signal = None, None
        # auto-stopped (VTherm): the last result and its issue stay, nothing is checked
        heat_check_due = heat_mode == HEAT_CHECK_RUN and hour != self._heat_check_hour

        def predict() -> tuple[Any, ...]:
            """The model's predictions (CPU work: run in the executor, under the lock)."""
            parameters = self.model.parameters()
            quality = self.model.quality()
            status_info = (
                str(self.model.status(now)),
                tuple(self.model.status_reasons()),
                self.model.window_suspected(),
                self.model.heat_signal_check(now) if heat_check_due else self.heat_signal,
            )
            hold_cost = self.model.hold_cost(target_c, outdoor)
            estimate: PreheatEstimate | None = None
            coast_c: float | None = None
            lead: float | None = None
            band: float | None = None
            with_preheat: float | None = None
            if indoor is not None and parameters is not None:
                # an unheated zone (no heat source) only coasts: never a preheat
                if not unheated:
                    estimate = self.model.preheat(
                        now, indoor, target_c, outdoor, forecast, max_c, scenario=scenario
                    )
                if arrival is not None:
                    minutes = (arrival - now).total_seconds() / 60.0
                    coast_c = self.model.coast(
                        now, indoor, minutes, outdoor, forecast, floor_c=floor_c
                    )
                    if coast_c is not None:
                        band = self.model.coast_band(now, minutes, outdoor, forecast)
                if arrival is not None and not unheated:
                    start = self.model.latest_start(
                        now,
                        indoor,
                        target_c,
                        arrival,
                        outdoor,
                        forecast,
                        max_c,
                        quantile=lead_quantile,
                        scenario=scenario,
                        floor_c=floor_c,
                        margin_k=UNREACHABLE_MARGIN_K,
                    )
                    # lead = the heat-up time before the arrival (v0.5 semantics: a
                    # start already past gives the full heat-up from now)
                    lead = None if start is None else minutes - start
                    if start is not None:
                        with_preheat = self.model.arrival_with_preheat(
                            now,
                            indoor,
                            target_c,
                            arrival,
                            start,
                            outdoor,
                            forecast,
                            max_c,
                            scenario,
                            floor_c=floor_c,
                        )
            extra = (band, with_preheat)
            return parameters, quality, hold_cost, estimate, coast_c, lead, status_info, extra

        try:
            (
                parameters,
                quality,
                hold_cost,
                estimate,
                coast_c,
                lead,
                status_info,
                (band, with_preheat),
            ) = await self._async_model_job(predict)
        except MODEL_ERRORS as err:
            raise UpdateFailed(
                translation_domain=DOMAIN,
                translation_key="update_failed",
                translation_placeholders={"zone": self.zone_name, "error": str(err)},
            ) from err
        model_status, reasons, window_suspected, heat_signal = status_info
        if heat_check_due:
            self._heat_check_hour = hour
            self.heat_signal = heat_signal
        if indoor is None and model_status != Status.STALE:
            # the room temperature is missing now (the model sees it a few samples later)
            model_status = str(Status.NO_TEMPERATURE)
        prev = self.data
        if model_status == Status.WINDOW_OPEN and prev is not None and prev.preheat is not None:
            # a window open (spec §3.5): the pre-heat keeps its last value (the room's
            # fall is not the room's dynamics; the model learns nothing from it either)
            estimate, lead = prev.preheat, prev.lead_minutes
        never_on = bool(heat_signal and heat_signal.get("never_on"))
        if never_on:
            reasons = (*reasons, ISSUE_HEAT_SIGNAL_NEVER_ON)
        self._async_update_input_issues()
        if self.missing_inputs:
            reasons = (*reasons, ISSUE_INPUT_MISSING)
        if self._sibling_reason(now):
            reasons = (*reasons, REASON_SIBLING_UNAVAILABLE)
        if indoor is None:
            status = STATUS_NO_TEMPERATURE
        elif unheated:
            status = STATUS_UNHEATED
        elif parameters is None or estimate is None:
            status = STATUS_LEARNING
        elif estimate.reason.get("status") == "no_outdoor":
            status = STATUS_NO_OUTDOOR
        elif estimate.reason.get("status") == "unreliable":
            status = STATUS_UNRELIABLE
        elif not estimate.reachable:
            status = STATUS_UNREACHABLE  # above the maximum reachable temperature
        elif estimate.reason.get("status") == STATUS_BEYOND_HORIZON:
            status = STATUS_BEYOND_HORIZON  # not even within the 48-hour simulation
        elif estimate.minutes is None:
            status = STATUS_LEARNING
        elif target_source == TARGET_MODE_CLIMATE and indoor > target_c:
            # a setback setpoint never asks for a preheat (see README)
            status = STATUS_SETPOINT_BELOW_CURRENT
        elif estimate.minutes <= 0 or indoor >= target_c:
            status = STATUS_AT_TARGET
        elif estimate.reason.get("capped") or (
            lead is not None and lead >= self.model_config.preheat_cap_minutes - 1e-6
        ):
            # more heat-up than max_preheat_minutes: the start is arrival − the cap
            status = STATUS_BEYOND_HORIZON
        else:
            status = STATUS_OK
        preheat_start = arrival - timedelta(minutes=lead) if arrival and lead is not None else None
        # Latch: held whatever the lead does (it collapses once the room is at target);
        # released only by the rules of :class:`Latch`.
        latch_before = self.latch.to_dict() if self.latch else None
        released = False
        if self.latch is not None and not self.latch.update(arrival, now, self.arrival_hold):
            self.latch = None
            released = True
        # on now by the new start, or by the previous one (the timer fired at the start and
        # the recomputed start moved a little later, e.g. because the room cooled less)
        prev = self.data
        if (
            self.latch is None
            and not released
            and arrival is not None
            and arrival > now
            and (
                (preheat_start is not None and now >= preheat_start)
                or (
                    prev is not None
                    and prev.arrival == arrival
                    and prev.preheat_start is not None
                    and now >= prev.preheat_start
                )
            )
        ):
            self.latch = Latch(arrival, arrival)
        if (self.latch.to_dict() if self.latch else None) != latch_before:
            self._schedule_save(now, force=True)
        latch = self.latch
        coast_low = coast_high = None
        if coast_c is not None and band is not None:
            coast_low, coast_high = coast_c - band, coast_c + band
            if floor_c is not None and coast_low < floor_c <= coast_c:
                coast_low = floor_c  # the thermostat holds the setback
        low_confidence = (
            None
            if coast_c is None or arrival is None
            else (arrival - now).total_seconds() / 60.0 > LOW_CONFIDENCE_MINUTES
        )
        forecast_used = estimate is not None and estimate.reason.get("outdoor_source") == "forecast"
        data = ZoneData(
            updated_at=now,
            indoor_c=indoor,
            outdoor_c=outdoor,
            effort=current.effort,
            target_c=target_c,
            target_source=target_source,
            status=status,
            preheat=estimate,
            parameters=parameters,
            quality=quality,
            forecast_used=forecast_used,
            forecast_type=self.forecast.cache.forecast_type if self.forecast else None,
            arrival=arrival,
            preheat_start=preheat_start,
            coast_c=coast_c,
            floor_c=floor_c,
            latched=latch is not None,
            arrival_at_latch=latch.arrival_at_latch if latch else None,
            hold_until=latch.last_arrival + self.arrival_hold if latch else None,
            lead_minutes=lead,
            lead_quantile=self.lead_quantile,
            hold_cost=hold_cost,
            last_fit=self.last_fit,
            model_status=model_status,
            status_reasons=tuple(dict.fromkeys(reasons)),
            missing_inputs=self.missing_inputs,
            heat_signal=heat_signal,
            outdoor_sensor_c=current.outdoor_c,
            outdoor_weather_c=current.weather_c,
            outdoor_offset_k=self.outdoor_cal.offset if self.inputs.outdoor_sensor else None,
            sun_excess_k=self.outdoor_cal.sun_excess_k if self.inputs.outdoor_sensor else None,
            sun_exposed=self.outdoor_cal.exposed if self.inputs.outdoor_sensor else None,
            window_suspected=window_suspected,
            coast_low_c=coast_low,
            coast_high_c=coast_high,
            with_preheat_c=with_preheat,
            low_confidence=low_confidence,
            scenario_requested=None if unheated else scenario,
        )
        self._schedule_timers(data, now)
        self._update_setpoint_issue(status, now)
        async_update_heat_signal_issue(
            self.hass,
            self.config_entry.entry_id,
            self.zone_name,
            heat_signal if heat_check_on else None,
        )
        async_update_sun_exposure_issue(
            self.hass,
            self.config_entry.entry_id,
            self.zone_name,
            self.outdoor_cal if self.inputs.outdoor_sensor else None,
        )
        await self._async_snapshot(force=fitted)
        return data

    @callback
    def _schedule_timers(self, data: ZoneData, now: datetime) -> None:
        """Refresh entities exactly at the preheat start and at the arrival."""
        self._cancel_timers()
        for when in (data.preheat_start, data.arrival, data.hold_until):
            if when is not None and when > now:
                self._unsub_timers.append(
                    async_track_point_in_utc_time(self.hass, self._async_timer_fired, when)
                )

    @callback
    def _async_timer_fired(self, _now: datetime) -> None:
        self.async_update_listeners()
        # latch the preheat start / release the hold without waiting for the poll
        self.config_entry.async_create_background_task(
            self.hass, self.async_request_refresh(), f"{DOMAIN}_timer_refresh"
        )

    # ------------------------------------------------------------------ storage

    async def _async_snapshot(self, force: bool = False) -> None:
        """Snapshot the model (executor) when changed; at most every 10 min unless forced."""
        now = dt_util.utcnow()
        if not self._dirty and self.snapshot is not None and not force:
            return
        if (
            not force
            and self._snapshot_at is not None
            and (now - self._snapshot_at).total_seconds() < SNAPSHOT_MIN_INTERVAL_S
        ):
            return
        self._dirty = False
        state = await self._async_model_job(self.model.to_dict)
        archive = state.pop("archive", None) if isinstance(state, dict) else None
        self.snapshot = state
        self._snapshot_at = now
        self._schedule_save(now)
        if isinstance(archive, dict):
            self.archive_snapshot = {"schema": ARCHIVE_SCHEMA, "archive": archive}
            self._schedule_archive_save(now)

    @callback
    def _schedule_archive_save(self, now: datetime) -> None:
        """Delayed archive save (at most hourly); not re-armed while one is pending.

        The write is armed a minute short of the period and the arm time recorded
        after arming: an hourly re-arm always finds the previous write done, so the
        pending write is never pushed later (Store postpones a pending one)."""
        if self._unloading:
            return
        if (
            self._archive_save_at is not None
            and (now - self._archive_save_at).total_seconds() < ARCHIVE_SAVE_DELAY_SECONDS
        ):
            return
        self.storage.async_schedule_save_archive(
            self._archive_data, delay=ARCHIVE_SAVE_DELAY_SECONDS - ARCHIVE_SAVE_MARGIN_SECONDS
        )
        self._archive_save_at = now

    def _archive_data(self) -> StoredData:
        return self.archive_snapshot or {"schema": ARCHIVE_SCHEMA, "archive": None}

    @callback
    def _schedule_save(self, now: datetime, force: bool = False) -> None:
        """Delayed save; not re-armed while one is pending (it writes the latest data).
        Nothing is scheduled once unloading: unload writes the final state itself."""
        if self._unloading:
            return
        if force:
            # small state (the latch): write soon, the model snapshot is reused
            self.storage.async_schedule_save(self._store_data, delay=10.0)
            self._save_scheduled_at = now
            return
        if (
            self._save_scheduled_at is not None
            and (now - self._save_scheduled_at).total_seconds() < SAVE_DELAY_SECONDS
        ):
            return
        self._save_scheduled_at = now
        self.storage.async_schedule_save(self._store_data)

    def _store_data(self) -> StoredData:
        return {
            **self._store_extra,
            "schema": STORAGE_SCHEMA,
            "model": self.snapshot,
            "last_fit": self.last_fit.isoformat() if self.last_fit else None,
            "bootstrapped": self.bootstrapped,
            "inputs": self.inputs.signature,
            # the window direction the signature was computed with ("" = none): kept by an
            # older core across a downgrade, which rewrites the signature without it
            "inputs_window": self.inputs.window_direction or "",
            "history_merged": self.history_merged,
            "latch": self.latch.to_dict() if self.latch else None,
            "backfill_end_ts": self.backfill_end_ts,
            "v1_backup_at": self.v1_backup_at.isoformat() if self.v1_backup_at else None,
            "backup_ok_hours": self.backup_ok_hours,
            "neighbor_offsets": self.neighbor_offsets,
            "adapter": self.adapters.state(),
            "gaps": self.gaps.to_dict(),
            "outdoor_calibration": self.outdoor_cal.to_dict(),
        }

    # ------------------------------------------------------------------ actions

    async def async_retrain(
        self,
        bootstrap: bool = False,
        replace: bool = False,
        backfill_neighbors: bool = False,
        backfill: bool = False,
        free_refit: bool = False,
    ) -> int:
        """Merge the recorder history into the model data (or replace the data with it).

        The history wins where it has data; older stored data (beyond the recorder
        retention) is kept unless ``replace``. After an input change ``backfill_neighbors``
        fills the neighbour column of the older data from the long-term statistics (its
        outdoor columns stay: they hold the raw sensor and weather, read by the outdoor
        mode). With ``backfill`` (the
        first setup, the retrain service) or a pending back-fill (after the v0.5 upgrade)
        the archive is back-filled from the long-term statistics before the fit
        (:meth:`async_backfill_statistics`); an input change alone does not re-import.
        ``free_refit``: the fit after the merge runs (always) without the 20 %/day limit.
        The one-off history merge flag is set even when the recorder returns nothing.
        Returns the number of samples loaded.
        """
        backfill = backfill or bootstrap
        async with self._retrain_lock:
            imported = 0
            try:
                await self._async_refresh_neighbor_offsets()
                samples = await async_load_zone_history(
                    self.hass,
                    self.inputs,
                    self.history_days,
                    self.max_age,
                    self.neighbor_offsets or None,
                    self.gaps,
                )
                _LOGGER.debug("History for %s: %d samples", self.zone_name, len(samples))
                if samples:
                    try:
                        await self._async_model_job(
                            self.model.load_history, samples, replace and not bootstrap
                        )
                    except MODEL_ERRORS:
                        _LOGGER.warning(
                            "Loading history of %s failed", self.zone_name, exc_info=True
                        )
                    else:
                        self._dirty = True
                        history_start = min(s.ts for s in samples)
                        await self._async_rebuild_old_data(history_start, backfill_neighbors)
                        await self._async_seed_calibration()
                if backfill or self.backfill_end_ts is not None:
                    imported = (await self._async_backfill())["rows"]
                await self._async_flush_samples()
                allow = getattr(self.model, "allow_free_step", None)
                # every zone below merge version 3, whatever its adapter: at setup the
                # adapter can still be provisional (a VTherm restores its attributes late),
                # and a demand % differs from the binary signal too; for a zone whose u did
                # not change the free step only lets one fit move further (benign)
                if free_refit and allow is not None:
                    await self._async_model_job(allow)
                self._retrain_pending = False  # the data is in: this fit, and the next
                await self._async_fit_if_due(
                    dt_util.utcnow(), force=bool(samples or imported or free_refit)
                )
                self.bootstrapped = True
                self.history_merged = HISTORY_MERGE_VERSION
            finally:
                self.bootstrapping = False
                self._retrain_pending = False
            await self._async_snapshot(force=True)
        if not self._unloading:
            await self.async_request_refresh()
        return len(samples)

    async def _async_seed_calibration(self) -> None:
        """A fresh outdoor calibration (at most one day seen: a new zone, an upgrade)
        learns from the model's ring, the raw sensor and weather of the last 14 days
        (the live samples included), instead of waiting days for its first nights."""
        ring = getattr(self.model, "ring", None)
        if not self.inputs.outdoor_sensor or self.outdoor_cal.n_days > 1 or ring is None:
            return
        lat, lon = self.hass.config.latitude, self.hass.config.longitude

        def build() -> OutdoorCalibration:
            cal = OutdoorCalibration(lon)
            if ring.start_ts is None:
                return cal
            for k in range(len(ring)):
                ts = ring.ts(k)
                cal.update(ts, ring.outdoor[k], ring.weather[k], elevation_deg(ts, lat, lon))
            return cal

        seeded = await self._async_model_job(build)
        if seeded.n_days > self.outdoor_cal.n_days:
            self.outdoor_cal = seeded
            self._dirty = True

    async def _async_rebuild_old_data(
        self, history_start: datetime, backfill_neighbors: bool
    ) -> None:
        """Make data older than the recorder history consistent with the new inputs."""
        before = history_start.timestamp()
        if backfill_neighbors:
            start = history_start - timedelta(days=self.history_days)
            points = await async_load_neighbor_statistics(
                self.hass, self.inputs, start, history_start, self.neighbor_offsets or None
            )
            filled = await self._async_model_job(self.model.fill_neighbor, points, before)
            _LOGGER.info(
                "Neighbour temperatures of %s: %d older rows filled from statistics",
                self.zone_name,
                filled,
            )

    async def async_backfill_statistics(self, days: float | None = None) -> dict[str, Any]:
        """Re-run the long-term statistics import (the ``backfill_statistics`` service;
        also a pending back-fill after the v0.5 upgrade), then refit when hours came in.
        ``days`` = only the last days (default: the whole archive window). Returns
        ``{"rows": statistics hours imported, "new": hours the archive did not have}``."""
        async with self._retrain_lock:
            result = await self._async_backfill(days)
            if result["rows"]:
                await self._async_flush_samples()
                await self._async_fit_if_due(dt_util.utcnow(), force=True)
                await self._async_snapshot(force=True)
        if result["rows"] and not self._unloading:
            await self.async_request_refresh()
        return result

    async def _async_backfill(self, days: float | None = None) -> dict[str, Any]:
        """Hourly long-term statistics up to the current hour into the archive (spec §3.2,
        §3.8 step 5); the caller holds ``self._retrain_lock``.

        One query covers the window (``days``, default the whole archive window), and a
        power or energy heat signal is scaled over the whole window even for a shorter
        one, so every imported hour shares one scale. Statistics never replace an observed
        or migrated hour (:meth:`ZoneModel.import_backfill`): importing again replaces only
        earlier imports, never duplicates an hour. A full run clears the pending marker
        ``backfill_end_ts`` only after the archive store with the imported hours and then
        the main store are written; without the recorder nothing runs and the marker
        stays. A
        failed read (:class:`StatisticsReadError`, also of the scale) imports nothing, logs
        one warning and leaves (or sets) the marker, so the next setup runs it again;
        the result then has ``"failed": True``. Any other error is logged with its
        traceback and handled the same way (the bootstrap goes on).
        """
        await self._async_refresh_neighbor_offsets(timedelta(hours=24))
        if not isinstance(self.model, ZoneModel) or "recorder" not in self.hass.config.components:
            return {"rows": 0, "new": 0}
        end = dt_util.utcnow().replace(minute=0, second=0, microsecond=0)
        full = end - timedelta(days=BACKFILL_DAYS)
        start = full if days is None else max(full, end - timedelta(days=float(days)))
        try:
            rows = await async_load_statistics_rows(
                self.hass, self.inputs, start, end, full, self.neighbor_offsets or None
            )
            added = await self._async_model_job(self.model.import_backfill, rows) if rows else 0
        except StatisticsReadError as err:
            # the database could not be read: a warning, no traceback
            _LOGGER.warning(
                "Statistics back-fill of %s failed, retried at the next start: %s",
                self.zone_name,
                err,
            )
            return self._backfill_failed(end)
        except Exception:  # noqa: BLE001 - never stop a bootstrap or a retrain
            _LOGGER.exception(
                "Statistics back-fill of %s failed, retried at the next start", self.zone_name
            )
            return self._backfill_failed(end)
        if rows:
            # on disk before the marker says "done" (an unclean shutdown in the next hour
            # must not lose the import): the archive store first, then the main store
            self._dirty = True
            await self._async_snapshot(force=True)
            if self.archive_snapshot is not None:
                await self.storage.async_save_archive(self._archive_data())
                # Store dropped its pending delayed write: the next change re-arms one
                self._archive_save_at = None
        if days is None:
            self.backfill_end_ts = None
            self._dirty = True
            if rows:
                await self.storage.async_save(self._store_data())
                self._save_scheduled_at = None
        _LOGGER.info(
            "Statistics back-fill of %s: %d hours imported, %d new",
            self.zone_name,
            len(rows),
            added,
        )
        return {"rows": len(rows), "new": added}

    def _backfill_failed(self, end: datetime) -> dict[str, Any]:
        """A failed back-fill is not done: the pending marker stays (or is set) so the
        next setup runs it again (hours an interrupted import already merged are
        harmless: the import is idempotent per hour)."""
        if self.backfill_end_ts is None:
            self.backfill_end_ts = end.timestamp()
            self._schedule_save(dt_util.utcnow())
        return {"rows": 0, "new": 0, "failed": True}

    async def async_reset(self) -> None:
        """Forget everything learnt (learning restarts from live samples). The archive
        goes too, so the statistics back-fill is pending again: it runs at the next
        start (or with the ``backfill_statistics`` service)."""
        self._pending.clear()
        await self._async_model_job(self.model.reset)
        if isinstance(self.model, ZoneModel):
            self.backfill_end_ts = (
                dt_util.utcnow().replace(minute=0, second=0, microsecond=0).timestamp()
            )
        self.last_fit = None
        self.last_fit_summary = None
        self._dirty = True
        await self._async_snapshot(force=True)
        await self.async_refresh()
