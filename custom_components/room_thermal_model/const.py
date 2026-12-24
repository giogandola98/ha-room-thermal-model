"""Constants for Heatcast."""

from __future__ import annotations

from typing import Final

DOMAIN: Final = "room_thermal_model"
NAME: Final = "Heatcast"

# Config entry data (one entry per zone)
CONF_ZONE_NAME: Final = "zone_name"
CONF_CLIMATE: Final = "climate_entity"
CONF_ROOM_SENSOR: Final = "room_temperature_sensor"  # optional
CONF_EFFORT_SENSOR: Final = "heating_effort_sensor"  # optional, %
CONF_HEAT_SOURCE: Final = "heat_source_entity"  # optional, boiler/heat pump really heating
CONF_OUTDOOR_SENSOR: Final = "outdoor_temperature_sensor"  # optional
CONF_WEATHER: Final = "weather_entity"  # optional, forecast (+ outdoor fallback)
CONF_ARRIVAL_SENSOR: Final = "arrival_sensor"  # optional timestamp sensor
CONF_NEIGHBOR_SENSORS: Final = "neighbor_temperature_sensors"  # optional, rooms next door
CONF_OUTDOOR_MODE: Final = "outdoor_mode"  # how the sensor and the weather are combined
OUTDOOR_MODE_SENSOR: Final = "sensor"  # the sensor, the weather only as a fallback
OUTDOOR_MODE_WEATHER: Final = "weather"  # the weather entity's temperature
OUTDOOR_MODE_MIN: Final = "min"  # the lower of the two (a sensor warmed by the sun)
# spec §3.5: the weather calibrated against the sensor's nights, the sensor capped by
# day while the sun is on it (rtm_core.outdoor)
OUTDOOR_MODE_AUTO: Final = "auto"
OUTDOOR_MODES: Final = (
    OUTDOOR_MODE_AUTO,
    OUTDOOR_MODE_SENSOR,
    OUTDOOR_MODE_WEATHER,
    OUTDOOR_MODE_MIN,
)
# an entry without the key (every zone set up before 0.6) reads as ``sensor``; new zones
# get ``auto`` (spec §3.5: existing zones keep their mode)
DEFAULT_OUTDOOR_MODE: Final = OUTDOOR_MODE_SENSOR
NEW_ZONE_OUTDOOR_MODE: Final = OUTDOOR_MODE_AUTO
CONF_SOURCE_POWER: Final = "heat_source_power_sensor"  # optional, power of the heat source
CONF_WINDOW_SENSORS: Final = "window_sensors"  # optional, window / door contacts
CONF_WINDOW_DIRECTION: Final = "window_direction"  # optional, main window orientation
WINDOW_DIRECTION_NONE: Final = "none"
WINDOW_DIRECTIONS: Final = (
    WINDOW_DIRECTION_NONE,
    "n",
    "ne",
    "e",
    "se",
    "s",
    "sw",
    "w",
    "nw",
)
# arrival sensors offered by default in the surroundings step (Homeward), first found
ARRIVAL_SUGGESTIONS: Final = ("sensor.house_next_arrival", "sensor.house_next_return_eta")

# Options
CONF_TARGET_MODE: Final = "target_mode"
TARGET_MODE_FIXED: Final = "fixed"
TARGET_MODE_CLIMATE: Final = "climate"
TARGET_MODE_CLIMATE_PRESET: Final = "climate_preset"  # preset_temperatures.<preset>_temp
TARGET_MODE_ENTITY: Final = "entity"  # numeric sensor / input_number
CONF_PREHEAT_PRESET: Final = "preheat_preset"
CONF_TARGET_ENTITY: Final = "target_entity"
CONF_MAX_SENSOR_AGE_MINUTES: Final = "max_sensor_age_minutes"
CONF_LEAD_QUANTILE: Final = "lead_quantile"
# longest lead of preheat_start / preheat_now (spec §3.3; None = 360 min, 720 for floor)
CONF_MAX_PREHEAT_MINUTES: Final = "max_preheat_minutes"
CONF_TARGET_TEMPERATURE: Final = "target_temperature"
CONF_HALF_LIFE_DAYS: Final = "half_life_days"
CONF_HISTORY_DAYS: Final = "history_days"
CONF_UPDATE_INTERVAL_MINUTES: Final = "update_interval_minutes"
CONF_ARRIVAL_HOLD_MINUTES: Final = "arrival_hold_minutes"
CONF_ARCHIVE_DAYS: Final = "archive_days"  # retention of the hourly archive

DEFAULT_TARGET_MODE: Final = TARGET_MODE_FIXED
DEFAULT_TARGET_TEMPERATURE: Final = 20.5
DEFAULT_HALF_LIFE_DAYS: Final = 21
DEFAULT_HISTORY_DAYS: Final = 30
DEFAULT_UPDATE_INTERVAL_MINUTES: Final = 5
DEFAULT_ARRIVAL_HOLD_MINUTES: Final = 30
DEFAULT_PREHEAT_PRESET: Final = "comfort"
DEFAULT_MAX_SENSOR_AGE_MINUTES: Final = 360
DEFAULT_LEAD_QUANTILE: Final = 0.8
PRESET_SUGGESTIONS: Final = ("comfort", "boost", "eco")

# Services
SERVICE_RETRAIN: Final = "retrain"
SERVICE_RESET: Final = "reset"
SERVICE_EXPORT_DIAGNOSTICS: Final = "export_diagnostics"
SERVICE_BACKFILL_STATISTICS: Final = "backfill_statistics"
ATTR_DAYS: Final = "days"
# the long-term statistics back-fill covers the archive window (spec §3.2, §3.8 step 5)
BACKFILL_DAYS: Final = 730

# Storage (spec §3.8): main store ``<domain>.<entry_id>`` and archive store
# ``<domain>.<entry_id>.archive``; ``<domain>.<entry_id>.v1_backup`` keeps the untouched
# v0.5 document after the upgrade.
# main 1.x (v0.5): 1.2 ``history_merged``; 1.3 ``latch``.
# main 2.1 (v1): model state 5 without its archive, ``backfill_end_ts``, ``v1_backup_at``,
# ``backup_ok_hours``.
STORAGE_VERSION: Final = 2
STORAGE_MINOR_VERSION: Final = 1
ARCHIVE_STORAGE_VERSION: Final = 1
ARCHIVE_STORAGE_MINOR_VERSION: Final = 1
ARCHIVE_SAVE_DELAY_SECONDS: Final = 3600  # the archive changes hourly: saved at most hourly
ARCHIVE_SAVE_MARGIN_SECONDS: Final = 60  # armed this much short of the period (no slip)
# the v1 backup is deleted after 30 days of successful operation = 720 good hourly runs
BACKUP_KEEP_HOURS: Final = 720
# 3: re-merge through the heat-signal adapter (Task 5.3: VTherm on_percent instead of
# hvac_action), then one refit without the 20 %/day limit
HISTORY_MERGE_VERSION: Final = 3
ADAPTER_MERGE_VERSION: Final = 3

# Config entry: 1.1 (v0.5) → 1.2 (v1: new keys with defaults, climate optional)
CONFIG_VERSION: Final = 1
CONFIG_MINOR_VERSION: Final = 2
CONF_EMITTER_TYPE: Final = "emitter_type"
EMITTER_RADIATOR: Final = "radiator"
EMITTER_CONVECTOR: Final = "convector"
EMITTER_FLOOR: Final = "floor"
EMITTER_UNHEATED: Final = "unheated"  # no heat source of its own (u ≡ 0, no preheat)
EMITTER_TYPES: Final = (EMITTER_RADIATOR, EMITTER_CONVECTOR, EMITTER_FLOOR, EMITTER_UNHEATED)
DEFAULT_EMITTER_TYPE: Final = EMITTER_RADIATOR
# option (spec §3.3): auto / together / alone
CONF_HOUSE_SCENARIO: Final = "house_scenario"
HOUSE_SCENARIOS: Final = ("auto", "together", "alone")
DEFAULT_HOUSE_SCENARIO: Final = "auto"

# Entity keys (translation_key == key; unique_id = f"{entry_id}_{key}";
# entity_id = f"{platform}.{zone_slug}_{key}")
KEY_PREHEAT_MINUTES: Final = "preheat_minutes"
KEY_PREHEAT_START: Final = "preheat_start"
KEY_PREHEAT_NOW: Final = "preheat_now"
KEY_MAX_REACHABLE: Final = "max_reachable_temperature"
KEY_MODEL_MATURITY: Final = "model_maturity"
KEY_TIME_CONSTANT: Final = "time_constant"
KEY_HEATING_RATE: Final = "heating_rate"
KEY_DEAD_TIME: Final = "dead_time"
KEY_ARRIVAL_TEMPERATURE: Final = "arrival_temperature"
KEY_HOLD_COST: Final = "hold_cost"
# v1 (spec §3.7): the status automations gate on, and two diagnostics (disabled by default)
KEY_MODEL_STATUS: Final = "model_status"
KEY_OUTDOOR_USED: Final = "outdoor_used"
KEY_WINDOW_SUSPECTED: Final = "window_suspected"
# an unheated zone only coasts (spec §3.7): these and nothing else
UNHEATED_KEYS: Final = frozenset(
    {KEY_ARRIVAL_TEMPERATURE, KEY_TIME_CONSTANT, KEY_MODEL_STATUS, KEY_MODEL_MATURITY}
)

# Repairs: target_mode climate + arrival sensor whose setpoint stays below the room
ISSUE_SETPOINT_BELOW_CURRENT: Final = "setpoint_below_current"
ISSUE_AFTER_HOURS: Final = 24
# Repairs: a store written by a newer release (downgrade): setup fails, nothing written
ISSUE_STORAGE_NEWER_VERSION: Final = "storage_newer_version"
# Repairs: an input entity gone from the entity registry (deleted or renamed), one per input
ISSUE_INPUT_MISSING: Final = "input_missing"
# Repairs: heat signal never on for 14 days in the heating season (Review Focus 2)
ISSUE_HEAT_SIGNAL_NEVER_ON: Final = "heat_signal_never_on"
# the outdoor sensor reads the sun (informational; outdoor mode auto corrects it)
ISSUE_OUTDOOR_SUN_EXPOSURE: Final = "outdoor_sun_exposure"

# Option ranges
TARGET_TEMPERATURE_MIN: Final = 5.0
TARGET_TEMPERATURE_MAX: Final = 30.0
TARGET_TEMPERATURE_STEP: Final = 0.5
HALF_LIFE_DAYS_MIN: Final = 3
HALF_LIFE_DAYS_MAX: Final = 120
HISTORY_DAYS_MIN: Final = 7
HISTORY_DAYS_MAX: Final = 90
UPDATE_INTERVAL_MIN: Final = 1
UPDATE_INTERVAL_MAX: Final = 30
ARRIVAL_HOLD_MIN: Final = 0
ARRIVAL_HOLD_MAX: Final = 180
MAX_SENSOR_AGE_MIN: Final = 30
MAX_SENSOR_AGE_MAX: Final = 1440
LEAD_QUANTILE_MIN: Final = 0.5
MAX_PREHEAT_MIN: Final = 60
MAX_PREHEAT_MAX: Final = 2880
DEFAULT_MAX_PREHEAT_MINUTES: Final = 360
FLOOR_MAX_PREHEAT_MINUTES: Final = 720  # the default for floor heating
ARCHIVE_DAYS_MIN: Final = 90
ARCHIVE_DAYS_MAX: Final = 730
DEFAULT_ARCHIVE_DAYS: Final = 730
LEAD_QUANTILE_MAX: Final = 0.95

# Runtime tuning
SAMPLE_INTERVAL_MINUTES: Final = 5  # live grid sample (independent of the update interval)
HISTORY_CHUNK_DAYS: Final = 7  # recorder query window
HISTORY_MIN_SPACING_S: Final = 60  # coalesce history events closer than this
HISTORY_MAX_CARRY_MINUTES: Final = 15  # carry recorder states forward at most this long
SAVE_DELAY_SECONDS: Final = 600  # Store delayed save
SNAPSHOT_MIN_INTERVAL_S: Final = 3600  # at most one model.to_dict() per hour (unless fitted)
SAMPLE_DEBOUNCE_S: Final = 60  # at most one state-change sample per entity per minute
FORECAST_CACHE_MINUTES: Final = 30
FORECAST_TYPES: Final = ("hourly", "twice_daily", "daily")
FALLBACK_EFFORT_MARGIN_K: Final = 0.2  # no hvac_action: heating when target > current + this
PREHEAT_HOLD_MINUTES: Final = 30  # latch released when the arrival moves this much later
ARRIVAL_MISSING_UPDATES: Final = 2  # latch released after more updates without an arrival

# hvac_action values (standard HVACAction strings)
HEATING_ACTIONS: Final = frozenset({"heating", "preheating"})
COOLING_ACTIONS: Final = frozenset({"cooling"})
NON_HEATING_ACTIONS: Final = frozenset({"idle", "off", "fan", "drying", "defrosting", "cooling"})

# Preheat status (attribute ``reason`` of the preheat_minutes sensor)
STATUS_OK: Final = "ok"
STATUS_LEARNING: Final = "learning"
STATUS_NO_TEMPERATURE: Final = "no_temperature"
STATUS_UNREACHABLE: Final = "unreachable"
# the heat-up needs more than max_preheat_minutes (or more than the 48-hour simulation):
# the start is arrival − max_preheat_minutes
STATUS_BEYOND_HORIZON: Final = "beyond_horizon"
STATUS_NO_OUTDOOR: Final = "no_outdoor"
STATUS_AT_TARGET: Final = "at_target"
STATUS_UNRELIABLE: Final = "unreliable"  # learnt parameters are physically implausible
# target_mode climate: the current setpoint (e.g. a night setback) is below the room
STATUS_SETPOINT_BELOW_CURRENT: Final = "setpoint_below_current"
STATUS_UNHEATED: Final = "unheated"  # emitter type unheated: never a preheat

# Service fields
ATTR_CONFIG_ENTRY_ID: Final = "config_entry_id"
# House scenarios (Task 6.3): a sibling zone registering makes the zones that list it
# re-gather their house signal and refit once, this long after the last registration
# (zones that load together give one fit each); a configured heated sibling not loaded
# for longer than this adds the model-status reason ``sibling_unavailable``
SIBLING_FIT_DELAY_S: Final = 30
SIBLING_UNAVAILABLE_S: Final = 3600
REASON_SIBLING_UNAVAILABLE: Final = "sibling_unavailable"
