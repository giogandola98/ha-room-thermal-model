"""Turn Home Assistant states into model inputs (shared by live sampling and history).

Only standard Home Assistant attributes are used:

* ``climate``: state = HVAC mode, ``current_temperature``, ``temperature`` (target),
  ``hvac_action``;
* temperature sensors: numeric state with ``unit_of_measurement``;
* ``weather``: ``temperature`` attribute (+ ``temperature_unit``).

Rules:

* the climate is optional (a zone has a room sensor, a climate or both);
* indoor temperature: the room sensor when configured (no mixing: an unavailable room
  sensor gives no indoor value), else the climate ``current_temperature``;
* heating effort in the live and history paths: the zone's heat-signal adapter
  (:mod:`.adapters`, passed to :func:`build_sample`); the rules below are those of
  :func:`heating_effort`, the fallback without an adapter. An unheated zone has 0;
* heat source (optional): the boiler / heat pump really producing heat (on/off entity,
  or a numeric sensor such as the burner power: > 0 = on). The effort counts only while
  it is on: off → 0, unknown → not observed;
* heating effort: the effort sensor (% → 0..1, clamped) when it has a valid value, else
  ``hvac_action`` (``heating``/``preheating`` = 1, ``idle``/``off``/``fan``/``drying``/
  ``defrosting``/``cooling`` = 0, ``None`` or an unknown action = not observed). A climate
  without the ``hvac_action`` attribute falls back to: HVAC mode not ``off`` and target >
  current + 0.2 K → 1, else 0;
* outdoor temperature: a sample carries the raw outdoor sensor (``outdoor_c``) and the
  raw weather entity's ``temperature`` attribute (``weather_c``) side by side; the
  ``outdoor_mode`` combines them when the model reads them (:mod:`.rtm_core.outdoor`),
  so a mode change never rewrites stored data. :func:`outdoor_temperature` is that
  combination without the ``auto`` calibration: ``sensor`` (default) = the sensor when
  valid, else the weather; ``weather`` = the weather, else the sensor; ``min`` = the
  lower of the two when both are valid, else whichever is valid; ``auto`` = the weather,
  else the sensor (the coordinator adds the calibration offset and the shade cap);
  unknown when neither is;
* neighbour temperature (optional): the mean of the neighbouring rooms' temperature
  sensors that have a valid, recently reported value, each minus its long-run offset
  (``neighbor_mean``), so a dropped-out sensor does not make the mean jump; missing only
  when none is valid;
* "recently reported" for the indoor and the neighbour sensors is the learnt reporting
  interval of that sensor (:class:`GapTracker`: the larger of 3 × the 90th percentile of
  its last 50 gaps and 1.5 × the longest, 30 minutes at least), bounded by ``max_age``
  (the ``max_sensor_age`` option);
* setpoint: the climate ``temperature`` (target) attribute, carried into
  ``Sample.setpoint_c`` (None when the climate reports no target). It is not used as a
  learning input; the model reads it to tell when a thermostatic valve is throttling (the
  room sits just below its current setpoint) rather than heating at full power;
* a sample is ``excluded`` from learning while the climate is unavailable/unknown or
  actively cooling (the model only describes heating);
* a dead temperature sensor keeps its last state forever: the indoor value is missing
  when the state providing it was last *reported* (``State.last_reported``, also updated
  by reports of an unchanged value) more than ``max_age`` ago;
* ``preset_temperatures`` (Versatile Thermostat): ``climate_preset_temperature`` reads
  ``preset_temperatures["<preset>_temp"]``, the comfort temperature a preheat aims at
  while the current setpoint is a setback.

All temperatures are converted to °C.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.components.climate import (
    ATTR_CURRENT_TEMPERATURE,
    ATTR_HVAC_ACTION,
    ATTR_MAX_TEMP,
)
from homeassistant.const import (
    ATTR_TEMPERATURE,
    ATTR_UNIT_OF_MEASUREMENT,
    STATE_OFF,
    STATE_ON,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    UnitOfTemperature,
)
from homeassistant.core import State
from homeassistant.util.unit_conversion import TemperatureConverter

from .const import (
    CONF_ARRIVAL_SENSOR,
    CONF_CLIMATE,
    CONF_EFFORT_SENSOR,
    CONF_EMITTER_TYPE,
    CONF_HEAT_SOURCE,
    CONF_NEIGHBOR_SENSORS,
    CONF_OUTDOOR_MODE,
    CONF_OUTDOOR_SENSOR,
    CONF_ROOM_SENSOR,
    CONF_SOURCE_POWER,
    CONF_WEATHER,
    CONF_WINDOW_DIRECTION,
    CONF_WINDOW_SENSORS,
    COOLING_ACTIONS,
    DEFAULT_EMITTER_TYPE,
    DEFAULT_OUTDOOR_MODE,
    EMITTER_TYPES,
    EMITTER_UNHEATED,
    FALLBACK_EFFORT_MARGIN_K,
    HEATING_ACTIONS,
    NON_HEATING_ACTIONS,
    OUTDOOR_MODES,
    WINDOW_DIRECTION_NONE,
    WINDOW_DIRECTIONS,
)
from .rtm_core.base import Sample
from .rtm_core.features import neighbor_mean
from .rtm_core.outdoor import effective_outdoor

if TYPE_CHECKING:
    from .adapters import Adapter

INVALID_STATES = frozenset({STATE_UNAVAILABLE, STATE_UNKNOWN, ""})
ATTR_WEATHER_TEMPERATURE_UNIT = "temperature_unit"
COOL_MODES = frozenset({"cool"})


GAP_KEEP = 50  # gaps remembered per sensor
GAP_PERCENTILE = 0.9
GAP_FACTOR = 3.0
GAP_MIN_AGE = timedelta(minutes=30)
GAP_LONGEST_FACTOR = 1.5  # ... and at least this x the longest of the kept gaps
GAP_MIN_SAMPLES = 3  # gaps needed before the learnt age replaces the cap


class GapTracker:
    """Learns each sensor's reporting interval (adaptive staleness, spec §3.5).

    ``update`` is O(1) (one subtraction and a bounded append): it runs for every state
    event on the event loop. The percentile (at most 50 numbers) is computed lazily in
    ``max_age`` and cached until the next update of that sensor.
    """

    def __init__(self) -> None:
        self._last: dict[str, datetime] = {}
        self._gaps: dict[str, deque[float]] = {}
        self._cache: dict[str, float] = {}

    def update(self, entity_id: str, ts: datetime) -> None:
        """Record a report of ``entity_id`` at ``ts`` (not later than the last one: ignored)."""
        last = self._last.get(entity_id)
        if last is not None and ts <= last:
            return
        self._last[entity_id] = ts
        if last is None:
            return
        gaps = self._gaps.get(entity_id)
        if gaps is None:
            gaps = self._gaps[entity_id] = deque(maxlen=GAP_KEEP)
        gaps.append((ts - last).total_seconds())
        self._cache.pop(entity_id, None)

    def merge(self, other: GapTracker) -> None:
        """Adopt the gaps ``other`` learnt (a history replay) where it knows more than
        this tracker. The last report times are never imported: only live events set
        ``_last``, so the downtime across a restart is not recorded as a gap."""
        for entity_id, gaps in other._gaps.items():
            mine = self._gaps.get(entity_id)
            if mine is None or len(mine) < len(gaps):
                self._gaps[entity_id] = deque(gaps, maxlen=GAP_KEEP)
                self._cache.pop(entity_id, None)

    def to_dict(self) -> dict[str, list[float]]:
        """The learnt gaps (at most ``GAP_KEEP`` per sensor) for the main store; the last
        report times are not kept (the downtime across a restart is no gap)."""
        return {e: [round(g, 1) for g in gaps] for e, gaps in self._gaps.items() if gaps}

    @classmethod
    def from_dict(cls, data: Any, entities: Iterable[str]) -> GapTracker:
        """Restore the stored gaps of ``entities`` (the zone's current gap sensors);
        anything malformed is skipped."""
        tracker = cls()
        if not isinstance(data, dict):
            return tracker
        for entity_id in entities:
            raw = data.get(entity_id)
            if not isinstance(raw, list):
                continue
            gaps = [
                float(g)
                for g in raw
                if isinstance(g, (int, float)) and not isinstance(g, bool) and g > 0
            ]
            if gaps:
                tracker._gaps[entity_id] = deque(gaps[-GAP_KEEP:], maxlen=GAP_KEEP)
        return tracker

    def max_age(self, entity_id: str, cap: timedelta) -> timedelta:
        """``clamp(max(3 × p90, 1.5 × the longest of the last 50 gaps), 30 min, cap)``
        (``cap`` itself while too few gaps are known).

        Deviation from spec §3.5 (3 × p90 only): a sensor that reports on change goes quiet
        for a night, which p90 never sees; the longest-gap term keeps it current then.
        A bimodal sensor therefore goes to the cap."""
        gaps = self._gaps.get(entity_id)
        if not gaps or len(gaps) < GAP_MIN_SAMPLES:
            return cap
        seconds = self._cache.get(entity_id)
        if seconds is None:
            ordered = sorted(gaps)
            p90 = ordered[min(len(ordered) - 1, math.ceil(GAP_PERCENTILE * len(ordered)) - 1)]
            seconds = max(GAP_FACTOR * p90, GAP_LONGEST_FACTOR * ordered[-1])
            self._cache[entity_id] = seconds
        return min(cap, max(GAP_MIN_AGE, timedelta(seconds=seconds)))


def _age_limit(entity_id: str, max_age: timedelta, gaps: GapTracker | None) -> timedelta:
    return max_age if gaps is None else gaps.max_age(entity_id, max_age)


WINDOW_TOKEN = "@window="  # signature token of the main window direction


def _direction(value: Any) -> str | None:
    """A main window direction of the entry data (None: unset or not one of them)."""
    return value if value in WINDOW_DIRECTIONS and value != WINDOW_DIRECTION_NONE else None


@dataclass(frozen=True, slots=True)
class ZoneInputs:
    """Entity ids of one zone (from the config entry data).

    ``climate`` is optional (spec §3.7): a zone needs a room sensor or a climate. The
    indoor temperature comes from the room sensor, else the climate."""

    climate: str | None = None
    room_sensor: str | None = None
    effort_sensor: str | None = None
    heat_source: str | None = None
    outdoor_sensor: str | None = None
    weather: str | None = None
    arrival_sensor: str | None = None
    neighbor_sensors: tuple[str, ...] = ()
    outdoor_mode: str = DEFAULT_OUTDOOR_MODE
    heat_source_power: str | None = None  # numeric power sensor of the heat source
    unheated: bool = False  # room without its own heat source (u ≡ 0)
    emitter_type: str = DEFAULT_EMITTER_TYPE
    window_sensors: tuple[str, ...] = ()  # window / door contacts: reported openings
    window_direction: str | None = None  # main window direction (solar proxy), None = unset

    @classmethod
    def from_data(cls, data: Any) -> ZoneInputs:
        """Build from config entry data."""
        mode = data.get(CONF_OUTDOOR_MODE) or DEFAULT_OUTDOOR_MODE
        emitter = data.get(CONF_EMITTER_TYPE) or DEFAULT_EMITTER_TYPE
        if emitter not in EMITTER_TYPES:
            emitter = DEFAULT_EMITTER_TYPE
        unheated = emitter == EMITTER_UNHEATED
        return cls(
            climate=data.get(CONF_CLIMATE) or None,
            room_sensor=data.get(CONF_ROOM_SENSOR) or None,
            # an unheated zone has no heat signal: its heating inputs are ignored
            effort_sensor=None if unheated else data.get(CONF_EFFORT_SENSOR) or None,
            heat_source=None if unheated else data.get(CONF_HEAT_SOURCE) or None,
            outdoor_sensor=data.get(CONF_OUTDOOR_SENSOR) or None,
            weather=data.get(CONF_WEATHER) or None,
            arrival_sensor=data.get(CONF_ARRIVAL_SENSOR) or None,
            neighbor_sensors=_entity_tuple(data.get(CONF_NEIGHBOR_SENSORS)),
            outdoor_mode=mode if mode in OUTDOOR_MODES else DEFAULT_OUTDOOR_MODE,
            heat_source_power=None if unheated else data.get(CONF_SOURCE_POWER) or None,
            unheated=unheated,
            emitter_type=emitter,
            window_sensors=_entity_tuple(data.get(CONF_WINDOW_SENSORS)),
            window_direction=_direction(data.get(CONF_WINDOW_DIRECTION)),
        )

    @property
    def indoor_entity(self) -> str | None:
        """The entity giving the indoor temperature."""
        return self.room_sensor or self.climate

    @property
    def sample_entities(self) -> list[str]:
        """Entities whose states build a sample."""
        return [
            e
            for e in (
                self.climate,
                self.room_sensor,
                self.effort_sensor,
                self.heat_source,
                self.heat_source_power,
                self.outdoor_sensor,
                self.weather,
                *self.neighbor_sensors,
            )
            if e
        ]

    @property
    def signature(self) -> list[str]:
        """What the learnt data depends on: the sample entities, the outdoor mode, the
        emitter type and the main window direction (the solar proxy's facade: ``s`` was
        fitted on it).

        Defaults add nothing, so the signature of a zone set up before an option existed
        (or that leaves it unset) does not change.
        """
        extra = (
            []
            if self.outdoor_mode == DEFAULT_OUTDOOR_MODE
            else [f"@outdoor_mode={self.outdoor_mode}"]
        )
        if self.emitter_type != DEFAULT_EMITTER_TYPE:
            # another emitter type has another lag grid and prior: the data stay, the
            # parameters are refitted
            extra.append(f"@emitter={self.emitter_type}")
        if self.window_direction is not None:
            extra.append(f"{WINDOW_TOKEN}{self.window_direction}")
        return sorted(self.sample_entities) + extra

    @property
    def state_entities(self) -> list[str]:
        """Entities whose states a sample reads: the sample entities and the window
        sensors (the window sensors stay out of the signature: adding one keeps the
        parameters)."""
        return list(dict.fromkeys([*self.sample_entities, *self.window_sensors]))

    @property
    def all_entities(self) -> list[str]:
        """Every configured input entity."""
        return [
            *self.sample_entities,
            *([self.arrival_sensor] if self.arrival_sensor else []),
            *self.window_sensors,
        ]


def _entity_tuple(value: Any) -> tuple[str, ...]:
    """A list of entity ids (or a single one) as a tuple without duplicates."""
    if not value:
        return ()
    if isinstance(value, str):
        value = (value,)
    return tuple(dict.fromkeys(e for e in value if isinstance(e, str) and e))


def to_float(value: Any) -> float | None:
    """Parse a finite float (None otherwise)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def to_celsius(value: Any, unit: str | None) -> float | None:
    """Parse a temperature and convert it to °C (unknown units are taken as °C)."""
    number = to_float(value)
    if number is None:
        return None
    if unit in (UnitOfTemperature.FAHRENHEIT, UnitOfTemperature.KELVIN):
        return TemperatureConverter.convert(number, unit, UnitOfTemperature.CELSIUS)
    return number


def is_valid_state(state: State | None) -> bool:
    """True when the state exists and is neither unavailable nor unknown."""
    return state is not None and state.state not in INVALID_STATES


_valid = is_valid_state


def sensor_celsius(state: State | None) -> float | None:
    """Temperature of a sensor state in °C."""
    if not _valid(state):
        return None
    assert state is not None
    return to_celsius(state.state, state.attributes.get(ATTR_UNIT_OF_MEASUREMENT))


def climate_current(state: State | None, system_unit: str) -> float | None:
    """``current_temperature`` of a climate in °C (attributes use the system unit)."""
    if not _valid(state):
        return None
    assert state is not None
    return to_celsius(state.attributes.get(ATTR_CURRENT_TEMPERATURE), system_unit)


def climate_target(state: State | None, system_unit: str) -> float | None:
    """Target ``temperature`` of a climate in °C."""
    if not _valid(state):
        return None
    assert state is not None
    return to_celsius(state.attributes.get(ATTR_TEMPERATURE), system_unit)


ATTR_PRESET_TEMPERATURES = "preset_temperatures"


def climate_preset_temperature(state: State | None, preset: str, system_unit: str) -> float | None:
    """``preset_temperatures["<preset>_temp"]`` of a climate in °C (None when absent)."""
    if not _valid(state):
        return None
    assert state is not None
    presets = state.attributes.get(ATTR_PRESET_TEMPERATURES)
    if not isinstance(presets, dict):
        return None
    return to_celsius(presets.get(f"{preset}_temp"), system_unit)


def entity_celsius(state: State | None, system_unit: str) -> float | None:
    """Numeric state of a target sensor / input_number in °C (its unit, else the system unit)."""
    if not _valid(state):
        return None
    assert state is not None
    return to_celsius(state.state, state.attributes.get(ATTR_UNIT_OF_MEASUREMENT) or system_unit)


def state_age(state: State | None, ts: datetime) -> timedelta | None:
    """Time since the state was last reported (an unchanged value counts as a report)."""
    if state is None:
        return None
    reported = getattr(state, "last_reported", None) or state.last_updated
    return max(timedelta(0), ts - reported)


def climate_max_temp(state: State | None, system_unit: str) -> float | None:
    """Maximum setpoint (``max_temp``) of a climate in °C."""
    if not _valid(state):
        return None
    assert state is not None
    return to_celsius(state.attributes.get(ATTR_MAX_TEMP), system_unit)


def weather_temperature(state: State | None, system_unit: str) -> float | None:
    """Current outdoor temperature reported by a weather entity in °C."""
    if not _valid(state):
        return None
    assert state is not None
    unit = state.attributes.get(ATTR_WEATHER_TEMPERATURE_UNIT) or system_unit
    return to_celsius(state.attributes.get(ATTR_TEMPERATURE), unit)


def effort_from_sensor(state: State | None) -> float | None:
    """Effort sensor in % → 0..1 (clamped), None when invalid."""
    if not _valid(state):
        return None
    assert state is not None
    value = to_float(state.state)
    if value is None:
        return None
    return min(1.0, max(0.0, value / 100.0))


def effort_from_climate(state: State | None, system_unit: str) -> float | None:
    """Effort derived from ``hvac_action`` (or the target/current fallback)."""
    if not _valid(state):
        return None
    assert state is not None
    if ATTR_HVAC_ACTION in state.attributes:
        action = state.attributes[ATTR_HVAC_ACTION]
        if action is None:
            return None  # reported but unknown right now: not observed
        if str(action) in HEATING_ACTIONS:
            return 1.0
        if str(action) in NON_HEATING_ACTIONS:
            return 0.0
        return None
    # The climate does not report hvac_action at all: infer it from mode and setpoint.
    if state.state == STATE_OFF:
        return 0.0
    target = climate_target(state, system_unit)
    current = climate_current(state, system_unit)
    if target is None or current is None:
        return 0.0
    return 1.0 if target > current + FALLBACK_EFFORT_MARGIN_K else 0.0


def climate_cooling(state: State | None) -> bool:
    """True while the climate is cooling (not described by the heating model)."""
    if not _valid(state):
        return False
    assert state is not None
    action = state.attributes.get(ATTR_HVAC_ACTION)
    if action is not None:
        return str(action) in COOLING_ACTIONS
    return state.state in COOL_MODES


def indoor_temperature(
    inputs: ZoneInputs,
    states: dict[str, State | None],
    system_unit: str,
    ts: datetime | None = None,
    max_age: timedelta | None = None,
    gaps: GapTracker | None = None,
) -> float | None:
    """Indoor temperature in °C (None when its state is older than its age limit at ``ts``:
    the learnt reporting interval when ``gaps`` knows it, never above ``max_age``)."""
    entity = inputs.indoor_entity
    if entity is None:
        return None
    state = states.get(entity)
    if ts is not None and max_age is not None:
        age = state_age(state, ts)
        if age is not None and age > _age_limit(entity, max_age, gaps):
            return None
    if inputs.room_sensor:
        return sensor_celsius(state)
    return climate_current(state, system_unit)


def outdoor_sources(
    inputs: ZoneInputs, states: dict[str, State | None], system_unit: str
) -> tuple[float | None, float | None]:
    """The raw outdoor sensor and the raw weather temperature in °C (None = none)."""
    sensor = sensor_celsius(states.get(inputs.outdoor_sensor)) if inputs.outdoor_sensor else None
    weather = (
        weather_temperature(states.get(inputs.weather), system_unit) if inputs.weather else None
    )
    return sensor, weather


def weather_cloud(inputs: ZoneInputs, states: dict[str, State | None]) -> float | None:
    """The weather entity's ``cloud_coverage`` in % (None: no weather entity, invalid,
    or no such attribute), for the solar proxy."""
    state = states.get(inputs.weather) if inputs.weather else None
    if not _valid(state):
        return None
    assert state is not None
    return to_float(state.attributes.get("cloud_coverage"))


WINDOW_OPEN_STATES = frozenset({"on", "open"})


def window_open(inputs: ZoneInputs, states: dict[str, State | None]) -> bool | None:
    """Whether a window / door sensor of the zone reports open (``on``, or ``open`` for
    a cover-like entity): True when any does, False when every valid one is closed, None
    without window sensors or when none has a valid state (spec §3.5)."""
    known = [
        s.state in WINDOW_OPEN_STATES
        for e in inputs.window_sensors
        if _valid(s := states.get(e)) and s is not None
    ]
    return any(known) if known else None


def outdoor_temperature(
    inputs: ZoneInputs, states: dict[str, State | None], system_unit: str
) -> float | None:
    """Outdoor temperature in °C, combining the sensor and the weather by ``outdoor_mode``
    (``auto`` without its calibration: the weather, else the sensor)."""
    sensor, weather = outdoor_sources(inputs, states, system_unit)
    return effective_outdoor(inputs.outdoor_mode, sensor, weather, None, 0.0, None, None)


def neighbor_temperature(
    inputs: ZoneInputs,
    states: dict[str, State | None],
    ts: datetime | None = None,
    max_age: timedelta | None = None,
    gaps: GapTracker | None = None,
    offsets: dict[str, float] | None = None,
) -> float | None:
    """Mean temperature of the neighbouring rooms that are valid and recently reported,
    each minus its offset (None when none is)."""
    if not inputs.neighbor_sensors:
        return None
    values: dict[str, float | None] = {}
    for entity in inputs.neighbor_sensors:
        state = states.get(entity)
        value = sensor_celsius(state)
        if value is not None and ts is not None and max_age is not None:
            age = state_age(state, ts)
            if age is not None and age > _age_limit(entity, max_age, gaps):
                value = None
        values[entity] = value
    return neighbor_mean(values, offsets or {})


def heat_source_on(state: State | None) -> bool | None:
    """Heat source producing heat: on/off states, or a number > 0. None when unknown."""
    if not _valid(state):
        return None
    assert state is not None
    if state.state in (STATE_ON, STATE_OFF):
        return state.state == STATE_ON
    value = to_float(state.state)
    return None if value is None else value > 0


def heating_effort(
    inputs: ZoneInputs, states: dict[str, State | None], system_unit: str
) -> float | None:
    """Heating effort in [0, 1] (sensor, else derived from the climate), gated by the
    heat source when one is configured."""
    effort = _room_effort(inputs, states, system_unit)
    if inputs.heat_source is None or effort is None or effort == 0.0:
        return effort
    on = heat_source_on(states.get(inputs.heat_source))
    if on is None:
        return None
    return effort if on else 0.0


def _room_effort(
    inputs: ZoneInputs, states: dict[str, State | None], system_unit: str
) -> float | None:
    if inputs.effort_sensor:
        value = effort_from_sensor(states.get(inputs.effort_sensor))
        if value is not None:
            return value
    return effort_from_climate(states.get(inputs.climate) if inputs.climate else None, system_unit)


def build_sample(
    inputs: ZoneInputs,
    states: dict[str, State | None],
    ts: datetime,
    system_unit: str,
    max_age: timedelta | None = None,
    gaps: GapTracker | None = None,
    neighbor_offsets: dict[str, float] | None = None,
    adapter: Adapter | None = None,
) -> Sample:
    """Build one model sample from the current states of the zone's inputs.

    ``adapter``: the zone's heat-signal adapter (:class:`~.adapters.AdapterCache`); without
    one the effort is :func:`heating_effort`. A sample is excluded while the climate (when
    there is one) is invalid or cooling."""
    climate = states.get(inputs.climate) if inputs.climate else None
    if adapter is not None:
        effort = adapter.read(states, system_unit, ts).u
    elif inputs.unheated:
        effort = 0.0
    else:
        effort = heating_effort(inputs, states, system_unit)
    sensor, weather = outdoor_sources(inputs, states, system_unit)
    return Sample(
        ts=ts,
        indoor_c=indoor_temperature(inputs, states, system_unit, ts, max_age, gaps),
        outdoor_c=sensor,
        weather_c=weather,
        cloud_pct=weather_cloud(inputs, states),
        effort=effort,
        excluded=(inputs.climate is not None and not _valid(climate)) or climate_cooling(climate),
        setpoint_c=climate_target(climate, system_unit),
        neighbor_c=neighbor_temperature(inputs, states, ts, max_age, gaps, neighbor_offsets),
        window_open=window_open(inputs, states),
    )
