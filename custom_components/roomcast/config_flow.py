"""Config, reconfigure and options flow (one config entry per zone).

Three short steps (spec §3.7): *room* (name, room sensor and / or climate, emitter type),
*heating* (skipped for an unheated room: climate, heat source, demand %, source power;
the form shows the heat signal it detected) and *surroundings* (outdoor sensor, weather,
neighbours, windows, arrival sensor). Reconfigure runs the same steps pre-filled and never
touches the stores (main, archive, v1 backup); everything else is in the options.
"""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlowWithReload,
)
from homeassistant.core import callback
from homeassistant.helpers.selector import (
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
)

from .adapters import resolve_adapter
from .const import (
    ARCHIVE_DAYS_MAX,
    ARCHIVE_DAYS_MIN,
    ARRIVAL_HOLD_MAX,
    ARRIVAL_HOLD_MIN,
    ARRIVAL_SUGGESTIONS,
    CONF_ARCHIVE_DAYS,
    CONF_ARRIVAL_HOLD_MINUTES,
    CONF_ARRIVAL_SENSOR,
    CONF_CLIMATE,
    CONF_EFFORT_SENSOR,
    CONF_EMITTER_TYPE,
    CONF_HALF_LIFE_DAYS,
    CONF_HEAT_SOURCE,
    CONF_HISTORY_DAYS,
    CONF_HOUSE_SCENARIO,
    CONF_LEAD_QUANTILE,
    CONF_MAX_PREHEAT_MINUTES,
    CONF_MAX_SENSOR_AGE_MINUTES,
    CONF_NEIGHBOR_SENSORS,
    CONF_OUTDOOR_MODE,
    CONF_OUTDOOR_SENSOR,
    CONF_PREHEAT_PRESET,
    CONF_ROOM_SENSOR,
    CONF_SOURCE_POWER,
    CONF_TARGET_ENTITY,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_UPDATE_INTERVAL_MINUTES,
    CONF_WEATHER,
    CONF_WINDOW_DIRECTION,
    CONF_WINDOW_SENSORS,
    CONF_ZONE_NAME,
    CONFIG_MINOR_VERSION,
    CONFIG_VERSION,
    DEFAULT_ARCHIVE_DAYS,
    DEFAULT_ARRIVAL_HOLD_MINUTES,
    DEFAULT_EMITTER_TYPE,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_HISTORY_DAYS,
    DEFAULT_HOUSE_SCENARIO,
    DEFAULT_LEAD_QUANTILE,
    DEFAULT_MAX_PREHEAT_MINUTES,
    DEFAULT_MAX_SENSOR_AGE_MINUTES,
    DEFAULT_OUTDOOR_MODE,
    DEFAULT_PREHEAT_PRESET,
    DEFAULT_TARGET_MODE,
    DEFAULT_TARGET_TEMPERATURE,
    DEFAULT_UPDATE_INTERVAL_MINUTES,
    DOMAIN,
    EMITTER_FLOOR,
    EMITTER_TYPES,
    EMITTER_UNHEATED,
    FLOOR_MAX_PREHEAT_MINUTES,
    HALF_LIFE_DAYS_MAX,
    HALF_LIFE_DAYS_MIN,
    HISTORY_DAYS_MAX,
    HISTORY_DAYS_MIN,
    HOUSE_SCENARIOS,
    LEAD_QUANTILE_MAX,
    LEAD_QUANTILE_MIN,
    MAX_PREHEAT_MAX,
    MAX_PREHEAT_MIN,
    MAX_SENSOR_AGE_MAX,
    MAX_SENSOR_AGE_MIN,
    NEW_ZONE_OUTDOOR_MODE,
    OUTDOOR_MODES,
    PRESET_SUGGESTIONS,
    TARGET_MODE_CLIMATE,
    TARGET_MODE_CLIMATE_PRESET,
    TARGET_MODE_ENTITY,
    TARGET_MODE_FIXED,
    TARGET_TEMPERATURE_MAX,
    TARGET_TEMPERATURE_MIN,
    TARGET_TEMPERATURE_STEP,
    UPDATE_INTERVAL_MAX,
    UPDATE_INTERVAL_MIN,
    WINDOW_DIRECTION_NONE,
    WINDOW_DIRECTIONS,
)
from .inputs import ZoneInputs
from .legacy import CONF_LEGACY_ENTRY_ID, async_import_legacy, legacy_entries, legacy_entry

ROOM_KEYS = (CONF_ZONE_NAME, CONF_ROOM_SENSOR, CONF_CLIMATE, CONF_EMITTER_TYPE)
HEATING_KEYS = (CONF_CLIMATE, CONF_HEAT_SOURCE, CONF_EFFORT_SENSOR, CONF_SOURCE_POWER)
SURROUNDING_KEYS = (
    CONF_OUTDOOR_SENSOR,
    CONF_WEATHER,
    CONF_OUTDOOR_MODE,
    CONF_NEIGHBOR_SENSORS,
    CONF_WINDOW_SENSORS,
    CONF_WINDOW_DIRECTION,
    CONF_ARRIVAL_SENSOR,
)
NO_ADAPTER = "none"  # the heating step's placeholder when no climate is set


def _number(minimum: float, maximum: float, step: float, unit: str | None = None) -> NumberSelector:
    config = NumberSelectorConfig(min=minimum, max=maximum, step=step, mode=NumberSelectorMode.BOX)
    if unit:
        config["unit_of_measurement"] = unit
    return NumberSelector(config)


def _select(options: tuple[str, ...] | list[str], key: str, list_mode: bool = False) -> Any:
    return SelectSelector(
        SelectSelectorConfig(
            options=list(options),
            translation_key=key,
            mode=SelectSelectorMode.LIST if list_mode else SelectSelectorMode.DROPDOWN,
        )
    )


def _temperature_sensor(multiple: bool = False) -> EntitySelector:
    return EntitySelector(
        EntitySelectorConfig(domain="sensor", device_class="temperature", multiple=multiple)
    )


def _target_fields() -> dict[Any, Any]:
    return {
        vol.Required(CONF_TARGET_MODE, default=DEFAULT_TARGET_MODE): _select(
            [
                TARGET_MODE_FIXED,
                TARGET_MODE_CLIMATE,
                TARGET_MODE_CLIMATE_PRESET,
                TARGET_MODE_ENTITY,
            ],
            CONF_TARGET_MODE,
            list_mode=True,
        ),
        vol.Required(CONF_TARGET_TEMPERATURE, default=DEFAULT_TARGET_TEMPERATURE): _number(
            TARGET_TEMPERATURE_MIN, TARGET_TEMPERATURE_MAX, TARGET_TEMPERATURE_STEP, "°C"
        ),
        vol.Optional(CONF_PREHEAT_PRESET, default=DEFAULT_PREHEAT_PRESET): SelectSelector(
            SelectSelectorConfig(
                options=list(PRESET_SUGGESTIONS),
                custom_value=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Optional(CONF_TARGET_ENTITY): EntitySelector(
            EntitySelectorConfig(domain=["sensor", "input_number", "number"])
        ),
    }


def _room_schema() -> vol.Schema:
    return vol.Schema(
        {
            vol.Required(CONF_ZONE_NAME): TextSelector(),
            vol.Optional(CONF_ROOM_SENSOR): _temperature_sensor(),
            vol.Optional(CONF_CLIMATE): EntitySelector(EntitySelectorConfig(domain="climate")),
            vol.Required(CONF_EMITTER_TYPE, default=DEFAULT_EMITTER_TYPE): _select(
                EMITTER_TYPES, CONF_EMITTER_TYPE, list_mode=True
            ),
        }
    )


def _heating_schema() -> vol.Schema:
    return vol.Schema(
        {
            vol.Optional(CONF_CLIMATE): EntitySelector(EntitySelectorConfig(domain="climate")),
            vol.Optional(CONF_HEAT_SOURCE): EntitySelector(
                EntitySelectorConfig(domain=["binary_sensor", "switch", "input_boolean", "sensor"])
            ),
            vol.Optional(CONF_EFFORT_SENSOR): EntitySelector(
                EntitySelectorConfig(domain=["sensor", "number", "input_number"])
            ),
            vol.Optional(CONF_SOURCE_POWER): EntitySelector(EntitySelectorConfig(domain="sensor")),
        }
    )


def _surroundings_schema(outdoor_mode: str) -> vol.Schema:
    return vol.Schema(
        {
            vol.Optional(CONF_OUTDOOR_SENSOR): _temperature_sensor(),
            vol.Optional(CONF_WEATHER): EntitySelector(EntitySelectorConfig(domain="weather")),
            vol.Optional(CONF_OUTDOOR_MODE, default=outdoor_mode): _select(
                OUTDOOR_MODES, CONF_OUTDOOR_MODE
            ),
            vol.Optional(CONF_NEIGHBOR_SENSORS): _temperature_sensor(multiple=True),
            vol.Optional(CONF_WINDOW_SENSORS): EntitySelector(
                EntitySelectorConfig(domain=["binary_sensor", "input_boolean"], multiple=True)
            ),
            vol.Optional(CONF_WINDOW_DIRECTION, default=WINDOW_DIRECTION_NONE): _select(
                WINDOW_DIRECTIONS, CONF_WINDOW_DIRECTION
            ),
            vol.Optional(CONF_ARRIVAL_SENSOR): EntitySelector(
                EntitySelectorConfig(domain="sensor", device_class="timestamp")
            ),
        }
    )


def _without(data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k not in keys}


def _clean(user_input: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Keep non-empty values of ``keys``."""
    return {k: user_input[k] for k in keys if user_input.get(k)}


def emitter_max_preheat(emitter: str | None) -> int:
    """Default of ``max_preheat_minutes`` for an emitter type (spec §3.3)."""
    return FLOOR_MAX_PREHEAT_MINUTES if emitter == EMITTER_FLOOR else DEFAULT_MAX_PREHEAT_MINUTES


class RoomThermalModelConfigFlow(ConfigFlow, domain=DOMAIN):
    """Add or reconfigure a zone."""

    VERSION = CONFIG_VERSION
    MINOR_VERSION = CONFIG_MINOR_VERSION

    def __init__(self) -> None:
        """Initialize the flow."""
        self._data: dict[str, Any] = {}
        self._entry: ConfigEntry | None = None  # the zone being reconfigured
        self._legacy_declined = False

    # ------------------------------------------------------------------ helpers

    def _others(self) -> list[ConfigEntry]:
        own = self._entry.entry_id if self._entry else None
        return [e for e in self._async_current_entries() if e.entry_id != own]

    def _in_use(self, key: str, entity_id: str | None) -> bool:
        """True when another zone uses ``entity_id`` as its ``key`` (Review Focus 4)."""
        return bool(entity_id) and any(e.data.get(key) == entity_id for e in self._others())

    def _validate_room(self, user_input: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
        errors: dict[str, str] = {}
        name = str(user_input.get(CONF_ZONE_NAME, "")).strip()
        room = user_input.get(CONF_ROOM_SENSOR) or None
        climate = user_input.get(CONF_CLIMATE) or None
        emitter = user_input.get(CONF_EMITTER_TYPE) or DEFAULT_EMITTER_TYPE
        if not name:
            errors[CONF_ZONE_NAME] = "name_required"
        if not room and not climate:
            errors["base"] = "need_temperature_source"
        if self._in_use(CONF_ROOM_SENSOR, room):
            errors[CONF_ROOM_SENSOR] = "sensor_in_use"
        if self._in_use(CONF_CLIMATE, climate):
            errors[CONF_CLIMATE] = "climate_in_use"
        room_data = {CONF_ZONE_NAME: name, CONF_EMITTER_TYPE: emitter}
        if room:
            room_data[CONF_ROOM_SENSOR] = room
        if climate:
            room_data[CONF_CLIMATE] = climate
        return errors, room_data

    async def _async_after_room(self, room_data: dict[str, Any]) -> ConfigFlowResult:
        self._data = {**_without(self._data, ROOM_KEYS), **room_data}
        if room_data[CONF_EMITTER_TYPE] == EMITTER_UNHEATED:
            # no heat signal: the heating inputs go (the climate may stay as the indoor
            # temperature source)
            self._data = _without(
                self._data, (CONF_HEAT_SOURCE, CONF_EFFORT_SENSOR, CONF_SOURCE_POWER)
            )
            return await self.async_step_surroundings()
        return await self.async_step_heating()

    def _detected(self, climate: str | None) -> str:
        """Name of the adapter the climate's current state selects (``none`` without one)."""
        if not climate:
            return NO_ADAPTER
        inputs = ZoneInputs(climate=climate)
        return resolve_adapter(inputs, {climate: self.hass.states.get(climate)}).name

    # ------------------------------------------------------------------ steps

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Room: name, room sensor and / or climate, emitter type.

        While zones of the former domain ``room_thermal_model`` are left, offer to import
        them first (:mod:`.legacy`)."""
        if user_input is None and not self._legacy_declined and legacy_entries(self.hass):
            return await self.async_step_legacy()
        errors: dict[str, str] = {}
        if user_input is not None:
            errors, room_data = self._validate_room(user_input)
            if not errors:
                return await self._async_after_room(room_data)
        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(_room_schema(), user_input or {}),
            errors=errors,
        )

    async def async_step_legacy(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Import the Room Thermal Model zones, or set up a new zone."""
        return self.async_show_menu(
            step_id="legacy",
            menu_options=["import_legacy", "new_zone"],
            description_placeholders={
                "zones": ", ".join(e.title for e in legacy_entries(self.hass))
            },
        )

    async def async_step_import_legacy(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Import every Room Thermal Model zone: settings, entities, device, learnt data."""
        imported = await async_import_legacy(self.hass)
        if not imported:
            return self.async_abort(reason="legacy_import_failed")
        return self.async_abort(
            reason="legacy_imported", description_placeholders={"zones": ", ".join(imported)}
        )

    async def async_step_new_zone(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Set up a new zone instead of importing."""
        self._legacy_declined = True
        return await self.async_step_user()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """The same steps, pre-filled with the zone's current values."""
        self._entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            errors, room_data = self._validate_room(user_input)
            if not errors:
                if not self._data:
                    self._data = dict(self._entry.data)
                return await self._async_after_room(room_data)
        current = {CONF_EMITTER_TYPE: DEFAULT_EMITTER_TYPE, **self._entry.data}
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(_room_schema(), user_input or current),
            errors=errors,
        )

    async def async_step_heating(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Heating signal: climate (pre-filled), heat source, demand %, source power."""
        errors: dict[str, str] = {}
        if user_input is not None:
            climate = user_input.get(CONF_CLIMATE) or None
            if not climate and not self._data.get(CONF_ROOM_SENSOR):
                errors["base"] = "need_temperature_source"
            elif not climate and (
                fields := [k for k in (CONF_EFFORT_SENSOR, CONF_SOURCE_POWER) if user_input.get(k)]
            ):
                # both are read through the thermostat's demand (adapters DemandPercent,
                # SourcePower): without a climate they would be ignored
                errors.update(dict.fromkeys(fields, "needs_climate"))
            elif not climate and not user_input.get(CONF_HEAT_SOURCE):
                errors["base"] = "need_heat_signal"
            elif self._in_use(CONF_CLIMATE, climate):
                errors[CONF_CLIMATE] = "climate_in_use"
            else:
                self._data = {
                    **_without(self._data, HEATING_KEYS),
                    **_clean(user_input, HEATING_KEYS),
                }
                return await self.async_step_surroundings()
        suggested = user_input if user_input is not None else self._data
        return self.async_show_form(
            step_id="heating",
            data_schema=self.add_suggested_values_to_schema(_heating_schema(), suggested),
            errors=errors,
            description_placeholders={"detected": self._detected(suggested.get(CONF_CLIMATE))},
        )

    async def async_step_surroundings(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Outdoor sensor, weather, neighbours, windows, arrival sensor."""
        if user_input is not None:
            data = {
                **_without(self._data, SURROUNDING_KEYS),
                **_clean(
                    user_input,
                    (
                        CONF_OUTDOOR_SENSOR,
                        CONF_WEATHER,
                        CONF_NEIGHBOR_SENSORS,
                        CONF_WINDOW_SENSORS,
                        CONF_ARRIVAL_SENSOR,
                    ),
                ),
            }
            mode = user_input.get(CONF_OUTDOOR_MODE) or DEFAULT_OUTDOOR_MODE
            if mode != DEFAULT_OUTDOOR_MODE:  # an absent key reads as the default
                data[CONF_OUTDOOR_MODE] = mode
            direction = user_input.get(CONF_WINDOW_DIRECTION) or WINDOW_DIRECTION_NONE
            if direction != WINDOW_DIRECTION_NONE:
                data[CONF_WINDOW_DIRECTION] = direction
            return await self._async_finish(data)
        if self._entry is not None:
            mode = self._data.get(CONF_OUTDOOR_MODE) or DEFAULT_OUTDOOR_MODE
            suggested = dict(self._data)
        else:
            mode = NEW_ZONE_OUTDOOR_MODE
            suggested = dict(self._data)
            arrival = next((e for e in ARRIVAL_SUGGESTIONS if self.hass.states.get(e)), None)
            if arrival:
                suggested.setdefault(CONF_ARRIVAL_SENSOR, arrival)
        zone_sensors = sorted(
            {e.data[CONF_ROOM_SENSOR] for e in self._others() if e.data.get(CONF_ROOM_SENSOR)}
        )
        return self.async_show_form(
            step_id="surroundings",
            data_schema=self.add_suggested_values_to_schema(_surroundings_schema(mode), suggested),
            description_placeholders={"zone_sensors": ", ".join(zone_sensors) or "-"},
        )

    async def _async_finish(self, data: dict[str, Any]) -> ConfigFlowResult:
        name = data[CONF_ZONE_NAME]
        if self._entry is not None:
            return self.async_update_reload_and_abort(self._entry, title=name, data=data)
        await self.async_set_unique_id(data.get(CONF_CLIMATE) or data[CONF_ROOM_SENSOR])
        self._abort_if_unique_id_configured()
        options = {
            CONF_TARGET_MODE: DEFAULT_TARGET_MODE,
            CONF_TARGET_TEMPERATURE: DEFAULT_TARGET_TEMPERATURE,
            CONF_PREHEAT_PRESET: DEFAULT_PREHEAT_PRESET,
            CONF_HALF_LIFE_DAYS: DEFAULT_HALF_LIFE_DAYS,
            CONF_HISTORY_DAYS: DEFAULT_HISTORY_DAYS,
            CONF_UPDATE_INTERVAL_MINUTES: DEFAULT_UPDATE_INTERVAL_MINUTES,
            CONF_HOUSE_SCENARIO: DEFAULT_HOUSE_SCENARIO,
        }
        return self.async_create_entry(title=name, data=data, options=options)

    async def async_step_import(self, import_data: dict[str, Any]) -> ConfigFlowResult:
        """A zone of the former domain ``room_thermal_model``: the same title, data, options
        and unique id; the entry takes over the old zone at its setup
        (:func:`custom_components.roomcast.legacy.async_adopt_legacy`)."""
        from . import migrate_entry_payload  # noqa: PLC0415 - the package imports this module

        old = legacy_entry(self.hass, import_data[CONF_LEGACY_ENTRY_ID])
        if old is None:
            return self.async_abort(reason="legacy_missing")
        if (old.version, old.minor_version) > (CONFIG_VERSION, CONFIG_MINOR_VERSION):
            return self.async_abort(reason="legacy_newer")
        data, options = migrate_entry_payload(
            old.version, old.minor_version, dict(old.data), dict(old.options)
        )
        await self.async_set_unique_id(
            old.unique_id or data.get(CONF_CLIMATE) or data[CONF_ROOM_SENSOR]
        )
        self._abort_if_unique_id_configured()
        return self.async_create_entry(
            title=old.title, data={**data, CONF_LEGACY_ENTRY_ID: old.entry_id}, options=options
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: Any) -> RoomThermalModelOptionsFlow:
        """Return the options flow."""
        return RoomThermalModelOptionsFlow()


class RoomThermalModelOptionsFlow(OptionsFlowWithReload):
    """Target, prediction and learning options (the entry reloads on change)."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Manage options. Options this form does not show are kept."""
        emitter_default = emitter_max_preheat(self.config_entry.data.get(CONF_EMITTER_TYPE))
        current = {
            CONF_TARGET_MODE: DEFAULT_TARGET_MODE,
            CONF_TARGET_TEMPERATURE: DEFAULT_TARGET_TEMPERATURE,
            CONF_HALF_LIFE_DAYS: DEFAULT_HALF_LIFE_DAYS,
            CONF_HISTORY_DAYS: DEFAULT_HISTORY_DAYS,
            CONF_UPDATE_INTERVAL_MINUTES: DEFAULT_UPDATE_INTERVAL_MINUTES,
            CONF_ARRIVAL_HOLD_MINUTES: DEFAULT_ARRIVAL_HOLD_MINUTES,
            CONF_PREHEAT_PRESET: DEFAULT_PREHEAT_PRESET,
            CONF_MAX_SENSOR_AGE_MINUTES: DEFAULT_MAX_SENSOR_AGE_MINUTES,
            CONF_LEAD_QUANTILE: DEFAULT_LEAD_QUANTILE,
            CONF_HOUSE_SCENARIO: DEFAULT_HOUSE_SCENARIO,
            CONF_ARCHIVE_DAYS: DEFAULT_ARCHIVE_DAYS,
            **self.config_entry.options,
        }
        outdoor_mode = self.config_entry.data.get(CONF_OUTDOOR_MODE) or DEFAULT_OUTDOOR_MODE
        direction = self.config_entry.data.get(CONF_WINDOW_DIRECTION) or WINDOW_DIRECTION_NONE
        if user_input is not None:
            mode = user_input.get(CONF_OUTDOOR_MODE, outdoor_mode)
            new_direction = user_input.get(CONF_WINDOW_DIRECTION, direction)
            mode_changed = mode != outdoor_mode and mode in OUTDOOR_MODES
            direction_changed = new_direction != direction and new_direction in WINDOW_DIRECTIONS
            data_changed = mode_changed or direction_changed
            if data_changed:
                # the outdoor mode is part of the zone's inputs (entry data, signature) and
                # the window direction is set with the surroundings (entry data): changed
                # here, they are written there (spec §3.7 lists the mode as an option)
                data = _without(
                    dict(self.config_entry.data), (CONF_OUTDOOR_MODE, CONF_WINDOW_DIRECTION)
                )
                mode = mode if mode_changed else outdoor_mode
                new_direction = new_direction if direction_changed else direction
                if mode != DEFAULT_OUTDOOR_MODE:
                    data[CONF_OUTDOOR_MODE] = mode
                if new_direction != WINDOW_DIRECTION_NONE:
                    data[CONF_WINDOW_DIRECTION] = new_direction
                self.hass.config_entries.async_update_entry(self.config_entry, data=data)
            user_input = _without(user_input, (CONF_OUTDOOR_MODE, CONF_WINDOW_DIRECTION))
            merged = {**current, **user_input}
            data = {
                **current,
                CONF_TARGET_MODE: merged[CONF_TARGET_MODE],
                CONF_TARGET_TEMPERATURE: float(merged[CONF_TARGET_TEMPERATURE]),
                CONF_HALF_LIFE_DAYS: float(merged[CONF_HALF_LIFE_DAYS]),
                CONF_HISTORY_DAYS: int(merged[CONF_HISTORY_DAYS]),
                CONF_UPDATE_INTERVAL_MINUTES: int(merged[CONF_UPDATE_INTERVAL_MINUTES]),
                CONF_ARRIVAL_HOLD_MINUTES: int(merged[CONF_ARRIVAL_HOLD_MINUTES]),
                CONF_PREHEAT_PRESET: str(merged[CONF_PREHEAT_PRESET] or DEFAULT_PREHEAT_PRESET),
                CONF_MAX_SENSOR_AGE_MINUTES: int(merged[CONF_MAX_SENSOR_AGE_MINUTES]),
                CONF_LEAD_QUANTILE: float(merged[CONF_LEAD_QUANTILE]),
                CONF_HOUSE_SCENARIO: str(merged[CONF_HOUSE_SCENARIO]),
                CONF_ARCHIVE_DAYS: int(merged[CONF_ARCHIVE_DAYS]),
            }
            data.pop(CONF_TARGET_ENTITY, None)
            if user_input.get(CONF_TARGET_ENTITY):
                data[CONF_TARGET_ENTITY] = user_input[CONF_TARGET_ENTITY]
            # left at the emitter type's default, the cap is not stored: it then follows
            # the emitter type if that changes
            data.pop(CONF_MAX_PREHEAT_MINUTES, None)
            cap = user_input.get(CONF_MAX_PREHEAT_MINUTES)
            if cap is not None and int(cap) != emitter_default:
                data[CONF_MAX_PREHEAT_MINUTES] = int(cap)
            if data_changed and data == dict(self.config_entry.options):
                # OptionsFlowWithReload reloads only when the options change: a change of
                # the outdoor mode or the window direction alone (entry data) reloads
                # here, never twice
                self.hass.config_entries.async_schedule_reload(self.config_entry.entry_id)
            return self.async_create_entry(data=data)
        suggested = {
            CONF_MAX_PREHEAT_MINUTES: emitter_default,
            CONF_OUTDOOR_MODE: outdoor_mode,
            CONF_WINDOW_DIRECTION: direction,
            **current,
        }
        schema = vol.Schema(
            {
                **_target_fields(),
                vol.Optional(CONF_LEAD_QUANTILE): _number(
                    LEAD_QUANTILE_MIN, LEAD_QUANTILE_MAX, 0.05
                ),
                vol.Optional(CONF_HOUSE_SCENARIO): _select(HOUSE_SCENARIOS, CONF_HOUSE_SCENARIO),
                vol.Optional(CONF_OUTDOOR_MODE): _select(OUTDOOR_MODES, CONF_OUTDOOR_MODE),
                vol.Optional(CONF_WINDOW_DIRECTION): _select(
                    WINDOW_DIRECTIONS, CONF_WINDOW_DIRECTION
                ),
                vol.Optional(CONF_MAX_PREHEAT_MINUTES): _number(
                    MAX_PREHEAT_MIN, MAX_PREHEAT_MAX, 10, "min"
                ),
                vol.Optional(CONF_ARCHIVE_DAYS): _number(
                    ARCHIVE_DAYS_MIN, ARCHIVE_DAYS_MAX, 1, "d"
                ),
                vol.Required(CONF_HALF_LIFE_DAYS): _number(
                    HALF_LIFE_DAYS_MIN, HALF_LIFE_DAYS_MAX, 1, "d"
                ),
                vol.Required(CONF_HISTORY_DAYS): _number(
                    HISTORY_DAYS_MIN, HISTORY_DAYS_MAX, 1, "d"
                ),
                vol.Required(CONF_UPDATE_INTERVAL_MINUTES): _number(
                    UPDATE_INTERVAL_MIN, UPDATE_INTERVAL_MAX, 1, "min"
                ),
                vol.Optional(CONF_ARRIVAL_HOLD_MINUTES): _number(
                    ARRIVAL_HOLD_MIN, ARRIVAL_HOLD_MAX, 5, "min"
                ),
                vol.Optional(CONF_MAX_SENSOR_AGE_MINUTES): _number(
                    MAX_SENSOR_AGE_MIN, MAX_SENSOR_AGE_MAX, 10, "min"
                ),
            }
        )
        return self.async_show_form(
            step_id="init", data_schema=self.add_suggested_values_to_schema(schema, suggested)
        )
