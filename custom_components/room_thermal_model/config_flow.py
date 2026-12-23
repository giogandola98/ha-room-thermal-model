"""Config, reconfigure and options flow (one config entry per zone)."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigFlow, ConfigFlowResult, OptionsFlowWithReload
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

from .const import (
    ARRIVAL_HOLD_MAX,
    ARRIVAL_HOLD_MIN,
    CONF_ARRIVAL_HOLD_MINUTES,
    CONF_ARRIVAL_SENSOR,
    CONF_CLIMATE,
    CONF_EFFORT_SENSOR,
    CONF_HALF_LIFE_DAYS,
    CONF_HEAT_SOURCE,
    CONF_HISTORY_DAYS,
    CONF_LEAD_QUANTILE,
    CONF_MAX_PREHEAT_MINUTES,
    CONF_MAX_SENSOR_AGE_MINUTES,
    CONF_NEIGHBOR_SENSORS,
    CONF_OUTDOOR_MODE,
    CONF_OUTDOOR_SENSOR,
    CONF_PREHEAT_PRESET,
    CONF_ROOM_SENSOR,
    CONF_TARGET_ENTITY,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_UPDATE_INTERVAL_MINUTES,
    CONF_WEATHER,
    CONF_ZONE_NAME,
    CONFIG_MINOR_VERSION,
    CONFIG_VERSION,
    DEFAULT_ARRIVAL_HOLD_MINUTES,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_HISTORY_DAYS,
    DEFAULT_LEAD_QUANTILE,
    DEFAULT_MAX_PREHEAT_MINUTES,
    DEFAULT_MAX_SENSOR_AGE_MINUTES,
    DEFAULT_OUTDOOR_MODE,
    DEFAULT_PREHEAT_PRESET,
    DEFAULT_TARGET_MODE,
    DEFAULT_TARGET_TEMPERATURE,
    DEFAULT_UPDATE_INTERVAL_MINUTES,
    DOMAIN,
    HALF_LIFE_DAYS_MAX,
    HALF_LIFE_DAYS_MIN,
    HISTORY_DAYS_MAX,
    HISTORY_DAYS_MIN,
    LEAD_QUANTILE_MAX,
    LEAD_QUANTILE_MIN,
    MAX_PREHEAT_MAX,
    MAX_PREHEAT_MIN,
    MAX_SENSOR_AGE_MAX,
    MAX_SENSOR_AGE_MIN,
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
)

OPTIONAL_INPUTS = (
    CONF_ROOM_SENSOR,
    CONF_EFFORT_SENSOR,
    CONF_HEAT_SOURCE,
    CONF_OUTDOOR_SENSOR,
    CONF_WEATHER,
    CONF_ARRIVAL_SENSOR,
    CONF_NEIGHBOR_SENSORS,
)


def _number(minimum: float, maximum: float, step: float, unit: str | None = None) -> NumberSelector:
    config = NumberSelectorConfig(min=minimum, max=maximum, step=step, mode=NumberSelectorMode.BOX)
    if unit:
        config["unit_of_measurement"] = unit
    return NumberSelector(config)


def _target_fields() -> dict[Any, Any]:
    return {
        vol.Required(CONF_TARGET_MODE, default=DEFAULT_TARGET_MODE): SelectSelector(
            SelectSelectorConfig(
                options=[
                    TARGET_MODE_FIXED,
                    TARGET_MODE_CLIMATE,
                    TARGET_MODE_CLIMATE_PRESET,
                    TARGET_MODE_ENTITY,
                ],
                translation_key=CONF_TARGET_MODE,
                mode=SelectSelectorMode.LIST,
            )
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


def _input_fields(include_climate: bool) -> dict[Any, Any]:
    fields: dict[Any, Any] = {vol.Required(CONF_ZONE_NAME): TextSelector()}
    if include_climate:
        fields[vol.Required(CONF_CLIMATE)] = EntitySelector(EntitySelectorConfig(domain="climate"))
    fields.update(
        {
            vol.Optional(CONF_ROOM_SENSOR): EntitySelector(
                EntitySelectorConfig(domain="sensor", device_class="temperature")
            ),
            vol.Optional(CONF_EFFORT_SENSOR): EntitySelector(
                EntitySelectorConfig(domain=["sensor", "number", "input_number"])
            ),
            vol.Optional(CONF_HEAT_SOURCE): EntitySelector(
                EntitySelectorConfig(domain=["binary_sensor", "switch", "input_boolean", "sensor"])
            ),
            vol.Optional(CONF_OUTDOOR_SENSOR): EntitySelector(
                EntitySelectorConfig(domain="sensor", device_class="temperature")
            ),
            vol.Optional(CONF_WEATHER): EntitySelector(EntitySelectorConfig(domain="weather")),
            vol.Optional(CONF_OUTDOOR_MODE, default=DEFAULT_OUTDOOR_MODE): SelectSelector(
                SelectSelectorConfig(
                    options=list(OUTDOOR_MODES),
                    translation_key=CONF_OUTDOOR_MODE,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Optional(CONF_NEIGHBOR_SENSORS): EntitySelector(
                EntitySelectorConfig(domain="sensor", device_class="temperature", multiple=True)
            ),
            vol.Optional(CONF_ARRIVAL_SENSOR): EntitySelector(
                EntitySelectorConfig(domain="sensor", device_class="timestamp")
            ),
        }
    )
    return fields


def _outdoor_mode(user_input: dict[str, Any]) -> dict[str, Any]:
    """The outdoor mode, stored only when it is not the default."""
    mode = user_input.get(CONF_OUTDOOR_MODE) or DEFAULT_OUTDOOR_MODE
    return {} if mode == DEFAULT_OUTDOOR_MODE else {CONF_OUTDOOR_MODE: mode}


def _clean(user_input: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Keep non-empty values of ``keys``."""
    return {k: user_input[k] for k in keys if user_input.get(k)}


class RoomThermalModelConfigFlow(ConfigFlow, domain=DOMAIN):
    """Add a zone."""

    VERSION = CONFIG_VERSION
    MINOR_VERSION = CONFIG_MINOR_VERSION

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Zone name, climate, optional inputs and target."""
        errors: dict[str, str] = {}
        if user_input is not None:
            name = str(user_input.get(CONF_ZONE_NAME, "")).strip()
            if not name:
                errors[CONF_ZONE_NAME] = "name_required"
            else:
                await self.async_set_unique_id(user_input[CONF_CLIMATE])
                self._abort_if_unique_id_configured()
                data = {
                    CONF_ZONE_NAME: name,
                    CONF_CLIMATE: user_input[CONF_CLIMATE],
                    **_clean(user_input, OPTIONAL_INPUTS),
                    **_outdoor_mode(user_input),
                }
                options = {
                    CONF_TARGET_MODE: user_input.get(CONF_TARGET_MODE, DEFAULT_TARGET_MODE),
                    CONF_TARGET_TEMPERATURE: float(
                        user_input.get(CONF_TARGET_TEMPERATURE, DEFAULT_TARGET_TEMPERATURE)
                    ),
                    CONF_PREHEAT_PRESET: str(
                        user_input.get(CONF_PREHEAT_PRESET) or DEFAULT_PREHEAT_PRESET
                    ),
                    **_clean(user_input, (CONF_TARGET_ENTITY,)),
                    CONF_HALF_LIFE_DAYS: DEFAULT_HALF_LIFE_DAYS,
                    CONF_HISTORY_DAYS: DEFAULT_HISTORY_DAYS,
                    CONF_UPDATE_INTERVAL_MINUTES: DEFAULT_UPDATE_INTERVAL_MINUTES,
                }
                return self.async_create_entry(title=name, data=data, options=options)
        schema = vol.Schema({**_input_fields(include_climate=True), **_target_fields()})
        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(schema, user_input or {}),
            errors=errors,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Change the zone name and the optional inputs (the climate stays)."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            name = str(user_input.get(CONF_ZONE_NAME, "")).strip()
            if not name:
                errors[CONF_ZONE_NAME] = "name_required"
            else:
                data = {
                    CONF_ZONE_NAME: name,
                    CONF_CLIMATE: entry.data[CONF_CLIMATE],
                    **_clean(user_input, OPTIONAL_INPUTS),
                    **_outdoor_mode(user_input),
                }
                return self.async_update_reload_and_abort(entry, title=name, data=data)
        schema = vol.Schema(_input_fields(include_climate=False))
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(schema, user_input or entry.data),
            errors=errors,
            description_placeholders={"climate": entry.data[CONF_CLIMATE]},
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: Any) -> RoomThermalModelOptionsFlow:
        """Return the options flow."""
        return RoomThermalModelOptionsFlow()


class RoomThermalModelOptionsFlow(OptionsFlowWithReload):
    """Target and learning options (the entry reloads on change)."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Manage options."""
        if user_input is not None:
            return self.async_create_entry(
                data={
                    CONF_TARGET_MODE: user_input[CONF_TARGET_MODE],
                    CONF_TARGET_TEMPERATURE: float(user_input[CONF_TARGET_TEMPERATURE]),
                    CONF_HALF_LIFE_DAYS: float(user_input[CONF_HALF_LIFE_DAYS]),
                    CONF_HISTORY_DAYS: int(user_input[CONF_HISTORY_DAYS]),
                    CONF_UPDATE_INTERVAL_MINUTES: int(user_input[CONF_UPDATE_INTERVAL_MINUTES]),
                    CONF_ARRIVAL_HOLD_MINUTES: int(
                        user_input.get(CONF_ARRIVAL_HOLD_MINUTES, DEFAULT_ARRIVAL_HOLD_MINUTES)
                    ),
                    CONF_PREHEAT_PRESET: str(
                        user_input.get(CONF_PREHEAT_PRESET) or DEFAULT_PREHEAT_PRESET
                    ),
                    CONF_MAX_SENSOR_AGE_MINUTES: int(
                        user_input.get(CONF_MAX_SENSOR_AGE_MINUTES, DEFAULT_MAX_SENSOR_AGE_MINUTES)
                    ),
                    CONF_LEAD_QUANTILE: float(
                        user_input.get(CONF_LEAD_QUANTILE, DEFAULT_LEAD_QUANTILE)
                    ),
                    CONF_MAX_PREHEAT_MINUTES: int(
                        user_input.get(CONF_MAX_PREHEAT_MINUTES, DEFAULT_MAX_PREHEAT_MINUTES)
                    ),
                    **_clean(user_input, (CONF_TARGET_ENTITY,)),
                }
            )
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
            CONF_MAX_PREHEAT_MINUTES: DEFAULT_MAX_PREHEAT_MINUTES,
            **self.config_entry.options,
        }
        schema = vol.Schema(
            {
                **_target_fields(),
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
                vol.Optional(CONF_LEAD_QUANTILE): _number(
                    LEAD_QUANTILE_MIN, LEAD_QUANTILE_MAX, 0.05
                ),
                vol.Optional(CONF_MAX_PREHEAT_MINUTES): _number(
                    MAX_PREHEAT_MIN, MAX_PREHEAT_MAX, 10, "min"
                ),
            }
        )
        return self.async_show_form(
            step_id="init", data_schema=self.add_suggested_values_to_schema(schema, current)
        )
