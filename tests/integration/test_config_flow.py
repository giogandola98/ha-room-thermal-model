"""Config flow v2 (spec §3.7): room → heating → surroundings, reconfigure, options,
config entry migration 1.1 → 1.2 and the translation key check (Task 5.3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import voluptuous as vol
from freezegun.api import FrozenDateTimeFactory
from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.room_thermal_model.const import (
    CONF_ARCHIVE_DAYS,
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
    CONF_OUTDOOR_MODE,
    CONF_OUTDOOR_SENSOR,
    CONF_ROOM_SENSOR,
    CONF_SOURCE_POWER,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_UPDATE_INTERVAL_MINUTES,
    CONF_WEATHER,
    CONF_WINDOW_DIRECTION,
    CONF_WINDOW_SENSORS,
    CONF_ZONE_NAME,
    DOMAIN,
    OUTDOOR_MODE_AUTO,
)

from .conftest import (
    ARRIVAL,
    CLIMATE,
    EFFORT,
    OUTDOOR,
    ROOM,
    SLUG,
    WEATHER,
    ZONE,
    make_entry,
    set_inputs,
    setup_entry,
)
from .test_storage_migration import NOW, _keys, fixture_entry, set_states

ROOT = Path(__file__).resolve().parents[2]
BOILER = "binary_sensor.boiler_heating"
POWER = "sensor.boiler_power"
WINDOW = "binary_sensor.living_room_window"
OTHER_ROOM = "sensor.bedroom_temperature"

DEFAULT_OPTIONS = {
    CONF_TARGET_MODE: "fixed",
    CONF_TARGET_TEMPERATURE: 20.5,
    "preheat_preset": "comfort",
    CONF_HALF_LIFE_DAYS: 21,
    CONF_HISTORY_DAYS: 30,
    CONF_UPDATE_INTERVAL_MINUTES: 5,
    CONF_HOUSE_SCENARIO: "auto",
}


def _temp_sensor(hass: HomeAssistant, entity_id: str, value: str = "19.5") -> None:
    hass.states.async_set(
        entity_id, value, {"unit_of_measurement": "°C", "device_class": "temperature"}
    )


async def _start(hass: HomeAssistant) -> dict[str, Any]:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    return result


async def _next(hass: HomeAssistant, result: dict[str, Any], data: dict[str, Any]):
    result = await hass.config_entries.flow.async_configure(result["flow_id"], data)
    await hass.async_block_till_done()
    return result


def _suggested(result: dict[str, Any]) -> dict[str, Any]:
    """Suggested (pre-filled) values of a form."""
    out: dict[str, Any] = {}
    for key in result["data_schema"].schema:
        if isinstance(key, vol.Marker) and "suggested_value" in (key.description or {}):
            out[str(key)] = key.description["suggested_value"]
    return out


def _fields(result: dict[str, Any]) -> set[str]:
    return {str(k) for k in result["data_schema"].schema}


# -- the three steps ---------------------------------------------------------------------


async def test_three_steps_create_an_entry(hass: HomeAssistant) -> None:
    """room → heating → surroundings; every input stored, default options."""
    set_inputs(hass, full=True)
    hass.states.async_set(BOILER, "off")
    hass.states.async_set(WINDOW, "off", {"device_class": "window"})
    hass.states.async_set(ARRIVAL, "unknown", {"device_class": "timestamp"})
    result = await _start(hass)
    assert {CONF_ZONE_NAME, CONF_ROOM_SENSOR, CONF_CLIMATE, CONF_EMITTER_TYPE} <= _fields(result)
    result = await _next(
        hass,
        result,
        {
            CONF_ZONE_NAME: f"  {ZONE} ",
            CONF_ROOM_SENSOR: ROOM,
            CONF_CLIMATE: CLIMATE,
            CONF_EMITTER_TYPE: "radiator",
        },
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "heating"
    assert _suggested(result)[CONF_CLIMATE] == CLIMATE  # pre-filled from the room step
    assert result["description_placeholders"]["detected"] == "climate_action"
    result = await _next(
        hass, result, {CONF_CLIMATE: CLIMATE, CONF_HEAT_SOURCE: BOILER, CONF_EFFORT_SENSOR: EFFORT}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "surroundings"
    assert _suggested(result)[CONF_ARRIVAL_SENSOR] == ARRIVAL  # Homeward's sensor offered
    result = await _next(
        hass,
        result,
        {
            CONF_OUTDOOR_SENSOR: OUTDOOR,
            CONF_WEATHER: WEATHER,
            CONF_OUTDOOR_MODE: OUTDOOR_MODE_AUTO,
            CONF_WINDOW_SENSORS: [WINDOW],
            CONF_WINDOW_DIRECTION: "s",
            CONF_ARRIVAL_SENSOR: ARRIVAL,
        },
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == ZONE
    assert result["data"] == {
        CONF_ZONE_NAME: ZONE,
        CONF_ROOM_SENSOR: ROOM,
        CONF_CLIMATE: CLIMATE,
        CONF_EMITTER_TYPE: "radiator",
        CONF_HEAT_SOURCE: BOILER,
        CONF_EFFORT_SENSOR: EFFORT,
        CONF_OUTDOOR_SENSOR: OUTDOOR,
        CONF_WEATHER: WEATHER,
        CONF_OUTDOOR_MODE: OUTDOOR_MODE_AUTO,
        CONF_WINDOW_SENSORS: [WINDOW],
        CONF_WINDOW_DIRECTION: "s",
        CONF_ARRIVAL_SENSOR: ARRIVAL,
    }
    assert result["options"] == DEFAULT_OPTIONS
    assert result["result"].unique_id == CLIMATE


async def test_minimal_climate_only_flow(hass: HomeAssistant) -> None:
    """Name + climate, nothing else: new zones default to the outdoor mode auto."""
    set_inputs(hass)
    result = await _start(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: ZONE, CONF_CLIMATE: CLIMATE})
    assert result["step_id"] == "heating"
    result = await _next(hass, result, {CONF_CLIMATE: CLIMATE})
    assert result["step_id"] == "surroundings"
    result = await _next(hass, result, {})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {
        CONF_ZONE_NAME: ZONE,
        CONF_CLIMATE: CLIMATE,
        CONF_EMITTER_TYPE: "radiator",
        CONF_OUTDOOR_MODE: OUTDOOR_MODE_AUTO,
    }


async def test_room_step_needs_a_temperature_source(hass: HomeAssistant) -> None:
    result = await _start(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: ZONE, CONF_EMITTER_TYPE: "radiator"})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {"base": "need_temperature_source"}


async def test_empty_name(hass: HomeAssistant) -> None:
    set_inputs(hass)
    result = await _start(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: "  ", CONF_CLIMATE: CLIMATE})
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_ZONE_NAME: "name_required"}


async def test_unheated_skips_the_heating_step(hass: HomeAssistant) -> None:
    """A room with only a temperature sensor and no heat source of its own: no climate
    needed; it sets up and never predicts a preheat."""
    _temp_sensor(hass, ROOM)
    result = await _start(hass)
    result = await _next(
        hass,
        result,
        {CONF_ZONE_NAME: ZONE, CONF_ROOM_SENSOR: ROOM, CONF_EMITTER_TYPE: "unheated"},
    )
    assert result["step_id"] == "surroundings"
    result = await _next(hass, result, {})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {
        CONF_ZONE_NAME: ZONE,
        CONF_ROOM_SENSOR: ROOM,
        CONF_EMITTER_TYPE: "unheated",
        CONF_OUTDOOR_MODE: OUTDOOR_MODE_AUTO,
    }
    entry = result["result"]
    assert entry.unique_id == ROOM
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data
    assert coordinator.inputs.climate is None
    assert coordinator.data.status == "unheated"
    assert coordinator.data.preheat is None and coordinator.data.preheat_minutes is None
    assert coordinator.data.indoor_c == 19.5
    assert coordinator.current_sample().effort == 0.0
    # an unheated zone has no preheat entity (spec §3.7, Task 5.4); the reason is on the status
    assert hass.states.get(f"sensor.{SLUG}_preheat_minutes") is None
    status = hass.states.get(f"sensor.{SLUG}_model_status")
    assert status is not None and status.attributes["preheat_reason"] == "unheated"


async def test_heated_zone_without_climate_needs_a_heat_signal(hass: HomeAssistant) -> None:
    _temp_sensor(hass, ROOM)
    result = await _start(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: ZONE, CONF_ROOM_SENSOR: ROOM})
    assert result["step_id"] == "heating"
    assert result["description_placeholders"]["detected"] == "none"
    result = await _next(hass, result, {})
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "need_heat_signal"}
    hass.states.async_set(BOILER, "off")
    result = await _next(hass, result, {CONF_HEAT_SOURCE: BOILER})
    assert result["step_id"] == "surroundings"
    result = await _next(hass, result, {})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert CONF_CLIMATE not in result["data"]
    assert result["result"].unique_id == ROOM


@pytest.mark.parametrize("field", [CONF_EFFORT_SENSOR, CONF_SOURCE_POWER])
async def test_demand_and_power_need_a_climate(hass: HomeAssistant, field: str) -> None:
    """The demand % and the source power are read through the thermostat's demand: without
    a climate the field is rejected (a heat source alone is accepted)."""
    _temp_sensor(hass, ROOM)
    hass.states.async_set(BOILER, "off")
    hass.states.async_set(POWER, "0", {"unit_of_measurement": "W"})
    hass.states.async_set(EFFORT, "40", {"unit_of_measurement": "%"})
    value = EFFORT if field == CONF_EFFORT_SENSOR else POWER
    result = await _start(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: ZONE, CONF_ROOM_SENSOR: ROOM})
    result = await _next(hass, result, {CONF_HEAT_SOURCE: BOILER, field: value})
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {field: "needs_climate"}


async def test_heating_step_reports_versatile_thermostat(hass: HomeAssistant) -> None:
    hass.states.async_set(
        CLIMATE,
        "heat",
        {"current_temperature": 19, "temperature": 21, "hvac_action": "idle", "on_percent": 0.3},
    )
    result = await _start(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: ZONE, CONF_CLIMATE: CLIMATE})
    assert result["description_placeholders"]["detected"] == "vtherm_power"


async def test_two_zones_may_not_share_a_room_sensor(hass: HomeAssistant) -> None:
    """Review Focus 4: the same room sensor in two zones is rejected."""
    set_inputs(hass, full=True)
    make_entry(hass, full=True)  # uses ROOM
    hass.states.async_set("climate.bedroom", "heat", {"current_temperature": 18})
    result = await _start(hass)
    result = await _next(
        hass,
        result,
        {CONF_ZONE_NAME: "Bedroom", CONF_ROOM_SENSOR: ROOM, CONF_CLIMATE: "climate.bedroom"},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_ROOM_SENSOR: "sensor_in_use"}
    _temp_sensor(hass, OTHER_ROOM)
    result = await _next(
        hass,
        result,
        {CONF_ZONE_NAME: "Bedroom", CONF_ROOM_SENSOR: OTHER_ROOM, CONF_CLIMATE: "climate.bedroom"},
    )
    assert result["step_id"] == "heating"


async def test_two_zones_may_not_share_a_climate(hass: HomeAssistant) -> None:
    set_inputs(hass)
    make_entry(hass)
    result = await _start(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: "Other", CONF_CLIMATE: CLIMATE})
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_CLIMATE: "climate_in_use"}


async def test_floor_zone_uses_the_floor_defaults(hass: HomeAssistant) -> None:
    """The emitter type reaches the model: floor lag grid and a 720-minute cap."""
    set_inputs(hass)
    entry = await setup_entry(hass, make_entry(hass, emitter="floor"))
    coordinator = entry.runtime_data
    assert coordinator.model_config.emitter_type == "floor"
    assert coordinator.model_config.preheat_cap_minutes == 720
    assert coordinator.model.emitter == "floor"


# -- reconfigure -------------------------------------------------------------------------


async def test_reconfigure_shows_current_values_and_keeps_the_stores(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """The same steps, pre-filled; main, archive and v1 backup stores stay."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    keys = _keys(entry)
    assert all(k in hass_storage for k in keys)
    archive_before = json.dumps(hass_storage[keys[1]]["data"], sort_keys=True)
    backup_before = json.dumps(hass_storage[keys[2]], sort_keys=True)
    # the model as the zone holds it (the store may lag behind by the delayed save)
    model_before = json.dumps(entry.runtime_data.snapshot, sort_keys=True)
    inputs_before = entry.runtime_data.inputs.signature

    result = await entry.start_reconfigure_flow(hass)
    assert result["step_id"] == "reconfigure"
    current = _suggested(result)
    assert current[CONF_ZONE_NAME] == ZONE
    assert current[CONF_CLIMATE] == entry.data[CONF_CLIMATE]
    assert current[CONF_EMITTER_TYPE] == "radiator"
    result = await _next(
        hass,
        result,
        {CONF_ZONE_NAME: "Lounge", CONF_CLIMATE: entry.data[CONF_CLIMATE]},
    )
    assert result["step_id"] == "heating"
    result = await _next(hass, result, {CONF_CLIMATE: entry.data[CONF_CLIMATE]})
    assert result["step_id"] == "surroundings"
    current = _suggested(result)
    assert current[CONF_OUTDOOR_SENSOR] == entry.data[CONF_OUTDOOR_SENSOR]
    assert current[CONF_ARRIVAL_SENSOR] == entry.data[CONF_ARRIVAL_SENSOR]
    result = await _next(
        hass,
        result,
        {
            CONF_OUTDOOR_SENSOR: entry.data[CONF_OUTDOOR_SENSOR],
            CONF_ARRIVAL_SENSOR: entry.data[CONF_ARRIVAL_SENSOR],
        },
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.title == "Lounge"
    assert entry.data[CONF_ZONE_NAME] == "Lounge"
    assert entry.data[CONF_EMITTER_TYPE] == "radiator"
    assert "outdoor_mode" not in entry.data  # an existing zone keeps its mode (sensor)
    assert all(k in hass_storage for k in keys)
    assert json.dumps(hass_storage[keys[1]]["data"], sort_keys=True) == archive_before
    assert json.dumps(hass_storage[keys[2]], sort_keys=True) == backup_before
    main = hass_storage[keys[0]]["data"]
    assert main["inputs"] == inputs_before  # same inputs: nothing to refit
    assert json.dumps(main["model"], sort_keys=True) == model_before
    assert entry.runtime_data.snapshot is not None  # the model was restored, not reset


async def test_reconfigure_to_unheated_drops_the_heating_inputs(hass: HomeAssistant) -> None:
    set_inputs(hass, full=True)
    hass.states.async_set(BOILER, "off")
    entry = await setup_entry(hass, make_entry(hass, full=True, heat_source=BOILER))
    result = await entry.start_reconfigure_flow(hass)
    result = await _next(
        hass,
        result,
        {
            CONF_ZONE_NAME: ZONE,
            CONF_ROOM_SENSOR: ROOM,
            CONF_CLIMATE: CLIMATE,
            CONF_EMITTER_TYPE: "unheated",
        },
    )
    assert result["step_id"] == "surroundings"
    result = await _next(hass, result, {CONF_OUTDOOR_SENSOR: OUTDOOR})
    await hass.async_block_till_done(wait_background_tasks=True)
    assert result["reason"] == "reconfigure_successful"
    assert CONF_HEAT_SOURCE not in entry.data
    assert CONF_EFFORT_SENSOR not in entry.data
    assert entry.data[CONF_EMITTER_TYPE] == "unheated"


async def test_reconfigure_keeps_its_own_room_sensor(hass: HomeAssistant) -> None:
    """The zone's own sensor is not "in use"; another zone's is."""
    set_inputs(hass, full=True)
    _temp_sensor(hass, OTHER_ROOM)
    hass.states.async_set("climate.bedroom", "heat", {"current_temperature": 18})
    other = MockConfigEntry(
        domain=DOMAIN,
        title="Bedroom",
        unique_id="climate.bedroom",
        data={
            CONF_ZONE_NAME: "Bedroom",
            CONF_CLIMATE: "climate.bedroom",
            CONF_ROOM_SENSOR: OTHER_ROOM,
        },
        version=1,
        minor_version=2,
    )
    other.add_to_hass(hass)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    result = await entry.start_reconfigure_flow(hass)
    result = await _next(
        hass,
        result,
        {CONF_ZONE_NAME: ZONE, CONF_ROOM_SENSOR: OTHER_ROOM, CONF_CLIMATE: CLIMATE},
    )
    assert result["errors"] == {CONF_ROOM_SENSOR: "sensor_in_use"}
    result = await _next(
        hass, result, {CONF_ZONE_NAME: ZONE, CONF_ROOM_SENSOR: ROOM, CONF_CLIMATE: CLIMATE}
    )
    assert result["step_id"] == "heating"


async def test_reconfigure_adds_a_power_sensor(hass: HomeAssistant) -> None:
    set_inputs(hass)
    hass.states.async_set(POWER, "0", {"unit_of_measurement": "W"})
    entry = await setup_entry(hass, make_entry(hass))
    result = await entry.start_reconfigure_flow(hass)
    result = await _next(hass, result, {CONF_ZONE_NAME: ZONE, CONF_CLIMATE: CLIMATE})
    result = await _next(hass, result, {CONF_CLIMATE: CLIMATE, CONF_SOURCE_POWER: POWER})
    result = await _next(hass, result, {})
    await hass.async_block_till_done(wait_background_tasks=True)
    assert result["reason"] == "reconfigure_successful"
    assert entry.data[CONF_SOURCE_POWER] == POWER
    assert POWER in entry.runtime_data.inputs.sample_entities
    assert entry.runtime_data.adapter.name == "source_power"


# -- options -----------------------------------------------------------------------------


async def test_options_flow(hass: HomeAssistant) -> None:
    """Options are stored with proper types, the others are kept, the entry reloads."""
    set_inputs(hass)
    entry = await setup_entry(hass, make_entry(hass, custom_key="kept"))
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    assert _suggested(result)[CONF_MAX_PREHEAT_MINUTES] == 360  # radiator default
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_TARGET_MODE: "climate",
            CONF_TARGET_TEMPERATURE: 19.5,
            CONF_HALF_LIFE_DAYS: 14,
            CONF_HISTORY_DAYS: 60,
            CONF_UPDATE_INTERVAL_MINUTES: 10,
            CONF_HOUSE_SCENARIO: "alone",
            CONF_ARCHIVE_DAYS: 365,
            CONF_MAX_PREHEAT_MINUTES: 480,
        },
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options == {
        CONF_TARGET_MODE: "climate",
        CONF_TARGET_TEMPERATURE: 19.5,
        CONF_HALF_LIFE_DAYS: 14.0,
        CONF_HISTORY_DAYS: 60,
        CONF_UPDATE_INTERVAL_MINUTES: 10,
        "arrival_hold_minutes": 30,
        "preheat_preset": "comfort",
        "max_sensor_age_minutes": 360,
        CONF_LEAD_QUANTILE: 0.8,
        CONF_MAX_PREHEAT_MINUTES: 480,
        CONF_HOUSE_SCENARIO: "alone",
        CONF_ARCHIVE_DAYS: 365,
        "custom_key": "kept",
    }
    coordinator = entry.runtime_data
    assert coordinator.target_mode == "climate"
    assert coordinator.history_days == 60
    assert coordinator.house_scenario == "alone"
    assert coordinator.model_config.half_life_days == 14.0
    assert coordinator.model_config.archive_days == 365
    assert coordinator.model_config.preheat_cap_minutes == 480
    assert coordinator.update_interval.total_seconds() == 600


@pytest.mark.parametrize(("emitter", "default"), [("radiator", 360), ("floor", 720)])
async def test_max_preheat_default_follows_the_emitter(
    hass: HomeAssistant, emitter: str, default: int
) -> None:
    """Left at the emitter's default, the cap is not stored: it follows the emitter type
    if that changes later."""
    set_inputs(hass)
    entry = await setup_entry(hass, make_entry(hass, emitter=emitter, max_preheat_minutes=600))
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _suggested(result)[CONF_MAX_PREHEAT_MINUTES] == 600
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_TARGET_MODE: "fixed",
            CONF_TARGET_TEMPERATURE: 20.5,
            CONF_HALF_LIFE_DAYS: 21,
            CONF_HISTORY_DAYS: 30,
            CONF_UPDATE_INTERVAL_MINUTES: 5,
            CONF_MAX_PREHEAT_MINUTES: default,
        },
    )
    await hass.async_block_till_done()
    assert CONF_MAX_PREHEAT_MINUTES not in entry.options
    assert entry.runtime_data.model_config.preheat_cap_minutes == default
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _suggested(result)[CONF_MAX_PREHEAT_MINUTES] == default


async def test_options_change_the_outdoor_mode(hass: HomeAssistant) -> None:
    """Spec §3.7: the outdoor mode is also an option (it stays in the entry data, where
    the inputs signature reads it)."""
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _suggested(result)[CONF_OUTDOOR_MODE] == "sensor"
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_TARGET_MODE: "fixed",
            CONF_TARGET_TEMPERATURE: 20.5,
            CONF_HALF_LIFE_DAYS: 21,
            CONF_HISTORY_DAYS: 30,
            CONF_UPDATE_INTERVAL_MINUTES: 5,
            CONF_OUTDOOR_MODE: "min",
        },
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    assert entry.data[CONF_OUTDOOR_MODE] == "min"
    assert CONF_OUTDOOR_MODE not in entry.options
    assert entry.runtime_data.inputs.outdoor_mode == "min"


async def test_options_changing_only_the_outdoor_mode_reload_the_zone(
    hass: HomeAssistant,
) -> None:
    """Fix round 2: the options are already complete, a save changes only the outdoor
    mode (entry data): the zone reloads once and uses the new mode."""
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    form = {
        CONF_TARGET_MODE: "fixed",
        CONF_TARGET_TEMPERATURE: 20.5,
        CONF_HALF_LIFE_DAYS: 21,
        CONF_HISTORY_DAYS: 30,
        CONF_UPDATE_INTERVAL_MINUTES: 5,
    }

    async def save(extra: dict[str, Any]) -> None:
        result = await hass.config_entries.options.async_init(entry.entry_id)
        await hass.config_entries.options.async_configure(result["flow_id"], {**form, **extra})
        await hass.async_block_till_done(wait_background_tasks=True)

    await save({})  # options now complete
    before = entry.runtime_data
    with patch.object(
        hass.config_entries, "async_reload", wraps=hass.config_entries.async_reload
    ) as reload:
        await save({CONF_OUTDOOR_MODE: "min"})
    assert entry.data[CONF_OUTDOOR_MODE] == "min"
    assert entry.runtime_data is not before
    assert entry.runtime_data.inputs.outdoor_mode == "min"
    assert reload.call_count == 1  # never twice


async def test_options_changing_mode_and_options_reload_once(hass: HomeAssistant) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    result = await hass.config_entries.options.async_init(entry.entry_id)
    with patch.object(
        hass.config_entries, "async_reload", wraps=hass.config_entries.async_reload
    ) as reload:
        await hass.config_entries.options.async_configure(
            result["flow_id"],
            {
                CONF_TARGET_MODE: "fixed",
                CONF_TARGET_TEMPERATURE: 19.0,
                CONF_HALF_LIFE_DAYS: 21,
                CONF_HISTORY_DAYS: 30,
                CONF_UPDATE_INTERVAL_MINUTES: 5,
                CONF_OUTDOOR_MODE: "weather",
            },
        )
        await hass.async_block_till_done(wait_background_tasks=True)
    assert reload.call_count == 1
    assert entry.runtime_data.inputs.outdoor_mode == "weather"
    assert entry.runtime_data.fixed_target == 19.0


async def test_a_phase4_entry_is_normalised_at_setup(hass: HomeAssistant) -> None:
    """A 1.2 entry written before Task 5.3: house scenario in the data and the old stored
    default of the longest preheat. At setup the scenario moves to the options and the
    360 is dropped (it then follows the emitter type); the options flow works on it."""
    set_inputs(hass)
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=ZONE,
        unique_id=CLIMATE,
        data={
            CONF_ZONE_NAME: ZONE,
            CONF_CLIMATE: CLIMATE,
            CONF_EMITTER_TYPE: "radiator",
            CONF_HOUSE_SCENARIO: "together",
        },
        options={CONF_TARGET_MODE: "fixed", CONF_MAX_PREHEAT_MINUTES: 360},
        version=1,
        minor_version=2,
    )
    entry.add_to_hass(hass)
    await setup_entry(hass, entry)
    assert CONF_HOUSE_SCENARIO not in entry.data
    assert entry.options[CONF_HOUSE_SCENARIO] == "together"
    assert CONF_MAX_PREHEAT_MINUTES not in entry.options
    assert entry.runtime_data.house_scenario == "together"
    assert entry.runtime_data.model_config.preheat_cap_minutes == 360
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _suggested(result)[CONF_HOUSE_SCENARIO] == "together"
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_TARGET_MODE: "fixed",
            CONF_TARGET_TEMPERATURE: 20.5,
            CONF_HALF_LIFE_DAYS: 21,
            CONF_HISTORY_DAYS: 30,
            CONF_UPDATE_INTERVAL_MINUTES: 5,
            CONF_HOUSE_SCENARIO: "alone",
            CONF_MAX_PREHEAT_MINUTES: 360,
        },
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    assert entry.options[CONF_HOUSE_SCENARIO] == "alone"
    assert CONF_MAX_PREHEAT_MINUTES not in entry.options


async def test_a_floor_zone_keeps_a_stored_360(hass: HomeAssistant) -> None:
    """360 is only the radiator default: on a floor zone it is a real choice."""
    set_inputs(hass)
    entry = await setup_entry(hass, make_entry(hass, emitter="floor", max_preheat_minutes=360))
    assert entry.options[CONF_MAX_PREHEAT_MINUTES] == 360
    assert entry.runtime_data.model_config.preheat_cap_minutes == 360


# -- config entry migration --------------------------------------------------------------


async def test_a_v05_entry_is_migrated(hass: HomeAssistant) -> None:
    """1.1 → 1.2: emitter radiator, house scenario auto; the outdoor mode and every
    existing option are kept."""
    set_inputs(hass)
    options = {
        CONF_TARGET_MODE: "climate",
        CONF_TARGET_TEMPERATURE: 21.0,
        CONF_LEAD_QUANTILE: 0.7,
        CONF_MAX_PREHEAT_MINUTES: 720,
        "custom_key": "kept",
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=ZONE,
        unique_id=CLIMATE,
        data={CONF_ZONE_NAME: ZONE, CONF_CLIMATE: CLIMATE, CONF_OUTDOOR_MODE: "min"},
        options=options,
        version=1,
        minor_version=1,
    )
    entry.add_to_hass(hass)
    await setup_entry(hass, entry)
    assert (entry.version, entry.minor_version) == (1, 2)
    assert entry.data == {
        CONF_ZONE_NAME: ZONE,
        CONF_CLIMATE: CLIMATE,
        CONF_OUTDOOR_MODE: "min",
        CONF_EMITTER_TYPE: "radiator",
    }
    assert entry.options == {**options, CONF_HOUSE_SCENARIO: "auto"}
    assert entry.runtime_data.inputs.outdoor_mode == "min"


# -- translations ------------------------------------------------------------------------


def test_check_translations_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_translations.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _write_set(tmp: Path, base: dict[str, Any], **langs: dict[str, Any]) -> Path:
    (tmp / "translations").mkdir()
    (tmp / "strings.json").write_text(json.dumps(base), encoding="utf-8")
    for lang in ("en", "it", "fr", "de"):
        doc = langs.get(lang, base)
        (tmp / "translations" / f"{lang}.json").write_text(json.dumps(doc), encoding="utf-8")
    return tmp


@pytest.mark.parametrize(
    ("it_doc", "message"),
    [
        ({"a": {"b": "Ciao {zone}"}}, "missing"),
        ({"a": {"b": "Ciao {zone}", "c": "x {n}"}, "extra": "?"}, "extra"),
        ({"a": {"b": "Ciao {zona}", "c": "x {n}"}}, "placeholder"),
    ],
)
def test_check_translations_finds_problems(
    tmp_path: Path, it_doc: dict[str, Any], message: str
) -> None:
    base = {"a": {"b": "Hello {zone}", "c": "x {n}"}}
    folder = _write_set(tmp_path, base, it=it_doc)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_translations.py"), str(folder)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert message in proc.stdout
    assert "it.json" in proc.stdout
