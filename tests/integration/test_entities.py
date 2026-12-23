"""Entity set, the model status sensor and the new attributes (Task 5.4, spec §3.7)."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import Any

from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.const import STATE_UNKNOWN, EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.room_thermal_model.const import (
    CONF_ARRIVAL_SENSOR,
    CONF_EMITTER_TYPE,
    CONF_ROOM_SENSOR,
    CONF_ZONE_NAME,
    DOMAIN,
)
from custom_components.room_thermal_model.rtm_core.base import PreheatEstimate

from .conftest import ARRIVAL, ROOM, SLUG, ZONE, make_entry, set_inputs, setup_entry

STATUS_OPTIONS = [
    "learning",
    "provisional",
    "ready",
    "stale",
    "unreliable",
    "no_temperature",
    "no_outdoor",
    "window_open",
]
C = "°C"


def _keys(hass: HomeAssistant, entry: MockConfigEntry) -> set[str]:
    registry = er.async_get(hass)
    return {e.entity_id for e in er.async_entries_for_config_entry(registry, entry.entry_id)}


def _arrival(hass: HomeAssistant) -> None:
    hass.states.async_set(
        ARRIVAL,
        (dt_util.utcnow().replace(microsecond=0) + timedelta(hours=3)).isoformat(),
        {"device_class": "timestamp"},
    )


def _unheated_entry(hass: HomeAssistant, arrival: bool = True) -> MockConfigEntry:
    data: dict[str, Any] = {
        CONF_ZONE_NAME: ZONE,
        CONF_ROOM_SENSOR: ROOM,
        CONF_EMITTER_TYPE: "unheated",
    }
    if arrival:
        data[CONF_ARRIVAL_SENSOR] = ARRIVAL
    entry = MockConfigEntry(
        domain=DOMAIN, title=ZONE, unique_id=ROOM, data=data, version=1, minor_version=2
    )
    entry.add_to_hass(hass)
    return entry


async def test_heated_zone_entity_set(hass: HomeAssistant, fake_model: None) -> None:
    """Spec §3.7: the v0.5 keys, plus the status, the outdoor used and the window."""
    set_inputs(hass, full=True)
    _arrival(hass)
    entry = await setup_entry(hass, make_entry(hass, full=True, arrival=True))
    sensors = {
        "preheat_minutes",
        "preheat_start",
        "arrival_temperature",
        "max_reachable_temperature",
        "hold_cost",
        "model_maturity",
        "time_constant",
        "heating_rate",
        "dead_time",
        "model_status",
        "outdoor_used",
    }
    binaries = {"preheat_now", "window_suspected"}
    assert _keys(hass, entry) == {f"sensor.{SLUG}_{k}" for k in sensors} | {
        f"binary_sensor.{SLUG}_{k}" for k in binaries
    }
    registry = er.async_get(hass)
    for entity in er.async_entries_for_config_entry(registry, entry.entry_id):
        key = entity.entity_id.split(".", 1)[1].removeprefix(f"{SLUG}_")
        assert entity.unique_id == f"{entry.entry_id}_{key}"  # unchanged scheme
    for entity_id in (f"sensor.{SLUG}_outdoor_used", f"binary_sensor.{SLUG}_window_suspected"):
        reg = registry.async_get(entity_id)
        assert reg is not None
        assert reg.entity_category is EntityCategory.DIAGNOSTIC
        assert reg.disabled_by is er.RegistryEntryDisabler.INTEGRATION
    status = registry.async_get(f"sensor.{SLUG}_model_status")
    assert status is not None and status.disabled_by is None


async def test_unheated_zone_entity_set(hass: HomeAssistant, fake_model: None) -> None:
    """Spec §3.7: an unheated zone has the arrival temperature, the time constant, the
    status and the maturity only (no preheat entity: it only coasts)."""
    hass.states.async_set(ROOM, "19.0", {"unit_of_measurement": C, "device_class": "temperature"})
    _arrival(hass)
    entry = await setup_entry(hass, _unheated_entry(hass))
    assert _keys(hass, entry) == {
        f"sensor.{SLUG}_{k}"
        for k in ("arrival_temperature", "time_constant", "model_status", "model_maturity")
    }


async def test_unheated_zone_without_arrival(hass: HomeAssistant, fake_model: None) -> None:
    hass.states.async_set(ROOM, "19.0", {"unit_of_measurement": C, "device_class": "temperature"})
    entry = await setup_entry(hass, _unheated_entry(hass, arrival=False))
    assert _keys(hass, entry) == {
        f"sensor.{SLUG}_{k}" for k in ("time_constant", "model_status", "model_maturity")
    }


async def test_a_zone_turned_unheated_drops_its_preheat_entities(
    hass: HomeAssistant, fake_model: None
) -> None:
    """Entities an unheated zone never has are removed from the entity registry (not
    left behind as unavailable); the remaining ones keep their unique ids."""
    hass.states.async_set(ROOM, "19.0", {"unit_of_measurement": C, "device_class": "temperature"})
    _arrival(hass)
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=ZONE,
        unique_id=ROOM,
        data={CONF_ZONE_NAME: ZONE, CONF_ROOM_SENSOR: ROOM, CONF_ARRIVAL_SENSOR: ARRIVAL},
        version=1,
        minor_version=2,
    )
    entry.add_to_hass(hass)
    await setup_entry(hass, entry)
    registry = er.async_get(hass)
    before = registry.async_get(f"sensor.{SLUG}_time_constant")
    assert before is not None
    assert registry.async_get(f"binary_sensor.{SLUG}_preheat_now") is not None
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_EMITTER_TYPE: "unheated"}
    )
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert _keys(hass, entry) == {
        f"sensor.{SLUG}_{k}"
        for k in ("arrival_temperature", "time_constant", "model_status", "model_maturity")
    }
    after = registry.async_get(f"sensor.{SLUG}_time_constant")
    assert after is not None and after.id == before.id  # same registry entry: history kept


async def test_model_status_is_an_enum_with_eight_options(
    hass: HomeAssistant, fake_model: None
) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    state = hass.states.get(f"sensor.{SLUG}_model_status")
    assert state is not None
    assert state.attributes["device_class"] == SensorDeviceClass.ENUM
    assert state.attributes["options"] == STATUS_OPTIONS
    assert state.state == "learning"  # no parameters yet
    for attr in ("reasons", "missing_inputs", "preheat_reason", "heat_signal_never_on"):
        assert attr in state.attributes
    assert state.attributes["preheat_reason"] == "learning"
    model = entry.runtime_data.model
    model.due = True
    await entry.runtime_data.async_refresh()
    await hass.async_block_till_done()
    state = hass.states.get(f"sensor.{SLUG}_model_status")
    assert state is not None and state.state == "provisional"


async def test_model_status_without_temperature(hass: HomeAssistant, fake_model: None) -> None:
    set_inputs(hass)
    hass.states.async_set("climate.living_room", "heat", {"current_temperature": None})
    await setup_entry(hass, make_entry(hass))
    state = hass.states.get(f"sensor.{SLUG}_model_status")
    assert state is not None and state.state == "no_temperature"


async def test_preheat_minutes_has_the_v1_attributes(hass: HomeAssistant, fake_model: None) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    entry.runtime_data.model.due = True
    await entry.runtime_data.async_refresh()
    await hass.async_block_till_done()
    state = hass.states.get(f"sensor.{SLUG}_preheat_minutes")
    assert state is not None and state.state != STATE_UNKNOWN
    for attr in (
        "minutes_p50",
        "minutes_p80",
        "minutes_p90",
        "scenario",
        "minutes_alone",
        "minutes_together",
        "confidence",
        "capped",
    ):
        assert attr in state.attributes, attr
    for key in ("time_constant", "dead_time"):
        state = hass.states.get(f"sensor.{SLUG}_{key}")
        assert state is not None and "emitter_lag_minutes" in state.attributes


async def test_preheat_minutes_shows_the_estimate_fields(
    hass: HomeAssistant, fake_model: None
) -> None:
    """The calibrated p90, the scenario and the confidence of the estimate are shown."""
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    coordinator = entry.runtime_data
    estimate = PreheatEstimate(
        minutes=40.0,
        reachable=True,
        target_c=20.5,
        start_c=19.5,
        outdoor_used_c=5.0,
        max_reachable_c=24.0,
        minutes_p50=40.0,
        minutes_p80=48.0,
        minutes_p90=55.0,
        scenario="frozen",
        confidence="medium",
    )
    coordinator.async_set_updated_data(replace(coordinator.data, preheat=estimate))
    await hass.async_block_till_done()
    attrs = hass.states.get(f"sensor.{SLUG}_preheat_minutes").attributes
    assert attrs["minutes_p90"] == 55.0
    assert attrs["scenario"] == "frozen"
    assert attrs["confidence"] == "medium"


async def test_outdoor_used_attributes(hass: HomeAssistant, fake_model: None) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    registry = er.async_get(hass)
    registry.async_update_entity(f"sensor.{SLUG}_outdoor_used", disabled_by=None)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    state = hass.states.get(f"sensor.{SLUG}_outdoor_used")
    assert state is not None
    assert float(state.state) == 5.0
    assert state.attributes["sensor_c"] == 5.0
    assert state.attributes["weather_c"] == 6.0
    assert state.attributes["outdoor_mode"] == "sensor"
    for attr in ("offset_k", "sun_excess_k"):
        assert attr in state.attributes


async def test_unheated_zone_without_arrival_drops_a_stale_arrival_temperature(
    hass: HomeAssistant, fake_model: None
) -> None:
    """The arrival sensor removed from an unheated zone: its arrival temperature entry
    goes too (an unheated zone has it only with an arrival sensor)."""
    hass.states.async_set(ROOM, "19.0", {"unit_of_measurement": C, "device_class": "temperature"})
    _arrival(hass)
    entry = await setup_entry(hass, _unheated_entry(hass))
    assert f"sensor.{SLUG}_arrival_temperature" in _keys(hass, entry)
    data = {k: v for k, v in entry.data.items() if k != CONF_ARRIVAL_SENSOR}
    hass.config_entries.async_update_entry(entry, data=data)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert _keys(hass, entry) == {
        f"sensor.{SLUG}_{k}" for k in ("time_constant", "model_status", "model_maturity")
    }
