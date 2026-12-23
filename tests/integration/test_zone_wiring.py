"""Heat-signal adapter wiring and optional climate (Task 5.3, ledger ruling 153).

The adapter is resolved once per zone after the climate entity is valid, cached, and
re-resolved only when the climate first becomes available (an option change reloads the
entry, so a new coordinator resolves again). SourcePower's power history stays on the
cached instance and survives a restart through the main store.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

from homeassistant.core import HomeAssistant, State
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.room_thermal_model.adapters import (
    AdapterCache,
    ClimateAction,
    ClimateFallback,
    SourcePower,
    VThermPower,
)
from custom_components.room_thermal_model.const import (
    CONF_ARRIVAL_SENSOR,
    CONF_EMITTER_TYPE,
    CONF_ROOM_SENSOR,
    CONF_SOURCE_POWER,
    CONF_ZONE_NAME,
    DOMAIN,
    HISTORY_MERGE_VERSION,
)
from custom_components.room_thermal_model.history import reduce_states
from custom_components.room_thermal_model.inputs import ZoneInputs, build_sample

from .conftest import (
    ARRIVAL,
    CLIMATE,
    MISSING,
    ROOM,
    ZONE,
    climate_attrs,
    make_entry,
    set_inputs,
    setup_entry,
)

C = "°C"
T0 = datetime(2026, 1, 10, 8, 0, tzinfo=UTC)
POWER = "sensor.boiler_power"
BOILER = "binary_sensor.boiler_heating"


def _vtherm(on_percent: float = 0.4, ts: datetime | None = None) -> State:
    return State(
        CLIMATE,
        "heat",
        climate_attrs(action="heating", on_percent=on_percent),
        last_updated=ts,
        last_changed=ts,
    )


def test_cache_waits_for_a_valid_climate_then_keeps_the_adapter() -> None:
    inputs = ZoneInputs(climate=CLIMATE)
    cache = AdapterCache(inputs)
    first = cache.get({CLIMATE: None})  # not there yet: provisional
    assert isinstance(first, ClimateAction)
    resolved = cache.get({CLIMATE: _vtherm()})  # first valid state: re-resolved
    assert isinstance(resolved, VThermPower)
    plain = State(CLIMATE, "heat", climate_attrs(action="idle"))
    assert cache.get({CLIMATE: plain}) is resolved  # never again


def test_cache_keeps_the_power_history_on_one_instance() -> None:
    inputs = ZoneInputs(climate=CLIMATE, heat_source_power=POWER)
    cache = AdapterCache(inputs)
    climate = State(CLIMATE, "heat", climate_attrs(action="heating"))
    adapter = cache.get({CLIMATE: climate})
    assert isinstance(adapter, SourcePower)
    for i in range(6):
        states = {CLIMATE: climate, POWER: State(POWER, str(1000 + i))}
        assert cache.get(states) is adapter
        adapter.read(states, C, T0 + timedelta(minutes=5 * i))
    restored = AdapterCache(inputs, state=cache.state())
    again = restored.get({CLIMATE: climate})
    assert isinstance(again, SourcePower)
    assert again.read({CLIMATE: climate, POWER: State(POWER, "1005")}, C).u is not None


def test_fallback_is_re_resolved_once_when_the_attributes_grow() -> None:
    """A climate seen first without hvac_action (e.g. still starting up) is resolved
    again, once, when more attributes appear."""
    inputs = ZoneInputs(climate=CLIMATE)
    cache = AdapterCache(inputs)
    bare = State(CLIMATE, "heat", climate_attrs(action=MISSING))
    assert isinstance(cache.get({CLIMATE: bare}), ClimateFallback)
    assert isinstance(cache.get({CLIMATE: bare}), ClimateFallback)  # unchanged: kept
    full = State(CLIMATE, "heat", climate_attrs(action="idle", on_percent=0.2))
    resolved = cache.get({CLIMATE: full})
    assert isinstance(resolved, VThermPower)
    assert cache.get({CLIMATE: bare}) is resolved  # final now


def test_power_state_belongs_to_its_sensor() -> None:
    """A stored power history is restored only for the same power sensor."""
    climate = State(CLIMATE, "heat", climate_attrs(action="heating"))
    inputs = ZoneInputs(climate=CLIMATE, heat_source_power=POWER)
    cache = AdapterCache(inputs)
    adapter = cache.get({CLIMATE: climate})
    for i in range(6):
        adapter.read({CLIMATE: climate, POWER: State(POWER, "900")}, C, T0 + timedelta(minutes=i))
    state = cache.state()
    assert state["entity"] == POWER
    other = ZoneInputs(climate=CLIMATE, heat_source_power="sensor.other_power")
    moved = AdapterCache(other, state=state).get({CLIMATE: climate})
    assert moved.state()["power"] == []
    same = AdapterCache(inputs, state=state).get({CLIMATE: climate})
    assert len(same.state()["power"]) == 6


def test_cache_ignores_a_state_of_another_adapter() -> None:
    inputs = ZoneInputs(climate=CLIMATE, heat_source_power=POWER)
    cache = AdapterCache(inputs, state={"name": "vtherm_power", "power": [1.0] * 10})
    adapter = cache.get({CLIMATE: State(CLIMATE, "heat", climate_attrs())})
    assert isinstance(adapter, SourcePower)
    assert adapter.state()["power"] == []


def test_build_sample_without_climate() -> None:
    """A sensor-only zone: indoor from the sensor, never excluded, no setpoint."""
    inputs = ZoneInputs(room_sensor=ROOM, heat_source=BOILER)
    states = {
        ROOM: State(ROOM, "19.0", {"unit_of_measurement": C}),
        BOILER: State(BOILER, "on"),
    }
    sample = build_sample(inputs, states, T0, C, adapter=AdapterCache(inputs).get(states))
    assert sample.indoor_c == 19.0
    assert sample.effort == 1.0  # SourceOnly: the boiler is the signal
    assert sample.excluded is False
    assert sample.setpoint_c is None


def test_history_uses_the_same_adapter_as_live() -> None:
    """VTherm's on_percent in the replay too (not hvac_action's 1.0)."""
    inputs = ZoneInputs(climate=CLIMATE)
    samples = reduce_states(inputs, C, [{CLIMATE: [_vtherm(0.25, T0)]}], T0 + timedelta(minutes=1))
    assert samples[0].effort == 0.25


def test_history_of_a_zone_without_climate_is_replayed() -> None:
    inputs = ZoneInputs(room_sensor=ROOM, unheated=True, emitter_type="unheated")
    rows = {
        ROOM: [
            State(ROOM, "19.0", {"unit_of_measurement": C}, last_updated=T0, last_changed=T0),
        ]
    }
    samples = reduce_states(inputs, C, [rows], T0 + timedelta(minutes=12))
    assert len(samples) == 3  # carried forward on the grid like a climate zone
    assert all(s.effort == 0.0 and s.indoor_c == 19.0 for s in samples)


async def test_coordinator_resolves_when_the_climate_appears(hass: HomeAssistant) -> None:
    hass.states.async_set(CLIMATE, "unavailable")
    entry = await setup_entry(hass, make_entry(hass))
    coordinator = entry.runtime_data
    hass.states.async_set(CLIMATE, "heat", climate_attrs(action="heating", on_percent=0.4))
    await hass.async_block_till_done()
    assert coordinator.current_sample().effort == 0.4
    assert coordinator.adapter.name == "vtherm_power"
    assert hass.config_entries.async_entries(DOMAIN)[0].runtime_data is coordinator


async def test_source_power_history_survives_a_restart(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    set_inputs(hass)
    hass.states.async_set(POWER, "1000", {"unit_of_measurement": "W"})
    entry = make_entry(hass)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_SOURCE_POWER: POWER})
    await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    for i in range(6):
        coordinator.current_sample(T0 + timedelta(minutes=5 * i))
    assert len(coordinator.adapter.state()["power"]) >= 6
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    stored = hass_storage[f"{DOMAIN}.{entry.entry_id}"]["data"]["adapter"]
    assert stored["name"] == "source_power" and len(stored["power"]) >= 6
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert len(entry.runtime_data.adapter.state()["power"]) >= 6


async def test_vtherm_zone_is_re_merged_through_the_adapter(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any]
) -> None:
    """Fix round 1 (I1): a store merged at version 2 learnt VTherm's hvac_action (u 0/1).
    The upgrade re-merges the recorder window through the adapter (on_percent), refits
    once without the 20 %/day limit and keeps the latch."""
    hass.states.async_set(CLIMATE, "heat", climate_attrs(action="heating", on_percent=0.4))
    hass.states.async_set(ARRIVAL, "2099-01-01T00:00:00+00:00", {"device_class": "timestamp"})
    entry = make_entry(hass, arrival=True)
    key = f"{DOMAIN}.{entry.entry_id}"
    latch = {"arrival_at_latch": "2099-01-01T00:00:00+00:00", "missing": 0}
    hass_storage[key] = {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {
            "schema": 2,
            "model": {"fake": True, "fitted": True},
            "last_fit": None,
            "bootstrapped": True,
            "inputs": [CLIMATE],
            "history_merged": 2,
            "latch": latch,
        },
    }
    rows = {
        CLIMATE: [
            State(
                CLIMATE,
                "heat",
                climate_attrs(action="heating", on_percent=0.4),
                last_updated=T0,
                last_changed=T0,
            )
        ]
    }

    async def history(_hass, inputs, *_args, **_kwargs):
        return reduce_states(inputs, C, [rows], T0 + timedelta(minutes=10))

    with patch(
        "custom_components.room_thermal_model.coordinator.async_load_zone_history",
        side_effect=history,
    ):
        await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    model = coordinator.model
    assert model.history and all(s.effort == 0.4 for s in model.history)
    assert model.history_calls == [False]  # merged: the history wins where it has data
    assert model.fits == 1 and model.free_steps == 1
    assert model.parameter_resets == 0 and model.resets == 0
    assert coordinator.history_merged == HISTORY_MERGE_VERSION == 3
    assert coordinator.latch is not None


async def test_unheated_zone_publishes_the_coast_only(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any]
) -> None:
    """With fitted parameters an unheated zone publishes the arrival temperature, never a
    preheat; a latch restored from the store is dropped."""
    hass.states.async_set(ROOM, "19.0", {"unit_of_measurement": C, "device_class": "temperature"})
    arrival = (dt_util.utcnow() + timedelta(hours=2)).isoformat()
    hass.states.async_set(ARRIVAL, arrival, {"device_class": "timestamp"})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=ZONE,
        unique_id=ROOM,
        data={
            CONF_ZONE_NAME: ZONE,
            CONF_ROOM_SENSOR: ROOM,
            CONF_EMITTER_TYPE: "unheated",
            CONF_ARRIVAL_SENSOR: ARRIVAL,
        },
        options={},
        version=1,
        minor_version=2,
    )
    entry.add_to_hass(hass)
    key = f"{DOMAIN}.{entry.entry_id}"
    hass_storage[key] = {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {
            "schema": 2,
            "model": {"fake": True, "fitted": True},
            "bootstrapped": True,
            "inputs": [ROOM, "@emitter=unheated"],
            "history_merged": HISTORY_MERGE_VERSION,
            "latch": {"arrival_at_latch": arrival, "last_arrival": arrival, "missing": 0},
        },
    }
    await setup_entry(hass, entry)
    data = entry.runtime_data.data
    assert data.status == "unheated"
    assert data.parameters is not None
    assert data.coast_c is not None
    assert data.preheat is None and data.preheat_start is None
    assert entry.runtime_data.latch is None and data.latched is False
    assert entry.runtime_data.model.preheat_calls == []


async def test_plain_climate_zone_is_re_merged_with_a_free_step(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any]
) -> None:
    """The free refit applies to every zone below merge version 3, a plain thermostat
    too: the adapter may still be provisional at setup (VTherm restores late), and for an
    unchanged u one unlimited fit is benign (ruling, fix round 2)."""
    hass.states.async_set(CLIMATE, "heat", climate_attrs(action="heating"))
    entry = make_entry(hass)
    key = f"{DOMAIN}.{entry.entry_id}"
    hass_storage[key] = {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {
            "schema": 2,
            "model": {"fake": True, "fitted": True},
            "bootstrapped": True,
            "inputs": [CLIMATE],
            "history_merged": 2,
        },
    }
    await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    assert coordinator.history_merged == HISTORY_MERGE_VERSION
    assert coordinator.model.free_steps == 1
