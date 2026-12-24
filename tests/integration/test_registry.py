"""Sibling registry: zones discover each other through the neighbour lists."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.room_thermal_model.const import (
    CONF_ARRIVAL_SENSOR,
    CONF_CLIMATE,
    CONF_NEIGHBOR_SENSORS,
    CONF_ROOM_SENSOR,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_ZONE_NAME,
    DOMAIN,
)
from custom_components.room_thermal_model.registry import HouseRegistry

from .conftest import climate_attrs, setup_entry

NAMES = ("a", "b", "c")


def _sensor(name: str) -> str:
    return f"sensor.{name}_temperature"


def _zone(
    hass: HomeAssistant,
    name: str,
    neighbors: tuple[str, ...] = (),
    arrival: str | None = None,
) -> MockConfigEntry:
    hass.states.async_set(f"climate.{name}", "heat", climate_attrs())
    hass.states.async_set(
        _sensor(name), "19.5", {"unit_of_measurement": "°C", "device_class": "temperature"}
    )
    data: dict[str, Any] = {
        CONF_ZONE_NAME: name,
        CONF_CLIMATE: f"climate.{name}",
        CONF_ROOM_SENSOR: _sensor(name),
        CONF_NEIGHBOR_SENSORS: [_sensor(n) for n in neighbors],
    }
    if arrival:
        data[CONF_ARRIVAL_SENSOR] = arrival
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=name,
        unique_id=f"climate.{name}",
        data=data,
        options={CONF_TARGET_MODE: "fixed", CONF_TARGET_TEMPERATURE: 20.5},
    )
    entry.add_to_hass(hass)
    return entry


def _registry(hass: HomeAssistant) -> HouseRegistry:
    registry = hass.data[DOMAIN]["registry"]
    assert isinstance(registry, HouseRegistry)
    return registry


async def _mutual(hass: HomeAssistant) -> dict[str, MockConfigEntry]:
    entries = {n: _zone(hass, n, tuple(o for o in NAMES if o != n)) for n in NAMES}
    await setup_entry(hass, entries["a"])  # sets up every entry of the domain
    return entries


async def test_mutual_neighbours_see_each_other(hass: HomeAssistant) -> None:
    entries = await _mutual(hass)
    registry = _registry(hass)
    for name, entry in entries.items():
        found = {c.config_entry.entry_id for c in registry.siblings(entry.entry_id)}
        assert found == {e.entry_id for n, e in entries.items() if n != name}


async def test_unload_removes_zone(hass: HomeAssistant) -> None:
    entries = await _mutual(hass)
    registry = _registry(hass)
    assert await hass.config_entries.async_unload(entries["b"].entry_id)
    assert {c.config_entry.entry_id for c in registry.siblings(entries["a"].entry_id)} == {
        entries["c"].entry_id
    }
    assert registry.siblings(entries["b"].entry_id) == []


async def test_own_sensor_in_neighbours_is_ignored(hass: HomeAssistant) -> None:
    entry = _zone(hass, "a", ("a",))
    await setup_entry(hass, entry)
    assert _registry(hass).siblings(entry.entry_id) == []


async def test_no_siblings(hass: HomeAssistant) -> None:
    alone = _zone(hass, "a")
    _zone(hass, "b")  # listed by nobody, lists nobody
    await setup_entry(hass, alone)
    registry = _registry(hass)
    assert registry.siblings(alone.entry_id) == []
    assert registry.siblings("unknown") == []


async def test_one_way_neighbour(hass: HomeAssistant) -> None:
    a = _zone(hass, "a", ("b",))
    b = _zone(hass, "b")
    await setup_entry(hass, a)
    registry = _registry(hass)
    assert [c.config_entry.entry_id for c in registry.siblings(a.entry_id)] == [b.entry_id]
    assert registry.siblings(b.entry_id) == []


async def test_shares_arrival(hass: HomeAssistant) -> None:
    a = _zone(hass, "a", arrival="sensor.eta_1")
    b = _zone(hass, "b", arrival="sensor.eta_1")
    c = _zone(hass, "c", arrival="sensor.eta_2")
    d = _zone(hass, "d")
    await setup_entry(hass, a)
    registry = _registry(hass)
    assert registry.shares_arrival(a.entry_id, b.entry_id)
    assert not registry.shares_arrival(a.entry_id, c.entry_id)
    assert not registry.shares_arrival(a.entry_id, d.entry_id)
    assert not registry.shares_arrival(d.entry_id, d.entry_id)  # no arrival sensor at all
    assert not registry.shares_arrival(a.entry_id, "unknown")


async def test_failed_setup_leaves_no_stale_zone(hass: HomeAssistant) -> None:
    entry = _zone(hass, "a")
    with patch(
        "homeassistant.config_entries.ConfigEntries.async_forward_entry_setups",
        side_effect=RuntimeError("boom"),
    ):
        assert not await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.SETUP_ERROR
    registry = hass.data.get(DOMAIN, {}).get("registry")
    assert registry is None or entry.entry_id not in registry.entry_ids
