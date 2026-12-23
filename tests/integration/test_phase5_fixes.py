"""Phase 5 whole-branch review, fix wave: M1 (gaps persisted), M2 (late VTherm markers),
M7 (VTherm auto start/stop keeps the heat-signal result), M8a (one offsets read)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

from homeassistant.core import HomeAssistant, State
from homeassistant.util import dt as dt_util

from custom_components.room_thermal_model.adapters import (
    AdapterCache,
    ClimateAction,
    ClimateFallback,
    VThermPower,
)
from custom_components.room_thermal_model.const import (
    CONF_NEIGHBOR_SENSORS,
    DOMAIN,
    HISTORY_MERGE_VERSION,
)
from custom_components.room_thermal_model.inputs import GapTracker, ZoneInputs

from .conftest import CLIMATE, ROOM, climate_attrs, make_entry, set_inputs, setup_entry
from .test_repairs import _history, _issues, _refresh, _setup_with_history

C = "°C"
NB1, NB2 = "sensor.kitchen_temperature", "sensor.hall_temperature"


# ----- M1: the learnt reporting gaps survive a restart -----------------------------------


def test_gap_tracker_round_trip_keeps_at_most_50_gaps() -> None:
    tracker = GapTracker()
    t0 = dt_util.utcnow()
    for i in range(80):
        tracker.update(ROOM, t0 + timedelta(minutes=10 * i))
    data = tracker.to_dict()
    assert len(data[ROOM]) == 50
    restored = GapTracker.from_dict(data, {ROOM})
    cap = timedelta(hours=6)
    assert restored.max_age(ROOM, cap) == tracker.max_age(ROOM, cap) < cap
    assert GapTracker.from_dict(data, {"sensor.other"}).max_age(ROOM, cap) == cap
    assert (
        GapTracker.from_dict({"x": "bad", ROOM: [1, "y", None]}, {ROOM}).max_age(ROOM, cap) == cap
    )


async def test_learnt_gaps_survive_a_restart(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any]
) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    coordinator = entry.runtime_data
    t0 = dt_util.utcnow() - timedelta(hours=10)
    for i in range(20):
        coordinator.gaps.update(ROOM, t0 + timedelta(minutes=10 * i))
    cap = coordinator.max_age
    learnt = coordinator.gaps.max_age(ROOM, cap)
    assert learnt < cap
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    stored = hass_storage[f"{DOMAIN}.{entry.entry_id}"]["data"]
    assert len(stored["gaps"][ROOM]) == 19
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert entry.runtime_data is not coordinator
    assert entry.runtime_data.gaps.max_age(ROOM, cap) == learnt


# ----- M2: VTherm markers that appear after the adapter was final ------------------------


def test_late_vtherm_markers_re_resolve_once() -> None:
    inputs = ZoneInputs(climate=CLIMATE)
    cache = AdapterCache(inputs)
    plain = State(CLIMATE, "heat", climate_attrs(action="idle"))
    assert isinstance(cache.get({CLIMATE: plain}), ClimateAction)
    vtherm = State(CLIMATE, "heat", climate_attrs(action="heating", on_percent=0.3))
    resolved = cache.get({CLIMATE: vtherm})
    assert isinstance(resolved, VThermPower)
    assert cache.get({CLIMATE: plain}) is resolved  # once: final again


def test_late_vtherm_markers_after_the_fallback() -> None:
    inputs = ZoneInputs(climate=CLIMATE)
    cache = AdapterCache(inputs)
    bare = State(CLIMATE, "heat", {"current_temperature": 19.0, "temperature": 21.0})
    assert isinstance(cache.get({CLIMATE: bare}), ClimateFallback)
    # the fallback went final on other attributes first...
    grown = State(CLIMATE, "heat", {**bare.attributes, "friendly_name": "x"})
    assert isinstance(cache.get({CLIMATE: grown}), ClimateFallback)
    # ...then the VTherm attributes arrive
    vtherm = State(CLIMATE, "heat", {**grown.attributes, "power_percent": 40})
    assert isinstance(cache.get({CLIMATE: vtherm}), VThermPower)


# ----- M7: VTherm auto start/stop -----------------------------------------------------------


async def _never_on_zone(hass: HomeAssistant):
    set_inputs(hass, full=True)
    entry = await _setup_with_history(hass, _history(outdoor=4.0), make_entry(hass, full=True))
    assert _issues(hass, "heat_signal_never_on")
    return entry


async def test_auto_stopped_vtherm_keeps_the_heat_signal_result(hass: HomeAssistant) -> None:
    """``off`` by auto start/stop (the user's mode is still heat): the last result and the
    issue stay; the check is skipped only for a mode the user switched off."""
    entry = await _never_on_zone(hass)
    hass.states.async_set(CLIMATE, "off", climate_attrs(requested_state={"hvac_mode": "heat"}))
    await hass.async_block_till_done(wait_background_tasks=True)
    await _refresh(hass, entry)
    assert _issues(hass, "heat_signal_never_on")
    assert entry.runtime_data.heat_signal is not None
    hass.states.async_set(CLIMATE, "off", climate_attrs(requested_state={"hvac_mode": "off"}))
    await hass.async_block_till_done(wait_background_tasks=True)
    await _refresh(hass, entry)
    assert not _issues(hass, "heat_signal_never_on")


async def test_auto_stop_reason_alone_keeps_the_result(hass: HomeAssistant) -> None:
    entry = await _never_on_zone(hass)
    hass.states.async_set(CLIMATE, "off", climate_attrs(hvac_off_reason="auto_start_stop"))
    await hass.async_block_till_done(wait_background_tasks=True)
    await _refresh(hass, entry)
    assert _issues(hass, "heat_signal_never_on")


# ----- M8a: one neighbour offsets read at the first upgrade -------------------------------


async def test_upgrade_reads_the_neighbour_offsets_once(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any]
) -> None:
    set_inputs(hass, full=True)
    for nb in (NB1, NB2):
        hass.states.async_set(nb, "20.0", {"unit_of_measurement": C})
    entry = make_entry(hass)
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_NEIGHBOR_SENSORS: [NB1, NB2]}
    )
    key = f"{DOMAIN}.{entry.entry_id}"
    hass_storage[key] = {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {
            "schema": 2,
            "model": {"fake": True, "fitted": True},
            "bootstrapped": True,
            "inputs": sorted([CLIMATE, NB1, NB2]),
            "history_merged": HISTORY_MERGE_VERSION - 1,
        },
    }
    reader = AsyncMock(return_value={NB1: 0.2, NB2: -0.2})
    with patch(
        "custom_components.room_thermal_model.coordinator.async_load_neighbor_offsets", reader
    ):
        await setup_entry(hass, entry)
    assert entry.runtime_data.history_merged == HISTORY_MERGE_VERSION
    assert reader.await_count == 1
    assert entry.runtime_data.neighbor_offsets == {NB1: 0.2, NB2: -0.2}
