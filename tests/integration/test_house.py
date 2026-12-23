"""Outdoor source modes and neighbouring room sensors (Home Assistant glue)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant, State
from homeassistant.data_entry_flow import FlowResultType

from custom_components.room_thermal_model.const import (
    CONF_CLIMATE,
    CONF_NEIGHBOR_SENSORS,
    CONF_OUTDOOR_MODE,
    CONF_OUTDOOR_SENSOR,
    CONF_ROOM_SENSOR,
    CONF_WEATHER,
    CONF_ZONE_NAME,
    DOMAIN,
)
from custom_components.room_thermal_model.history import _neighbor_points, reduce_states
from custom_components.room_thermal_model.inputs import (
    ZoneInputs,
    build_sample,
    neighbor_temperature,
    outdoor_temperature,
)
from custom_components.room_thermal_model.rtm_core.base import Sample

from .conftest import (
    CLIMATE,
    OUTDOOR,
    ROOM,
    WEATHER,
    FakeModel,
    climate_attrs,
    make_entry,
    set_inputs,
    setup_entry,
)

C = "°C"
T0 = datetime(2026, 1, 10, 13, 0, tzinfo=UTC)
NB1 = "sensor.corridor_temperature"
NB2 = "sensor.bathroom_temperature"


def _temp(entity_id: str, value: str, ts: datetime | None = None) -> State:
    return State(
        entity_id,
        value,
        {"unit_of_measurement": C},
        last_updated=ts,
        last_changed=ts,
        last_reported=ts,
    )


def _states(sensor: str = "14.0", weather: float | None = 9.0) -> dict[str, State | None]:
    w = State(WEATHER, "sunny", {"temperature": weather, "temperature_unit": C})
    return {
        CLIMATE: State(CLIMATE, "heat", climate_attrs()),
        OUTDOOR: _temp(OUTDOOR, sensor),
        WEATHER: w,
    }


@pytest.mark.parametrize(
    ("mode", "sensor", "weather", "expected"),
    [
        ("sensor", "14.0", 9.0, 14.0),
        ("weather", "14.0", 9.0, 9.0),
        ("min", "14.0", 9.0, 9.0),
        ("min", "7.0", 9.0, 7.0),
        ("min", "unavailable", 9.0, 9.0),
        ("weather", "14.0", None, 14.0),
        ("min", "14.0", None, 14.0),
    ],
)
def test_outdoor_modes(mode: str, sensor: str, weather: float | None, expected: float) -> None:
    """Each mode combines the sensor and the weather; either one is the fallback."""
    inputs = ZoneInputs(climate=CLIMATE, outdoor_sensor=OUTDOOR, weather=WEATHER, outdoor_mode=mode)
    assert outdoor_temperature(inputs, _states(sensor, weather), C) == pytest.approx(expected)


def test_from_data_and_signature() -> None:
    """Defaults keep the old signature; the mode and the neighbours change it."""
    base = {CONF_CLIMATE: CLIMATE, CONF_OUTDOOR_SENSOR: OUTDOOR, CONF_WEATHER: WEATHER}
    plain = ZoneInputs.from_data(base)
    assert plain.outdoor_mode == "sensor"
    assert plain.neighbor_sensors == ()
    assert plain.signature == sorted([CLIMATE, OUTDOOR, WEATHER])
    house = ZoneInputs.from_data(
        base | {CONF_OUTDOOR_MODE: "min", CONF_NEIGHBOR_SENSORS: [NB1, NB2, NB1]}
    )
    assert house.neighbor_sensors == (NB1, NB2)
    assert house.signature == [*sorted([CLIMATE, OUTDOOR, WEATHER, NB1, NB2]), "@outdoor_mode=min"]
    assert ZoneInputs.from_data(base | {CONF_OUTDOOR_MODE: "bogus"}).outdoor_mode == "sensor"


def test_neighbor_temperature() -> None:
    """Mean of the valid, current neighbours; missing only when none is."""
    inputs = ZoneInputs(climate=CLIMATE, neighbor_sensors=(NB1, NB2))
    states = {NB1: _temp(NB1, "20.0", T0), NB2: _temp(NB2, "18.0", T0)}
    assert neighbor_temperature(inputs, states) == pytest.approx(19.0)
    assert neighbor_temperature(inputs, states, T0, timedelta(hours=1)) == pytest.approx(19.0)
    late = T0 + timedelta(hours=2)
    assert neighbor_temperature(inputs, states, late, timedelta(hours=1)) is None
    states[NB2] = State(NB2, "unavailable")
    assert neighbor_temperature(inputs, states) == pytest.approx(20.0)  # partial mean
    assert neighbor_temperature(inputs, states, offsets={NB1: 1.0, NB2: -1.0}) == pytest.approx(
        19.0
    )  # de-biased: where the mean of both sat
    states[NB1] = State(NB1, "unknown")
    assert neighbor_temperature(inputs, states) is None
    assert neighbor_temperature(ZoneInputs(climate=CLIMATE), states) is None
    sample = build_sample(
        inputs,
        {CLIMATE: State(CLIMATE, "heat", climate_attrs())} | {NB1: _temp(NB1, "20.0")},
        T0,
        C,
    )
    assert sample.neighbor_c == pytest.approx(20.0)  # NB2 missing: the partial mean
    assert NB1 in inputs.sample_entities and NB2 in inputs.sample_entities


def test_history_carries_neighbors() -> None:
    """The recorder history reduction fills the neighbour temperature too."""
    inputs = ZoneInputs(climate=CLIMATE, neighbor_sensors=(NB1,))
    climate = State(CLIMATE, "heat", climate_attrs(), last_updated=T0, last_changed=T0)
    rows = {CLIMATE: [climate], NB1: [_temp(NB1, "20.5", T0 + timedelta(minutes=1))]}
    samples = reduce_states(inputs, C, [rows], T0 + timedelta(minutes=30))
    assert samples[-1].neighbor_c == pytest.approx(20.5)


async def _reconfigure(hass: HomeAssistant, entry: Any, surroundings: dict[str, Any]) -> Any:
    flow = hass.config_entries.flow
    result = await entry.start_reconfigure_flow(hass)
    room = {CONF_ZONE_NAME: "Lounge", CONF_CLIMATE: CLIMATE, CONF_ROOM_SENSOR: ROOM}
    result = await flow.async_configure(result["flow_id"], room)
    result = await flow.async_configure(result["flow_id"], {CONF_CLIMATE: CLIMATE})
    result = await flow.async_configure(result["flow_id"], surroundings)
    await hass.async_block_till_done()
    return result


async def test_reconfigure_stores_mode_and_neighbors(hass: HomeAssistant) -> None:
    """The reconfigure step stores the neighbours and a non-default outdoor mode."""
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    # Task 5.3: three steps (room → heating → surroundings); the assertions are unchanged
    result = await _reconfigure(
        hass,
        entry,
        {
            CONF_OUTDOOR_SENSOR: OUTDOOR,
            CONF_WEATHER: WEATHER,
            CONF_OUTDOOR_MODE: "min",
            CONF_NEIGHBOR_SENSORS: [NB1],
        },
    )
    assert result["type"] is FlowResultType.ABORT
    assert entry.data[CONF_OUTDOOR_MODE] == "min"
    assert entry.data[CONF_NEIGHBOR_SENSORS] == [NB1]
    await _reconfigure(hass, entry, {CONF_OUTDOOR_MODE: "sensor"})
    assert CONF_OUTDOOR_MODE not in entry.data  # the default is not stored
    assert CONF_NEIGHBOR_SENSORS not in entry.data


@pytest.mark.parametrize(
    ("stored_inputs", "rebuild"),
    [
        ([CLIMATE, OUTDOOR, WEATHER], True),  # outdoor mode switched to min
        ([CLIMATE, OUTDOOR, WEATHER, "@outdoor_mode=weather"], True),
        ([CLIMATE, OUTDOOR, WEATHER, NB1, "@outdoor_mode=min"], False),  # a neighbour changed
    ],
)
async def test_input_change_rebuilds_older_data(
    hass: HomeAssistant,
    fake_model: None,
    hass_storage: dict[str, Any],
    no_history: Any,
    stored_inputs: list[str],
    rebuild: bool,
) -> None:
    """Older data is kept: daytime outdoor values cleared, neighbours from statistics."""
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_OUTDOOR_MODE: "min", CONF_NEIGHBOR_SENSORS: [NB2]}
    )
    key = f"{DOMAIN}.{entry.entry_id}"
    hass_storage[key] = {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {
            "schema": 2,
            "model": {"fake": True, "fitted": True},
            "last_fit": None,
            "bootstrapped": True,
            "inputs": stored_inputs,
            "history_merged": 3,
        },
    }
    no_history.return_value = [Sample(T0, 20.0, 5.0, 0.0)]
    calls: dict[str, Any] = {}

    def drop_outdoor(self: Any, before_ts: float, keep: Any) -> int:
        calls["drop"] = (before_ts, keep(T0.timestamp()), keep(T0.timestamp() + 8 * 3600))
        return 0

    def fill_neighbor(self: Any, points: Any, before_ts: float, max_gap_s: float = 0) -> int:
        calls["fill"] = (list(points), before_ts)
        return len(points)

    points = [(T0.timestamp() - 7200.0, 19.0), (T0.timestamp() - 3600.0, 19.5)]
    with (
        patch.object(FakeModel, "drop_outdoor", drop_outdoor, create=True),
        patch.object(FakeModel, "fill_neighbor", fill_neighbor, create=True),
        patch(
            "custom_components.room_thermal_model.coordinator.async_load_neighbor_statistics",
            return_value=points,
        ) as stats,
    ):
        await setup_entry(hass, entry)
    model = entry.runtime_data.model
    assert model.history_calls == [False]  # merged, never replaced
    if rebuild:
        # test location San Diego: T0 = 05:00 local (night), 8 h later 13:00 (day)
        assert calls["drop"] == (T0.timestamp(), True, False)
    else:
        assert "drop" not in calls
    assert calls["fill"] == (points, T0.timestamp())
    assert stats.call_args.args[3] == T0
    signature = entry.runtime_data.inputs.signature
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass_storage[key]["data"]["inputs"] == signature


def test_neighbor_points_use_the_valid_sensors_with_offsets() -> None:
    """Hourly points are the offset-corrected mean of the valid neighbours, at mid-hour."""
    stats = {
        NB1: [{"start": 0.0, "mean": 20.0}, {"start": 3600.0, "mean": 21.0}],
        NB2: [{"start": 0.0, "mean": 18.0}, {"start": 3600.0, "mean": None}],
    }
    # no offsets given: zeros (no window-derived offsets); with them, de-biased
    assert _neighbor_points(stats, (NB1, NB2)) == [(1800.0, 19.0), (5400.0, 21.0)]
    offsets = {NB1: 1.0, NB2: -1.0}
    assert _neighbor_points(stats, (NB1, NB2), offsets) == [(1800.0, 19.0), (5400.0, 20.0)]
