"""Solar proxy wiring (Task 7.2): cloud coverage from the weather entity (live, history and
forecast) and the main window direction option."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import voluptuous as vol
from homeassistant.core import HomeAssistant, State

from custom_components.room_thermal_model.const import (
    CONF_HALF_LIFE_DAYS,
    CONF_HISTORY_DAYS,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_UPDATE_INTERVAL_MINUTES,
    CONF_WINDOW_DIRECTION,
    DOMAIN,
    HISTORY_MERGE_VERSION,
)
from custom_components.room_thermal_model.forecast import parse_forecast
from custom_components.room_thermal_model.history import reduce_states
from custom_components.room_thermal_model.inputs import ZoneInputs, build_sample
from custom_components.room_thermal_model.rtm_core.base import (
    ForecastPoint,
    Sample,
    ThermalParameters,
)

from .conftest import (
    CLIMATE,
    OUTDOOR,
    WEATHER,
    climate_attrs,
    make_entry,
    set_inputs,
    setup_entry,
)

C = "°C"
T0 = datetime(2026, 1, 10, 8, 0, tzinfo=UTC)
ZONE = ZoneInputs(climate=CLIMATE, outdoor_sensor=OUTDOOR, weather=WEATHER)


def _weather(cloud: Any = 62.5, state: str = "cloudy", ts: datetime | None = None) -> State:
    attrs: dict[str, Any] = {"temperature": 6.0, "temperature_unit": C}
    if cloud is not None:
        attrs["cloud_coverage"] = cloud
    return State(WEATHER, state, attrs, last_updated=ts, last_changed=ts)


def test_parse_forecast_carries_the_cloud_coverage() -> None:
    items = [
        {"datetime": T0.isoformat(), "temperature": 5.0, "cloud_coverage": 80},
        {"datetime": (T0 + timedelta(hours=1)).isoformat(), "temperature": 6.0},
        {
            "datetime": (T0 + timedelta(hours=2)).isoformat(),
            "temperature": 7.0,
            "cloud_coverage": "x",
        },
    ]
    points = parse_forecast(items, "hourly", C)
    assert [p.cloud_pct for p in points] == [80.0, None, None]
    assert [p.outdoor_c for p in points] == [5.0, 6.0, 7.0]


def test_build_sample_reads_the_cloud_coverage_of_the_weather_entity() -> None:
    climate = State(CLIMATE, "heat", climate_attrs())
    sample = build_sample(ZONE, {CLIMATE: climate, WEATHER: _weather()}, T0, C)
    assert sample.cloud_pct == 62.5
    assert build_sample(ZONE, {CLIMATE: climate, WEATHER: _weather(None)}, T0, C).cloud_pct is None
    off = _weather(state="unavailable")
    assert build_sample(ZONE, {CLIMATE: climate, WEATHER: off}, T0, C).cloud_pct is None
    no_weather = ZoneInputs(climate=CLIMATE)
    assert (
        build_sample(no_weather, {CLIMATE: climate, WEATHER: _weather()}, T0, C).cloud_pct is None
    )


def test_history_replay_keeps_the_cloud_coverage() -> None:
    rows = {
        CLIMATE: [
            State(CLIMATE, "heat", climate_attrs(current=19.0), last_updated=T0, last_changed=T0)
        ],
        WEATHER: [_weather(40.0, ts=T0), _weather(90.0, ts=T0 + timedelta(minutes=12))],
    }
    samples = reduce_states(ZONE, C, [rows], T0 + timedelta(minutes=30))
    clouds = [s.cloud_pct for s in samples if s.cloud_pct is not None]
    assert clouds[0] == 40.0 and clouds[-1] == 90.0


async def test_coordinator_reads_the_window_direction_and_keeps_the_forecast_cloud(
    hass: HomeAssistant,
) -> None:
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_DIRECTION: "sw"})
    await setup_entry(hass, entry)
    coord = entry.runtime_data
    assert coord.model_config.window_direction == "sw"
    pts = [ForecastPoint(T0, 5.0, cloud_pct=70.0)]
    coord.inputs = replace(coord.inputs, outdoor_mode="auto")
    with patch.object(type(coord.outdoor_cal), "offset", property(lambda _s: 1.5)):
        shifted = coord._calibrated_forecast(pts)
    assert shifted[0].outdoor_c == 6.5 and shifted[0].cloud_pct == 70.0


def _suggested(result: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in result["data_schema"].schema:
        if isinstance(key, vol.Marker) and "suggested_value" in (key.description or {}):
            out[str(key)] = key.description["suggested_value"]
    return out


FORM = {
    CONF_TARGET_MODE: "fixed",
    CONF_TARGET_TEMPERATURE: 20.5,
    CONF_HALF_LIFE_DAYS: 21,
    CONF_HISTORY_DAYS: 30,
    CONF_UPDATE_INTERVAL_MINUTES: 5,
}


async def test_options_change_the_window_direction(hass: HomeAssistant) -> None:
    """The main window direction is an option too (stored in the entry data, like the
    outdoor mode): a change reloads the zone with the new direction; "none" clears it."""
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _suggested(result)[CONF_WINDOW_DIRECTION] == "none"
    await hass.config_entries.options.async_configure(result["flow_id"], dict(FORM))
    await hass.async_block_till_done(wait_background_tasks=True)
    before = entry.runtime_data
    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        result["flow_id"], {**FORM, CONF_WINDOW_DIRECTION: "se"}
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    assert entry.data[CONF_WINDOW_DIRECTION] == "se"
    assert CONF_WINDOW_DIRECTION not in entry.options
    assert entry.runtime_data is not before
    assert entry.runtime_data.model_config.window_direction == "se"
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _suggested(result)[CONF_WINDOW_DIRECTION] == "se"
    await hass.config_entries.options.async_configure(
        result["flow_id"], {**FORM, CONF_WINDOW_DIRECTION: "none"}
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    assert CONF_WINDOW_DIRECTION not in entry.data
    assert entry.runtime_data.model_config.window_direction is None


# -- fix round 1 ---------------------------------------------------------------------------
def test_signature_changes_only_with_a_window_direction() -> None:
    """I1: a zone without a direction keeps the exact old signature (owner parity); a set
    direction is part of what the parameters depend on."""
    plain = ZoneInputs.from_data({"climate_entity": CLIMATE, "weather_entity": WEATHER})
    none = ZoneInputs.from_data(
        {"climate_entity": CLIMATE, "weather_entity": WEATHER, CONF_WINDOW_DIRECTION: "none"}
    )
    south = ZoneInputs.from_data(
        {"climate_entity": CLIMATE, "weather_entity": WEATHER, CONF_WINDOW_DIRECTION: "s"}
    )
    bad = ZoneInputs.from_data(
        {"climate_entity": CLIMATE, "weather_entity": WEATHER, CONF_WINDOW_DIRECTION: "up"}
    )
    assert plain.signature == sorted([CLIMATE, WEATHER])
    assert none.signature == plain.signature == bad.signature
    assert south.window_direction == "s" and none.window_direction is None
    assert south.signature == [*sorted([CLIMATE, WEATHER]), "@window=s"]


async def test_a_window_direction_change_refits_the_parameters(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any], no_history: Any
) -> None:
    """I1: the UI promises a refit; a stored model learnt without the direction has its
    parameters reset (the data stay)."""
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    stored = ZoneInputs.from_data(dict(entry.data)).signature
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_DIRECTION: "e"})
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
            "inputs": stored,
            "inputs_window": "",  # written by this version, without a direction
            "history_merged": 3,
        },
    }
    no_history.return_value = [Sample(T0, 20.0, 5.0, 0.0)]
    await setup_entry(hass, entry)
    model = entry.runtime_data.model
    assert model.parameter_resets == 1
    assert model.history_calls == [False]  # data kept, the history merged over it
    assert entry.runtime_data.inputs.signature[-1] == "@window=e"


def _store(key: str, inputs: list[str], **extra: Any) -> dict[str, Any]:
    return {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {
            "schema": 2,
            "model": {"fake": True, "fitted": True},
            "last_fit": None,
            "bootstrapped": True,
            "inputs": inputs,
            "history_merged": HISTORY_MERGE_VERSION,
            **extra,
        },
    }


async def test_an_upgrade_with_the_window_direction_already_set_changes_nothing(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any], no_history: Any
) -> None:
    """Re-review N1: 0.6.0b0 stored the direction in the entry but not in the signature
    (it did not affect the model then): the upgrade adopts it without a reset; a later
    real change still resets."""
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_DIRECTION: "s"})
    old_signature = ZoneInputs.from_data({**entry.data, CONF_WINDOW_DIRECTION: "none"}).signature
    key = f"{DOMAIN}.{entry.entry_id}"
    hass_storage[key] = _store(key, old_signature)  # written by 0.6.0b0: no marker
    no_history.return_value = [Sample(T0, 20.0, 5.0, 0.0)]
    await setup_entry(hass, entry)
    coord = entry.runtime_data
    model = coord.model
    assert model.parameter_resets == 0 and model.history_calls == []
    assert coord.history_merged == HISTORY_MERGE_VERSION
    assert model.params == ThermalParameters(3.0, 0.125, 0.0, 30.0)  # published unchanged
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    saved = hass_storage[key]["data"]
    assert saved["inputs"][-1] == "@window=s" and saved["inputs_window"] == "s"
    # (b) a real change after the upgrade still resets
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_DIRECTION: "e"})
    await setup_entry(hass, entry)
    assert entry.runtime_data.model.parameter_resets == 1
    assert entry.runtime_data.inputs.signature[-1] == "@window=e"


async def test_setting_a_direction_on_a_zone_stored_without_one_resets(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any], no_history: Any
) -> None:
    """A store written by this version without a direction: setting one is a change."""
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    key = f"{DOMAIN}.{entry.entry_id}"
    plain = ZoneInputs.from_data(dict(entry.data)).signature
    hass_storage[key] = _store(key, plain, inputs_window="")
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_DIRECTION: "w"})
    no_history.return_value = [Sample(T0, 20.0, 5.0, 0.0)]
    await setup_entry(hass, entry)
    assert entry.runtime_data.model.parameter_resets == 1


async def test_a_downgrade_and_re_upgrade_with_the_same_direction_changes_nothing(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any], no_history: Any
) -> None:
    """Phase 7 R1: 0.6.0b0 carries the unknown ``inputs_window`` key but rewrites the
    signature without the token; the key holds the direction the parameters were learnt
    with, so a re-upgrade with that direction does not reset, another one does."""
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_DIRECTION: "s"})
    old_signature = ZoneInputs.from_data({**entry.data, CONF_WINDOW_DIRECTION: "none"}).signature
    key = f"{DOMAIN}.{entry.entry_id}"
    hass_storage[key] = _store(key, old_signature, inputs_window="s")  # after a downgrade
    no_history.return_value = [Sample(T0, 20.0, 5.0, 0.0)]
    await setup_entry(hass, entry)
    assert entry.runtime_data.model.parameter_resets == 0
    assert entry.runtime_data.history_merged == HISTORY_MERGE_VERSION
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    # the downgraded core ran with the old direction; the user then picked another
    hass_storage[key] = _store(key, old_signature, inputs_window="s")
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_DIRECTION: "n"})
    await setup_entry(hass, entry)
    assert entry.runtime_data.model.parameter_resets == 1
