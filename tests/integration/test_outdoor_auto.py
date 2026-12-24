"""Outdoor mode ``auto`` in the zone (Task 7.1): the samples carry the raw sensor and
weather, the coordinator keeps the live calibration, uses ``weather + offset`` and raises
an informational repair while the outdoor sensor is in the sun."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util

from custom_components.room_thermal_model.const import CONF_OUTDOOR_MODE, DOMAIN
from custom_components.room_thermal_model.inputs import ZoneInputs, build_sample
from custom_components.room_thermal_model.rtm_core.outdoor import OutdoorCalibration
from custom_components.room_thermal_model.rtm_core.sun import elevation_deg
from custom_components.room_thermal_model.sensor import OutdoorUsedSensor

from .conftest import (
    CLIMATE,
    OUTDOOR,
    WEATHER,
    climate_attrs,
    make_entry,
    set_inputs,
    setup_entry,
)
from .test_forecast import register_weather

C = "°C"
ISSUE = "outdoor_sun_exposure"


DAYS = 4
DAY0 = 20_100  # 2025-01-12 (days since the epoch): the hand days start then


def _midnight(hass: HomeAssistant, day: int) -> float:
    """The local solar midnight starting ``day`` at the test location."""
    return day * 86400.0 - hass.config.longitude * 240.0


@pytest.fixture
def noon(hass: HomeAssistant, freezer: FrozenDateTimeFactory) -> datetime:
    """The clock at the solar noon after the hand days: the live samples of the tests
    are daytime ones (no night offset of their own)."""
    now = dt_util.utc_from_timestamp(_midnight(hass, DAY0 + DAYS) + 12 * 3600.0)
    freezer.move_to(now)
    return now


def _calibration(hass: HomeAssistant, sun_k: float, days: int = DAYS) -> OutdoorCalibration:
    """Hand days at the test location: weather 6 °C, the sensor 1 K above it at night and
    ``sun_k`` more while the sun is 10° up."""
    lat, lon = hass.config.latitude, hass.config.longitude
    cal = OutdoorCalibration(lon)
    start = _midnight(hass, DAY0 + DAYS - days)
    for i in range(days * 96):
        ts = start + i * 900.0
        elev = elevation_deg(ts, lat, lon)
        cal.update(ts, 7.0 + (sun_k if elev > 10.0 else 0.0), 6.0, elev)
    return cal


@pytest.mark.parametrize("mode", ["sensor", "weather", "min", "auto"])
def test_samples_carry_the_raw_sensor_and_weather(mode: str) -> None:
    """Whatever the mode: the sample (and so the ring) stores both sources as read."""
    inputs = ZoneInputs(climate=CLIMATE, outdoor_sensor=OUTDOOR, weather=WEATHER, outdoor_mode=mode)
    states: dict[str, State | None] = {
        CLIMATE: State(CLIMATE, "heat", climate_attrs()),
        OUTDOOR: State(OUTDOOR, "14.0", {"unit_of_measurement": C}),
        WEATHER: State(WEATHER, "sunny", {"temperature": 9.0, "temperature_unit": C}),
    }
    sample = build_sample(inputs, states, dt_util.utcnow(), C)
    assert sample.outdoor_c == 14.0
    assert sample.weather_c == 9.0


async def test_a_min_zone_reads_as_before(
    hass: HomeAssistant, fake_model: None, noon: datetime
) -> None:
    """Upgrade safety: a v0.5 zone in ``min`` keeps its outdoor value (sensor 5 °C,
    weather 6 °C) and gets no sun-exposure repair from shaded readings."""
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_OUTDOOR_MODE: "min"})
    await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    await coordinator.async_refresh()
    assert coordinator.data.outdoor_c == 5.0
    sample = coordinator.model.samples[-1]
    assert (sample.outdoor_c, sample.weather_c) == (5.0, 6.0)
    hass.states.async_set(OUTDOOR, "8.0", {"unit_of_measurement": C})
    await hass.async_block_till_done(wait_background_tasks=True)
    await coordinator.async_refresh()
    assert coordinator.data.outdoor_c == 6.0
    assert ir.async_get(hass).async_get_issue(DOMAIN, f"{ISSUE}_{entry.entry_id}") is None


async def test_auto_uses_the_calibrated_weather_and_reports_the_sun(
    hass: HomeAssistant, fake_model: None, hass_storage: dict[str, Any], noon: datetime
) -> None:
    set_inputs(hass, full=True)
    register_weather(hass)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_OUTDOOR_MODE: "auto"})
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
            "inputs": None,
            "history_merged": 3,
            "outdoor_calibration": _calibration(hass, 10.0).to_dict(),
        },
    }
    await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    assert coordinator.outdoor_cal.exposed
    coordinator.model.due = True
    await coordinator.async_refresh()
    await hass.async_block_till_done(wait_background_tasks=True)
    # the weather (6 °C) + the night offset (1 K); the sensor reads 5 °C
    assert coordinator.data.outdoor_c == pytest.approx(7.0)
    call = coordinator.model.preheat_calls[-1]
    assert call["outdoor"] == pytest.approx(7.0)
    # the forecast is calibrated too (the hourly items of the fake weather service)
    assert call["forecast"]
    issue = ir.async_get(hass).async_get_issue(DOMAIN, f"{ISSUE}_{entry.entry_id}")
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING
    assert not issue.is_fixable
    assert issue.translation_placeholders == {"zone": entry.title, "excess": "10.0"}
    # a shaded sensor again: the issue goes
    coordinator.outdoor_cal = _calibration(hass, 0.0)
    await coordinator.async_refresh()
    assert ir.async_get(hass).async_get_issue(DOMAIN, f"{ISSUE}_{entry.entry_id}") is None
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    saved = hass_storage[key]["data"]["outdoor_calibration"]
    assert OutdoorCalibration.from_dict(saved).offset == pytest.approx(1.0)


async def test_forecast_gets_the_offset_in_auto(
    hass: HomeAssistant, fake_model: None, noon: datetime
) -> None:
    set_inputs(hass, full=True)
    register_weather(hass)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_OUTDOOR_MODE: "auto"})
    await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    coordinator.model.due = True
    await coordinator.async_refresh()
    raw = list(coordinator.model.preheat_calls[-1]["forecast"])
    coordinator.outdoor_cal = _calibration(hass, 0.0)
    await coordinator.async_refresh()
    shifted = coordinator.model.preheat_calls[-1]["forecast"]
    assert [p.outdoor_c for p in shifted] == pytest.approx([p.outdoor_c + 1.0 for p in raw])


async def test_the_outdoor_used_sensor_shows_the_calibration(
    hass: HomeAssistant, fake_model: None, noon: datetime
) -> None:
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_OUTDOOR_MODE: "auto"})
    await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    coordinator.outdoor_cal = _calibration(hass, 10.0)
    await coordinator.async_refresh()
    sensor = OutdoorUsedSensor(coordinator)  # disabled by default: read it directly
    assert sensor.native_value == pytest.approx(7.0)
    attrs = sensor.extra_state_attributes
    assert attrs["offset_k"] == pytest.approx(1.0)
    assert attrs["sun_excess_k"] == pytest.approx(10.0)
    assert attrs["sun_exposed"] is True
    assert attrs["sensor_c"] == 5.0
    assert attrs["weather_c"] == 6.0
    assert attrs["outdoor_mode"] == "auto"


async def test_a_new_calibration_learns_from_the_imported_history(
    hass: HomeAssistant, no_history: Any
) -> None:
    """The real model: after the history import the calibration is seeded from the ring
    (the raw sensor and weather of the imported days), not left empty for days."""
    from datetime import timedelta

    from custom_components.room_thermal_model.rtm_core.synthetic import generate, radiator_room

    spec = radiator_room(weather=True, weather_offset_k=1.0)
    run = await hass.async_add_executor_job(
        lambda: generate(spec, days=4, start=dt_util.utcnow() - timedelta(days=4), sample_minutes=5)
    )
    no_history.return_value = run.samples
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_OUTDOOR_MODE: "auto"})
    await setup_entry(hass, entry)
    cal = entry.runtime_data.outdoor_cal
    assert cal.has_data
    # 1 K + the lag of the hourly weather: the synthetic outdoor rises through the
    # night at the test location (its daily cycle is on UTC)
    assert cal.offset == pytest.approx(1.0, abs=0.5)
    assert not cal.exposed  # a shaded synthetic sensor
