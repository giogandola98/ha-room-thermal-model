"""Open windows wiring (Task 7.3, spec §3.5): the window sensors in the samples (live and
history), the ``window_open`` status, the ``window_suspected`` diagnostic and the held
pre-heat minutes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant, State

from custom_components.room_thermal_model.const import CONF_WINDOW_SENSORS
from custom_components.room_thermal_model.history import reduce_states
from custom_components.room_thermal_model.inputs import ZoneInputs, build_sample, window_open
from custom_components.room_thermal_model.rtm_core.evaluate import Status

from .conftest import CLIMATE, ROOM, SLUG, FakeModel, climate_attrs, make_entry, set_inputs

C = "°C"
T0 = datetime(2026, 1, 10, 8, 0, tzinfo=UTC)
W1 = "binary_sensor.living_room_window"
W2 = "binary_sensor.living_room_door"
ZONE = ZoneInputs(climate=CLIMATE, window_sensors=(W1, W2))


def _st(entity: str, state: str, ts: datetime | None = None) -> State:
    return State(entity, state, {}, last_updated=ts, last_changed=ts)


@pytest.mark.parametrize(
    ("w1", "w2", "expected"),
    [
        ("off", "off", False),
        ("on", "off", True),
        ("off", "open", True),
        ("unavailable", "off", False),
        ("unavailable", None, None),
    ],
)
def test_window_open_reads_the_window_sensors(w1: str, w2: str | None, expected: Any) -> None:
    states = {W1: _st(W1, w1), W2: None if w2 is None else _st(W2, w2)}
    assert window_open(ZONE, states) is expected
    climate = State(CLIMATE, "heat", climate_attrs())
    assert build_sample(ZONE, {CLIMATE: climate, **states}, T0, C).window_open is expected


def test_no_window_sensor_reports_nothing_and_stays_out_of_the_signature() -> None:
    climate = State(CLIMATE, "heat", climate_attrs())
    assert build_sample(ZoneInputs(climate=CLIMATE), {CLIMATE: climate}, T0, C).window_open is None
    assert ZONE.signature == ZoneInputs(climate=CLIMATE).signature
    assert set(ZONE.state_entities) == {CLIMATE, W1, W2}


def test_history_replay_keeps_the_window_state() -> None:
    rows = {
        CLIMATE: [
            State(CLIMATE, "heat", climate_attrs(current=19.0), last_updated=T0, last_changed=T0)
        ],
        W1: [_st(W1, "off", T0), _st(W1, "on", T0 + timedelta(minutes=12))],
    }
    samples = reduce_states(ZONE, C, [rows], T0 + timedelta(minutes=30))
    flags = [s.window_open for s in samples]
    assert flags[0] is False and flags[-1] is True


class WindowModel(FakeModel):
    """Fake model whose status follows the window sensor of its newest sample."""

    def status(self, now: datetime | None = None) -> str:
        if self.samples and self.samples[-1].window_open:
            return str(Status.WINDOW_OPEN)
        return super().status(now)

    def window_suspected(self) -> bool | None:
        return bool(self.samples and self.samples[-1].window_open)


@pytest.fixture
def window_model():
    from unittest.mock import patch

    with patch(
        "custom_components.room_thermal_model.coordinator.create_model",
        side_effect=lambda config: WindowModel(config=config),
    ):
        yield


async def test_an_open_window_reports_window_open_and_holds_the_preheat(
    hass: HomeAssistant, window_model: None
) -> None:
    from .conftest import setup_entry

    set_inputs(hass, full=True)
    hass.states.async_set(W1, "off")
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_SENSORS: [W1]})
    await setup_entry(hass, entry)
    coord = entry.runtime_data
    coord.model.due = True
    await coord.async_refresh()
    await hass.async_block_till_done()
    minutes = hass.states.get(f"sensor.{SLUG}_preheat_minutes").state
    assert hass.states.get(f"sensor.{SLUG}_model_status").state != "window_open"
    assert coord.data.window_suspected is False  # (the diagnostic entity: disabled)
    # the window opens and the room cools: the status says so, the minutes are held
    hass.states.async_set(W1, "on")
    hass.states.async_set(ROOM, "17.5", {"unit_of_measurement": C, "device_class": "temperature"})
    await hass.async_block_till_done()
    coord._last_sample_at = None  # (the debounce: this update takes its own sample)
    await coord.async_refresh()
    await hass.async_block_till_done()
    assert coord.model.samples[-1].window_open is True
    assert hass.states.get(f"sensor.{SLUG}_model_status").state == "window_open"
    assert coord.data.window_suspected is True
    assert hass.states.get(f"sensor.{SLUG}_preheat_minutes").state == minutes
    # closed again: the pre-heat follows the room
    hass.states.async_set(W1, "off")
    await hass.async_block_till_done()
    coord._last_sample_at = None
    await coord.async_refresh()
    await hass.async_block_till_done()
    assert hass.states.get(f"sensor.{SLUG}_model_status").state != "window_open"
    assert hass.states.get(f"sensor.{SLUG}_preheat_minutes").state != minutes


class DetectorModel(FakeModel):
    """Fake model whose detector finds an unflagged opening (``detected``), whatever the
    window sensor reports: the real model ORs the two (``tests/model/test_window.py``)."""

    detected = False

    def status(self, now: datetime | None = None) -> str:
        if self.detected or (self.samples and self.samples[-1].window_open):
            return str(Status.WINDOW_OPEN)
        return super().status(now)

    def window_suspected(self) -> bool | None:
        return self.detected or bool(self.samples and self.samples[-1].window_open)


async def test_an_unflagged_opening_with_the_sensor_closed_holds_the_preheat(
    hass: HomeAssistant,
) -> None:
    from unittest.mock import patch

    from .conftest import setup_entry

    set_inputs(hass, full=True)
    hass.states.async_set(W1, "off")
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_SENSORS: [W1]})
    with patch(
        "custom_components.room_thermal_model.coordinator.create_model",
        side_effect=lambda config: DetectorModel(config=config),
    ):
        await setup_entry(hass, entry)
    coord = entry.runtime_data
    coord.model.due = True
    await coord.async_refresh()
    await hass.async_block_till_done()
    minutes = hass.states.get(f"sensor.{SLUG}_preheat_minutes").state
    # another window opens: the sensor stays closed, the room falls fast
    coord.model.detected = True
    hass.states.async_set(ROOM, "17.5", {"unit_of_measurement": C, "device_class": "temperature"})
    await hass.async_block_till_done()
    coord._last_sample_at = None
    await coord.async_refresh()
    await hass.async_block_till_done()
    assert coord.model.samples[-1].window_open is False
    assert hass.states.get(f"sensor.{SLUG}_model_status").state == "window_open"
    assert coord.data.window_suspected is True
    assert hass.states.get(f"sensor.{SLUG}_preheat_minutes").state == minutes


async def test_the_real_model_gets_the_reported_window(hass: HomeAssistant) -> None:
    from .conftest import setup_entry

    set_inputs(hass, full=True)
    hass.states.async_set(W1, "on")
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, CONF_WINDOW_SENSORS: [W1]})
    await setup_entry(hass, entry)
    coord = entry.runtime_data
    assert coord.current_sample().window_open is True
    assert coord.model.window_suspected() is True
