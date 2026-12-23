"""Repairs of Task 5.4: input missing (Review Focus 1), heat signal never on (Review Focus 2).

The kept repairs (``setpoint_below_current``, ``storage_newer_version``) have their own
tests (test_runtime.py, test_storage_migration.py).
"""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import patch

from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, STATE_UNKNOWN
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.room_thermal_model.const import (
    CONF_EFFORT_SENSOR,
    CONF_EMITTER_TYPE,
    CONF_NEIGHBOR_SENSORS,
    CONF_OUTDOOR_SENSOR,
    CONF_ROOM_SENSOR,
    CONF_ZONE_NAME,
    DOMAIN,
)
from custom_components.room_thermal_model.rtm_core.base import Sample

from .conftest import (
    CLIMATE,
    MISSING,
    OUTDOOR,
    ROOM,
    SLUG,
    ZONE,
    climate_attrs,
    make_entry,
    set_inputs,
    setup_entry,
)

NEIGHBOR = "sensor.kitchen_temperature"
C = "°C"


def _issue_id(entry: MockConfigEntry, entity_id: str) -> str:
    return f"input_missing_{entry.entry_id}_{entity_id}"


def _issues(hass: HomeAssistant, prefix: str) -> list[ir.IssueEntry]:
    return [
        i
        for (domain, issue_id), i in ir.async_get(hass).issues.items()
        if domain == DOMAIN and issue_id.startswith(prefix)
    ]


def _register(hass: HomeAssistant, entity_id: str) -> None:
    """A registry entry for an input (as a UI-created sensor has)."""
    domain, object_id = entity_id.split(".", 1)
    er.async_get(hass).async_get_or_create(domain, "test", object_id, suggested_object_id=object_id)


def _remove(hass: HomeAssistant, entity_id: str) -> None:
    """Delete an input: gone from the entity registry and from the state machine."""
    registry = er.async_get(hass)
    if registry.async_get(entity_id) is not None:
        registry.async_remove(entity_id)
    hass.states.async_remove(entity_id)


async def _refresh(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    await entry.runtime_data.async_refresh()
    await hass.async_block_till_done(wait_background_tasks=True)


# ----- input_missing ----------------------------------------------------------------------


async def test_removed_outdoor_sensor_raises_input_missing_and_the_zone_keeps_going(
    hass: HomeAssistant, fake_model: None
) -> None:
    _register(hass, OUTDOOR)  # before its state exists (else the id gets a suffix)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    entry.runtime_data.model.due = True
    await _refresh(hass, entry)
    assert not _issues(hass, "input_missing")
    _remove(hass, OUTDOOR)
    await _refresh(hass, entry)
    issues = _issues(hass, "input_missing")
    assert [i.issue_id for i in issues] == [_issue_id(entry, OUTDOOR)]
    assert issues[0].translation_key == "input_missing"
    assert issues[0].translation_placeholders == {"zone": ZONE, "entity": OUTDOOR}
    assert issues[0].severity is ir.IssueSeverity.WARNING
    # it keeps publishing with the remaining inputs (the weather gives the outdoor)
    state = hass.states.get(f"sensor.{SLUG}_preheat_minutes")
    assert state is not None and state.state not in (STATE_UNKNOWN, "unavailable")
    assert entry.runtime_data.data.outdoor_c == 6.0
    status = hass.states.get(f"sensor.{SLUG}_model_status")
    assert status is not None and status.attributes["missing_inputs"] == [OUTDOOR]
    # more updates: still exactly one issue for that input
    await _refresh(hass, entry)
    await _refresh(hass, entry)
    assert len(_issues(hass, "input_missing")) == 1


async def test_one_issue_per_missing_input(hass: HomeAssistant, fake_model: None) -> None:
    set_inputs(hass, full=True)
    hass.states.async_set(NEIGHBOR, "20.0", {"unit_of_measurement": C})
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_NEIGHBOR_SENSORS: [NEIGHBOR]}
    )
    await setup_entry(hass, entry)
    _remove(hass, NEIGHBOR)
    _remove(hass, OUTDOOR)
    await _refresh(hass, entry)
    assert {i.issue_id for i in _issues(hass, "input_missing")} == {
        _issue_id(entry, NEIGHBOR),
        _issue_id(entry, OUTDOOR),
    }


async def test_renamed_input_raises_input_missing(hass: HomeAssistant, fake_model: None) -> None:
    _register(hass, OUTDOOR)  # before its state exists (else the id gets a suffix)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    registry = er.async_get(hass)
    registry.async_update_entity(OUTDOOR, new_entity_id="sensor.garden_temperature")
    hass.states.async_remove(OUTDOOR)
    await hass.async_block_till_done(wait_background_tasks=True)
    # the registry event alone triggers the check (no poll needed)
    assert [i.issue_id for i in _issues(hass, "input_missing")] == [_issue_id(entry, OUTDOOR)]


async def test_input_coming_back_deletes_the_issue(hass: HomeAssistant, fake_model: None) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    _remove(hass, OUTDOOR)
    await _refresh(hass, entry)
    assert _issues(hass, "input_missing")
    hass.states.async_set(OUTDOOR, "4.0", {"unit_of_measurement": C})
    await hass.async_block_till_done(wait_background_tasks=True)
    await _refresh(hass, entry)
    assert not _issues(hass, "input_missing")


async def test_not_loaded_input_is_not_missing(hass: HomeAssistant, fake_model: None) -> None:
    """An input with a registry entry but no state (its integration not loaded yet, or
    disabled) is not reported: only an entity gone from the registry is."""
    _register(hass, OUTDOOR)  # before its state exists (else the id gets a suffix)
    set_inputs(hass, full=True)
    hass.states.async_remove(OUTDOOR)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    await _refresh(hass, entry)
    assert not _issues(hass, "input_missing")


async def test_no_issue_while_home_assistant_starts(hass: HomeAssistant, fake_model: None) -> None:
    """At startup inputs load in any order: nothing is reported before HA has started,
    so an issue never flaps on and off at a restart."""
    set_inputs(hass, full=True)
    hass.states.async_remove(OUTDOOR)  # not there yet
    hass.set_state(CoreState.starting)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    await _refresh(hass, entry)
    assert not _issues(hass, "input_missing")
    hass.states.async_set(OUTDOOR, "4.0", {"unit_of_measurement": C})  # loaded later
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done(wait_background_tasks=True)
    await _refresh(hass, entry)
    assert not _issues(hass, "input_missing")


async def test_missing_after_start_is_reported_at_started(
    hass: HomeAssistant, fake_model: None
) -> None:
    set_inputs(hass, full=True)
    hass.states.async_remove(OUTDOOR)
    hass.set_state(CoreState.starting)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    assert not _issues(hass, "input_missing")
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert [i.issue_id for i in _issues(hass, "input_missing")] == [_issue_id(entry, OUTDOOR)]


async def test_removing_the_zone_deletes_its_issues(hass: HomeAssistant, fake_model: None) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    _remove(hass, OUTDOOR)
    await _refresh(hass, entry)
    assert _issues(hass, "input_missing")
    assert await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert not _issues(hass, "input_missing")


async def test_an_input_configured_away_drops_its_issue(
    hass: HomeAssistant, fake_model: None
) -> None:
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    _remove(hass, OUTDOOR)
    await _refresh(hass, entry)
    assert _issues(hass, "input_missing")
    data = {k: v for k, v in entry.data.items() if k != CONF_OUTDOOR_SENSOR}
    hass.config_entries.async_update_entry(entry, data=data)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert not _issues(hass, "input_missing")


# ----- heat_signal_never_on -------------------------------------------------------------


def _history(outdoor: float, effort: float = 0.0, days: int = 15) -> list[Sample]:
    end = dt_util.utcnow().replace(second=0, microsecond=0)
    start = end - timedelta(days=days)
    n = days * 288
    return [
        Sample(start + timedelta(minutes=5 * i), 18.0 + 0.2 * ((i // 36) % 2), outdoor, effort)
        for i in range(n)
    ]


async def _setup_with_history(
    hass: HomeAssistant, samples: list[Sample], entry: MockConfigEntry
) -> MockConfigEntry:
    with patch(
        "custom_components.room_thermal_model.coordinator.async_load_zone_history",
        return_value=samples,
    ):
        await setup_entry(hass, entry)
    await _refresh(hass, entry)
    return entry


async def test_heat_signal_never_on_for_14_cold_days(hass: HomeAssistant) -> None:
    set_inputs(hass, full=True)
    entry = await _setup_with_history(hass, _history(outdoor=4.0), make_entry(hass, full=True))
    issues = _issues(hass, "heat_signal_never_on")
    assert [i.issue_id for i in issues] == [f"heat_signal_never_on_{entry.entry_id}"]
    assert issues[0].translation_placeholders["zone"] == ZONE
    status = hass.states.get(f"sensor.{SLUG}_model_status")
    assert status is not None and status.attributes["heat_signal_never_on"] is True
    assert "heat_signal_never_on" in status.attributes["reasons"]


async def test_heat_signal_never_on_not_in_summer(hass: HomeAssistant) -> None:
    set_inputs(hass, full=True)
    await _setup_with_history(hass, _history(outdoor=20.0), make_entry(hass, full=True))
    assert not _issues(hass, "heat_signal_never_on")


async def test_heat_signal_that_works_raises_nothing(hass: HomeAssistant) -> None:
    set_inputs(hass, full=True)
    samples = _history(outdoor=4.0)
    for i in range(1000, 1012):
        samples[i] = Sample(samples[i].ts, samples[i].indoor_c, 4.0, 1.0)
    await _setup_with_history(hass, samples, make_entry(hass, full=True))
    assert not _issues(hass, "heat_signal_never_on")


async def test_heat_signal_never_on_not_for_unheated_zones(hass: HomeAssistant) -> None:
    hass.states.async_set(ROOM, "18.0", {"unit_of_measurement": C, "device_class": "temperature"})
    hass.states.async_set(OUTDOOR, "4.0", {"unit_of_measurement": C})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=ZONE,
        unique_id=ROOM,
        data={
            CONF_ZONE_NAME: ZONE,
            CONF_ROOM_SENSOR: ROOM,
            CONF_OUTDOOR_SENSOR: OUTDOOR,
            CONF_EMITTER_TYPE: "unheated",
        },
        version=1,
        minor_version=2,
    )
    entry.add_to_hass(hass)
    await _setup_with_history(hass, _history(outdoor=4.0), entry)
    assert not _issues(hass, "heat_signal_never_on")


async def test_heat_signal_issue_goes_when_the_heating_starts(hass: HomeAssistant) -> None:
    set_inputs(hass, full=True)
    entry = await _setup_with_history(hass, _history(outdoor=4.0), make_entry(hass, full=True))
    assert _issues(hass, "heat_signal_never_on")
    coordinator = entry.runtime_data
    now = dt_util.utcnow()
    for i in range(12):
        coordinator.model.add_sample(Sample(now + timedelta(minutes=5 * i), 18.5, 4.0, 1.0))
    coordinator._heat_check_hour = None  # force the hourly check now
    await _refresh(hass, entry)
    assert not _issues(hass, "heat_signal_never_on")


async def test_removing_the_zone_deletes_the_heat_signal_issue(hass: HomeAssistant) -> None:
    set_inputs(hass, full=True)
    entry = await _setup_with_history(hass, _history(outdoor=4.0), make_entry(hass, full=True))
    assert _issues(hass, "heat_signal_never_on")
    assert await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert not _issues(hass, "heat_signal_never_on")


# ----- fix round 1 ------------------------------------------------------------------------


async def test_heat_signal_check_skipped_while_the_climate_is_off(hass: HomeAssistant) -> None:
    """A deliberate shutdown (holiday, heating switched off) is not a broken signal: no
    issue while the climate's HVAC mode is off; checked again once it is back on."""
    set_inputs(hass, full=True)
    hass.states.async_set(CLIMATE, "off", climate_attrs())
    entry = await _setup_with_history(hass, _history(outdoor=4.0), make_entry(hass, full=True))
    assert not _issues(hass, "heat_signal_never_on")
    status = hass.states.get(f"sensor.{SLUG}_model_status")
    assert status is not None and status.attributes["heat_signal_never_on"] is False
    hass.states.async_set(CLIMATE, "heat", climate_attrs())
    await hass.async_block_till_done(wait_background_tasks=True)
    await _refresh(hass, entry)
    assert _issues(hass, "heat_signal_never_on")
    hass.states.async_set(CLIMATE, "off", climate_attrs())
    await hass.async_block_till_done(wait_background_tasks=True)
    await _refresh(hass, entry)
    assert not _issues(hass, "heat_signal_never_on")  # switched off again: deleted


async def test_heat_signal_check_skipped_for_an_inferred_effort(hass: HomeAssistant) -> None:
    """ClimateFallback (no hvac_action): the effort is inferred from target vs room, so a
    silent signal proves nothing."""
    set_inputs(hass, full=True)
    hass.states.async_set(CLIMATE, "heat", climate_attrs(action=MISSING))
    entry = make_entry(hass, full=True)
    data = {k: v for k, v in entry.data.items() if k != CONF_EFFORT_SENSOR}
    hass.config_entries.async_update_entry(entry, data=data)
    entry = await _setup_with_history(hass, _history(outdoor=4.0), entry)
    assert entry.runtime_data.adapters.adapter.name == "climate_fallback"
    assert not _issues(hass, "heat_signal_never_on")


async def test_input_state_added_again_clears_the_issue_at_once(
    hass: HomeAssistant, fake_model: None
) -> None:
    """An input integration reloading removes and re-adds its states: the re-added state
    clears the issue at once, without waiting for the next poll."""
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    _remove(hass, OUTDOOR)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert _issues(hass, "input_missing")
    hass.states.async_set(OUTDOOR, "4.0", {"unit_of_measurement": C})
    await hass.async_block_till_done(wait_background_tasks=True)
    assert not _issues(hass, "input_missing")
    assert entry.runtime_data.missing_inputs == ()
