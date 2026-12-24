"""Store v2 + archive store, the v1 backup and the downgrade guard (Task 4.2).

Every v0.5 store fixture (``tests/fixtures``, synthetic) is set up as a real zone:
entities as in v0.5, a numeric preheat after the first refresh, the untouched v1
document kept as ``<key>.v1_backup``, the latch kept. A store from a newer release fails
the setup with a repair issue and is never overwritten (Review Focus 5); HA's stop
writes both stores; a restart in the middle of an hour never duplicates an archive hour
(Review Focus 3).
"""

from __future__ import annotations

import asyncio
import copy
import json
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import EVENT_HOMEASSISTANT_FINAL_WRITE, EVENT_HOMEASSISTANT_STOP
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.room_thermal_model.const import (
    CONF_ARRIVAL_SENSOR,
    CONF_CLIMATE,
    CONF_OUTDOOR_SENSOR,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_ZONE_NAME,
    DOMAIN,
)
from custom_components.room_thermal_model.rtm_core.archive import HourlyArchive
from custom_components.room_thermal_model.storage import decode_archive_doc

from .conftest import ARRIVAL, SLUG, ZONE, climate_attrs

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
COMBOS = [(minor, state) for minor in (1, 2, 3) for state in (1, 2, 3, 4)]
CLIMATE = "climate.synthetic_zone"  # the fixtures' placeholder inputs
OUTDOOR = "sensor.synthetic_outdoor"
NOW = datetime(2025, 1, 22, 0, 5, tzinfo=UTC)  # 5 minutes after the fixtures' grid end
ARRIVAL_AT = datetime(2025, 1, 22, 0, 45, tzinfo=UTC)  # the 1.3 fixtures' latch
PREHEAT = f"sensor.{SLUG}_preheat_minutes"
NOW_SENSOR = f"binary_sensor.{SLUG}_preheat_now"

# The entities v0.5.0 created for a zone with an arrival sensor (keys of its sensor.py
# and binary_sensor.py): entity_id f"{platform}.{zone_slug}_{key}", unique_id
# f"{entry_id}_{key}".
V05_ENTITIES = {
    "sensor": (
        "preheat_minutes",
        "preheat_start",
        "arrival_temperature",
        "max_reachable_temperature",
        "model_maturity",
        "hold_cost",
        "time_constant",
        "heating_rate",
        "dead_time",
    ),
    "binary_sensor": ("preheat_now",),
}


@cache
def _fixture_text(minor: int, state: int) -> str:
    return (FIXTURES / f"store_v1_{minor}_state_{state}.json").read_text(encoding="utf-8")


def fixture(minor: int, state: int) -> dict[str, Any]:
    return json.loads(_fixture_text(minor, state))


def set_states(hass: HomeAssistant, current: float = 19.0) -> None:
    hass.states.async_set(CLIMATE, "heat", climate_attrs(current=current, target=21.0))
    hass.states.async_set(
        OUTDOOR, "5.0", {"unit_of_measurement": "°C", "device_class": "temperature"}
    )
    hass.states.async_set(ARRIVAL, ARRIVAL_AT.isoformat(), {"device_class": "timestamp"})


def fixture_entry(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    minor: int = 3,
    state: int = 1,
    doc: dict[str, Any] | None = None,
) -> MockConfigEntry:
    """A zone over the fixture's store (entry id = the fixture key's suffix)."""
    original = fixture(minor, state)
    key = original["key"]
    entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id=key.removeprefix(f"{DOMAIN}."),
        title=ZONE,
        unique_id=CLIMATE,
        data={
            CONF_ZONE_NAME: ZONE,
            CONF_CLIMATE: CLIMATE,
            CONF_OUTDOOR_SENSOR: OUTDOOR,
            CONF_ARRIVAL_SENSOR: ARRIVAL,
        },
        options={CONF_TARGET_MODE: "fixed", CONF_TARGET_TEMPERATURE: 20.5},
    )
    entry.add_to_hass(hass)
    hass_storage[key] = doc if doc is not None else original
    return entry


async def _setup(hass: HomeAssistant, entry: MockConfigEntry) -> bool:
    ok = await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    return ok


async def _unload(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)


def _keys(entry: MockConfigEntry) -> tuple[str, str, str]:
    main = f"{DOMAIN}.{entry.entry_id}"
    return main, f"{main}.archive", f"{main}.v1_backup"


def _archive_ts(hass_storage: dict[str, Any], key: str) -> list[int]:
    doc = hass_storage[key]
    assert doc["version"] == 1 and doc["data"]["schema"] == 1
    data = decode_archive_doc(doc["data"])
    return [r.ts for r in HourlyArchive.from_dict(data["archive"]).rows()]


# -- every v0.5 fixture -----------------------------------------------------------


@pytest.mark.parametrize(("minor", "state"), COMBOS)
async def test_a_v05_store_upgrades_in_place(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    minor: int,
    state: int,
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, minor, state)
    main_key, archive_key, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    assert entry.state is ConfigEntryState.LOADED
    # entity ids and unique ids are v0.5's
    registry = er.async_get(hass)
    own = er.async_entries_for_config_entry(registry, entry.entry_id)
    expected = {f"{p}.{SLUG}_{k}" for p, keys in V05_ENTITIES.items() for k in keys}
    # every v0.5 entity is kept; v1 only adds the status and two diagnostics (Task 5.4)
    v1_added = {
        f"sensor.{SLUG}_model_status",
        f"sensor.{SLUG}_outdoor_used",
        f"binary_sensor.{SLUG}_window_suspected",
    }
    assert {e.entity_id for e in own} == expected | v1_added
    for e in own:
        key = e.entity_id.split(".", 1)[1].removeprefix(f"{SLUG}_")
        assert e.unique_id == f"{entry.entry_id}_{key}"
    # the mapped v0.5 parameters (then the first refit) predict at once
    preheat = hass.states.get(PREHEAT)
    assert float(preheat.state) > 0, preheat
    # the untouched v1 document is the backup; main v2.1 and the archive store exist
    backup = hass_storage[backup_key]
    assert backup["version"] == 1 and backup["minor_version"] == minor
    assert backup["data"] == fixture(minor, state)["data"]
    assert hass_storage[main_key]["version"] == 2
    assert hass_storage[main_key]["minor_version"] == 1
    assert hass_storage[main_key]["data"]["schema"] == 2
    assert "archive" not in (hass_storage[main_key]["data"]["model"] or {})
    assert len(_archive_ts(hass_storage, archive_key)) >= 24 * 15
    # the latch survives the upgrade
    if minor == 3:
        assert entry.runtime_data.data.latched
        assert hass.states.get(NOW_SENSOR).state == "on"


async def test_the_upgraded_zone_restarts_from_the_v2_stores(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 4)
    main_key, archive_key, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    model = entry.runtime_data.model
    rows, params = len(model.archive), model.zone_params()
    await _unload(hass, entry)
    backup = copy.deepcopy(hass_storage[backup_key])
    assert await _setup(hass, entry)
    restored = entry.runtime_data.model
    assert len(restored.archive) == rows  # the archive store joined back
    # (the stored selection scores are rounded)
    assert restored.zone_params()._replace(selection=()) == params._replace(selection=())
    assert hass_storage[backup_key] == backup  # written once, not again
    assert entry.runtime_data.data.latched


# -- downgrade guard (Review Focus 5) ------------------------------------------------


def _newer_documents(key: str) -> list[tuple[str, dict[str, Any]]]:
    main_v3 = {"version": 3, "minor_version": 1, "key": key, "data": {"schema": 3}}
    model_v6 = {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {"schema": 2, "model": {"version": 6}, "bootstrapped": True},
    }
    model_str = copy.deepcopy(model_v6)
    model_str["data"]["model"]["version"] = "6"
    minor_newer = copy.deepcopy(model_v6)
    minor_newer["minor_version"] = 7
    return [
        ("main", main_v3),
        ("main", model_v6),
        ("main", model_str),
        ("main", minor_newer),
        ("archive", {"version": 2, "minor_version": 1, "key": key, "data": {"schema": 2}}),
    ]


@pytest.mark.parametrize("case", range(5))
async def test_a_newer_store_fails_the_setup_with_a_repair_and_is_untouched(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory, case: int
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, backup_key = _keys(entry)
    which, doc = _newer_documents(main_key)[case]
    if which == "archive":
        doc["key"] = archive_key
        hass_storage[archive_key] = doc
    else:
        hass_storage[main_key] = doc
    before = {k: copy.deepcopy(v) for k, v in hass_storage.items() if k.startswith(DOMAIN)}
    assert not await _setup(hass, entry)
    assert entry.state is ConfigEntryState.SETUP_ERROR
    issue = ir.async_get(hass).async_get_issue(DOMAIN, f"storage_newer_version_{entry.entry_id}")
    assert issue is not None and issue.translation_key == "storage_newer_version"
    assert issue.translation_placeholders["zone"] == ZONE
    # nothing written, not even at HA's final write
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert {k: v for k, v in hass_storage.items() if k.startswith(DOMAIN)} == before
    assert backup_key not in hass_storage


async def test_a_newer_minor_of_store_2_loads(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """A minor bump is compatible by definition: a 2.x document with a known model
    state loads, and the repair issue is removed."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, _, _ = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)
    hass_storage[main_key]["minor_version"] = 5
    hass_storage[main_key]["data"]["future_key"] = {"kept": True}
    issue_id = f"storage_newer_version_{entry.entry_id}"
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.ERROR,
        translation_key="storage_newer_version",
    )
    assert await _setup(hass, entry)
    assert entry.runtime_data.model.zone_params() is not None
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is None


async def test_downgrade_then_upgrade_prefers_the_backup(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    no_history: Any,
) -> None:
    """v0.5 met the v2 main store and wrote an empty 1.3 over it; the next v1 start
    takes the zone's data from the backup, keeps the archive, merges the recorder history
    of the downgrade period once."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)
    hours = _archive_ts(hass_storage, archive_key)
    backup = copy.deepcopy(hass_storage[backup_key])
    data = fixture(3, 1)["data"]
    hass_storage[main_key] = {
        "version": 1,
        "minor_version": 3,
        "key": main_key,
        "data": {**data, "model": None, "latch": None, "last_fit": None},
    }
    no_history.reset_mock()
    freezer.move_to(NOW + timedelta(hours=2))
    assert await _setup(hass, entry)
    model = entry.runtime_data.model
    assert len(model.ring) > 0 and model.zone_params() is not None
    assert float(hass.states.get(PREHEAT).state) > 0
    assert set(hours) <= set(_archive_ts(hass_storage, archive_key))
    assert hass_storage[backup_key] == backup
    assert hass_storage[main_key]["version"] == 2
    no_history.assert_called_once()  # the recorder history is merged once


# -- writes --------------------------------------------------------------------------


async def test_ha_stop_writes_both_stores(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, _ = _keys(entry)
    assert await _setup(hass, entry)
    del hass_storage[main_key]
    del hass_storage[archive_key]
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    await hass.async_block_till_done(wait_background_tasks=True)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass_storage[main_key]["data"]["model"]["version"] == 5
    assert hass_storage[main_key]["data"]["latch"] is not None
    assert len(_archive_ts(hass_storage, archive_key)) == len(entry.runtime_data.model.archive)


async def _advance(hass: HomeAssistant, freezer: FrozenDateTimeFactory, until: datetime) -> None:
    """Move the clock in 5-minute steps (grid samples, polls, the hourly roll-up)."""
    from homeassistant.util import dt as dt_util

    t = dt_util.utcnow()
    while t < until:
        t = min(until, t + timedelta(minutes=5))
        freezer.move_to(t)
        async_fire_time_changed(hass, t)
        await hass.async_block_till_done(wait_background_tasks=True)


async def test_a_restart_in_the_middle_of_an_hour_never_duplicates_an_archive_hour(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Review Focus 3: hours are rolled up hourly once complete; the half hour before a
    restart is archived once, after it completes."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    _, archive_key, _ = _keys(entry)
    assert await _setup(hass, entry)
    await _advance(hass, freezer, datetime(2025, 1, 22, 2, 35, tzinfo=UTC))
    await _unload(hass, entry)  # restart at 02:35
    first = _archive_ts(hass_storage, archive_key)
    h = int(datetime(2025, 1, 22, tzinfo=UTC).timestamp())
    assert {h, h + 3600} <= set(first)  # 00:00 and 01:00 complete, rolled up live
    assert h + 7200 not in first  # 02:00–03:00 is not complete yet
    assert await _setup(hass, entry)
    await _advance(hass, freezer, datetime(2025, 1, 22, 3, 10, tzinfo=UTC))
    await _unload(hass, entry)
    second = _archive_ts(hass_storage, archive_key)
    assert second == sorted(set(second))  # one row per hour, in order
    assert set(second) == set(first) | {h + 7200}


async def test_the_backup_is_deleted_after_720_good_hourly_runs(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Spec §3.8 step 1: the backup goes after 30 days of successful operation, counted
    as 720 successful hourly runs persisted in the main store (fix round 1, M3); calendar
    time alone (HA off for a month) does not count."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, _, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    assert entry.runtime_data.backup_ok_hours == 0
    await _advance(hass, freezer, NOW + timedelta(hours=2))
    assert entry.runtime_data.backup_ok_hours == 2
    await _unload(hass, entry)
    assert hass_storage[main_key]["data"]["backup_ok_hours"] == 2
    # a month later (HA was off): nothing counted, the backup stays
    later = NOW + timedelta(days=31)
    freezer.move_to(later)
    assert await _setup(hass, entry)
    assert backup_key in hass_storage
    await _unload(hass, entry)
    hass_storage[main_key]["data"]["backup_ok_hours"] = 719
    assert await _setup(hass, entry)
    await _advance(hass, freezer, later + timedelta(hours=1))
    assert backup_key not in hass_storage
    await _unload(hass, entry)
    assert hass_storage[main_key]["data"]["backup_ok_hours"] is None


async def test_removing_the_zone_deletes_its_three_stores(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    keys = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)
    assert all(k in hass_storage for k in keys)
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert not any(k in hass_storage for k in keys)


# -- config entry 1.1 → 1.2 ------------------------------------------------------------


async def test_a_v05_config_entry_is_migrated_to_1_2(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    assert (entry.version, entry.minor_version) == (1, 1)
    assert await _setup(hass, entry)
    assert (entry.version, entry.minor_version) == (1, 2)
    assert entry.data["emitter_type"] == "radiator"
    assert entry.options["house_scenario"] == "auto"  # an option since Task 5.3
    assert entry.options[CONF_TARGET_MODE] == "fixed"  # the existing options are kept
    assert "outdoor_mode" not in entry.data  # unchanged (the default: sensor)
    assert entry.data[CONF_CLIMATE] == CLIMATE


async def test_a_newer_config_entry_is_not_migrated(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN, title=ZONE, data={CONF_ZONE_NAME: ZONE}, version=2, minor_version=1
    )
    entry.add_to_hass(hass)
    assert not await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.MIGRATION_ERROR


async def test_an_unreadable_main_model_keeps_the_archive_store(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """The zone starts afresh from an unreadable model state, but the archive store's
    hours are kept (not overwritten by the fresh model's empty archive)."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, _ = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)
    hours = _archive_ts(hass_storage, archive_key)
    hass_storage[main_key]["data"]["model"] = {"version": 0}
    assert await _setup(hass, entry)
    assert len(entry.runtime_data.model.archive) == len(hours)
    await _unload(hass, entry)
    assert _archive_ts(hass_storage, archive_key) == hours


# -- fix round 1 ------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["deleted", "model_none"])
async def test_a_missing_main_store_or_model_keeps_the_archive(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory, how: str
) -> None:
    """Fix round 1 (I1, the reviewer's probe): no main store (no backup either) or a
    main store without a model: the fresh zone keeps the archive store's hours."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)
    hours = _archive_ts(hass_storage, archive_key)
    assert len(hours) > 300
    if how == "deleted":
        del hass_storage[main_key]
        del hass_storage[backup_key]
    else:
        hass_storage[main_key]["data"]["model"] = None
    assert await _setup(hass, entry)
    assert len(entry.runtime_data.model.archive) >= len(hours)
    await _unload(hass, entry)
    assert set(hours) <= set(_archive_ts(hass_storage, archive_key))


async def test_a_missing_main_store_upgrades_from_the_backup(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)
    hours = _archive_ts(hass_storage, archive_key)
    backup = copy.deepcopy(hass_storage[backup_key])
    del hass_storage[main_key]
    assert await _setup(hass, entry)
    model = entry.runtime_data.model
    assert len(model.ring) > 0 and model.zone_params() is not None
    assert float(hass.states.get(PREHEAT).state) > 0
    assert hass_storage[main_key]["version"] == 2
    assert hass_storage[backup_key] == backup
    await _unload(hass, entry)
    assert set(hours) <= set(_archive_ts(hass_storage, archive_key))


async def test_the_archive_save_does_not_keep_slipping(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Fix round 1 (M1): with an hourly snapshot the delayed archive save still lands
    every hour (re-arming it must not push the pending write later and later)."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    _, archive_key, _ = _keys(entry)
    assert await _setup(hass, entry)
    t = NOW
    for _ in range(3):
        del hass_storage[archive_key]
        t += timedelta(minutes=65)
        await _advance(hass, freezer, t)
        assert archive_key in hass_storage, t


async def test_unload_stops_the_hourly_job_and_schedules_no_save(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Fix round 1 (M2): unload cancels and awaits a running hourly job; once unloading,
    nothing schedules another save (no stray write after the final one)."""
    import threading

    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, _ = _keys(entry)
    assert await _setup(hass, entry)
    coordinator = entry.runtime_data
    started, release = threading.Event(), threading.Event()
    real = coordinator.model.roll_up

    def slow() -> int:
        started.set()
        release.wait(10)
        return real()

    coordinator.model.roll_up = slow
    coordinator._async_hourly(NOW)
    hourly = coordinator._hourly_task
    assert hourly is not None
    assert await hass.async_add_executor_job(started.wait, 5)
    unload = hass.async_create_task(hass.config_entries.async_unload(entry.entry_id))
    for _ in range(200):  # until the unload has cancelled the running job
        if hourly.cancelling():
            break
        await asyncio.sleep(0)
    assert hourly.cancelling()
    release.set()  # before waiting: the job ends now, not at the 10 s timeout
    await hass.async_block_till_done()
    assert await unload
    await hass.async_block_till_done(wait_background_tasks=True)
    assert coordinator._hourly_task is None or coordinator._hourly_task.done()
    saved = copy.deepcopy(hass_storage[main_key])
    coordinator._schedule_save(NOW, force=True)
    coordinator._schedule_archive_save(NOW + timedelta(days=1))
    assert coordinator.storage._store._data is None
    assert coordinator.storage._archive._data is None
    hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass_storage[main_key] == saved
    assert archive_key in hass_storage


async def test_a_cancelled_unload_is_not_swallowed(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """4.2 re-review: waiting for the cancelled hourly job must not swallow a cancel of
    the unload itself."""
    import threading

    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    assert await _setup(hass, entry)
    coordinator = entry.runtime_data
    started, release = threading.Event(), threading.Event()
    real = coordinator.model.roll_up

    def slow() -> int:
        started.set()
        release.wait(10)
        return real()

    coordinator.model.roll_up = slow
    coordinator._async_hourly(NOW)
    hourly = coordinator._hourly_task
    assert hourly is not None
    assert await hass.async_add_executor_job(started.wait, 5)
    unload = hass.async_create_task(coordinator.async_unload())
    for _ in range(200):
        if hourly.cancelling():
            break
        await asyncio.sleep(0)
    assert hourly.cancelling()
    unload.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await unload
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hourly.done()


async def test_removing_the_zone_deletes_its_repair_issue(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Fix round 1 (M5)."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    hass_storage[_keys(entry)[0]] = {
        "version": 3,
        "minor_version": 1,
        "key": _keys(entry)[0],
        "data": {},
    }
    assert not await _setup(hass, entry)
    issue_id = f"storage_newer_version_{entry.entry_id}"
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is not None
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is None


async def test_a_real_1_1_store_merges_the_recorder_history_exactly_once(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    no_history: Any,
) -> None:
    """Fix round 1 (M6): store 1.1 has no ``history_merged``: the upgraded zone merges
    the recorder history once, then never again."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 1, 1)
    main_key, _, _ = _keys(entry)
    assert await _setup(hass, entry)
    assert no_history.call_count == 1
    assert entry.runtime_data.bootstrapped
    await _unload(hass, entry)
    assert hass_storage[main_key]["data"]["history_merged"] == 3
    assert await _setup(hass, entry)
    assert no_history.call_count == 1


async def test_the_upgrade_fits_once_after_the_history_merge(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    no_history: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 4 review M6 (Task 8.1): the first refresh of an upgraded zone does not fit
    the stored data while the history merge is pending; the merge fits once its data is
    in (before: two full fits in a row, seconds of model lock on a Pi)."""
    from custom_components.room_thermal_model.rtm_core.model import ZoneModel

    calls: list[float] = []
    real = ZoneModel.fit

    def fit(model: ZoneModel, now: Any, **kwargs: Any) -> Any:
        calls.append(now.timestamp())
        return real(model, now, **kwargs)

    monkeypatch.setattr(ZoneModel, "fit", fit)
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 1, 1)
    assert await _setup(hass, entry)
    assert entry.runtime_data.history_merged == 3
    assert len(calls) == 1, calls
    # afterwards the hourly fits run as before
    freezer.tick(timedelta(hours=1, minutes=1))
    await entry.runtime_data.async_refresh()
    await hass.async_block_till_done(wait_background_tasks=True)
    assert len(calls) == 2


def _fresh_v05_main(doc: dict[str, Any], days: int = 2) -> dict[str, Any]:
    """What v0.5 writes after re-bootstrapping a zone from a short recorder history: the
    fixture's model with only its grid's last ``days`` days."""
    out = copy.deepcopy(doc)
    model = out["data"]["model"]
    grid = model["grid"]
    keep = days * 288
    n = len(grid["indoor_c100"])
    for k, v in list(grid.items()):
        if isinstance(v, list) and k != "excluded_rows":
            grid[k] = v[-keep:]
    grid["excluded_rows"] = [i - (n - keep) for i in grid.get("excluded_rows", []) if i >= n - keep]
    grid["start_ts"] = grid["start_ts"] + (n - keep) * grid["step_minutes"] * 60
    out["data"]["latch"] = None
    return out


async def test_downgrade_then_upgrade_with_a_bootstrapped_fresh_main(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    no_history: Any,
) -> None:
    """Fix round 1 (M6): v0.5 re-bootstrapped the zone (a short grid, fitted) over the v2
    main store; the next v1 start prefers the backup (the longer grid) and keeps the
    archive and the backup."""
    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)
    hours = _archive_ts(hass_storage, archive_key)
    backup = copy.deepcopy(hass_storage[backup_key])
    fresh = _fresh_v05_main(fixture(3, 1))
    fresh["key"] = main_key
    hass_storage[main_key] = fresh
    no_history.reset_mock()
    assert await _setup(hass, entry)
    model = entry.runtime_data.model
    assert len(model.ring) > 2 * 288  # the backup's 14 days, not the 2-day grid
    assert set(hours) <= set(_archive_ts(hass_storage, archive_key))
    assert hass_storage[backup_key] == backup
    no_history.assert_called_once()


async def test_the_readme_restore_procedure_gives_v05_its_data_back(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """M4, README "Downgrade to 0.5": with HA stopped, copy the v1_backup over the main
    file; a v0.5 store (version 1.3) then loads the untouched v0.5 data. Before the
    copy, the same store refuses the version 2 file (v0.5 cannot read it)."""
    from homeassistant.exceptions import HomeAssistantError
    from homeassistant.helpers.storage import Store

    freezer.move_to(NOW)
    set_states(hass)
    original = fixture(3, 1)
    entry = fixture_entry(hass, hass_storage, 3, 1)
    main_key, archive_key, backup_key = _keys(entry)
    assert await _setup(hass, entry)
    await _unload(hass, entry)  # HA stopped: the files are final
    v05 = Store(hass, 1, main_key, minor_version=3)
    with pytest.raises((HomeAssistantError, NotImplementedError)):
        await v05.async_load()  # the v2 main store
    hass_storage[main_key] = copy.deepcopy(hass_storage[backup_key])  # the README copy
    restored = await Store(hass, 1, main_key, minor_version=3).async_load()
    assert restored == original["data"]
    assert archive_key in hass_storage and backup_key in hass_storage  # both stay


# -- Phase 4 whole-branch review fixes ---------------------------------------------------


async def test_the_upgrade_runs_in_the_executor(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Review I1: the v0.5 → v2 migration takes 0.1–0.5 s (more on a Pi): never on the
    event loop."""
    import threading
    from unittest.mock import patch

    from custom_components.room_thermal_model import storage

    freezer.move_to(NOW)
    set_states(hass)
    entry = fixture_entry(hass, hass_storage, 3, 4)
    threads: list[str] = []
    real = storage.upgrade_store_v1

    def spy(*args: Any) -> Any:
        threads.append(threading.current_thread().name)
        return real(*args)

    with patch.object(storage, "upgrade_store_v1", spy):
        assert await _setup(hass, entry)
    assert threads and threading.main_thread().name not in threads
