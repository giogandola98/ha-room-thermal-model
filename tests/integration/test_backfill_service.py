"""Statistics back-fill on first setup, after the v0.5 upgrade and as a service (Task 4.3).

The recorder is mocked: ``statistics_during_period`` serves 60 days of hourly means for
the indoor, outdoor and effort sensors of the zone, filtered by the asked period.
"""

from __future__ import annotations

import copy
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import voluptuous as vol
from freezegun.api import FrozenDateTimeFactory
from homeassistant.const import EVENT_HOMEASSISTANT_FINAL_WRITE
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
)

from custom_components.room_thermal_model.const import (
    CONF_CLIMATE,
    CONF_OUTDOOR_SENSOR,
    CONF_ROOM_SENSOR,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_ZONE_NAME,
    DOMAIN,
)
from custom_components.room_thermal_model.rtm_core.archive import HourlyArchive
from custom_components.room_thermal_model.rtm_core.model import ZoneModel
from custom_components.room_thermal_model.rtm_core.types import F_BACKFILL, F_LEGACY
from custom_components.room_thermal_model.storage import decode_archive_doc

from .conftest import EFFORT, OUTDOOR, ROOM, ZONE, make_entry, set_inputs, setup_entry

NOW = datetime(2025, 3, 1, 12, 5, tzinfo=UTC)
END_S = int(datetime(2025, 3, 1, 12, tzinfo=UTC).timestamp())  # the current hour
DAYS = 60
NEW_OUTDOOR = "sensor.garden_temperature"


class FakeRecorder:
    """Stands in for the recorder instance: runs the job inline."""

    async def async_add_executor_job(self, func: Any, *args: Any) -> Any:
        return func(*args)


def hourly(end_s: int, days: int, fn) -> list[dict[str, Any]]:
    """Hourly statistics rows for the ``days`` before ``end_s`` (``fn(hour start)``)."""
    first = end_s - days * 86400
    return [{"start": float(ts), "mean": fn(ts)} for ts in range(first, end_s, 3600)]


def indoor(ts: int) -> float:
    return 19.0 + math.sin(ts / 3600.0 * 2 * math.pi / 24.0)


def outdoor(ts: int) -> float:
    return 5.0 + 3.0 * math.sin(ts / 3600.0 * 2 * math.pi / 24.0 - 1.0)


def effort(ts: int) -> float:
    return 100.0 if (ts // 3600) % 24 in (6, 7, 8, 18, 19) else 0.0


@pytest.fixture
def recorder(hass: HomeAssistant):
    """Recorder 'loaded' with 60 days of statistics; ``calls`` records the queries."""
    hass.config.components.add("recorder")
    box: dict[str, Any] = {
        "stats": {
            ROOM: hourly(END_S, DAYS, indoor),
            OUTDOOR: hourly(END_S, DAYS, outdoor),
            EFFORT: hourly(END_S, DAYS, effort),
        },
        "calls": [],
    }

    def fake_stats(_hass, start, end, ids, period, units, types):
        box["calls"].append((start, end, set(ids)))
        lo, hi = start.timestamp(), end.timestamp()
        return {
            k: [r for r in v if lo <= r["start"] < hi] for k, v in box["stats"].items() if k in ids
        }

    with (
        patch("homeassistant.components.recorder.get_instance", return_value=FakeRecorder()),
        patch(
            "homeassistant.components.recorder.statistics.statistics_during_period",
            side_effect=fake_stats,
        ),
    ):
        yield box


def stored_archive(hass_storage: dict[str, Any], entry_id: str) -> HourlyArchive:
    """The archive as written to the archive store (what survives a crash)."""
    doc = decode_archive_doc(hass_storage[f"{DOMAIN}.{entry_id}.archive"]["data"])
    return HourlyArchive.from_dict(doc["archive"])


def archive_of(entry: MockConfigEntry) -> HourlyArchive:
    model = entry.runtime_data.model
    assert isinstance(model, ZoneModel)
    return model.archive


async def test_first_setup_back_fills_the_archive(
    hass: HomeAssistant, recorder: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    rows = archive_of(entry).rows()
    assert len(rows) >= 55 * 24
    assert len({r.ts for r in rows}) == len(rows)
    assert all(r.flags & F_BACKFILL for r in rows)
    assert all(r.u_mean is not None and r.out_sensor is not None for r in rows)
    # one query over the whole archive window (spec §3.2: 730 days), up to this hour
    start, end, ids = recorder["calls"][0]
    assert end == datetime.fromtimestamp(END_S, UTC)
    assert start == end - timedelta(days=730)
    assert ids == {ROOM, OUTDOOR, EFFORT}
    assert entry.runtime_data.backfill_end_ts is None


async def test_the_service_re_imports_without_duplicating(
    hass: HomeAssistant, recorder: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    before = {r.ts: r for r in archive_of(entry).rows()}
    recorder["stats"][ROOM] = hourly(END_S, DAYS, lambda ts: indoor(ts) + 0.5)
    n_calls = len(recorder["calls"])
    response = await hass.services.async_call(
        DOMAIN, "backfill_statistics", {"days": 10}, blocking=True, return_response=True
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    after = {r.ts: r for r in archive_of(entry).rows()}
    assert set(after) == set(before)  # nothing duplicated, nothing lost
    assert response == {ZONE: {"rows": 10 * 24 - 1, "new": 0}}
    start, end, _ = recorder["calls"][n_calls]
    assert end == datetime.fromtimestamp(END_S, UTC) and start == end - timedelta(days=10)
    cut = END_S - 10 * 86400 + 3600  # the first hour of the window has no start: kept
    assert all(
        after[ts].t_mean == pytest.approx(before[ts].t_mean + 0.5) for ts in after if ts >= cut
    )
    assert all(after[ts] == before[ts] for ts in after if ts < cut)


async def test_service_targets_and_validates_days(
    hass: HomeAssistant, recorder: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    response = await hass.services.async_call(
        DOMAIN,
        "backfill_statistics",
        {"config_entry_id": entry.entry_id},
        blocking=True,
        return_response=True,
    )
    assert response == {ZONE: {"rows": DAYS * 24 - 1, "new": 0}}
    with pytest.raises(vol.Invalid):
        await hass.services.async_call(DOMAIN, "backfill_statistics", {"days": 0}, blocking=True)


async def test_reconfigure_with_a_new_outdoor_sensor_keeps_the_archive(
    hass: HomeAssistant, recorder: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Spec Task 4.3: a reconfigure keeps every archive row (no re-import) and only
    refits the parameters."""
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    hass.states.async_set(NEW_OUTDOOR, "4.0", {"unit_of_measurement": "°C"})
    entry = await setup_entry(hass, make_entry(hass, full=True))
    count = len(archive_of(entry))
    assert count >= 55 * 24
    n_calls = len(recorder["calls"])

    async def reload(data: dict[str, Any]) -> int:
        """Reload with ``data``; the number of ``reset_parameters`` calls it made."""
        with patch.object(
            ZoneModel, "reset_parameters", autospec=True, side_effect=ZoneModel.reset_parameters
        ) as reset:
            hass.config_entries.async_update_entry(entry, data=data)
            assert await hass.config_entries.async_reload(entry.entry_id)
            await hass.async_block_till_done(wait_background_tasks=True)
        return reset.call_count

    baseline = await reload(dict(entry.data))  # same inputs: model construction only
    changed = await reload({**entry.data, CONF_OUTDOOR_SENSOR: NEW_OUTDOOR})
    assert len(archive_of(entry)) == count
    assert changed == baseline + 1  # the parameters learnt with the old sensor go
    assert recorder["calls"][n_calls:] == []  # no re-import
    assert entry.runtime_data.bootstrapped
    # the service then rebuilds the outdoor column of the archive from the new sensor
    recorder["stats"][NEW_OUTDOOR] = hourly(END_S, DAYS, lambda ts: -2.0)
    await hass.services.async_call(DOMAIN, "backfill_statistics", {}, blocking=True)
    rows = archive_of(entry).rows()
    assert len(rows) == count
    assert all(r.out_sensor == pytest.approx(-2.0) for r in rows)


# -- after the v0.5 upgrade ---------------------------------------------------------

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
FIX_CLIMATE = "climate.synthetic_zone"
FIX_OUTDOOR = "sensor.synthetic_outdoor"
FIX_ROOM = "sensor.synthetic_room"
FIX_NOW = datetime(2025, 1, 22, 0, 5, tzinfo=UTC)  # 5 minutes after the grid end
FIX_END_S = int(datetime(2025, 1, 22, 0, tzinfo=UTC).timestamp())


async def test_the_upgrade_back_fills_before_the_grid_and_refills_outdoor(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    """Spec §3.8 steps 2 and 5: the hours before the v0.5 grid come from the statistics;
    migrated hours whose outdoor value v0.5 deleted get it back; it runs once."""
    freezer.move_to(FIX_NOW)
    original = json.loads((FIXTURES / "store_v1_3_state_4.json").read_text(encoding="utf-8"))
    doc = copy.deepcopy(original)
    grid = doc["data"]["model"]["grid"]
    grid_start = int(grid["start_ts"])
    n_rows = len(grid["outdoor_c100"])
    for k in range(0, n_rows, 288):  # v0.5's night-only rebuild: some daytime holes
        for j in range(k + 120, min(k + 180, n_rows)):
            grid["outdoor_c100"][j] = None
    key = doc["key"]
    hass_storage[key] = doc
    recorder["stats"] = {
        FIX_ROOM: hourly(FIX_END_S, DAYS, indoor),
        FIX_OUTDOOR: hourly(FIX_END_S, DAYS, outdoor),
    }
    hass.states.async_set(FIX_CLIMATE, "heat", {"current_temperature": 19.0, "temperature": 21})
    hass.states.async_set(FIX_OUTDOOR, "5.0", {"unit_of_measurement": "°C"})
    hass.states.async_set(FIX_ROOM, "19.0", {"unit_of_measurement": "°C"})
    entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id=key.removeprefix(f"{DOMAIN}."),
        title=ZONE,
        unique_id=FIX_CLIMATE,
        data={
            CONF_ZONE_NAME: ZONE,
            CONF_CLIMATE: FIX_CLIMATE,
            CONF_OUTDOOR_SENSOR: FIX_OUTDOOR,
            CONF_ROOM_SENSOR: FIX_ROOM,
        },
        options={CONF_TARGET_MODE: "fixed", CONF_TARGET_TEMPERATURE: 20.5},
    )
    entry.add_to_hass(hass)
    await setup_entry(hass, entry)
    # on disk right after the back-fill (review I2): refilled legacy rows, marker cleared
    on_disk = stored_archive(hass_storage, entry.entry_id).rows()
    assert all(r.out_sensor is not None for r in on_disk if r.flags & F_LEGACY)
    assert any(r.flags & F_BACKFILL for r in on_disk)
    assert hass_storage[key]["data"]["backfill_end_ts"] is None
    rows = archive_of(entry).rows()
    legacy = [r for r in rows if r.flags & F_LEGACY]
    assert legacy and all(r.out_sensor is not None for r in legacy)
    early = [r for r in rows if r.ts < grid_start]
    assert len(early) >= (DAYS - 31) * 24 and all(r.flags & F_BACKFILL for r in early)
    assert len({r.ts for r in rows}) == len(rows)
    assert entry.runtime_data.backfill_end_ts is None
    n_calls = len(recorder["calls"])
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass_storage[key]["data"]["backfill_end_ts"] is None
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert recorder["calls"][n_calls:] == []  # done once
    assert len(archive_of(entry)) == len(rows)


# -- a failed statistics read (coordinator ruling on concern 3) ------------------------


async def test_a_failed_statistics_read_stays_pending_and_is_retried(
    hass: HomeAssistant,
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A read that raises imports nothing and is not "done": the back-fill stays
    pending (one warning) and the next setup runs it."""
    from sqlalchemy.exc import SQLAlchemyError

    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    with patch(
        "homeassistant.components.recorder.statistics.statistics_during_period",
        side_effect=SQLAlchemyError("database is locked"),
    ):
        await setup_entry(hass, entry)
    coordinator = entry.runtime_data
    assert len(archive_of(entry)) == 0
    assert coordinator.backfill_end_ts is not None  # still pending
    warnings = [
        r for r in caplog.records if r.levelname == "WARNING" and "statistics" in r.getMessage()
    ]
    assert len(warnings) == 1
    response = await hass.services.async_call(
        DOMAIN, "backfill_statistics", {}, blocking=True, return_response=True
    )
    assert response == {ZONE: {"rows": DAYS * 24 - 1, "new": DAYS * 24 - 1}}
    assert coordinator.backfill_end_ts is None


async def test_the_next_setup_runs_a_pending_back_fill(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    with patch(
        "homeassistant.components.recorder.statistics.statistics_during_period",
        side_effect=SQLAlchemyError("database is locked"),
    ):
        await setup_entry(hass, entry)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass_storage[f"{DOMAIN}.{entry.entry_id}"]["data"]["backfill_end_ts"] is not None
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert len(archive_of(entry)) >= 55 * 24
    assert entry.runtime_data.backfill_end_ts is None


async def test_a_failed_scale_read_imports_nothing(
    hass: HomeAssistant, recorder: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """A partial read: the hours query works, the power-scale query fails. Nothing is
    imported with a wrong scale, and the result says so."""
    from sqlalchemy.exc import SQLAlchemyError

    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    hass.states.async_set(EFFORT, "40", {"unit_of_measurement": "W"})
    recorder["stats"][EFFORT] = hourly(END_S, DAYS, lambda ts: 100.0 * (ts // 3600 % 5))
    entry = await setup_entry(hass, make_entry(hass, full=True))
    before = archive_of(entry).rows()
    real = recorder["stats"]

    def flaky(_hass, start, end, ids, period, units, types):
        if set(ids) == {EFFORT}:
            raise SQLAlchemyError("database is locked")
        lo, hi = start.timestamp(), end.timestamp()
        return {k: [r for r in v if lo <= r["start"] < hi] for k, v in real.items() if k in ids}

    with patch(
        "homeassistant.components.recorder.statistics.statistics_during_period",
        side_effect=flaky,
    ):
        response = await hass.services.async_call(
            DOMAIN, "backfill_statistics", {"days": 10}, blocking=True, return_response=True
        )
    assert response == {ZONE: {"rows": 0, "new": 0, "failed": True}}
    assert archive_of(entry).rows() == before


# -- review fix round 1 ------------------------------------------------------------------


@pytest.mark.parametrize("where", ["loader", "import"])
async def test_an_unexpected_error_keeps_the_back_fill_pending(
    hass: HomeAssistant,
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    caplog: pytest.LogCaptureFixture,
    where: str,
) -> None:
    """M1: any other error in the back-fill is logged with its traceback, imports
    nothing, keeps the back-fill pending and does not stop the bootstrap."""
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    target = (
        "custom_components.room_thermal_model.coordinator.async_load_statistics_rows"
        if where == "loader"
        else "custom_components.room_thermal_model.rtm_core.model.ZoneModel.import_backfill"
    )
    with patch(target, side_effect=RuntimeError("boom") if where == "loader" else ValueError):
        await setup_entry(hass, entry)
        coordinator = entry.runtime_data
        assert coordinator.bootstrapped
        assert coordinator.backfill_end_ts is not None
        assert len(archive_of(entry)) == 0
        logged = [r for r in caplog.records if "back-fill" in r.getMessage()]
        assert logged and all(r.exc_info for r in logged if r.levelname != "INFO")
        response = await hass.services.async_call(
            DOMAIN, "backfill_statistics", {}, blocking=True, return_response=True
        )
        assert response == {ZONE: {"rows": 0, "new": 0, "failed": True}}
    response = await hass.services.async_call(
        DOMAIN, "backfill_statistics", {}, blocking=True, return_response=True
    )
    assert response[ZONE]["rows"] == DAYS * 24 - 1
    assert coordinator.backfill_end_ts is None


async def test_a_re_import_keeps_the_rolled_up_live_hours(
    hass: HomeAssistant,
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    no_history: Any,
) -> None:
    """M3: hours rolled up from the live record are never replaced by statistics."""
    from custom_components.room_thermal_model.rtm_core.base import Sample

    freezer.move_to(NOW)
    t0 = NOW - timedelta(days=2)
    no_history.return_value = [
        Sample(ts=t0 + timedelta(minutes=5 * k), indoor_c=20.0, outdoor_c=5.0, effort=0.0)
        for k in range(2 * 288)
    ]
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    coordinator = entry.runtime_data
    await coordinator._async_hourly_job()
    live = {r.ts: r for r in archive_of(entry).rows() if not r.flags & F_BACKFILL}
    assert len(live) >= 40  # the two days of history, rolled up
    recorder["stats"][ROOM] = hourly(END_S, DAYS, lambda ts: indoor(ts) + 5.0)
    response = await hass.services.async_call(
        DOMAIN, "backfill_statistics", {"days": 10}, blocking=True, return_response=True
    )
    assert response[ZONE]["rows"] == 10 * 24 - 1
    after = {r.ts: r for r in archive_of(entry).rows()}
    assert all(after[ts] == row for ts, row in live.items())
    assert len(after) == len({*after})


# -- Phase 4 review I2: the import is on disk before the marker is cleared ------------


async def test_the_imported_hours_are_saved_before_the_marker_is_cleared(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    """An unclean shutdown right after the first back-fill must not lose it: the
    archive store holds the imported hours as soon as the main store says "done"."""
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    # no delayed write has fired yet (time did not move): this is what a crash leaves
    main = hass_storage[f"{DOMAIN}.{entry.entry_id}"]["data"]
    assert main["backfill_end_ts"] is None
    assert len(stored_archive(hass_storage, entry.entry_id)) >= 55 * 24


async def test_reset_makes_the_back_fill_run_again(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    """Review M3: reset forgets the archive too; the back-fill is pending again and
    runs at the next start."""
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    await hass.services.async_call(DOMAIN, "reset", {}, blocking=True)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert len(archive_of(entry)) == 0
    assert entry.runtime_data.backfill_end_ts is not None
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert len(archive_of(entry)) >= 55 * 24
    assert entry.runtime_data.backfill_end_ts is None


async def test_saves_scheduled_after_the_back_fill_are_not_swallowed(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    """Re-review minor: the direct saves of the back-fill drop Store's pending delayed
    writes, so the "already scheduled" guards are reset: a change scheduled right after
    is written (here at HA's final write)."""
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = await setup_entry(hass, make_entry(hass, full=True))
    coordinator = entry.runtime_data
    now = datetime.now(UTC)
    coordinator._schedule_save(now)  # delayed writes armed just before the back-fill
    coordinator._schedule_archive_save(now)
    coordinator.backfill_end_ts = now.timestamp()  # a pending full back-fill
    result = await coordinator._async_backfill(None)
    assert result["rows"] > 0 and coordinator.backfill_end_ts is None
    archive_key = f"{DOMAIN}.{entry.entry_id}.archive"
    written = hass_storage[archive_key]
    coordinator._store_extra["probe"] = 1  # a change after the back-fill
    coordinator._schedule_save(now)
    coordinator._schedule_archive_save(now)
    # a pending delayed write is flushed on HA's final write (deterministic, unlike the
    # loop timers under freezegun): only a write armed after the back-fill is pending
    hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
    await hass.async_block_till_done(wait_background_tasks=True)
    main = hass_storage[f"{DOMAIN}.{entry.entry_id}"]
    assert main["data"].get("probe") == 1
    assert hass_storage[archive_key] is not written  # the archive was written again


async def test_neighbour_offsets_are_rebuilt_persisted_and_shared_with_the_back_fill(
    hass: HomeAssistant,
    recorder: dict[str, Any],
    freezer: FrozenDateTimeFactory,
    hass_storage: dict[str, Any],
) -> None:
    """Offsets come from the statistics (not from uptime), survive a restart, and the
    back-filled hours use the same partial mean as the live sampling (Task 5.2)."""
    from custom_components.room_thermal_model.const import CONF_NEIGHBOR_SENSORS

    hall, kitchen = "sensor.hall_temperature", "sensor.kitchen_temperature"
    recorder["stats"][hall] = hourly(END_S, DAYS, lambda ts: 16.0)
    # the kitchen reports 20 K, except for the last day (a dead battery)
    recorder["stats"][kitchen] = hourly(END_S - 86400, DAYS - 1, lambda ts: 20.0)
    freezer.move_to(NOW)
    set_inputs(hass, full=True)
    entry = make_entry(hass, full=True)
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_NEIGHBOR_SENSORS: (hall, kitchen)}
    )
    entry = await setup_entry(hass, entry)
    coord = entry.runtime_data
    assert coord.neighbor_offsets == pytest.approx({hall: -2.0, kitchen: 2.0})
    rows = archive_of(entry).rows()
    last_day = [r for r in rows if r.ts >= END_S - 86400 and r.nb_mean is not None]
    assert last_day and all(r.nb_mean == pytest.approx(18.0) for r in last_day)
    # live: the kitchen is dead, the hall alone gives the same 18 °C
    hass.states.async_set(hall, "16.0", {"unit_of_measurement": "°C"})
    hass.states.async_set(kitchen, "unavailable", {})
    assert coord.current_sample(NOW).neighbor_c == pytest.approx(18.0)
    # the stored offsets are read back on the next setup, before any statistics read
    assert coord._store_data()["neighbor_offsets"] == pytest.approx({hall: -2.0, kitchen: 2.0})
    coord._restore_neighbor_offsets({hall: -1.5, kitchen: 1.5, "sensor.gone": 9.0})
    assert coord.neighbor_offsets == {hall: -1.5, kitchen: 1.5}
