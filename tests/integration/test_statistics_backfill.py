"""Back-fill of the hourly archive from the recorder's long-term statistics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant

from custom_components.room_thermal_model.history import async_load_statistics_rows
from custom_components.room_thermal_model.inputs import ZoneInputs
from custom_components.room_thermal_model.rtm_core.types import F_BACKFILL

from .conftest import CLIMATE, EFFORT, OUTDOOR, ROOM

T0 = datetime(2025, 1, 1, tzinfo=UTC)
T0_S = int(T0.timestamp())
HOURS = 48
NEIGHBOR_A = "sensor.hall_temperature"
NEIGHBOR_B = "sensor.kitchen_temperature"


class FakeRecorder:
    """Stands in for the recorder instance: runs the job inline."""

    async def async_add_executor_job(self, func: Any, *args: Any) -> Any:
        return func(*args)


def series(fn, hours: int = HOURS, key: str = "mean") -> list[dict[str, Any]]:
    return [{"start": float(T0_S + 3600 * h), key: fn(h)} for h in range(hours)]


def make_stats(**extra: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    stats = {
        ROOM: series(lambda h: 18.0 + 0.1 * h),
        OUTDOOR: series(lambda h: 5.0 - 0.05 * h),
    }
    stats.update(extra)
    return stats


@pytest.fixture
def recorder(hass: HomeAssistant):
    """Recorder 'loaded' with mocked statistics; ``calls`` records the queries."""
    hass.config.components.add("recorder")
    box: dict[str, Any] = {"stats": make_stats(), "calls": []}

    def fake_stats(_hass, start, end, ids, period, units, types):
        box["calls"].append((start, end, set(ids), period, units, set(types)))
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


def inputs(**kwargs: Any) -> ZoneInputs:
    return ZoneInputs(climate=CLIMATE, room_sensor=ROOM, outdoor_sensor=OUTDOOR, **kwargs)


async def load(hass: HomeAssistant, zone: ZoneInputs):
    return await async_load_statistics_rows(hass, zone, T0, T0 + timedelta(hours=HOURS))


async def test_percent_effort_gives_47_rows(hass: HomeAssistant, recorder) -> None:
    recorder["stats"][EFFORT] = series(lambda h: float(h * 2 % 101))
    hass.states.async_set(EFFORT, "40", {"unit_of_measurement": "%"})
    rows = await load(hass, inputs(effort_sensor=EFFORT))
    assert len(rows) == HOURS - 1
    assert [r.ts for r in rows] == [T0_S + 3600 * h for h in range(1, HOURS)]
    assert all(r.u_mean is not None and 0.0 <= r.u_mean <= 1.0 for r in rows)
    assert all(r.q_mean == r.u_mean for r in rows)
    r = rows[4]  # hour 5
    assert r.u_mean == pytest.approx(0.10)
    assert r.t_mean == pytest.approx(18.5)
    assert r.t_start == pytest.approx(18.45) and r.t_end == pytest.approx(18.55)
    assert r.out_sensor == pytest.approx(5.0 - 0.25)
    assert r.out_weather is None and r.sun is None and r.setpoint is None
    assert r.valid_min == 60 and r.flags == F_BACKFILL and r.nb_mean is None
    # last hour: no following hour, t_end falls back to its own mean
    assert rows[-1].t_end == pytest.approx(rows[-1].t_mean)
    start, end, ids, period, units, types = recorder["calls"][0]
    assert (start, end, period) == (T0, T0 + timedelta(hours=HOURS), "hour")
    assert ids == {ROOM, OUTDOOR, EFFORT} and units == {"temperature": "°C"}
    assert types == {"mean", "state", "sum"}


async def test_without_effort_statistics_u_is_none(hass: HomeAssistant, recorder) -> None:
    rows = await load(hass, inputs(effort_sensor=EFFORT))
    assert len(rows) == HOURS - 1
    assert all(r.u_mean is None and r.q_mean is None for r in rows)
    rows = await load(hass, inputs())
    assert len(rows) == HOURS - 1 and all(r.u_mean is None for r in rows)


async def test_power_effort_is_normalised_by_its_p95(hass: HomeAssistant, recorder) -> None:
    power = "sensor.burner_power"
    recorder["stats"][power] = series(lambda h: 100.0 * (h % 10))
    hass.states.async_set(power, "0", {"unit_of_measurement": "W"})
    rows = await load(hass, inputs(heat_source=power))
    us = [r.u_mean for r in rows]
    assert all(u is not None and 0.0 <= u <= 1.0 for u in us)
    assert max(us) == 1.0  # values above the p95 are clamped


async def test_energy_sum_uses_hourly_delta(hass: HomeAssistant, recorder) -> None:
    energy = "sensor.heat_energy"
    cumulative = [0.0]
    for h in range(1, HOURS):
        cumulative.append(cumulative[-1] + (1.0 if h % 2 else 0.0))
    recorder["stats"][energy] = [
        {"start": float(T0_S + 3600 * h), "sum": cumulative[h]} for h in range(HOURS)
    ]
    hass.states.async_set(energy, "0", {"unit_of_measurement": "kWh"})
    rows = await load(hass, inputs(heat_source=energy))
    by_ts = {r.ts: r.u_mean for r in rows}
    assert by_ts[T0_S + 3600] == pytest.approx(1.0)
    assert by_ts[T0_S + 2 * 3600] == pytest.approx(0.0)


async def test_neighbours_average_over_available_sensors(hass: HomeAssistant, recorder) -> None:
    recorder["stats"][NEIGHBOR_A] = series(lambda h: 16.0)
    recorder["stats"][NEIGHBOR_B] = series(lambda h: 20.0)[:10]  # only the first 10 hours
    rows = await load(hass, inputs(neighbor_sensors=(NEIGHBOR_A, NEIGHBOR_B)))
    assert rows[0].nb_mean == pytest.approx(18.0)
    # no offsets given: zeros, so with only A reporting the mean follows A
    assert rows[-1].nb_mean == pytest.approx(16.0)
    rows = await async_load_statistics_rows(
        hass,
        inputs(neighbor_sensors=(NEIGHBOR_A, NEIGHBOR_B)),
        T0,
        T0 + timedelta(hours=HOURS),
        neighbor_offsets={NEIGHBOR_A: -2.0, NEIGHBOR_B: 2.0},
    )
    assert rows[0].nb_mean == pytest.approx(18.0) and rows[-1].nb_mean == pytest.approx(18.0)


async def test_gap_drops_the_hour_after_it(hass: HomeAssistant, recorder) -> None:
    recorder["stats"][ROOM] = [r for r in recorder["stats"][ROOM] if r["start"] != T0_S + 3600 * 5]
    rows = await load(hass, inputs())
    ts = {r.ts for r in rows}
    assert T0_S + 3600 * 5 not in ts and T0_S + 3600 * 6 not in ts
    assert T0_S + 3600 * 4 in ts
    before_gap = next(r for r in rows if r.ts == T0_S + 3600 * 4)
    assert before_gap.t_end == pytest.approx(before_gap.t_mean)


async def test_unavailable_sources_give_nothing(hass: HomeAssistant, recorder) -> None:
    assert await load(hass, ZoneInputs(climate=CLIMATE)) == []  # no indoor sensor
    recorder["stats"] = {}
    assert await load(hass, inputs()) == []  # no statistics


async def test_recorder_not_loaded(hass: HomeAssistant) -> None:
    assert "recorder" not in hass.config.components
    assert await load(hass, inputs()) == []


# -- Task 4.3 ----------------------------------------------------------------------------


async def test_an_hour_without_a_known_end_counts_half(hass: HomeAssistant, recorder) -> None:
    """Ledger (Phase 1 → 4.3, valid_min of back-fill rows): an hour whose end is a
    guess (no following hour: ``t_end`` = its own mean) weighs half in the fit."""
    recorder["stats"][ROOM] = [r for r in recorder["stats"][ROOM] if r["start"] != T0_S + 3600 * 5]
    rows = await load(hass, inputs())
    by_ts = {r.ts: r for r in rows}
    assert by_ts[T0_S + 3600 * 4].valid_min == 30  # before the gap
    assert rows[-1].valid_min == 30  # last hour of the window
    assert by_ts[T0_S + 3600 * 3].valid_min == 60


async def test_the_power_scale_comes_from_the_scale_window(hass: HomeAssistant, recorder) -> None:
    """Ledger (Phase 1 → 4.3, p95 scale per chunk): a re-import of the last days
    normalises a power sensor by the p95 of the whole archive window, not of the
    chunk, so re-imported hours keep the scale of the others."""
    power = "sensor.burner_power"
    recorder["stats"][power] = series(lambda h: 1000.0 if h < 24 else 100.0)
    hass.states.async_set(power, "0", {"unit_of_measurement": "W"})
    zone = inputs(heat_source=power)
    start, end = T0 + timedelta(hours=24), T0 + timedelta(hours=HOURS)
    chunk = await async_load_statistics_rows(hass, zone, start, end)
    assert all(r.u_mean == pytest.approx(1.0) for r in chunk)
    scaled = await async_load_statistics_rows(hass, zone, start, end, scale_start=T0)
    assert [r.ts for r in scaled] == [r.ts for r in chunk]
    assert all(r.u_mean == pytest.approx(0.1) for r in scaled)
    assert recorder["calls"][-1][:3] == (T0, end, {power})  # one more query, effort only
    # a percent sensor needs no scale: no extra query
    n = len(recorder["calls"])
    recorder["stats"][EFFORT] = series(lambda h: 50.0)
    hass.states.async_set(EFFORT, "50", {"unit_of_measurement": "%"})
    await async_load_statistics_rows(hass, inputs(effort_sensor=EFFORT), start, end, T0)
    assert len(recorder["calls"]) == n + 1


async def test_the_rows_are_built_off_the_event_loop(hass: HomeAssistant, recorder) -> None:
    """Review fix round 1 (I1): 730 days of rows took ~125 ms on the loop; the row
    building (hour values, effort scale, HourRow loop) runs in the executor."""
    import threading

    from custom_components.room_thermal_model import history

    power = "sensor.burner_power"
    recorder["stats"][power] = series(lambda h: 100.0 * (h % 10))
    hass.states.async_set(power, "0", {"unit_of_measurement": "W"})
    threads: list[str] = []

    def spy(real):
        def wrapper(*args, **kwargs):
            threads.append(threading.current_thread().name)
            return real(*args, **kwargs)

        return wrapper

    with (
        patch.object(history, "_hour_values", spy(history._hour_values)),
        patch.object(history, "_raw_effort", spy(history._raw_effort)),
        patch.object(history, "_effort_by_hour", spy(history._effort_by_hour)),
    ):
        rows = await async_load_statistics_rows(
            hass,
            inputs(heat_source=power),
            T0 + timedelta(hours=24),
            T0 + timedelta(hours=HOURS),
            T0,
        )
    assert rows
    assert threads
    assert threading.main_thread().name not in threads
