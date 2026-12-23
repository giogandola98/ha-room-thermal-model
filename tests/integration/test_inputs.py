"""State → sample conversion and recorder history reduction."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from homeassistant.core import State

from custom_components.room_thermal_model.history import reduce_states
from custom_components.room_thermal_model.inputs import (
    GapTracker,
    ZoneInputs,
    build_sample,
    effort_from_climate,
    heat_source_on,
    heating_effort,
    indoor_temperature,
    outdoor_temperature,
)
from custom_components.room_thermal_model.rtm_core import ModelConfig, ZoneModel
from custom_components.room_thermal_model.rtm_core.grid import ts_of

from .conftest import CLIMATE, EFFORT, MISSING, OUTDOOR, ROOM, WEATHER, climate_attrs

C = "°C"
T0 = datetime(2026, 1, 10, 8, 0, tzinfo=UTC)
MIN = ZoneInputs(climate=CLIMATE)
FULL = ZoneInputs(
    climate=CLIMATE, room_sensor=ROOM, effort_sensor=EFFORT, outdoor_sensor=OUTDOOR, weather=WEATHER
)


def _climate(state: str = "heat", **kwargs) -> State:
    return State(CLIMATE, state, climate_attrs(**kwargs))


def _temp(entity_id: str, value: str, unit: str = C, ts: datetime | None = None) -> State:
    return State(entity_id, value, {"unit_of_measurement": unit}, last_updated=ts, last_changed=ts)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("heating", 1.0),
        ("preheating", 1.0),
        ("idle", 0.0),
        ("off", 0.0),
        ("fan", 0.0),
        (None, None),  # reported but unknown: not observed
        ("something_new", None),
    ],
)
def test_effort_from_hvac_action(action, expected) -> None:
    """hvac_action drives the effort when no effort sensor is configured."""
    assert effort_from_climate(_climate(action=action), C) == expected


@pytest.mark.parametrize(
    ("mode", "current", "target", "expected"),
    [
        ("heat", 19.0, 21.0, 1.0),  # target > current + 0.2
        ("heat", 20.9, 21.0, 0.0),  # within the margin
        ("off", 15.0, 21.0, 0.0),  # mode off
        ("heat", None, 21.0, 0.0),  # missing current
    ],
)
def test_effort_fallback_without_hvac_action(mode, current, target, expected) -> None:
    """Climates that never report hvac_action: mode + setpoint fallback."""
    state = _climate(mode, current=current, target=target, action=MISSING)
    assert effort_from_climate(state, C) == expected


def test_effort_sensor_preferred_and_clamped() -> None:
    """Effort sensor in % → 0..1, clamped; invalid → climate derivation."""
    climate = _climate(action="heating")
    inputs = ZoneInputs(climate=CLIMATE, effort_sensor=EFFORT)
    for raw, expected in (("40", 0.4), ("150", 1.0), ("-5", 0.0), ("unavailable", 1.0)):
        states = {CLIMATE: climate, EFFORT: State(EFFORT, raw)}
        assert heating_effort(inputs, states, C) == pytest.approx(expected)


BOILER = "binary_sensor.boiler_heating"
BURNER = "sensor.burner_power"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("on", True), ("off", False), ("35", True), ("0", False), ("unavailable", None), ("x", None)],
)
def test_heat_source_on(raw, expected) -> None:
    """On/off entities and numeric sensors (> 0 = on); unknown → None."""
    assert heat_source_on(State(BOILER, raw)) is expected


def test_heat_source_gates_effort() -> None:
    """Heating counts only while the heat source is on; unknown source → not observed."""
    inputs = ZoneInputs(climate=CLIMATE, heat_source=BOILER)
    heating = _climate(action="heating")
    assert heating_effort(inputs, {CLIMATE: heating, BOILER: State(BOILER, "on")}, C) == 1.0
    assert heating_effort(inputs, {CLIMATE: heating, BOILER: State(BOILER, "off")}, C) == 0.0
    assert heating_effort(inputs, {CLIMATE: heating, BOILER: None}, C) is None
    idle = _climate(action="idle")
    assert heating_effort(inputs, {CLIMATE: idle, BOILER: None}, C) == 0.0
    assert BOILER in inputs.sample_entities  # its history is imported too


def test_heat_source_numeric_with_effort_sensor() -> None:
    """A burner power sensor gates an effort sensor."""
    inputs = ZoneInputs(climate=CLIMATE, effort_sensor=EFFORT, heat_source=BURNER)
    states = {CLIMATE: _climate(), EFFORT: State(EFFORT, "60"), BURNER: State(BURNER, "40")}
    assert heating_effort(inputs, states, C) == pytest.approx(0.6)
    states[BURNER] = State(BURNER, "0")
    assert heating_effort(inputs, states, C) == 0.0


def test_unavailable_climate_gives_no_effort() -> None:
    """Unknown/unavailable climate: no effort, sample excluded."""
    states = {CLIMATE: State(CLIMATE, "unavailable")}
    sample = build_sample(MIN, states, T0, C)
    assert sample.effort is None
    assert sample.indoor_c is None
    assert sample.excluded


def test_cooling_is_excluded() -> None:
    """Active cooling is not described by the heating model."""
    sample = build_sample(MIN, {CLIMATE: _climate("cool", action="cooling")}, T0, C)
    assert sample.excluded
    assert sample.effort == 0.0


def test_build_sample_reads_climate_setpoint() -> None:
    """The climate target ``temperature`` is threaded into ``Sample.setpoint_c``."""
    sample = build_sample(MIN, {CLIMATE: _climate(current=18.0, target=21.5)}, T0, C)
    assert sample.setpoint_c == pytest.approx(21.5)
    # °F target converted to °C
    hot = build_sample(MIN, {CLIMATE: _climate(current=64.0, target=70.0)}, T0, "°F")
    assert hot.setpoint_c == pytest.approx(21.11, abs=0.01)


def test_build_sample_setpoint_none_without_target() -> None:
    """A climate with no target temperature yields ``setpoint_c=None`` (fallback path)."""
    state = State(CLIMATE, "heat", {"current_temperature": 19.0, "hvac_action": "heating"})
    sample = build_sample(MIN, {CLIMATE: state}, T0, C)
    assert sample.setpoint_c is None
    assert sample.effort == 1.0  # the rest of the sample is unaffected


def test_history_reconstructs_setpoint_with_step_carry() -> None:
    """The setpoint is rebuilt from the climate history and carried forward in steps."""
    rows = {
        CLIMATE: [
            _climate_at(T0, current=17.0, target=17.0, action="heating"),
            _climate_at(T0 + timedelta(minutes=20), current=18.0, target=21.0, action="heating"),
        ]
    }
    samples = reduce_states(MIN, C, [rows], T0 + timedelta(minutes=30))
    before = [s for s in samples if s.ts < T0 + timedelta(minutes=20)]
    after = [s for s in samples if s.ts >= T0 + timedelta(minutes=20)]
    assert before and all(s.setpoint_c == 17.0 for s in before)
    assert after and all(s.setpoint_c == 21.0 for s in after)


def test_room_sensor_overrides_climate() -> None:
    """Room sensor wins (no mixing when it is unavailable); °F converted."""
    states = {CLIMATE: _climate(current=19.0), ROOM: _temp(ROOM, "68", "°F")}
    assert indoor_temperature(FULL, states, C) == pytest.approx(20.0)
    states[ROOM] = State(ROOM, "unavailable")
    assert indoor_temperature(FULL, states, C) is None
    assert indoor_temperature(MIN, states, C) == 19.0


def test_climate_attributes_follow_system_unit() -> None:
    """Climate attributes are in the system unit."""
    state = _climate(current=68.0, target=70.0)
    assert indoor_temperature(MIN, {CLIMATE: state}, "°F") == pytest.approx(20.0)


def test_outdoor_sensor_then_weather_fallback() -> None:
    """Outdoor sensor first, weather temperature attribute as fallback."""
    weather = State(WEATHER, "cloudy", {"temperature": 41.0, "temperature_unit": "°F"})
    states = {CLIMATE: _climate(), OUTDOOR: _temp(OUTDOOR, "3.5"), WEATHER: weather}
    assert outdoor_temperature(FULL, states, C) == 3.5
    states[OUTDOOR] = State(OUTDOOR, "unknown")
    assert outdoor_temperature(FULL, states, C) == pytest.approx(5.0)
    assert outdoor_temperature(MIN, states, C) is None


def _climate_at(ts: datetime, state: str = "heat", **kwargs) -> State:
    return State(CLIMATE, state, climate_attrs(**kwargs), last_updated=ts, last_changed=ts)


def test_history_forward_fill_and_gaps() -> None:
    """History is forward-filled on the 5-min grid; unavailable gives a real gap."""
    rows = {
        CLIMATE: [
            _climate_at(T0, current=18.0, action="heating"),
            _climate_at(T0 + timedelta(minutes=15), current=19.0, action="idle"),
            _climate_at(T0 + timedelta(minutes=30), state="unavailable"),
            _climate_at(T0 + timedelta(minutes=45), current=18.5, action="idle"),
        ],
        OUTDOOR: [_temp(OUTDOOR, "4.0", ts=T0 + timedelta(seconds=30))],
    }
    inputs = ZoneInputs(climate=CLIMATE, outdoor_sensor=OUTDOOR)
    samples = reduce_states(inputs, C, [rows], T0 + timedelta(minutes=60))
    times = [s.ts for s in samples]
    assert times == sorted(times)
    gaps = [(b - a).total_seconds() / 60 for a, b in zip(times, times[1:], strict=False)]
    assert max(gaps) <= 5.0 + 1e-6
    first = samples[0]
    # The outdoor change 30 s later is coalesced into the first sample.
    assert (first.indoor_c, first.effort, first.outdoor_c) == (18.0, 1.0, 4.0)
    at_10 = next(s for s in samples if s.ts == T0 + timedelta(minutes=10))
    assert (at_10.indoor_c, at_10.effort) == (18.0, 1.0)
    at_20 = next(s for s in samples if s.ts >= T0 + timedelta(minutes=20))
    assert (at_20.indoor_c, at_20.effort) == (19.0, 0.0)
    gap = [s for s in samples if T0 + timedelta(minutes=30) <= s.ts < T0 + timedelta(minutes=45)]
    assert gap and all(s.indoor_c is None and s.excluded for s in gap)
    assert samples[-1].indoor_c == 18.5
    assert samples[-1].ts <= T0 + timedelta(minutes=60)


def test_history_across_windows() -> None:
    """State is carried across recorder windows."""
    first = {CLIMATE: [_climate_at(T0, current=18.0, action="idle")]}
    second = {OUTDOOR: [_temp(OUTDOOR, "2.0", ts=T0 + timedelta(minutes=20))]}
    inputs = ZoneInputs(climate=CLIMATE, outdoor_sensor=OUTDOOR)
    samples = reduce_states(inputs, C, [first, second], T0 + timedelta(minutes=30))
    last = samples[-1]
    assert last.indoor_c == 18.0
    assert last.outdoor_c == 2.0


def test_history_does_not_fill_downtime() -> None:
    """A recorder gap (HA down 3 h) is not filled with the pre-shutdown states."""
    rows = {
        CLIMATE: [
            _climate_at(T0, current=18.0, action="heating"),
            _climate_at(T0 + timedelta(hours=3), current=17.0, action="idle"),
        ],
    }
    samples = reduce_states(MIN, C, [rows], T0 + timedelta(hours=3, minutes=10))
    carried = [s.ts for s in samples if T0 < s.ts < T0 + timedelta(hours=3)]
    assert carried and max(carried) <= T0 + timedelta(minutes=15)
    assert samples[-1].ts <= T0 + timedelta(hours=3, minutes=10)
    assert samples[-1].indoor_c == 17.0

    model = ZoneModel(ModelConfig())
    model.load_history(samples, replace=True)
    grid = model.ring
    downtime = [
        grid.indoor[k]
        for k in range(len(grid))
        if ts_of(T0 + timedelta(minutes=45)) <= grid.ts(k) < ts_of(T0 + timedelta(hours=3))
    ]
    assert downtime and all(v is None for v in downtime)
    assert all(e is None for k, e in enumerate(grid.effort) if grid.indoor[k] is None)


def test_stale_indoor_sensor_is_missing_live_and_in_history() -> None:
    """A room sensor not reported for longer than max_age gives no indoor value."""
    room = ZoneInputs(climate=CLIMATE, room_sensor=ROOM)
    age = timedelta(minutes=360)

    def dead(ts: datetime) -> State:  # recorder rows: last_reported = last report
        return State(
            ROOM,
            "19.5",
            {"unit_of_measurement": C},
            last_changed=ts,
            last_reported=ts,
            last_updated=ts,
        )

    sensor = dead(T0)
    states = {CLIMATE: _climate(current=19.0), ROOM: sensor}
    fresh = build_sample(room, states, T0 + timedelta(hours=5), C, age)
    stale = build_sample(room, states, T0 + timedelta(hours=7), C, age)
    assert fresh.indoor_c == 19.5 and stale.indoor_c is None
    assert build_sample(room, states, T0 + timedelta(hours=7), C).indoor_c == 19.5  # no limit
    # an unchanged value reported later (last_reported) keeps it valid
    reported = State(
        ROOM,
        "19.5",
        {"unit_of_measurement": C},
        last_updated=T0,
        last_changed=T0,
        last_reported=T0 + timedelta(hours=4),
    )
    states[ROOM] = reported
    assert build_sample(room, states, T0 + timedelta(hours=7), C, age).indoor_c == 19.5

    # history: the climate keeps reporting every 30 min, the room sensor died at T0
    rows = {
        ROOM: [dead(T0)],
        CLIMATE: [
            _climate_at(T0 + timedelta(minutes=30 * i), current=19.0, action="idle")
            for i in range(20)
        ],
    }
    samples = reduce_states(room, C, [rows], T0 + timedelta(hours=10), max_age=age)
    assert all(s.indoor_c == 19.5 for s in samples if s.ts <= T0 + timedelta(hours=6))
    late = [s for s in samples if s.ts > T0 + timedelta(hours=6, minutes=1)]
    assert late and all(s.indoor_c is None for s in late)


NB = ("sensor.nb_a", "sensor.nb_b", "sensor.nb_c")


def _reported(entity: str, value: str, ts: datetime) -> State:
    return State(
        entity,
        value,
        {"unit_of_measurement": C},
        last_changed=ts,
        last_updated=ts,
        last_reported=ts,
    )


def test_gap_tracker_uses_three_times_the_90th_percentile() -> None:
    gaps = GapTracker()
    cap = timedelta(minutes=360)
    assert gaps.max_age(ROOM, cap) == cap  # nothing learnt yet: the cap
    t = T0
    for _ in range(12):
        gaps.update(ROOM, t)
        t += timedelta(hours=1)
    assert gaps.max_age(ROOM, cap) == timedelta(minutes=180)
    # bounded below by 15 minutes and above by the cap
    fast = GapTracker()
    for i in range(12):
        fast.update("sensor.fast", T0 + timedelta(seconds=30 * i))
    assert fast.max_age("sensor.fast", cap) == timedelta(minutes=30)
    slow = GapTracker()
    for i in range(12):
        slow.update("sensor.slow", T0 + timedelta(hours=5 * i))
    assert slow.max_age("sensor.slow", cap) == cap


def test_gap_tracker_keeps_the_last_50_gaps_and_ignores_non_increasing_times() -> None:
    gaps = GapTracker()
    t = T0
    for _ in range(60):  # 60 old gaps of 3 h ...
        gaps.update(ROOM, t)
        t += timedelta(hours=3)
    for _ in range(51):  # ... all replaced by 10-minute gaps
        gaps.update(ROOM, t)
        t += timedelta(minutes=10)
    gaps.update(ROOM, t - timedelta(minutes=10))  # same instant again: no gap
    gaps.update(ROOM, t - timedelta(hours=2))  # clock went backwards: no gap
    assert gaps.max_age(ROOM, timedelta(hours=6)) == timedelta(minutes=30)


def test_hourly_sensor_is_current_at_150_min_and_stale_at_200() -> None:
    room = ZoneInputs(climate=CLIMATE, room_sensor=ROOM)
    gaps = GapTracker()
    for i in range(10):
        gaps.update(ROOM, T0 + timedelta(hours=i))
    last = T0 + timedelta(hours=9)
    states = {CLIMATE: _climate(current=19.0), ROOM: _reported(ROOM, "19.5", last)}
    cap = timedelta(minutes=360)
    current = build_sample(room, states, last + timedelta(minutes=150), C, cap, gaps)
    stale = build_sample(room, states, last + timedelta(minutes=200), C, cap, gaps)
    assert current.indoor_c == 19.5 and stale.indoor_c is None
    # the option stays the cap: a 120-minute cap wins over the learnt 180 minutes
    capped = build_sample(
        room, states, last + timedelta(minutes=150), C, timedelta(minutes=120), gaps
    )
    assert capped.indoor_c is None


def test_neighbours_use_their_own_learnt_age_and_the_partial_mean() -> None:
    inputs = ZoneInputs(climate=CLIMATE, neighbor_sensors=NB)
    gaps = GapTracker()
    for i in range(10):
        gaps.update(NB[0], T0 + timedelta(hours=i))  # hourly
        gaps.update(NB[1], T0 + timedelta(minutes=5 * i))  # every 5 minutes
        gaps.update(NB[2], T0 + timedelta(minutes=5 * i))
    now = T0 + timedelta(hours=9, minutes=50)
    states = {
        CLIMATE: _climate(current=19.0),
        NB[0]: _reported(NB[0], "19.0", T0 + timedelta(hours=9)),  # 50 min old, hourly: current
        NB[1]: _reported(NB[1], "20.0", now - timedelta(minutes=2)),
        NB[2]: _reported(NB[2], "21.0", T0 + timedelta(minutes=45)),  # dead: fast sensor, old
    }
    offsets = {NB[0]: -1.0, NB[1]: 0.0, NB[2]: 1.0}
    cap = timedelta(minutes=360)
    sample = build_sample(inputs, states, now, C, cap, gaps, offsets)
    assert sample.neighbor_c == pytest.approx(20.0)  # NB[2] stale, the others de-biased
    states[NB[0]] = _temp(NB[0], "unavailable")
    states[NB[1]] = _temp(NB[1], "unknown")
    assert build_sample(inputs, states, now, C, cap, gaps, offsets).neighbor_c is None


def test_history_replay_learns_the_gaps_too() -> None:
    room = ZoneInputs(climate=CLIMATE, room_sensor=ROOM)
    rows = {
        ROOM: [_reported(ROOM, "19.5", T0 + timedelta(hours=i)) for i in range(6)],
        CLIMATE: [
            _climate_at(T0 + timedelta(minutes=30 * i), current=19.0, action="idle")
            for i in range(30)
        ],
    }
    end = T0 + timedelta(hours=14)
    samples = reduce_states(room, C, [rows], end, max_age=timedelta(hours=6))
    by_ts = {s.ts: s for s in samples}
    # hourly sensor, last report at T0+5h: current until +3 h, then missing (before: 6 h cap)
    assert by_ts[T0 + timedelta(hours=7)].indoor_c == 19.5
    late = [s for s in samples if s.ts > T0 + timedelta(hours=8, minutes=1)]
    assert late and all(s.indoor_c is None for s in late)


def test_on_change_sensor_with_a_long_quiet_night_is_not_stale() -> None:
    """Bimodal reporting (49 gaps of 5 min, one of 8 h): 1.5 x the longest gap wins over
    3 x p90, so the limit is the cap rather than 15 minutes."""
    gaps = GapTracker()
    cap = timedelta(minutes=360)
    t = T0
    gaps.update(ROOM, t)
    for _ in range(49):
        t += timedelta(minutes=5)
        gaps.update(ROOM, t)
    t += timedelta(hours=8)
    gaps.update(ROOM, t)
    assert gaps.max_age(ROOM, cap) == cap
    # a milder case: the longest gap 2 h -> 1.5 x 120 = 180 min
    mild = GapTracker()
    t = T0
    mild.update(ROOM, t)
    for _ in range(20):
        t += timedelta(minutes=5)
        mild.update(ROOM, t)
    t += timedelta(hours=2)
    mild.update(ROOM, t)
    assert mild.max_age(ROOM, cap) == timedelta(minutes=180)


def test_gap_tracker_merge_adopts_gaps_but_not_the_last_report_time() -> None:
    """Only live events set the live ``_last``: downtime across a restart is no gap."""
    cap = timedelta(minutes=360)

    def replayed() -> GapTracker:
        replay = GapTracker()
        for i in range(10):
            replay.update(ROOM, T0 + timedelta(hours=i))
        return replay

    live = GapTracker()
    live.merge(replayed())
    assert live.max_age(ROOM, cap) == timedelta(minutes=180)
    live.update(ROOM, T0 + timedelta(hours=9 + 24))  # first live report, a day later
    assert live.max_age(ROOM, cap) == timedelta(minutes=180)  # no 24 h gap recorded
    live.update(ROOM, T0 + timedelta(hours=9 + 25))
    assert live.max_age(ROOM, cap) == timedelta(minutes=180)


def test_gap_tracker_merge_does_not_move_a_later_live_report_back() -> None:
    cap = timedelta(minutes=360)
    replay = GapTracker()
    for i in range(10):
        replay.update(ROOM, T0 + timedelta(hours=i))
    live = GapTracker()
    live.update(ROOM, T0 + timedelta(hours=20))  # live report later than the replay's last
    live.merge(replay)
    live.update(ROOM, T0 + timedelta(hours=21))  # a 1 h gap, not 12 h from the replay's last
    assert live.max_age(ROOM, cap) == timedelta(minutes=180)


async def test_history_replay_hands_the_learnt_gaps_to_the_live_tracker(hass) -> None:
    """After a restart an hourly sensor has no blind period: the replay's gaps are adopted."""
    from unittest.mock import patch

    from custom_components.room_thermal_model import history

    room = ZoneInputs(climate=CLIMATE, room_sensor=ROOM)
    rows = {
        ROOM: [_reported(ROOM, "19.5", T0 + timedelta(hours=i)) for i in range(10)],
        CLIMATE: [_climate_at(T0, current=19.0, action="idle")],
    }

    class Recorder:
        async def async_add_executor_job(self, func, *args):
            return func(*args)

    hass.config.components.add("recorder")
    live = GapTracker()
    with (
        patch("homeassistant.components.recorder.get_instance", return_value=Recorder()),
        patch.object(history, "_fetch_states", return_value=rows),
    ):
        await history.async_load_zone_history(hass, room, 0.5, timedelta(minutes=360), gaps=live)
    assert live.max_age(ROOM, timedelta(minutes=360)) == timedelta(minutes=180)
