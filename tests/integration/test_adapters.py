"""Heat-signal adapters over hand-written, synthetic attribute dictionaries."""

from __future__ import annotations

import pytest
from homeassistant.core import State

from custom_components.room_thermal_model.adapters import (
    ClimateAction,
    ClimateFallback,
    DemandPercent,
    HeatSignal,
    SourceOnly,
    SourcePower,
    Unheated,
    VThermPower,
    _dig,
    resolve_adapter,
)
from custom_components.room_thermal_model.inputs import ZoneInputs

C = "°C"
F = "°F"
CLIMATE = "climate.zone"
BOILER = "binary_sensor.boiler"
DEMAND = "sensor.zone_valve"
POWER = "sensor.boiler_power"


def _states(*items: State) -> dict[str, State | None]:
    return {s.entity_id: s for s in items}


def _climate(state: str = "heat", **attrs) -> State:
    return State(CLIMATE, state, attrs)


def _u(inputs: ZoneInputs, states, unit: str = C) -> HeatSignal:
    return resolve_adapter(inputs, states).read(states, unit)


# --- generic thermostat -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"hvac_action": "heating"}, 1.0),
        ({"hvac_action": "preheating"}, 1.0),
        ({"hvac_action": "idle"}, 0.0),
        ({"hvac_action": "off"}, 0.0),
        ({"hvac_action": None}, None),
        ({"hvac_action": "something_new"}, None),
    ],
)
def test_climate_action(attrs, expected) -> None:
    """A climate reporting hvac_action uses it."""
    states = _states(_climate(**attrs))
    assert isinstance(resolve_adapter(ZoneInputs(climate=CLIMATE), states), ClimateAction)
    assert _u(ZoneInputs(climate=CLIMATE), states).u == expected


@pytest.mark.parametrize(
    ("state", "current", "target", "unit", "expected"),
    [
        ("heat", 19.0, 21.0, C, 1.0),
        ("heat", 20.9, 21.0, C, 0.0),  # within 0.2 K
        ("off", 15.0, 21.0, C, 0.0),
        ("heat", 66.2, 69.8, F, 1.0),  # 19 -> 21 °C
        ("heat", 69.7, 69.8, F, 0.0),  # 0.1 °F ≈ 0.06 K: below the margin
        ("heat", 69.0, 69.8, F, 1.0),  # 0.8 °F ≈ 0.44 K: above the margin
    ],
)
def test_climate_fallback_converts_units(state, current, target, unit, expected) -> None:
    """Without hvac_action the setpoint comparison is done in °C (Fahrenheit systems)."""
    states = _states(_climate(state, current_temperature=current, temperature=target))
    assert isinstance(resolve_adapter(ZoneInputs(climate=CLIMATE), states), ClimateFallback)
    assert _u(ZoneInputs(climate=CLIMATE), states, unit).u == expected


def test_unavailable_climate_is_unknown() -> None:
    states = _states(State(CLIMATE, "unavailable", {}))
    assert _u(ZoneInputs(climate=CLIMATE), states).u is None
    assert _u(ZoneInputs(climate=CLIMATE), {}).u is None


# --- Versatile Thermostat layouts ---------------------------------------------------------
VTHERM_12 = {  # climate over valve, older layout
    "hvac_action": "heating",
    "vtherm_over_valve": {"valve_open_percent": 40},
}
VTHERM_13_CLIMATE_VALVE = {
    "hvac_action": "heating",
    "vtherm_over_climate_valve": {"valve_regulation": {"power_percent": 25}},
}
VTHERM_13_SWITCH = {"hvac_action": "heating", "vtherm_over_switch": {"on_percent": 0.6}}
VTHERM_TOP_ON = {"hvac_action": "heating", "on_percent": 0.3}
VTHERM_TOP_POWER = {"hvac_action": "idle", "power_percent": 80}


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        (VTHERM_12, 0.4),
        (VTHERM_13_CLIMATE_VALVE, 0.25),
        (VTHERM_13_SWITCH, 0.6),  # on_percent is a 0..1 ratio in VTherm
        (VTHERM_TOP_ON, 0.3),
        (VTHERM_TOP_POWER, 0.8),
    ],
)
def test_vtherm_layouts(attrs, expected) -> None:
    states = _states(_climate(**attrs))
    adapter = resolve_adapter(ZoneInputs(climate=CLIMATE), states)
    assert isinstance(adapter, VThermPower)
    assert _u(ZoneInputs(climate=CLIMATE), states).u == pytest.approx(expected)


def test_vtherm_reading_order() -> None:
    """The nested valve-regulation percentage wins over the later paths."""
    attrs = {
        "vtherm_over_climate_valve": {"valve_regulation": {"power_percent": 10}},
        "vtherm_over_valve": {"valve_open_percent": 90},
        "on_percent": 0.5,
    }
    assert _u(ZoneInputs(climate=CLIMATE), _states(_climate(**attrs))).u == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"vtherm_over_climate_valve": "oops", "hvac_action": "heating"}, 1.0),
        ({"vtherm_over_climate_valve": {"valve_regulation": "oops"}, "hvac_action": "idle"}, 0.0),
        ({"vtherm_over_valve": [1, 2], "hvac_action": "heating"}, 1.0),
        ({"vtherm_over_switch": None, "hvac_action": "heating"}, 1.0),
        ({"vtherm_over_valve": {"valve_open_percent": "n/a"}, "hvac_action": "idle"}, 0.0),
        ({"on_percent": "x", "hvac_action": "heating"}, 1.0),
    ],
)
def test_vtherm_malformed_falls_back_to_hvac_action(attrs, expected) -> None:
    """A string where a dict was expected must not crash nor invent a value."""
    assert _u(ZoneInputs(climate=CLIMATE), _states(_climate(**attrs))).u == expected


def test_vtherm_percentage_clamped() -> None:
    attrs = {"vtherm_over_valve": {"valve_open_percent": 140}}
    assert _u(ZoneInputs(climate=CLIMATE), _states(_climate(**attrs))).u == 1.0


def test_dig() -> None:
    assert _dig({"a": {"b": 3}}, "a", "b") == 3
    assert _dig({"a": "x"}, "a", "b") is None
    assert _dig({"a": {"b": 3}}, "a", "c") is None
    assert _dig("x", "a") is None
    assert _dig({"a": None}, "a", "b") is None


# --- demand percentage, source only, source power, unheated ------------------------------
def test_demand_percent_with_fallback_to_climate() -> None:
    inputs = ZoneInputs(climate=CLIMATE, effort_sensor=DEMAND)
    ok = _states(_climate(hvac_action="idle"), State(DEMAND, "35", {}))
    assert isinstance(resolve_adapter(inputs, ok), DemandPercent)
    assert _u(inputs, ok).u == pytest.approx(0.35)
    bad = _states(_climate(hvac_action="heating"), State(DEMAND, "unavailable", {}))
    assert _u(inputs, bad).u == 1.0
    over = _states(_climate(), State(DEMAND, "180", {}))
    assert _u(inputs, over).u == 1.0


def test_source_only() -> None:
    inputs = ZoneInputs(climate="", heat_source=BOILER)
    on = _states(State(BOILER, "on", {}))
    assert isinstance(resolve_adapter(inputs, on), SourceOnly)
    assert _u(inputs, on).u == 1.0
    assert _u(inputs, _states(State(BOILER, "off", {}))).u == 0.0
    assert _u(inputs, _states(State(BOILER, "unknown", {}))).u is None


def test_source_power_scales_climate_demand() -> None:
    inputs = ZoneInputs(climate=CLIMATE, heat_source_power=POWER)
    adapter = resolve_adapter(inputs, {})
    assert isinstance(adapter, SourcePower)
    heating = _climate(hvac_action="heating")
    for watts in (0, 1000, 2000, 3000, 4000):  # builds the normalisation
        adapter.read(_states(heating, State(POWER, str(watts), {})), C)
    full = adapter.read(_states(heating, State(POWER, "4000", {})), C).u
    half = adapter.read(_states(heating, State(POWER, "2000", {})), C).u
    assert full == pytest.approx(1.0, abs=0.05)
    assert half is not None and 0.4 < half < 0.6
    idle = _climate(hvac_action="idle")
    assert adapter.read(_states(idle, State(POWER, "4000", {})), C).u == 0.0
    assert adapter.read(_states(heating, State(POWER, "0", {})), C).u == 0.0
    assert adapter.read(_states(heating, State(POWER, "unavailable", {})), C).u is None


def test_unheated_always_zero() -> None:
    inputs = ZoneInputs(climate=CLIMATE, unheated=True, heat_source=BOILER)
    for states in (
        {},
        _states(_climate(hvac_action="heating"), State(BOILER, "on", {})),
        _states(State(BOILER, "unavailable", {})),
    ):
        assert isinstance(resolve_adapter(inputs, states), Unheated)
        signal = _u(inputs, states)
        assert signal.u == 0.0
        assert signal.source == "unheated"


# --- boiler gate ------------------------------------------------------------------------
@pytest.mark.parametrize(
    "attrs",
    [
        {"hvac_action": "heating"},  # ClimateAction
        {"current_temperature": 15.0, "temperature": 21.0},  # ClimateFallback
        {"hvac_action": "heating", "vtherm_over_valve": {"valve_open_percent": 70}},  # VTherm
    ],
)
def test_boiler_off_gates_to_zero(attrs) -> None:
    inputs = ZoneInputs(climate=CLIMATE, heat_source=BOILER)
    off = _states(_climate(**attrs), State(BOILER, "off", {}))
    on = _states(_climate(**attrs), State(BOILER, "on", {}))
    unknown = _states(_climate(**attrs), State(BOILER, "unavailable", {}))
    assert _u(inputs, off).u == 0.0
    assert _u(inputs, on).u is not None and _u(inputs, on).u > 0
    assert _u(inputs, unknown).u is None


def test_boiler_off_gates_demand_percent_and_power() -> None:
    inputs = ZoneInputs(climate=CLIMATE, effort_sensor=DEMAND, heat_source=BOILER)
    off = _states(
        _climate(hvac_action="heating"), State(DEMAND, "80", {}), State(BOILER, "off", {})
    )
    assert _u(inputs, off).u == 0.0
    power = ZoneInputs(climate=CLIMATE, heat_source=BOILER, heat_source_power=POWER)
    adapter = resolve_adapter(power, {})
    off = _states(
        _climate(hvac_action="heating"), State(POWER, "3000", {}), State(BOILER, "off", {})
    )
    assert adapter.read(off, C).u == 0.0


def test_signal_source_names_the_adapter() -> None:
    states = _states(_climate(hvac_action="heating"))
    assert _u(ZoneInputs(climate=CLIMATE), states).source == "climate_action"


# --- fix round 1 --------------------------------------------------------------------------
from datetime import UTC, datetime, timedelta  # noqa: E402

T0 = datetime(2026, 1, 10, 8, 0, tzinfo=UTC)


def _power_states(watts: str) -> dict[str, State | None]:
    return _states(_climate(hvac_action="heating"), State(POWER, watts, {}))


def test_source_power_cold_start_is_unknown() -> None:
    """Fewer than MIN_POWER_SAMPLES readings: no scale yet, so unknown (not full power)."""
    adapter = resolve_adapter(ZoneInputs(climate=CLIMATE, heat_source_power=POWER), {})
    readings = [
        adapter.read(_power_states("1000"), C, T0 + timedelta(minutes=i)).u for i in range(4)
    ]
    assert readings == [None] * 4
    fifth = adapter.read(_power_states("1000"), C, T0 + timedelta(minutes=4)).u
    assert fifth == pytest.approx(1.0)  # all samples equal: the load is the reference


def test_source_power_reads_in_one_tick_count_once() -> None:
    adapter = resolve_adapter(ZoneInputs(climate=CLIMATE, heat_source_power=POWER), {})
    for _ in range(10):  # ten reads of the same timestamp = one sample
        assert adapter.read(_power_states("1000"), C, T0).u is None
    assert adapter.read(_power_states("1000"), C, T0 + timedelta(minutes=1)).u is None


def test_source_power_partial_load_after_warmup() -> None:
    adapter = resolve_adapter(ZoneInputs(climate=CLIMATE, heat_source_power=POWER), {})
    for i, watts in enumerate((4000, 4000, 4000, 4000, 4000)):
        adapter.read(_power_states(str(watts)), C, T0 + timedelta(minutes=i))
    half = adapter.read(_power_states("2000"), C, T0 + timedelta(minutes=9)).u
    assert half == pytest.approx(0.5)


def test_fahrenheit_fallbacks_in_other_adapters() -> None:
    """DemandPercent / VThermPower / SourcePower fall back to the climate in °C terms."""
    cold = {"current_temperature": 66.2, "temperature": 69.8}  # 19 -> 21 °C
    warm = {"current_temperature": 69.7, "temperature": 69.8}
    demand = ZoneInputs(climate=CLIMATE, effort_sensor=DEMAND)
    bad = State(DEMAND, "unavailable", {})
    assert _u(demand, _states(_climate(**cold), bad), F).u == 1.0
    assert _u(demand, _states(_climate(**warm), bad), F).u == 0.0
    vt = ZoneInputs(climate=CLIMATE)
    assert _u(vt, _states(_climate(on_percent="x", **cold)), F).u == 1.0
    assert _u(vt, _states(_climate(on_percent="x", **warm)), F).u == 0.0
    adapter = resolve_adapter(ZoneInputs(climate=CLIMATE, heat_source_power=POWER), {})
    for i in range(5):
        adapter.read(
            _states(_climate(**cold), State(POWER, "1000", {})), F, T0 + timedelta(minutes=i)
        )
    hot = adapter.read(
        _states(_climate(**cold), State(POWER, "1000", {})), F, T0 + timedelta(minutes=5)
    )
    idle = adapter.read(
        _states(_climate(**warm), State(POWER, "1000", {})), F, T0 + timedelta(minutes=6)
    )
    assert hot.u == pytest.approx(1.0)
    assert idle.u == 0.0
