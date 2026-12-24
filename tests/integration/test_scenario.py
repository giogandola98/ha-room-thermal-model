"""House scenario option and attributes (Task 6.3, spec §3.3 house scenario, §3.7).

Two (or three) zones that list each other's room sensor as a neighbour are siblings
(Task 6.1). The coordinator resolves the ``house_scenario`` option (``auto`` =
``together`` when a heated sibling shares the arrival sensor, else ``alone``), passes
it to the model, and feeds the model the siblings' hourly heat (the house signal of
the companion node, Task 6.2 contract) before every fit and at setup.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import numpy as np
import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_fire_time_changed

from custom_components import room_thermal_model as integration
from custom_components.room_thermal_model.const import (
    CONF_ARRIVAL_SENSOR,
    CONF_CLIMATE,
    CONF_EMITTER_TYPE,
    CONF_HOUSE_SCENARIO,
    CONF_NEIGHBOR_SENSORS,
    CONF_OUTDOOR_SENSOR,
    CONF_ROOM_SENSOR,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_ZONE_NAME,
    DOMAIN,
    REASON_SIBLING_UNAVAILABLE,
    SIBLING_FIT_DELAY_S,
    SIBLING_UNAVAILABLE_S,
)
from custom_components.room_thermal_model.registry import async_get_registry
from custom_components.room_thermal_model.rtm_core import ZoneModel
from custom_components.room_thermal_model.rtm_core.synthetic import generate, radiator_room
from custom_components.room_thermal_model.rtm_core.types import HouseParams

from .conftest import climate_attrs, setup_entry

OUT = "sensor.outdoor_temperature"
ETA_1 = "sensor.eta_one"
ETA_2 = "sensor.eta_two"
NEW_ATTRS = {"low_c", "high_c", "with_preheat_c", "low_confidence"}  # Task 6.3
NODE = HouseParams(1.0, 0.08, 0.12, 0.1, True, (3, 6, 12, 24), (), 0.8)


def _sensor(name: str) -> str:
    return f"sensor.{name}_temperature"


def _zone(
    hass: HomeAssistant,
    name: str,
    neighbors: tuple[str, ...] = (),
    arrival: str | None = None,
    unheated: bool = False,
    **options: Any,
) -> MockConfigEntry:
    hass.states.async_set(f"climate.{name}", "heat", climate_attrs(current=17.0))
    hass.states.async_set(
        _sensor(name), "17.0", {"unit_of_measurement": "°C", "device_class": "temperature"}
    )
    data: dict[str, Any] = {
        CONF_ZONE_NAME: name,
        CONF_ROOM_SENSOR: _sensor(name),
        CONF_OUTDOOR_SENSOR: OUT,
        CONF_NEIGHBOR_SENSORS: [_sensor(n) for n in neighbors],
    }
    if unheated:
        data[CONF_EMITTER_TYPE] = "unheated"
    else:
        data[CONF_CLIMATE] = f"climate.{name}"
    if arrival:
        data[CONF_ARRIVAL_SENSOR] = arrival
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=name,
        unique_id=f"zone.{name}",
        data=data,
        options={CONF_TARGET_MODE: "fixed", CONF_TARGET_TEMPERATURE: 20.5, **options},
    )
    entry.add_to_hass(hass)
    return entry


async def _history(hass: HomeAssistant, no_history: Any, coupled: bool = False) -> None:
    """10 days of a synthetic radiator room; ``coupled``: with neighbours (the fit has
    a neighbour term, so the zone can keep a companion node)."""
    spec = radiator_room(k_n=0.08, neighbor_c=18.0) if coupled else radiator_room()
    run = await hass.async_add_executor_job(
        lambda: generate(
            spec, days=10, start=dt_util.utcnow() - timedelta(days=10), sample_minutes=5
        )
    )
    no_history.return_value = run.samples
    hass.states.async_set(OUT, "4.0", {"unit_of_measurement": "°C", "device_class": "temperature"})


def _arrival(hass: HomeAssistant, entity: str, hours: float) -> None:
    when = dt_util.utcnow() + timedelta(hours=hours)
    hass.states.async_set(entity, when.isoformat(), {"device_class": "timestamp"})


async def _pair(
    hass: HomeAssistant,
    no_history: Any,
    arrival_b: str = ETA_1,
    hours: float = 6.0,
    coupled: bool = False,
    **options: Any,
) -> tuple[MockConfigEntry, MockConfigEntry]:
    """Zones a and b, siblings of each other; a uses ETA_1, b ``arrival_b``."""
    await _history(hass, no_history, coupled)
    _arrival(hass, ETA_1, hours)
    _arrival(hass, ETA_2, hours)
    a = _zone(hass, "a", ("b",), ETA_1, **options)
    b = _zone(hass, "b", ("a",), arrival_b)
    await setup_entry(hass, a)  # sets up every entry of the domain
    return a, b


def _with_node(entry: MockConfigEntry, node: HouseParams | None = NODE) -> ZoneModel:
    """The real model of the zone with a neighbour term and the given companion node,
    kept (no refit replaces them)."""
    model = entry.runtime_data.model
    assert isinstance(model, ZoneModel)
    p = model._params
    assert p is not None and p.reliable
    model._params = p._replace(k_n=0.12, terms=tuple(dict.fromkeys((*p.terms, "neighbor"))))
    model.house = node
    model.fit_due = lambda _now: False
    return model


async def _refresh(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    await entry.runtime_data.async_refresh()
    await hass.async_block_till_done()


def _attrs(hass: HomeAssistant, name: str, key: str) -> dict[str, Any]:
    state = hass.states.get(f"sensor.{name}_{key}")
    assert state is not None
    return dict(state.attributes)


# ----- the option, resolved ----------------------------------------------------------
async def test_auto_is_together_when_a_sibling_shares_the_arrival_sensor(
    hass: HomeAssistant, no_history: Any
) -> None:
    a, _ = await _pair(hass, no_history)
    _with_node(a)
    await _refresh(hass, a)
    attrs = _attrs(hass, "a", "preheat_minutes")
    assert attrs["scenario"] == "together"
    assert attrs["minutes_together"] is not None and attrs["minutes_alone"] is not None
    assert attrs["minutes_p80"] >= attrs["minutes_together"]
    assert attrs["minutes_p90"] >= attrs["minutes_together"]


async def test_auto_is_alone_with_different_arrival_sensors(
    hass: HomeAssistant, no_history: Any
) -> None:
    a, _ = await _pair(hass, no_history, arrival_b=ETA_2)
    _with_node(a)
    await _refresh(hass, a)
    attrs = _attrs(hass, "a", "preheat_minutes")
    assert attrs["scenario"] == "alone"
    assert attrs["minutes_p80"] >= attrs["minutes_together"]


async def test_the_alone_option_forces_alone(hass: HomeAssistant, no_history: Any) -> None:
    a, _ = await _pair(hass, no_history, **{CONF_HOUSE_SCENARIO: "alone"})
    _with_node(a)
    await _refresh(hass, a)
    attrs = _attrs(hass, "a", "preheat_minutes")
    assert attrs["scenario"] == "alone"
    assert attrs["minutes_p80"] >= attrs["minutes_together"]


async def test_the_together_option_forces_together(hass: HomeAssistant, no_history: Any) -> None:
    a, _ = await _pair(hass, no_history, arrival_b=ETA_2, **{CONF_HOUSE_SCENARIO: "together"})
    _with_node(a)
    await _refresh(hass, a)
    assert _attrs(hass, "a", "preheat_minutes")["scenario"] == "together"


async def test_an_unheated_sibling_sharing_the_arrival_is_not_together(
    hass: HomeAssistant, no_history: Any
) -> None:
    """An unheated zone never pre-heats: sharing the arrival sensor with it is no
    reason to assume the rest of the house heats with this zone."""
    await _history(hass, no_history)
    _arrival(hass, ETA_1, 6.0)
    a = _zone(hass, "a", ("c",), ETA_1)
    _zone(hass, "c", ("a",), ETA_1, unheated=True)
    await setup_entry(hass, a)
    _with_node(a)
    await _refresh(hass, a)
    assert _attrs(hass, "a", "preheat_minutes")["scenario"] == "alone"


async def test_the_scenario_is_passed_to_the_heat_up_and_the_lead(
    hass: HomeAssistant, no_history: Any
) -> None:
    a, _ = await _pair(hass, no_history)
    model = _with_node(a)
    seen: dict[str, list[str]] = {"preheat": [], "latest_start": []}
    for name in seen:
        real = getattr(model, name)

        def spy(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            seen[_name].append(kwargs.get("scenario", "<default>"))
            return _real(*args, **kwargs)

        setattr(model, name, spy)
    await _refresh(hass, a)
    assert seen == {"preheat": ["together"], "latest_start": ["together"]}


# ----- the node off: Phase 5 values ----------------------------------------------------
async def test_without_an_enabled_node_every_value_is_the_phase5_one(
    hass: HomeAssistant, no_history: Any, freezer: FrozenDateTimeFactory
) -> None:
    """A disabled node (or none): whatever the option and the siblings, every entity
    state and every Phase 5 attribute equals that of the zone without a node, with no
    sibling and the Phase 5 call (no scenario), and the scenario reported is frozen."""
    freezer.move_to(dt_util.utcnow().replace(microsecond=0))
    a, b = await _pair(hass, no_history, **{CONF_HOUSE_SCENARIO: "together"})
    model = _with_node(a, NODE._replace(enabled=False, horizons_ok=()))
    entity_ids = sorted(
        s.entity_id for s in hass.states.async_all("sensor") if s.entity_id.startswith("sensor.a_")
    ) + ["binary_sensor.a_preheat_now"]
    phase5_attrs = {e: set(hass.states.get(e).attributes) - NEW_ATTRS for e in entity_ids}

    def snapshot() -> dict[str, Any]:
        out = {}
        for e in entity_ids:
            st = hass.states.get(e)
            out[e] = (st.state, {k: st.attributes.get(k) for k in phase5_attrs[e]})
        return out

    results = []
    for option in ("together", "alone", "auto"):
        a.runtime_data.house_scenario = option
        await _refresh(hass, a)
        results.append(snapshot())
    # Phase 5: no node, no sibling, the model called without a scenario
    model.house = None
    async_get_registry(hass).unregister(b.entry_id)
    for name in ("preheat", "latest_start"):
        real = getattr(model, name)

        def phase5(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            kwargs.pop("scenario", None)
            return _real(*args, **kwargs)

        setattr(model, name, phase5)
    await _refresh(hass, a)
    reference = snapshot()
    assert hass.states.get("sensor.a_preheat_minutes").attributes["scenario"] == "frozen"
    assert reference["sensor.a_preheat_minutes"][0] not in ("unknown", "unavailable")
    for got in results:
        assert got == reference


# ----- the house signal (Task 6.2 contract) ----------------------------------------------
class _Signals:
    """Every ``set_house_signal`` call, per zone model."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[ZoneModel, Any]] = []
        real = ZoneModel.set_house_signal

        def spy(model: ZoneModel, q_h: Any) -> None:
            self.calls.append((model, None if q_h is None else np.array(q_h)))
            real(model, q_h)

        monkeypatch.setattr(ZoneModel, "set_house_signal", spy)

    def of(self, entry: MockConfigEntry) -> list[Any]:
        return [q for m, q in self.calls if m is entry.runtime_data.model]


async def test_the_signal_is_the_heated_siblings_raw_hourly_q_before_every_fit(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    signals = _Signals(monkeypatch)
    a, b = await _pair(hass, no_history)
    fits: list[Any] = []
    model = a.runtime_data.model
    real_fit = model.fit

    def fit(now: Any) -> Any:
        fits.append(model._house_signal)
        return real_fit(now)

    model.fit = fit
    signals.calls.clear()
    assert await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    got = signals.of(a)
    assert len(got) == 1 and len(fits) == 1
    expected = b.runtime_data.model.heat_hours()
    expected = expected[np.isfinite(expected[:, 1])]
    assert got[0].shape == expected.shape and len(expected) > 24
    assert np.array_equal(got[0], expected)  # unscaled: the sibling's own hourly q
    assert fits[0] is not None and np.array_equal(fits[0], expected)


async def test_the_signal_of_two_heated_siblings_is_their_mean_over_common_hours(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    signals = _Signals(monkeypatch)
    await _history(hass, no_history)
    a = _zone(hass, "a", ("b", "c"))
    b = _zone(hass, "b", ("a",))
    c = _zone(hass, "c", ("a",))
    await setup_entry(hass, a)
    hb = b.runtime_data.model.heat_hours()
    hc = c.runtime_data.model.heat_hours()
    hc = hc[2:]  # c misses the first hours: those are unknown, not zero
    c.runtime_data.model.heat_hours = lambda: hc
    signals.calls.clear()
    await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    (got,) = signals.of(a)
    common = np.intersect1d(hb[np.isfinite(hb[:, 1]), 0], hc[np.isfinite(hc[:, 1]), 0])
    assert np.array_equal(got[:, 0], common)
    qb = dict(zip(hb[:, 0], hb[:, 1], strict=True))
    qc = dict(zip(hc[:, 0], hc[:, 1], strict=True))
    assert np.allclose(got[:, 1], [(qb[t] + qc[t]) / 2 for t in common])


async def test_only_unheated_siblings_give_an_explicit_empty_signal(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    signals = _Signals(monkeypatch)
    await _history(hass, no_history)
    a = _zone(hass, "a", ("c",))
    _zone(hass, "c", ("a",), unheated=True)
    await setup_entry(hass, a)
    signals.calls.clear()
    await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    (got,) = signals.of(a)
    assert got is not None and got.shape == (0, 2)


async def test_neighbours_that_are_no_zone_give_an_explicit_empty_signal(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    signals = _Signals(monkeypatch)
    await _history(hass, no_history)
    hass.states.async_set(_sensor("hall"), "18.0", {"unit_of_measurement": "°C"})
    a = _zone(hass, "a", ("hall",))
    await setup_entry(hass, a)
    signals.calls.clear()
    await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    (got,) = signals.of(a)
    assert got is not None and got.shape == (0, 2)


async def test_a_sibling_not_loaded_leaves_the_signal_as_it_was(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Siblings load in any order and unload: a configured sibling that is not loaded is
    unknown, so the signal is left alone (never set: unset, the node is not fitted; set
    before: kept, its hours stay true); once it is loaded the next fit sets it."""
    signals = _Signals(monkeypatch)
    await _history(hass, no_history)
    a = _zone(hass, "a", ("b",))
    b = _zone(hass, "b", ("a",))
    real_setup = integration.async_setup_entry

    async def not_b(hass_: HomeAssistant, entry: Any) -> bool:
        if entry.entry_id == b.entry_id:
            raise ConfigEntryNotReady("not yet")
        return await real_setup(hass_, entry)

    monkeypatch.setattr(integration, "async_setup_entry", not_b)
    await setup_entry(hass, a)
    assert b.state is ConfigEntryState.SETUP_RETRY
    assert signals.of(a) == []  # at setup: unknown, never set
    await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    assert signals.of(a) == []
    assert a.runtime_data.model._house_signal is None
    monkeypatch.setattr(integration, "async_setup_entry", real_setup)
    assert await hass.config_entries.async_reload(b.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    signals.calls.clear()
    await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    assert len(signals.of(a)) == 1 and len(signals.of(a)[0]) > 24
    # b unloads: the signal set before stays
    before = a.runtime_data.model._house_signal
    assert await hass.config_entries.async_unload(b.entry_id)
    await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    assert len(signals.of(a)) == 1
    assert a.runtime_data.model._house_signal is before


async def test_the_signal_is_set_at_setup_after_the_model_is_restored(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = await _pair(hass, no_history)
    assert await hass.config_entries.async_unload(a.entry_id)
    signals = _Signals(monkeypatch)
    no_history.return_value = []  # no bootstrap: the restored model only
    assert await hass.config_entries.async_setup(a.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    got = signals.of(a)
    assert got, "set at setup"
    expected = b.runtime_data.model.heat_hours()
    assert np.array_equal(got[0], expected[np.isfinite(expected[:, 1])])


async def test_two_siblings_fitting_at_once_never_deadlock(
    hass: HomeAssistant, no_history: Any
) -> None:
    a, b = await _pair(hass, no_history)
    now = dt_util.utcnow()
    async with asyncio.timeout(60):
        done = await asyncio.gather(
            *(e.runtime_data._async_fit_if_due(now, force=True) for e in (a, b, a, b))
        )
    assert all(done)


# ----- arrival_temperature band ------------------------------------------------------------
@pytest.mark.parametrize(("hours", "low_confidence"), [(3.0, False), (30.0, True)])
async def test_arrival_temperature_has_a_band_and_low_confidence_beyond_24h(
    hass: HomeAssistant, no_history: Any, hours: float, low_confidence: bool
) -> None:
    a, _ = await _pair(hass, no_history, hours=hours)
    await _refresh(hass, a)
    state = hass.states.get("sensor.a_arrival_temperature")
    value = float(state.state)
    attrs = state.attributes
    assert attrs["low_c"] <= value <= attrs["high_c"]
    assert attrs["high_c"] - attrs["low_c"] > 0.0
    assert attrs["low_confidence"] is low_confidence
    assert attrs["with_preheat_c"] is not None
    assert value <= attrs["with_preheat_c"] <= 20.5 + 1e-9


async def test_the_band_widens_with_the_horizon(hass: HomeAssistant, no_history: Any) -> None:
    a, _ = await _pair(hass, no_history, hours=3.0)
    await _refresh(hass, a)
    near = hass.states.get("sensor.a_arrival_temperature").attributes
    _arrival(hass, ETA_1, 12.0)
    await hass.async_block_till_done()
    await _refresh(hass, a)
    far = hass.states.get("sensor.a_arrival_temperature").attributes
    assert far["high_c"] - far["low_c"] > near["high_c"] - near["low_c"]


async def test_an_unheated_zone_has_a_band_but_no_preheat(
    hass: HomeAssistant, no_history: Any
) -> None:
    await _history(hass, no_history)
    _arrival(hass, ETA_1, 5.0)
    c = _zone(hass, "c", (), ETA_1, unheated=True)
    await setup_entry(hass, c)
    await _refresh(hass, c)
    state = hass.states.get("sensor.c_arrival_temperature")
    assert state.state not in ("unknown", "unavailable")  # the fixture's fit is reliable
    assert state.attributes["low_c"] <= float(state.state) <= state.attributes["high_c"]
    assert state.attributes["with_preheat_c"] is None
    assert state.attributes["low_confidence"] is False


# ----- fix round 1: restarts, registration -------------------------------------------
def _not_b(monkeypatch: pytest.MonkeyPatch, b: MockConfigEntry) -> Any:
    """b's setup fails (not ready) until the returned callable restores it."""
    real_setup = integration.async_setup_entry

    async def not_b(hass_: HomeAssistant, entry: Any) -> bool:
        if entry.entry_id == b.entry_id:
            raise ConfigEntryNotReady("not yet")
        return await real_setup(hass_, entry)

    monkeypatch.setattr(integration, "async_setup_entry", not_b)
    return lambda: monkeypatch.setattr(integration, "async_setup_entry", real_setup)


class _Fits:
    """The house signal each ZoneModel fit saw, per model."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[ZoneModel, Any]] = []
        real = ZoneModel.fit

        def fit(model: ZoneModel, now: Any, **kwargs: Any) -> Any:
            self.calls.append((model, model._house_signal))
            return real(model, now, **kwargs)

        monkeypatch.setattr(ZoneModel, "fit", fit)

    def of(self, entry: MockConfigEntry) -> list[Any]:
        return [sig for m, sig in self.calls if m is entry.runtime_data.model]


async def _persist_nodes(hass: HomeAssistant, no_history: Any) -> tuple[Any, Any]:
    """a and b with an enabled node each, last fitted 2 h ago, unloaded (stored)."""
    a, b = await _pair(hass, no_history, coupled=True)
    for entry in (a, b):
        model = entry.runtime_data.model
        p = model.zone_params()
        assert p is not None and p.reliable and "neighbor" in p.terms  # can keep a node
        model.house = NODE
        model._last_fit_ts = dt_util.utcnow().timestamp() - 7200.0
        model._data_end_at_fit = None
        entry.runtime_data._dirty = True
    for entry in (a, b):
        assert await hass.config_entries.async_unload(entry.entry_id)
    no_history.return_value = []
    return a, b


def _kept(house: HouseParams | None) -> bool:
    """The persisted node, kept (its clock started: an injected node had no fit time)."""
    return house is not None and house._replace(fit_ts=None) == NODE and house.fit_ts is not None


async def _fire_sibling_fits(hass: HomeAssistant, freezer: FrozenDateTimeFactory) -> None:
    freezer.tick(timedelta(seconds=SIBLING_FIT_DELAY_S + 1))
    async_fire_time_changed(hass)
    await hass.async_block_till_done(wait_background_tasks=True)


async def test_a_restart_keeps_the_node_until_the_sibling_is_back(
    hass: HomeAssistant,
    no_history: Any,
    monkeypatch: pytest.MonkeyPatch,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Review 6.3 I1: a zone set up before its sibling fits with the signal unset; that
    fit keeps the persisted node; once the sibling registers it re-gathers and refits."""
    a, b = await _persist_nodes(hass, no_history)
    fits = _Fits(monkeypatch)
    restore = _not_b(monkeypatch, b)
    assert await hass.config_entries.async_setup(a.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert fits.of(a) == [None]  # the first fit, before the sibling
    assert _kept(a.runtime_data.model.house)
    restore()
    assert await hass.config_entries.async_reload(b.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    await _fire_sibling_fits(hass, freezer)
    seen = fits.of(a)
    assert len(seen) == 2 and seen[-1] is not None and len(seen[-1]) > 24


async def test_zones_set_up_together_keep_their_nodes_and_refit_once_with_a_signal(
    hass: HomeAssistant,
    no_history: Any,
    monkeypatch: pytest.MonkeyPatch,
    freezer: FrozenDateTimeFactory,
) -> None:
    a, b = await _persist_nodes(hass, no_history)
    fits = _Fits(monkeypatch)
    ok = await asyncio.gather(
        hass.config_entries.async_setup(a.entry_id),
        hass.config_entries.async_setup(b.entry_id),
    )
    assert all(ok)
    await hass.async_block_till_done(wait_background_tasks=True)
    for entry in (a, b):
        assert _kept(entry.runtime_data.model.house)
    before = {e.entry_id: len(fits.of(e)) for e in (a, b)}
    await _fire_sibling_fits(hass, freezer)
    for entry in (a, b):
        seen = fits.of(entry)
        assert len(seen) - before[entry.entry_id] <= 1  # debounced: at most one each
        assert seen and seen[-1] is not None and len(seen[-1]) > 24


async def test_many_registrations_give_one_fit(
    hass: HomeAssistant,
    no_history: Any,
    monkeypatch: pytest.MonkeyPatch,
    freezer: FrozenDateTimeFactory,
) -> None:
    a, b = await _pair(hass, no_history)
    await hass.async_block_till_done(wait_background_tasks=True)
    fits = _Fits(monkeypatch)
    registry = async_get_registry(hass)
    a.runtime_data.model._house_signal = None  # so that the re-gathered one is new
    a.runtime_data._signal_hash = None
    for _ in range(3):  # b re-registers three times in a row
        registry.unregister(b.entry_id)
        registry.register(b.runtime_data)
    await _fire_sibling_fits(hass, freezer)
    assert len(fits.of(a)) == 1


async def test_an_unchanged_signal_skips_the_registration_fit(
    hass: HomeAssistant,
    no_history: Any,
    monkeypatch: pytest.MonkeyPatch,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Phase 6 review M5: the refit after a registration only when the re-gathered
    house signal differs from the one the model has (a hash)."""
    a, b = await _pair(hass, no_history)
    await _fire_sibling_fits(hass, freezer)  # the registrations at setup
    fits = _Fits(monkeypatch)
    registry = async_get_registry(hass)
    registry.unregister(b.entry_id)
    registry.register(b.runtime_data)
    await _fire_sibling_fits(hass, freezer)
    assert fits.of(a) == []


async def test_a_sibling_with_its_heating_switched_off_is_not_together(
    hass: HomeAssistant, no_history: Any
) -> None:
    """Phase 6 review I1: a sibling whose HVAC mode is off does not pre-heat with this
    zone: `auto` is `alone` while no other heated sibling shares the arrival."""
    a, _ = await _pair(hass, no_history)
    _with_node(a)
    hass.states.async_set("climate.b", "off", climate_attrs(current=17.0))
    await hass.async_block_till_done()
    await _refresh(hass, a)
    assert _attrs(hass, "a", "preheat_minutes")["scenario"] == "alone"
    hass.states.async_set("climate.b", "heat", climate_attrs(current=17.0))
    await hass.async_block_till_done()
    await _refresh(hass, a)
    assert _attrs(hass, "a", "preheat_minutes")["scenario"] == "together"


async def test_the_signal_is_combined_in_the_executor(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 6 review M3: the siblings' hours are combined off the event loop."""
    import threading

    from custom_components.room_thermal_model import coordinator as coord

    a, _ = await _pair(hass, no_history)
    threads: list[str] = []
    real = coord.combine_house_signal

    def spy(parts: Any) -> Any:
        threads.append(threading.current_thread().name)
        return real(parts)

    monkeypatch.setattr(coord, "combine_house_signal", spy)
    await a.runtime_data._async_fit_if_due(dt_util.utcnow(), force=True)
    assert threads and all(t != threading.main_thread().name for t in threads)


async def test_auto_becomes_together_when_the_sibling_registers(
    hass: HomeAssistant, no_history: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 6.3 M7: the scenario follows the registration at once (a refresh)."""
    await _history(hass, no_history)
    _arrival(hass, ETA_1, 6.0)
    a = _zone(hass, "a", ("b",), ETA_1)
    b = _zone(hass, "b", ("a",), ETA_1)
    restore = _not_b(monkeypatch, b)
    await setup_entry(hass, a)
    _with_node(a)
    await _refresh(hass, a)
    assert _attrs(hass, "a", "preheat_minutes")["scenario"] == "alone"
    restore()
    assert await hass.config_entries.async_reload(b.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert _attrs(hass, "a", "preheat_minutes")["scenario"] == "together"


async def test_a_sibling_unavailable_for_an_hour_is_a_status_reason(
    hass: HomeAssistant,
    no_history: Any,
    monkeypatch: pytest.MonkeyPatch,
    freezer: FrozenDateTimeFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Review 6.3 M2: a configured heated sibling not loaded for more than an hour is a
    model-status reason, logged at debug once."""
    await _history(hass, no_history)
    a = _zone(hass, "a", ("b",))
    b = _zone(hass, "b", ("a",))
    _not_b(monkeypatch, b)
    await setup_entry(hass, a)
    caplog.set_level("DEBUG", logger="custom_components.room_thermal_model")

    def reasons() -> list[str]:
        return list(hass.states.get("sensor.a_model_status").attributes["reasons"])

    await _refresh(hass, a)
    assert REASON_SIBLING_UNAVAILABLE not in reasons()
    freezer.tick(timedelta(seconds=SIBLING_UNAVAILABLE_S + 60))
    await _refresh(hass, a)
    assert REASON_SIBLING_UNAVAILABLE in reasons()
    await _refresh(hass, a)
    logged = [r for r in caplog.records if "not loaded" in r.getMessage()]
    assert len(logged) == 1 and logged[0].levelname == "DEBUG"
