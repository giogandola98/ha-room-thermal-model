"""Latest start (``ZoneModel.latest_start``), the setback floor, the scenario rule."""

from __future__ import annotations

from datetime import timedelta

import pytest

from rtm_core import ThermalModel
from rtm_core.model import effective_scenario
from rtm_core.ring import dt_of
from rtm_core.types import HouseParams


def _now(m):
    return dt_of(m.ring.end_ts + 7200.0)  # two hours on: the last heat has arrived


def test_coast_floor(trained):
    m = trained("radiator", 14)
    now = _now(m)
    free = m.coast(now, 20.0, 24 * 60, 0.0)
    held = m.coast(now, 20.0, 24 * 60, 0.0, floor_c=18.0)
    assert free < 18.0 and held == pytest.approx(18.0, abs=0.05)
    # a floor above the start does not heat the room
    assert m.coast(now, 17.0, 60, 0.0, floor_c=18.0) < 17.0


def test_latest_start_coasts_then_heats(trained):
    m = trained("radiator", 14)
    now = _now(m)
    arrival = now + timedelta(hours=24)
    free = m.latest_start(now, 20.0, 21.0, arrival, 0.0)
    floor = m.latest_start(now, 20.0, 21.0, arrival, 0.0, floor_c=18.0)
    assert free is not None and floor is not None
    lead_floor = 24 * 60 - floor
    # held at 18 °C: the lead is the heat-up from 18 °C, a little shorter because the
    # thermostat still holds 18 °C during the dead time (a free room cools meanwhile)
    from_18 = m.preheat(arrival, 18.0, 21.0, 0.0).minutes
    assert from_18 - 15.0 < lead_floor <= from_18
    assert 24 * 60 - free > lead_floor  # coasting below the floor takes longer to undo
    # the v0.5 fixed point (the ThermalModel default: preheat from the coasted
    # temperature) starts earlier by about the dead time the floor holds
    v05 = ThermalModel.latest_start(m, now, 20.0, 21.0, arrival, 0.0, floor_c=18.0)
    assert floor - 15.0 < v05 <= floor


def test_latest_start_in_the_past_gives_the_heat_up_from_now(trained):
    m = trained("radiator", 14)
    now = _now(m)
    arrival = now + timedelta(minutes=20)
    start = m.latest_start(now, 17.0, 21.0, arrival, 5.0)
    assert start is not None and start < 0
    assert 20.0 - start == pytest.approx(m.preheat(now, 17.0, 21.0, 5.0).minutes, abs=1.0)


def test_latest_start_quantile_starts_earlier(trained):
    m = trained("radiator", 14)
    now = _now(m)
    arrival = now + timedelta(hours=8)
    central = m.latest_start(now, 19.0, 21.0, arrival, 5.0)
    cautious = m.latest_start(now, 19.0, 21.0, arrival, 5.0, quantile=0.9)
    assert cautious <= central


def test_latest_start_unreachable_aims_below_the_maximum(trained):
    m = trained("radiator", 14)
    now = _now(m)
    arrival = now + timedelta(hours=8)
    start = m.latest_start(now, 17.0, 23.0, arrival, 5.0, max_c=22.0)
    assert start is not None
    assert start == pytest.approx(m.latest_start(now, 17.0, 21.5, arrival, 5.0), abs=1.0)


def test_unreliable_model_does_not_coast(trained):
    m = trained("radiator", 14)
    now = _now(m)
    m._params = m._params._replace(reliable=False, reason="implausible")
    assert m.coast(now, 20.0, 60, 5.0, branch="model") is None
    # the 0.5 coasting branch has its own parameters and still answers; without it, None
    legacy = m.coast(now, 20.0, 60, 5.0, branch="legacy")
    assert legacy is not None and m.coast(now, 20.0, 60, 5.0) == legacy
    m._legacy = None
    assert m.coast(now, 20.0, 60, 5.0) is None
    assert m.latest_start(now, 17.0, 21.0, now + timedelta(hours=3), 5.0) is None
    assert m.parameters().reliable is False


def test_effective_scenario_follows_horizons_ok():
    """Ledger 102: the companion node only where it beat frozen neighbours."""
    house = HouseParams(1.0, 0.05, 0.1, 0.0, True, (3, 6))
    assert effective_scenario(None, 60, "together") == "frozen"
    assert effective_scenario(house._replace(enabled=False), 60, "together") == "frozen"
    assert effective_scenario(house, 60, "frozen") == "frozen"
    assert effective_scenario(house, 60, "together") == "together"  # → 3 h
    assert effective_scenario(house, 5 * 60, "alone") == "alone"  # → 6 h
    assert effective_scenario(house, 8 * 60, "together") == "frozen"  # → 12 h: not ok
    assert effective_scenario(house, 30 * 60, "together") == "frozen"  # beyond the grid


@pytest.mark.parametrize(("hours", "expected"), [(2, "together"), (5, "together"), (20, "frozen")])
def test_latest_start_validates_the_scenario_on_its_whole_horizon(
    trained, monkeypatch, hours, expected
):
    """M11 (Task 3.4 fix round 1): the simulation runs from now to the arrival (coast
    and heat-up), so that horizon picks the scenario, not the pre-heat cap."""
    import rtm_core.model as model_mod

    m = trained("radiator", 14)
    # a known siblings' duty: no frozen floor simulation (Phase 6 review I2)
    m.house = HouseParams(1.0, 0.05, 0.1, 0.0, True, (3, 6), duty=0.8)
    now = _now(m)
    seen = []
    real = model_mod.sim_latest_start

    def spy(p, house, start_c, inp, scen, *args):
        seen.append(scen)
        return real(p, house, start_c, inp, scen, *args)

    monkeypatch.setattr(model_mod, "sim_latest_start", spy)
    m.latest_start(now, 19.0, 21.0, now + timedelta(hours=hours), 5.0)
    assert seen == [expected]


def test_one_definition_per_constant_and_no_ignored_arguments():
    """Phase 3 review M2: ZoneModel.latest_start has no ignored fixed-point arguments,
    and the shared constants have one definition."""
    import inspect

    import rtm_core.estimate as estimate
    import rtm_core.migrate as migrate
    import rtm_core.model as model

    params = inspect.signature(model.ZoneModel.latest_start).parameters
    assert "max_iterations" not in params and "tolerance_minutes" not in params
    assert migrate.C_MAX is estimate.C_MAX
    assert migrate.RING_DAYS is model.RING_DAYS
