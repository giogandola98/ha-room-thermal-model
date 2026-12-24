"""Core side of the house scenario attributes (Task 6.3, spec §3.3 house scenario, §3.7
``arrival_temperature`` band): a zone's own hourly heat as a sibling's house signal,
the horizon-dependent coast band, the arrival temperature with the planned pre-heat
and the scenario actually simulated."""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pytest
from test_house import TRAIN_DAYS, _trained

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.model import COAST_BAND_Z, COAST_SIGMA_3H_PRIOR, HOUSE_HORIZONS_H


def _now():
    return syn.DEFAULT_START + timedelta(days=TRAIN_DAYS, hours=3)


# ----- the zone's own hourly heat (a sibling's house signal) ----------------------------
def test_heat_hours_are_the_zones_own_hourly_q_at_its_lag():
    """What a sibling receives is exactly the ``q`` this zone fits itself with: the
    archive hours before the ring and the ring's complete hours, at its emitter lag."""
    m = _trained(1)
    hours = m.heat_hours()
    assert hours.ndim == 2 and hours.shape[1] == 2 and len(hours) > 24 * 20
    ts = hours[:, 0]
    assert np.all(np.diff(ts) > 0) and np.all(ts % 3600.0 == 0.0)
    ring = m.ring.snapshot()
    cols = m._fit_archive_cols(ring.start_ts)
    assert len(cols["ts"]) > 0  # archive hours before the ring are included
    m.set_house_signal(np.empty((0, 2)))
    own = m._house_data(ring, cols, m.zone_params())
    pos = np.round((ts - own.ts[0]) / 3600.0).astype(int)
    assert np.allclose(hours[:, 1], own.q[pos], equal_nan=True)
    finite = hours[np.isfinite(hours[:, 1]), 1]
    assert finite.min() >= 0.0 and finite.max() <= 1.0 and finite.max() > 0.5


def test_heat_hours_of_an_empty_zone_are_empty():
    assert ZoneModel(ModelConfig()).heat_hours().shape == (0, 2)


# ----- the coast band --------------------------------------------------------------------
def test_the_coast_band_grows_with_the_square_root_of_the_horizon():
    m = _trained(1)
    m._rolling = {**m._rolling, "rmse_3h": 0.3}
    now = _now()
    assert m.coast_band(now, 0.0, 4.0) == 0.0
    b3 = m.coast_band(now, 180.0, 4.0)
    assert b3 == pytest.approx(COAST_BAND_Z * 0.3)
    assert m.coast_band(now, 720.0, 4.0) == pytest.approx(2.0 * b3)
    assert m.coast_band(now, 1620.0, 4.0) == pytest.approx(3.0 * b3)


def test_the_coast_band_uses_a_prior_before_the_rolling_evaluation():
    m = _trained(1)
    m._rolling = {**m._rolling, "rmse_3h": None}
    got = m.coast_band(_now(), 180.0, 4.0)
    assert got == pytest.approx(COAST_BAND_Z * COAST_SIGMA_3H_PRIOR)


def test_no_coast_band_without_usable_parameters():
    assert ZoneModel(ModelConfig()).coast_band(_now(), 180.0, 4.0) is None


# ----- the arrival temperature with the planned pre-heat -----------------------------
def test_with_preheat_is_the_target_when_the_plan_reaches_it():
    m = _trained(1)
    now = _now()
    arrival = now + timedelta(hours=8)
    got = m.arrival_with_preheat(now, 17.0, 20.5, arrival, 0.0, 4.0)
    assert got == pytest.approx(20.5)


def test_with_preheat_is_below_the_target_when_the_start_is_too_late():
    m = _trained(1)
    now = _now()
    arrival = now + timedelta(hours=8)
    coast = m.coast(now, 17.0, 480.0, 4.0)
    late = m.arrival_with_preheat(now, 17.0, 20.5, arrival, 480.0 - 90.0, 4.0)
    assert coast is not None and late is not None
    assert coast < late < 20.5


def test_with_preheat_never_cools_a_room_that_coasts_above_the_target():
    m = _trained(1)
    now = _now()
    arrival = now + timedelta(minutes=15)
    coast = m.coast(now, 22.0, 15.0, 4.0)
    got = m.arrival_with_preheat(now, 22.0, 20.5, arrival, 5.0, 4.0)
    assert coast is not None and coast > 20.5
    assert got == pytest.approx(coast)


def test_with_preheat_unknown_without_usable_parameters():
    now = _now()
    m = ZoneModel(ModelConfig())
    assert m.arrival_with_preheat(now, 17.0, 20.5, now + timedelta(hours=3), 0.0, 4.0) is None


# ----- the scenario actually simulated -----------------------------------------------------
def test_the_published_scenario_is_the_one_simulated():
    """Task 6.2 concern 7: a heat-up beyond the validated horizons is simulated with
    frozen neighbours; the estimate says so instead of echoing the request."""
    m = _trained(1)
    assert m.house is not None
    m.house = m.house._replace(enabled=True, horizons_ok=HOUSE_HORIZONS_H, alone_rate=())
    now = _now()
    args = (15.0, 21.0, 0.0)
    assert m.preheat(now, *args, scenario="together").scenario == "together"
    assert m.preheat(now, *args, scenario="alone").scenario == "alone"
    m.house = m.house._replace(horizons_ok=(3,))
    long = m.preheat(now, *args, scenario="together")
    assert long.minutes_full_power is not None and long.minutes_full_power > 180.0
    assert long.scenario == "frozen"
    m.house = m.house._replace(enabled=False)
    assert m.preheat(now, *args, scenario="together").scenario == "frozen"
    assert math.isfinite(m.preheat(now, *args, scenario="alone").minutes_full_power)
