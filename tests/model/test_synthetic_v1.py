"""The generator additions of Task 8.1 (spec §4.2): 2-node envelope, weather-compensated
source, absence, annual season. Defaults leave every older run unchanged."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from rtm_core import synthetic as syn


def test_the_envelope_node_keeps_the_steady_state_and_slows_the_cool_down():
    one = syn.radiator_room(windows_per_week=0.0)
    two = syn.radiator_room(windows_per_week=0.0, envelope_share=0.3, envelope_tau_h=2.0)
    r1 = syn.generate(one, 6, disturbances=False)
    r2 = syn.generate(two, 6, disturbances=False)
    t1, t2 = np.array(r1.true_temp), np.array(r2.true_temp)
    # same thermostat and physics on average: the daily means stay close
    assert abs(t1.mean() - t2.mean()) < 0.3
    # but the heat-ups are not the same curve
    assert np.abs(t1 - t2).max() > 0.1
    # the truth's heat-up from rest: the light air node reacts faster at first
    fast = syn.true_heatup_minutes(two, 17.0, 17.5, 5.0)
    slow = syn.true_heatup_minutes(one, 17.0, 17.5, 5.0)
    assert fast is not None and slow is not None and fast < slow


def test_true_heatup_minutes_equals_the_simple_truth_for_a_one_node_room():
    spec = syn.radiator_room()
    a = syn.true_heatup_minutes(spec, 17.0, 21.0, 5.0)
    b = syn.true_preheat_minutes(spec, 17.0, 21.0, 5.0)
    assert a == pytest.approx(b, abs=1.0)


def test_weather_compensation_is_a_hinge_below_the_knee():
    spec = syn.heat_pump_room(envelope_share=0.0, emitter_tau_minutes=0.0)
    base = syn.radiator_room(a=spec.a, b=spec.b, c=spec.c, dead_time_minutes=spec.dead_time_minutes)
    # at or above the knee the source gives its nominal output
    assert syn.true_heatup_minutes(spec, 17.0, 21.0, 12.0) == pytest.approx(
        syn.true_heatup_minutes(base, 17.0, 21.0, 12.0)
    )
    # 15 K below the knee: +45 % output, a shorter heat-up than the nominal source's
    assert syn.true_heatup_minutes(spec, 17.0, 21.0, -5.0) < syn.true_heatup_minutes(
        base, 17.0, 21.0, -5.0
    )


def test_absence_holds_the_frost_setpoint_and_the_heating_stays_off():
    spec = syn.absence_room(seed=1)
    run = syn.generate(spec, 50, sample_minutes=5)
    lo, hi = (int(d * 1440) for d in spec.absence_days)
    sp = np.array(run.setpoint)
    assert (sp[lo:hi] == spec.absence_c).all()
    assert sum(run.effort[lo:hi]) == 0.0
    # it cools down far below the eco setpoint, then heats again
    assert min(run.true_temp[lo:hi]) < spec.eco_c - 3.0
    assert sum(run.effort[hi : hi + 1440]) > 0


def test_the_season_makes_winter_colder_than_summer():
    spec = syn.seasonal_room(seed=1)
    start = datetime(2025, 11, 3, tzinfo=UTC)
    prof = syn.OutdoorProfile(spec, 400, start)
    jan = np.mean([prof(m) for m in range(78 * 1440, 80 * 1440, 60)])
    jul = np.mean([prof(m) for m in range(260 * 1440, 262 * 1440, 60)])
    assert jul - jan > 12.0
