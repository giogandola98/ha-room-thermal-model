from __future__ import annotations

import pytest
from ring_helpers import ring_from

from rtm_core.evaluate import heatup_targets, open_loop_errors, summarize
from rtm_core.synthetic import generate, radiator_room


def test_summarize_counts_late_heatups():
    s = summarize([100.0, 200.0, None, 50.0], [140.0, 190.0, 120.0, 50.0])
    assert s["n"] == 3
    assert s["bias"] == pytest.approx((-40 + 10 + 0) / 3)
    assert s["mae"] == pytest.approx(50 / 3)
    assert s["late30_share"] == pytest.approx(1 / 3)


def test_summarize_empty():
    s = summarize([None], [10.0])
    assert s["n"] == 0


def test_heatup_targets_on_synthetic_room():
    run = generate(radiator_room(seed=1), days=14)
    ups = heatup_targets(ring_from(run))
    assert len(ups) >= 10
    assert all(u.actual_min > 0 and u.target_c > u.t0_c + 0.5 for u in ups)


def test_open_loop_errors_persistence_and_perfect_predictor():
    ring = ring_from(generate(radiator_room(seed=1), days=14))
    perfect = open_loop_errors(lambda k, n: ring.indoor[k + n], ring)
    assert perfect[("coast", 3)]["n"] > 0
    assert perfect[("coast", 3)]["mae"] == pytest.approx(0.0)
    assert ("coast_persist", 3) in perfect and ("heat_persist", 24) in perfect
    assert perfect[("coast_persist", 3)]["mae"] > 0


def test_frozen_baseline_is_importable_and_distinct():
    import baseline_v05

    import rtm_core

    assert baseline_v05.__file__ != rtm_core.__file__
    assert hasattr(baseline_v05, "RCThermalModel")
