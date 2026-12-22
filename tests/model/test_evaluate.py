from __future__ import annotations

import pytest
from ring_helpers import ring_from

from rtm_core.evaluate import heatup_targets, open_loop_errors, summarize
from rtm_core.grid import Grid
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
    assert perfect[("heat", 3)]["n"] > 0
    assert perfect[("coast", 3)]["mae"] == pytest.approx(0.0)
    assert ("coast_persist", 3) in perfect and ("heat_persist", 24) in perfect
    assert perfect[("coast_persist", 3)]["mae"] > 0


def test_frozen_baseline_is_importable_and_distinct():
    import baseline_v05

    import rtm_core

    assert baseline_v05.__file__ != rtm_core.__file__
    assert hasattr(baseline_v05, "RCThermalModel")


def test_open_loop_rejects_fractional_horizons():
    ring = ring_from(generate(radiator_room(seed=1), days=3))
    with pytest.raises(ValueError, match="horizon"):
        open_loop_errors(lambda k, n: None, ring, horizons_h=(1.5,))
    assert ("coast", 2) in open_loop_errors(lambda k, n: None, ring, horizons_h=(2.0,))


def _ring(
    n: int, on: list[tuple[int, int]], slope: float, setpoint: float = 22.0, start: float = 18.0
) -> Grid:
    """5-min ring: indoor rises ``slope`` K/row from row 0 of the first run; ``on`` = row spans."""
    first = on[0][0]
    effort: list[float | None] = [0.0] * n
    for a, b in on:
        for k in range(a, b + 1):
            effort[k] = 1.0
    indoor: list[float | None] = [start + slope * max(0, k - first) for k in range(n)]
    return Grid(
        step_minutes=5.0,
        start_ts=0.0,
        indoor=indoor,
        outdoor=[5.0] * n,
        effort=effort,
        excluded=[False] * n,
        setpoint=[setpoint] * n,
    )


def test_heatup_targets_interpolated_minutes():
    # 20 idle rows, heating rows 20..29, +0.25 K/row; setpoint 20 -> target 19.7
    ups = heatup_targets(_ring(46, [(20, 29)], 0.25, setpoint=20.0))
    assert len(ups) == 1
    u = ups[0]
    assert (u.k0, u.t0_c) == (20, 18.0)
    assert u.target_c == pytest.approx(19.7)
    # crossing between row 6 (19.5) and 7 (19.75): (6 + 0.8) rows * 5 min
    assert u.actual_min == pytest.approx(34.0)


def test_heatup_targets_merges_pauses_up_to_three_rows():
    # pause of 3 rows (25..27): one run 20..34; window to 34 + 6 rows -> top 23 -> target 21.7
    ups = heatup_targets(_ring(50, [(20, 24), (28, 34)], 0.25))
    assert len(ups) == 1
    assert ups[0].target_c == pytest.approx(21.7)
    assert ups[0].actual_min == pytest.approx(74.0)


def test_heatup_targets_splits_on_four_row_pause():
    # pause of 4 rows (25..28): the first run ends at 24 -> top 20.5 -> target 20.2; the
    # second run has only 4 idle rows before it and is not a heat-up
    ups = heatup_targets(_ring(50, [(20, 24), (29, 34)], 0.25))
    assert len(ups) == 1
    assert ups[0].target_c == pytest.approx(20.2)
    assert ups[0].actual_min == pytest.approx(44.0)


def test_heatup_targets_needs_twelve_idle_rows():
    assert heatup_targets(_ring(40, [(11, 20)], 0.25)) == []
    assert len(heatup_targets(_ring(40, [(12, 21)], 0.25))) == 1


def test_heatup_targets_skips_rise_below_point_eight_kelvin():
    # 0.04 K/row over 10 + 6 rows = 0.6 K
    assert heatup_targets(_ring(46, [(20, 29)], 0.04)) == []


@pytest.mark.parametrize("protocol", ["rolling", "block"])
def test_evaluate_model_protocols(protocol):
    from baseline_v05 import ModelConfig, RCThermalModel

    from rtm_core.evaluate import evaluate_model

    run = generate(radiator_room(seed=1), days=24)
    res = evaluate_model(lambda: RCThermalModel(ModelConfig()), run, protocol)
    assert res["protocol"] == protocol and res["n"] > 0 and res["mae"] < 60
    with pytest.raises(ValueError):
        evaluate_model(lambda: RCThermalModel(ModelConfig()), run, "other")  # type: ignore[arg-type]
