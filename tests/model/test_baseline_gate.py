"""Regression gate: v0.5 preheat accuracy on the synthetic rooms (rolling protocol).

``pytest tests/model/test_baseline_gate.py --update-baseline`` rewrites
``baseline_v05.json``; without the flag the numbers must match the committed file (1 %).
Synthetic data only. Regenerate the baseline only with the reason stated in the commit
message: changes to synthetic.py, grid.py or ModelConfig move the v0.5 numbers.
"""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

import pytest
from baseline_v05 import ModelConfig, RCThermalModel

from rtm_core import synthetic as syn
from rtm_core.evaluate import evaluate_model, evaluate_open_loop

BASELINE = Path(__file__).with_name("baseline_v05.json")
# 6-h open-loop coasting error of v0.5 (rolling protocol), added in Task 3.4 for the v1
# acceptance test: ``-k open_loop --update-baseline`` rewrites only this file
BASELINE_OPEN_LOOP = Path(__file__).with_name("baseline_v05_open_loop.json")
OPEN_LOOP_H = 6
SCENARIOS = {
    "radiator_room": syn.radiator_room,
    "slow_radiator_room": syn.slow_radiator_room,
    "underfloor_room": syn.underfloor_room,
    "trv_room": syn.trv_room,
    # the other synthetic rooms, added in Task 3.4 fix round 1 (the v1 acceptance covers
    # every scenario of synthetic.py); the four above kept their numbers
    "fast_radiator_room": syn.fast_radiator_room,
    "no_outdoor_room": syn.no_outdoor_room,
    "trv_eco_comfort_room": syn.trv_eco_comfort_room,
    "trv_cycling_room": syn.trv_cycling_room,
}
SEEDS = (1, 2, 3)
DAYS = 30
CASES = [(name, seed) for name in SCENARIOS for seed in SEEDS]


def _baseline_model() -> RCThermalModel:
    return RCThermalModel(ModelConfig())


@cache
def _evaluate(name: str, seed: int) -> dict:
    run = syn.generate(SCENARIOS[name](seed=seed), DAYS)
    return evaluate_model(_baseline_model, run, "rolling")


@cache
def _evaluate_open_loop(name: str, seed: int) -> dict:
    run = syn.generate(SCENARIOS[name](seed=seed), DAYS)
    return evaluate_open_loop(_baseline_model, run, OPEN_LOOP_H)


def _compare(stored: dict, current: dict) -> None:
    assert stored.keys() == current.keys()
    for key, cur in current.items():
        assert stored[key].keys() == cur.keys(), key
        for metric, value in cur.items():
            old = stored[key][metric]
            if value is None or old is None or isinstance(value, str):
                assert value == old, (key, metric)
            else:
                assert value == pytest.approx(old, rel=0.01, abs=1e-6), (key, metric)


@pytest.mark.parametrize(("name", "seed"), CASES)
def test_baseline_has_finite_mae(name, seed):
    res = _evaluate(name, seed)
    assert res["n"] > 0
    assert math.isfinite(res["mae"])


def test_baseline_matches_committed_numbers(request):
    current = {f"{name}/{seed}": _evaluate(name, seed) for name, seed in CASES}
    if request.config.getoption("--update-baseline", default=False):
        BASELINE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return
    assert BASELINE.exists(), "run pytest tests/model/test_baseline_gate.py --update-baseline"
    _compare(json.loads(BASELINE.read_text()), current)


def test_baseline_open_loop_matches_committed_numbers(request):
    current = {f"{name}/{seed}": _evaluate_open_loop(name, seed) for name, seed in CASES}
    if request.config.getoption("--update-baseline", default=False):
        BASELINE_OPEN_LOOP.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return
    assert BASELINE_OPEN_LOOP.exists(), "run with -k open_loop --update-baseline"
    for name, res in current.items():
        if name.startswith("trv_eco_comfort_room/"):
            # the eco setpoint keeps the valve heating every night: no 6-h coast exists
            assert res["n"] == 0
            continue
        assert res["n"] > 0 and math.isfinite(res["rmse"])
    _compare(json.loads(BASELINE_OPEN_LOOP.read_text()), current)
