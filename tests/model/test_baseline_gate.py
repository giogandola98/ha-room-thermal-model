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
from rtm_core.evaluate import evaluate_model

BASELINE = Path(__file__).with_name("baseline_v05.json")
SCENARIOS = {
    "radiator_room": syn.radiator_room,
    "slow_radiator_room": syn.slow_radiator_room,
    "underfloor_room": syn.underfloor_room,
    "trv_room": syn.trv_room,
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
    stored = json.loads(BASELINE.read_text())
    assert stored.keys() == current.keys()
    for key, cur in current.items():
        assert stored[key].keys() == cur.keys(), key
        for metric, value in cur.items():
            old = stored[key][metric]
            if value is None or old is None or isinstance(value, str):
                assert value == old, (key, metric)
            else:
                assert value == pytest.approx(old, rel=0.01, abs=1e-6), (key, metric)
