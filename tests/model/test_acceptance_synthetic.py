"""v1 acceptance on the synthetic rooms (Task 3.4): ``ZoneModel`` against the stored v0.5
baseline, rolling protocol, seeds 1–3.

- heat-up MAE ≤ the v0.5 MAE × 1.10 (``baseline_v05.json``);
- 6-h open-loop coasting RMSE ≤ the v0.5 RMSE × 1.10 (``baseline_v05_open_loop.json``);
- radiator room: heat-up ``rel_mae`` ≤ 0.12.

The scenarios are the ones with a stored v0.5 baseline (see the gate test).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest
from test_baseline_gate import CASES, DAYS, OPEN_LOOP_H, SCENARIOS

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.evaluate import evaluate_model, evaluate_open_loop

HERE = Path(__file__).parent
MARGIN = 1.10
RADIATOR_REL_MAE = 0.12
EMITTER = {"underfloor_room": "floor"}  # the emitter type the user configures


def _factory(name: str):
    cfg = ModelConfig(emitter_type=EMITTER.get(name, "radiator"))
    return lambda: ZoneModel(cfg)


@cache
def _run(name: str, seed: int) -> syn.SyntheticRun:
    return syn.generate(SCENARIOS[name](seed=seed), DAYS)


@cache
def _stored(file: str) -> dict:
    return json.loads((HERE / file).read_text())


@pytest.mark.parametrize(("name", "seed"), CASES)
def test_v1_heat_up_mae_is_within_ten_percent_of_v05(name, seed):
    res = evaluate_model(_factory(name), _run(name, seed), "rolling")
    base = _stored("baseline_v05.json")[f"{name}/{seed}"]
    assert res["n"] > 0
    assert res["mae"] <= base["mae"] * MARGIN, (res, base["mae"])
    if name == "radiator_room":
        assert res["rel_mae"] <= RADIATOR_REL_MAE, res


@pytest.mark.parametrize(("name", "seed"), CASES)
def test_v1_six_hour_open_loop_rmse_is_within_ten_percent_of_v05(name, seed):
    res = evaluate_open_loop(_factory(name), _run(name, seed), OPEN_LOOP_H)
    base = _stored("baseline_v05_open_loop.json")[f"{name}/{seed}"]
    assert res["n"] > 0
    assert res["rmse"] <= base["rmse"] * MARGIN, (res, base["rmse"])
