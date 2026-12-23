"""v1 acceptance on the synthetic rooms (Task 3.4): ``ZoneModel`` against the stored v0.5
baseline, rolling protocol, seeds 1–3.

Bound of every case: ``max(1.10 × v0.5, 1.05 × oracle)``. The oracle is the same metric,
scored on the same protocol and inputs by the room's true synthetic parameters
(:class:`_Oracle`). A model that recovers the truth must not fail because v0.5's bias
happened to help (fast_radiator_room seed 1: v0.5 4.77, oracle 6.68, v1 6.69 min).
The oracle bound only applies to rooms the a/b/c/d oracle describes: no valve band
(``trv_band_k == 0``) and no burner cycling (``burner_duty == 1``); the others use
1.10 × v0.5 only. Each test prints the bound that applied.

- heat-up MAE (``baseline_v05.json``);
- 6-h open-loop coasting RMSE (``baseline_v05_open_loop.json``);
- radiator room: heat-up ``rel_mae`` ≤ 0.12.

Every scenario of ``synthetic.py`` (the gate test stores their v0.5 baseline).
``trv_eco_comfort_room`` has no 6-h coast in 30 days (the eco setpoint keeps the valve
heating every night): neither model has an origin to score there. Without an outdoor
reading (no_outdoor_room) the oracle has no input and only the v0.5 bound applies.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from test_baseline_gate import CASES, DAYS, OPEN_LOOP_H, SCENARIOS

from rtm_core import ModelConfig, PreheatEstimate, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.evaluate import evaluate_model, evaluate_open_loop

HERE = Path(__file__).parent
MARGIN = 1.10
RADIATOR_REL_MAE = 0.12
EMITTER = {"underfloor_room": "floor"}  # the emitter type the user configures


ORACLE_MARGIN = 1.05


class _Oracle:
    """The room's true parameters (``a, b, c, d`` of the spec) with the models' inputs:
    full heat from the start after the dead time, the outdoor reading (preheat) or the
    hourly forecast (coast) held / interpolated; no fit, no history."""

    def __init__(self, spec: syn.RoomSpec) -> None:
        self.spec = spec

    def load_history(self, samples, replace: bool = False) -> None:
        pass

    def fit(self, now) -> dict:
        return {}

    def add_sample(self, sample) -> None:
        pass

    def preheat(self, now, start_c, target_c, outdoor_c=None, *args, **kwargs):
        m = None
        if outdoor_c is not None:
            m = syn.true_preheat_minutes(self.spec, start_c, target_c, outdoor_c)
        return PreheatEstimate(m, m is not None, target_c, start_c, outdoor_c, None)

    def coast(self, now, start_c, minutes, outdoor_c=None, forecast=(), *args, **kwargs):
        pts = [(p.ts.timestamp(), p.outdoor_c) for p in forecast if p.outdoor_c is not None]
        if not pts and outdoor_c is None:
            return None
        if not pts:
            pts = [(now.timestamp(), outdoor_c)]
        xs = np.array([t for t, _ in pts], dtype=float)
        ys = np.array([v for _, v in pts], dtype=float)
        t0 = now.timestamp()
        return syn.true_coast(
            self.spec, start_c, minutes, lambda m: float(np.interp(t0 + 60.0 * m, xs, ys))
        )


def _oracle_describes(spec: syn.RoomSpec) -> bool:
    """Whether the a/b/c/d oracle is the room's physics (no valve band, no burner
    cycling)."""
    return spec.trv_band_k == 0 and spec.burner_duty == 1


@cache
def _oracle(kind: str, name: str, seed: int) -> dict:
    spec = SCENARIOS[name](seed=seed)
    if not _oracle_describes(spec):
        return {"mae": None, "rmse": None}
    if kind == "mae":
        return evaluate_model(lambda: _Oracle(spec), _run(name, seed), "rolling")
    return evaluate_open_loop(lambda: _Oracle(spec), _run(name, seed), OPEN_LOOP_H)


def _bound(v05: float, oracle: float | None) -> tuple[float, str]:
    """``max(1.10 × v0.5, 1.05 × oracle)`` and which of the two applied."""
    b05 = v05 * MARGIN
    if oracle is None or oracle * ORACLE_MARGIN <= b05:
        return b05, f"1.10 x v0.5 ({v05:.3f})"
    return oracle * ORACLE_MARGIN, f"1.05 x oracle ({oracle:.3f})"


def _factory(name: str):
    cfg = ModelConfig(emitter_type=EMITTER.get(name, "radiator"))
    return lambda: ZoneModel(cfg)


@cache
def _run(name: str, seed: int) -> syn.SyntheticRun:
    return syn.generate(SCENARIOS[name](seed=seed), DAYS)


@cache
def _stored(file: str) -> dict:
    return json.loads((HERE / file).read_text())


def test_every_synthetic_room_is_covered():
    assert {name.removesuffix("_room") for name in SCENARIOS} == set(syn.ROOMS)


@pytest.mark.parametrize(("name", "seed"), CASES)
def test_v1_heat_up_mae_is_within_the_acceptance_bound(name, seed):
    res = evaluate_model(_factory(name), _run(name, seed), "rolling")
    base = _stored("baseline_v05.json")[f"{name}/{seed}"]
    assert res["n"] > 0
    # as many heat-ups scored as v0.5 (a lower MAE on fewer heat-ups proves nothing)
    assert res["n"] >= base["n"], (res["n"], base["n"])
    bound, which = _bound(base["mae"], _oracle("mae", name, seed)["mae"])
    print(
        f"\n{name}/{seed} MAE {res['mae']:.3f} <= {bound:.3f}: {which}; n {res['n']}/"
        f"{base['n']}, late30 {res['late30_share']:.2f} (v0.5 {base['late30_share']:.2f})"
    )
    assert res["mae"] <= bound, (res, which)
    if name == "radiator_room":
        assert res["rel_mae"] <= RADIATOR_REL_MAE, res


@pytest.mark.parametrize(("name", "seed"), CASES)
def test_v1_six_hour_open_loop_rmse_is_within_the_acceptance_bound(name, seed):
    res = evaluate_open_loop(_factory(name), _run(name, seed), OPEN_LOOP_H)
    base = _stored("baseline_v05_open_loop.json")[f"{name}/{seed}"]
    if base["n"] == 0:  # no coast origin in the run (trv_eco_comfort_room)
        assert res["n"] == 0, res
        return
    assert res["n"] > 0
    assert res["n"] >= base["n"], (res["n"], base["n"])
    bound, which = _bound(base["rmse"], _oracle("rmse", name, seed)["rmse"])
    print(f"\n{name}/{seed} RMSE {res['rmse']:.3f} <= {bound:.3f}: {which}")
    assert res["rmse"] <= bound, (res, which)


def test_the_oracle_bound_is_only_for_rooms_the_oracle_describes():
    """The a/b/c/d oracle has no valve band and no burner cycling: rooms with either
    use 1.10 × v0.5 only."""
    for name in ("trv_room", "trv_cycling_room", "trv_eco_comfort_room"):
        assert _oracle("mae", name, 1)["mae"] is None, name
        assert _oracle("rmse", name, 1)["rmse"] is None, name
    assert _oracle("mae", "fast_radiator_room", 1)["mae"] is not None
