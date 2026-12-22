"""Coupling with the neighbouring rooms (environment = (1 − w)·Tout + w·Tn)."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from functools import cache

import pytest

from rtm_core import ModelConfig, RCThermalModel, Sample
from rtm_core.grid import Grid, resample
from rtm_core.model import blend_grid

START = datetime(2026, 1, 5, tzinfo=UTC)
A, B_OUT, C, DEAD_STEPS = 2.0, 0.02, 0.0, 2


def _simulate(k_neighbor: float, days: float = 14.0, seed: int = 3) -> list[Sample]:
    """A room heated twice a day, losing heat outdoors (b) and to its neighbours (k).

    The neighbours follow their own schedule (warm in the evening), the outdoor air a daily
    cycle plus slow weather fronts; sensors report on a 0.05 K quantum every 5 minutes.
    """
    rng = random.Random(seed)
    step_h = 1.0 / 60.0
    temp = 18.0
    efforts: list[float] = []
    samples: list[Sample] = []
    for minute in range(int(days * 1440)):
        ts = START + timedelta(minutes=minute)
        hour = minute / 60.0
        day_h = hour % 24.0
        outdoor = 6.0 + 4.0 * math.sin(2 * math.pi * (day_h - 9.0) / 24.0)
        outdoor += 3.0 * math.sin(2 * math.pi * hour / (24.0 * 4.3))
        neighbor = 19.0 + 2.0 * math.sin(2 * math.pi * (day_h - 14.0) / 24.0)
        neighbor += 1.0 * math.sin(2 * math.pi * hour / (24.0 * 2.7))
        heating = (6.0 <= day_h < 8.0) or (17.0 <= day_h < 19.5)
        effort = 1.0 if heating and temp < 21.5 else 0.0
        efforts.append(effort)
        u = efforts[minute - DEAD_STEPS * 5] if minute >= DEAD_STEPS * 5 else 0.0
        temp += step_h * (A * u - B_OUT * (temp - outdoor) - k_neighbor * (temp - neighbor) + C)
        if minute % 5 == 0:
            noisy = temp + rng.gauss(0.0, 0.02)
            samples.append(
                Sample(
                    ts=ts,
                    indoor_c=round(noisy / 0.05) * 0.05,
                    outdoor_c=round(outdoor, 1),
                    effort=effort,
                    neighbor_c=round(neighbor, 2),
                )
            )
    return samples


@cache
def _trained(k_neighbor: float) -> dict:
    samples = _simulate(k_neighbor)
    model = RCThermalModel(ModelConfig())
    model.load_history(samples, replace=True)
    model.fit(samples[-1].ts)
    return model.to_dict()


def _model(k_neighbor: float) -> RCThermalModel:
    return RCThermalModel.from_dict(_trained(k_neighbor), ModelConfig())


def test_strong_coupling_is_learnt():
    model = _model(0.06)
    summary = model.last_fit_summary()
    true_w = 0.06 / (0.06 + B_OUT)
    assert summary["neighbor_weight"] == pytest.approx(true_w, abs=0.2)
    assert summary["neighbor_search"]
    params = model.parameters()
    assert params is not None and params.neighbor_weight > 0.4
    # total loss rate b' = b + k
    assert params.loss_rate_per_h == pytest.approx(B_OUT + 0.06, rel=0.35)


def test_no_coupling_keeps_weight_small():
    model = _model(0.0)
    assert model.last_fit_summary()["neighbor_weight"] <= 0.2
    # the strong-coupling weight would make the 4-h forecasts much worse
    scores = model.last_fit_summary()["neighbor_search"]
    assert scores["0.9"] > 2 * scores["0.0"]


def test_predictions_use_current_neighbor():
    model = _model(0.06)
    now = START + timedelta(days=14)
    warm = model.coast(now, 20.0, 240.0, 5.0)
    w = model.parameters().neighbor_weight  # type: ignore[union-attr]
    # a colder neighbourhood cools the room faster
    model.add_sample(Sample(now, 20.0, 5.0, 0.0, neighbor_c=15.0))
    cold = model.coast(now, 20.0, 240.0, 5.0)
    assert warm is not None and cold is not None
    assert cold < warm
    est = model.preheat(now, 18.0, 20.0, 5.0)
    assert est.reason["neighbor_weight"] == w
    assert est.reason["neighbor_c"] == 15.0
    # outdoor_used_c stays the outdoor temperature, not the blended environment
    assert est.outdoor_used_c == pytest.approx(5.0)
    hold = model.hold_cost(20.0, 5.0)
    assert hold is not None


def test_no_neighbor_value_means_no_prediction():
    model = _model(0.06)
    model._grid.neighbor = [None] * len(model._grid)
    model._pending = []
    model._neighbor_ref = None
    now = START + timedelta(days=14)
    est = model.preheat(now, 18.0, 20.0, 5.0)
    assert est.minutes is None
    assert est.reason["status"] == "no_neighbor"
    assert model.hold_cost(20.0, 5.0) is None


def test_neighbor_column_round_trip_and_old_snapshots():
    model = _model(0.06)
    data = model.to_dict()
    assert data["version"] == 4
    assert any(v is not None for v in data["grid"]["neighbor_c100"])
    again = RCThermalModel.from_dict(data, ModelConfig())
    assert again._grid.neighbor == model._grid.neighbor
    assert again.parameters() == model.parameters()
    # a v3 snapshot: no neighbour column, no weight, 6-field pending rows
    old = dict(data)
    old["version"] = 3
    old["grid"] = {k: v for k, v in data["grid"].items() if k != "neighbor_c100"}
    old["params"] = {k: v for k, v in data["params"].items() if k != "neighbor_weight"}
    old["pending"] = [row[:6] for row in data["pending"]]
    restored = RCThermalModel.from_dict(old, ModelConfig())
    assert all(v is None for v in restored._grid.neighbor)
    assert restored.parameters().neighbor_weight == 0.0  # type: ignore[union-attr]


def test_grid_neighbor_column():
    samples = _simulate(0.0, days=1.0)
    grid = resample(samples, 5.0, 15.0, 180.0)
    assert len(grid.neighbor) == len(grid)
    assert grid.neighbor[10] is not None
    head = grid.head(20)
    assert head.neighbor == grid.neighbor[:20]
    other = Grid(
        5.0,
        grid.start_ts,
        list(grid.indoor),
        list(grid.outdoor),
        list(grid.effort),
        list(grid.excluded),
    )
    assert other.neighbor == [None] * len(grid)
    merged = other.merged(grid)  # the winning rows lack the neighbour: taken from grid
    assert merged.neighbor == grid.neighbor
    grid.trim_before(grid.ts(5))
    assert len(grid.neighbor) == len(grid.indoor)


def test_blend_grid():
    grid = Grid(5.0, 0.0, [20.0, 20.0, 20.0], [0.0, 10.0, None], [0.0] * 3, [False] * 3)
    grid.neighbor = [20.0, None, 20.0]
    assert blend_grid(grid, 0.0) is grid
    assert blend_grid(grid, 0.0, require_neighbor=True).outdoor == [0.0, None, None]
    assert blend_grid(grid, 0.5).outdoor == [10.0, None, None]
    assert grid.outdoor == [0.0, 10.0, None]  # the source grid is untouched


def test_drop_outdoor_and_fill_neighbor():
    model = _model(0.0)
    grid = model._grid
    cut = grid.ts(100)
    before = sum(1 for v in grid.outdoor[:100] if v is not None)
    cleared = model.drop_outdoor(cut, lambda ts: int(ts / 3600) % 2 == 0)
    assert 0 < cleared < before
    assert all(grid.outdoor[k] is None for k in range(100) if int(grid.ts(k) / 3600) % 2 == 1)
    assert grid.outdoor[100] is not None  # rows from the cut on are untouched
    grid.neighbor = [None] * len(grid)
    t0 = grid.ts(0)
    points = [(t0 - 1800.0, 18.0), (t0 + 1800.0, 20.0), (t0 + 3 * 3600.0, 21.0)]
    filled = model.fill_neighbor(points, grid.ts(30))
    assert filled == 6  # only the first gap (≤ 2 h) is bridged: rows 0-5
    assert grid.neighbor[0] == pytest.approx(19.0)
    assert grid.neighbor[6] is None
    assert grid.neighbor[30] is None


def test_sun_elevation():
    from rtm_core.sun import elevation_deg

    noon = datetime(2026, 6, 21, 11, 22, tzinfo=UTC).timestamp()  # solar noon at 10° E
    assert elevation_deg(noon, 45.0, 10.0) == pytest.approx(68.4, abs=1.0)
    midnight = datetime(2026, 12, 21, 23, 0, tzinfo=UTC).timestamp()
    assert elevation_deg(midnight, 45.0, 10.0) < -60.0
