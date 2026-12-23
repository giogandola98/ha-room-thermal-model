"""Merged heating runs, the heat-up detector and history merging."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.episodes import detect_heatups, heat_runs, heating_runs
from rtm_core.grid import Grid


def _grid(indoor, effort, setpoint=None, outdoor=10.0):
    n = len(indoor)
    sp = list(setpoint) if setpoint is not None else [None] * n
    return Grid(5.0, 0.0, list(indoor), [outdoor] * n, list(effort), [False] * n, sp)


def _paused_episode(pause_rows: int):
    """Idle hour, 40 min heating, a pause, 40 min heating, idle (0.1 K per heating row)."""
    effort = [0.0] * 12 + [1.0] * 8 + [0.0] * pause_rows + [1.0] * 8 + [0.0] * 30
    indoor = []
    t = 18.0
    for e in effort:
        indoor.append(round(t, 3))
        t += 0.1 if e else -0.005
    return indoor, effort


@pytest.mark.parametrize("pause_rows", [1, 2])  # 5 and 10 min
def test_short_pauses_are_one_episode(pause_rows):
    indoor, effort = _paused_episode(pause_rows)
    g = _grid(indoor, effort)
    assert len(heating_runs(g)) == 2
    assert len(heat_runs(g)) == 1
    ups = detect_heatups(g)
    assert len(ups) == 1  # one heat-up across the pause
    assert ups[0].k0 == 12


def test_long_pause_splits_the_episode():
    indoor, effort = _paused_episode(6)  # 30 min
    g = _grid(indoor, effort)
    assert len(heat_runs(g)) == 2


def test_small_rises_are_not_heat_ups():
    """A heat-up must lift the room by ≥ 0.8 K (spec §3.6)."""
    effort = [0.0] * 12 + [1.0] * 10 + [0.0] * 30
    indoor = [18.0] * 12 + [18.0 + 0.06 * i for i in range(10)] + [18.6] * 30
    assert detect_heatups(_grid(indoor, effort)) == []
    indoor = [18.0] * 12 + [18.0 + 0.12 * i for i in range(10)] + [19.2] * 30
    ups = detect_heatups(_grid(indoor, effort))
    assert len(ups) == 1 and ups[0].target_c == pytest.approx(18.9)


# -- grid merging -------------------------------------------------------------------------
def test_merged_fills_missing_setpoint_and_outdoor():
    live = Grid(5.0, 0.0, [20.0, 20.1, 20.2], [None, 5.0, None], [0.0] * 3, [False] * 3)
    live.setpoint = [None, None, 21.0]
    hist = Grid(5.0, 300.0, [19.0, 19.5, 19.9], [6.0, 6.5, 7.0], [1.0] * 3, [False] * 3)
    hist.setpoint = [18.0, 18.5, None]
    m = hist.merged(live)  # history wins where it has indoor
    assert m.start_ts == 0.0 and len(m) == 4
    assert m.indoor == [20.0, 19.0, 19.5, 19.9]
    assert m.setpoint == [None, 18.0, 18.5, None]
    assert m.outdoor == [None, 6.0, 6.5, 7.0]
    m2 = live.merged(hist)  # live wins, but takes the missing values from history
    assert m2.indoor == [20.0, 20.1, 20.2, 19.9]
    assert m2.setpoint == [None, 18.0, 21.0, None]
    assert m2.outdoor == [None, 5.0, 6.5, 7.0]


def test_history_merge_keeps_older_data_and_history_wins():
    run = syn.generate(syn.radiator_room(), 12, windows=False, disturbances=False)
    stored = [replace(s, setpoint_c=None) for s in run.samples]  # old data: no setpoint
    model = ZoneModel(ModelConfig())
    model.load_history(stored, replace=True)
    days_before = len(model.ring) * 5 / 1440
    cutoff = run.samples[-1].ts - timedelta(days=5)
    recorder = [s for s in run.samples if s.ts >= cutoff]  # 5 days with setpoint
    model.load_history(recorder)  # retrain default: merge
    grid = model.ring
    assert len(grid) * 5 / 1440 == pytest.approx(days_before, abs=0.01)  # 12 days kept
    k_cut = int((cutoff.timestamp() - grid.start_ts) // grid.step_s) + 1
    assert all(v is None for v in grid.setpoint[: k_cut - 1])
    recent = grid.setpoint[k_cut:]
    assert sum(v is not None for v in recent) >= 0.99 * len(recent)

    model.load_history(recorder, replace=True)  # old behaviour on request
    assert len(model.ring) * 5 / 1440 == pytest.approx(5, abs=0.1)


def test_reset_parameters_keeps_data():
    run = syn.generate(syn.radiator_room(), 4, windows=False)
    model = ZoneModel(ModelConfig())
    model.load_history(run.samples, replace=True)
    model.fit(run.samples[-1].ts)
    rows = len(model.ring)
    model.reset_parameters()
    assert model.parameters() is None
    assert len(model.ring) == rows
    assert model.fit_due(run.samples[-1].ts)


def test_one_heat_run_rule_bridges_unknown_rows_only_inside_heating(monkeypatch):
    """Phase 3 review M1: the heat-up detector and ineffective_mask use one merger,
    :func:`heat_runs`: pauses up to 15 min between heating rows are bridged whether the
    pause rows are idle or unknown (a dropout inside a climb is still the climb); unknown
    rows at a run's edges are not heating."""
    import rtm_core.features as features

    effort = [0.0] * 12 + [1.0] * 8 + [None, None] + [1.0] * 8 + [None] * 3 + [0.0] * 20
    g = _grid([18.0] * len(effort), effort)
    assert heat_runs(g) == [(12, 29)]
    calls = []
    monkeypatch.setattr(features, "heat_runs", lambda grid: calls.append(1) or heat_runs(grid))
    features.ineffective_mask(g)
    assert calls
