"""v0.5 model states (versions 1–4) load into the v1 facade (``migrate_state_v4``).

The v0.5 states are produced by the frozen v0.5.0 core (``baseline_v05``) on synthetic
data: no real user data.
"""

from __future__ import annotations

import copy
from functools import cache

import baseline_v05
import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.migrate import migrate_state_v4
from rtm_core.types import F_LEGACY


@cache
def _v05_state() -> dict:
    run = syn.generate(syn.radiator_room(), 20, windows=False)
    m = baseline_v05.RCThermalModel(baseline_v05.ModelConfig(history_days=20.0))
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    return m.to_dict()


def _state() -> dict:
    return copy.deepcopy(_v05_state())


def test_v4_state_maps_parameters_ring_archive_and_episodes():
    old = _state()
    assert old["version"] == 4
    p_old = old["params"]
    new = migrate_state_v4(old)
    assert new["version"] == 5 and new["model"] == "ib" and new["migrated_from"] == 4
    p = new["params"]
    w = p_old.get("neighbor_weight", 0.0)
    assert p["a"] == pytest.approx(p_old["a"])
    assert p["b_o"] == pytest.approx(p_old["b"] * (1 - w))
    assert p["k_n"] == pytest.approx(p_old["b"] * w)
    assert abs(p["c"]) <= 0.5
    assert p["d_min"] == round(p_old["d_minutes"]) and p["tau_h_min"] == 0.0
    assert new["last_fit_ts"] is None  # the refit is due at once
    # ring: the last 14 days; the 6 days before it rolled up as legacy archive hours
    m = ZoneModel.from_dict(old, ModelConfig())
    assert len(m.ring) <= 14 * 288 + 12
    rows = m.archive.rows()
    assert 5 * 24 <= len(rows) <= 6 * 24 + 1
    assert all(r.flags & F_LEGACY for r in rows)
    # episode_errors → legacy log entries
    assert len(m.log) == len(old["episode_errors"]) > 0
    assert all(ep.legacy for ep in m.log.entries)


def test_migrated_model_predicts_before_and_after_its_refit():
    old = _state()
    m = ZoneModel.from_dict(old, ModelConfig())
    now = m.ring.end_ts
    from rtm_core.ring import dt_of

    est = m.preheat(dt_of(now), 17.0, 21.0, 5.0)
    assert est.reachable and est.minutes > 0  # the mapped v0.5 parameters until the refit
    assert m.fit_due(dt_of(now))
    s = m.fit(dt_of(now))
    assert s["status"] == "ok" and m.zone_params().reliable
    spec = syn.radiator_room()
    assert m.zone_params().a == pytest.approx(spec.a, rel=0.1)
    # a refit does not drop the legacy episodes; v1 ones join them
    assert any(ep.legacy for ep in m.log.entries)
    again = ZoneModel.from_dict(m.to_dict(), ModelConfig())
    assert again.to_dict() == m.to_dict()
    assert again.preheat(dt_of(now), 17.0, 21.0, 5.0) == m.preheat(dt_of(now), 17.0, 21.0, 5.0)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_older_v05_states_load(version):
    old = _state()
    old["version"] = version
    if version <= 3:  # no neighbour column, no weight
        old["grid"] = {k: v for k, v in old["grid"].items() if k != "neighbor_c100"}
        old["params"] = {k: v for k, v in old["params"].items() if k != "neighbor_weight"}
        old["pending"] = [row[:6] for row in old["pending"]]
    if version <= 2:
        old.pop("episode_errors", None)
    m = ZoneModel.from_dict(old, ModelConfig())
    assert m.zone_params() is not None and m.zone_params().k_n == 0.0
    assert len(m.ring) > 0
    if version <= 2:
        assert len(m.log) == 0


def test_broken_parts_degrade_instead_of_failing():
    old = _state()
    old["grid"] = {"garbage": True}
    old["params"] = {"a": "x"}
    old["episode_errors"] = [["bad"], [1.0, 2.0, 3.0, 1.0], None]
    m = ZoneModel.from_dict(old, ModelConfig())
    assert len(m.ring) == 0 and m.zone_params() is None and len(m.log) == 1
    with pytest.raises(ValueError):
        migrate_state_v4({"version": 5})
    with pytest.raises(ValueError):
        ZoneModel.from_dict({"version": 0}, ModelConfig())


def test_v05_model_config_keys_are_filtered():
    """Ledger 30: a stored v0.5 ``config`` with unknown keys builds a ModelConfig."""
    cfg = _state()["config"]
    cfg = {**cfg, "unknown_future_key": 1, "use_lead_v2": True}
    mc = ModelConfig.from_mapping(cfg)
    assert mc.step_minutes == 5.0 and mc.emitter_type == "radiator"
    assert ModelConfig.from_mapping({"emitter_type": "floor"}).preheat_cap_minutes == 720
    assert ModelConfig.from_mapping(None) == ModelConfig()


def test_pending_rows_survive():
    old = _state()
    assert old["pending"]
    m = ZoneModel.from_dict(old, ModelConfig())
    assert len(m._pending) == len(old["pending"])
    assert m._pending[-1][0] == pytest.approx(old["pending"][-1][0])
