"""v0.5 model states (versions 1–4) load into the v1 facade (``migrate_state_v4``).

The v0.5 states are produced by the frozen v0.5.0 core (``baseline_v05``) on synthetic
data: no real user data.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path

import baseline_v05
import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.archive import HourlyArchive
from rtm_core.migrate import (
    UnsupportedStateError,
    migrate_state_v4,
    migrate_store_v1,
    upgrade_store_v1,
)
from rtm_core.ring import dt_of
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
    # ring: the last 14 days; the whole 20-day grid rolled up as legacy archive hours
    # (spec §3.8 step 2; the fit never uses an archive hour the ring covers)
    m = ZoneModel.from_dict(old, ModelConfig())
    assert len(m.ring) <= 14 * 288 + 12
    rows = m.archive.rows()
    assert 19 * 24 <= len(rows) <= 20 * 24
    assert all(r.flags & F_LEGACY for r in rows)
    # episode_errors → legacy log entries
    assert len(m.log) == len(old["episode_errors"]) > 0
    assert all(ep.legacy for ep in m.log.entries)


def test_migrated_model_predicts_before_and_after_its_refit():
    old = _state()
    m = ZoneModel.from_dict(old, ModelConfig())
    now = m.ring.end_ts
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


# -- store fixtures of every v0.5 version (Task 4.1) -----------------------------------

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
COMBOS = [(minor, state) for minor in (1, 2, 3) for state in (1, 2, 3, 4)]


@cache
def _fixture_text(minor: int, state: int) -> str:
    return (FIXTURES / f"store_v1_{minor}_state_{state}.json").read_text(encoding="utf-8")


def _fixture(minor: int, state: int) -> dict:
    return json.loads(_fixture_text(minor, state))


def _joined(main: dict, archive: dict) -> dict:
    """The model state as ZoneModel.from_dict reads it: main store + archive store."""
    return {**main["model"], "archive": archive["archive"]}


def _grid_days(state: dict) -> float:
    return len(state["grid"]["indoor_c100"]) * state["grid"]["step_minutes"] / 1440.0


@pytest.mark.parametrize(("minor", "state"), COMBOS)
def test_store_fixture_migrates(minor, state):
    doc = _fixture(minor, state)
    assert doc["version"] == 1 and doc["minor_version"] == minor
    old_model = doc["data"]["model"]
    assert old_model["version"] == state
    main, archive, backup = migrate_store_v1(doc)
    # the input is untouched; the backup is the untouched v1 document
    assert json.dumps(doc) == json.dumps(_fixture(minor, state))
    assert backup == _fixture(minor, state) and backup is not doc
    # the main document keeps the zone's store state
    assert main["schema"] == 2
    for key in ("last_fit", "bootstrapped", "inputs"):
        assert main[key] == doc["data"][key]
    assert main["history_merged"] == doc["data"].get("history_merged", 0)
    assert json.dumps(main["latch"]) == json.dumps(doc["data"].get("latch"))  # byte for byte
    if minor >= 3:
        assert main["latch"] is not None
    assert "archive" not in main["model"]  # it has its own store
    # the model loads, the whole grid is in the archive, the ring is its last 14 days
    joined = _joined(main, archive)
    m = ZoneModel.from_dict(joined, ModelConfig.from_mapping(joined["config"]))
    rows = m.archive.rows()
    assert len(rows) >= 24 * (_grid_days(old_model) - 1)
    assert all(r.flags & F_LEGACY for r in rows)
    assert len(m.ring) <= 14 * 288 + 12
    # the first refresh predicts like v0.5 did for the same call
    v05 = baseline_v05.RCThermalModel.from_dict(
        copy.deepcopy(old_model), baseline_v05.ModelConfig(**old_model["config"])
    )
    now = dt_of(m.ring.end_ts)
    outdoor = None if state == 3 else 5.0
    old_est = v05.preheat(now, 17.0, 21.0, outdoor)
    est = m.preheat(now, 17.0, 21.0, outdoor)
    assert old_est.minutes is not None and old_est.minutes > 0
    assert est.minutes is not None
    assert est.minutes == pytest.approx(old_est.minutes, rel=0.25)


@pytest.mark.parametrize(("minor", "state"), [(1, 1), (3, 4)])
def test_migration_is_deterministic_and_the_backup_migrates_again(minor, state):
    """Review Focus 5 (pure part): the backup met by v1 again gives the same documents."""
    first = migrate_store_v1(_fixture(minor, state))
    again = migrate_store_v1(first[2])
    assert json.dumps(again) == json.dumps(first)


def test_v05_code_does_not_misread_a_migrated_model():
    """Review Focus 5: v0.5 code meeting a v2 main document refuses its model state
    (version 5) instead of loading it as one of its own."""
    main, _, _ = migrate_store_v1(_fixture(3, 4))
    with pytest.raises(ValueError):
        baseline_v05.RCThermalModel.from_dict(main["model"], baseline_v05.ModelConfig())


def test_a_store_without_a_model_migrates():
    doc = _fixture(3, 1)
    doc["data"]["model"] = None
    main, archive, backup = migrate_store_v1(doc)
    assert main["model"] is None and backup["data"]["model"] is None
    assert archive["archive"] == HourlyArchive().to_dict()


@pytest.mark.parametrize("model", ["garbage", {"version": 0}, {"grid": {}}])
def test_an_unreadable_v05_model_starts_afresh(model):
    doc = _fixture(2, 1)
    doc["data"]["model"] = model
    main, archive, backup = migrate_store_v1(doc)
    assert main["model"] is None and backup["data"]["model"] == model
    assert main["bootstrapped"] is True and archive["archive"] == HourlyArchive().to_dict()


@pytest.mark.parametrize("version", [2, 3])
def test_a_newer_store_document_is_unsupported(version):
    doc = _fixture(3, 4)
    doc["version"] = version
    with pytest.raises(UnsupportedStateError):
        migrate_store_v1(doc)


def test_a_future_model_state_is_unsupported():
    doc = _fixture(3, 4)
    for version in (5, 6):
        doc["data"]["model"]["version"] = version
        with pytest.raises(UnsupportedStateError):
            migrate_store_v1(doc)
    with pytest.raises(UnsupportedStateError):
        migrate_state_v4({"version": 6})
    assert issubclass(UnsupportedStateError, ValueError)  # ZoneModel.from_dict callers
    from rtm_core import migrate, model

    assert migrate.STATE_VERSION == model.STATE_VERSION


# -- Task 4.2 carry-overs -------------------------------------------------------------


@pytest.mark.parametrize("version", [True, False, "6", "5", "4", 6.0, 4.0, 5.5])
def test_an_odd_or_future_model_version_raises_instead_of_starting_afresh(version):
    """Ledger (4.1 minor 1/2): a non-int, bool or numeric-string model version is not a
    v0.5 state that v0.5 could not read: it may be a newer release's, so it must raise
    (downgrade guard) instead of giving ``model: None``."""
    doc = _fixture(3, 4)
    doc["data"]["model"]["version"] = version
    with pytest.raises(UnsupportedStateError):
        migrate_store_v1(doc)


@pytest.mark.parametrize("version", [True, "1", 1.0, "2", 2.0, None])
def test_an_odd_store_version_raises(version):
    doc = _fixture(3, 4)
    doc["version"] = version
    with pytest.raises(UnsupportedStateError):
        migrate_store_v1(doc)


@pytest.mark.parametrize("state", [1, 2, 3, 4])
def test_the_v05_parameters_are_mapped(state):
    """Ledger (4.1 minor 3): ``b_o = b(1−w)``, ``k_n = b·w``, ``τ_h = 0``, ``d`` as
    stored; a ``use_outdoor=False`` zone gets ``c = 0`` and the seasonal constant
    ``c / b``."""
    doc = _fixture(3, state)
    old = doc["data"]["model"]["params"]
    main, _, _ = migrate_store_v1(doc)
    p = main["model"]["params"]
    w = old.get("neighbor_weight", 0.0)
    assert p["a"] == pytest.approx(old["a"])
    assert p["b_o"] == pytest.approx(old["b"] * (1 - w))
    assert p["k_n"] == pytest.approx(old["b"] * w)
    assert p["tau_h_min"] == 0.0 and p["d_min"] == round(old["d_minutes"])
    assert p["reliable"] is True and p["reason"] is None
    assert ("neighbor" in p["terms"]) == (w > 0)
    seasonal = main["model"]["seasonal_outdoor_c"]
    if old["use_outdoor"]:
        assert p["c"] == pytest.approx(old["c"]) and seasonal is None
    else:
        assert state in (2, 3)
        assert p["c"] == 0.0
        assert seasonal == pytest.approx(old["c"] / old["b"])


# -- downgrade, then upgrade again (Review Focus 5, ledger 4.1 concern 1) ------------


def _v05_overwrite(doc: dict, model: dict | None = None) -> dict:
    """What v0.5 writes after meeting a v2 main store: a 1.3 document with an empty (or
    freshly bootstrapped) model."""
    out = copy.deepcopy(doc)
    out["minor_version"] = 3
    out["data"]["model"] = model
    out["data"]["latch"] = None
    return out


def _fresh_v05_model(days: int) -> dict:
    run = syn.generate(syn.radiator_room(), days, windows=False)
    m = baseline_v05.RCThermalModel(baseline_v05.ModelConfig(history_days=float(days)))
    m.load_history(run.samples, replace=True)
    return m.to_dict()


def test_upgrade_without_backup_is_the_plain_migration():
    doc = _fixture(3, 1)
    main, archive, backup = upgrade_store_v1(doc, None, None)
    assert (main, archive, backup) == migrate_store_v1(doc)


@pytest.mark.parametrize("fresh", ["empty", "short"])
def test_an_empty_or_fresh_v05_main_prefers_the_backup(fresh):
    backup = _fixture(3, 1)
    v1_main, v1_archive, _ = migrate_store_v1(backup)
    # v1 ran for a while: its archive store has one hour the backup never had
    arch = HourlyArchive.from_dict(v1_archive["archive"])
    last = arch.rows()[-1]
    arch.append(last._replace(ts=last.ts + 3600, flags=0))
    stored_archive = {"schema": 1, "archive": arch.to_dict()}
    model = None if fresh == "empty" else _fresh_v05_model(3)
    main_doc = _v05_overwrite(backup, model)
    main, archive, to_write = upgrade_store_v1(main_doc, copy.deepcopy(backup), stored_archive)
    assert to_write is None  # the existing backup is kept as it is
    expect_main, _, _ = migrate_store_v1(backup)
    assert main["model"] == expect_main["model"]  # the backup's data, not the empty one
    assert main["history_merged"] == 0  # the recorder history since the downgrade is merged
    assert main["latch"] is None  # the newer document's latch
    rows = HourlyArchive.from_dict(archive["archive"]).rows()
    ts = [r.ts for r in rows]
    assert ts == sorted(set(ts))
    assert last.ts + 3600 in ts  # nothing v1 archived is lost
    assert len(rows) >= len(arch)


def test_a_v05_main_that_kept_learning_wins_and_becomes_the_backup():
    old_backup = _v05_overwrite(_fixture(3, 1), _fresh_v05_model(3))  # a 3-day grid
    newer = _fixture(3, 4)  # a full 16-day grid written by v0.5 after the downgrade
    newer["key"] = old_backup["key"]
    main, archive, to_write = upgrade_store_v1(
        copy.deepcopy(newer), old_backup, {"schema": 1, "archive": HourlyArchive().to_dict()}
    )
    assert to_write == newer  # the new backup: the newer v1 document
    expect, expect_archive, _ = migrate_store_v1(newer)
    assert main == expect and archive == expect_archive


def test_the_upgrade_is_idempotent():
    """A crash between writing the backup and the main store: the next start migrates
    the same v1 document again, now with the backup it wrote, and gets the same result."""
    doc = _fixture(2, 4)
    first = upgrade_store_v1(copy.deepcopy(doc), None, None)
    again = upgrade_store_v1(copy.deepcopy(doc), first[2], first[1])
    assert again[0] == first[0] and again[1] == first[1]


def test_a_broken_backup_is_ignored():
    doc = _fixture(3, 2)
    for bad in ("garbage", {"version": 1, "data": "x"}, {"version": 3, "data": {}}):
        main, _, to_write = upgrade_store_v1(copy.deepcopy(doc), bad, None)
        assert main == migrate_store_v1(doc)[0] and to_write == doc


# -- Task 4.2 fix round 1 ---------------------------------------------------------------


def test_a_missing_main_store_upgrades_from_the_backup():
    """Fix round 1 (I1): the main store is gone (deleted, lost) but the v1 backup and
    the archive store exist: the zone comes back from the backup, the archive keeps
    every hour, the backup is kept as it is."""
    backup = _fixture(3, 1)
    _, v1_archive, _ = migrate_store_v1(backup)
    arch = HourlyArchive.from_dict(v1_archive["archive"])
    last = arch.rows()[-1]
    arch.append(last._replace(ts=last.ts + 3600, flags=0))
    stored = {"schema": 1, "archive": arch.to_dict()}
    main, archive, to_write = upgrade_store_v1(None, copy.deepcopy(backup), stored)
    assert to_write is None
    assert main["model"] == migrate_store_v1(backup)[0]["model"]
    assert main["history_merged"] == 0
    assert last.ts + 3600 in [r.ts for r in HourlyArchive.from_dict(archive["archive"]).rows()]
    with pytest.raises(UnsupportedStateError):
        upgrade_store_v1(None, None, None)


def test_a_winning_main_does_not_replace_a_backup_with_more_episodes():
    """Fix round 1 (M4): the main wins on grid rows, but the existing backup holds more
    v0.5 episodes (heat-up history a re-downgrade could restore): the backup is kept."""
    old_backup = _v05_overwrite(_fixture(3, 4), _fresh_v05_model(3))
    old_backup["data"]["model"]["episode_errors"] = [[1.7e9 + i, 30.0, 35.0, 1.0] for i in range(9)]
    newer = _fixture(3, 1)
    newer["data"]["model"]["episode_errors"] = newer["data"]["model"].get("episode_errors", [])[:2]
    main, _, to_write = upgrade_store_v1(copy.deepcopy(newer), copy.deepcopy(old_backup), None)
    assert to_write is None  # the richer backup stays
    assert main == migrate_store_v1(newer)[0]  # the zone's data is still the newer main
    # with fewer episodes in the backup it is replaced as before
    old_backup["data"]["model"]["episode_errors"] = []
    _, _, to_write = upgrade_store_v1(copy.deepcopy(newer), old_backup, None)
    assert to_write == newer


# -- Task 4.3 (routed from the 4.2 re-review) ---------------------------------------------


def test_a_zone_restored_from_the_backup_without_a_main_has_no_latch():
    """Without a main document the only latch is the backup's, armed for an arrival
    that is long past: the restored zone starts unlatched."""
    backup = _fixture(3, 1)
    assert backup["data"]["latch"] is not None
    main, _, _ = upgrade_store_v1(None, copy.deepcopy(backup), None)
    assert main["latch"] is None


@pytest.mark.parametrize(("minor", "state"), [(m, s) for m in (1, 2, 3) for s in (1, 2, 3, 4)])
def test_every_fixture_ring_starts_on_the_step_grid(minor, state):
    """Ledger (Task 1.3 → 4.3): the roll-up refuses a ring that starts off the 5-minute
    grid (it would keep nothing); every migrated v0.5 ring starts on it and rolls up."""
    main, _, _ = migrate_store_v1(_fixture(minor, state))
    model = ZoneModel.from_dict(main["model"], ModelConfig())
    ring = model._ring
    if ring.start_ts is None:
        return
    assert ring.start_ts % 300 == 0
    assert model.roll_up() > 0 or not ring.valid_indoor_count()
