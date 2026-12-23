"""Migration of v0.5 model states (versions 1–4) to the v1 state (version 5).

Pure functions, no I/O (spec §3.8): :func:`migrate_state_v4` (model state) and
:func:`migrate_store_v1` (a whole v0.5 Store document: store 1.1–1.3, fixtures of every
historical version in ``tests/fixtures``).

v0.5 state → v1 state:

1. every complete hour of the stored 5-minute grid (all of it, up to 30 days) is rolled
   up into archive rows flagged ``F_LEGACY`` (emitter lag unknown, so the archive
   windows recompute ``q`` from ``u_mean`` at fit time); the grid's last 14 days become
   the fine ring. The fit never uses an archive hour the ring covers, and the ring's
   own roll-up later replaces those legacy hours. The pending raw samples are kept;
2. ``episode_errors`` (``[ts, predicted, measured, duty]``) become legacy episode-log
   entries;
3. the v0.5 parameters are mapped to the new form until the first refit, so entities
   never go unknown: ``b_o = b·(1 − w)``, ``k_n = b·w`` (with the ``"neighbor"`` term
   when ``w > 0``), ``c`` clipped to ±0.5 K/h, ``τ_h = 0``, ``d`` as stored; the fit is
   due at once (``last_fit_ts`` cleared). A zone fitted without outdoor data
   (``use_outdoor=False``) keeps its preheat: ``c / b`` becomes the seasonal outdoor
   constant and ``c = 0`` (status ``no_outdoor``).
"""

from __future__ import annotations

import copy
import math
from typing import Any

from .archive import HourlyArchive
from .episodes import Episode, EpisodeLog
from .estimate import C_MAX
from .features import nan_array
from .model import RING_DAYS
from .ring import FineRing
from .rollup import rollup
from .types import F_LEGACY, ZoneParams

V05_STATE_VERSIONS = (1, 2, 3, 4)
STATE_VERSION = 5  # rtm_core.model.STATE_VERSION (not imported: model imports this module)
V05_STORE_VERSION = 1
MAIN_SCHEMA = 2
ARCHIVE_SCHEMA = 1


class UnsupportedStateError(ValueError):
    """A document this code cannot migrate: a store major or a model state version that
    is newer than it knows (written by a later release), or not a store document. The
    caller must keep the file untouched (downgrade guard, Review Focus 5)."""


def _legacy_params(params: Any) -> ZoneParams | None:
    if not isinstance(params, dict):
        return None
    try:
        a, b, c = float(params["a"]), float(params["b"]), float(params["c"])
        d = float(params.get("d_minutes", 0.0))
        w = float(params.get("neighbor_weight", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (a, b, c, d, w)):
        return None
    w = min(1.0, max(0.0, w))
    reliable = _legacy_bool(params.get("reliable", True))
    if not _legacy_bool(params.get("use_outdoor", True)):
        c = 0.0  # its c / b becomes the seasonal outdoor constant (_seasonal_constant)
    return ZoneParams(
        a=max(0.0, a),
        b_o=max(0.0, b * (1.0 - w)),
        k_n=max(0.0, b * w),
        c=min(C_MAX, max(-C_MAX, c)),
        s=0.0,
        a1=0.0,
        tau_h_min=0.0,
        d_min=int(round(max(0.0, d))),
        terms=("neighbor",) if w > 0 else (),
        reliable=reliable,
        reason=None if reliable else "implausible",
    )


def _legacy_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "0", "no", "")
    return bool(v)


def _seasonal_constant(params: Any) -> float | None:
    """A v0.5 zone fitted without outdoor data (``use_outdoor=False``) learnt
    ``dT/dt = a·u − b·T + c``: the same balance as a constant outdoor ``c / b`` with
    ``c = 0`` (spec §3.5: seasonal constant)."""
    if not isinstance(params, dict) or _legacy_bool(params.get("use_outdoor", True)):
        return None
    try:
        b, c = float(params["b"]), float(params["c"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(b) and math.isfinite(c)) or b <= 0:
        return None
    return c / b


def _legacy_episodes(rows: Any) -> EpisodeLog:
    log = EpisodeLog()
    for row in rows if isinstance(rows, list) else []:
        try:
            ts, pred, meas, duty = (float(v) for v in row[:4])
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(ts) and pred > 0 and meas > 0):
            continue
        log.add(Episode(int(ts), meas, pred, None, None, None, None, duty, legacy=True))
    return log


def migrate_state_v4(state: dict[str, Any]) -> dict[str, Any]:
    """A v1 (version 5) state dict from a v0.5 model state (versions 1–4).

    Raises ``ValueError`` for anything that is not a v0.5 state. Broken parts degrade
    (an unreadable grid gives an empty ring, broken episode rows are skipped) instead of
    failing the load.
    """
    if not isinstance(state, dict) or state.get("version") not in V05_STATE_VERSIONS:
        version = state.get("version") if isinstance(state, dict) else None
        raise UnsupportedStateError(f"not a v0.5 model state (version {version!r})")
    ring: FineRing | None = None
    try:
        grid = state.get("grid")
        if isinstance(grid, dict):
            ring = FineRing.from_dict(grid)
    except (KeyError, TypeError, ValueError):
        ring = None
    archive_rows = []
    ring_dict = None
    last_outdoor: float | None = None  # no outdoor value in the grid: none known
    if ring is not None and ring.start_ts is not None and len(ring):
        end = ring.end_ts or ring.start_ts
        u = nan_array(ring.effort)
        try:
            rows = rollup(ring, u, None, math.floor(end / 3600.0) * 3600.0, u, None)
        except ValueError:  # grid start off the step grid: nothing to keep
            rows = []
        archive_rows = [r._replace(flags=r.flags | F_LEGACY) for r in rows]
        cut = math.floor((end - RING_DAYS * 86400.0) / 3600.0) * 3600.0
        if ring.start_ts < cut:
            ring.trim_before(cut)
        ring_dict = ring.to_dict()
        for k in range(len(ring) - 1, -1, -1):
            if ring.outdoor[k] is not None or ring.weather[k] is not None:
                last_outdoor = ring.ts(k)
                break
    archive = HourlyArchive()
    archive.extend(archive_rows)
    params = _legacy_params(state.get("params"))
    p_dict = None
    if params is not None:
        p_dict = params._asdict()
        p_dict["terms"] = list(params.terms)
        p_dict["dropped_inputs"] = []
        p_dict["selection"] = []
    out_ref = state.get("outdoor_ref")
    return {
        "version": STATE_VERSION,
        "model": "ib",
        "migrated_from": int(state["version"]),
        "config": state.get("config") or {},
        "ring": ring_dict,
        "pending": [list(r) for r in state.get("pending") or [] if isinstance(r, list)],
        "last_sample_ts": state.get("last_sample_ts"),
        "last_outdoor_ts": last_outdoor,
        "archive": archive.to_dict(),
        "params": p_dict,
        "last_good": p_dict if params is not None and params.reliable else None,
        "params_fit_ts": state.get("last_fit_ts"),
        "history": [],
        "last_fit_ts": None,  # refit at once
        "data_end_at_fit": None,
        "outdoor_ref": float(out_ref) if isinstance(out_ref, (int, float)) else None,
        "seasonal_outdoor_c": _seasonal_constant(state.get("params")),
        "episodes": _legacy_episodes(state.get("episode_errors")).to_list(),
        "summary": {"status": "migrated", "from_version": int(state["version"])},
    }


def migrate_store_v1(doc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``(main_v2, archive_v1, backup)`` from a v0.5 Store document.

    ``doc`` is the whole Store file (``{"version": 1, "minor_version": 1–3, "key",
    "data"}``); it is not modified. Returned:

    * ``main_v2`` — the data of the main store v2.1: the zone's store keys (``last_fit``,
      ``bootstrapped``, ``inputs``, ``history_merged`` (0 for store 1.1), ``latch``
      (unchanged, ``None`` before store 1.3) and any other key kept), ``schema`` 2, the
      model state version 5 *without* its archive, and ``backfill_end_ts`` (the grid
      start: the long-term statistics back-fill covers the days before it, spec §3.8
      step 5; ``None`` without a grid);
    * ``archive_v1`` — the data of the archive store v1: ``{"schema": 1, "archive": …}``
      (``HourlyArchive.to_dict()``; ``ZoneModel.from_dict`` reads the main model state
      with this ``archive`` key added);
    * ``backup`` — a deep copy of the untouched v1 document, for the ``v1_backup``
      store (a downgrade can restore it; migrating it again gives the same result).

    Raises :class:`UnsupportedStateError` for a store major other than 1 (a newer
    document must never be overwritten) or a model state newer than v0.5's. A model
    state v0.5 itself could not read (no dict, version < 1) gives ``model: None`` (v0.5
    started such a zone afresh too); the backup keeps it.
    """
    if not isinstance(doc, dict) or not isinstance(doc.get("data"), dict):
        raise UnsupportedStateError("not a store document")
    if doc.get("version") != V05_STORE_VERSION:
        raise UnsupportedStateError(f"store version {doc.get('version')!r} is not 1")
    backup = copy.deepcopy(doc)
    data = copy.deepcopy(doc["data"])
    old_model = data.get("model")
    state: dict[str, Any] | None = None
    archive: dict[str, Any] = HourlyArchive().to_dict()
    backfill_end: float | None = None
    version = old_model.get("version") if isinstance(old_model, dict) else None
    if isinstance(version, int) and not isinstance(version, bool) and version > 4:
        raise UnsupportedStateError(f"model state version {version} is newer than v0.5")
    if version in V05_STATE_VERSIONS:
        assert isinstance(old_model, dict)
        state = migrate_state_v4(old_model)
        archive = state.pop("archive")
        grid = old_model.get("grid")
        start = grid.get("start_ts") if isinstance(grid, dict) else None
        if isinstance(start, (int, float)) and math.isfinite(start):
            backfill_end = float(start)
    main = {
        **data,
        "schema": MAIN_SCHEMA,
        "model": state,
        "history_merged": data.get("history_merged", 0),
        "latch": data.get("latch"),
        "backfill_end_ts": backfill_end,
    }
    return main, {"schema": ARCHIVE_SCHEMA, "archive": archive}, backup


__all__ = ["UnsupportedStateError", "migrate_state_v4", "migrate_store_v1"]
