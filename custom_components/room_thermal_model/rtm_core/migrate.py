"""Migration of v0.5 model states (versions 1–4) to the v1 state (version 5).

Pure functions, no I/O (spec §3.8). Task 3.4 needs :func:`migrate_state_v4` so that
:meth:`rtm_core.model.ZoneModel.from_dict` loads v0.5 states; Task 4.1 adds the store
migration (``migrate_store_v1``) and the fixtures of every historical version.

v0.5 state → v1 state:

1. the stored 5-minute grid becomes the fine ring (its last 14 days); the hours before
   are rolled up into archive rows flagged ``F_LEGACY`` (emitter lag unknown, so the
   archive windows recompute ``q`` from ``u_mean`` at fit time); the pending raw samples
   are kept;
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
    if not isinstance(state, dict) or state.get("version") not in (1, 2, 3, 4):
        raise ValueError("not a v0.5 model state")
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
        cut = math.floor((end - RING_DAYS * 86400.0) / 3600.0) * 3600.0
        if ring.start_ts < cut:
            u = nan_array(ring.effort)
            try:
                rows = rollup(ring, u, None, cut, u, None)
            except ValueError:  # grid start off the step grid: nothing to keep
                rows = []
            archive_rows = [r._replace(flags=r.flags | F_LEGACY) for r in rows]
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
        "version": 5,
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


__all__ = ["migrate_state_v4"]
