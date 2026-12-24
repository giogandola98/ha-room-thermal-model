"""Diagnostics support.

The dump carries what a bug report or ``scripts/replay/replay_eval.py`` needs: the entry,
the inputs, the live zone result, the stored model (``model``, without the archive) and
the hourly archive next to it (``archive``), plus the v1 sections read from the model
(``structure``, ``rejected_terms``, ``rolling_origin``, ``episodes``, ``archive_coverage``,
``house``, ``solar_check``, ``window_mask``) and the outdoor calibration / heat-signal
adapter. No location data is ever written (the site is not stored with the model).

:func:`anonymize` (the ``export_diagnostics`` field ``anonymize``) replaces every entity
id, the zone name, the friendly names and the home's name with neutral placeholders and
drops anything that holds the latitude or longitude, and the archive's solar column (with
the timestamps it would place the home); the data the replay needs is kept.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from .coordinator import RTMConfigEntry, RTMCoordinator
from .rtm_core.evaluate import skill, summarize
from .rtm_core.model import ZoneModel
from .rtm_core.types import F_BACKFILL

RECENT_EPISODES = 20  # the last heat-ups listed in ``episodes`` (all are in ``model``)
_ARCHIVE_COLS = ("out_sensor", "out_weather", "nb_mean", "setpoint", "u_mean", "sun", "cloud")


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: RTMConfigEntry
) -> dict[str, Any]:
    """Return diagnostics for one zone (nothing sensitive: no location data)."""
    return await async_build_diagnostics(hass, entry)


async def async_build_diagnostics(
    hass: HomeAssistant, entry: RTMConfigEntry, anonymize_ids: bool = False
) -> dict[str, Any]:
    """The diagnostics of one zone; ``anonymize_ids``: see :func:`anonymize`."""
    coordinator = entry.runtime_data
    sections = await coordinator._async_model_job(_v1_sections, coordinator)
    diag = {**_base(hass, entry), **sections}
    if anonymize_ids:
        diag = anonymize(hass, entry, diag)
    return diag


def _base(hass: HomeAssistant, entry: RTMConfigEntry) -> dict[str, Any]:
    coordinator = entry.runtime_data
    data = coordinator.data
    forecast = coordinator.forecast.cache if coordinator.forecast else None
    zone: dict[str, Any] | None = None
    if data is not None:
        zone = {
            "updated_at": data.updated_at,
            "indoor_c": data.indoor_c,
            "outdoor_c": data.outdoor_c,
            "effort": data.effort,
            "target_c": data.target_c,
            "target_source": data.target_source,
            "status": data.status,
            "preheat": asdict(data.preheat) if data.preheat else None,
            "parameters": asdict(data.parameters) if data.parameters else None,
            "quality": asdict(data.quality),
            "forecast_used": data.forecast_used,
            "arrival": data.arrival,
            "preheat_start": data.preheat_start,
            "coast_c": data.coast_c,
            "model_status": data.model_status,
            "status_reasons": list(data.status_reasons),
            "missing_inputs": list(data.missing_inputs),
            "heat_signal": data.heat_signal,
            "window_suspected": data.window_suspected,
            "scenario_requested": data.scenario_requested,
            "coast_band_c": [data.coast_low_c, data.coast_high_c],
            "with_preheat_c": data.with_preheat_c,
        }
    archive_doc = coordinator.archive_snapshot
    return {
        "entry": {
            "title": entry.title,
            "data": dict(entry.data),
            "options": dict(entry.options),
        },
        "inputs": {
            entity_id: (
                {"state": state.state, "attributes": dict(state.attributes)}
                if (state := hass.states.get(entity_id)) is not None
                else None
            )
            for entity_id in coordinator.inputs.all_entities
        },
        "model_config": asdict(coordinator.model_config),
        "adapter": coordinator.adapters.adapter.name if coordinator.adapters.adapter else None,
        # the outdoor calibration's results only (its daily sums would hint at the
        # longitude: no location data here)
        "outdoor_calibration": {
            "offset_k": coordinator.outdoor_cal.offset,
            "sun_excess_k": coordinator.outdoor_cal.sun_excess_k,
            "exposed": coordinator.outdoor_cal.exposed,
            "sun_issue": coordinator.outdoor_cal.sun_issue,
        },
        "bootstrapped": coordinator.bootstrapped,
        "bootstrapping": coordinator.bootstrapping,
        "last_fit": coordinator.last_fit,
        "last_fit_summary": coordinator.last_fit_summary,
        "forecast": (
            {
                "type": forecast.forecast_type,
                "fetched_at": forecast.fetched_at,
                "points": len(forecast.points),
                "first": asdict(forecast.points[0]) if forecast.points else None,
                "error": forecast.error,
            }
            if forecast
            else None
        ),
        "zone": zone,
        "model": coordinator.snapshot,
        # the archive store document as last saved (its compact columnar form)
        "archive": archive_doc.get("archive") if isinstance(archive_doc, dict) else None,
    }


# ----- v1 sections (executor, under the model lock) ----------------------------------
def _v1_sections(coordinator: RTMCoordinator) -> dict[str, Any]:
    model = coordinator.model
    if not isinstance(model, ZoneModel):
        return {
            k: None
            for k in (
                "structure",
                "rolling_origin",
                "episodes",
                "archive_coverage",
                "house",
                "solar_check",
                "window_mask",
            )
        } | {"rejected_terms": []}
    summary = model.last_fit_summary()
    p = model.zone_params()
    terms = list(p.terms) if p is not None else list(summary.get("terms") or [])
    selection = summary.get("selection") or {}
    rolling = dict(summary.get("rolling") or {})
    if rolling:
        rolling["skill"] = skill(rolling)
    return {
        "structure": _structure(model, summary, p, terms),
        "rejected_terms": [{"term": t, "gain": g} for t, g in selection.items() if t not in terms],
        "rolling_origin": rolling or None,
        "episodes": _episodes(model, summary),
        "archive_coverage": _archive_coverage(model),
        "house": summary.get("house"),
        "solar_check": _solar_check(model),
        "window_mask": _window_mask(model, summary),
    }


def _structure(
    model: ZoneModel, summary: dict[str, Any], p: Any, terms: list[str]
) -> dict[str, Any]:
    published = None
    if p is not None:
        published = {
            k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in p._asdict().items()
            if k != "selection"
        }
    return {
        "model": summary.get("model"),
        "status": summary.get("model_status"),
        "emitter": summary.get("emitter") or model.config.emitter_type,
        "lag": summary.get("lag")
        or ({"tau_h_min": p.tau_h_min, "d_min": p.d_min} if p is not None else {}),
        "terms": terms,
        "fit_terms": list(summary.get("terms") or []),
        "dropped_inputs": list(summary.get("dropped_inputs") or []),
        "selection": summary.get("selection") or {},
        "params": summary.get("params") or {},
        "published": published,
        "reliable": summary.get("reliable"),
        "reason": summary.get("reason"),
        "outdoor_mode": model.config.outdoor_mode,
        "outdoor_used": summary.get("outdoor_mode"),
        "window_direction": model.config.window_direction,
        "quantum_k": summary.get("quantum_k"),
        "measured_dead_time_min": summary.get("measured_dead_time_min"),
        "fit_seconds": summary.get("fit_seconds"),
    }


def _episodes(model: ZoneModel, summary: dict[str, Any]) -> dict[str, Any]:
    entries = list(model.log.entries)
    scored = [ep for ep in entries if ep.ratio is not None]
    regret = summarize([ep.predicted_min for ep in scored], [ep.actual_min for ep in scored])
    return {
        "count": len(entries),
        "legacy": sum(1 for ep in entries if ep.legacy),
        "calibration": summary.get("calibration"),
        "p80_coverage": model.quality().p80_coverage,
        # the live predictions logged with each heat-up: predicted - actual minutes
        "regret": regret,
        "recent": [ep.to_list() for ep in entries[-RECENT_EPISODES:]],
    }


def _iso(ts: float | None) -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts, UTC).isoformat()


def _archive_coverage(model: ZoneModel) -> dict[str, Any]:
    cols = model.archive.columns()
    ts = cols.get("ts", np.empty(0))
    n = len(ts)
    flags = cols.get("flags", np.empty(0, dtype=np.int64))
    columns = {
        c: (round(float(np.isfinite(cols[c]).mean()), 3) if n and c in cols else None)
        for c in _ARCHIVE_COLS
    }
    return {
        "hours": n,
        "first": _iso(float(ts[0])) if n else None,
        "last": _iso(float(ts[-1])) if n else None,
        "span_days": round((float(ts[-1]) - float(ts[0])) / 86400.0 + 1 / 24, 2) if n else 0.0,
        "backfilled_hours": int(np.count_nonzero(flags & F_BACKFILL)) if n else 0,
        "by_month": model.archive.coverage_by_month(),
        "columns": columns,  # share of hours with a value
    }


def _solar_check(model: ZoneModel) -> dict[str, Any] | None:
    check = getattr(model, "_solar_check", None)  # (ts, gain, window direction)
    if not check:
        return None
    ts, gain, key = check
    return {
        "checked_at": _iso(ts),
        "gain": None if gain is None or not math.isfinite(gain) else round(gain, 4),
        "window_direction": key,
    }


def _runs(mask: np.ndarray) -> int:
    if not mask.size:
        return 0
    m = mask.astype(np.int8)
    return int(m[0] + np.count_nonzero(np.diff(m) == 1))


def _window_mask(model: ZoneModel, summary: dict[str, Any]) -> dict[str, Any]:
    """The open-window mask a fit would use now on the ring: the sensor's flags and the
    rows the detector adds (``features.window_mask`` with the published parameters)."""
    ring = model.ring.snapshot()
    sensor = np.asarray(ring.window, dtype=bool)
    masked = sensor
    if len(ring):
        prep = model._flag_windows(ring)  # marks the snapshot's copy only
        if prep is not None:
            masked = np.asarray(prep.window, dtype=bool)
    return {
        "rows": len(ring),
        "sensor_rows": int(sensor.sum()),
        "masked_rows": int(masked.sum()),
        "detected_rows": int((masked & ~sensor).sum()),
        "events": _runs(masked),
        "fit_windows": summary.get("n_windows"),
        "suspected_now": model.window_suspected(),
    }


# ----- anonymisation ------------------------------------------------------------------
_ENTITY_RE = re.compile(r"\b([a-z_]+)\.([a-z0-9_]+)\b")
_DATA_KEYS = ("model", "archive")
_LOCATION_KEYS = {"latitude", "longitude", "lat", "lon", "lng", "location", "gps"}


def _sensitive(hass: HomeAssistant, entry: RTMConfigEntry, doc: Any) -> tuple[dict, list, set]:
    coordinator = entry.runtime_data
    registry = er.async_get(hass)
    ids: set[str] = set(coordinator.inputs.all_entities)
    ids |= {e.entity_id for e in er.async_entries_for_config_entry(registry, entry.entry_id)}
    known = ids | set(hass.states.async_entity_ids()) | set(registry.entities)
    domains = {i.split(".", 1)[0] for i in known}
    # entity ids written anywhere in the dump (an attribute naming a linked entity)
    for item in _strings(doc):
        for m in _ENTITY_RE.finditer(item):
            if m.group(1) in domains:
                ids.add(m.group(0))
    mapping: dict[str, str] = {}
    for n, eid in enumerate(sorted(ids), start=1):
        mapping[eid] = f"{eid.split('.', 1)[0]}.entity_{n}"
    names: set[str] = {entry.title, coordinator.zone_name, hass.config.location_name or ""}
    for eid in ids:
        state = hass.states.get(eid)
        if state is not None and (fn := state.attributes.get("friendly_name")):
            names.add(str(fn))
        reg = registry.async_get(eid)
        if reg is not None:
            names |= {str(x) for x in (reg.name, reg.original_name) if x}
    slugs = {re.sub(r"[^a-z0-9]+", "_", n.lower()).strip("_") for n in names}
    words = sorted({n for n in names | slugs if n and len(n) >= 3}, key=len, reverse=True)
    numbers = {float(v) for v in (hass.config.latitude, hass.config.longitude) if v is not None}
    return mapping, words, numbers


def _strings(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                yield k
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def anonymize(hass: HomeAssistant, entry: RTMConfigEntry, diag: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``diag`` without entity ids, zone / friendly / home names or location.

    Entity ids become ``<domain>.entity_<n>`` (the same id the same placeholder
    everywhere), names (and their slugs, as in the entity ids) ``"redacted"``; keys that
    name a location and numbers equal to the home's latitude or longitude are dropped, as
    is the archive's solar column (with the timestamps it places the home)."""
    doc = copy.deepcopy(diag)
    mapping, words, numbers = _sensitive(hass, entry, doc)
    patterns = [re.compile(re.escape(w), re.IGNORECASE) for w in words]
    ids = sorted(mapping, key=len, reverse=True)
    lowered = {w.lower() for w in words}

    def walk_keys(d: dict[str, Any]):
        return ((k, v) for k, v in d.items() if k.lower() not in _LOCATION_KEYS)

    def ids_in(s: str) -> str:
        for eid in ids:
            if eid in s:
                s = s.replace(eid, mapping[eid])
        return s

    def text(s: str) -> str:
        s = ids_in(s)
        for pat in patterns:
            s = pat.sub("redacted", s)
        return s

    def key(k: Any) -> Any:
        if not isinstance(k, str):
            return k
        k = ids_in(k)
        return "redacted" if k.lower() in lowered else k

    def located(v: float) -> bool:
        return any(math.isclose(v, num, abs_tol=1e-4) for num in numbers)

    def walk(obj: Any, data: bool = False) -> Any:
        """``data``: inside the stored model / archive (numbers and fixed keys: only
        entity ids would be replaced, a name never, so the replay reads it as stored)."""
        if isinstance(obj, dict):
            out: dict[Any, Any] = {}
            for k, v in obj.items():
                if isinstance(k, str) and k.lower() in _LOCATION_KEYS:
                    continue
                out[ids_in(k) if data and isinstance(k, str) else key(k)] = walk(v, data)
            return out
        if isinstance(obj, (list, tuple)):
            return [walk(v, data) for v in obj]
        if isinstance(obj, str):
            return ids_in(obj) if data else text(obj)
        if isinstance(obj, float) and located(obj):
            return None
        return obj

    arch = doc.get("archive")
    if isinstance(arch, dict) and isinstance(arch.get("sun"), list):
        arch["sun"] = [None] * len(arch["sun"])
    return {k: walk(v, data=k in _DATA_KEYS) for k, v in walk_keys(doc)}
