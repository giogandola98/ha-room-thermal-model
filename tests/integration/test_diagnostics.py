"""Diagnostics of v1 (Task 8.2): the dump's sections, ``anonymize`` and the replay."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

from custom_components.room_thermal_model.const import DOMAIN
from custom_components.room_thermal_model.diagnostics import (
    async_get_config_entry_diagnostics,
)
from custom_components.room_thermal_model.rtm_core.synthetic import generate, radiator_room
from custom_components.room_thermal_model.rtm_core.types import F_BACKFILL, HourRow

from .conftest import (
    CLIMATE,
    EFFORT,
    OUTDOOR,
    ROOM,
    SLUG,
    WEATHER,
    ZONE,
    make_entry,
    set_inputs,
    setup_entry,
)

ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / "scripts" / "replay" / "replay_eval.py"
V1_KEYS = (
    "structure",
    "rejected_terms",
    "rolling_origin",
    "episodes",
    "archive_coverage",
    "outdoor_calibration",
    "adapter",
    "house",
    "solar_check",
    "window_mask",
)
# a made-up place (not the test default either, so a leak is unambiguous)
LAT, LON = 47.123457, 8.765431
HOME = "Casa Prova"


async def _trained_zone(hass: HomeAssistant, no_history: Any, days: int = 10):
    run = await hass.async_add_executor_job(
        lambda: generate(
            radiator_room(),
            days=days,
            start=dt_util.utcnow() - timedelta(days=days),
            sample_minutes=5,
        )
    )
    no_history.return_value = run.samples
    hass.config.latitude, hass.config.longitude = LAT, LON
    hass.config.location_name = HOME
    set_inputs(hass, full=True)
    # a weather entity that carries the location and a friendly name (as some do)
    hass.states.async_set(
        WEATHER,
        "cloudy",
        {
            "temperature": 6.0,
            "temperature_unit": "°C",
            "latitude": LAT,
            "longitude": LON,
            "friendly_name": f"{HOME} weather",
        },
    )
    return await setup_entry(hass, make_entry(hass, full=True))


def _walk(obj: Any, path: str = ""):
    """Every (path, key-or-value) of a JSON document."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, obj


async def test_dump_has_the_v1_sections(hass: HomeAssistant, no_history: Any) -> None:
    entry = await _trained_zone(hass, no_history)
    diag = await async_get_config_entry_diagnostics(hass, entry)
    for key in V1_KEYS:
        assert key in diag, key
    s = diag["structure"]
    assert s["model"] == "ib"
    assert isinstance(s["terms"], list)
    assert {"tau_h_min", "d_min"} <= set(s["lag"])
    assert {"a", "b_o"} <= set(s["params"])
    assert isinstance(diag["rejected_terms"], list)
    for item in diag["rejected_terms"]:
        assert item["term"] not in s["terms"]
    assert {"rmse_3h", "persistence_rmse_3h", "blocks"} <= set(diag["rolling_origin"])
    assert {"count", "calibration", "p80_coverage", "regret"} <= set(diag["episodes"])
    assert {"hours", "first", "last", "backfilled_hours", "by_month", "columns"} <= set(
        diag["archive_coverage"]
    )
    assert {"sensor_rows", "masked_rows", "detected_rows", "events"} <= set(diag["window_mask"])
    assert diag["adapter"]
    # the stored model with its archive: what the replay needs
    assert "ring" in diag["model"]
    assert "archive" in diag
    json.dumps(diag, default=str)


async def test_anonymized_export_hides_ids_names_and_location(
    hass: HomeAssistant, no_history: Any, tmp_path: Path
) -> None:
    entry = await _trained_zone(hass, no_history)
    hass.config.config_dir = str(tmp_path)
    plain = await hass.services.async_call(
        DOMAIN, "export_diagnostics", {}, blocking=True, return_response=True
    )
    text = Path(plain["path"]).read_text(encoding="utf-8")
    assert CLIMATE in text  # not anonymised by default
    response = await hass.services.async_call(
        DOMAIN, "export_diagnostics", {"anonymize": True}, blocking=True, return_response=True
    )
    path = Path(response["path"])
    doc = json.loads(path.read_text(encoding="utf-8"))
    own = [
        e.entity_id for e in er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
    ]
    assert own
    friendly = [
        st.attributes["friendly_name"]
        for eid in (*own, CLIMATE, WEATHER)
        if (st := hass.states.get(eid)) is not None and "friendly_name" in st.attributes
    ]
    banned = [CLIMATE, ROOM, EFFORT, OUTDOOR, WEATHER, *own, ZONE, SLUG, HOME, *friendly]
    banned_l = [b.lower() for b in banned]
    for where, item in _walk(doc):
        if isinstance(item, str):
            low = item.lower()
            assert low not in ("latitude", "longitude"), where
            for b in banned_l:
                assert b not in low, (where, item, b)
            for num in (LAT, LON):
                assert f"{num:.4f}" not in item, (where, item)
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            for num in (LAT, LON):
                assert not math.isclose(item, num, abs_tol=1e-4), (where, item)
    zone = doc["zones"][entry.entry_id]
    for key in V1_KEYS:
        assert key in zone
    assert zone["inputs"]  # the inputs stay, under neutral names
    # still a replayable dump (the model and its data are untouched)
    assert zone["model"]["ring"]

    result = await hass.async_add_executor_job(
        lambda: subprocess.run(
            [sys.executable, "-I", str(REPLAY), str(path)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "| metric" in out
    assert "v0.5" in out and "v1" in out
    for row in ("heat-up MAE (rolling)", "heat-up MAE (block CV)", "coast RMSE 3 h", "p80"):
        assert row in out, row


async def test_dump_size_with_two_years_of_archive(hass: HomeAssistant, no_history: Any) -> None:
    """730 days of archive: the dump stays well under 2 MB."""
    entry = await _trained_zone(hass, no_history)
    coordinator = entry.runtime_data
    end = math.floor(dt_util.utcnow().timestamp() / 3600) * 3600 - 15 * 86400
    rows = [
        HourRow(
            ts=int(end - (730 * 24 - h) * 3600),
            t_start=19.0 + 0.01 * (h % 7),
            t_end=19.1,
            t_mean=19.05,
            out_sensor=5.0 + 4 * math.sin(h / 24 * 2 * math.pi),
            out_weather=5.5,
            nb_mean=None,
            u_mean=(h % 24 > 17) * 1.0,
            q_mean=(h % 24 > 17) * 0.8,
            sun=max(0.0, math.sin((h % 24 - 6) / 12 * math.pi)),
            setpoint=20.0,
            valid_min=60,
            flags=F_BACKFILL,
        )
        for h in range(730 * 24)
    ]
    await coordinator._async_model_job(coordinator.model.import_backfill, rows)
    await coordinator._async_snapshot(force=True)
    diag = await async_get_config_entry_diagnostics(hass, entry)
    size = len(json.dumps(diag, default=str))
    assert diag["archive_coverage"]["hours"] >= 730 * 24
    assert diag["archive_coverage"]["backfilled_hours"] >= 730 * 24
    assert size < 2_000_000, size
