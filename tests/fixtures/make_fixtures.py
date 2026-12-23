"""Generate the v0.5 store fixtures ``store_v1_{1,2,3}_state_{1,2,3,4}.json``.

Usage: ``python tests/fixtures/make_fixtures.py`` (rewrites the files next to it).

Every fixture is a complete Home Assistant Store file of v0.5.0 (``version`` 1,
``minor_version`` 1–3, ``key``, ``data``) whose ``data["model"]`` is a model state
written by the frozen v0.5.0 core (``tests/baseline_v05``) after fitting a synthetic
room (``rtm_core.synthetic``): no real user data, entity ids or coordinates.

v0.5.0 writes model state 4 only; the older states are derived from it by removing
what each later version added (``baseline_v05/model.py``): v4 added the neighbour
column, ``neighbor_weight`` and ``neighbor_ref``; v3 added ``episode_errors``; v2 added
the setpoint column. Store minor versions: 1.2 added ``history_merged``, 1.3 ``latch``.

Each state version uses its own synthetic room, so the fixtures also cover the zone
kinds whose migration needs care (ledger, Task 3.4):

* state 1 — radiator room;
* state 2 — partial outdoor (an outdoor sensor for the last 6 of 16 days only, so
  v0.5 fitted without outdoor: ``use_outdoor=False`` but the grid holds outdoor values);
* state 3 — no outdoor at all (``use_outdoor=False``);
* state 4 — radiator room coupled to a neighbour sensor (``neighbor_weight`` > 0).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT / "custom_components" / "room_thermal_model", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import baseline_v05  # noqa: E402

from rtm_core import synthetic as syn  # noqa: E402

DAYS = 16  # > the 14-day v1 ring, so part of the grid is archive only
STATE_VERSIONS = (1, 2, 3, 4)
STORE_MINORS = (1, 2, 3)
DOMAIN = "room_thermal_model"


def fixture_path(minor: int, state: int) -> Path:
    return HERE / f"store_v1_{minor}_state_{state}.json"


def _samples(state: int) -> list[baseline_v05.Sample]:
    if state == 2:
        run = syn.generate(syn.no_outdoor_room(has_outdoor=True), DAYS, windows=False)
        cut = run.samples[0].ts + timedelta(days=DAYS - 6)
        return [s if s.ts >= cut else dataclasses.replace(s, outdoor_c=None) for s in run.samples]
    if state == 3:
        return syn.generate(syn.no_outdoor_room(), DAYS, windows=False).samples
    if state == 4:
        spec = syn.radiator_room(k_n=0.08, neighbor_c=19.0, seed=21)
        return syn.generate(spec, DAYS, windows=False).samples
    return syn.generate(syn.radiator_room(), DAYS, windows=False).samples


def v05_state(state: int) -> dict:
    """A v0.5 model state of ``state`` (1–4), fitted by the frozen v0.5.0 core."""
    samples = _samples(state)
    m = baseline_v05.RCThermalModel(baseline_v05.ModelConfig(history_days=float(DAYS)))
    m.load_history(samples, replace=True)
    m.fit(samples[-1].ts)
    doc = m.to_dict()
    doc["summary"]["fit_seconds"] = 0.0  # wall-clock time: keep the files reproducible
    assert doc["version"] == 4 and doc["params"] is not None
    if state <= 3:  # no neighbour column, weight or reference yet
        doc["grid"].pop("neighbor_c100", None)
        doc["params"].pop("neighbor_weight", None)
        doc.pop("neighbor_ref", None)
        doc["pending"] = [row[:6] for row in doc["pending"]]
    if state <= 2:  # no episode errors yet
        doc.pop("episode_errors", None)
    if state <= 1:  # no setpoint column yet
        doc["grid"].pop("setpoint_c100", None)
        doc["pending"] = [row[:5] for row in doc["pending"]]
    doc["version"] = state
    return doc


def store_document(minor: int, state: int, model: dict) -> dict:
    """The Store file v0.5 (store 1.``minor``) writes for a zone with ``model``."""
    end = model["grid"]["start_ts"] + 300.0 * len(model["grid"]["indoor_c100"])
    end_dt = baseline_v05.grid.dt_of(end)
    data: dict = {
        "schema": 1,
        "model": model,
        "last_fit": baseline_v05.grid.dt_of(model["last_fit_ts"]).isoformat(),
        "bootstrapped": True,
        "inputs": ["climate.synthetic_zone", "sensor.synthetic_outdoor"],
    }
    if minor >= 2:
        data["history_merged"] = 2
    if minor >= 3:
        arrival = (end_dt + timedelta(minutes=50)).isoformat()
        data["latch"] = {"arrival_at_latch": arrival, "last_arrival": arrival, "missing": 1}
    return {
        "version": 1,
        "minor_version": minor,
        "key": f"{DOMAIN}.fixture_{minor}_{state}",
        "data": data,
    }


def main() -> None:
    for state in STATE_VERSIONS:
        model = v05_state(state)
        for minor in STORE_MINORS:
            doc = store_document(minor, state, copy.deepcopy(model))
            fixture_path(minor, state).write_text(
                json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8"
            )
            print(fixture_path(minor, state).name)


if __name__ == "__main__":
    main()
