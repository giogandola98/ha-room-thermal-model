#!/usr/bin/env python3
"""Preheat lead for an absence scenario on a model restored from a diagnostics dump.

The zone (v1, or v0.5 through ``migrate_state_v4``) is refitted at its last fit time (a
migrated state: at its data end), then: the room is at ``--start`` °C now, the
thermostat holds a setback ``--setback`` °C, the arrival is in ``--hours`` h, the outdoor
temperature stays at ``--outdoor`` °C and the target is ``--target`` °C. Prints the lead
(minutes before the arrival at which heating starts, ``ZoneModel.latest_start``) and the
temperature at the arrival without preheating, with and without the setback floor
(without it the model lets the room coast towards the outdoor temperature).

    python -I scripts/replay/replay_lead.py diag_zone.json --hours 24 --outdoor 8
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "custom_components" / "room_thermal_model"))

from rtm_core import ModelConfig, ZoneModel  # noqa: E402
from rtm_core.grid import dt_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--outdoor", type=float, default=8.0)
    ap.add_argument("--start", type=float, default=20.0)
    ap.add_argument("--setback", type=float, default=18.0)
    ap.add_argument("--target", type=float, default=20.0)
    ap.add_argument("--quantile", type=float, default=0.8)
    args = ap.parse_args()
    for path in args.files:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        state = data["data"]["model"] if "data" in data else data["model"]
        cfg = ModelConfig.from_mapping(state["config"])
        model = ZoneModel.from_dict(copy.deepcopy(state), cfg)
        fit_ts = state.get("last_fit_ts") or model.ring.end_ts
        if fit_ts is None:
            print(f"===== {Path(path).name}: no data")
            continue
        now = dt_of(fit_ts)
        model.fit(now)
        p = model.zone_params()
        total = args.hours * 60.0
        arrival = now + timedelta(minutes=total)
        head = "not fitted" if p is None else f"a={p.a:.3f} tau={1 / (p.b_o + p.k_n):.0f} h"
        print(f"===== {Path(path).name}: {head}")
        for label, floor in (("no floor", None), (f"floor {args.setback:g}", args.setback)):
            start = model.latest_start(
                now,
                args.start,
                args.target,
                arrival,
                args.outdoor,
                (),
                None,  # no thermostat maximum
                quantile=args.quantile,
                floor_c=floor,
            )
            lead = None if start is None else total - start
            arr = model.coast(now, args.start, total, args.outdoor, floor_c=floor)
            lead_s = "-" if lead is None else f"{lead:.0f} min ({lead / 60:.2f} h)"
            arr_s = "-" if arr is None else f"{arr:.2f} °C"
            print(f"  {label:10s} lead {lead_s}, temperature at arrival {arr_s}")


if __name__ == "__main__":
    main()
