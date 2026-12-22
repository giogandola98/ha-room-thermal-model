#!/usr/bin/env python3
"""Score the preheat prediction of every registered model on a diagnostics dump.

Reads a Room Thermal Model diagnostics JSON (Settings → Devices → zone → Download
diagnostics) at runtime only; the file never belongs in the repository. The stored grid
gives the real heat-ups (``rtm_core.evaluate.heatup_targets``); each model is restored from
the stored state, refitted at its last fit time and asked for the preheat of every heat-up
from its first heating row. Prints bias / MAE / share of heat-ups predicted > 30 min too
early, per model (in-sample: the stored grid is also what the model learnt from).

    python -I scripts/replay/replay_eval.py diag_zone.json [--statistics lts.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "custom_components" / "room_thermal_model"))
sys.path.insert(0, str(ROOT / "tests"))

import baseline_v05  # noqa: E402

from rtm_core.evaluate import heatup_targets, predict_heatups, summarize  # noqa: E402
from rtm_core.grid import Grid, dt_of  # noqa: E402


def _v05(state: dict[str, Any]) -> Any:
    cfg = baseline_v05.ModelConfig(**state["config"])
    return baseline_v05.RCThermalModel.from_dict(copy.deepcopy(state), cfg)


MODELS: dict[str, Callable[[dict[str, Any]], Any]] = {"v0.5": _v05}  # "v1" added in Task 3.4


def load_state(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        state = data["data"]["model"] if "data" in data else data["model"]
        if not isinstance(state, dict) or "grid" not in state or "config" not in state:
            raise KeyError("model")
    except (OSError, ValueError, KeyError, TypeError):
        print(f"error: {path} is not a diagnostics dump with a stored model", file=sys.stderr)
        sys.exit(2)
    return state


def evaluate(restore: Callable[[dict[str, Any]], Any], state: dict[str, Any]) -> dict[str, Any]:
    ring = Grid.from_dict(state["grid"])
    ups = heatup_targets(ring)
    model = restore(state)
    if state.get("last_fit_ts") is not None:
        model.fit(dt_of(state["last_fit_ts"]))
    else:
        print("note: the stored model has no fit (last_fit_ts is None)", file=sys.stderr)
    pred = predict_heatups(model, ring, ups)
    return {"n_heatups": len(ups), **summarize(pred, [u.actual_min for u in ups])}


def _fmt(v: float | None, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("diagnostics", help="diagnostics JSON of one zone")
    ap.add_argument("--statistics", help="long-term statistics JSON (not used yet)")
    args = ap.parse_args()
    if args.statistics:
        print("note: --statistics is accepted but not used yet", file=sys.stderr)
    state = load_state(args.diagnostics)
    head = ("model", "heat-ups", "scored", "bias", "MAE", "rel", "late30")
    print(f"{head[0]:8s} " + " ".join(f"{h:>8s}" for h in head[1:]))
    for name, restore in MODELS.items():
        r = evaluate(restore, state)
        if not r["n"]:
            print(f"note: {name}: no heat-up could be scored", file=sys.stderr)
        print(
            f"{name:8s} {r['n_heatups']:8d} {r['n']:6d} {_fmt(r['bias'], '+8.1f')} "
            f"{_fmt(r['mae'], '7.1f')} {_fmt(r['rel_mae'], '6.2f')} "
            f"{_fmt(r['late30_share'], '7.2f')}"
        )


if __name__ == "__main__":
    main()
