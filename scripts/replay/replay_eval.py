#!/usr/bin/env python3
"""Score the preheat prediction of every registered model on a diagnostics dump.

Reads a Heatcast diagnostics JSON (Settings → Devices → zone → Download
diagnostics) at runtime only; the file never belongs in the repository. The stored grid
(v0.5 dump) or fine ring (v1 dump) gives the real heat-ups
(``rtm_core.evaluate.heatup_targets``); each model is restored from the stored state,
refitted at its last fit time and asked for the preheat of every heat-up from its first
heating row. Prints bias / MAE / share of heat-ups predicted > 30 min too early, per model
(in-sample: the stored data is also what the model learnt from). For ``v1`` it then prints
the held-out scores of its own rolling-origin cross-validation (the fit's ``rolling``
summary: 3-hour open-loop RMSE vs persistence, heat-up MAE on 7-day blocks). The v0.5
model needs a v0.5 dump (its grid); on a v1 dump it is skipped.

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

from rtm_core import ModelConfig, ZoneModel  # noqa: E402
from rtm_core.evaluate import heatup_targets, predict_heatups, summarize  # noqa: E402
from rtm_core.grid import Grid, dt_of  # noqa: E402


def _v05(state: dict[str, Any]) -> Any:
    if "grid" not in state:
        return None  # a v1 dump: the v0.5 core cannot read it
    known = baseline_v05.ModelConfig.__dataclass_fields__
    cfg = baseline_v05.ModelConfig(**{k: v for k, v in state["config"].items() if k in known})
    return baseline_v05.RCThermalModel.from_dict(copy.deepcopy(state), cfg)


def _v1(state: dict[str, Any]) -> Any:
    # v1 reads both: a v0.5 state (versions 1-4) goes through migrate_state_v4
    return ZoneModel.from_dict(copy.deepcopy(state), ModelConfig.from_mapping(state["config"]))


MODELS: dict[str, Callable[[dict[str, Any]], Any]] = {"v0.5": _v05, "v1": _v1}


def load_state(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        state = data["data"]["model"] if "data" in data else data["model"]
        if not isinstance(state, dict) or "config" not in state:
            raise KeyError("model")
        if "grid" not in state and "ring" not in state:
            raise KeyError("model")
    except (OSError, ValueError, KeyError, TypeError):
        print(f"error: {path} is not a diagnostics dump with a stored model", file=sys.stderr)
        sys.exit(2)
    return state


def evaluate(
    restore: Callable[[dict[str, Any]], Any], state: dict[str, Any]
) -> dict[str, Any] | None:
    """Scores of one model, ``None`` when it cannot read the dump."""
    ring = Grid.from_dict(state["grid"] if "grid" in state else state["ring"])
    ups = heatup_targets(ring)
    model = restore(state)
    if model is None:
        return None
    summary: dict[str, Any] = {}
    fit_ts = state.get("last_fit_ts")
    if fit_ts is None and ring.end_ts is not None:
        fit_ts = ring.end_ts  # a migrated or never-fitted state: fit at the data end
        print("note: the stored model has no fit time, fitted at the data end", file=sys.stderr)
    if fit_ts is not None:
        summary = model.fit(dt_of(fit_ts)) or {}
    pred = predict_heatups(model, ring, ups)
    out = {"n_heatups": len(ups), **summarize(pred, [u.actual_min for u in ups])}
    out["rolling"] = summary.get("rolling")
    return out


def _fmt(v: float | None, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("diagnostics", help="diagnostics JSON of one zone")
    ap.add_argument("--statistics", help="long-term statistics JSON (not used yet)")
    args = ap.parse_args()
    if args.statistics:  # a later task (the archive backfill from long-term statistics)
        print("note: --statistics is accepted but not used yet", file=sys.stderr)
    state = load_state(args.diagnostics)
    head = ("model", "heat-ups", "scored", "bias", "MAE", "rel", "late30")
    print(f"{head[0]:8s} " + " ".join(f"{h:>8s}" for h in head[1:]))
    cv: list[tuple[str, dict[str, Any]]] = []
    for name, restore in MODELS.items():
        r = evaluate(restore, state)
        if r is None:
            print(f"note: {name}: cannot read this dump, skipped", file=sys.stderr)
            continue
        if r.get("rolling"):
            cv.append((name, r["rolling"]))
        if not r["n"]:
            print(f"note: {name}: no heat-up could be scored", file=sys.stderr)
        print(
            f"{name:8s} {r['n_heatups']:8d} {r['n']:6d} {_fmt(r['bias'], '+8.1f')} "
            f"{_fmt(r['mae'], '7.1f')} {_fmt(r['rel_mae'], '6.2f')} "
            f"{_fmt(r['late30_share'], '7.2f')}"
        )
    for name, roll in cv:
        print(
            f"{name}: held-out (rolling origin, {roll.get('blocks', 0)} blocks): 3-h RMSE "
            f"{_fmt(roll.get('rmse_3h'), '.3f')} vs persistence "
            f"{_fmt(roll.get('persistence_rmse_3h'), '.3f')} K (n {roll.get('n_3h', 0)}), "
            f"heat-up MAE {_fmt(roll.get('heatup_mae'), '.1f')} min "
            f"(n {roll.get('n_heatups', 0)})"
        )


if __name__ == "__main__":
    main()
