#!/usr/bin/env python3
"""Refit the v1 zone model from Heatcast diagnostics dumps and score it.

Standalone (imports only ``rtm_core``). Each argument is a diagnostics JSON downloaded from
Home Assistant (Settings → Devices → zone → Download diagnostics); the learnt state in
``data.model`` (v1, or v0.5 through ``migrate_state_v4``) is restored, refitted at its
last fit time (a migrated state: at its data end) with the code of this checkout and
scored on the stored data:

- fit summary: parameters, emitter lag, terms, reliability, status, the measured dead
  time, the held-out rolling-origin scores and the calibration of the episode log;
- coasting forecast error of the final parameters at several horizons (default 1, 4 and
  12 h) from every hour of the ring without heating, versus persistence (in-sample);
- heat-ups (``rtm_core.evaluate.heatup_targets``): the full-power and calibrated preheat
  from each heat-up's first row versus the measured time (bias / MAE in minutes,
  negative = predicted too early; in-sample).

``--set module.NAME=value`` overrides a module constant before the fit, e.g.
``--set features.DROP_K=0.8`` (variants for experiments). Run the same script on two
checkouts to compare before/after; the data files never belong in the repository.

    python -I scripts/replay/replay_fit.py diag_zone1.json [diag_zone2.json ...]
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "custom_components" / "room_thermal_model"))

from rtm_core import ModelConfig, ZoneModel  # noqa: E402
from rtm_core.evaluate import heatup_targets, open_loop_errors, summarize  # noqa: E402
from rtm_core.grid import dt_of  # noqa: E402


def load_state(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data["data"]["model"] if "data" in data else data["model"]


def apply_overrides(items: list[str]) -> None:
    for item in items:
        name, value = item.split("=", 1)
        mod_name, attr = name.rsplit(".", 1)
        mod = importlib.import_module(f"rtm_core.{mod_name}")
        if not hasattr(mod, attr):
            raise SystemExit(f"unknown constant {name}")
        setattr(mod, attr, type(getattr(mod, attr))(float(value)))


def _fmt(v: Any, spec: str = ".3f") -> str:
    return "-" if v is None else format(v, spec)


def run(path: str, horizons: list[int]) -> None:
    state = load_state(path)
    model = ZoneModel.from_dict(copy.deepcopy(state), ModelConfig.from_mapping(state["config"]))
    ring = model.ring
    fit_ts = state.get("last_fit_ts") or ring.end_ts
    print(f"===== {Path(path).name}")
    if fit_ts is None:
        print("  no data")
        return
    now = dt_of(fit_ts)
    s = model.fit(now)
    if s.get("status") != "ok":
        print("  fit:", s)
        return
    p = model.zone_params()
    assert p is not None
    print(
        f"  a={p.a:.3f} K/h  b_o={p.b_o:.4f}/h  k_n={p.k_n:.4f}/h  c={p.c:.3f}  s={p.s:.3f}  "
        f"a1={p.a1:.4f}  lag tau={p.tau_h_min:g} d={p.d_min} min  terms={list(p.terms)}"
    )
    print(
        f"  reliable={p.reliable} ({p.reason})  status={model.status(now).value}  "
        f"dropped={list(p.dropped_inputs)}  windows={p.n_windows}  "
        f"measured dead time={_fmt(s.get('measured_dead_time_min'), '.0f')} min"
    )
    roll = s.get("rolling") or {}
    print(
        f"  held-out (rolling origin, {roll.get('blocks', 0)} blocks): 3-h RMSE "
        f"{_fmt(roll.get('rmse_3h'))}/{_fmt(roll.get('persistence_rmse_3h'))} K  "
        f"heat-up MAE {_fmt(roll.get('heatup_mae'), '.1f')} min  "
        f"maturity {s.get('maturity')} ({s.get('maturity_limit')})  "
        f"calibration {s.get('calibration')}"
    )

    # the outdoor by the zone's outdoor mode (the ring stores the raw sensor and weather;
    # a dump has no site, so ``auto`` reads like ``sensor`` here)
    out = [None if v != v else float(v) for v in model.measured_outdoor(ring)]

    def coast(k: int, steps: int) -> float | None:
        t0 = ring.indoor[k]
        if t0 is None:
            return None
        return model.coast(dt_of(ring.ts(k)), t0, steps * ring.step_minutes, out[k])

    res = open_loop_errors(coast, ring, horizons)
    parts = []
    for h in horizons:
        m, base = res[("coast", h)], res[("coast_persist", h)]
        parts.append(f"{h}h {_fmt(m.get('rmse'))}/{_fmt(base.get('rmse'))} (n={m.get('n', 0)})")
    print("  coast rmse/persistence: " + " | ".join(parts))
    ups = heatup_targets(ring)
    full: list[float | None] = []
    cal: list[float | None] = []
    for u in ups:
        est = model.preheat(dt_of(ring.ts(u.k0)), u.t0_c, u.target_c, out[u.k0])
        full.append(est.minutes_full_power if est.reachable else None)
        cal.append(est.minutes if est.reachable else None)
    actual = [u.actual_min for u in ups]
    for label, pred in (("full power", full), ("calibrated", cal)):
        r = summarize(pred, actual)
        print(
            f"  heat-ups {label}: n={r['n']}/{len(ups)} bias {_fmt(r['bias'], '+.1f')} "
            f"MAE {_fmt(r['mae'], '.1f')} min"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--horizons", default="1,4,12", help="whole hours, comma separated")
    ap.add_argument("--set", action="append", default=[], metavar="module.NAME=value")
    args = ap.parse_args()
    apply_overrides(args.set)
    horizons = [int(x) for x in args.horizons.split(",")]
    for f in args.files:
        run(f, horizons)


if __name__ == "__main__":
    main()
