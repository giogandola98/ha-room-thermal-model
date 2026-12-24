#!/usr/bin/env python3
"""Score v0.5 and v1 side by side on a Heatcast diagnostics dump (spec §4.1 / §4.3).

Reads, at runtime only, a diagnostics JSON: the download of one zone (Settings → Devices
→ zone → Download diagnostics) or the file written by the ``export_diagnostics`` action
(every zone in it, ``anonymize: true`` is enough); the file never belongs in the
repository. The stored 5-minute data of each zone (the v1 ring, or the v0.5 grid) is
replayed through the same metrics as the tests (``rtm_core.evaluate``), with fresh models
of both versions trained only on the data before each scored heat-up:

- heat-up error, rolling origin and block CV (``evaluate_model``): bias, MAE, MAE /
  duration, share late by more than 30 min; the naive median-heating-rate baseline next
  to them (minutes = ΔT / median K/h of the other heat-ups of the same protocol);
- coasting error at 3, 6, 12 and 24 h (``evaluate_open_loop``, rolling): RMSE, with
  persistence as the baseline;
- quantile coverage: share of the logged heat-ups done within their p80 / p90 (the
  stored episode log, each one left out of its own calibration);
- start-time regret: predicted - actual minutes of the heat-ups the live model logged;
- parameter stability: σ / mean of the heating rate and the loss rate across the folds;
- cost: median fit milliseconds, stored bytes;
- the held-out rolling-origin scores the live v1 model computed itself (``rolling``).

v1 also gets the archive hours before the 5-minute data (the dump's ``archive``), as it
has them live; v0.5 never had an archive. A metric that cannot be scored prints ``-``.

    python -I scripts/replay/replay_eval.py diagnostics.json [--statistics lts.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "custom_components" / "room_thermal_model"))
sys.path.insert(0, str(ROOT / "tests"))

import baseline_v05  # noqa: E402

from rtm_core import ModelConfig, ZoneModel  # noqa: E402
from rtm_core.archive import HourlyArchive  # noqa: E402
from rtm_core.base import Sample  # noqa: E402
from rtm_core.calibrate import Calibration  # noqa: E402
from rtm_core.episodes import EpisodeLog  # noqa: E402
from rtm_core.evaluate import (  # noqa: E402
    _folds,
    evaluate_model,
    evaluate_open_loop,
    heatup_targets,
    summarize,
)
from rtm_core.grid import Grid, dt_of, resample  # noqa: E402

HORIZONS = (3, 6, 12, 24)
QUANTILES = (0.8, 0.9)


@dataclass
class Run:
    """What ``evaluate_model`` / ``evaluate_open_loop`` read of a synthetic run."""

    samples: list[Sample]


class Recorder:
    """Model factory that keeps every model it made and times their fits."""

    def __init__(self, make: Callable[[], Any]) -> None:
        self.make = make
        self.models: list[Any] = []
        self.fit_s: list[float] = []

    def __call__(self) -> Any:
        model = self.make()
        fit = model.fit

        def timed(now: Any, *args: Any, **kw: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return fit(now, *args, **kw)
            finally:
                self.fit_s.append(time.perf_counter() - t0)

        model.fit = timed
        self.models.append(model)
        return model


# ----- input --------------------------------------------------------------------------
def _fail(path: str) -> None:
    print(f"error: {path} is not a diagnostics dump with a stored model", file=sys.stderr)
    sys.exit(2)


def load_zones(path: str) -> list[tuple[str, dict[str, Any]]]:
    """``(label, state)`` of every zone of a dump (state = stored model + its archive)."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data.get("zones"), dict):  # export_diagnostics
            diags = list(data["zones"].items())
        elif isinstance(data.get("data"), dict):  # HA download
            diags = [(Path(path).stem, data["data"])]
        else:
            diags = [(Path(path).stem, data)]
        zones = []
        for label, diag in diags:
            state = diag["model"]
            if not isinstance(state, dict) or "config" not in state:
                raise KeyError("model")
            if "grid" not in state and "ring" not in state:
                raise KeyError("model")
            if "archive" not in state and isinstance(diag.get("archive"), dict):
                state = {**state, "archive": diag["archive"]}
            zones.append((label, state))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        _fail(path)
    if not zones:
        _fail(path)
    return zones


def ring_of(state: dict[str, Any]) -> Grid:
    return Grid.from_dict(state["ring"] if "ring" in state else state["grid"])


def samples_of(ring: Grid, fill_outdoor: bool = False) -> list[Sample]:
    """The ring's rows as samples (``fill_outdoor``: the weather where the sensor has no
    value, as v0.5 read its single outdoor input)."""
    cloud = ring.cloud_col()
    window = list(getattr(ring, "window", None) or [False] * len(ring))
    out: list[Sample] = []
    for k in range(len(ring)):
        ind, o, w = ring.indoor[k], ring.outdoor[k], ring.weather[k]
        if fill_outdoor and o is None:
            o = w
        if ind is None and o is None and w is None and ring.effort[k] is None:
            continue
        out.append(
            Sample(
                dt_of(ring.ts(k)),
                ind,
                o,
                ring.effort[k],
                bool(ring.excluded[k]),
                ring.setpoint[k],
                ring.neighbor[k],
                w,
                cloud[k],
                True if window[k] else None,
            )
        )
    return out


def v05_factory(state: dict[str, Any]) -> Callable[[], Any]:
    known = baseline_v05.ModelConfig.__dataclass_fields__
    cfg = baseline_v05.ModelConfig(**{k: v for k, v in state["config"].items() if k in known})
    return lambda: baseline_v05.RCThermalModel(cfg)


def v1_factory(state: dict[str, Any], before_ts: float | None) -> Callable[[], Any]:
    """Fresh v1 models with the archive hours that end before ``before_ts`` (the start
    of the replayed data: never an hour of the scored period)."""
    cfg = ModelConfig.from_mapping(state["config"])
    prior = []
    if isinstance(state.get("archive"), dict) and before_ts is not None:
        try:
            arch = HourlyArchive.from_dict(state["archive"])
            prior = [r for r in arch.rows() if r.ts + 3600 <= before_ts]
        except (KeyError, ValueError, TypeError):
            print("note: the dump's archive is unreadable, v1 replays without it", file=sys.stderr)

    def make() -> ZoneModel:
        model = ZoneModel(cfg)
        model.archive.extend(prior)
        return model

    return make


# ----- metrics ------------------------------------------------------------------------
def naive_rate(samples: Sequence[Sample], protocol: str) -> dict[str, Any]:
    """Heat-up minutes = ΔT / median K/h of the heat-ups the protocol may use."""
    cfg = ModelConfig()
    ring = resample(
        list(samples), cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes
    )
    ups = heatup_targets(ring)
    if ring.start_ts is None or not ups:
        return summarize([], [])
    starts = [ring.ts(u.k0) for u in ups]
    rates = [
        (u.target_c - u.t0_c) / (u.actual_min / 60.0) if u.actual_min > 0 else None for u in ups
    ]
    pred: list[float | None] = []
    actual: list[float] = []
    for lo, hi in _folds(protocol, ring.start_ts, ring.end_ts or ring.start_ts):
        for i, u in enumerate(ups):
            if not lo <= starts[i] < hi:
                continue
            if protocol == "block":
                pool = [r for j, r in enumerate(rates) if not lo <= starts[j] < hi]
            else:
                pool = [r for j, r in enumerate(rates) if starts[j] + ups[j].actual_min * 60 < lo]
            pool = [r for r in pool if r is not None and r > 0]
            pred.append((u.target_c - u.t0_c) / statistics.median(pool) * 60 if pool else None)
            actual.append(u.actual_min)
    return summarize(pred, actual)


def coverage(state: dict[str, Any]) -> dict[float, tuple[float | None, int]]:
    """Leave-one-out share of the logged live heat-ups done within their quantile."""
    log = EpisodeLog.from_list(state.get("episodes"))
    eps = [ep for ep in log.entries if not ep.legacy and ep.ratio is not None][-60:]
    out: dict[float, tuple[float | None, int]] = {}
    for q in QUANTILES:
        if len(eps) < 2:
            out[q] = (None, len(eps))
            continue
        hits = 0
        for i, ep in enumerate(eps):
            others = EpisodeLog()
            others.merge(e for j, e in enumerate(eps) if j != i)
            ratio = ep.ratio
            hits += ratio is not None and ratio <= Calibration.from_log(others, ep.ts).quantile(q)
        out[q] = (hits / len(eps), len(eps))
    return out


def regret(state: dict[str, Any]) -> dict[str, Any]:
    log = EpisodeLog.from_list(state.get("episodes"))
    eps = [ep for ep in log.entries if ep.ratio is not None]
    return summarize([ep.predicted_min for ep in eps], [ep.actual_min for ep in eps])


def stability(models: Sequence[Any]) -> tuple[float | None, float | None]:
    """σ / mean of the heating rate and of the loss rate across the fitted folds."""
    a: list[float] = []
    loss: list[float] = []
    for m in models:
        p = m.parameters()
        if p is None:
            continue
        a.append(p.heating_rate_k_per_h)
        loss.append(p.loss_rate_per_h)

    def cv(v: list[float]) -> float | None:
        if len(v) < 2 or not statistics.fmean(v):
            return None
        return statistics.pstdev(v) / abs(statistics.fmean(v))

    return cv(a), cv(loss)


def score(
    make: Callable[[], Any], run: Run, restored: Any, horizons: Sequence[int]
) -> dict[str, Any]:
    rec = Recorder(make)
    res: dict[str, Any] = {
        "rolling": evaluate_model(rec, run, "rolling"),
        "block": evaluate_model(rec, run, "block"),
    }
    for h in horizons:
        res[f"coast{h}"] = evaluate_open_loop(rec, run, h)
    res["stability"] = stability(rec.models)
    res["fit_ms"] = statistics.median(rec.fit_s) * 1000 if rec.fit_s else None
    res["bytes"] = len(json.dumps(restored.to_dict(), separators=(",", ":"))) if restored else None
    return res


def _restore_v05(state: dict[str, Any]) -> Any:
    if "grid" not in state:
        return None
    known = baseline_v05.ModelConfig.__dataclass_fields__
    cfg = baseline_v05.ModelConfig(**{k: v for k, v in state["config"].items() if k in known})
    try:
        return baseline_v05.RCThermalModel.from_dict(copy.deepcopy(state), cfg)
    except (KeyError, ValueError, TypeError):
        return None


def _restore_v1(state: dict[str, Any]) -> Any:
    try:
        return ZoneModel.from_dict(copy.deepcopy(state), ModelConfig.from_mapping(state["config"]))
    except (KeyError, ValueError, TypeError):
        return None


# ----- output -------------------------------------------------------------------------
def _f(v: Any, spec: str) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return format(v, spec)


def _heatup_rows(name: str, key: str, r: dict, base: dict) -> list[tuple[str, ...]]:
    def n(x: dict) -> str:
        return f"{x.get('n', 0)}/{x.get('n_heatups', x.get('n', 0))}"

    return [
        (f"heat-ups scored ({name})", n(r["v0.5"][key]), n(r["v1"][key]), str(base.get("n", 0))),
        *(
            (
                f"heat-up {label} ({name})",
                _f(r["v0.5"][key][k], spec),
                _f(r["v1"][key][k], spec),
                _f(base[k], spec),
            )
            for label, k, spec in (
                ("bias min", "bias", "+.1f"),
                ("MAE", "mae", ".1f"),
                ("MAE/duration", "rel_mae", ".2f"),
                ("late >30 min share", "late30_share", ".2f"),
            )
        ),
    ]


def table(label: str, state: dict[str, Any], horizons: Sequence[int]) -> str:
    ring = ring_of(state)
    v1_samples = samples_of(ring)
    v05_samples = samples_of(ring, fill_outdoor=True)
    v1_restored = _restore_v1(state)
    r = {
        "v0.5": score(v05_factory(state), Run(v05_samples), _restore_v05(state), horizons),
        "v1": score(v1_factory(state, ring.start_ts), Run(v1_samples), v1_restored, horizons),
    }
    base = {p: naive_rate(v1_samples, p) for p in ("rolling", "block")}
    cov = coverage(state)
    reg = regret(state)
    live = "v1" if "ring" in state else "v0.5"
    archive_h = len(v1_restored.archive) if v1_restored is not None else 0
    rows: list[tuple[str, ...]] = []
    rows += _heatup_rows("rolling", "rolling", r, base["rolling"])
    rows += _heatup_rows("block CV", "block", r, base["block"])
    for h in horizons:
        a, b = r["v0.5"][f"coast{h}"], r["v1"][f"coast{h}"]
        pers = b.get("persistence_rmse")
        if pers is None:
            pers = a.get("persistence_rmse")
        rows.append(
            (
                f"coast RMSE {h} h, K (n v0.5/v1)",
                f"{_f(a['rmse'], '.3f')} ({a['n']})",
                f"{_f(b['rmse'], '.3f')} ({b['n']})",
                f"{_f(pers, '.3f')} persistence",
            )
        )
    for q in QUANTILES:
        share, n = cov[q]
        rows.append((f"p{round(q * 100)} coverage (log, LOO; n {n})", "-", _f(share, ".2f"), "-"))
    reg_cells = (
        f"{_f(reg['bias'], '+.1f')} / {_f(reg['mae'], '.1f')} / {_f(reg['late30_share'], '.2f')}"
    )
    rows.append(
        (
            f"start-time regret, logged (bias/MAE/late; n {reg['n']})",
            reg_cells if live == "v0.5" else "-",
            reg_cells if live == "v1" else "-",
            "-",
        )
    )
    sa, sb = r["v0.5"]["stability"], r["v1"]["stability"]
    rows.append(
        (
            "parameter σ/mean (rate / loss)",
            f"{_f(sa[0], '.2f')} / {_f(sa[1], '.2f')}",
            f"{_f(sb[0], '.2f')} / {_f(sb[1], '.2f')}",
            "-",
        )
    )
    rows.append(
        ("fit ms (median)", _f(r["v0.5"]["fit_ms"], ".0f"), _f(r["v1"]["fit_ms"], ".0f"), "-")
    )
    rows.append(("stored bytes", _f(r["v0.5"]["bytes"], "d"), _f(r["v1"]["bytes"], "d"), "-"))
    roll = state.get("rolling") or {}
    if live == "v1" and roll.get("blocks"):
        rows.append(
            (
                f"live held-out 3-h RMSE, K ({roll.get('blocks')} blocks)",
                "-",
                _f(roll.get("rmse_3h"), ".3f"),
                f"{_f(roll.get('persistence_rmse_3h'), '.3f')} persistence",
            )
        )
        rows.append(
            (
                f"live held-out heat-up MAE, min (n {roll.get('n_heatups', 0)})",
                "-",
                _f(roll.get("heatup_mae"), ".1f"),
                "-",
            )
        )
    days = (ring.end_ts - ring.start_ts) / 86400.0 if ring.start_ts and ring.end_ts else 0.0
    lines = [
        f"## {label}",
        "",
        f"{days:.1f} days of 5-minute data, {archive_h} archive hours, "
        f"{len(heatup_targets(ring))} heat-ups; live model {live}",
        "",
        "| metric | v0.5 | v1 | baseline |",
        "|---|---|---|---|",
        *(f"| {' | '.join(row)} |" for row in rows),
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("diagnostics", help="diagnostics JSON (one zone, or an export)")
    ap.add_argument("--statistics", help="long-term statistics JSON (not used yet)")
    ap.add_argument(
        "--horizons", default=",".join(map(str, HORIZONS)), help="coast horizons, hours"
    )
    args = ap.parse_args(argv)
    if args.statistics:  # the dump's archive already holds the back-filled hours
        print("note: --statistics is accepted but not used yet", file=sys.stderr)
    horizons = [int(h) for h in args.horizons.split(",") if h]
    for label, state in load_zones(args.diagnostics):
        print(table(label, state, horizons))
    return 0


if __name__ == "__main__":
    sys.exit(main())
