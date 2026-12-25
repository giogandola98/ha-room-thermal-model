"""Coasting forecasts from two branches, chosen per zone and horizon from the data.

The zone model (:mod:`rtm_core.model`) predicts heat-ups and short forecasts well, but
its loss parameters come from one-hour windows dominated by heating. The 0.5 estimator
(:mod:`rtm_core.legacy05`, the frozen 0.5.0 code) fits one loss rate ``b`` towards an
environment ``(1 − w)·T_out + w·T_nb`` and a constant ``c`` on every 5-minute step,
recency-weighted, and its coasting forecasts were the better ones on real rooms.

- :func:`fit_legacy`: the 0.5 fit of a 0.5 model kept beside the zone model and fed the
  same samples (its own 5-minute grid of the last 30 days, as in 0.5.0).
- :func:`legacy_coast`: its coasting forecast, ``T_eq + (T0 − T_eq)·exp(−b·t)`` with
  ``T_eq = T_env + c/b``, the environment's outdoor part averaged over the horizon and the
  neighbours held at their current value (as in 0.5.0).
- :func:`coast_scores`: both branches replayed from the ring's coasting hours (no heat
  over the horizon) at ``HORIZONS_H``, endpoint RMSE each, out of sample: every origin
  is predicted with the parameters each branch had before it (the zone keeps a log of
  both, one entry per 0.5 refit), never with ones fitted on the hours it scores.
- :func:`choose`: per horizon the branch with the lower error once ``MIN_ORIGINS``
  independent cool-downs were scored (``MIN_ORIGINS · h`` hourly origins: those of an
  ``h``-hour horizon overlap); a horizon without enough keeps the 0.5 branch (the 0.5.0
  forecast) while it exists: the zone model has to prove itself at each horizon.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from datetime import UTC, datetime
from typing import Any, NamedTuple

import numpy as np

from .ring import FineRing

HORIZONS_H = (3, 6, 12, 24)
# independent cool-downs a horizon needs before its own decision: hourly origins of an
# ``h``-hour horizon overlap, so ``n`` of them count as ``n / h`` independent ones
MIN_ORIGINS = 8
EFFORT_OFF = 0.5  # a row heats when its effort is above this (the metrics' rule)
LEGACY = "legacy"
MODEL = "model"


class LegacyCooling(NamedTuple):
    """The 0.5 coasting parameters: ``b`` (1/h), ``c`` (K/h), neighbour weight ``w``."""

    b: float
    c: float
    w: float
    use_outdoor: bool

    def to_dict(self) -> dict[str, Any]:
        return {"b": self.b, "c": self.c, "w": self.w, "use_outdoor": self.use_outdoor}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> LegacyCooling | None:
        if not isinstance(d, Mapping):
            return None
        try:
            return cls(float(d["b"]), float(d["c"]), float(d["w"]), bool(d["use_outdoor"]))
        except (KeyError, TypeError, ValueError):
            return None


def _legacy_config(config: Any) -> Any:
    from . import legacy05

    known = {f.name for f in fields(legacy05.ModelConfig)}
    kw = {k: getattr(config, k) for k in known if hasattr(config, k)}
    return legacy05.ModelConfig(**kw)


def legacy_sample(s: Any) -> Any:
    """A zone :class:`~rtm_core.base.Sample` as 0.5.0 read it: one outdoor input (the
    sensor, else the weather entity), no window or cloud."""
    from . import legacy05

    out = s.outdoor_c if s.outdoor_c is not None else getattr(s, "weather_c", None)
    return legacy05.Sample(
        s.ts, s.indoor_c, out, s.effort, bool(s.excluded), s.setpoint_c, s.neighbor_c
    )


def ring_legacy_samples(ring: FineRing, out: np.ndarray) -> list[Any]:
    """The fine ring's rows as 0.5 samples (``out`` = the zone's outdoor per row): seeds
    the 0.5 model of a zone restored from a state saved without it."""
    from . import legacy05

    samples = []
    if ring.start_ts is None:
        return samples
    for k in range(len(ring)):
        ind, eff = ring.indoor[k], ring.effort[k]
        o = float(out[k]) if k < len(out) and math.isfinite(out[k]) else None
        if ind is None and o is None and eff is None:
            continue
        samples.append(
            legacy05.Sample(
                datetime.fromtimestamp(ring.ts(k), UTC),
                ind,
                o,
                eff,
                bool(ring.excluded[k]),
                ring.setpoint[k] if k < len(ring.setpoint) else None,
                ring.neighbor[k] if k < len(ring.neighbor) else None,
            )
        )
    return samples


def new_legacy_model(config: Any) -> Any:
    from . import legacy05

    return legacy05.RCThermalModel(_legacy_config(config))


def fit_legacy(model05: Any, now_ts: float) -> LegacyCooling | None:
    """Fit the 0.5 model (its own 5-minute grid of the last ``history_days``, fed with the
    zone's samples as 0.5.0 was); its reliable ``b``, ``c`` and neighbour weight, else
    ``None``."""
    model05.fit(datetime.fromtimestamp(now_ts, UTC))
    p = model05._params  # noqa: SLF001 - the frozen 0.5 model exposes no accessor
    if not p or not p.get("reliable", True):
        return None
    b = float(p["b"])
    if not b > 0:
        return None
    return LegacyCooling(
        b, float(p["c"]), float(p.get("neighbor_weight", 0.0)), bool(p["use_outdoor"])
    )


def legacy_coast(
    lc: LegacyCooling,
    start_c: float,
    minutes: float,
    out_mean: float | None,
    nb_c: float | None,
) -> float | None:
    """0.5 coasting forecast after ``minutes`` (``out_mean`` = the mean outdoor over the
    horizon, ``nb_c`` = the neighbours now; ``None`` when one it needs is missing)."""
    if lc.use_outdoor:
        if out_mean is None:
            return None
        env = out_mean
        if lc.w > 0:
            if nb_c is None:
                return None
            env = (1.0 - lc.w) * out_mean + lc.w * nb_c
    else:
        env = 0.0
    teq = env + lc.c / lc.b
    return teq + (start_c - teq) * math.exp(-lc.b * max(0.0, minutes) / 60.0)


def coast_scores(
    ring: FineRing,
    out: np.ndarray,
    model_runs: Callable[[np.ndarray, int], np.ndarray],
    legacy_of: Callable[[np.ndarray], Sequence[LegacyCooling | None]],
    horizons: tuple[int, ...] = HORIZONS_H,
) -> dict[int, tuple[float, float, int]]:
    """``{h: (model RMSE, 0.5 RMSE, origins)}`` of the endpoint error ``h`` hours after
    every whole hour of ``ring`` with no heating row up to it and known temperatures at
    both ends. ``model_runs(starts, rows)``: the zone model's temperature ``rows`` rows
    after each start row (NaN where it has none); ``legacy_of(starts)``: the 0.5
    parameters for each start (``None`` where there are none). Both are scored on the
    origins where both predict (``origins`` counts them; NaN errors without any);
    horizons without coasting hours are left out."""
    n = len(ring)
    if n == 0 or ring.start_ts is None:
        return {}
    step = ring.step_minutes
    per_h = int(round(60.0 / step))
    t = np.array([np.nan if v is None else v for v in ring.indoor], dtype=float)
    u = np.array([np.nan if v is None else v for v in ring.effort], dtype=float)
    nb = np.array([np.nan if v is None else v for v in ring.neighbor], dtype=float)
    heat = np.nan_to_num(u, nan=1.0) > EFFORT_OFF  # unknown effort: not a clean coast
    cum = np.r_[0, np.cumsum(heat)]
    out_c = np.r_[0.0, np.cumsum(np.nan_to_num(out))]
    out_n = np.r_[0, np.cumsum(np.isfinite(out))]
    res: dict[int, tuple[float, float, int]] = {}
    for h in horizons:
        rows = h * per_h
        ks = np.arange(0, n - rows, per_h)
        if not len(ks):
            continue
        ok = (cum[ks + rows + 1] - cum[ks]) == 0
        ok &= np.isfinite(t[ks]) & np.isfinite(t[ks + rows])
        ks = ks[ok]
        if not len(ks):
            continue
        em = model_runs(ks, rows) - t[ks + rows]
        lcs = legacy_of(ks)
        cnt = out_n[ks + rows] - out_n[ks]
        mean_out = np.where(cnt > 0, (out_c[ks + rows] - out_c[ks]) / np.maximum(cnt, 1), np.nan)
        pl = np.full(len(ks), np.nan)
        for i, (k, mo, lc) in enumerate(zip(ks, mean_out, lcs, strict=True)):
            if lc is None:
                continue
            v = legacy_coast(
                lc,
                float(t[k]),
                rows * step,
                float(mo) if math.isfinite(mo) else None,
                float(nb[k]) if math.isfinite(nb[k]) else None,
            )
            if v is not None:
                pl[i] = v
        el = pl - t[ks + rows]
        both = np.isfinite(el) & np.isfinite(em)
        rm = rl = math.nan
        if both.any():
            rm = float(np.sqrt(np.mean(em[both] ** 2)))
            rl = float(np.sqrt(np.mean(el[both] ** 2)))
        res[h] = (rm, rl, int(both.sum()))
    return res


def choose(
    scores: Mapping[int, tuple[float, float, int]],
    has_legacy: bool,
    horizons: tuple[int, ...] = HORIZONS_H,
) -> dict[int, str]:
    """Branch per horizon (:data:`MODEL` or :data:`LEGACY`), see the module doc."""
    out: dict[int, str] = {}
    for h in horizons:
        s = scores.get(h)
        if has_legacy and s is not None and s[2] >= MIN_ORIGINS * h and math.isfinite(s[1]):
            out[h] = MODEL if math.isfinite(s[0]) and s[0] <= s[1] else LEGACY
        else:
            out[h] = LEGACY if has_legacy else MODEL
    return out


def branch_at(choice: Mapping[int, str], minutes: float) -> str:
    """The branch of the longest scored horizon at or below ``minutes`` (the shortest
    one below it)."""
    if not choice:
        return MODEL
    hs = sorted(choice)
    pick = hs[0]
    for h in hs:
        if h * 60.0 <= minutes + 1e-9:
            pick = h
    return choice[pick]
