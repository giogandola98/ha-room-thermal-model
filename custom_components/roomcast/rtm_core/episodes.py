"""Heating runs, the throttling effort rule, the heat-up detector and the episode log.

- :class:`Episode` / :class:`EpisodeLog` (spec §3.6): the permanent log of real heat-ups
  with the minutes the model predicted for them; :mod:`rtm_core.calibrate` turns it into
  the calibrated pre-heat quantiles.

A radiator behind a thermostatic valve reports "heating" for hours while the valve only
trickles to hold the setpoint. Those rows carry almost no information about the full
heating power ``a`` but dominate the regression and drag ``a`` towards the steady-state
loss. Likewise a run with the heat source off (boiler idle, heating season not started)
looks like "heating with no effect".

- :func:`learning_effort`: a thermostatic valve throttles inside its proportional band
  while the thermostat still reports "heating" (effort 1), so with on/off effort those
  rows have an unknown effort and would teach a heating rate well below the full power.
  When the per-sample setpoint is known, a heating row is throttling when the room is
  within ``SETPOINT_BAND_K`` *below its current setpoint* -- this is what catches the
  overnight-eco -> morning-comfort case, where the eco regulation around ~17 °C and the
  climb to ~21 °C are one long reported-heating run and a band around the run top (21 °C)
  would miss the throttled eco part. Without a setpoint the detection falls back to
  ``APPROACH_BAND_K`` of the run's top (old history). A real effort sensor (valve
  opening, fractional values) measures the throttling and is kept as is.
- :func:`heat_runs`: the one heating-run rule (effort > 0.5, pauses up to
  ``MERGE_PAUSE_MINUTES`` between heating rows bridged, idle or unknown), used by
  :func:`detect_heatups` / :func:`heatup_episodes` (the real heat-ups of a ring and their
  episode-log entries) and by :func:`rtm_core.features.ineffective_mask` (heating runs
  without effect).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

from .ring import FineRing, Grid

EFFORT_ON = 0.5  # effort above this counts as heating
# thermostatic valve proportional band (typically 0.5-1 K): reported on/off heating within
# this distance of the run's top temperature may be throttled and is not learnt from
APPROACH_BAND_K = 0.7
# same idea but measured against the *known* per-sample setpoint instead of the run top:
# a room within this distance below its current setpoint while "heating" is a throttling
# valve, so its effort is unknown
SETPOINT_BAND_K = 0.6
MERGE_PAUSE_MINUTES = 15.0  # pauses up to this long inside a heating run are bridged
FULL_EFFORT = 0.99
ON_OFF_FULL_SHARE = 0.5  # share of heating rows at full effort for on/off reporting


def heating_runs(grid: Grid, on_effort: float = EFFORT_ON) -> list[tuple[int, int]]:
    """(first, last) row of every maximal run with effort > ``on_effort``."""
    eff = grid.effort
    n = len(eff)
    runs: list[tuple[int, int]] = []
    k = 0
    while k < n:
        e = eff[k]
        if e is not None and e > on_effort:
            j = k
            while j + 1 < n and (ej := eff[j + 1]) is not None and ej > on_effort:
                j += 1
            runs.append((k, j))
            k = j + 1
        else:
            k += 1
    return runs


def heat_runs(grid: Grid) -> list[tuple[int, int]]:
    """(first, last) row of every heating run (effort > ``EFFORT_ON``): heating rows
    separated by at most ``MERGE_PAUSE_MINUTES`` are one run, whether the rows between
    are idle or unknown.

    An unknown effort between two heating rows is a dropout inside the run (a sensor or
    recorder gap during a climb is still the climb: splitting there would cut one heat-up
    in two, or a 3-h stretch without heat into stretches too short to test); unknown rows
    at a run's edges are not heating, so they never extend a run. (The detector and the
    no-heat rule used to differ: one bridged any short pause, the other only known-idle
    ones.)"""
    max_rows = int(MERGE_PAUSE_MINUTES / grid.step_minutes + 1e-9)
    runs: list[list[int]] = []
    eff = grid.effort
    for k in range(len(eff)):
        e = eff[k]
        if e is None or e <= EFFORT_ON:
            continue
        if runs and k - runs[-1][1] - 1 <= max_rows:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    return [(a, b) for a, b in runs]


def on_off_effort(effort: list[float | None]) -> bool:
    """True when the effort is reported on/off (``hvac_action``), not a measured opening.

    On/off effort is fractional only on the grid steps where it switches (time average),
    a valve-opening sensor mostly in between.
    """
    on = [e for e in effort if e is not None and e > 0.0]
    full = sum(1 for e in on if e >= FULL_EFFORT)
    return bool(on) and full >= ON_OFF_FULL_SHARE * len(on)


def _setpoint_column(grid: Grid) -> list[float | None]:
    """The grid's setpoint column, padded to ``len(grid)`` with None.

    Grids built positionally in tests (and very old snapshots) may carry a shorter or
    empty setpoint column; treat the missing rows as "setpoint unknown".
    """
    n = len(grid)
    sp = grid.setpoint
    if len(sp) == n:
        return sp
    return [sp[i] if i < len(sp) else None for i in range(n)]


def learning_effort(
    grid: Grid,
    band_k: float = APPROACH_BAND_K,
    setpoint_band_k: float = SETPOINT_BAND_K,
) -> list[float | None]:
    """Effort to learn from, None where the reported effort is not the heat delivered.

    - with on/off effort, every reported-heating row (any effort > 0, so short blips too)
      that is throttling. A row with a *known* setpoint throttles when the room is within
      ``setpoint_band_k`` below that setpoint; a row without one falls back to ``band_k``
      of its run's top temperature (old history, no setpoint recorded).

    The valve acts on the temperature at that moment and the heat arrives a dead time
    later, so the regression must drop row ``k`` when ``u[k−d]`` is unreliable, not row
    ``k`` itself; an unknown (None) effort does exactly that for every dead-time candidate.
    """
    effort = list(grid.effort)
    if not on_off_effort(grid.effort):
        return effort
    ind = grid.indoor
    setpoint = _setpoint_column(grid)
    for k, j in heating_runs(grid, on_effort=0.0):
        temps = [t for i in range(k, j + 1) if (t := ind[i]) is not None]
        if not temps:
            continue
        top_cut = max(temps) - band_k  # fallback cut for rows without a setpoint
        for i in range(k, j + 1):
            t = ind[i]
            if t is None:
                continue
            sp = setpoint[i]
            if sp is not None:
                if t >= sp - setpoint_band_k:
                    effort[i] = None
            elif t >= top_cut:
                effort[i] = None
    return effort


# ----- episode log (spec §3.6) ---------------------------------------------------------
MAX_EPISODES = 500


class Episode(NamedTuple):
    """One real heat-up: ``ts`` = start (UTC epoch seconds), ``actual_min`` = measured
    minutes to the target, ``predicted_min`` = the model's minutes for it made with the
    data before it, the start / target / outdoor temperature (°C), the house
    ``scenario`` the prediction used, the heating ``duty`` over the climb (0..1).

    ``legacy`` = migrated from a v0.5 ``episode_errors`` entry, which only had ``ts``,
    the two minutes and ``duty``: the other fields are ``None`` there.
    """

    ts: int
    actual_min: float
    predicted_min: float
    t0_c: float | None
    target_c: float | None
    out_c: float | None
    scenario: str | None
    duty: float | None
    legacy: bool = False

    @property
    def ratio(self) -> float | None:
        """``actual / predicted``; ``None`` when either is not a positive finite number."""
        a, p = self.actual_min, self.predicted_min
        if not (math.isfinite(a) and math.isfinite(p)) or a <= 0.0 or p <= 0.0:
            return None
        return a / p

    def to_list(self) -> list[Any]:
        return [
            self.ts,
            _round(self.actual_min, 2),
            _round(self.predicted_min, 2),
            _round(self.t0_c, 2),
            _round(self.target_c, 2),
            _round(self.out_c, 2),
            self.scenario,
            _round(self.duty, 3),
            1 if self.legacy else 0,
        ]

    @classmethod
    def from_list(cls, row: Any) -> Episode:
        """Inverse of :meth:`to_list`; ``ValueError`` / ``TypeError`` on a broken row."""
        if not isinstance(row, (list, tuple)) or len(row) != 9:
            raise ValueError("episode row must have 9 fields")
        ts, act, pred, t0, target, out, scen, duty, legacy = row
        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts):
            raise ValueError("episode ts")
        if scen is not None and not isinstance(scen, str):
            raise ValueError("episode scenario")
        if isinstance(legacy, bool):
            flag = legacy
        elif isinstance(legacy, int) and legacy in (0, 1):
            flag = bool(legacy)
        else:  # "0" would be truthy: a broken row, never a guess
            raise ValueError("episode legacy flag")
        return cls(
            int(ts),
            float(act),
            float(pred),
            _opt_float(t0),
            _opt_float(target),
            _opt_float(out),
            scen,
            _opt_float(duty),
            flag,
        )


def _round(v: float | None, nd: int) -> float | None:
    return None if v is None else round(float(v), nd)


def _opt_float(v: Any) -> float | None:
    return None if v is None else float(v)


class EpisodeLog:
    """The episode log: at most :data:`MAX_EPISODES` heat-ups, unique by ``ts``, oldest
    dropped first.

    A heat-up added with the ``ts`` of a stored one replaces it (a re-evaluation),
    except that a legacy entry never replaces a live one.
    """

    def __init__(self) -> None:
        self._by_ts: dict[int, Episode] = {}

    def add(self, ep: Episode) -> None:
        ep = ep._replace(ts=int(ep.ts))
        old = self._by_ts.get(ep.ts)
        if old is not None and ep.legacy and not old.legacy:
            return
        self._by_ts[ep.ts] = ep
        if len(self._by_ts) > MAX_EPISODES:
            for ts in sorted(self._by_ts)[: len(self._by_ts) - MAX_EPISODES]:
                del self._by_ts[ts]

    def merge(self, episodes: Iterable[Episode]) -> None:
        for ep in episodes:
            self.add(ep)

    @property
    def entries(self) -> list[Episode]:
        """Every heat-up, oldest first."""
        return [self._by_ts[ts] for ts in sorted(self._by_ts)]

    def __iter__(self) -> Iterator[Episode]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self._by_ts)

    def to_list(self) -> list[list[Any]]:
        return [ep.to_list() for ep in self.entries]

    @classmethod
    def from_list(cls, rows: Any) -> EpisodeLog:
        """Inverse of :meth:`to_list`. A stored log must load: broken rows (and a value
        that is not a list at all) are skipped, never raised."""
        log = cls()
        if not isinstance(rows, list):
            return log
        for row in rows:
            try:
                log.add(Episode.from_list(row))
            except (ValueError, TypeError, OverflowError):
                continue
        return log


# ----- heat-up detector (spec §3.6) ---------------------------------------------------
MIN_IDLE_ROWS = 12  # idle rows needed before a heat-up (1 h at 5 min)
MIN_RISE_K = 0.8  # the heat-up must lift the room at least this much
TARGET_MARGIN_K = 0.3  # target = min(setpoint max, top) - margin
TOP_LOOKAHEAD_ROWS = 6  # indoor keeps rising a little after the effort stops


@dataclass(frozen=True)
class HeatUp:
    k0: int  # first heating row
    target_c: float
    actual_min: float  # minutes from the start of row k0 until indoor reaches target_c
    t0_c: float  # indoor temperature at row k0


def heating_row(ring: FineRing, k: int) -> bool:
    """Whether row ``k`` of ``ring`` reports heating (effort > ``EFFORT_ON``)."""
    e = ring.effort[k]
    return e is not None and e > EFFORT_ON


def detect_heatups(ring: FineRing) -> list[HeatUp]:
    """Real heat-ups with their reference target and the time taken to reach it (spec
    §3.6: off ≥ 1 h, rise ≥ 0.8 K, pauses ≤ 15 min merged; the episode log and the
    metrics, :func:`rtm_core.evaluate.heatup_targets`, use this one rule).


    A heat-up starts at effort > 0.5 after at least ``MIN_IDLE_ROWS`` idle rows, rises the
    room by >= 0.8 K, and the target is ``min(setpoint_max, top) - 0.3`` (``top`` = highest
    indoor value during and shortly after the heating run). Heat-ups whose target is never
    reached, or with gaps in the indoor data, are skipped.
    """
    out: list[HeatUp] = []
    n = len(ring)
    prev_end = -1  # rows before the ring count as idle only as far as they exist
    for first, last in heat_runs(ring):
        idle_before = first - prev_end - 1
        prev_end = last
        if idle_before < MIN_IDLE_ROWS or first == 0:
            continue
        end = min(n - 1, last + TOP_LOOKAHEAD_ROWS)
        window = ring.indoor[first : end + 1]
        if any(v is None for v in window) or any(ring.excluded[first : end + 1]):
            continue
        vals: list[float] = [v for v in window if v is not None]
        t0, top = vals[0], max(vals)
        if top - t0 < MIN_RISE_K:
            continue
        sps = [s for s in ring.setpoint[first : end + 1] if s is not None]
        ref = min(max(sps), top) if sps else top
        target = ref - TARGET_MARGIN_K
        if target <= t0:
            continue
        for j in range(1, len(vals)):
            if vals[j] >= target:
                frac = (target - vals[j - 1]) / (vals[j] - vals[j - 1])
                minutes = (j - 1 + frac) * ring.step_minutes
                if minutes > 0:
                    out.append(HeatUp(first, target, minutes, t0))
                break
    return out


def _raw_outdoor(ring: FineRing, k: int) -> float | None:
    s = ring.outdoor[k]
    return s if s is not None else ring.weather[k]


def heatup_episodes(
    ring: FineRing,
    predict: Callable[[HeatUp], tuple[float, str | None] | tuple[float, str | None, float] | None],
    since_ts: float | None = None,
) -> list[Episode]:
    """Episode-log entries of the heat-ups in ``ring`` (:func:`detect_heatups`).

    ``predict(heat_up)`` returns ``(minutes, scenario)`` or ``(minutes, scenario,
    outdoor_c)`` (the outdoor the prediction used: logged as ``out_c``, so that the log
    holds what the prediction saw, e.g. the weather or the seasonal profile; default the
    ring's outdoor sensor at the start, else its weather): the model's prediction for it,
    which the caller makes with parameters fitted on data before the heat-up started
    (spec §3.6), or ``None`` when it has none (the heat-up is skipped). Heat-ups that
    started before ``since_ts`` are skipped (already logged). ``duty`` = mean reported
    effort over the climb, ``out_c`` = outdoor at the start.
    """
    out: list[Episode] = []
    step = ring.step_minutes
    for up in detect_heatups(ring):
        ts = ring.ts(up.k0)
        if since_ts is not None and ts < since_ts:
            continue
        pred = predict(up)
        if pred is None:
            continue
        rows = max(1, math.ceil(up.actual_min / step - 1e-9))
        eff = [e for e in ring.effort[up.k0 : up.k0 + rows] if e is not None]
        out.append(
            Episode(
                int(ts),
                float(up.actual_min),
                float(pred[0]),
                up.t0_c,
                up.target_c,
                pred[2] if len(pred) > 2 else _raw_outdoor(ring, up.k0),  # type: ignore[misc]
                pred[1],
                sum(eff) / len(eff) if eff else None,
            )
        )
    return out
