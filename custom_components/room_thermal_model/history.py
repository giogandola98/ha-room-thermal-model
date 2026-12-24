"""Recorder bootstrap: reduce the zone's input history to model samples.

The recorder is queried in ``HISTORY_CHUNK_DAYS`` windows (all input entities at once,
attributes included) inside the recorder executor. Each window is reduced right away,
so raw state rows never pile up:

* state rows of every input are merged chronologically and replayed; after each
  change a sample is built from the latest state of every input (same rules as the
  live sampling, see ``inputs.py``), including the climate ``temperature`` (target)
  attribute reconstructed as ``Sample.setpoint_c`` — it changes in steps and is carried
  forward with the same anti-downtime limit as the other signals;
* changes closer than ``HISTORY_MIN_SPACING_S`` are coalesced (last one wins);
* per entity, the indoor value is missing once the state providing it was last reported
  more than ``max_age`` before the replayed instant (a dead sensor), as live;
* between changes the last known states are carried forward on a
  ``SAMPLE_INTERVAL_MINUTES`` grid (recorder rows only store changes; the state holds
  until the next row), like the live grid sampling does, but at most
  ``HISTORY_MAX_CARRY_MINUTES`` after the last row: a longer silence of every input is
  HA downtime or a recorder gap, which the model then sees as missing data (indoor
  None) instead of a flat temperature with the pre-shutdown effort.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

from homeassistant.const import ATTR_UNIT_OF_MEASUREMENT, PERCENTAGE
from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from .adapters import AdapterCache
from .const import (
    HISTORY_CHUNK_DAYS,
    HISTORY_MAX_CARRY_MINUTES,
    HISTORY_MIN_SPACING_S,
    SAMPLE_INTERVAL_MINUTES,
)
from .inputs import GapTracker, ZoneInputs, build_sample
from .rtm_core.base import Sample
from .rtm_core.features import OFFSET_DAYS, neighbor_mean, neighbor_offsets
from .rtm_core.types import F_BACKFILL, HourRow

_LOGGER = logging.getLogger(__name__)


class HistoryReducer:
    """Incrementally turn chronological state rows into samples."""

    def __init__(
        self,
        inputs: ZoneInputs,
        system_unit: str,
        max_age: timedelta | None = None,
        neighbor_offsets: dict[str, float] | None = None,
    ) -> None:
        self.inputs = inputs
        self.system_unit = system_unit
        self.max_age = max_age
        self.neighbor_offsets = neighbor_offsets
        self.gaps = GapTracker()  # learnt as the rows are replayed, like live
        # the replay's own adapter, chosen like the live one (a SourcePower replay learns
        # its own scale and never touches the live instance's history)
        self.adapters = AdapterCache(inputs)
        self.samples: list[Sample] = []
        self._current: dict[str, State | None] = dict.fromkeys(inputs.state_entities)
        self._last_ts: datetime | None = None
        self._last_row_ts: datetime | None = None
        self._max_carry = timedelta(minutes=HISTORY_MAX_CARRY_MINUTES)
        self._grid = timedelta(minutes=SAMPLE_INTERVAL_MINUTES)
        self._spacing = timedelta(seconds=HISTORY_MIN_SPACING_S)

    def _emit(self, ts: datetime) -> None:
        sample = build_sample(
            self.inputs,
            self._current,
            ts,
            self.system_unit,
            self.max_age,
            self.gaps,
            self.neighbor_offsets,
            self.adapters.get(self._current),
        )
        if self.samples and self._last_ts is not None and ts - self._last_ts < self._spacing:
            # Coalesce bursts: keep the timestamp of the first change, latest values.
            first = self.samples[-1]
            self.samples[-1] = Sample(
                ts=first.ts,
                indoor_c=sample.indoor_c,
                outdoor_c=sample.outdoor_c,
                effort=sample.effort,
                excluded=sample.excluded,
                setpoint_c=sample.setpoint_c,
                neighbor_c=sample.neighbor_c,
                weather_c=sample.weather_c,
                cloud_pct=sample.cloud_pct,
                window_open=sample.window_open,
            )
            return
        self.samples.append(sample)
        self._last_ts = ts

    def _fill_until(self, ts: datetime) -> None:
        """Carry the last states forward on the grid up to (excluding) ``ts``.

        Never further than ``HISTORY_MAX_CARRY_MINUTES`` past the last recorder row.
        """
        # carried forward once the entity the zone depends on is known: the climate (it
        # marks samples excluded while invalid), else the indoor sensor
        key = self.inputs.climate or self.inputs.indoor_entity
        if self._last_ts is None or key is None or self._current.get(key) is None:
            return
        assert self._last_row_ts is not None
        limit = self._last_row_ts + self._max_carry
        step = self._last_ts + self._grid
        while step < ts and step <= limit:
            self._emit(step)
            step += self._grid

    def feed(self, rows: dict[str, list[State]]) -> None:
        """Reduce one window (``{entity_id: chronological states}``)."""
        events: list[tuple[datetime, int, str, State]] = []
        for entity_id, states in rows.items():
            if entity_id not in self._current:
                continue
            for index, state in enumerate(states):
                events.append((state.last_updated, index, entity_id, state))
        events.sort(key=lambda e: (e[0], e[1]))
        pending_ts: datetime | None = None
        for ts, _index, entity_id, state in events:
            if pending_ts is not None and ts != pending_ts:
                self._emit(pending_ts)
                pending_ts = None
            if pending_ts is None:
                self._fill_until(ts)
            self._current[entity_id] = state
            self.gaps.update(entity_id, ts)
            self._last_row_ts = ts
            pending_ts = ts
        if pending_ts is not None:
            self._emit(pending_ts)

    def finish(self, end: datetime) -> list[Sample]:
        """Carry the last states forward up to ``end`` and return the samples."""
        self._fill_until(end)
        return self.samples


def reduce_states(
    inputs: ZoneInputs,
    system_unit: str,
    windows: Iterable[dict[str, list[State]]],
    end: datetime,
    max_age: timedelta | None = None,
    neighbor_offsets: dict[str, float] | None = None,
) -> list[Sample]:
    """Reduce chronological windows of state rows (pure helper, used by tests)."""
    reducer = HistoryReducer(inputs, system_unit, max_age, neighbor_offsets)
    for rows in windows:
        reducer.feed(rows)
    return reducer.finish(end)


def _fetch_states(
    hass: HomeAssistant, entity_ids: list[str], start: datetime, end: datetime
) -> dict[str, list[State]]:
    """Read every state row (attributes included) of the inputs. Recorder executor."""
    from homeassistant.components.recorder import history

    result = history.get_significant_states(
        hass,
        start,
        end,
        entity_ids=entity_ids,
        include_start_time_state=True,
        significant_changes_only=False,
        minimal_response=False,
        no_attributes=False,
    )
    return {
        entity_id: [s for s in states if isinstance(s, State)]
        for entity_id, states in result.items()
    }


def _load_chunked(
    hass: HomeAssistant,
    inputs: ZoneInputs,
    system_unit: str,
    start: datetime,
    end: datetime,
    max_age: timedelta | None = None,
    neighbor_offsets: dict[str, float] | None = None,
    gaps: GapTracker | None = None,
) -> list[Sample]:
    """Query the recorder window by window and reduce each one (recorder executor)."""
    reducer = HistoryReducer(inputs, system_unit, max_age, neighbor_offsets)
    if gaps is not None:
        reducer.gaps = gaps  # a private tracker of the caller: merged on the event loop
    window = timedelta(days=HISTORY_CHUNK_DAYS)
    entity_ids = inputs.state_entities
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + window, end)
        reducer.feed(_fetch_states(hass, entity_ids, chunk_start, chunk_end))
        chunk_start = chunk_end
    return reducer.finish(end)


async def async_load_zone_history(
    hass: HomeAssistant,
    inputs: ZoneInputs,
    days: float,
    max_age: timedelta | None = None,
    neighbor_offsets: dict[str, float] | None = None,
    gaps: GapTracker | None = None,
) -> list[Sample]:
    """Load ``days`` of history as samples (empty when the recorder is unavailable).

    ``gaps``: the live tracker; the reporting gaps learnt during the replay are merged
    into it afterwards (the replay itself runs on a private tracker in the executor)."""
    if "recorder" not in hass.config.components:
        _LOGGER.debug(
            "Recorder not loaded, skipping history bootstrap for %s", inputs.indoor_entity
        )
        return []
    from homeassistant.components.recorder import get_instance
    from sqlalchemy.exc import SQLAlchemyError

    end = dt_util.utcnow()
    start = end - timedelta(days=days)
    system_unit = hass.config.units.temperature_unit
    replay = GapTracker() if gaps is not None else None
    try:
        samples = await get_instance(hass).async_add_executor_job(
            _load_chunked, hass, inputs, system_unit, start, end, max_age, neighbor_offsets, replay
        )
        if gaps is not None and replay is not None:
            gaps.merge(replay)
        return samples
    except (HomeAssistantError, SQLAlchemyError, KeyError, ValueError) as err:
        _LOGGER.warning("Could not read history for %s: %s", inputs.indoor_entity, err)
        return []


def _neighbor_series(
    stats: dict[str, list[Any]], entity_ids: tuple[str, ...]
) -> dict[str, dict[int, float]]:
    """``{neighbour: {hour start (epoch s): mean}}`` of the read statistics."""
    return {
        e: {int(h): v for h, v in _hour_values(stats.get(e), "mean").items()} for e in entity_ids
    }


def _hourly_neighbor_means(
    series: dict[str, dict[int, float]], offsets: dict[str, float] | None
) -> dict[int, float]:
    """``{hour start: neighbour mean}`` over the neighbours valid in that hour, de-biased
    by their offsets (``None``: zeros everywhere, as live before the offsets are known):
    the same ``neighbor_mean`` as the live sampling."""
    out: dict[int, float] = {}
    for hour in {h for s in series.values() for h in s}:
        mean = neighbor_mean({e: s.get(hour) for e, s in series.items()}, offsets or {})
        if mean is not None:
            out[hour] = mean
    return out


def _neighbor_points(
    stats: dict[str, list[Any]],
    entity_ids: tuple[str, ...],
    offsets: dict[str, float] | None = None,
) -> list[tuple[float, float]]:
    """Hourly neighbour mean (partial, de-biased, see ``neighbor_mean``) at mid-hour.
    ``offsets=None`` means zeros everywhere."""
    means = _hourly_neighbor_means(_neighbor_series(stats, entity_ids), offsets)
    return sorted((h + 1800.0, m) for h, m in means.items())


class StatisticsReadError(HomeAssistantError):
    """Reading the long-term statistics failed (the back-fill is not done)."""


async def _async_statistics(
    hass: HomeAssistant,
    inputs: ZoneInputs,
    entity_ids: set[str],
    start: datetime,
    end: datetime,
    types: set[str],
    what: str,
    strict: bool = False,
) -> dict[str, list[Any]]:
    """Hourly long-term statistics of ``entity_ids`` (empty when unavailable).

    Runs ``statistics_during_period`` in the recorder executor, in °C for temperature
    sensors. Empty when the recorder is not loaded or nothing is asked for. A failed read
    is logged and gives an empty result, or with ``strict`` raises
    :class:`StatisticsReadError` (not logged: the caller decides).
    """
    if not entity_ids or "recorder" not in hass.config.components:
        return {}
    from homeassistant.components.recorder import get_instance
    from homeassistant.components.recorder.statistics import statistics_during_period
    from homeassistant.const import UnitOfTemperature
    from sqlalchemy.exc import SQLAlchemyError

    try:
        return await get_instance(hass).async_add_executor_job(
            statistics_during_period,
            hass,
            start,
            end,
            entity_ids,
            "hour",
            {"temperature": UnitOfTemperature.CELSIUS},
            types,
        )
    except (HomeAssistantError, SQLAlchemyError, KeyError, ValueError) as err:
        if strict:
            raise StatisticsReadError(f"{what} statistics: {err}") from err
        _LOGGER.warning(
            "Could not read %s statistics for %s: %s",
            what,
            inputs.indoor_entity,
            err,
        )
        return {}


async def async_load_neighbor_offsets(
    hass: HomeAssistant,
    inputs: ZoneInputs,
    end: datetime,
    previous: dict[str, float] | None = None,
) -> dict[str, float] | None:
    """Neighbour offsets (:func:`neighbor_offsets`) from the last 30 days of long-term
    statistics, ``None`` when they cannot be read or there are fewer than two neighbours.
    Statistics outlive restarts, so the offsets never depend on uptime."""
    if len(inputs.neighbor_sensors) < 2:
        return None
    stats = await _async_statistics(
        hass,
        inputs,
        set(inputs.neighbor_sensors),
        end - timedelta(days=OFFSET_DAYS),
        end,
        {"mean"},
        "neighbour offset",
    )
    if not stats:
        return None
    return neighbor_offsets(_neighbor_series(stats, inputs.neighbor_sensors), previous=previous)


async def async_load_neighbor_statistics(
    hass: HomeAssistant,
    inputs: ZoneInputs,
    start: datetime,
    end: datetime,
    offsets: dict[str, float] | None = None,
) -> list[tuple[float, float]]:
    """Hourly mean neighbour temperature (°C) from the long-term statistics.

    The recorder keeps states for ``purge_keep_days`` (10 by default) but hourly means of
    measurement sensors for years: they rebuild the neighbour column of data older than
    the state history. Empty when unavailable.
    """
    stats = await _async_statistics(
        hass, inputs, set(inputs.neighbor_sensors), start, end, {"mean"}, "neighbour"
    )
    return _neighbor_points(stats, inputs.neighbor_sensors, offsets)


def _hour_values(rows: list[Any] | None, key: str) -> dict[int, float]:
    """``{hour start (epoch s): value}`` of the rows that have a finite ``key``."""
    out: dict[int, float] = {}
    for row in rows or []:
        value, ts = row.get(key), row.get("start")
        if value is None or ts is None:
            continue
        value = float(value)
        if math.isfinite(value):
            out[int(float(ts))] = value
    return out


def _percentile(values: list[float], q: float) -> float:
    """Linear-interpolated ``q``-quantile (0..1) of a non-empty list."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _raw_effort(rows: list[Any] | None) -> tuple[dict[int, float], bool]:
    """``({hour start: raw value}, from_sum)``: the hourly ``mean`` (percent, power) or,
    without a mean, the delta of ``sum`` against the previous hour (energy, only between
    consecutive hours)."""
    values = _hour_values(rows, "mean")
    if values:
        return values, False
    sums = _hour_values(rows, "sum")
    return {ts: max(0.0, v - sums[ts - 3600]) for ts, v in sums.items() if ts - 3600 in sums}, True


def _effort_is_percent(values: dict[int, float], percent: bool | None, from_sum: bool) -> bool:
    """``percent`` (None = unit unknown: a percentage when every value lies in 0..100)."""
    if from_sum:
        return False
    if percent is None:
        return all(0.0 <= v <= 100.0 for v in values.values())
    return percent


def _effort_by_hour(
    rows: list[Any] | None,
    percent: bool | None,
    scale_rows: list[Any] | None = None,
) -> dict[int, float]:
    """Mean heating effort 0..1 per hour from an effort / heat-source sensor.

    ``percent`` True: a ``%`` sensor, value / 100. Otherwise (power or energy): the hourly
    ``mean`` (power) or, without a mean, the delta of ``sum`` against the previous hour
    (energy), divided by the 95th percentile of ``scale_rows`` (the statistics of the whole
    archive window, so a re-import of a few days keeps the scale of the other hours;
    default: the loaded rows; nothing positive → no effort). ``None`` = unit unknown:
    treated as a percentage when every value lies in 0..100, else normalised. Always
    clamped to 0..1.
    """
    values, from_sum = _raw_effort(rows)
    if not values:
        return {}
    if _effort_is_percent(values, percent, from_sum):
        return {ts: min(1.0, max(0.0, v / 100.0)) for ts, v in values.items()}
    scale = _raw_effort(scale_rows)[0] if scale_rows is not None else values
    p95 = _percentile(list((scale or values).values()), 0.95)
    if p95 <= 0.0:
        return {}
    return {ts: min(1.0, max(0.0, v / p95)) for ts, v in values.items()}


def _unit_is_percent(hass: HomeAssistant, entity_id: str | None) -> bool | None:
    """True for a ``%`` sensor, False for another unit, None when the unit is unknown."""
    state = hass.states.get(entity_id) if entity_id else None
    unit = state.attributes.get(ATTR_UNIT_OF_MEASUREMENT) if state else None
    return None if not unit else unit == PERCENTAGE


async def async_load_statistics_rows(
    hass: HomeAssistant,
    inputs: ZoneInputs,
    start: datetime,
    end: datetime,
    scale_start: datetime | None = None,
    neighbor_offsets: dict[str, float] | None = None,
) -> list[HourRow]:
    """Hourly archive rows rebuilt from the long-term statistics (``F_BACKFILL``).

    The recorder keeps states for days but hourly statistics of measurement sensors for
    years, so this back-fills the archive far beyond the state history. Needs the indoor
    sensor (the climate entity has no statistics): without it, or without the recorder,
    the result is empty. Per UTC hour with an indoor mean:

    * ``t_mean`` = the indoor mean; ``t_start`` / ``t_end`` = the midpoint between this
      hour's mean and the previous / next hour's (the temperature at the hour boundary,
      assuming each mean sits at mid-hour). The hour must follow an hour that has a mean,
      otherwise its start is unknown and it is not emitted (so the first hour of the window
      is dropped: 48 hours of statistics give 47 rows). Without a following hour (last
      hour of the window, or before a gap) ``t_end`` falls back to the hour's own mean, as
      the roll-up does at the end of the ring, and the hour counts half (``valid_min``
      30): its end is a guess; a later import that knows the next hour replaces it.
    * ``out_sensor`` = the outdoor sensor's mean; ``out_weather`` is ``None`` (weather
      entities have no statistics); ``nb_mean`` = the partial, offset-corrected mean over
      the neighbour sensors that have a value that hour (``neighbor_mean``, with the
      stored ``neighbor_offsets``; zeros when none are known yet).
    * ``u_mean`` / ``q_mean`` from the effort sensor (else the heat source): see
      :func:`_effort_by_hour`; ``None`` when neither has statistics. A power or energy
      sensor is scaled by its 95th percentile from ``scale_start`` to ``end`` when
      ``scale_start`` is before ``start`` (one more query, of that sensor only): a
      re-import of the last days then keeps the scale of the rest of the archive.
    * ``sun`` / ``setpoint`` are ``None``; ``valid_min`` is 60 (30, see above);
      ``flags`` is ``F_BACKFILL``.

    Raises :class:`StatisticsReadError` when a read fails (also the scale read: no row
    is returned with a wrong scale), so a failed back-fill is never taken for done.
    """
    indoor_id = inputs.room_sensor
    if not indoor_id:
        return []
    effort_id = inputs.effort_sensor or inputs.heat_source
    ids = {e for e in (indoor_id, inputs.outdoor_sensor, effort_id, *inputs.neighbor_sensors) if e}
    stats = await _async_statistics(
        hass, inputs, ids, start, end, {"mean", "state", "sum"}, "hourly", strict=True
    )
    if not stats.get(indoor_id):
        return []
    percent = _unit_is_percent(hass, effort_id) if effort_id else None
    scale_rows = None
    if effort_id and scale_start is not None and scale_start < start:
        # deciding needs a pass over the effort rows: in the executor too
        types = await hass.async_add_executor_job(_scale_types, stats.get(effort_id), percent)
        if types is not None:
            scale = await _async_statistics(
                hass, inputs, {effort_id}, scale_start, end, types, "effort scale", strict=True
            )
            scale_rows = scale.get(effort_id)
    # building 730 days of rows takes ~0.1 s: never on the event loop
    return await hass.async_add_executor_job(
        _build_statistics_rows,
        stats,
        inputs,
        effort_id,
        percent,
        scale_rows,
        neighbor_offsets,
    )


def _scale_types(rows: list[Any] | None, percent: bool | None) -> set[str] | None:
    """Statistic types to read for the scale of a power / energy effort sensor (``None``:
    no scale needed: no data, or a percentage)."""
    raw, from_sum = _raw_effort(rows)
    if not raw or _effort_is_percent(raw, percent, from_sum):
        return None
    return {"sum"} if from_sum else {"mean"}


def _build_statistics_rows(
    stats: dict[str, list[Any]],
    inputs: ZoneInputs,
    effort_id: str | None,
    percent: bool | None,
    scale_rows: list[Any] | None,
    offsets: dict[str, float] | None = None,
) -> list[HourRow]:
    """The rows of :func:`async_load_statistics_rows` from the read statistics (pure,
    CPU-bound: run in the executor)."""
    indoor = _hour_values(stats.get(inputs.room_sensor or ""), "mean")
    if not indoor:
        return []
    outdoor = _hour_values(stats.get(inputs.outdoor_sensor or ""), "mean")
    neighbors = _hourly_neighbor_means(_neighbor_series(stats, inputs.neighbor_sensors), offsets)
    effort = _effort_by_hour(stats.get(effort_id), percent, scale_rows) if effort_id else {}
    unheated = inputs.unheated  # no heat source of its own: u ≡ 0 in every hour
    rows: list[HourRow] = []
    for ts in sorted(indoor):
        mean = indoor[ts]
        before, after = indoor.get(ts - 3600), indoor.get(ts + 3600)
        if before is None:
            continue
        u = 0.0 if unheated else effort.get(ts)
        rows.append(
            HourRow(
                ts=ts,
                t_start=(before + mean) / 2.0,
                t_end=mean if after is None else (mean + after) / 2.0,
                t_mean=mean,
                out_sensor=outdoor.get(ts),
                out_weather=None,
                nb_mean=neighbors.get(int(ts)),
                u_mean=u,
                q_mean=u,
                sun=None,
                setpoint=None,
                valid_min=60 if after is not None else 30,
                flags=F_BACKFILL,
            )
        )
    return rows
