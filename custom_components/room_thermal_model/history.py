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
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from .const import (
    HISTORY_CHUNK_DAYS,
    HISTORY_MAX_CARRY_MINUTES,
    HISTORY_MIN_SPACING_S,
    SAMPLE_INTERVAL_MINUTES,
)
from .inputs import ZoneInputs, build_sample
from .rtm_core.base import Sample

_LOGGER = logging.getLogger(__name__)


class HistoryReducer:
    """Incrementally turn chronological state rows into samples."""

    def __init__(
        self, inputs: ZoneInputs, system_unit: str, max_age: timedelta | None = None
    ) -> None:
        self.inputs = inputs
        self.system_unit = system_unit
        self.max_age = max_age
        self.samples: list[Sample] = []
        self._current: dict[str, State | None] = dict.fromkeys(inputs.sample_entities)
        self._last_ts: datetime | None = None
        self._last_row_ts: datetime | None = None
        self._max_carry = timedelta(minutes=HISTORY_MAX_CARRY_MINUTES)
        self._grid = timedelta(minutes=SAMPLE_INTERVAL_MINUTES)
        self._spacing = timedelta(seconds=HISTORY_MIN_SPACING_S)

    def _emit(self, ts: datetime) -> None:
        sample = build_sample(self.inputs, self._current, ts, self.system_unit, self.max_age)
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
            )
            return
        self.samples.append(sample)
        self._last_ts = ts

    def _fill_until(self, ts: datetime) -> None:
        """Carry the last states forward on the grid up to (excluding) ``ts``.

        Never further than ``HISTORY_MAX_CARRY_MINUTES`` past the last recorder row.
        """
        if self._last_ts is None or self._current.get(self.inputs.climate) is None:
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
) -> list[Sample]:
    """Reduce chronological windows of state rows (pure helper, used by tests)."""
    reducer = HistoryReducer(inputs, system_unit, max_age)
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
) -> list[Sample]:
    """Query the recorder window by window and reduce each one (recorder executor)."""
    reducer = HistoryReducer(inputs, system_unit, max_age)
    window = timedelta(days=HISTORY_CHUNK_DAYS)
    entity_ids = inputs.sample_entities
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + window, end)
        reducer.feed(_fetch_states(hass, entity_ids, chunk_start, chunk_end))
        chunk_start = chunk_end
    return reducer.finish(end)


async def async_load_zone_history(
    hass: HomeAssistant, inputs: ZoneInputs, days: float, max_age: timedelta | None = None
) -> list[Sample]:
    """Load ``days`` of history as samples (empty when the recorder is unavailable)."""
    if "recorder" not in hass.config.components:
        _LOGGER.debug("Recorder not loaded, skipping history bootstrap for %s", inputs.climate)
        return []
    from homeassistant.components.recorder import get_instance
    from sqlalchemy.exc import SQLAlchemyError

    end = dt_util.utcnow()
    start = end - timedelta(days=days)
    system_unit = hass.config.units.temperature_unit
    try:
        return await get_instance(hass).async_add_executor_job(
            _load_chunked, hass, inputs, system_unit, start, end, max_age
        )
    except (HomeAssistantError, SQLAlchemyError, KeyError, ValueError) as err:
        _LOGGER.warning("Could not read history for %s: %s", inputs.climate, err)
        return []


def _neighbor_points(
    stats: dict[str, list[Any]], entity_ids: tuple[str, ...]
) -> list[tuple[float, float]]:
    """Hourly mean of all neighbours (hours where every one has a mean), at mid-hour."""
    per_hour: dict[float, list[float]] = {}
    for entity_id in entity_ids:
        for row in stats.get(entity_id, []):
            mean = row.get("mean")
            start = row.get("start")
            if mean is None or start is None:
                continue
            per_hour.setdefault(float(start), []).append(float(mean))
    return sorted(
        (start + 1800.0, sum(vals) / len(vals))
        for start, vals in per_hour.items()
        if len(vals) == len(entity_ids)
    )


async def async_load_neighbor_statistics(
    hass: HomeAssistant, inputs: ZoneInputs, start: datetime, end: datetime
) -> list[tuple[float, float]]:
    """Hourly mean neighbour temperature (°C) from the long-term statistics.

    The recorder keeps states for ``purge_keep_days`` (10 by default) but hourly means of
    measurement sensors for years: they rebuild the neighbour column of data older than
    the state history. Empty when unavailable.
    """
    if not inputs.neighbor_sensors or "recorder" not in hass.config.components:
        return []
    from homeassistant.components.recorder import get_instance
    from homeassistant.components.recorder.statistics import statistics_during_period
    from homeassistant.const import UnitOfTemperature
    from sqlalchemy.exc import SQLAlchemyError

    try:
        stats = await get_instance(hass).async_add_executor_job(
            statistics_during_period,
            hass,
            start,
            end,
            set(inputs.neighbor_sensors),
            "hour",
            {"temperature": UnitOfTemperature.CELSIUS},
            {"mean"},
        )
    except (HomeAssistantError, SQLAlchemyError, KeyError, ValueError) as err:
        _LOGGER.warning("Could not read neighbour statistics for %s: %s", inputs.climate, err)
        return []
    return _neighbor_points(stats, inputs.neighbor_sensors)
