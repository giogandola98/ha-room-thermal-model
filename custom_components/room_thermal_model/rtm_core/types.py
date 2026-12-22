"""Shared plain data types of the core (no Home Assistant, no I/O)."""

from __future__ import annotations

from typing import NamedTuple

# HourRow.flags bits
F_THROTTLE = 1  # valve/burner throttling suspected during the hour
F_WINDOW = 2  # window-open episode inside the hour
F_EXCLUDED = 4  # user-excluded period inside the hour
F_GLITCH = 8  # suspected sensor glitch inside the hour (rows kept in the means)
F_BACKFILL = 16  # row rebuilt from recorder history, not observed live
F_LEGACY = 32  # row migrated from a pre-v1 store


class HourRow(NamedTuple):
    """One hour of the permanent archive. Temperatures in °C; ``ts`` = UTC epoch seconds
    at the start of the hour. ``None`` marks a missing value."""

    ts: int
    t_start: float
    t_end: float
    t_mean: float
    out_sensor: float | None
    out_weather: float | None
    nb_mean: float | None
    u_mean: float | None  # mean heating effort 0..1
    q_mean: float | None  # mean extra/auxiliary heat input
    sun: float | None  # mean solar gain index
    setpoint: float | None
    valid_min: int  # minutes of valid data inside the hour (0..60)
    flags: int
