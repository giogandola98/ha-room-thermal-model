"""Solar elevation (NOAA approximation, ~0.5° accuracy; stdlib only)."""

from __future__ import annotations

import math
from datetime import UTC, datetime


def elevation_deg(ts: float, latitude: float, longitude: float) -> float:
    """Elevation of the sun above the horizon in degrees at epoch ``ts``."""
    d = datetime.fromtimestamp(ts, tz=UTC)
    hours = d.hour + d.minute / 60.0 + d.second / 3600.0
    g = 2.0 * math.pi / 365.0 * (d.timetuple().tm_yday - 1 + (hours - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(g)
        - 0.032077 * math.sin(g)
        - 0.014615 * math.cos(2 * g)
        - 0.040849 * math.sin(2 * g)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(g)
        + 0.070257 * math.sin(g)
        - 0.006758 * math.cos(2 * g)
        + 0.000907 * math.sin(2 * g)
        - 0.002697 * math.cos(3 * g)
        + 0.00148 * math.sin(3 * g)
    )
    true_solar_min = hours * 60.0 + eqtime + 4.0 * longitude
    hour_angle = math.radians(true_solar_min / 4.0 - 180.0)
    lat = math.radians(latitude)
    cos_zenith = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(
        hour_angle
    )
    return math.degrees(math.asin(max(-1.0, min(1.0, cos_zenith))))
