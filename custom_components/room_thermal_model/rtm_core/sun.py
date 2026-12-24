"""Solar elevation and azimuth (NOAA approximation, ~0.5° accuracy). :func:`elevation_deg`
and :func:`azimuth_deg` are stdlib only; :func:`elevations_deg` / :func:`positions_deg`
are their numpy twins for whole columns. Azimuth in degrees clockwise from north
(90 = east, 180 = south)."""

from __future__ import annotations

import math
from datetime import UTC, datetime


def _angles(ts: float, longitude: float) -> tuple[float, float]:
    """``(declination, hour angle)`` in radians at epoch ``ts``."""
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
    return decl, math.radians(true_solar_min / 4.0 - 180.0)


def elevation_deg(ts: float, latitude: float, longitude: float) -> float:
    """Elevation of the sun above the horizon in degrees at epoch ``ts``."""
    decl, hour_angle = _angles(ts, longitude)
    lat = math.radians(latitude)
    cos_zenith = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(
        hour_angle
    )
    return math.degrees(math.asin(max(-1.0, min(1.0, cos_zenith))))


def azimuth_deg(ts: float, latitude: float, longitude: float) -> float:
    """Azimuth of the sun in degrees clockwise from north at epoch ``ts`` (0..360)."""
    decl, hour_angle = _angles(ts, longitude)
    lat = math.radians(latitude)
    az = math.atan2(
        math.sin(hour_angle), math.cos(hour_angle) * math.sin(lat) - math.tan(decl) * math.cos(lat)
    )
    return (math.degrees(az) + 180.0) % 360.0


def _angles_np(ts, longitude: float):
    """:func:`_angles` for an array of epoch seconds."""
    import numpy as np

    t = np.asarray(ts, dtype=float)
    days = np.floor(t / 86400.0)
    hours = (t - days * 86400.0) / 3600.0
    # day of the year per distinct day (the calendar conversion is the slow part)
    uniq, inv = np.unique(days.astype("int64"), return_inverse=True)
    date = np.datetime64("1970-01-01", "D") + uniq
    yday_u = (date - date.astype("datetime64[Y]").astype("datetime64[D]")).astype(float) + 1.0
    yday = yday_u[inv.reshape(t.shape)]
    g = 2.0 * math.pi / 365.0 * (yday - 1 + (hours - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(g)
        - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g)
        - 0.040849 * np.sin(2 * g)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )
    true_solar_min = hours * 60.0 + eqtime + 4.0 * longitude
    return decl, np.radians(true_solar_min / 4.0 - 180.0)


def elevations_deg(ts, latitude: float, longitude: float):
    """:func:`elevation_deg` for an array of epoch seconds (numpy, same formula): the fit
    needs the sun of every ring and archive row (two years of hours in about 1 ms)."""
    import numpy as np

    decl, hour_angle = _angles_np(ts, longitude)
    lat = math.radians(latitude)
    cos_zenith = math.sin(lat) * np.sin(decl) + math.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.degrees(np.arcsin(np.clip(cos_zenith, -1.0, 1.0)))


def positions_deg(ts, latitude: float, longitude: float):
    """``(elevation, azimuth)`` arrays for an array of epoch seconds (numpy twins of
    :func:`elevation_deg` and :func:`azimuth_deg`)."""
    import numpy as np

    decl, hour_angle = _angles_np(ts, longitude)
    lat = math.radians(latitude)
    cos_zenith = math.sin(lat) * np.sin(decl) + math.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    elev = np.degrees(np.arcsin(np.clip(cos_zenith, -1.0, 1.0)))
    az = np.arctan2(
        np.sin(hour_angle), np.cos(hour_angle) * math.sin(lat) - np.tan(decl) * math.cos(lat)
    )
    return elev, (np.degrees(az) + 180.0) % 360.0
