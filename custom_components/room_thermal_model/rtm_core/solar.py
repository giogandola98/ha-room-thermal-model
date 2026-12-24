"""Solar proxy ``I_sun`` of the room equation (spec §3.5).

``I_sun`` = clear-sky global irradiance from the sun's elevation (Haurwitz:
``1098·cos z·exp(−0.059/cos z)`` W/m², pvlib ``clearsky.haurwitz``) / 1000 ×
the cloud factor ``0.35 + 0.65·(1 − cloud)`` (pvlib ``forecast``, v0.9.5) when the
weather entity reports ``cloud_coverage`` (else clear sky) × the facade projection of
the main window direction when one is set (else 1). A dimensionless index of about
0..1; the model's gain ``s`` (K/h per unit) is kept only by model selection.

The facade projection is the cosine of the angle between the sun and the horizontal
normal of a vertical facade: ``cos(elevation)·max(0, cos(azimuth − facade))``, 0 below
the horizon or behind the facade.
"""

from __future__ import annotations

import math

import numpy as np

# facade azimuths of the option's eight compass points (degrees clockwise from north)
DIRECTIONS = {
    "n": 0.0,
    "ne": 45.0,
    "e": 90.0,
    "se": 135.0,
    "s": 180.0,
    "sw": 225.0,
    "w": 270.0,
    "nw": 315.0,
}
NO_DIRECTION = ("none", "")
CLOUD_MIN_FACTOR = 0.35


def _facade_azimuth(direction: str | None) -> float | None:
    if direction is None or direction in NO_DIRECTION:
        return None
    try:
        return DIRECTIONS[direction]
    except KeyError:
        raise ValueError(f"unknown window direction: {direction!r}") from None


def clear_sky_ghi(elevation_deg: float) -> float:
    """Haurwitz clear-sky global horizontal irradiance in W/m² (0 below the horizon)."""
    if elevation_deg <= 0.0:
        return 0.0
    cz = math.sin(math.radians(elevation_deg))
    return 1098.0 * cz * math.exp(-0.059 / cz)


def cloud_factor(cloud_pct: float | None) -> float:
    """``0.35 + 0.65·(1 − cloud/100)`` (cloud clipped to 0..100 %); 1.0 when unknown."""
    if cloud_pct is None or cloud_pct != cloud_pct:
        return 1.0
    c = min(100.0, max(0.0, float(cloud_pct))) / 100.0
    return CLOUD_MIN_FACTOR + (1.0 - CLOUD_MIN_FACTOR) * (1.0 - c)


def facade_factor(sun_azimuth: float, sun_elevation: float, direction: str | None) -> float:
    """Projection of the sun on a vertical facade facing ``direction`` (one of
    :data:`DIRECTIONS`; ``None`` / ``"none"`` = not set → 1.0)."""
    fa = _facade_azimuth(direction)
    if fa is None:
        return 1.0
    if sun_elevation <= 0.0:
        return 0.0
    return max(
        0.0, math.cos(math.radians(sun_elevation)) * math.cos(math.radians(sun_azimuth - fa))
    )


def solar_index(
    elevation: np.ndarray,
    cloud_pct: np.ndarray | None,
    azimuth: np.ndarray | None,
    direction: str | None,
) -> np.ndarray:
    """``I_sun`` for arrays: :func:`clear_sky_ghi` / 1000 × :func:`cloud_factor` (NaN
    cloud = unknown → 1) × :func:`facade_factor` (``azimuth`` is needed only with a
    direction)."""
    el = np.asarray(elevation, dtype=float)
    cz = np.sin(np.radians(np.maximum(el, 1e-6)))
    with np.errstate(over="ignore", under="ignore"):
        ghi = np.where(el > 0.0, 1.098 * cz * np.exp(-0.059 / cz), 0.0)
    if cloud_pct is not None:
        c = np.clip(np.asarray(cloud_pct, dtype=float), 0.0, 100.0) / 100.0
        ghi = ghi * np.where(
            np.isfinite(c), CLOUD_MIN_FACTOR + (1.0 - CLOUD_MIN_FACTOR) * (1.0 - c), 1.0
        )
    fa = _facade_azimuth(direction)
    if fa is not None:
        if azimuth is None:
            raise ValueError("solar_index: a window direction needs the sun's azimuth")
        az = np.asarray(azimuth, dtype=float)
        proj = np.cos(np.radians(el)) * np.cos(np.radians(az - fa))
        ghi = ghi * np.where(el > 0.0, np.maximum(proj, 0.0), 0.0)
    return ghi
