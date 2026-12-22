"""Deprecated alias of :mod:`rtm_core.ring` (``Grid`` is now ``FineRing``); kept one release."""

from __future__ import annotations

from .ring import *  # noqa: F403
from .ring import FineRing, Grid, ceil_ts, dt_of, floor_ts, resample, ts_of

__all__ = ["FineRing", "Grid", "ceil_ts", "dt_of", "floor_ts", "resample", "ts_of"]
