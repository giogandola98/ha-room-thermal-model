"""Outdoor temperature by outdoor mode, sun-proof (spec §3.5).

The ring and the archive store the raw outdoor sensor and the raw weather-entity value
side by side; the outdoor mode is applied when they are read, so changing the mode never
rewrites the data. Modes:

- ``sensor``: the sensor, else the weather; ``weather``: the weather, else the sensor;
  ``min``: the lower of the two, else whichever has a value (the v0.5 modes, unchanged);
- ``auto``: with a weather value, ``T_out = weather + offset``, where ``offset`` is the
  mean of ``sensor − weather`` while the sun is below :data:`NIGHT_ELEVATION_DEG` over
  the last :data:`OFFSET_DAYS` days: the forecast source calibrated on the local sensor,
  immune to sun on the sensor. Without a weather value: the sensor, whose daytime values
  are capped by :func:`shade_cap` (the line between the sunrise and the sunset readings
  + :data:`SHADE_CAP_MARGIN_K`) while the sensor is *exposed*.

Exposure: per solar day the *excess* is the largest hourly mean of ``sensor − weather``
while the sun is up, minus the night offset; a day without weather values measures it
against the sunrise–sunset line instead (true afternoon warming counts there too). The
sensor is exposed when the excess exceeded :data:`EXPOSED_EXCESS_K` on at least
:data:`EXPOSED_MIN_DAYS` of the last :data:`EXPOSURE_DAYS` days; ``sun_excess_k`` is the
:data:`EXPOSED_MIN_DAYS`-th largest daily excess of those days, so ``exposed`` ⇔
``sun_excess_k > EXPOSED_EXCESS_K``.

Two implementations of the same rules: :class:`OutdoorCalibration` keeps compact daily
sums of the live samples (persisted with the zone), :func:`effective_series` computes
everything from whole columns at fit time (ring and archive, vectorised). A *solar day*
starts at local solar midnight (UTC midnight shifted by the longitude), so sunrise, noon
and sunset fall in one day everywhere.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

NIGHT_ELEVATION_DEG = -3.0  # the sun below this: sensor and weather agree (no sun)
DAY_ELEVATION_DEG = 0.0  # the sun above the horizon: daytime (excess, shade cap)
OFFSET_DAYS = 7  # the night offset: mean over the last 7 days
EXPOSURE_DAYS = 14  # exposure: counted over the last 14 days
EXPOSED_EXCESS_K = 3.0  # a day with the sensor this much above the weather + offset ...
EXPOSED_MIN_DAYS = 3  # ... on this many days: exposed
SHADE_CAP_MARGIN_K = 1.0  # shade cap: the sunrise–sunset line + this
READING_MAX_AGE_S = 7200.0  # a sunrise / sunset reading at most this far from the crossing
MODES = ("sensor", "weather", "min", "auto")


def solar_day(ts: float, longitude: float) -> int:
    """Index of the solar day of epoch ``ts`` (starts at local solar midnight)."""
    return math.floor((ts + longitude * 240.0) / 86400.0)


def _hour_of_day(ts: float, longitude: float) -> int:
    return int(((ts + longitude * 240.0) % 86400.0) // 3600.0)


def _f(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


class OutdoorCalibration:
    """Live night offset and sun exposure of the outdoor sensor (module docstring).

    Keeps, per solar day of the last :data:`EXPOSURE_DAYS` days: the night sum / count of
    ``sensor − weather``; per daytime hour the sums of ``sensor − weather``, of the sensor
    and of the timestamps (a linear line's mean over an hour is its value at the hour's
    mean time, so the sunrise–sunset excess needs no samples); the sunrise and sunset
    readings. ``longitude`` only places the solar day; it is not persisted."""

    def __init__(self, longitude: float = 0.0) -> None:
        self.longitude = float(longitude)
        self._days: dict[int, dict[str, Any]] = {}
        # the last sensor reading with the sun down: the sunrise reading of the next day
        self._night_reading: tuple[float, float] | None = None
        self._was_day = False

    # -- updates --------------------------------------------------------------------------
    def update(
        self, ts: float, sensor: float | None, weather: float | None, elevation: float
    ) -> None:
        """One observation: raw sensor and weather (°C or None) and the sun's elevation
        (degrees) at epoch ``ts``. Observations come in time order (an older one is
        ignored)."""
        sensor, weather = _f(sensor), _f(weather)
        day_k = solar_day(ts, self.longitude)
        newest = max(self._days) if self._days else None
        if newest is not None and day_k < newest:
            return
        d = self._days.setdefault(day_k, _new_day())
        if newest is None or day_k > newest:
            self._expire(day_k)
        is_day = elevation > DAY_ELEVATION_DEG
        if sensor is not None and weather is not None and elevation < NIGHT_ELEVATION_DEG:
            d["ns"] += sensor - weather
            d["nc"] += 1
        if is_day:
            if d["rise"] is None and self._night_reading is not None:
                t0, c0 = self._night_reading
                if ts - t0 <= READING_MAX_AGE_S and solar_day(t0, self.longitude) == day_k:
                    d["rise"] = [t0, c0]
            if sensor is not None:
                b = d["bins"].setdefault(str(_hour_of_day(ts, self.longitude)), [0.0] * 5)
                if weather is not None:
                    b[0] += sensor - weather
                    b[1] += 1
                b[2] += sensor
                b[3] += ts
                b[4] += 1
        else:
            if self._was_day and d["set"] is None and sensor is not None:
                d["set"] = [ts, sensor]
            if sensor is not None:
                self._night_reading = (ts, sensor)
        self._was_day = is_day

    def _expire(self, newest: int) -> None:
        for k in [k for k in self._days if k <= newest - EXPOSURE_DAYS]:
            del self._days[k]

    # -- results --------------------------------------------------------------------------
    @property
    def has_data(self) -> bool:
        """Any day observed (within the last :data:`EXPOSURE_DAYS` days)."""
        return bool(self._days)

    @property
    def n_days(self) -> int:
        """Solar days observed within the last :data:`EXPOSURE_DAYS` days."""
        return len(self._days)

    @property
    def offset(self) -> float | None:
        """Mean night ``sensor − weather`` (K) of the last :data:`OFFSET_DAYS` days;
        ``None`` before the first night with both values."""
        if not self._days:
            return None
        return self._offset_at(max(self._days))

    def _offset_at(self, day_k: int) -> float | None:
        s = c = 0.0
        for k, d in self._days.items():
            if day_k - OFFSET_DAYS < k <= day_k:
                s += d["ns"]
                c += d["nc"]
        return s / c if c else None

    def _day_excess(self, day_k: int) -> float | None:
        d = self._days[day_k]
        bins = [b for b in d["bins"].values() if b[4] > 0]
        with_wx = [b[0] / b[1] for b in bins if b[1] > 0]
        if with_wx:
            off = self._offset_at(day_k)
            return max(with_wx) - (off if off is not None else 0.0)
        line = _line_fn(d["rise"], d["set"])
        if line is None or d["set"] is None:
            return None  # the line is known once the sun has set
        return max(b[2] / b[4] - line(b[3] / b[4]) for b in bins) if bins else None

    @property
    def sun_excess_k(self) -> float | None:
        """The :data:`EXPOSED_MIN_DAYS`-th largest daily excess (K) of the last
        :data:`EXPOSURE_DAYS` days (``None`` with fewer measured days)."""
        ex = sorted((e for k in self._days if (e := self._day_excess(k)) is not None), reverse=True)
        return ex[EXPOSED_MIN_DAYS - 1] if len(ex) >= EXPOSED_MIN_DAYS else None

    @property
    def exposed(self) -> bool:
        """The sensor is in the sun: excess > 3 K on ≥ 3 of the last 14 days."""
        e = self.sun_excess_k
        return e is not None and e > EXPOSED_EXCESS_K

    def day_anchor(self, ts: float) -> tuple[float, float, float | None, float | None] | None:
        """``(sunrise_ts, sunrise_c, sunset_ts, sunset_c)`` of the solar day of ``ts`` for
        the shade cap (the sunset ones ``None`` until the sun has set); ``None`` before
        the day's sunrise reading."""
        d = self._days.get(solar_day(ts, self.longitude))
        if d is None or d["rise"] is None:
            return None
        rise, st = d["rise"], d["set"]
        return (rise[0], rise[1], None if st is None else st[0], None if st is None else st[1])

    # -- persistence ----------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "days": {str(k): v for k, v in sorted(self._days.items())},
            "night_reading": None if self._night_reading is None else list(self._night_reading),
            "was_day": self._was_day,
        }

    @classmethod
    def from_dict(cls, data: Any, longitude: float = 0.0) -> OutdoorCalibration:
        """Restore; anything unreadable starts afresh (the calibration rebuilds in days)."""
        cal = cls(longitude)
        if not isinstance(data, dict) or data.get("version") != 1:
            return cal
        try:
            for k, v in (data.get("days") or {}).items():
                day = _new_day()
                day["ns"], day["nc"] = float(v["ns"]), int(v["nc"])
                for h, b in (v.get("bins") or {}).items():
                    vals = [float(x) for x in b]
                    if len(vals) != 5 or not 0 <= int(h) < 24:
                        raise ValueError("bin")
                    day["bins"][str(int(h))] = vals
                for key in ("rise", "set"):
                    r = v.get(key)
                    day[key] = None if r is None else [float(r[0]), float(r[1])]
                cal._days[int(k)] = day
            nr = data.get("night_reading")
            cal._night_reading = None if nr is None else (float(nr[0]), float(nr[1]))
            cal._was_day = bool(data.get("was_day", False))
        except (TypeError, ValueError, KeyError, IndexError):
            return cls(longitude)
        return cal


def _new_day() -> dict[str, Any]:
    return {"ns": 0.0, "nc": 0, "bins": {}, "rise": None, "set": None}


def _line_fn(rise: Any, sset: Any):
    """The sunrise–sunset line as a function of ts (flat at the sunrise reading until the
    sunset reading is known); ``None`` without a sunrise reading."""
    if rise is None:
        return None
    t0, c0 = float(rise[0]), float(rise[1])
    if sset is None or float(sset[0]) <= t0:
        return lambda t: c0
    t1, c1 = float(sset[0]), float(sset[1])
    return lambda t: c0 + (c1 - c0) * (t - t0) / (t1 - t0)


def effective_outdoor(
    mode: str,
    sensor: float | None,
    weather: float | None,
    cal: OutdoorCalibration | None,
    ts: float,
    elevation: float | None,
    day_anchor: tuple[float, float, float | None, float | None] | None,
) -> float | None:
    """The outdoor temperature (°C) the model uses now, by ``mode`` (module docstring).

    ``cal`` gives the offset and the exposure of ``auto``; ``elevation`` (degrees, None =
    unknown) and ``day_anchor`` (:meth:`OutdoorCalibration.day_anchor`) the shade cap of
    a sensor without a weather value."""
    sensor, weather = _f(sensor), _f(weather)
    if mode == "weather":
        return weather if weather is not None else sensor
    if mode == "min":
        if sensor is None or weather is None:
            return weather if sensor is None else sensor
        return min(sensor, weather)
    if mode != "auto":
        return sensor if sensor is not None else weather
    if weather is not None:
        off = cal.offset if cal is not None else None
        return weather + (off if off is not None else 0.0)
    if sensor is None:
        return None
    if (
        cal is None
        or not cal.exposed
        or elevation is None
        or elevation <= DAY_ELEVATION_DEG
        or day_anchor is None
    ):
        return sensor
    t0, c0, t1, c1 = day_anchor
    line = _line_fn((t0, c0), None if t1 is None or c1 is None else (t1, c1))
    assert line is not None
    if t1 is not None and ts >= t1:
        return sensor  # after the sunset reading: no cap
    return min(sensor, line(ts) + SHADE_CAP_MARGIN_K)


def shade_cap(series_ts, series_c, sunrise_ts, sunset_ts) -> np.ndarray:
    """Upper bound per point of ``series_c`` (°C at sorted epoch ``series_ts``): between a
    day's ``sunrise_ts[j]`` and ``sunset_ts[j]`` the line between the readings at those
    times + :data:`SHADE_CAP_MARGIN_K`; ``inf`` elsewhere. The sunrise reading is the last
    point at or before the sunrise, the sunset reading the first at or after the sunset,
    each within :data:`READING_MAX_AGE_S`; without a sunset reading the line is flat at
    the sunrise reading, without a sunrise reading there is no cap that day."""
    ts = np.asarray(series_ts, dtype=float)
    c = np.asarray(series_c, dtype=float)
    rise = np.asarray(sunrise_ts, dtype=float)
    sset = np.asarray(sunset_ts, dtype=float)
    cap = np.full(len(ts), np.inf)
    if not len(ts) or not len(rise):
        return cap
    i_r = np.searchsorted(ts, rise, "right") - 1
    ok_r = i_r >= 0
    i_r = np.clip(i_r, 0, len(ts) - 1)
    c_r = np.where(ok_r & (rise - ts[i_r] <= READING_MAX_AGE_S), c[i_r], np.nan)
    i_s = np.searchsorted(ts, sset, "left")
    ok_s = i_s < len(ts)
    i_s = np.clip(i_s, 0, len(ts) - 1)
    c_s = np.where(ok_s & (ts[i_s] - sset <= READING_MAX_AGE_S), c[i_s], np.nan)
    c_s = np.where(np.isfinite(c_s), c_s, c_r)
    j = np.searchsorted(rise, ts, "right") - 1
    jj = np.clip(j, 0, len(rise) - 1)
    inside = (j >= 0) & (ts > rise[jj]) & (ts < sset[jj]) & np.isfinite(c_r[jj])
    span = np.maximum(sset[jj] - rise[jj], 1.0)
    line = c_r[jj] + (c_s[jj] - c_r[jj]) * (ts - rise[jj]) / span
    cap[inside] = line[inside] + SHADE_CAP_MARGIN_K
    return cap


def _rolling_sum(x: np.ndarray, days: int) -> np.ndarray:
    """Sum over the trailing ``days`` entries (this one included)."""
    cs = np.concatenate(([0.0], np.cumsum(x, dtype=float)))
    idx = np.arange(len(x))
    return cs[idx + 1] - cs[np.maximum(0, idx + 1 - days)]


def _fill(x: np.ndarray, default: float) -> np.ndarray:
    """NaN entries take the previous finite value, leading ones the first (all NaN: the
    default)."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.full(len(x), default)
    idx = np.where(ok, np.arange(len(x)), -1)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(ok))
    idx[idx < 0] = first
    return x[idx]


def day_stats(ts, sensor, weather, elevation, longitude: float = 0.0) -> dict[str, np.ndarray]:
    """Per-row and per-solar-day calibration of whole sorted columns (the rules of
    :class:`OutdoorCalibration`, vectorised). Returns per row ``offset`` (K, the day's
    trailing 7-day night offset; days before the first night take the first known one,
    0 without any), ``exposed`` (bool, the day's trailing 14-day rule; a day whose window
    is shorter than 14 days and not exposed takes the next day the rule decides, so the
    start of the data is judged in hindsight) and ``cap`` (the shade cap, ``inf`` outside
    daytime); per day (``days``: solar day indices) ``day_offset``, ``excess`` (NaN = not
    measured), ``live_exposed`` (the trailing rule alone, as :class:`OutdoorCalibration`
    says it) and ``day_exposed``."""
    t = np.asarray(ts, dtype=float)
    s = np.asarray(sensor, dtype=float)
    w = np.asarray(weather, dtype=float)
    e = np.asarray(elevation, dtype=float)
    n = len(t)
    if not n:
        z = np.zeros(0)
        b = z.astype(bool)
        return {"offset": z, "exposed": b, "cap": z, "days": z.astype(int), "day_offset": z,
                "excess": z, "live_exposed": b, "day_exposed": b}  # fmt: skip
    shifted = t + longitude * 240.0
    dayk = np.floor(shifted / 86400.0).astype(np.int64)
    d0 = int(dayk[0])
    k = dayk - d0
    nd = int(k[-1]) + 1
    both = np.isfinite(s) & np.isfinite(w)
    diff = np.where(both, s - w, 0.0)
    night = both & (e < NIGHT_ELEVATION_DEG)
    nsum = np.bincount(k[night], diff[night], nd)
    ncnt = np.bincount(k[night], None, nd).astype(float)
    wsum, wcnt = _rolling_sum(nsum, OFFSET_DAYS), _rolling_sum(ncnt, OFFSET_DAYS)
    with np.errstate(invalid="ignore", divide="ignore"):
        day_off_raw = np.where(wcnt > 0, wsum / np.maximum(wcnt, 1.0), np.nan)
    day_off = _fill(day_off_raw, 0.0)
    # daytime hourly bins
    is_day = e > DAY_ELEVATION_DEG
    hb = ((shifted % 86400.0) // 3600.0).astype(np.int64)
    key = k * 24 + hb
    sel_w = is_day & both
    bsum = np.bincount(key[sel_w], diff[sel_w], nd * 24)
    bcnt = np.bincount(key[sel_w], None, nd * 24)
    with np.errstate(invalid="ignore", divide="ignore"):
        bmean = np.where(bcnt > 0, bsum / np.maximum(bcnt, 1), -np.inf).reshape(nd, 24)
    max_w = bmean.max(axis=1)
    # (as live: the offset known that day, 0 before the first night)
    excess_w = np.where(
        np.isfinite(max_w), max_w - np.where(np.isfinite(day_off_raw), day_off_raw, 0.0), np.nan
    )
    # sunrise / sunset rows per day: the row before the first and after the last daytime row
    idx = np.arange(n)
    first = np.full(nd, n, dtype=np.int64)
    last = np.full(nd, -1, dtype=np.int64)
    np.minimum.at(first, k[is_day], idx[is_day])
    np.maximum.at(last, k[is_day], idx[is_day])
    has = last >= 0
    rise_i = np.clip(first - 1, 0, n - 1)
    set_i = np.clip(last + 1, 0, n - 1)
    # a reading: a sensor value of the same solar day, not itself a daytime row, at
    # most READING_MAX_AGE_S from the crossing
    days_i = np.arange(nd)
    t_first, t_last = t[np.clip(first, 0, n - 1)], t[np.clip(last, 0, n - 1)]
    ok_rise = (
        has
        & (first - 1 >= 0)
        & (k[rise_i] == days_i)
        & ~is_day[rise_i]
        & np.isfinite(s[rise_i])
        & (t_first - t[rise_i] <= READING_MAX_AGE_S)
    )
    ok_set = (
        has
        & (last + 1 < n)
        & (k[set_i] == days_i)
        & ~is_day[set_i]
        & np.isfinite(s[set_i])
        & (t[set_i] - t_last <= READING_MAX_AGE_S)
    )
    rise_ts = np.where(ok_rise, t[rise_i], np.nan)
    set_ts = np.where(ok_set, t[set_i], np.nan)
    dd = np.nonzero(ok_rise)[0]
    # a day without its sunset reading ends its cap after its last daytime row (flat line)
    cap = shade_cap(t, s, rise_ts[dd], np.where(ok_set[dd], set_ts[dd], t_last[dd] + 1.0))
    cap = np.where(is_day, cap, np.inf)
    # the sunrise–sunset excess (days without weather): max hourly mean of sensor − line,
    # measured once the sun has set (as live)
    line = cap - SHADE_CAP_MARGIN_K
    sel_s = is_day & np.isfinite(s) & np.isfinite(line) & ok_set[k]
    lsum = np.bincount(key[sel_s], (s - np.where(np.isfinite(line), line, 0.0))[sel_s], nd * 24)
    lcnt = np.bincount(key[sel_s], None, nd * 24)
    with np.errstate(invalid="ignore", divide="ignore"):
        lmean = np.where(lcnt > 0, lsum / np.maximum(lcnt, 1), -np.inf).reshape(nd, 24)
    max_s = lmean.max(axis=1)
    excess = np.where(np.isfinite(excess_w), excess_w, np.where(np.isfinite(max_s), max_s, np.nan))
    over = np.where(np.isfinite(excess), excess > EXPOSED_EXCESS_K, False).astype(float)
    live_exposed = _rolling_sum(over, EXPOSURE_DAYS) >= EXPOSED_MIN_DAYS
    # in hindsight: a day whose trailing window is still short and not exposed takes the
    # next decided day (the first days of the data are not left uncorrected)
    decided = live_exposed | (np.arange(nd) >= EXPOSURE_DAYS - 1)
    later = _fill(np.where(decided, live_exposed, np.nan)[::-1].astype(float), 0.0)[::-1]
    day_exposed = np.where(decided, live_exposed, later > 0.5)
    return {
        "offset": day_off[k],
        "exposed": day_exposed[k],
        "cap": cap,
        "days": np.arange(nd) + d0,
        "day_offset": day_off_raw,
        "excess": excess,
        "live_exposed": live_exposed,
        "day_exposed": day_exposed,
    }


def effective_series(
    mode: str,
    ts,
    sensor,
    weather,
    elevation=None,
    longitude: float = 0.0,
) -> np.ndarray:
    """The outdoor column the model reads (°C, NaN = none) from the raw ``sensor`` and
    ``weather`` columns at sorted epoch ``ts``, by ``mode`` (module docstring).
    ``elevation`` (degrees per row) is needed by ``auto``; without it ``auto`` reads
    like ``sensor`` (no site known)."""
    s = np.asarray(sensor, dtype=float)
    w = np.asarray(weather, dtype=float)
    if mode == "weather":
        return np.where(np.isfinite(w), w, s)
    if mode == "min":
        return np.fmin(s, w)
    if mode != "auto" or elevation is None or not len(s):
        return np.where(np.isfinite(s), s, w)
    st = day_stats(ts, s, w, elevation, longitude)
    sensor_only = np.where(st["exposed"], np.minimum(s, st["cap"]), s)
    return np.where(np.isfinite(w), w + st["offset"], sensor_only)


__all__ = [
    "MODES",
    "OutdoorCalibration",
    "day_stats",
    "effective_outdoor",
    "effective_series",
    "shade_cap",
    "solar_day",
]
