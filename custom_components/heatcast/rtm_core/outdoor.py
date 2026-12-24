"""Outdoor temperature by outdoor mode, sun-proof (spec §3.5).

The ring and the archive store the raw outdoor sensor and the raw weather-entity value
side by side; the outdoor mode is applied when they are read, so changing the mode never
rewrites the data. Modes:

- ``sensor``: the sensor, else the weather; ``weather``: the weather, else the sensor;
  ``min``: the lower of the two, else whichever has a value (the v0.5 modes, unchanged);
- ``auto``: with a weather value, ``T_out = weather + offset``, where ``offset`` is the
  time-weighted mean of ``sensor − weather`` while the sun is below
  :data:`NIGHT_ELEVATION_DEG` over the last :data:`OFFSET_DAYS` days (a window without
  such nights carries the last known offset): the forecast source calibrated on the
  local sensor, immune to sun on the sensor. Without a weather value: the sensor, whose
  daytime values are capped by the *shade line* + :data:`SHADE_CAP_MARGIN_K` while the
  sensor is *exposed*, and left alone otherwise.

The shade line of a day starts at its sunrise reading (the last sensor value before the
sun rises) and runs to its sunset reading (the first one after it sets). Before the
sunset reading exists (today, or a day whose sunset reading was missed) it follows the
mean sunrise→sunset slope of the sunny days among the previous :data:`OFFSET_DAYS`
days; without any there is no cap.

Exposure, per solar day:

- with weather values: the day's *excess* is the largest hourly mean of
  ``sensor − weather`` while the sun is up, minus the night offset; a *sunny* day has
  an excess above :data:`EXPOSED_EXCESS_K`;
- without weather values the excess is measured against the shade line, once the
  sunset reading exists. The air itself warms after sunrise and peaks in the afternoon,
  so that excess alone is no sign of sun on the sensor. A sunny day needs both: the
  largest hourly excess within :data:`PEAK_WINDOW_H` hours of solar noon, and the
  morning excess normalised by the sun, ``Σ excess·sin(elevation) / Σ sin²(elevation)``
  over the daytime hours before noon, above :data:`LINE_EXPOSED_K`. A shaded sensor
  barely leaves its shade line before noon; a sensor in the sun is already up by its
  full sun-driven excess (tuned on clear-day profiles at 45° N: shaded sunrise-minimum
  days of 4–12 K range in January, April and July stay below 6.3, a sensor reading
  +10 K in the midday sun above 16).

The sensor is exposed when at least :data:`EXPOSED_MIN_DAYS` of the last
:data:`EXPOSURE_DAYS` days were sunny (a consistent sun excess, not one odd day).
``sun_excess_k`` is the :data:`EXPOSED_MIN_DAYS`-th largest daily excess of those days
(a day measured against the shade line counts with its excess only when it was sunny,
else 0). The repair has hysteresis (:attr:`OutdoorCalibration.sun_issue`): raised with
the exposure, cleared only after :data:`RELEASE_DAYS` consecutive days on which fewer
than :data:`EXPOSED_MIN_DAYS` days of the window were above the release level
(:data:`RELEASE_EXCESS_K`, or :data:`LINE_RELEASE_K` against the shade line).

Two implementations of the same rules: :class:`OutdoorCalibration` keeps compact daily
sums of the live samples (persisted with the zone), :func:`effective_series` computes
everything from whole columns at fit time (ring and archive, vectorised). Both weight a
reading by the time since the previous one, at most :data:`WEIGHT_MAX_S` (one ring
step), so a burst of samples does not outweigh the rest. A *solar day* starts at local
solar midnight (UTC midnight shifted by the longitude), so sunrise, noon and sunset fall
in one day everywhere.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

NIGHT_ELEVATION_DEG = -3.0  # the sun below this: sensor and weather agree (no sun)
DAY_ELEVATION_DEG = 0.0  # the sun above the horizon: daytime (excess, shade cap)
OFFSET_DAYS = 7  # the night offset (and the projected shade-line slope): last 7 days
EXPOSURE_DAYS = 14  # exposure: counted over the last 14 days
EXPOSED_EXCESS_K = 3.0  # a day with the sensor this much above the weather + offset ...
EXPOSED_MIN_DAYS = 3  # ... on this many days: exposed
RELEASE_EXCESS_K = 2.0  # the repair clears below this (hysteresis) ...
RELEASE_DAYS = 3  # ... for this many consecutive days
LINE_EXPOSED_K = 9.0  # without weather: the normalised morning excess of a sunny day
LINE_RELEASE_K = 6.0  # ... and its release level (2/3, like 2 K / 3 K)
PEAK_WINDOW_H = 1.5  # without weather: the excess peaks this close to solar noon
SHADE_CAP_MARGIN_K = 1.0  # shade cap: the shade line + this
READING_MAX_AGE_S = 7200.0  # a sunrise / sunset reading at most this far from the crossing
WEIGHT_MAX_S = 300.0  # a reading counts for the time since the previous one, at most this
MODES = ("sensor", "weather", "min", "auto")
_VERSION = 2
# the hourly bins (solar time) whose excess may be the peak: centres within the window
_PEAK_HOURS = [h for h in range(24) if abs(h + 0.5 - 12.0) <= PEAK_WINDOW_H]
_PEAK_LO, _PEAK_HI = min(_PEAK_HOURS), max(_PEAK_HOURS)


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


def _line_day(peak_hour: int, morning_k: float | None, lo: bool = False) -> bool:
    """A day measured against the shade line is sunny (``lo``: above the release level):
    the excess peaks near solar noon and the normalised morning excess is high."""
    level = LINE_RELEASE_K if lo else LINE_EXPOSED_K
    return _PEAK_LO <= peak_hour <= _PEAK_HI and morning_k is not None and morning_k > level


class OutdoorCalibration:
    """Live night offset and sun exposure of the outdoor sensor (module docstring).

    Keeps, per solar day of the last :data:`EXPOSURE_DAYS` days: the time-weighted night
    sum / weight of ``sensor − weather``; per daytime hour the weighted sums of
    ``sensor − weather``, of the sensor, of the timestamps and of ``sin(elevation)`` (a
    line's mean over an hour is its value at the hour's mean time, so the shade-line
    excess needs no samples); the sunrise and sunset readings; the day's offset, frozen
    when the day ends. ``longitude`` only places the solar day; it is not persisted."""

    def __init__(self, longitude: float = 0.0) -> None:
        self.longitude = float(longitude)
        self._days: dict[int, dict[str, Any]] = {}
        # the last observation with the sun down: the sunrise reading of the next day
        self._night_reading: tuple[float, float] | None = None
        self._was_day = False
        self._last_ts: float | None = None
        self._last_day_ts: float | None = None  # the last daytime observation
        self._carry: float | None = None  # the last known offset (a week without nights)
        # the repair's exposure episode (hysteresis)
        self._episode = False
        self._below = 0
        self._episode_excess: float | None = None
        self._results: dict[int, tuple[float | None, bool, bool]] = {}  # closed days

    # -- updates --------------------------------------------------------------------------
    def update(
        self, ts: float, sensor: float | None, weather: float | None, elevation: float
    ) -> None:
        """One observation: raw sensor and weather (°C or None) and the sun's elevation
        (degrees) at epoch ``ts``. Observations come in time order (an older one is
        ignored)."""
        ts = float(ts)
        if self._last_ts is not None and ts < self._last_ts:
            return
        sensor, weather = _f(sensor), _f(weather)
        day_k = solar_day(ts, self.longitude)
        newest = max(self._days) if self._days else None
        if newest is not None and day_k > newest:
            self._close_day(newest)
        if newest is None or day_k > newest:
            self._days[day_k] = _new_day()
            self._expire(day_k)
        d = self._days[day_k]
        w = WEIGHT_MAX_S if self._last_ts is None else min(ts - self._last_ts, WEIGHT_MAX_S)
        self._last_ts = ts
        is_day = elevation > DAY_ELEVATION_DEG
        if sensor is not None and weather is not None and elevation < NIGHT_ELEVATION_DEG:
            d["ns"] += (sensor - weather) * w
            d["nc"] += w
        if is_day:
            if not d["ds"]:  # the day's first daytime observation: the sunrise reading
                d["ds"] = True
                nr = self._night_reading
                if (
                    nr is not None
                    and ts - nr[0] <= READING_MAX_AGE_S
                    and solar_day(nr[0], self.longitude) == day_k
                ):
                    d["rise"] = [nr[0], nr[1]]
            if sensor is not None:
                b = d["bins"].setdefault(str(_hour_of_day(ts, self.longitude)), [0.0] * 6)
                if weather is not None:
                    b[0] += (sensor - weather) * w
                    b[1] += w
                b[2] += sensor * w
                b[3] += ts * w
                b[4] += w
                b[5] += math.sin(math.radians(elevation)) * w
            self._last_day_ts = ts
        else:
            if self._was_day:  # the first observation after sunset: the sunset reading
                last = self._last_day_ts
                if (
                    sensor is not None
                    and last is not None
                    and ts - last <= READING_MAX_AGE_S
                    and solar_day(last, self.longitude) == day_k
                ):
                    d["set"] = [ts, sensor]
            self._night_reading = None if sensor is None else (ts, sensor)
        self._was_day = is_day
        if self.exposed:
            self._episode = True
            self._below = 0
            ex = self.sun_excess_k
            if ex is not None:
                self._episode_excess = max(self._episode_excess or ex, ex)

    def _close_day(self, day_k: int) -> None:
        """The solar day ``day_k`` ended: freeze its offset, step the repair episode."""
        d = self._days[day_k]
        self._results.pop(day_k, None)
        off = self._window_offset(day_k)
        d["off"] = off if off is not None else self._carry
        if d["off"] is not None:
            self._carry = d["off"]
        if not self._episode or self._exposed_at(day_k):
            self._below = 0
            return
        if self._count(day_k, lo=True) < EXPOSED_MIN_DAYS:
            self._below += 1
            if self._below >= RELEASE_DAYS:
                self._episode, self._below, self._episode_excess = False, 0, None
        else:
            self._below = 0

    def _expire(self, newest: int) -> None:
        for k in [k for k in self._days if k <= newest - EXPOSURE_DAYS]:
            del self._days[k]
            self._results.pop(k, None)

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
        """Mean night ``sensor − weather`` (K) of the last :data:`OFFSET_DAYS` days (the
        last known one after a week without such nights); ``None`` before the first."""
        if not self._days:
            return self._carry
        return self._offset_at(max(self._days))

    def _window_offset(self, day_k: int) -> float | None:
        s = c = 0.0
        for k, d in self._days.items():
            if day_k - OFFSET_DAYS < k <= day_k:
                s += d["ns"]
                c += d["nc"]
        return s / c if c > 0 else None

    def _offset_at(self, day_k: int) -> float | None:
        d = self._days.get(day_k)
        if d is not None and "off" in d:
            return d["off"]  # a closed day: frozen
        off = self._window_offset(day_k)
        return off if off is not None else self._carry

    def _day_result(self, day_k: int) -> tuple[float | None, bool, bool]:
        """``(excess, sunny, above the release level)`` of a day; excess None = not
        measured (no weather and no sunset reading yet). Closed days are cached."""
        hit = self._results.get(day_k)
        if hit is not None:
            return hit
        res = self._compute_day(day_k)
        if "off" in self._days[day_k]:
            self._results[day_k] = res
        return res

    def _compute_day(self, day_k: int) -> tuple[float | None, bool, bool]:
        d = self._days[day_k]
        bins = {int(h): b for h, b in d["bins"].items() if b[4] > 0}
        with_wx = [b[0] / b[1] for b in bins.values() if b[1] > 0]
        if with_wx:
            off = self._offset_at(day_k)
            ex = max(with_wx) - (off if off is not None else 0.0)
            return ex, ex > EXPOSED_EXCESS_K, ex > RELEASE_EXCESS_K
        if d["rise"] is None or d["set"] is None or not bins:
            return None, False, False
        line = _line_fn(d["rise"], _slope(d["rise"], d["set"]))
        peak_h, peak = -1, -math.inf
        num = den = 0.0
        for h in sorted(bins):
            b = bins[h]
            ex = b[2] / b[4] - line(b[3] / b[4])
            if ex > peak:
                peak_h, peak = h, ex
            if h < 12:
                sn = b[5] / b[4]
                num += ex * sn
                den += sn * sn
        morning = num / den if den > 0 else None
        sunny = _line_day(peak_h, morning)
        return (peak if sunny else 0.0), sunny, _line_day(peak_h, morning, lo=True)

    def _window(self, day_k: int) -> list[int]:
        return [k for k in self._days if day_k - EXPOSURE_DAYS < k <= day_k]

    def _count(self, day_k: int, lo: bool = False) -> int:
        return sum(1 for k in self._window(day_k) if self._day_result(k)[2 if lo else 1])

    def _exposed_at(self, day_k: int) -> bool:
        return self._count(day_k) >= EXPOSED_MIN_DAYS

    @property
    def sun_excess_k(self) -> float | None:
        """The :data:`EXPOSED_MIN_DAYS`-th largest daily excess (K) of the last
        :data:`EXPOSURE_DAYS` days (``None`` with fewer measured days)."""
        if not self._days:
            return None
        ex = sorted(
            (e for k in self._window(max(self._days)) if (e := self._day_result(k)[0]) is not None),
            reverse=True,
        )
        return ex[EXPOSED_MIN_DAYS - 1] if len(ex) >= EXPOSED_MIN_DAYS else None

    @property
    def exposed(self) -> bool:
        """The sensor is in the sun: sunny on ≥ 3 of the last 14 days."""
        return bool(self._days) and self._exposed_at(max(self._days))

    @property
    def sun_issue(self) -> bool:
        """The repair ``outdoor_sun_exposure`` is due: raised with the exposure, kept
        until :data:`RELEASE_DAYS` consecutive days below the release level."""
        return self._episode

    @property
    def issue_excess_k(self) -> float | None:
        """The largest ``sun_excess_k`` of the current exposure episode (the repair's)."""
        return self._episode_excess if self._episode else None

    def day_anchor(self, ts: float) -> tuple[float, float, float | None] | None:
        """``(sunrise_ts, sunrise_c, slope_k_per_s)``: the shade line of the solar day of
        ``ts`` (``None`` before its sunrise reading). The slope is the day's own once its
        sunset reading exists, else the mean of the sunny days among the previous
        :data:`OFFSET_DAYS` days (``None`` without any: no cap)."""
        day_k = solar_day(ts, self.longitude)
        d = self._days.get(day_k)
        if d is None or d["rise"] is None:
            return None
        rise = d["rise"]
        slope = _slope(rise, d["set"]) if d["set"] is not None else self._projected(day_k)
        return (rise[0], rise[1], slope)

    def _projected(self, day_k: int) -> float | None:
        slopes = [
            _slope(d["rise"], d["set"])
            for k, d in self._days.items()
            if day_k - OFFSET_DAYS <= k < day_k
            and d["rise"] is not None
            and d["set"] is not None
            and self._day_result(k)[1]
        ]
        return sum(slopes) / len(slopes) if slopes else None

    # -- persistence ----------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": _VERSION,
            "days": {str(k): v for k, v in sorted(self._days.items())},
            "night_reading": None if self._night_reading is None else list(self._night_reading),
            "was_day": self._was_day,
            "last_ts": self._last_ts,
            "last_day_ts": self._last_day_ts,
            "carry": self._carry,
            "episode": self._episode,
            "below": self._below,
            "episode_excess": self._episode_excess,
        }

    @classmethod
    def from_dict(cls, data: Any, longitude: float = 0.0) -> OutdoorCalibration:
        """Restore; anything unreadable (or an older version) starts afresh (the
        calibration rebuilds in days, or from the ring)."""
        cal = cls(longitude)
        if not isinstance(data, dict) or data.get("version") != _VERSION:
            return cal
        try:
            for k, v in (data.get("days") or {}).items():
                day = _new_day()
                day["ns"], day["nc"] = float(v["ns"]), float(v["nc"])
                day["ds"] = bool(v.get("ds", False))
                for h, b in (v.get("bins") or {}).items():
                    vals = [float(x) for x in b]
                    if len(vals) != 6 or not 0 <= int(h) < 24:
                        raise ValueError("bin")
                    day["bins"][str(int(h))] = vals
                for key in ("rise", "set"):
                    r = v.get(key)
                    day[key] = None if r is None else [float(r[0]), float(r[1])]
                if "off" in v:
                    day["off"] = _f(v["off"])
                cal._days[int(k)] = day
            nr = data.get("night_reading")
            cal._night_reading = None if nr is None else (float(nr[0]), float(nr[1]))
            cal._was_day = bool(data.get("was_day", False))
            cal._last_ts = _f(data.get("last_ts"))
            cal._last_day_ts = _f(data.get("last_day_ts"))
            cal._carry = _f(data.get("carry"))
            cal._episode = bool(data.get("episode", False))
            cal._below = int(data.get("below") or 0)
            cal._episode_excess = _f(data.get("episode_excess"))
        except (TypeError, ValueError, KeyError, IndexError):
            return cls(longitude)
        return cal


def _new_day() -> dict[str, Any]:
    return {"ns": 0.0, "nc": 0.0, "bins": {}, "rise": None, "set": None, "ds": False}


def _slope(rise: Any, sset: Any) -> float:
    t0, c0 = float(rise[0]), float(rise[1])
    t1, c1 = float(sset[0]), float(sset[1])
    return (c1 - c0) / max(t1 - t0, 1.0)


def _line_fn(rise: Any, slope: float):
    t0, c0 = float(rise[0]), float(rise[1])
    return lambda t: c0 + slope * (t - t0)


def effective_outdoor(
    mode: str,
    sensor: float | None,
    weather: float | None,
    cal: OutdoorCalibration | None,
    ts: float,
    elevation: float | None,
    day_anchor: tuple[float, float, float | None] | None,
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
        or day_anchor[2] is None
        or ts <= day_anchor[0]
    ):
        return sensor
    t0, c0, slope = day_anchor
    return min(sensor, c0 + slope * (ts - t0) + SHADE_CAP_MARGIN_K)


def shade_cap(series_ts, series_c, sunrise_ts, sunset_ts, slope=None) -> np.ndarray:
    """Upper bound per point of ``series_c`` (°C at sorted epoch ``series_ts``): between a
    day's ``sunrise_ts[j]`` and ``sunset_ts[j]`` the shade line + :data:`SHADE_CAP_MARGIN_K`;
    ``inf`` elsewhere. The sunrise reading is the last point at or before the sunrise,
    the sunset reading the first at or after the sunset, each within
    :data:`READING_MAX_AGE_S`. Without a sunset reading the line leaves the sunrise
    reading with ``slope[j]`` (K/s; None / NaN: no cap that day), without a sunrise
    reading there is no cap that day."""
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
    given = np.full(len(rise), np.nan) if slope is None else np.asarray(slope, dtype=float)
    with np.errstate(invalid="ignore"):
        own = (c_s - c_r) / np.maximum(sset - rise, 1.0)
    sl = np.where(np.isfinite(c_s), own, given)
    return _cap_rows(ts, rise, c_r, sset, sl, cap)


def _cap_rows(ts, t0, c0, t_end, slope, cap) -> np.ndarray:
    """``cap`` with the shade line + margin of day ``j`` (``t0[j] < ts < t_end[j]``,
    ``t0`` sorted) where its sunrise reading ``c0[j]`` and ``slope[j]`` are known."""
    if not len(t0):
        return cap
    j = np.searchsorted(t0, ts, "right") - 1
    jj = np.clip(j, 0, len(t0) - 1)
    inside = (
        (j >= 0) & (ts > t0[jj]) & (ts < t_end[jj]) & np.isfinite(c0[jj]) & np.isfinite(slope[jj])
    )
    line = c0[jj] + slope[jj] * (ts - t0[jj])
    cap[inside] = line[inside] + SHADE_CAP_MARGIN_K
    return cap


def _rolling_sum(x: np.ndarray, days: int) -> np.ndarray:
    """Sum over the trailing ``days`` entries (this one included)."""
    cs = np.concatenate(([0.0], np.cumsum(x, dtype=float)))
    idx = np.arange(len(x))
    return cs[idx + 1] - cs[np.maximum(0, idx + 1 - days)]


def _fill(x: np.ndarray, default: float, leading: bool = True) -> np.ndarray:
    """NaN entries take the previous finite value, leading ones the first (``leading``;
    else ``default``; all NaN: the default)."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.full(len(x), default)
    idx = np.where(ok, np.arange(len(x)), -1)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(ok))
    head = idx < 0
    idx[head] = first
    out = x[idx]
    if not leading:
        out = np.where(head, default, out)
    return out


def _weights(t: np.ndarray) -> np.ndarray:
    """Per row: the time since the previous row, at most :data:`WEIGHT_MAX_S`."""
    w = np.full(len(t), WEIGHT_MAX_S)
    if len(t) > 1:
        w[1:] = np.minimum(np.diff(t), WEIGHT_MAX_S)
    return w


def _bin_means(key, sel, value, weight, size) -> np.ndarray:
    """Weighted mean of ``value`` per ``key`` over the rows ``sel`` (NaN where none)."""
    s = np.bincount(key[sel], (value * weight)[sel], size)
    c = np.bincount(key[sel], weight[sel], size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.where(c > 0, c, 1.0), np.nan)


def day_stats(ts, sensor, weather, elevation, longitude: float = 0.0) -> dict[str, np.ndarray]:
    """Per-row and per-solar-day calibration of whole sorted columns (the rules of
    :class:`OutdoorCalibration`, vectorised). Returns per row ``offset`` (K, the day's
    trailing 7-day night offset, carried over days without nights; days before the
    first night take the first known one, 0 without any), ``exposed`` (bool, the day's
    trailing 14-day rule; a day whose window is shorter than 14 days and not exposed
    takes the next day the rule decides, so the start of the data is judged in
    hindsight) and ``cap`` (the shade cap, ``inf`` outside daytime or without a line);
    per day (``days``: solar day indices) ``day_offset`` (carried forward, NaN before
    the first night), ``excess`` (NaN = not measured), ``sunny``, ``release`` (above the
    release level), ``slope`` (K/s, the shade line's: its own, else projected; NaN =
    none), ``live_exposed`` (the trailing rule alone, as :class:`OutdoorCalibration`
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
                "excess": z, "sunny": b, "release": b, "slope": z, "live_exposed": b,
                "day_exposed": b}  # fmt: skip
    wt = _weights(t)
    shifted = t + longitude * 240.0
    dayk = np.floor(shifted / 86400.0).astype(np.int64)
    d0 = int(dayk[0])
    k = dayk - d0
    nd = int(k[-1]) + 1
    both = np.isfinite(s) & np.isfinite(w)
    diff = np.where(both, s - w, 0.0)
    night = both & (e < NIGHT_ELEVATION_DEG)
    nsum = np.bincount(k[night], (diff * wt)[night], nd)
    ncnt = np.bincount(k[night], wt[night], nd)
    wsum, wcnt = _rolling_sum(nsum, OFFSET_DAYS), _rolling_sum(ncnt, OFFSET_DAYS)
    with np.errstate(invalid="ignore", divide="ignore"):
        day_off_raw = np.where(wcnt > 0, wsum / np.where(wcnt > 0, wcnt, 1.0), np.nan)
    # carried forward as live; the offset column also takes the first one backwards
    day_off_live = _fill(day_off_raw, np.nan, leading=False)
    day_off = _fill(day_off_raw, 0.0)
    # daytime hourly bins
    is_day = e > DAY_ELEVATION_DEG
    hb = ((shifted % 86400.0) // 3600.0).astype(np.int64)
    key = k * 24 + hb
    bmean = _bin_means(key, is_day & both, diff, wt, nd * 24).reshape(nd, 24)
    has_w = np.isfinite(bmean).any(axis=1)
    max_w = np.where(has_w, np.nanmax(np.where(np.isfinite(bmean), bmean, -np.inf), axis=1), np.nan)
    # (as live: the offset known that day, 0 before the first night)
    excess_w = max_w - np.where(np.isfinite(day_off_live), day_off_live, 0.0)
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
    t0 = np.where(ok_rise, t[rise_i], np.nan)
    c0 = np.where(ok_rise, s[rise_i], np.nan)
    with np.errstate(invalid="ignore"):
        own = np.where(ok_rise & ok_set, (s[set_i] - c0) / np.maximum(t[set_i] - t0, 1.0), np.nan)
    # the shade-line excess (days without weather): measured once the sun has set
    line_row = c0[k] + own[k] * (t - t0[k])
    sel_s = is_day & np.isfinite(s) & np.isfinite(line_row)
    lmean = _bin_means(key, sel_s, np.where(sel_s, s - line_row, 0.0), wt, nd * 24).reshape(nd, 24)
    smean = _bin_means(key, sel_s, np.sin(np.radians(e)), wt, nd * 24).reshape(nd, 24)
    has_l = np.isfinite(lmean).any(axis=1)
    lfill = np.where(np.isfinite(lmean), lmean, -np.inf)
    peak_h = np.argmax(lfill, axis=1)
    peak = np.where(has_l, lfill[days_i, peak_h], np.nan)
    morning = np.isfinite(lmean) & (np.arange(24) < 12)
    num = np.where(morning, lmean * smean, 0.0).sum(axis=1)
    den = np.where(morning, smean * smean, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_k = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    near_noon = (peak_h >= _PEAK_LO) & (peak_h <= _PEAK_HI) & has_l
    with np.errstate(invalid="ignore"):
        sunny_l = near_noon & (m_k > LINE_EXPOSED_K)
        lo_l = near_noon & (m_k > LINE_RELEASE_K)
        sunny_w = excess_w > EXPOSED_EXCESS_K
        lo_w = excess_w > RELEASE_EXCESS_K
    excess = np.where(has_w, excess_w, np.where(has_l, np.where(sunny_l, peak, 0.0), np.nan))
    sunny = np.where(has_w, sunny_w, sunny_l & has_l)
    release = np.where(has_w, lo_w, lo_l & has_l)
    live_exposed = _rolling_sum(sunny.astype(float), EXPOSURE_DAYS) >= EXPOSED_MIN_DAYS
    # in hindsight: a day whose trailing window is still short and not exposed takes the
    # next decided day (the first days of the data are not left uncorrected)
    decided = live_exposed | (np.arange(nd) >= EXPOSURE_DAYS - 1)
    later = _fill(np.where(decided, live_exposed, np.nan)[::-1].astype(float), 0.0)[::-1]
    day_exposed = np.where(decided, live_exposed, later > 0.5)
    # the projected slope: the mean of the sunny days' own among the previous 7 days
    use = np.isfinite(own) & sunny
    s_sum = _rolling_sum(np.where(use, own, 0.0), OFFSET_DAYS)
    s_cnt = _rolling_sum(use.astype(float), OFFSET_DAYS)
    proj = np.full(nd, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        proj[1:] = np.where(
            s_cnt[:-1] > 0, s_sum[:-1] / np.where(s_cnt[:-1] > 0, s_cnt[:-1], 1.0), np.nan
        )
    slope = np.where(ok_set, own, proj)
    t_end = np.where(ok_set, t[set_i], t_last + 1.0)
    dd = np.nonzero(ok_rise)[0]
    cap = _cap_rows(t, t0[dd], c0[dd], t_end[dd], slope[dd], np.full(n, np.inf))
    cap = np.where(is_day, cap, np.inf)
    return {
        "offset": day_off[k],
        "exposed": day_exposed[k],
        "cap": cap,
        "days": np.arange(nd) + d0,
        "day_offset": day_off_live,
        "excess": excess,
        "sunny": sunny,
        "release": release,
        "slope": np.where(ok_rise, slope, np.nan),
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
