"""Deterministic synthetic rooms for tests and the simulation script.

The true room follows the continuous RC model with a pure input delay, integrated
exactly minute by minute::

    dT/dt = a·u(t − d) − b·(T − Tout(t)) + c   (− extra loss while a window is open)

- on/off thermostat (hysteresis around a comfort/eco schedule) → effort 1/0 like
  ``hvac_action`` heating/idle;
- optional thermostatic valve (``trv_band_k > 0``): the reported effort stays 1 while the
  room is below the setpoint, but the valve throttles proportionally inside the band, so
  near the setpoint the real heating is a fraction of the full power;
- optional heat source off (``heat_source_off_days``): the thermostat keeps reporting
  "heating" but no heat arrives (boiler idle, heating season not started);
- optional burner cycling (``burner_duty`` < 1): the boiler fires only part of every
  ``burner_period_minutes`` while "heating" is reported;
- sensor readings with Gaussian noise (σ≈0.05 K) and 0.1 K quantisation;
- outdoor temperature: daily sinusoid + weather fronts (smooth level changes);
- optional emitter lag (``emitter_tau_minutes`` > 0): the delayed effort feeds a
  first-order emitter state ``q`` (radiator/slab afterglow) instead of acting directly;
- optional neighbouring rooms (``neighbor_c`` set): their mean temperature follows its own
  daily + multi-day cycle and is reported on every sample (``neighbor_c``); the room
  exchanges ``k_n·(T − T_nb)`` with them (``k_n`` = 0: sensor only, no physical coupling);
- optional TPI/PWM thermostat (``tpi_period_minutes`` > 0): every period it switches on
  for ``duty·period`` minutes, ``duty = clip((setpoint − T) / tpi_band_k, 0, 1)``, and
  reports exactly that on/off state;
- optional weather compensation (``cold_gain`` = ``a1``): the heating rate is
  ``a + a1·(20 − T_out)``;
- :func:`generate_house`: several rooms of one house coupled to each other (each room's
  neighbour sensor reports the mean of the others), for the companion node (spec §3.1
  "Rest of the house") and the house scenarios;
- :func:`seasonal_archive`: a year of *hourly* archive rows generated directly (annual
  outdoor cycle), for tests that need the seasonal contrast a short run does not have;
- optional effort events (``effort_events``): an extra sample (effort only) at every minute
  the reported effort changes between regular samples, like Home Assistant recording a
  state change with its own timestamp;
- optional sun (``sun_index``): a solar index per minute, clear-sky irradiance from the
  sun's elevation (Haurwitz, W/m² / 1000) × a daily cloud factor ``0.35 + 0.65·(1 − cloud)``
  at a generic 45° N / 0° E site; the room gains ``solar_gain · index`` K/h (0 = index
  only, the sun does not heat the room); with ``cloud_report`` every sample carries the
  day's cloud as ``Sample.cloud_pct`` (a weather entity's ``cloud_coverage``);
- optional outdoor sensor in the sun (``sensor_sun_k``): the sensor reads up to that many
  K too high while the sun is up (:meth:`SunProfile.sensor_bias`), and an optional
  weather entity (``weather``): ``Sample.weather_c`` = the true outdoor −
  ``weather_offset_k``, refreshed hourly (own random stream);
- optional constant heat signal (``forced_effort``): the thermostat is bypassed and the
  reported and delivered effort stay at that value (a run without heating contrast);
- optional 2-node envelope (``envelope_share`` > 0): that share of the room's heat
  capacity sits in a second node (walls, furniture) that exchanges heat with the air only,
  with the time constant ``envelope_tau_h``; ``a``, ``b``, ``c`` stay the rates of the
  whole room (the slow behaviour equals the 1-node room), the air reacts faster at first
  and lags behind the mass after a long cool-down — richer than the zone model;
- optional weather-compensated source (``compensation_pct_per_k``): a heat pump whose
  output rises by that share per K below ``compensation_knee_c``,
  ``a·(1 + pct·max(0, knee − T_out))`` (a hinge, not the model's linear ``a1`` term);
- optional absence (``absence_days``): the setpoint is ``absence_c`` (frost protection)
  over those days, so the heating stays off and the room cools down;
- optional season (``season_amp``): the outdoor mean follows
  ``− season_amp·cos(2π·(day of year − season_coldest_doy)/365)`` on top of the fronts;
- disturbances: unflagged window openings (1–3 K drop in 10–20 min by default), missing data
  (no samples for 30–150 min), single-sample glitches, short "excluded" periods.

Everything is driven by ``random.Random(seed)``: identical inputs give identical runs.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

import numpy as np

from .base import Sample, ThermalParameters
from .sun import elevation_deg

SUN_SITE = (45.0, 0.0)  # generic synthetic site (latitude, longitude), not a real home
SENSOR_SUN_FULL_DEG = 10.0  # a sun-exposed sensor box takes its full excess at this elevation

DEFAULT_START = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)  # a Monday


@dataclass(frozen=True)
class RoomSpec:
    name: str
    a: float  # K/h at full effort
    b: float  # 1/h
    c: float  # K/h
    dead_time_minutes: float
    has_outdoor: bool = True
    comfort_c: float = 21.0
    eco_c: float = 17.0
    hysteresis_k: float = 0.2
    noise_sigma: float = 0.05
    quantum: float = 0.1
    windows_per_week: float = 2.0
    window_minutes: tuple[int, int] = (10, 20)  # duration range of a window opening
    gaps_per_week: float = 1.0
    glitches_per_week: float = 3.0
    excluded_per_week: float = 0.5
    outdoor_mean: float = 6.0
    outdoor_daily_amp: float = 4.0
    front_amp: float = 5.0
    weekday_comfort: tuple[tuple[float, float], ...] = ((6.5, 8.5), (17.0, 22.5))
    weekend_comfort: tuple[tuple[float, float], ...] = ((8.0, 23.0),)
    trv_band_k: float = 0.0
    burner_duty: float = 1.0  # share of each burner cycle the boiler really fires
    burner_period_minutes: int = 10
    heat_source_off_days: tuple[tuple[float, float], ...] = ()
    k_n: float = 0.0  # 1/h, exchange with the neighbouring rooms
    neighbor_c: float | None = None  # mean neighbour temperature; None = no neighbour sensor
    neighbor_amp: float = 1.5  # K, amplitude of the neighbour cycles
    emitter_tau_minutes: float = 0.0  # first-order emitter lag after the dead time
    forced_effort: float | None = None  # constant reported = delivered effort (no thermostat)
    tpi_period_minutes: int = 0  # > 0: TPI/PWM cycling thermostat with this period
    tpi_band_k: float = 1.5  # proportional band of the TPI duty
    effort_events: bool = False  # extra effort-only samples at every reported switch
    sun_index: bool = False  # produce the per-minute solar index (SyntheticRun.sun)
    solar_gain: float = 0.0  # K/h per unit of the solar index (needs sun_index)
    cloud_report: bool = False  # samples carry the day's cloud in % (needs sun_index)
    cold_gain: float = 0.0  # a1: heating rate a + a1·(20 − T_out) (weather compensation)
    # outdoor sensor in the sun: + this many K at a clear-sky noon (scaled by the sun's
    # elevation over the day's highest and by the day's clouds, SunProfile.sensor_bias;
    # 0 = shaded)
    sensor_sun_k: float = 0.0
    # a weather entity: ``Sample.weather_c`` = the true outdoor − ``weather_offset_k``
    # (the local sensor reads that much above the forecast source at night), updated
    # hourly, with its own noise
    weather: bool = False
    weather_offset_k: float = 0.0
    # 2-node envelope: share of the heat capacity in the envelope node (0 = 1-node room)
    # and the time constant of the air-envelope exchange in hours
    envelope_share: float = 0.0
    envelope_tau_h: float = 1.0
    # weather-compensated source: + this share of ``a`` per K below the knee
    compensation_pct_per_k: float = 0.0
    compensation_knee_c: float = 10.0
    # absence: (first day, end day) at the frost setpoint ``absence_c``
    absence_days: tuple[float, float] | None = None
    absence_c: float = 7.0
    # annual outdoor cycle: amplitude (K) and the coldest day of the year
    season_amp: float = 0.0
    season_coldest_doy: float = 20.0
    seed: int = 1

    @property
    def parameters(self) -> ThermalParameters:
        return ThermalParameters(self.a, self.b, self.c, self.dead_time_minutes)


def radiator_room(**kw: object) -> RoomSpec:
    base: dict[str, object] = {
        "name": "radiator",
        "a": 4.0,
        "b": 0.10,
        "c": 0.3,
        "dead_time_minutes": 20.0,
        "seed": 11,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def fast_radiator_room(**kw: object) -> RoomSpec:
    base: dict[str, object] = {
        "name": "fast_radiator",
        "a": 5.0,
        "b": 0.25,
        "c": 0.5,
        "dead_time_minutes": 10.0,
        "eco_c": 16.0,
        "seed": 12,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def underfloor_room(**kw: object) -> RoomSpec:
    base: dict[str, object] = {
        "name": "underfloor",
        "a": 1.5,
        "b": 0.06,
        "c": 0.1,
        "dead_time_minutes": 60.0,
        "eco_c": 19.0,
        "weekday_comfort": ((6.0, 9.0), (16.0, 22.0)),
        "weekend_comfort": ((7.0, 22.0),),
        "seed": 13,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def no_outdoor_room(**kw: object) -> RoomSpec:
    base: dict[str, object] = {
        "name": "no_outdoor",
        "a": 3.5,
        "b": 0.12,
        "c": 0.4,
        "dead_time_minutes": 15.0,
        "has_outdoor": False,
        "seed": 14,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


class OutdoorProfile:
    """Daily sinusoid (min ≈ 03:00, max ≈ 15:00) + weather fronts every 2–4 days."""

    def __init__(self, spec: RoomSpec, days: float, start: datetime) -> None:
        rng = random.Random(spec.seed * 7919 + 1)
        self.mean = spec.outdoor_mean
        self.amp = spec.outdoor_daily_amp
        self.start = start
        self.fronts: list[tuple[float, float, float]] = []  # (t_min, from, to)
        level = rng.uniform(-spec.front_amp, spec.front_amp) * 0.5
        self.level0 = level
        t = rng.uniform(1.0, 3.0) * 1440
        while t < (days + 5) * 1440:
            new = rng.uniform(-spec.front_amp, spec.front_amp)
            self.fronts.append((t, level, new))
            level = new
            t += rng.uniform(2.0, 4.0) * 1440
        self.hour0 = start.hour + start.minute / 60.0
        self.ramp = 12 * 60.0
        self.season_amp = spec.season_amp
        self.doy0 = start.timetuple().tm_yday - 1 + self.hour0 / 24.0
        self.coldest = spec.season_coldest_doy

    def __call__(self, t_min: float) -> float:
        level = self.level0
        for tf, lo, hi in self.fronts:
            if t_min < tf:
                break
            if t_min < tf + self.ramp:
                x = (t_min - tf) / self.ramp
                level = lo + (hi - lo) * 0.5 * (1 - math.cos(math.pi * x))
                break
            level = hi
        hour = (self.hour0 + t_min / 60.0) % 24.0
        value = self.mean + level + self.amp * math.sin(2 * math.pi * (hour - 9.0) / 24.0)
        if self.season_amp:
            doy = self.doy0 + t_min / 1440.0
            value -= self.season_amp * math.cos(2 * math.pi * (doy - self.coldest) / 365.0)
        return value


class SunProfile:
    """Solar index per minute: Haurwitz clear-sky global irradiance / 1000 W/m² times a
    daily cloud factor ``0.35 + 0.65·(1 − cloud)``, cloud drawn uniformly per day."""

    STEP_MIN = 10  # elevation computed every 10 minutes, linearly interpolated

    def __init__(self, spec: RoomSpec, days: float, start: datetime) -> None:
        rng = random.Random(spec.seed * 15485863 + 11)
        start_ts = start.timestamp()
        self.cloud = [rng.uniform(0.0, 1.0) for _ in range(int(days) + 2)]
        n = int(days * 1440) // self.STEP_MIN + 2
        self.elev = [
            elevation_deg(start_ts + i * self.STEP_MIN * 60.0, *SUN_SITE) for i in range(n)
        ]

    def elevation(self, t_min: float) -> float:
        i, f = divmod(t_min / self.STEP_MIN, 1.0)
        i = int(i)
        return self.elev[i] + (self.elev[i + 1] - self.elev[i]) * f

    def sensor_bias(self, t_min: float, k: float) -> float:
        """Sun on an outdoor sensor: ``k`` K on a clear day once the sun is
        :data:`SENSOR_SUN_FULL_DEG` up (linear from the horizon), ×
        ``0.15 + 0.85·(1 − cloud)`` of the day (an overcast day still warms it by 15 %:
        +1.5 K for ``k`` = 10)."""
        elev = self.elevation(t_min)
        if elev <= 0.0:
            return 0.0
        cloud = self.cloud[int(t_min // 1440)]
        return k * min(1.0, elev / SENSOR_SUN_FULL_DEG) * (0.15 + 0.85 * (1.0 - cloud))

    def __call__(self, t_min: float) -> float:
        elev = self.elevation(t_min)
        if elev <= 0.0:
            return 0.0
        cz = math.sin(math.radians(elev))
        clear = 1098.0 * cz * math.exp(-0.059 / cz) / 1000.0
        return clear * (0.35 + 0.65 * (1.0 - self.cloud[int(t_min // 1440)]))


class NeighborProfile:
    """Mean temperature of the neighbouring rooms: a daily cycle (their own schedule, phase
    shifted against the outdoor one) plus a slow multi-day swing."""

    def __init__(self, spec: RoomSpec) -> None:
        rng = random.Random(spec.seed * 104729 + 3)
        self.mean = spec.neighbor_c if spec.neighbor_c is not None else 0.0
        self.amp = spec.neighbor_amp
        self.phase_h = rng.uniform(0.0, 24.0)
        self.period_min = rng.uniform(2.5, 4.5) * 1440
        self.phase2 = rng.uniform(0.0, 2 * math.pi)

    def __call__(self, t_min: float) -> float:
        day = math.sin(2 * math.pi * (t_min / 60.0 - self.phase_h) / 24.0)
        slow = math.sin(2 * math.pi * t_min / self.period_min + self.phase2)
        return self.mean + self.amp * (day + 0.8 * slow)


@dataclass
class SyntheticRun:
    spec: RoomSpec
    start: datetime
    samples: list[Sample]
    true_temp: list[float]  # per minute (state at the start of the minute)
    outdoor: list[float]  # per minute (true)
    effort: list[float]  # per minute (real heating; samples carry the reported effort)
    setpoint: list[float]  # per minute (climate target used by the regulation)
    outdoor_profile: OutdoorProfile
    windows: list[tuple[datetime, float]] = field(default_factory=list)  # (start, drop K)
    neighbor: list[float] = field(default_factory=list)  # per minute (true), [] = none
    sun: list[float] = field(default_factory=list)  # per minute solar index, [] = none

    def minute(self, ts: datetime) -> int:
        return int((ts - self.start).total_seconds() // 60)

    def samples_between(self, t0: datetime, t1: datetime) -> list[Sample]:
        return [s for s in self.samples if t0 <= s.ts < t1]


def _in_comfort(spec: RoomSpec, ts: datetime) -> bool:
    hour = ts.hour + ts.minute / 60.0
    periods = spec.weekend_comfort if ts.weekday() >= 5 else spec.weekday_comfort
    return any(lo <= hour < hi for lo, hi in periods)


def _events(rng: random.Random, per_week: float, days: float) -> list[float]:
    """Random event times (minutes), Poisson-like with the given weekly rate."""
    out: list[float] = []
    if per_week <= 0:
        return out
    mean_gap = 7 * 1440 / per_week
    t = rng.expovariate(1.0 / mean_gap)
    while t < days * 1440:
        out.append(t)
        t += rng.expovariate(1.0 / mean_gap)
    return out


def generate(
    spec: RoomSpec,
    days: float,
    start: datetime = DEFAULT_START,
    sample_minutes: int = 1,
    windows: bool = True,
    disturbances: bool = True,
    initial_temp: float | None = None,
) -> SyntheticRun:
    """Simulate ``days`` of the room and produce raw samples every ``sample_minutes``."""
    rng = random.Random(spec.seed)
    ev_rng = random.Random(spec.seed * 31 + 5)
    n = int(round(days * 1440))
    outdoor = OutdoorProfile(spec, days, start)
    d = int(round(spec.dead_time_minutes))

    window_at: dict[int, tuple[int, float]] = {}
    win_list: list[tuple[datetime, float]] = []
    if windows:
        for t in _events(ev_rng, spec.windows_per_week, days):
            # windows are opened during the day
            m = int(t // 1440) * 1440 + int(ev_rng.uniform(7.5, 21.5) * 60)
            dur = ev_rng.randint(*spec.window_minutes)
            drop = ev_rng.uniform(1.0, 3.0)
            if m < n:
                window_at[m] = (dur, drop)
                win_list.append((start + timedelta(minutes=m), drop))
    gap = [False] * n
    glitch: dict[int, float] = {}
    excluded = [False] * n
    if disturbances:
        for t in _events(ev_rng, spec.gaps_per_week, days):
            m0 = int(t)
            for m in range(m0, min(n, m0 + ev_rng.randint(30, 150))):
                gap[m] = True
        for t in _events(ev_rng, spec.glitches_per_week, days):
            glitch[int(t)] = ev_rng.choice((-1, 1)) * ev_rng.uniform(3.0, 6.0)
        for t in _events(ev_rng, spec.excluded_per_week, days):
            m0 = int(t)
            for m in range(m0, min(n, m0 + ev_rng.randint(20, 40))):
                excluded[m] = True

    temp = initial_temp if initial_temp is not None else spec.eco_c
    decay = math.exp(-spec.b / 60.0)
    heating = False
    u_hist: list[float] = []
    true_temp: list[float] = []
    out_list: list[float] = []
    sp_list: list[float] = []
    samples: list[Sample] = []
    win_left = 0
    win_rate = 0.0
    q = spec.quantum
    neighbor = NeighborProfile(spec) if spec.neighbor_c is not None else None
    nb_list: list[float] = []
    sun_profile = SunProfile(spec, days, start) if spec.sun_index else None
    sun_list: list[float] = []
    # the sun on the outdoor sensor (same clouds as the solar index) and the weather
    # entity: their own random streams, so the other runs keep their noise
    sensor_sun = (sun_profile or SunProfile(spec, days, start)) if spec.sensor_sun_k > 0 else None
    wx_rng = random.Random(spec.seed * 7907 + 13) if spec.weather else None
    wx_value: float | None = None
    emitter = 0.0
    em_alpha = (
        1.0 - math.exp(-1.0 / spec.emitter_tau_minutes) if spec.emitter_tau_minutes > 0 else 1.0
    )
    decay_n = math.exp(-(spec.b + spec.k_n) / 60.0)
    env = _EnvelopeStep(spec) if spec.envelope_share > 0 else None
    t_mass = temp
    tpi_on = 0
    last_reported: float | None = None
    for m in range(n):
        ts = start + timedelta(minutes=m)
        tout = outdoor(m)
        if wx_rng is not None and m % 60 == 0:
            wx_value = round(tout - spec.weather_offset_k + wx_rng.gauss(0.0, 0.3), 1)
        sp = spec.comfort_c if _in_comfort(spec, ts) else spec.eco_c
        if spec.absence_days is not None and (
            spec.absence_days[0] <= m / 1440.0 < spec.absence_days[1]
        ):
            sp = spec.absence_c
        if temp < sp - spec.hysteresis_k:
            heating = True
        elif temp > sp + spec.hysteresis_k:
            heating = False
        if spec.forced_effort is not None:
            reported = u = spec.forced_effort
        elif spec.tpi_period_minutes > 0:
            if m % spec.tpi_period_minutes == 0:
                duty = min(1.0, max(0.0, (sp - temp) / spec.tpi_band_k))
                tpi_on = round(duty * spec.tpi_period_minutes)
            reported = u = 1.0 if m % spec.tpi_period_minutes < tpi_on else 0.0
        elif spec.trv_band_k > 0:
            # the thermostat reports heating below the setpoint, the valve throttles
            reported = 1.0 if temp < sp else 0.0
            u = min(1.0, max(0.0, (sp - temp) / spec.trv_band_k)) if reported else 0.0
        else:
            reported = u = 1.0 if heating else 0.0
        day = m / 1440.0
        if any(lo <= day < hi for lo, hi in spec.heat_source_off_days):
            u = 0.0
        if spec.burner_duty < 1.0 and u > 0.0:
            # the boiler cycles while the thermostat keeps reporting "heating"
            phase = m % spec.burner_period_minutes
            if phase >= spec.burner_duty * spec.burner_period_minutes:
                u = 0.0
        u_hist.append(u)
        true_temp.append(temp)
        out_list.append(tout)
        sp_list.append(sp)
        tnb = neighbor(m) if neighbor is not None else None
        if tnb is not None:
            nb_list.append(tnb)
        gain = spec.c
        if sun_profile is not None:
            isun = sun_profile(m)
            sun_list.append(isun)
            gain += spec.solar_gain * isun
        if (
            spec.effort_events
            and m % sample_minutes != 0
            and not gap[m]
            and last_reported is not None
            and reported != last_reported
        ):
            samples.append(
                Sample(ts, None, None, None if excluded[m] else reported, excluded[m], sp)
            )
        last_reported = reported
        if m % sample_minutes == 0 and not gap[m]:
            meas = round((temp + rng.gauss(0.0, spec.noise_sigma)) / q) * q
            if m in glitch:
                meas = round(meas + glitch[m], 1)
            o = round(tout + rng.gauss(0.0, 0.1), 1) if spec.has_outdoor else None
            if o is not None and sensor_sun is not None:
                o = round(o + sensor_sun.sensor_bias(m, spec.sensor_sun_k), 1)
            samples.append(
                Sample(
                    ts,
                    round(meas, 2),
                    o,
                    None if excluded[m] else reported,
                    excluded[m],
                    setpoint_c=sp,
                    neighbor_c=None if tnb is None else round(tnb + rng.gauss(0.0, 0.05), 1),
                    weather_c=wx_value,
                    cloud_pct=(
                        round(100.0 * sun_profile.cloud[m // 1440], 1)
                        if spec.cloud_report and sun_profile is not None
                        else None
                    ),
                )
            )
        # advance one minute
        u_del = u_hist[m - d] if m >= d else 0.0
        if spec.emitter_tau_minutes > 0:
            emitter += em_alpha * (u_del - emitter)
            u_del = emitter
        a_eff = spec.a + spec.cold_gain * (20.0 - tout) if spec.cold_gain else spec.a
        if spec.compensation_pct_per_k:
            a_eff *= 1.0 + spec.compensation_pct_per_k * max(0.0, spec.compensation_knee_c - tout)
        if env is not None:
            temp, t_mass = env.step(temp, t_mass, a_eff * u_del + gain, tout, tnb)
        elif spec.k_n > 0 and tnb is not None:
            teq = (spec.b * tout + spec.k_n * tnb + a_eff * u_del + gain) / (spec.b + spec.k_n)
            temp = teq + (temp - teq) * decay_n
        else:
            teq = tout + (a_eff * u_del + gain) / spec.b
            temp = teq + (temp - teq) * decay
        if m in window_at:
            win_left, drop = window_at[m]
            win_rate = drop / win_left
        if win_left > 0:
            temp -= win_rate
            win_left -= 1
    return SyntheticRun(
        spec,
        start,
        samples,
        true_temp,
        out_list,
        u_hist,
        sp_list,
        outdoor,
        win_list,
        nb_list,
        sun_list,
    )


class _EnvelopeStep:
    """Exact one-minute update of the 2-node room (air ``T``, envelope ``T_m``)::

        (1 − s)·dT/dt = P − b·(T − T_out) − k_n·(T − T_nb) − h·(T − T_m)
              s·dT_m/dt = h·(T − T_m),      h = s·(1 − s) / τ_e

    (``P`` = heating + gains in K/h of the whole room, ``s`` = ``envelope_share``,
    ``τ_e`` = ``envelope_tau_h``: the time constant of the air-envelope difference).
    Inputs are held over the minute."""

    def __init__(self, spec: RoomSpec) -> None:
        from .simulate import _expm  # the simulator's exact matrix exponential

        s, ca = spec.envelope_share, 1.0 - spec.envelope_share
        h = s * ca / spec.envelope_tau_h
        self.b, self.k_n = spec.b, spec.k_n
        self.ca = ca
        self.mats: dict[bool, tuple[list[list[float]], list[list[float]]]] = {}
        for coupled in (False, True):
            k_n = spec.k_n if coupled else 0.0
            A = np.array([[-(spec.b + k_n + h) / ca, h / ca], [h / s, -h / s]])
            aug = np.zeros((4, 4))
            aug[:2, :2] = A / 60.0
            aug[:2, 2:] = np.eye(2) / 60.0
            E = _expm(aug)
            self.mats[coupled] = (E[:2, :2].tolist(), E[:2, 2:].tolist())

    def step(
        self, temp: float, t_mass: float, power: float, tout: float, tnb: float | None
    ) -> tuple[float, float]:
        coupled = self.k_n > 0 and tnb is not None
        phi, gam = self.mats[coupled]
        g0 = (power + self.b * tout + (self.k_n * tnb if coupled and tnb is not None else 0.0)) / (
            self.ca
        )
        return (
            phi[0][0] * temp + phi[0][1] * t_mass + gam[0][0] * g0,
            phi[1][0] * temp + phi[1][1] * t_mass + gam[1][0] * g0,
        )


def true_heatup_minutes(
    spec: RoomSpec,
    start_c: float,
    target_c: float,
    tout: float | Callable[[float], float],
    max_minutes: int = 48 * 60,
) -> float | None:
    """Truth of the full generator physics (dead time, emitter lag, 2-node envelope,
    weather compensation, cold gain): the room rests at ``start_c`` (envelope too,
    emitter cold), full effort from t = 0; minutes until the air reaches ``target_c``
    (linear between minutes), ``None`` past ``max_minutes``."""
    if start_c >= target_c:
        return 0.0
    f = tout if callable(tout) else (lambda _t, v=float(tout): v)
    env = _EnvelopeStep(spec) if spec.envelope_share > 0 else None
    d = int(round(spec.dead_time_minutes))
    em_alpha = (
        1.0 - math.exp(-1.0 / spec.emitter_tau_minutes) if spec.emitter_tau_minutes > 0 else 1.0
    )
    decay = math.exp(-spec.b / 60.0)
    temp = t_mass = float(start_c)
    emitter = 0.0
    for m in range(max_minutes):
        to = f(m + 0.5)
        u_del = 1.0 if m >= d else 0.0
        if spec.emitter_tau_minutes > 0:
            emitter += em_alpha * (u_del - emitter)
            u_del = emitter
        a_eff = spec.a + spec.cold_gain * (20.0 - to) if spec.cold_gain else spec.a
        if spec.compensation_pct_per_k:
            a_eff *= 1.0 + spec.compensation_pct_per_k * max(0.0, spec.compensation_knee_c - to)
        if env is not None:
            new, t_mass = env.step(temp, t_mass, a_eff * u_del + spec.c, to, None)
        else:
            teq = to + (a_eff * u_del + spec.c) / spec.b
            new = teq + (temp - teq) * decay
        if new >= target_c:
            return m + (target_c - temp) / (new - temp)
        temp = new
    return None


def true_preheat_minutes(
    spec: RoomSpec,
    start_c: float,
    target_c: float,
    tout: float | Callable[[float], float],
    max_minutes: float = 24 * 60.0,
    dt_minutes: float = 0.25,
) -> float | None:
    """Simulated truth: idle before t=0, full effort from t=0 (heat arrives after d)."""
    if start_c >= target_c:
        return 0.0
    f = tout if callable(tout) else (lambda _t, v=float(tout): v)
    temp = start_c
    t = 0.0
    decay = math.exp(-spec.b * dt_minutes / 60.0)
    while t < max_minutes:
        u = 1.0 if t >= spec.dead_time_minutes - 1e-9 else 0.0
        teq = f(t + 0.5 * dt_minutes) + (spec.a * u + spec.c) / spec.b
        new = teq + (temp - teq) * decay
        if new >= target_c:
            return t + dt_minutes * (target_c - temp) / (new - temp)
        temp = new
        t += dt_minutes
    return None


def true_coast(
    spec: RoomSpec,
    start_c: float,
    minutes: float,
    tout: float | Callable[[float], float],
    dt_minutes: float = 0.25,
) -> float:
    """Simulated truth for ``minutes`` without heating."""
    f = tout if callable(tout) else (lambda _t, v=float(tout): v)
    temp = start_c
    t = 0.0
    while t < minutes - 1e-9:
        h = min(dt_minutes, minutes - t)
        teq = f(t + 0.5 * h) + spec.c / spec.b
        temp = teq + (temp - teq) * math.exp(-spec.b * h / 60.0)
        t += h
    return temp


def report_on_change(
    run: SyntheticRun | list[Sample],
    threshold_k: float = 0.07,
    max_interval_min: float = 60.0,
) -> list[Sample]:
    """Turn a dense series into what a report-on-change room sensor delivers.

    Many battery sensors (Zigbee, BLE) only report when the temperature moved by
    ``threshold_k`` since the last report, or every ``max_interval_min`` otherwise. Home
    Assistant keeps the last state, so every sample carries the last *reported* value:
    on the model grid the indoor temperature becomes a staircase. Other fields (effort,
    outdoor, setpoint, excluded) are untouched; samples without a reading stay without.
    """
    samples = run.samples if isinstance(run, SyntheticRun) else run
    out: list[Sample] = []
    last: float | None = None
    last_ts: datetime | None = None
    max_age = timedelta(minutes=max_interval_min)
    for s in samples:
        if s.indoor_c is None:
            out.append(s)
            continue
        if (
            last is None
            or last_ts is None
            or abs(s.indoor_c - last) >= threshold_k - 1e-9
            or s.ts - last_ts >= max_age
        ):
            last, last_ts = s.indoor_c, s.ts
        out.append(replace(s, indoor_c=last))
    return out


def periodic_reports(
    run: SyntheticRun | list[Sample],
    interval_min: tuple[float, float] = (30.0, 60.0),
    seed: int = 0,
) -> list[Sample]:
    """Turn a dense series into what a sensor reporting at random intervals delivers.

    The sensor sends its (already quantised) reading every ``interval_min`` minutes, drawn
    uniformly from the range for each report, whether the value moved or not; Home
    Assistant keeps the last state, so every sample carries the last *reported* value
    (staircase on the model grid). Samples without a reading stay without.
    """
    samples = run.samples if isinstance(run, SyntheticRun) else run
    rng = random.Random(seed * 6151 + 7)
    out: list[Sample] = []
    last: float | None = None
    next_ts: datetime | None = None
    for s in samples:
        if s.indoor_c is None:
            out.append(s)
            continue
        if last is None or next_ts is None or s.ts >= next_ts:
            last = s.indoor_c
            next_ts = s.ts + timedelta(minutes=rng.uniform(*interval_min))
        out.append(replace(s, indoor_c=last))
    return out


def slow_radiator_room(**kw: object) -> RoomSpec:
    """Well-insulated room with an undersized radiator: slow rise, very slow cooling.

    a = 0.6 K/h, τ = 80 h, dead time 10 min (the kind of room whose staircase sensor
    exposed the robust-fit bias). Fine-resolution sensor (0.01 K, low noise): meant to be
    passed through :func:`report_on_change`.
    """
    base: dict[str, object] = {
        "name": "slow_radiator",
        "a": 0.6,
        "b": 1.0 / 80.0,
        "c": 0.05,
        "dead_time_minutes": 10.0,
        "comfort_c": 20.0,
        "eco_c": 18.0,
        "noise_sigma": 0.02,
        "quantum": 0.01,
        "outdoor_mean": 9.0,
        "outdoor_daily_amp": 3.0,
        "front_amp": 3.0,
        "weekday_comfort": ((6.0, 9.0), (16.0, 23.0)),
        "weekend_comfort": ((8.0, 23.0),),
        "seed": 21,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def trv_room(**kw: object) -> RoomSpec:
    """Radiator behind a thermostatic valve, with two days of boiler off."""
    base: dict[str, object] = {
        "name": "trv",
        "a": 3.0,
        "b": 0.08,
        "c": 0.2,
        "dead_time_minutes": 25.0,
        "trv_band_k": 0.6,
        "hysteresis_k": 0.1,
        "heat_source_off_days": ((3.0, 5.0),),
        "seed": 17,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def trv_cycling_room(**kw: object) -> RoomSpec:
    """Thermostatic valve with a proportional band and a cycling burner (duty 0.9).

    A setback/comfort schedule with ~1.5-3 K morning and evening heat-ups: the full-power
    model reaches the target too early (the valve throttles over the last 0.8 K, the
    burner fires 90 % of the time), which the preheat correction learns.
    """
    base: dict[str, object] = {
        "name": "trv_cycling",
        "a": 2.0,
        "b": 1.0 / 40.0,
        "c": 0.1,
        "dead_time_minutes": 15.0,
        "trv_band_k": 0.8,
        "hysteresis_k": 0.1,
        "burner_duty": 0.9,
        "eco_c": 17.5,
        "comfort_c": 20.5,
        "outdoor_mean": 5.0,
        "seed": 23,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def trv_eco_comfort_room(**kw: object) -> RoomSpec:
    """Thermostatic valve on a simple night-eco / day-comfort schedule.

    The valve regulates around the eco setpoint (~17 °C) all night, then the morning
    comfort target (~21 °C) drives one long continuous reported-heating run from the eco
    plateau up to comfort. There is no boiler-off reset: the only free-power climb each day
    is that morning rise, and the only free cooling is the evening drop from comfort back
    to eco. A band around the run top (21 °C) cannot tell that the eco plateau was already
    throttled, so without the per-sample setpoint the full heating rate is learnt too low.
    """
    base: dict[str, object] = {
        "name": "trv_eco_comfort",
        "a": 3.0,
        "b": 0.08,
        "c": 0.2,
        "dead_time_minutes": 25.0,
        "trv_band_k": 0.6,
        "hysteresis_k": 0.1,
        "eco_c": 17.0,
        "comfort_c": 21.0,
        "weekday_comfort": ((7.0, 22.0),),
        "weekend_comfort": ((7.0, 22.0),),
        "heat_source_off_days": (),
        "outdoor_mean": 0.0,
        "seed": 19,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


# ----- v1 acceptance rooms (spec §4.2) ---------------------------------------------------
# The truth is richer than the zone model: a light 2-node envelope (a fifth of the heat
# capacity in the walls and furniture, 1 h air-envelope time constant) and an emitter
# node wherever the row allows it.
ENVELOPE = {"envelope_share": 0.2, "envelope_tau_h": 1.0}


def envelope_radiator_room(**kw: object) -> RoomSpec:
    """§4.2 "radiator, on/off": τ 25 h, a 2 K/h, dead time 15 min + a 10-min emitter
    node, 2-node envelope; meant for :func:`report_on_change` at 0.1 K."""
    base: dict[str, object] = {
        "name": "envelope_radiator",
        "a": 2.0,
        "b": 1.0 / 25.0,
        "c": 0.1,
        "dead_time_minutes": 15.0,
        "emitter_tau_minutes": 10.0,
        **ENVELOPE,
        "seed": 41,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def sparse_slow_radiator_room(**kw: object) -> RoomSpec:
    """§4.2 "slow radiator, sparse sensor": a 0.5 K/h, τ 80 h, 0.2 K sensor resolution;
    meant for :func:`periodic_reports` every 30–60 min."""
    base: dict[str, object] = {
        **slow_radiator_room().__dict__,
        "name": "sparse_slow_radiator",
        "a": 0.5,
        "quantum": 0.2,
        "noise_sigma": 0.03,
        "emitter_tau_minutes": 15.0,
        **ENVELOPE,
        "seed": 42,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def floor_heating_room(**kw: object) -> RoomSpec:
    """§4.2 "floor heating": a 0.4 K/h, slab lag 3 h (emitter node), transport delay
    30 min, τ 60 h (a well-insulated house), small comfort/eco step."""
    base: dict[str, object] = {
        "name": "floor_heating",
        "a": 0.4,
        "b": 1.0 / 60.0,
        "c": 0.05,
        "dead_time_minutes": 30.0,
        "emitter_tau_minutes": 180.0,
        "eco_c": 19.0,
        "comfort_c": 21.0,
        "weekday_comfort": ((5.0, 9.0), (15.0, 22.0)),
        "weekend_comfort": ((7.0, 22.0),),
        **ENVELOPE,
        "seed": 43,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def heat_pump_room(**kw: object) -> RoomSpec:
    """§4.2 "heat pump, weather-compensated": output +3 %/K below 10 °C on a cold
    season (outdoor about −8…+12 °C)."""
    base: dict[str, object] = {
        "name": "heat_pump",
        "a": 1.5,
        "b": 1.0 / 30.0,
        "c": 0.1,
        "dead_time_minutes": 10.0,
        "emitter_tau_minutes": 20.0,
        "compensation_pct_per_k": 0.03,
        "compensation_knee_c": 10.0,
        "outdoor_mean": 2.0,
        "outdoor_daily_amp": 3.0,
        "front_amp": 7.0,
        **ENVELOPE,
        "seed": 44,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def absence_room(**kw: object) -> RoomSpec:
    """§4.2 "two-week absence": the radiator room of :func:`envelope_radiator_room`
    with the heating off (frost setpoint 5 °C, never reached) from day 30 to day 44 at
    17:00 (a Wednesday, the start of the evening comfort period): the room drifts down
    to about 12 °C, then recovers straight to the comfort setpoint."""
    base: dict[str, object] = {
        **envelope_radiator_room().__dict__,
        "name": "absence",
        "absence_days": (30.0, 44.0 + 17.0 / 24.0),
        "absence_c": 5.0,
        "outdoor_mean": 11.0,
        "seed": 45,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


def seasonal_room(**kw: object) -> RoomSpec:
    """§4.2 "long history": the radiator room of :func:`envelope_radiator_room` with an
    annual outdoor cycle (mean 11 °C, ±9 K, coldest on 20 January): heating in winter,
    almost none in summer."""
    base: dict[str, object] = {
        **envelope_radiator_room().__dict__,
        "name": "seasonal",
        "outdoor_mean": 11.0,
        "season_amp": 9.0,
        "seed": 46,
    }
    base.update(kw)
    return RoomSpec(**base)  # type: ignore[arg-type]


ROOMS: dict[str, Callable[..., RoomSpec]] = {
    "radiator": radiator_room,
    "fast_radiator": fast_radiator_room,
    "underfloor": underfloor_room,
    "no_outdoor": no_outdoor_room,
    "trv": trv_room,
    "trv_eco_comfort": trv_eco_comfort_room,
    "slow_radiator": slow_radiator_room,
    "trv_cycling": trv_cycling_room,
}


def seasonal_archive(
    spec: RoomSpec,
    days: int = 365,
    end_ts: int = 1_735_689_600,
    *,
    out_mean: float = 8.0,
    out_amp: float = 10.0,
    step_minutes: int = 5,
) -> dict[str, np.ndarray]:
    """Hourly archive columns (as :meth:`rtm_core.archive.HourlyArchive.columns`) of
    ``days`` days of ``spec``'s room ending at ``end_ts`` (UTC epoch s, hour-aligned),
    simulated on a ``step_minutes`` grid and rolled up to hours.

    Outdoor: ``out_mean − out_amp·cos(2π·(day − 20)/365)`` (coldest around 20 January
    when the archive ends on 1 January) + the spec's daily sinusoid (minimum at 03:00) +
    smooth weather fronts (``front_amp``). The room follows the same physics as
    :func:`generate` (on/off thermostat with hysteresis on the weekday comfort schedule,
    dead time, emitter lag, ``a + cold_gain·(20 − T_out)``, ``b``, ``c``; no neighbour,
    sun, windows or gaps), readings with the spec's noise and quantum. ``q_mean`` is the
    hour mean of ``u`` with an unknown lag (``q_tau_min`` NaN): windows recompute it.
    """
    rng = np.random.default_rng(spec.seed * 104729 + 3)
    step = int(step_minutes)
    per_h = 60 // step
    n_h = int(days) * 24
    n = n_h * per_h
    t_min = np.arange(n) * float(step)
    start_ts = int(end_ts) - n_h * 3600
    day = (start_ts / 86400.0 + t_min / 1440.0) % 365.0
    hour = ((start_ts % 86400) / 3600.0 + t_min / 60.0) % 24.0
    knots = rng.uniform(-spec.front_amp, spec.front_amp, int(days) // 3 + 3)
    fronts = np.interp(t_min / 1440.0, np.arange(len(knots)) * 3.0, knots)
    out = (
        out_mean
        - out_amp * np.cos(2.0 * np.pi * (day - 20.0) / 365.0)
        + spec.outdoor_daily_amp * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0)
        + 0.5 * fronts
    )
    comfort = np.zeros(n, dtype=bool)
    for lo, hi in spec.weekday_comfort:
        comfort |= (hour >= lo) & (hour < hi)
    sp = np.where(comfort, spec.comfort_c, spec.eco_c)
    d_steps = int(round(spec.dead_time_minutes / step))
    em_alpha = (
        1.0 - math.exp(-step / spec.emitter_tau_minutes) if spec.emitter_tau_minutes > 0 else 1.0
    )
    decay = math.exp(-spec.b * step / 60.0)
    temp = float(spec.eco_c)
    heating = False
    emitter = 0.0
    u = np.zeros(n)
    T = np.empty(n + 1)
    T[0] = temp
    for k in range(n):
        if temp < sp[k] - spec.hysteresis_k:
            heating = True
        elif temp > sp[k] + spec.hysteresis_k:
            heating = False
        u[k] = 1.0 if heating else 0.0
        u_del = u[k - d_steps] if k >= d_steps else 0.0
        emitter += em_alpha * (u_del - emitter)
        a_eff = spec.a + spec.cold_gain * (20.0 - out[k])
        teq = out[k] + (a_eff * emitter + spec.c) / spec.b
        temp = teq + (temp - teq) * decay
        T[k + 1] = temp
    q = spec.quantum
    meas = np.round((T + rng.normal(0.0, spec.noise_sigma, n + 1)) / q) * q
    hrs = meas[: n + 1 : per_h]
    return {
        "ts": start_ts + np.arange(n_h, dtype=np.int64) * 3600,
        "t_start": hrs[:-1].copy(),
        "t_end": hrs[1:].copy(),
        "t_mean": meas[:n].reshape(n_h, per_h).mean(axis=1),
        "out_sensor": out.reshape(n_h, per_h).mean(axis=1),
        "out_weather": out.reshape(n_h, per_h).mean(axis=1),
        "nb_mean": np.full(n_h, np.nan),
        "u_mean": u.reshape(n_h, per_h).mean(axis=1),
        "q_mean": u.reshape(n_h, per_h).mean(axis=1),
        "q_tau_min": np.full(n_h, np.nan),
        "q_d_min": np.full(n_h, np.nan),
        "sun": np.full(n_h, np.nan),
        "setpoint": sp.reshape(n_h, per_h).mean(axis=1),
        "valid_min": np.full(n_h, 60, dtype=np.int64),
        "flags": np.zeros(n_h, dtype=np.int64),
    }


# ----- a house of coupled rooms ---------------------------------------------------------
@dataclass
class HouseRun:
    """Truth and samples of :func:`generate_house`.

    ``rooms[i]``: room ``i`` as a :class:`SyntheticRun` (its samples carry the neighbour
    mean in ``neighbor_c``). Per-minute truth, row ``m`` = the state at the start of
    minute ``m``: ``temps`` (°C), ``emitter`` (emitter state 0..1) and ``u`` (heat signal
    before the dead time), each ``(minutes, rooms)``; ``outdoor`` per minute.
    ``neighbors[i]``: the rooms whose mean is room ``i``'s neighbour sensor.
    """

    specs: tuple[RoomSpec, ...]
    coupling: np.ndarray
    start: datetime
    rooms: list[SyntheticRun]
    temps: np.ndarray
    emitter: np.ndarray
    u: np.ndarray
    outdoor: np.ndarray
    neighbors: tuple[tuple[int, ...], ...]
    profile: OutdoorProfile
    exogenous: dict[int, Callable[[float], float]] = field(default_factory=dict)

    def minute(self, ts: datetime) -> int:
        return int((ts - self.start).total_seconds() // 60)

    def heat_signal(self, rooms: tuple[int, ...] | list[int]) -> np.ndarray:
        """Hourly mean emitter state of ``rooms`` (their mean) as ``(n, 2)`` rows
        ``(UTC epoch s of the hour, q)``: the house signal of a zone whose heated siblings
        are ``rooms`` (:meth:`rtm_core.model.ZoneModel.set_house_signal`)."""
        n_h = self.emitter.shape[0] // 60
        em = self.emitter[: n_h * 60][:, list(rooms)].mean(axis=1)
        ts = self.start.timestamp() + np.arange(n_h) * 3600.0
        return np.column_stack([ts, em.reshape(n_h, 60).mean(axis=1)])

    def continue_from(self, minute: int, u: tuple[float, ...], minutes: int) -> np.ndarray:
        """True temperatures of every room over ``minutes`` minutes from the start of
        ``minute`` with room ``i``'s heat signal forced to ``u[i]`` from then on (the
        signals already in the dead time still arrive): ``(minutes + 1, rooms)``, row 0
        the state at ``minute``."""
        return _house_steps(
            self.specs,
            self.coupling,
            self.profile,
            self.exogenous,
            int(minute),
            int(minutes),
            self.temps[minute],
            self.emitter[minute],
            self.u[:minute],
            forced=tuple(float(x) for x in u),
            start=self.start,
        )[0]


def _house_matrix(specs: tuple[RoomSpec, ...], coupling: np.ndarray) -> np.ndarray:
    """``A`` of ``dT/dt = A·T + g`` (losses to outdoors and between the rooms)."""
    K = np.array(coupling, dtype=float)
    np.fill_diagonal(K, 0.0)
    return K - np.diag([s.b for s in specs] + K.sum(axis=1))


def _house_steps(
    specs: tuple[RoomSpec, ...],
    coupling: np.ndarray,
    outdoor: Callable[[float], float],
    exogenous: dict[int, Callable[[float], float]],
    m0: int,
    minutes: int,
    temp: np.ndarray,
    emitter: np.ndarray,
    u_before: np.ndarray,
    *,
    forced: tuple[float, ...] | None,
    start: datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Minute steps of the coupled rooms from minute ``m0``: ``(temps, emitter, u,
    setpoint)``; temps and emitter ``(minutes + 1, R)`` from the start state, u and
    setpoint ``(minutes, R)``. ``u_before``: the heat signals before ``m0`` (dead time).
    ``forced`` replaces the thermostats by constant signals."""
    from .simulate import _expm  # the simulator's exact matrix exponential

    R = len(specs)
    exo = sorted(exogenous)
    free = [i for i in range(R) if i not in exogenous]
    A = _house_matrix(specs, coupling)
    nf = len(free)
    aug = np.zeros((2 * nf, 2 * nf))
    aug[:nf, :nf] = A[np.ix_(free, free)] / 60.0
    aug[:nf, nf:] = np.eye(nf) / 60.0
    E = _expm(aug)
    # one minute: x+ = Φ·x + Γ·g (plain floats: the loop runs once per simulated minute)
    phi, gam = E[:nf, :nf].tolist(), E[:nf, nf:].tolist()
    a_fx = A[np.ix_(free, exo)].tolist()
    d = [int(round(s.dead_time_minutes)) for s in specs]
    alpha = [
        1.0 - math.exp(-1.0 / s.emitter_tau_minutes) if s.emitter_tau_minutes > 0 else 1.0
        for s in specs
    ]
    # setpoints of every minute (the schedules depend on the clock only)
    m_all = np.arange(m0, m0 + minutes)
    t0 = start.timestamp()
    hour = ((t0 % 86400) / 3600.0 + m_all / 60.0) % 24.0
    we = (np.floor((t0 + 60.0 * m_all) / 86400.0) + 3) % 7 >= 5  # 1970-01-01: a Thursday
    sps = np.empty((minutes, R))
    for i, s in enumerate(specs):
        on_wd = np.zeros(minutes, dtype=bool)
        on_we = np.zeros(minutes, dtype=bool)
        for lo, hi in s.weekday_comfort:
            on_wd |= (hour >= lo) & (hour < hi)
        for lo, hi in s.weekend_comfort:
            on_we |= (hour >= lo) & (hour < hi)
        sps[:, i] = np.where(np.where(we, on_we, on_wd), s.comfort_c, s.eco_c)
    sp_l = sps.tolist()
    out_l = [outdoor(float(m)) for m in m_all]
    hist = [list(map(float, u_before[:, i])) for i in range(R)]
    temps = np.empty((minutes + 1, R))
    ems = np.empty((minutes + 1, R))
    heating = [False] * R
    x = [float(v) for v in temp]
    em = [float(v) for v in emitter]
    for i in exo:
        x[i] = float(exogenous[i](float(m0)))
    temps[0], ems[0] = x, em
    x_rows: list[list[float]] = []
    e_rows: list[list[float]] = []
    for k in range(minutes):
        tout = out_l[k]
        g = [0.0] * R
        for i, s in enumerate(specs):
            if forced is not None:
                ui = forced[i]
            elif s.forced_effort is not None:
                ui = s.forced_effort
            else:
                sp = sp_l[k][i]
                if x[i] < sp - s.hysteresis_k:
                    heating[i] = True
                elif x[i] > sp + s.hysteresis_k:
                    heating[i] = False
                ui = s.burner_duty if heating[i] else 0.0
            h = hist[i]
            h.append(ui)
            j = len(h) - 1 - d[i]
            u_del = h[j] if j >= 0 else 0.0
            em[i] = em[i] + alpha[i] * (u_del - em[i])
            g[i] = s.b * tout + s.a * em[i] + s.c
        gf = [
            g[fi] + sum(a_fx[r][q] * x[ej] for q, ej in enumerate(exo)) for r, fi in enumerate(free)
        ]
        xf = [x[fi] for fi in free]
        new = list(x)
        for r, fi in enumerate(free):
            pr, gr = phi[r], gam[r]
            new[fi] = sum(pr[q] * xf[q] for q in range(nf)) + sum(gr[q] * gf[q] for q in range(nf))
        for i in exo:
            new[i] = float(exogenous[i](float(m0 + k + 1)))
        x = new
        x_rows.append(x)
        e_rows.append(list(em))
    if minutes:
        temps[1:], ems[1:] = x_rows, e_rows
    us = np.array([h[len(u_before) :] for h in hist], dtype=float).T.reshape(minutes, R)
    return temps, ems, us, sps


def generate_house(
    specs: list[RoomSpec] | tuple[RoomSpec, ...],
    coupling: np.ndarray | list[list[float]],
    days: float,
    seed: int = 1,
    *,
    start: datetime = DEFAULT_START,
    sample_minutes: int = 5,
    neighbors: tuple[tuple[int, ...], ...] | None = None,
    exogenous: dict[int, Callable[[float], float]] | None = None,
) -> HouseRun:
    """Simulate ``days`` of a house whose rooms exchange heat with each other.

    Room ``i``: ``dT_i/dt = a_i·q_i − b_i·(T_i − T_out) − Σ_j K_ij·(T_i − T_j) + c_i``
    (``K`` = ``coupling``, symmetric, 1/h, diagonal ignored) with the dead time, the
    emitter lag and the on/off thermostat (hysteresis around its own comfort/eco
    schedule) or ``forced_effort`` of its :class:`RoomSpec`; ``a = 0`` with
    ``forced_effort = 0`` is an unheated room; a thermostat that calls for heat delivers
    ``burner_duty`` (a room that heats at part load, the burner cycles averaged). Every
    room sees the outdoor profile of ``specs[0]``. The rooms advance together by the
    exact exponential update of each minute (inputs held over the minute).
    ``exogenous[i]``: room ``i``'s temperature is prescribed (minutes → °C) instead of
    simulated, and the others still exchange heat with it (a neighbour the rooms are
    coupled to whose temperature follows no model).

    The truth is richer than the zone model: a room's exchange is ``Σ_j K_ij·(T_i − T_j)``
    with a different ``K_ij`` per room, not ``k_n·(T − mean)``, and the rest of the house
    has several modes, not the one of the companion node.

    Samples every ``sample_minutes``: each room's reading with its spec's noise and
    quantum, the outdoor reading, the reported effort and setpoint, and the neighbour
    sensor = the mean of the readings of ``neighbors[i]`` (default: every other room).
    No windows, gaps, glitches or excluded periods. ``seed`` drives the noise.
    """
    specs = tuple(specs)
    R = len(specs)
    K = np.asarray(coupling, dtype=float)
    if K.shape != (R, R) or not np.allclose(K, K.T):
        raise ValueError("generate_house: coupling must be a symmetric R×R matrix")
    exo = dict(exogenous or {})
    nbs = neighbors or tuple(tuple(j for j in range(R) if j != i) for i in range(R))
    n = int(round(days * 1440))
    profile = OutdoorProfile(specs[0], days, start)
    temps, ems, us, sps = _house_steps(
        specs,
        K,
        profile,
        exo,
        0,
        n,
        np.array([s.eco_c for s in specs], dtype=float),
        np.zeros(R),
        np.zeros((0, R)),
        forced=None,
        start=start,
    )
    outdoor = np.array([profile(float(m)) for m in range(n)])
    rng = np.random.default_rng(seed * 7907 + 13)
    rows = np.arange(0, n, sample_minutes)
    sigma = np.array([s.noise_sigma for s in specs])
    quant = np.array([s.quantum for s in specs])
    meas = np.round((temps[rows] + rng.normal(0.0, 1.0, (len(rows), R)) * sigma) / quant) * quant
    out_meas = np.round(outdoor[rows] + rng.normal(0.0, 0.1, len(rows)), 1)
    runs: list[SyntheticRun] = []
    for i, s in enumerate(specs):
        nb = meas[:, list(nbs[i])].mean(axis=1) if nbs[i] else None
        samples = [
            Sample(
                start + timedelta(minutes=int(m)),
                round(float(meas[r, i]), 2),
                float(out_meas[r]),
                float(us[m, i]),
                False,
                setpoint_c=float(sps[m, i]),
                neighbor_c=None if nb is None else round(float(nb[r]), 2),
            )
            for r, m in enumerate(rows)
        ]
        runs.append(
            SyntheticRun(
                s,
                start,
                samples,
                list(temps[:n, i]),
                list(outdoor),
                list(us[:, i]),
                list(sps[:, i]),
                profile,
                [],
                list(temps[:n][:, list(nbs[i])].mean(axis=1)) if nbs[i] else [],
            )
        )
    return HouseRun(specs, K, start, runs, temps[:n], ems[:n], us, outdoor, nbs, profile, exo)
