"""Solar proxy (spec §3.5, Task 7.2): clear-sky irradiance × cloud factor × facade
projection, offered to model selection and used in prediction only when selected."""

from __future__ import annotations

import math
import time
from datetime import timedelta
from functools import cache

import numpy as np
import pytest

from rtm_core import ModelConfig
from rtm_core import synthetic as syn
from rtm_core.archive import HourlyArchive
from rtm_core.base import ForecastPoint, Sample
from rtm_core.emitter import room_rollout
from rtm_core.features import nan_array, prepare_ring
from rtm_core.lag import lowpass
from rtm_core.model import ZoneModel
from rtm_core.ring import FineRing, resample
from rtm_core.rollup import rollup
from rtm_core.solar import (
    clear_sky_ghi,
    cloud_factor,
    facade_factor,
    solar_index,
)
from rtm_core.sun import azimuth_deg, elevation_deg, positions_deg

DAY_S = 86400.0


# -- the proxy -----------------------------------------------------------------------------
def test_clear_sky_ghi():
    assert clear_sky_ghi(90) == pytest.approx(1035, rel=0.01)
    assert clear_sky_ghi(-1) == 0
    assert clear_sky_ghi(0) == 0
    assert 0 < clear_sky_ghi(10) < clear_sky_ghi(30) < clear_sky_ghi(60)


def test_cloud_factor():
    assert cloud_factor(100) == 0.35
    assert cloud_factor(0) == 1.0
    assert cloud_factor(None) == 1.0
    assert cloud_factor(50) == pytest.approx(0.675)
    assert cloud_factor(150) == 0.35 and cloud_factor(-5) == 1.0  # clipped to 0..100 %


def test_facade_factor():
    assert facade_factor(180.0, 30.0, None) == 1.0
    # the sun straight in front of a south window: cos(elevation)
    assert facade_factor(180.0, 30.0, "s") == pytest.approx(math.cos(math.radians(30.0)))
    assert facade_factor(180.0, 30.0, "n") == 0.0  # behind the facade
    assert facade_factor(90.0, 20.0, "se") == pytest.approx(
        math.cos(math.radians(20.0)) * math.cos(math.radians(45.0))
    )
    assert facade_factor(180.0, -2.0, "s") == 0.0  # below the horizon
    assert facade_factor(180.0, 30.0, "none") == 1.0  # the option's "not set"
    with pytest.raises(ValueError):
        facade_factor(180.0, 30.0, "south")


def test_solar_index_vectorised():
    el = np.array([-5.0, 10.0, 30.0, 60.0])
    az = np.array([100.0, 120.0, 180.0, 200.0])
    cloud = np.array([np.nan, 0.0, 50.0, 100.0])
    idx = solar_index(el, cloud, az, "s")
    exp = [
        clear_sky_ghi(e)
        / 1000.0
        * cloud_factor(None if math.isnan(c) else c)
        * facade_factor(a, e, "s")
        for e, a, c in zip(el, az, cloud, strict=True)
    ]
    assert np.allclose(idx, exp)
    # without a direction the azimuth is not needed
    assert np.allclose(solar_index(el, cloud, None, None), solar_index(el, cloud, az, None))


def test_azimuth_matches_the_scalar_one_and_noon_is_south():
    lat, lon = syn.SUN_SITE
    ts = syn.DEFAULT_START.timestamp() + np.arange(0, 3 * DAY_S, 1800.0)
    el, az = positions_deg(ts, lat, lon)
    assert np.allclose(el, [elevation_deg(t, lat, lon) for t in ts], atol=1e-9)
    assert np.allclose(az, [azimuth_deg(t, lat, lon) for t in ts], atol=1e-9)
    noon = syn.DEFAULT_START.timestamp() + 12 * 3600.0  # 0° E: solar noon near 12 UTC
    assert azimuth_deg(noon, lat, lon) == pytest.approx(180.0, abs=3.0)
    assert azimuth_deg(noon - 4 * 3600.0, lat, lon) < 150.0  # morning: south-east
    assert azimuth_deg(noon + 4 * 3600.0, lat, lon) > 210.0  # afternoon: south-west


def test_solar_index_cost_over_two_years():
    # fit-time budget: the sun's position per row is memoised across refits (only new
    # rows are computed); the index itself is recomputed per fit, well under 20 ms
    lat, lon = syn.SUN_SITE
    ts = syn.DEFAULT_START.timestamp() + 1800.0 + np.arange(730 * 24) * 3600.0
    cloud = np.where(np.arange(ts.size) % 3 == 0, np.nan, 40.0)
    el, az = positions_deg(ts, lat, lon)
    best = math.inf
    for _ in range(5):
        t0 = time.process_time()
        solar_index(el, cloud, az, "sw")
        best = min(best, time.process_time() - t0)
    print(f"\n730 days solar index: {best * 1000:.1f} ms CPU")
    assert best < 0.008, best


# -- cloud history: ring and archive columns (additive) ------------------------------------
def _cloud_samples(n: int = 48, cloud=lambda k: 10.0 * (k % 10)):
    t0 = syn.DEFAULT_START
    return [
        Sample(
            t0 + timedelta(minutes=5 * k),
            20.0,
            5.0,
            0.0,
            cloud_pct=None if k in (7, 8) else cloud(k),
        )
        for k in range(n)
    ]


def test_ring_carries_cloud_and_round_trips():
    ring = resample(_cloud_samples(), 5.0, 15.0, 180.0)
    assert ring.cloud[0] == 0.0 and ring.cloud[3] == 30.0
    assert ring.cloud[7] == 60.0  # carried like the outdoor value
    back = FineRing.from_dict(ring.to_dict())
    assert back.cloud == ring.cloud
    for k in ("snapshot", "copy"):
        assert getattr(ring, k)().cloud == ring.cloud
    assert ring.head(5).cloud == ring.cloud[:5]
    # a ring without cloud data writes no column; an old document reads as None
    plain = resample(_cloud_samples(cloud=lambda k: None), 5.0, 15.0, 180.0)
    assert "cloud_e1" not in plain.to_dict()
    d = ring.to_dict()
    d.pop("cloud_e1")
    assert FineRing.from_dict(d).cloud == [None] * len(ring)


def test_ring_merge_trim_and_append_keep_cloud():
    ring = resample(_cloud_samples(), 5.0, 15.0, 180.0)
    a, b = ring.head(20), FineRing.from_dict(ring.to_dict())
    b.trim_before(ring.ts(10))
    m = a.merged(b)
    assert m.cloud == ring.cloud[: len(m)]
    c = ring.head(20)
    tail = FineRing.from_dict(ring.to_dict())
    tail.trim_before(ring.ts(20))
    c.append_rows(tail)
    assert c.cloud == ring.cloud


def test_rollup_and_archive_keep_the_hourly_cloud():
    ring = resample(_cloud_samples(n=13 * 12), 5.0, 15.0, 180.0)
    u = nan_array(ring.effort)
    rows = rollup(ring, u, None, ring.end_ts, u)
    assert rows and rows[0].cloud == pytest.approx(
        np.mean([v for v in ring.cloud[:12] if v is not None])
    )
    arch = HourlyArchive()
    arch.extend(rows)
    d = arch.to_dict()
    back = HourlyArchive.from_dict(d)
    assert [r.cloud for r in back.rows()] == pytest.approx([r.cloud for r in rows], abs=0.05)
    assert np.isfinite(back.columns()["cloud"]).all()
    # an archive document written before the column loads with no cloud
    d.pop("cloud")
    old = HourlyArchive.from_dict(d)
    assert all(r.cloud is None for r in old.rows())
    # an archive without cloud data writes no column
    plain = HourlyArchive()
    plain.extend(r._replace(cloud=None) for r in rows)
    assert "cloud" not in plain.to_dict()


# -- the facade: selection on held-out data, prediction ------------------------------------
FIT_DAYS, TEST_DAYS = 30, 10
HORIZON_H = 6


def _solar_spec(seed: int, gain: float) -> syn.RoomSpec:
    return syn.radiator_room(
        a=2.0,
        b=0.04,
        sun_index=True,
        solar_gain=gain,
        cloud_report=True,
        effort_events=True,
        seed=seed,
    )


@cache
def _run(seed: int, gain: float, days: int = FIT_DAYS + TEST_DAYS) -> syn.SyntheticRun:
    return syn.generate(_solar_spec(seed, gain), days, sample_minutes=5, windows=False)


def _model(
    run: syn.SyntheticRun, site: bool, direction: str | None = None, fit_days: int = FIT_DAYS
) -> ZoneModel:
    cut = run.start + timedelta(days=fit_days)
    m = ZoneModel(ModelConfig(window_direction=direction))
    if site:
        m.set_site(*syn.SUN_SITE)
    m.load_history([s for s in run.samples if s.ts < cut], replace=True)
    m.fit(cut)
    return m


def _test_ring(run: syn.SyntheticRun, fit_days: int = FIT_DAYS) -> FineRing:
    cut = run.start + timedelta(days=fit_days)
    cfg = ModelConfig()
    return resample(
        [s for s in run.samples if s.ts >= cut],
        cfg.step_minutes,
        cfg.max_gap_minutes,
        cfg.outdoor_max_gap_minutes,
    )


def _daytime_rmse(m: ZoneModel, ring: FineRing) -> float:
    """6-h open-loop RMSE from the origins between 7 and 12 h UTC (0° E: solar time),
    every 30 min, with the recorded outdoor, effort and cloud of the held-out days."""
    p = m.zone_params()
    assert p is not None and p.reliable
    step = ring.step_minutes
    q = lowpass(nan_array(ring.effort), p.tau_h_min, int(round(p.d_min / step)), step)
    out = nan_array(ring.outdoor)
    sun = m._sun(ring) if "solar" in p.terms else np.zeros(len(ring))
    t = prepare_ring(ring).t
    h = int(HORIZON_H * 60 / step)
    sse, cnt = 0.0, 0
    for k in range(0, len(ring) - h - 1, int(30 / step)):
        hour = (ring.ts(k) / 3600.0) % 24.0
        if not 7.0 <= hour <= 12.0 or not np.isfinite(t[k]):
            continue
        rows = slice(k, k + h)
        if not (np.isfinite(q[rows]).all() and np.isfinite(out[rows]).all()):
            continue
        sim = room_rollout(p, float(t[k]), q[rows], out[rows], None, sun[rows], step)
        meas = t[k + 1 : k + h + 1]
        ok = np.isfinite(meas)
        sse += float(((sim - meas)[ok] ** 2).sum())
        cnt += int(ok.sum())
    assert cnt > 500
    return math.sqrt(sse / cnt)


def _hourly_fit_seconds(site: bool) -> tuple[float, ZoneModel]:
    """Median CPU time of three ordinary hourly refits after the first fit."""
    run = _run(1, 1.5)
    cut = run.start + timedelta(days=FIT_DAYS)
    m = _model(run, site)
    times = []
    for h in range(3):
        a, b = cut + timedelta(hours=h), cut + timedelta(hours=h + 1)
        for s in run.samples:
            if a <= s.ts < b:
                m.add_sample(s)
        m.roll_up()
        t0 = time.process_time()
        m.fit(b)
        times.append(time.process_time() - t0)
    return sorted(times)[1], m


def test_an_hourly_refit_with_the_solar_term_selected_costs_about_the_same():
    # fit budget (review I2): with the term selected, an hourly refit between the daily
    # checks keeps it without re-scoring the set without it; measured offline on two
    # years of archive: +7 ms (median, paired) for ~1.8 s. Generous bound against CI noise
    with_sun, m = _hourly_fit_seconds(True)
    without, _ = _hourly_fit_seconds(False)
    assert "solar" in m.zone_params().terms
    print(f"\nhourly refit: {with_sun * 1000:.0f} ms with solar, {without * 1000:.0f} without")
    assert with_sun <= 1.3 * without + 0.03


def test_the_proxy_follows_the_synthetic_solar_index():
    run = _run(1, 1.5)
    m = ZoneModel()
    m.set_site(*syn.SUN_SITE)
    ring = _test_ring(run)
    idx = m._sun(ring)
    m0 = int(round((ring.start_ts - run.start.timestamp()) / 60.0))
    truth = np.asarray(run.sun[m0 : m0 + 5 * len(ring)]).reshape(-1, 5).mean(axis=1)
    assert np.abs(idx - truth[: len(idx)]).max() < 0.01


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_solar_is_selected_and_beats_no_solar_on_held_out_days(seed):
    run = _run(seed, 1.5)
    with_sun, without = _model(run, True), _model(run, False)
    p = with_sun.zone_params()
    assert p is not None and "solar" in p.terms, with_sun._summary
    assert p.s > 0
    ring = _test_ring(run)
    r1, r0 = _daytime_rmse(with_sun, ring), _daytime_rmse(without, ring)
    print(f"\nseed {seed}: 6-h daytime RMSE {r1:.3f} vs {r0:.3f} without solar")
    assert r1 <= 0.85 * r0


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("gain", [3.0, 4.0])
def test_under_strong_sun_the_lag_is_searched_with_the_solar_term(seed, gain):
    """Phase 7 review I1 (Task 8.1): the lag searched with the base terms only can be a
    wrong one when the sun heats strongly (seed 3, gain 3: (60, 0) for the true (0, 20)),
    and ``solar`` is then rejected at that lag. The daily solar check searches the lag
    again with the term and keeps it when it wins on held-out data."""
    run = _run(seed, gain)
    m = _model(run, True)
    p = m.zone_params()
    spec = _solar_spec(seed, gain)
    truth = spec.dead_time_minutes + spec.emitter_tau_minutes
    ratio = (p.tau_h_min + p.d_min) / truth
    print(f"\nseed {seed} gain {gain}: lag ({p.tau_h_min}, {p.d_min}), terms {p.terms}")
    assert "solar" in p.terms, m.last_fit_summary()["selection"]
    assert 0.6 <= ratio <= 1.6
    # the next hourly refit keeps the lag and the term (no flip between daily checks)
    m.fit(run.start + timedelta(days=FIT_DAYS, hours=1))
    q = m.zone_params()
    assert (q.tau_h_min, q.d_min) == (p.tau_h_min, p.d_min) and "solar" in q.terms


@pytest.mark.parametrize("seed", [1, 2])
def test_no_solar_room_does_not_select_solar_and_matches_the_model_without_sun(seed):
    run = _run(seed, 0.0)
    with_sun, without = _model(run, True), _model(run, False)
    p, p0 = with_sun.zone_params(), without.zone_params()
    assert p is not None and p0 is not None
    assert "solar" not in p.terms
    # not selected → the published parameters are those of the model without the proxy
    assert p._replace(selection=(), dropped_inputs=()) == p0._replace(
        selection=(), dropped_inputs=()
    )


def test_prediction_uses_the_forecast_cloud_only_when_solar_is_selected():
    run = _run(1, 1.5)
    m = _model(run, True)
    assert "solar" in m.zone_params().terms
    now = run.start + timedelta(days=FIT_DAYS, hours=8)  # morning: the sun is ahead

    def fc(cloud):
        return [ForecastPoint(now + timedelta(hours=h), 5.0, cloud_pct=cloud) for h in range(13)]

    clear = m.preheat(now, 17.0, 21.0, 5.0, fc(0.0))
    overcast = m.preheat(now, 17.0, 21.0, 5.0, fc(100.0))
    assert clear.minutes is not None and overcast.minutes is not None
    assert clear.minutes < overcast.minutes
    # the model without the term ignores the cloud
    m0 = _model(run, False)
    a, b = m0.preheat(now, 17.0, 21.0, 5.0, fc(0.0)), m0.preheat(now, 17.0, 21.0, 5.0, fc(100.0))
    assert a.minutes == b.minutes


def test_window_direction_changes_the_proxy_not_the_data():
    run = _run(1, 1.5)
    ring = _test_ring(run)
    m = ZoneModel(ModelConfig(window_direction="s"))
    m.set_site(*syn.SUN_SITE)
    south = m._sun(ring)
    m_n = ZoneModel(ModelConfig(window_direction="n"))
    m_n.set_site(*syn.SUN_SITE)
    north = m_n._sun(ring)
    assert south.max() > 0 and np.allclose(north, 0.0)  # 45° N in January: never north
    assert ModelConfig.from_mapping({"window_direction": "sw"}).window_direction == "sw"


def test_state_with_cloud_loads_in_a_model_without_site():
    run = _run(1, 1.5)
    m = _model(run, True)
    d = m.to_dict()
    assert "cloud_e1" in d["ring"]
    back = ZoneModel.from_dict(d, ModelConfig())
    assert back.ring.cloud == m.ring.cloud


def test_a_rejected_solar_term_is_scored_again_only_a_day_later(monkeypatch):
    import rtm_core.estimate as est

    run = _run(1, 1.5)
    m = ZoneModel()
    m.set_site(*syn.SUN_SITE)
    cut = run.start + timedelta(days=FIT_DAYS)
    m.load_history([s for s in run.samples if s.ts < cut], replace=True)
    m._solar_check = (cut.timestamp() - 3600.0, -0.01, m._solar_key)  # rejected 1 h ago
    tried: list[tuple[str, ...]] = []
    orig = est.open_loop_cv

    def spy(windows, terms, **kw):
        tried.append(tuple(terms))
        return orig(windows, terms, **kw)

    monkeypatch.setattr(est, "open_loop_cv", spy)
    m.fit(cut)
    assert not any("solar" in t for t in tried)
    assert "solar" not in m.zone_params().terms
    assert m.last_fit_summary()["selection"]["solar"] == -0.01  # the rejecting fit's gain
    tried.clear()
    m.fit(cut + timedelta(days=1, hours=1))  # a day later: tried again, and kept
    assert any("solar" in t for t in tried)
    assert "solar" in m.zone_params().terms
    assert (
        m._solar_check is not None
        and m._solar_check[0] == (cut + timedelta(days=1, hours=1)).timestamp()
    )


def _spy(monkeypatch):
    import rtm_core.estimate as est

    tried: list[tuple[str, ...]] = []
    orig = est.open_loop_cv

    def spy(windows, terms, **kw):
        tried.append(tuple(terms))
        return orig(windows, terms, **kw)

    monkeypatch.setattr(est, "open_loop_cv", spy)
    return tried


def test_a_kept_solar_term_is_not_rescored_within_a_day(monkeypatch):
    # fit budget (review I2): a zone with solar selected scores the set without it once a
    # day, not at every hourly refit
    run = _run(1, 1.5)
    cut = run.start + timedelta(days=FIT_DAYS)
    m = _model(run, True)
    assert "solar" in m.zone_params().terms
    gain = m.last_fit_summary()["selection"]["solar"]
    assert gain is not None and gain > 0.03
    tried = _spy(monkeypatch)
    m.fit(cut + timedelta(hours=1))
    assert tried and all("solar" in t for t in tried)
    assert "solar" in m.zone_params().terms
    assert m.last_fit_summary()["selection"]["solar"] == gain
    tried.clear()
    m.fit(cut + timedelta(days=1, hours=2))
    assert any("solar" not in t for t in tried)  # the daily check: full selection


def test_the_solar_check_survives_a_restart_for_the_same_site_and_window():
    run = _run(1, 1.5)
    m = _model(run, True, "s")
    check = m._solar_check
    assert check is not None
    d = m.to_dict()
    back = ZoneModel.from_dict(d, ModelConfig(window_direction="s"))
    back.set_site(*syn.SUN_SITE)
    assert back._solar_check == check and back._solar_fresh(check[0] + 3600.0)
    other = ZoneModel.from_dict(d, ModelConfig(window_direction="e"))
    other.set_site(*syn.SUN_SITE)
    assert not other._solar_fresh(check[0] + 3600.0)  # another facade: checked again
    back.set_site(10.0, 20.0)  # the site moved after the restore: checked again
    assert not back._solar_fresh(check[0] + 3600.0)
    # a document without the key (older core) loads with no check
    d.pop("solar_check")
    assert ZoneModel.from_dict(d, ModelConfig())._solar_check is None


# -- fix round 1: minors -------------------------------------------------------------------
def test_forecast_cloud_needs_a_fit_mostly_on_cloud_data():
    # review M1: right after the upgrade the archive is mostly clear-sky (no cloud column):
    # s was fitted on the clear-sky proxy, so the prediction stays clear sky until most of
    # the weighted archive carries cloud
    run = _run(1, 1.5)
    m = _model(run, True)
    p = m.zone_params()
    now = run.start + timedelta(days=FIT_DAYS, hours=8)
    fc = [ForecastPoint(now + timedelta(hours=h), 5.0, cloud_pct=100.0) for h in range(13)]
    assert m._fit_cloud_share() > 0.9
    m_ts = np.arange(0, 600, 30.0)
    cloudy = m._sun_fn(p, now.timestamp(), fc)(m_ts)
    rows = m.archive.rows()
    m.archive = HourlyArchive()
    m.archive.extend(r._replace(cloud=None) for r in rows[: len(rows) * 2 // 3])
    m.archive.extend(rows[len(rows) * 2 // 3 :])
    assert m._fit_cloud_share() < 0.5
    clear = m._sun_fn(p, now.timestamp(), fc)(m_ts)
    assert clear.max() > 0 and (clear >= cloudy).all() and (clear > cloudy).any()


def test_the_cloud_now_is_at_most_the_outdoor_gap_old_relative_to_now():
    # review M2: the age is measured against now, for the pending samples and the ring
    run = _run(1, 1.5)
    m = _model(run, True)
    end = m.ring.end_ts
    assert m._cloud_now(end) is not None
    gap = m.config.outdoor_max_gap_minutes * 60.0
    assert m._cloud_now(end + gap + 600.0) is None


def test_the_fit_ring_sun_memo_survives_another_ring():
    # review M6: evaluating another ring does not evict the fit ring's sun positions
    run = _run(1, 1.5)
    m = _model(run, True)
    before = dict(m._elev_memo)
    m._sun(_test_ring(run))
    assert "sun" in m._elev_memo and m._elev_memo["sun"][0] is before["sun"][0]


def test_a_document_without_the_new_keys_loads_and_unknown_keys_are_ignored():
    # review M4: the additive store (an older core writes no cloud / solar check; a newer
    # one may write keys this core does not know)
    run = _run(1, 1.5)
    m = _model(run, True)
    d = m.to_dict()
    old = {**d, "ring": {k: v for k, v in d["ring"].items() if k != "cloud_e1"}}
    old["archive"] = {k: v for k, v in d["archive"].items() if k != "cloud"}
    old["pending"] = [row[:8] for row in d["pending"]]
    old.pop("solar_check")
    back = ZoneModel.from_dict(old, ModelConfig())
    assert all(v is None for v in back.ring.cloud) and back._solar_check is None
    assert all(r.cloud is None for r in back.archive.rows())
    again = back.to_dict()
    assert "cloud_e1" not in again["ring"] and "cloud" not in again["archive"]
    newer = {**d, "future_key": 1, "ring": {**d["ring"], "future_col": [1]}}
    newer["archive"] = {**d["archive"], "future_col": [1]}
    assert ZoneModel.from_dict(newer, ModelConfig()).ring.cloud == m.ring.cloud
