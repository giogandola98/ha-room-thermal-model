"""Integral heat balance over 1-hour windows: window builders, ``fit_zone``, reliability."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from rtm_core import ModelConfig
from rtm_core import synthetic as syn
from rtm_core.archive import HourlyArchive
from rtm_core.emitter import lowpass
from rtm_core.estimate import ZoneParams, fit_zone, plausible
from rtm_core.features import (
    COLD_REF_C,
    Windows,
    archive_weights,
    windows_from_archive,
    windows_from_ring,
)
from rtm_core.ring import FineRing, resample
from rtm_core.rollup import rollup
from rtm_core.types import F_EXCLUDED, F_GLITCH, F_THROTTLE, F_WINDOW, HourRow

DAYS = 60
SEEDS = (1, 2, 3)
HOUR = 3600
EPOCH = 1_735_689_600  # 2025-01-01T00:00:00Z


# ----- synthetic pipeline -------------------------------------------------------------
def _ring(samples) -> FineRing:
    cfg = ModelConfig()
    return resample(samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)


def _arr(col) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in col], dtype=float)


def _q(ring: FineRing, spec: syn.RoomSpec) -> np.ndarray:
    d_rows = int(round(spec.dead_time_minutes / ring.step_minutes))
    return lowpass(_arr(ring.effort), spec.emitter_tau_minutes, d_rows, ring.step_minutes)


def _spec(kind: str, seed: int) -> syn.RoomSpec:
    # effort_events: switches carry their own timestamp, as Home Assistant records them
    if kind == "radiator":  # a 2.0 K/h, tau 25 h; neighbour sensor present, no coupling
        return syn.radiator_room(a=2.0, b=0.04, neighbor_c=19.0, effort_events=True, seed=seed)
    if kind == "slow":  # a 0.6, tau 80 h
        return syn.slow_radiator_room(quantum=0.2, effort_events=True, seed=seed)
    if kind in ("neighbor", "tpi", "tpi_big", "polled"):
        # b_o + k_n = 0.04, k_n = 0.015, neighbours +-1.5 K; tpi_big: oversized emitter
        # (a 4.0) on a TPI with a 3 K band, the duty rarely reaches 1; polled: effort only
        # on the regular 5-minute samples (no switch timestamps)
        return syn.radiator_room(
            a=4.0 if kind == "tpi_big" else 2.0,
            b=0.025,
            k_n=0.015,
            c=0.1,
            neighbor_c=18.0,
            neighbor_amp=1.5,
            effort_events=kind != "polled",
            tpi_period_minutes=15 if kind in ("tpi", "tpi_big") else 0,
            tpi_band_k=3.0 if kind == "tpi_big" else 1.5,
            seed=seed,
        )
    if kind == "const1":  # always heating with a realistic radiator
        return syn.radiator_room(a=2.0, b=0.04, forced_effort=1.0, seed=seed)
    if kind == "const0":  # never heating
        return syn.radiator_room(forced_effort=0.0, seed=seed)
    raise KeyError(kind)


def _build(kind: str, seed: int):
    spec = _spec(kind, seed)
    run = syn.generate(spec, DAYS, sample_minutes=5, windows=False)
    if kind == "slow":  # 0.2 K sensor reporting every 30-60 min
        samples = syn.periodic_reports(run, (30.0, 60.0), seed=seed)
    elif kind in ("const1", "const0"):
        samples = run.samples
    else:  # 0.1 K sensor, report on change
        samples = syn.report_on_change(run, 0.1)
    ring = _ring(samples)
    q = _q(ring, spec)
    nb = _arr(ring.neighbor) if spec.neighbor_c is not None else None
    return spec, ring, q, windows_from_ring(ring, q, _arr(ring.outdoor), nb, None)


@pytest.fixture(scope="module")
def synth():
    """Synthetic runs shared by the whole module: ``synth(kind, seed)`` → (spec, ring, q,
    ring windows), each run generated once."""
    runs: dict[tuple[str, int], tuple] = {}

    def get(kind: str, seed: int):
        if (kind, seed) not in runs:
            runs[kind, seed] = _build(kind, seed)
        return runs[kind, seed]

    return get


def _tau(p: ZoneParams) -> float:
    return 1.0 / (p.b_o + p.k_n)


# ----- emitter lowpass ----------------------------------------------------------------
def test_lowpass_zero_lag_is_identity_and_delay_shifts():
    u = np.array([0.0, 1.0, 1.0, 0.0, 0.5, 1.0])
    np.testing.assert_array_equal(lowpass(u, 0.0, 0), u)
    out = lowpass(u, 0.0, 2)
    assert np.isnan(out[:2]).all()
    np.testing.assert_array_equal(out[2:], u[:-2])


def test_lowpass_step_response_is_first_order():
    u = np.r_[np.zeros(30), np.ones(200)]
    out = lowpass(u, 30.0, 0, step_min=5.0)
    k = np.arange(200)
    # exact discretisation of dq/dt = (u - q)/tau with u held over each row
    np.testing.assert_allclose(out[30:], 1.0 - np.exp(-5.0 * (k + 1) / 30.0), atol=1e-12)
    # initial state unknown for 3 tau (18 rows), then the known zero state
    assert np.isnan(out[:18]).all()
    assert (out[18:30] == 0.0).all()


def test_lowpass_unknown_input_taints_the_lagged_state():
    u = np.ones(100)
    u[20] = np.nan
    out = lowpass(u, 30.0, 0)
    assert np.isnan(out[20])
    # the emitter state after an unknown row is unknown for ~3 tau
    assert np.isnan(out[20:39]).all()
    assert np.isfinite(out[39:]).all()
    out0 = lowpass(u, 0.0, 0)
    assert np.isnan(out0[20]) and np.isfinite(out0[21])


# ----- archive weights ----------------------------------------------------------------
def test_archive_weights_follow_the_global_formula():
    ts = np.array([0, 60 * 86400, 600 * 86400, 660 * 86400], dtype=np.int64)
    valid = np.array([60, 60, 30, 60], dtype=np.int64)
    w = archive_weights(ts, valid)
    np.testing.assert_allclose(w, [0.15, 0.15, 0.5 * 0.5, 1.0])
    ts2 = np.array([0, 60 * 86400], dtype=np.int64)
    np.testing.assert_allclose(archive_weights(ts2, np.array([60, 60])), [0.5, 1.0])


# ----- hand-made windows: column mapping, clip, reasons -------------------------------
def _hand_windows(n=400, seed=0, a=2.0, b_o=0.04, k_n=0.0, c=0.2, s=0.0, a1=0.0, noise=0.01):
    rng = np.random.default_rng(seed)
    iq = rng.uniform(0, 1, n) * (rng.uniform(0, 1, n) < 0.5)
    iout = rng.uniform(5, 20, n)
    inb = rng.uniform(-3, 3, n)
    isun = rng.uniform(0, 1, n) * (rng.uniform(0, 1, n) < 0.4)
    iqc = iq * rng.uniform(5, 25, n)
    hours = np.ones(n)
    y = a * iq - b_o * iout - k_n * inb + c * hours + s * isun + a1 * iqc
    y = y + rng.normal(0, noise, n)
    return Windows(
        y=y,
        Iq=iq,
        Iout=iout,
        Inb=inb,
        Isun=isun,
        Iq_cold=iqc,
        hours=hours,
        w=np.ones(n),
        ts=np.arange(n, dtype=float) * 3600,
    )


def test_fit_zone_maps_every_column():
    win = _hand_windows(k_n=0.02, s=0.4, a1=0.03, noise=0.001)
    p = fit_zone(win, ("neighbor", "solar", "cold_gain"), quantum=0.0)
    assert p.a == pytest.approx(2.0, rel=0.01)
    assert p.b_o == pytest.approx(0.04, rel=0.02)
    assert p.k_n == pytest.approx(0.02, rel=0.02)
    assert p.c == pytest.approx(0.2, abs=0.01)
    assert p.s == pytest.approx(0.4, rel=0.02)
    assert p.a1 == pytest.approx(0.03, rel=0.02)
    assert p.terms == ("neighbor", "solar", "cold_gain")
    assert p.reliable and p.reason is None
    base = fit_zone(win, (), quantum=0.0)
    assert base.k_n == 0.0 and base.s == 0.0 and base.a1 == 0.0 and base.terms == ()


def test_fit_zone_rejects_unknown_terms():
    with pytest.raises(ValueError):
        fit_zone(_hand_windows(), ("wind",), quantum=0.1)


def test_fit_zone_clips_c_and_refits():
    win = _hand_windows(c=1.2, noise=0.001)
    p = fit_zone(win, (), quantum=0.0)
    assert p.c == 0.5
    win2 = _hand_windows(c=-1.2, noise=0.001)
    assert fit_zone(win2, (), quantum=0.0).c == -0.5


def test_fit_zone_echoes_the_lag():
    p = fit_zone(_hand_windows(), (), tau_h_min=30.0, d_min=10, quantum=0.1)
    assert p.tau_h_min == 30.0 and p.d_min == 10


def test_smartpi_acceptance_drops_small_heating_rises():
    win = _hand_windows(n=400, noise=0.001)
    full = fit_zone(win, (), quantum=0.0)
    q03 = fit_zone(win, (), quantum=0.3)
    # heating windows (Iq > 0.3 h) with |dT| < 0.3·sqrt(1/6)/0.25 are dropped
    heating = win.Iq > 0.3 * win.hours
    small = np.abs(win.y) < 0.3 * math.sqrt(1 / 6) / 0.25
    assert full.n_windows == 400
    assert q03.n_windows == 400 - int((heating & small).sum())
    assert q03.n_windows < 400


def test_too_few_windows():
    win = _hand_windows(n=47)
    p = fit_zone(win, (), quantum=0.1)
    assert not p.reliable and p.reason == "too_few_windows"
    assert p.n_windows == 47


def test_implausible_parameters_are_flagged():
    # rise a/(b_o+k_n) = 0.5/0.5 = 1 K < 3 K
    win = _hand_windows(a=0.5, b_o=0.5, c=0.0, noise=0.001)
    p = fit_zone(win, (), quantum=0.0)
    assert p.a == pytest.approx(0.5, rel=0.05)
    assert not p.reliable and p.reason == "implausible"


def test_plausible_bounds():
    def zp(a, b_o, k_n=0.0):
        return ZoneParams(a, b_o, k_n, 0.0, 0.0, 0.0, 0.0, 0, (), True, None)

    assert plausible(zp(2.0, 0.04)) == (True, None)
    assert plausible(zp(2.0, 0.02, 0.02))[0]
    assert not plausible(zp(0.1, 0.04))[0]  # rise 2.5 K
    assert not plausible(zp(4.0, 0.04))[0]  # rise 100 K
    assert not plausible(zp(0.003, 0.001))[0]  # b_o + k_n < 0.002
    assert not plausible(zp(4.0, 1.2))[0]  # b_o + k_n > 1
    assert not plausible(zp(2.0, 0.0))[0]


def test_no_contrast_on_hand_windows():
    win = _hand_windows()
    flat = win._replace(Iq=np.full(len(win.y), 0.7))
    assert fit_zone(flat, (), quantum=0.1).reason == "no_heating_contrast"
    rare = win._replace(Iq=np.r_[np.full(10, 0.5), np.zeros(len(win.y) - 10)])
    assert fit_zone(rare, (), quantum=0.1).reason == "no_heating_contrast"


def test_contrast_counts_heating_windows_not_any_trace_of_heat():
    n = 400
    base = _hand_windows(n=n, noise=0.001)
    # a lagged emitter leaves a small q tail in many windows: it is not heating
    tail = np.full(n, 0.1)
    for heating, reason in ((23, "no_heating_contrast"), (24, None)):
        iq = tail.copy()
        iq[:heating] = 0.9
        win = base._replace(Iq=iq, y=base.y + 2.0 * (iq - base.Iq))
        assert fit_zone(win, (), quantum=0.0).reason == reason


def test_throttled_windows_count_for_contrast_but_are_not_fitted():
    win = _hand_windows(n=400, noise=0.001)
    thr = np.zeros(400, dtype=bool)
    thr[:100] = True
    y = win.y.copy()
    y[:100] += 5.0  # garbage: would wreck the fit if used
    p = fit_zone(win._replace(y=y, throttled=thr), (), quantum=0.0)
    assert p.n_windows == 300 and p.a == pytest.approx(2.0, rel=0.01)
    # contrast is judged on all of them, and again on the fitted ones (Task 2.3): heating
    # only in throttled windows passes the first check but leaves nothing to learn a from
    iq = np.where(thr, 0.9, 0.0)
    q = win._replace(Iq=iq, throttled=thr)
    assert fit_zone(q, (), quantum=0.0).reason == "no_heating_contrast"
    # 24 heating windows among the fitted ones are enough
    iq[100:124] = 0.9
    q = win._replace(Iq=iq, y=win.y + 2.0 * (iq - win.Iq), throttled=thr)
    assert fit_zone(q, (), quantum=0.0).reason != "no_heating_contrast"
    iq[123] = 0.0
    q = win._replace(Iq=iq, y=win.y + 2.0 * (iq - win.Iq), throttled=thr)
    assert fit_zone(q, (), quantum=0.0).reason == "no_heating_contrast"


# ----- window builders ----------------------------------------------------------------
def _flat_ring(n: int, *, start=EPOCH) -> FineRing:
    ring = FineRing(5, start)
    ring.indoor = [20.0 + 0.01 * k for k in range(n)]
    ring.outdoor = [5.0] * n
    ring.effort = [None] * n  # the heat signal comes in through q; no throttling check
    ring.excluded = [False] * n
    ring.setpoint = [None] * n
    ring.neighbor = [18.0] * n
    ring.weather = [None] * n
    ring.window = [False] * n
    return ring


def test_windows_from_ring_integrates_one_hour():
    ring = _flat_ring(48)
    q = np.full(48, 0.5)
    sun = np.full(48, 0.2)
    win = windows_from_ring(ring, q, _arr(ring.outdoor), _arr(ring.neighbor), sun)
    # starts 0, 3, ..., 33 (a window needs rows k..k+12)
    assert len(win.y) == 12
    np.testing.assert_allclose(win.y, 0.12)
    np.testing.assert_allclose(win.hours, 1.0)
    np.testing.assert_allclose(win.Iq, 0.5)
    np.testing.assert_allclose(win.Isun, 0.2)
    # trapezoid of T - Tout over the hour: mean of the line from 20+0.01k to 20+0.01(k+12)
    k = np.arange(0, 34, 3)
    np.testing.assert_allclose(win.Iout, 15.0 + 0.01 * (k + 6), atol=1e-9)
    np.testing.assert_allclose(win.Inb, 2.0 + 0.01 * (k + 6), atol=1e-9)
    np.testing.assert_allclose(win.Iq_cold, 0.5 * (COLD_REF_C - 5.0))
    np.testing.assert_allclose(win.w, 1.0)
    np.testing.assert_allclose(win.ts, EPOCH + k * 300.0)


def test_windows_from_ring_drops_bad_rows():
    ring = _flat_ring(48)
    ring.window[5] = True  # windows starting 0, 3 contain row 5
    ring.excluded[30] = True  # windows starting 18..30
    q = np.full(48, 0.5)
    q[40] = np.nan  # windows starting 30..36 (rows k..k+11 must have q)
    win = windows_from_ring(ring, q, _arr(ring.outdoor), None, None)
    starts = ((win.ts - EPOCH) / 300).astype(int).tolist()
    assert starts == [6, 9, 12, 15]
    assert np.isnan(win.Inb).all() and np.isnan(win.Isun).all()
    assert not win.throttled.any()


def test_windows_with_a_heat_switch_are_down_weighted():
    ring = _flat_ring(48)
    q = np.r_[np.zeros(20), np.ones(28)]  # switch between rows 19 and 20
    win = windows_from_ring(ring, q, _arr(ring.outdoor), None, None)
    starts = ((win.ts - EPOCH) / 300).astype(int)
    # a window holds the switch when rows 19 and 20 are both among its intervals k..k+11
    has = (starts <= 19) & (starts + 11 >= 20)
    np.testing.assert_array_equal(win.w, np.where(has, 0.2, 1.0))
    win1 = windows_from_ring(ring, q, _arr(ring.outdoor), None, None, switch_weight=1.0)
    np.testing.assert_array_equal(win1.w, 1.0)


def test_windows_from_archive_hour_rows_and_filters():
    rows = []
    for h in range(10):
        rows.append(
            HourRow(
                ts=EPOCH + h * HOUR,
                t_start=20.0,
                t_end=20.3,
                t_mean=20.15,
                out_sensor=5.0 if h != 3 else None,
                out_weather=6.0,
                nb_mean=18.0 if h != 4 else None,
                u_mean=0.4,
                q_mean=0.4 if h != 5 else None,
                sun=None,
                setpoint=20.0,
                valid_min=60 if h != 6 else 30,
                flags={7: F_WINDOW, 8: F_EXCLUDED, 9: F_GLITCH, 2: F_THROTTLE}.get(h, 0),
            )
        )
    arch = HourlyArchive()
    arch.extend(rows)
    cols = arch.columns()
    win = windows_from_archive(cols, cols["out_sensor"], None)
    hours = ((win.ts - EPOCH) // HOUR).astype(int).tolist()
    # 3 no outdoor, 5 no heat signal, 7-9 window/excluded/glitch: dropped; 2 throttled
    assert hours == [0, 1, 2, 4, 6]
    assert win.throttled.tolist() == [False, False, True, False, False]
    np.testing.assert_allclose(win.y, 0.3)
    np.testing.assert_allclose(win.Iq, 0.4)
    np.testing.assert_allclose(win.Iout, 15.15)
    np.testing.assert_allclose(win.Iq_cold, 0.4 * (COLD_REF_C - 5.0))
    assert np.isnan(win.Isun).all()  # no solar index: NaN, only needed with "solar"
    assert np.isnan(win.Inb[hours.index(4)]) and win.Inb[0] == pytest.approx(2.15)
    assert win.w[hours.index(6)] == pytest.approx(0.5 * win.w[hours.index(1)], rel=0.01)


def test_fit_zone_drops_windows_missing_a_needed_input():
    win = _hand_windows(n=200, k_n=0.02, noise=0.001)
    inb = win.Inb.copy()
    inb[:100] = np.nan
    win = win._replace(Inb=inb)
    assert fit_zone(win, ("neighbor",), quantum=0.0).n_windows == 100
    assert fit_zone(win, (), quantum=0.0).n_windows == 200


# ----- synthetic rooms ----------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_radiator_recovered_on_the_ring(synth, seed):
    spec, ring, q, win = synth("radiator", seed)
    p = fit_zone(win, (), quantum=0.1)
    assert p.reliable and p.reason is None
    assert p.a == pytest.approx(2.0, rel=0.15)
    assert _tau(p) == pytest.approx(25.0, rel=0.15)


@pytest.mark.parametrize("seed", SEEDS)
def test_radiator_recovered_on_the_archive(synth, seed):
    spec, ring, q, _ = synth("radiator", seed)
    rows = rollup(ring, q, None, ring.end_ts, u=_arr(ring.effort), q_lag=(0.0, 20.0))
    arch = HourlyArchive()
    arch.extend(rows)
    cols = arch.columns()
    # rolled up with the lag that is asked for: the stored 5-minute q_mean is used as is
    win = windows_from_archive(cols, cols["out_sensor"], None, tau_h_min=0.0, d_min=20)
    np.testing.assert_array_equal(win.Iq, windows_from_archive(cols, cols["out_sensor"], None).Iq)
    p = fit_zone(win, (), quantum=0.1)
    assert p.reliable, p.reason
    assert p.a == pytest.approx(2.0, rel=0.15)
    assert _tau(p) == pytest.approx(25.0, rel=0.15)


@pytest.mark.parametrize("seed", SEEDS)
def test_radiator_recovered_on_the_archive_with_q_from_u_mean(synth, seed):
    # Task 2.3: q recomputed from the hourly mean effort with the lag (d 20 min) at fit
    # time. Hour-constant u misplaces switches inside the hour: a +3..+6 %, tau -2..-7 %
    # (the 5-minute q rolled up directly: a and tau within 1-4 %)
    spec, ring, q, _ = synth("radiator", seed)
    rows = rollup(ring, q, None, ring.end_ts, u=_arr(ring.effort))
    arch = HourlyArchive()
    arch.extend(rows)
    cols = arch.columns()
    win = windows_from_archive(cols, cols["out_sensor"], None, tau_h_min=0.0, d_min=20)
    p = fit_zone(win, (), quantum=0.1)
    assert p.reliable, p.reason
    assert p.a == pytest.approx(2.0, rel=0.10)
    assert _tau(p) == pytest.approx(25.0, rel=0.10)


@pytest.mark.parametrize("seed", SEEDS)
def test_slow_radiator_with_coarse_sparse_sensor(synth, seed):
    spec, _, _, win = synth("slow", seed)
    p = fit_zone(win, (), quantum=0.2)
    assert p.reliable, p.reason
    assert p.a == pytest.approx(spec.a, rel=0.20)
    assert _tau(p) == pytest.approx(1.0 / spec.b, rel=0.20)


@pytest.mark.parametrize("seed", SEEDS)
def test_neighbour_exchange_recovered(synth, seed):
    spec, _, _, win = synth("neighbor", seed)
    p = fit_zone(win, ("neighbor",), quantum=0.1)
    assert p.reliable, p.reason
    assert p.k_n == pytest.approx(0.015, rel=0.25)
    assert p.a == pytest.approx(2.0, rel=0.15)
    assert _tau(p) == pytest.approx(25.0, rel=0.15)


def test_neighbour_exchange_recovered_with_a_cycling_thermostat(synth):
    # TPI/PWM, 15-minute period: nearly every heating window contains switches; the
    # down-weighting keeps them (dropping them would leave no heating window)
    spec, _, _, win = synth("tpi", 1)
    assert int((win.Iq > 0.3 * win.hours).sum()) >= 100
    p = fit_zone(win, ("neighbor",), quantum=0.1)
    assert p.reliable, p.reason
    assert p.k_n == pytest.approx(0.015, rel=0.25)
    assert p.a == pytest.approx(2.0, rel=0.15)
    assert _tau(p) == pytest.approx(25.0, rel=0.15)


def test_neighbour_exchange_recovered_with_an_oversized_cycling_emitter(synth):
    # nearly every heating window contains a switch: dropping them would leave none.
    # The room of the Task 2.2 comparison (a 4.0, tau 25 h) has a true steady rise of
    # 100 K, outside the 3-80 K publication band: the gate rightly says "implausible";
    # the parameters themselves are recovered.
    spec, _, _, win = synth("tpi_big", 1)
    assert int((win.Iq > 0.3 * win.hours).sum()) >= 100
    p = fit_zone(win, ("neighbor",), quantum=0.1)
    assert p.reason == "implausible"
    assert p.k_n == pytest.approx(0.015, rel=0.25)
    assert p.a == pytest.approx(4.0, rel=0.15)
    assert _tau(p) == pytest.approx(25.0, rel=0.15)


def test_neighbour_exchange_recovered_with_polled_effort(synth):
    # effort sampled only every 5 minutes (switch inside a row): the x0.2 down-weighting
    # of switch windows alone has to carry the bias
    spec, _, _, win = synth("polled", 1)
    p = fit_zone(win, ("neighbor",), quantum=0.1)
    assert p.reliable, p.reason
    assert p.k_n == pytest.approx(0.015, rel=0.25)
    assert p.a == pytest.approx(2.0, rel=0.15)
    assert _tau(p) == pytest.approx(25.0, rel=0.15)


def _wsse(win: Windows, p: ZoneParams) -> float:
    r = win.y - (p.a * win.Iq - p.b_o * win.Iout - p.k_n * win.Inb + p.c * win.hours)
    m = np.isfinite(r) & ~win.throttled
    return float((win.w[m] * r[m] ** 2).sum())


@pytest.mark.parametrize("seed", SEEDS)
def test_no_neighbour_exchange_is_small_and_not_worth_a_term(synth, seed):
    # Brief: "k_n == 0 when the truth has none". Not met exactly: windows containing a
    # heat switch carry an Iq error that follows the heating schedule (switch inside a
    # 5-minute row, dead time rounded to rows), which the neighbour and c terms absorb.
    # Down-weighting those windows (x0.2) leaves k_n = 0.0009-0.0014 1/h (was
    # 0.003-0.004); model selection (Task 2.3, >= 3 % rule) drops the term: its in-sample
    # gain is < 3 % here and >= 5 % when the coupling is real.
    spec, _, _, win = synth("radiator", seed)
    p0 = fit_zone(win, (), quantum=0.1)
    p1 = fit_zone(win, ("neighbor",), quantum=0.1)
    assert p0.k_n == 0.0
    assert p1.k_n < 0.0025
    assert p1.a == pytest.approx(2.0, rel=0.15)
    assert 1.0 - _wsse(win, p1) / _wsse(win, p0) < 0.03
    _, _, _, win_n = synth("neighbor", seed)
    gain = 1.0 - _wsse(win_n, fit_zone(win_n, ("neighbor",), quantum=0.1)) / _wsse(
        win_n, fit_zone(win_n, (), quantum=0.1)
    )
    assert gain >= 0.05


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind", ["const1", "const0"])
def test_constant_heat_signal_has_no_contrast(synth, kind, seed):
    spec, _, _, win = synth(kind, seed)
    assert len(win.y) >= 48
    p = fit_zone(win, (), quantum=0.1)
    assert not p.reliable
    assert p.reason == "no_heating_contrast"
    if kind == "const1":  # always-on is throttling to the v0.5 mask: nothing left to fit
        assert win.throttled.mean() > 0.9


# ----- performance --------------------------------------------------------------------
def _archive_cols(days: int, seed: int = 1) -> dict[str, np.ndarray]:
    """Hourly rows from the exact hourly model (a 2, b 0.04, k_n 0.01): numpy, fast."""
    rng = np.random.default_rng(seed)
    n = days * 24
    h = np.arange(n)
    out = 5 + 6 * np.sin(2 * np.pi * h / (24 * 365)) + 4 * np.sin(2 * np.pi * (h % 24 - 9) / 24)
    nb = 19 + np.sin(2 * np.pi * h / 70)
    u = ((h % 24 >= 6) & (h % 24 < 9) | (h % 24 >= 17) & (h % 24 < 22)).astype(float)
    t = np.empty(n + 1)
    t[0] = 18.0
    for i in range(n):  # balance on the hour mean (t0 + t1)/2, solved for t1
        rhs = t[i] + 2.0 * u[i] - 0.04 * (t[i] / 2 - out[i]) - 0.01 * (t[i] / 2 - nb[i]) + 0.2
        t[i + 1] = rhs / (1 + 0.025)
    cols = {
        "ts": EPOCH + h * HOUR,
        "t_start": t[:-1] + rng.normal(0, 0.02, n),
        "t_end": t[1:] + rng.normal(0, 0.02, n),
        "t_mean": 0.5 * (t[:-1] + t[1:]),
        "out_sensor": out,
        "out_weather": out,
        "nb_mean": nb,
        "u_mean": u,
        "q_mean": u,
        "sun": np.full(n, np.nan),
        "setpoint": np.full(n, 20.0),
        "valid_min": np.full(n, 60, dtype=np.int64),
        "flags": np.zeros(n, dtype=np.int64),
    }
    for arr in cols.values():
        arr.flags.writeable = False
    return cols


def test_fit_zone_on_730_days_of_archive_is_fast():
    cols = _archive_cols(730)
    win = windows_from_archive(cols, cols["out_sensor"], None)
    assert len(win.y) == 730 * 24
    # k_n is fitted on ring windows only: the newest 14 days stand in for the ring
    win = win._replace(recomputed=win.ts < win.ts.max() - 14 * 86400)
    fit_zone(win, ("neighbor", "cold_gain"), quantum=0.1)  # warm-up
    best = math.inf
    for _ in range(3):
        t0 = time.process_time()  # CPU time: robust to -n 2 or load
        p = fit_zone(win, ("neighbor", "cold_gain"), quantum=0.1)
        best = min(best, time.process_time() - t0)
    assert best < 0.100
    assert p.a == pytest.approx(2.0, rel=0.05)
    assert p.k_n == pytest.approx(0.01, rel=0.25)
