"""Stage 1 of the two-stage fit (k_n from the ring windows): the ring gate and its mask.

Task 3.1 ruling (Task 3.4): the ring gate (:func:`ring_supports_neighbor`) must count the
same windows stage 1 fits, CV folds included; archive rows rolled up with the candidate
lag (stored ``q_mean``, not recomputed) may join stage 1.
"""

from __future__ import annotations

import numpy as np

from rtm_core.emitter import OpenLoopData
from rtm_core.estimate import fit_zone, open_loop_cv, ring_supports_neighbor
from rtm_core.features import Windows, windows_from_archive

DAY_S = 86400.0


def _windows(n_ring: int, n_arch: int, *, sun_nan: int = 0, seed: int = 0) -> Windows:
    """Hourly windows from an exact balance (a 2, b_o 0.03, k_n 0.01, c 0.1, s 0.5),
    ring windows after the archive ones; ``sun_nan`` ring windows lack the sun index."""
    rng = np.random.default_rng(seed)
    n = n_ring + n_arch
    iq = rng.uniform(0.0, 1.0, n)
    iout = rng.uniform(10.0, 20.0, n)
    inb = rng.uniform(-1.0, 3.0, n)
    isun = rng.uniform(0.0, 1.0, n)
    y = 2.0 * iq - 0.03 * iout - 0.01 * inb + 0.1 + 0.5 * isun + rng.normal(0, 0.01, n)
    isun[n_arch : n_arch + sun_nan] = np.nan
    return Windows(
        y=y,
        Iq=iq,
        Iout=iout,
        Inb=inb,
        Isun=isun,
        Iq_cold=np.zeros(n),
        hours=np.ones(n),
        w=np.ones(n),
        ts=np.arange(n) * 3600.0,
        throttled=None,
        recomputed=np.r_[np.ones(n_arch, bool), np.zeros(n_ring, bool)],
    )


def test_the_ring_gate_counts_the_windows_stage_one_fits():
    # 60 ring windows, 20 without a sun index: a fit with solar has 40 ring windows for
    # k_n (< 48), so the gate must fail for it although the neighbour alone passes
    win = _windows(60, 200, sun_nan=20)
    assert ring_supports_neighbor(win, quantum=0.0)
    assert not ring_supports_neighbor(win, quantum=0.0, terms=("neighbor", "solar"))
    assert fit_zone(win, ("neighbor", "solar"), quantum=0.0).reason == "too_few_windows"
    assert fit_zone(win, ("neighbor",), quantum=0.0).reason in (None, "implausible")


def _ol_data(n_rows: int, starts: list[int]) -> tuple[OpenLoopData, np.ndarray]:
    st = np.asarray(starts, dtype=np.int64)
    data = OpenLoopData(
        t=np.full(n_rows, 20.0),
        out=np.full(n_rows, 5.0),
        nb=np.full(n_rows, 19.0),
        sun=None,
        starts=st,
        start_ts=st * 300.0,
        h_rows=36,
        step_min=5.0,
    )
    return data, np.full(n_rows, 0.5)


def test_a_cv_fold_whose_training_ring_cannot_fit_k_n_is_skipped():
    # 70 ring windows over two 3-day blocks (35 each) + archive: holding one block out
    # leaves 35 ring windows (< 48) for stage 1, so neither fold may be scored with k_n
    n_ring, n_arch = 70, 200
    win = _windows(n_ring, n_arch)
    ts = np.r_[
        np.linspace(0.0, 5.9 * DAY_S, n_arch),
        np.r_[np.linspace(0.1 * DAY_S, 2.9 * DAY_S, 35), np.linspace(3.1 * DAY_S, 5.9 * DAY_S, 35)],
    ]
    win = win._replace(ts=ts)
    data, q = _ol_data(int(6 * DAY_S / 300), [100, 1000])
    assert open_loop_cv(win, ("neighbor",), quantum=0.0, data=data, q=q) == np.inf
    # without the neighbour term both folds are scored
    assert np.isfinite(open_loop_cv(win, (), quantum=0.0, data=data, q=q))


def _hour_cols(n: int, lag: tuple[float, float] | None) -> dict[str, np.ndarray]:
    h = np.arange(n)
    u = ((h % 24 >= 6) & (h % 24 < 9)).astype(float)
    tau = np.full(n, np.nan if lag is None else lag[0])
    d = np.full(n, np.nan if lag is None else lag[1])
    tau[: n // 2] = np.nan  # older half: rolled up before the lag was known
    d[: n // 2] = np.nan
    return {
        "ts": h * 3600,
        "t_start": np.full(n, 20.0),
        "t_end": np.full(n, 20.1),
        "t_mean": np.full(n, 20.05),
        "out_sensor": np.full(n, 5.0),
        "out_weather": np.full(n, 5.0),
        "nb_mean": np.full(n, 19.0),
        "u_mean": u,
        "q_mean": u,
        "q_tau_min": tau,
        "q_d_min": d,
        "sun": np.full(n, np.nan),
        "setpoint": np.full(n, 20.0),
        "valid_min": np.full(n, 60, dtype=np.int64),
        "flags": np.zeros(n, dtype=np.int64),
    }


def test_archive_rows_with_the_candidate_lag_join_stage_one():
    cols = _hour_cols(96, (15.0, 10.0))
    win = windows_from_archive(cols, tau_h_min=15.0, d_min=10)
    assert win.recomputed is not None
    # rows rolled up with (15, 10): exact q, not recomputed -> fitted like ring windows
    assert not win.recomputed[win.ts >= 48 * 3600].any()
    assert win.recomputed[win.ts < 48 * 3600].all()
    # another candidate lag recomputes every row: all archive
    assert windows_from_archive(cols, tau_h_min=0.0, d_min=20).recomputed.all()
    # every row rolled up with the lag: none is an archive (recomputed) hour
    full = {**cols, "q_tau_min": np.full(96, 15.0), "q_d_min": np.full(96, 10.0)}
    assert not windows_from_archive(full, tau_h_min=15.0, d_min=10).recomputed.any()
    # stored q without a lag asked for (lag unknown): archive
    assert windows_from_archive(cols).recomputed.all()


def test_the_window_flag_names_what_it_marks():
    """Phase 3 review M3: the flag marks archive hours whose q was recomputed (the ones
    k_n is not fitted on), not every archive hour."""
    from rtm_core.features import Windows

    assert "recomputed" in Windows._fields and "archive" not in Windows._fields
