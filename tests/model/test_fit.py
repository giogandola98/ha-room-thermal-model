"""The fit pipeline of the facade (``ZoneModel.fit``): roll-up → archive → lag search on
the ring → term selection → step limit → plausibility → rolling origin → calibration."""

from __future__ import annotations

import time
from datetime import timedelta

import numpy as np
import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.archive import HourlyArchive
from rtm_core.estimate import limit_step
from rtm_core.model import STATE_VERSION
from rtm_core.ring import dt_of
from rtm_core.types import ZoneParams


@pytest.mark.parametrize("name", ["radiator", "fast_radiator"])
def test_parameter_recovery_clean(trained, name):
    spec = syn.ROOMS[name]()
    p = trained(name, 14).zone_params()
    assert p is not None and p.reliable
    assert p.a == pytest.approx(spec.a, rel=0.05)
    assert p.b_o == pytest.approx(spec.b, rel=0.05)
    assert p.c == pytest.approx(spec.c, abs=0.05)
    assert p.d_min == spec.dead_time_minutes and p.tau_h_min == 0.0


def test_parameter_recovery_with_unflagged_windows(trained):
    spec = syn.radiator_room()
    p = trained("radiator", 14, True).zone_params()
    assert p is not None and p.reliable
    assert p.a == pytest.approx(spec.a, rel=0.05)
    assert p.b_o == pytest.approx(spec.b, rel=0.05)


def test_fit_summary_is_reported(trained):
    m = trained("radiator", 14)
    s = m.last_fit_summary()
    assert s["status"] == "ok" and s["model"] == "ib"
    for key in (
        "lag",
        "terms",
        "params",
        "rolling",
        "calibration",
        "maturity",
        "model_status",
        "fit_seconds",
        "archive_rows",
        "neighbor_ring_short",
    ):
        assert key in s, key
    # ledger: the measured dead time (SmartPI cross-check) reaches the diagnostics; the
    # radiator's true dead time is 20 min, the per-cycle first +0.1 K comes a bit earlier
    assert 5.0 <= s["measured_dead_time_min"] <= 30.0
    assert s["lag"]["d_min"] == m.zone_params().d_min
    # the rolling-origin callbacks ran: blocks fitted and scored
    assert s["rolling"]["blocks"] >= 1
    assert s["rolling"]["n_3h"] > 0 and s["rolling"]["rmse_3h"] is not None
    assert s["rolling"]["rmse_3h"] < s["rolling"]["persistence_rmse_3h"]


def test_insufficient_data(run_of):
    run = run_of("radiator", 14)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples[:24], replace=True)  # two hours
    s = m.fit(run.samples[23].ts)
    assert s["status"] == "insufficient_data"
    assert m.parameters() is None and m.zone_params() is None


def test_fit_due_cadence(run_of):
    run = run_of("radiator", 14)
    m = ZoneModel(ModelConfig())
    assert not m.fit_due(run.samples[-1].ts)  # nothing yet
    m.load_history(run.samples, replace=True)
    now = run.samples[-1].ts
    assert m.fit_due(now)
    m.fit(now)
    assert not m.fit_due(now + timedelta(minutes=30))
    assert not m.fit_due(now + timedelta(hours=2))  # no new data since the fit
    last = run.samples[-1]
    for i in range(1, 13):
        m.add_sample(last.__class__(last.ts + timedelta(minutes=5 * i), *_rest(last)))
    assert m.fit_due(now + timedelta(hours=2))


def _rest(sample):
    return (sample.indoor_c, sample.outdoor_c, sample.effort)


def test_refits_accumulate_history_and_limit_the_step(run_of):
    run = run_of("radiator", 14)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    first = m.zone_params()
    m.fit(run.samples[-1].ts + timedelta(hours=1))
    assert len(m._history) == 2
    assert m.zone_params().a == pytest.approx(first.a, rel=0.01)


def test_limit_step_bounds_a_ready_model():
    old = ZoneParams(2.0, 0.1, 0.0, 0.1, 0.0, 0.0, 0.0, 10, (), True, None)
    new = old._replace(a=4.0, b_o=0.05)
    out = limit_step(new, old, 1.0, 0.0)
    assert out.a == pytest.approx(2.4) and out.b_o == pytest.approx(0.08)


def test_production_shaped_fit_is_fast(run_of):
    """Ledger 117: a 14-day ring plus a 730-day archive fits within 3 s."""
    run = run_of("radiator", 14)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    rows = m.archive.rows()
    assert not rows  # 14 days fit in the ring: build the 730 days from its roll-up
    from rtm_core.rollup import rollup

    ring = m.ring
    u = np.array([np.nan if e is None else e for e in ring.effort])
    hours = rollup(ring, u, None, ring.end_ts, u, (0.0, 20.0))
    span = len(hours) * 3600
    archive = HourlyArchive()
    for i in range(1, 730 * 86400 // span + 1):
        archive.extend(r._replace(ts=r.ts - i * span) for r in hours)
    archive.trim(730)
    assert len(archive) > 17000
    m.archive = archive
    t0 = time.process_time()  # CPU time: robust to a parallel run (-n 2) or load
    s = m.fit(run.samples[-1].ts + timedelta(hours=1))
    elapsed = time.process_time() - t0
    assert s["status"] == "ok" and s["archive_rows"] > 17000
    print(f"\nproduction-shaped fit: {elapsed:.2f} s CPU")  # measured 0.9 s
    assert elapsed < 3.0, elapsed


def test_state_version_and_model_name(trained):
    d = trained("radiator", 14).to_dict()
    assert d["version"] == STATE_VERSION == 5 and d["model"] == "ib"


def test_fit_time_is_reported(trained):
    s = trained("radiator", 14).last_fit_summary()
    assert 0.0 < s["fit_seconds"] < 3.0


def test_reset_parameters_keeps_the_data(trained):
    m = trained("radiator", 14)
    rows = len(m.ring)
    m.reset_parameters()
    assert m.parameters() is None and len(m.ring) == rows
    assert m.fit_due(dt_of(m.ring.end_ts))


def test_suspected_windows_are_flagged_only_in_the_fit_snapshot():
    """M8 (Task 3.4 fix round 1): the drop detector is a heuristic of the fit; its marks
    never reach the live ring, the store or the archive (only sensor flags do)."""
    from rtm_core.types import F_WINDOW

    run = syn.generate(syn.radiator_room(), 20)  # unflagged openings; > RING_DAYS: archive
    m = ZoneModel(ModelConfig())
    for s in run.samples:
        m.add_sample(s)
    m.fit(run.samples[-1].ts)
    assert m.last_fit_summary()["status"] == "ok"
    assert not any(m.ring.window)
    assert not any(ZoneModel.from_dict(m.to_dict(), ModelConfig()).ring.window)
    flags = np.asarray(m.archive.columns()["flags"], dtype=int)
    assert len(flags) > 0 and not (flags & F_WINDOW).any()


@pytest.mark.parametrize("ready", [True, False])
def test_a_ready_zone_moves_its_parameters_at_most_twenty_percent_a_day(ready):
    """M10 (Task 3.4 fix round 1): the facade applies ``limit_step`` once the zone was
    ready (``_was_ready``), and only then. The published ``a`` is 2 % off and 72 min old:
    a ready zone may move it by 0.2 × 0.05 day = 1 %, a zone still learning jumps to the
    refit."""
    run = syn.generate(syn.radiator_room(), 14, windows=False)
    now = run.samples[-1].ts
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    m.fit(now)
    assert m._was_ready
    free_a = m.zone_params().a
    m._params = m._params._replace(a=free_a * 0.98)
    m._params_fit_ts = now.timestamp() - 0.05 * 86400.0
    m._was_ready = ready
    m.fit(now)
    assert m.last_fit_summary()["better_by"] < 0.10  # not a free step
    if ready:
        assert m.zone_params().a == pytest.approx(free_a * 0.98 * 1.01, rel=1e-6)
    else:
        # (not to 1e-9: the open-window mask of a refit reads the published parameters,
        # here the edited ones, Task 7.3)
        assert m.zone_params().a == pytest.approx(free_a, rel=2e-3)


def test_window_openings_in_the_archive_are_flagged_for_the_fit_only():
    """M8 follow-up: archive hours keep the sensor flags only, so the fit marks the hours
    with a suspected opening in its own copy of the archive columns
    (:func:`rtm_core.features.archive_window_mask`). Without them ``slow_radiator_room``
    seed 3 lost 10 % of heat-up MAE (2.93 → 3.21 min)."""
    from rtm_core.features import archive_window_mask

    # 16 days of archive. On radiator_room the openings fall inside the evening
    # heat-ups and leave no hourly signature (nor a fit effect: its MAE did not move)
    run = syn.generate(syn.slow_radiator_room(seed=3), 30)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    cols = m.archive.columns()
    ts = np.asarray(cols["ts"], dtype=float)
    mask = archive_window_mask(cols)
    assert len(mask) == len(ts)
    hours = {int(t) for t in ts}
    opened = [
        int(w.timestamp()) // 3600 * 3600
        for w, drop in run.windows
        if drop >= 1.0 and int(w.timestamp()) // 3600 * 3600 in hours
    ]
    assert len(opened) >= 4
    hit = {int(t) for t, k in zip(ts, mask, strict=True) if k}
    assert sum(h in hit or h + 3600 in hit for h in opened) >= 0.75 * len(opened)
    assert len(hit) <= 0.06 * len(ts)  # an opening marks its hour and the next two


@pytest.mark.parametrize("name", sorted(syn.ROOMS))
def test_the_archive_window_mask_spares_a_room_without_openings(name):
    """Fix round 2: on a year of hours without any opening (``seasonal_archive``), the
    detector marks under 0.5 % of the heating hours."""
    from rtm_core.features import archive_window_mask

    cols = syn.seasonal_archive(syn.ROOMS[name](), 365)
    mask = archive_window_mask(cols)
    heating = np.asarray(cols["u_mean"], dtype=float) > 0.3
    assert heating.sum() > 0
    assert (mask & heating).sum() < 0.005 * heating.sum(), (mask & heating).sum()


def test_the_archive_window_hold_follows_the_clock_not_the_array():
    from rtm_core.features import ARCHIVE_DROP_MIN_HOURS, archive_window_mask

    n = ARCHIVE_DROP_MIN_HOURS + 10
    ts = np.arange(n, dtype=float) * 3600.0
    ts[21:] += 10 * 3600.0  # a 10-h gap after hour 20
    t = np.full(n, 20.0)
    cols = {"ts": ts, "t_start": t.copy(), "t_end": t.copy(), "t_mean": t.copy()}
    cols["t_end"][20] = 17.0  # a 3 K fall in hour 20
    mask = archive_window_mask(cols)
    assert mask[20]
    assert not mask[21] and not mask[22]  # 11 and 12 h later: outside the 2-h hold
