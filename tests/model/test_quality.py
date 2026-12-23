"""Quality report, status, maturity and timing of the facade."""

from __future__ import annotations

import time
from datetime import timedelta

import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.evaluate import Status


# (fast_radiator: its 7-day rolling blocks hold too few heating windows to fit; it stays
# provisional without a held-out score)
@pytest.mark.parametrize("name", ["radiator", "underfloor"])
def test_rmse_beats_persistence_after_training(trained, name):
    q = trained(name, 14, True).quality()
    assert q.rmse_c is not None and q.baseline_rmse_c is not None
    assert q.rmse_c < q.baseline_rmse_c  # held-out 3-h (rolling origin)
    assert q.heating_hours > 20 and q.cooling_hours > 40
    assert 0.0 <= q.maturity <= 1.0


def test_duration_mae_on_held_out_heat_ups(trained):
    m = trained("radiator", 14)
    q = m.quality()
    assert q.duration_mae_minutes is not None and q.duration_mae_minutes < 10.0
    # the MAE is the rolling-origin one, over held-out heat-ups (v0.5's ``episodes``)
    assert m.last_fit_summary()["rolling"]["n_heatups"] >= 3


def test_heat_ups_are_logged_from_the_second_fit():
    """``episodes`` counts the episode log: heat-ups scored against the parameters of an
    *earlier* fit (spec §3.6), so a single fit on all the history logs none."""
    run = syn.generate(syn.radiator_room(), 14, windows=False)
    m = ZoneModel(ModelConfig())
    cut = run.samples[0].ts + timedelta(days=8)
    m.load_history([s for s in run.samples if s.ts <= cut], replace=True)
    m.fit(cut)
    assert m.quality().episodes == 0
    for s in run.samples:
        if s.ts > cut:
            m.add_sample(s)
    m.fit(run.samples[-1].ts)
    assert m.quality().episodes >= 3


def test_maturity_rises_with_days(trained):
    mats = [trained("radiator", d, True).quality().maturity for d in (1, 3, 14)]
    assert mats[0] < mats[1] <= mats[2]
    assert mats[0] < 0.5 and mats[2] > 0.8


def test_quality_before_fit():
    q = ZoneModel(ModelConfig()).quality()
    assert q.maturity == 0.0 and q.samples == 0 and q.rmse_c is None


def test_status_values(trained, run_of):
    m = trained("radiator", 14)
    now = run_of("radiator", 14).samples[-1].ts
    assert m.status(now) == Status.READY
    # eight days without a sample: stale (it had temperature data, none for 7 days);
    # no_temperature is for a zone that never had any (Phase 3 review M9 ruling)
    assert m.status(now + timedelta(days=8)) == Status.STALE
    # a short gap in the room sensor is no_temperature
    assert m.status(now + timedelta(hours=2)) == Status.NO_TEMPERATURE
    assert ZoneModel(ModelConfig()).status(now) in (Status.LEARNING, Status.NO_TEMPERATURE)
    assert trained("radiator", 1).status() in (Status.LEARNING, Status.PROVISIONAL)


def test_status_is_unreliable_on_implausible_parameters(trained):
    m = trained("radiator", 14)
    m._params = m._params._replace(reliable=False, reason="implausible")
    assert m.status() == Status.UNRELIABLE


def test_fit_time_30_days(run_of):
    """30 days of 5-min data (14-day ring + 16 days of archive) fit within 2 s of CPU
    time (measured 0.25 s on a 2-core dev machine; CPU time, so that a parallel run
    (``-n 2``) or another process does not make it flaky)."""
    run = run_of("radiator", 30, True)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    assert len(m.ring) <= 14 * 288 + 12 and len(m.archive) >= 15 * 24
    t0 = time.process_time()
    s = m.fit(run.samples[-1].ts)
    elapsed = time.process_time() - t0
    print(f"\n30-day fit: {elapsed:.3f} s CPU ({s['ring_rows']} ring rows)")
    assert s["status"] == "ok"
    assert elapsed < 2.0, elapsed


def test_the_p80_coverage_is_computed_once_per_fit(monkeypatch):
    """Phase 3 review M10: quality() runs every refresh; the leave-one-out p80 coverage
    (a calibration per logged heat-up) is computed once per fit."""
    import rtm_core.model as model_mod
    from rtm_core import synthetic as syn

    run = syn.generate(syn.radiator_room(), 14, windows=False)
    end = run.samples[-1].ts
    cut = end - timedelta(days=5)
    m = ZoneModel(ModelConfig())
    m.load_history([x for x in run.samples if x.ts < cut], replace=True)
    m.fit(cut)
    for x in run.samples:
        if x.ts >= cut:
            m.add_sample(x)
    m.fit(end)
    assert len(m.log) >= 2
    calls = []
    real = model_mod.Calibration.from_log
    monkeypatch.setattr(
        model_mod.Calibration,
        "from_log",
        staticmethod(lambda *a, **k: calls.append(1) or real(*a, **k)),
    )
    first = m.quality().p80_coverage
    n = len(calls)
    assert first is not None
    assert m.quality().p80_coverage == first
    assert len(calls) == n  # the second call reuses it
