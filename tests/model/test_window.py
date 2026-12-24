"""Open windows (Task 7.3, spec §3.5): the drop detector ``window_mask`` against the
model, the window sensors (``reported``), the live ``window_open`` status, and the fit
without the masked rows."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import timedelta
from functools import cache

import numpy as np
import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.base import Sample
from rtm_core.evaluate import Status
from rtm_core.features import window_mask
from rtm_core.ring import FineRing, dt_of, resample

DAYS = 28
SEEDS = tuple(range(1, 9))  # ≈ 55 openings inside the rings


def _ring(samples) -> FineRing:
    cfg = ModelConfig()
    return resample(samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)


@cache
def _windowed(seed: int, days: int = DAYS) -> syn.SyntheticRun:
    """The scenario row of spec §4.2: openings twice a week, unflagged, 1–3 K drops."""
    return syn.generate(syn.radiator_room(seed=seed, windows_per_week=2.0), days)


@cache
def _fitted(seed: int, windows: bool = True, days: int = DAYS) -> ZoneModel:
    run = (
        _windowed(seed, days)
        if windows
        else syn.generate(syn.radiator_room(seed=seed), days, False)
    )
    model = ZoneModel(ModelConfig())
    model.load_history(run.samples, replace=True)
    model.fit(run.samples[-1].ts)
    # the hourly refit masks with the published parameters (the first, provisional ones)
    model.fit(run.samples[-1].ts + timedelta(hours=1))
    return model


def _hits(ring: FineRing, mask: np.ndarray, run: syn.SyntheticRun) -> tuple[int, int]:
    """(openings with a masked row among their own rows, openings inside the ring)."""
    hit = total = 0
    minutes = run.spec.window_minutes[1]
    for ts, _drop in run.windows:
        k = int((ts.timestamp() - ring.start_ts) // ring.step_s)
        if k < 0 or k >= len(ring):
            continue
        if all(v is None for v in ring.indoor[k : k + minutes // 5 + 1]):
            continue  # inside a data gap: nothing to detect
        total += 1
        hit += bool(mask[k : k + minutes // 5 + 2].any())
    return hit, total


# -- the scenario row: >= 80 % of the openings masked, b_o within 10 % --------------------
@pytest.mark.parametrize("with_params", [True, False])
def test_unflagged_openings_are_masked(with_params):
    hit = total = 0
    for seed in SEEDS:
        run = _windowed(seed)
        ring = _ring(run.samples)
        p = _fitted(seed).zone_params() if with_params else None
        mask = window_mask(ring, p, None)
        h, t = _hits(ring, mask, run)
        hit, total = hit + h, total + t
    assert total >= 40
    assert hit >= 0.8 * total, (hit, total)


@pytest.mark.parametrize("seed", SEEDS)
def test_b_o_is_unbiased_by_unflagged_openings(seed):
    true_b = syn.radiator_room(seed=seed).b
    p = _fitted(seed).zone_params()
    assert p.reliable
    assert abs(p.b_o - true_b) / true_b <= 0.10, p.b_o


# -- no false openings ----------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(syn.ROOMS))
def test_rooms_without_openings_are_not_masked(name):
    run = syn.generate(syn.ROOMS[name](), 14, windows=False)
    ring = _ring(run.samples)
    model = ZoneModel(ModelConfig())
    model.load_history(run.samples, replace=True)
    model.fit(run.samples[-1].ts)
    mask = window_mask(ring, model.zone_params(), None)
    assert mask.sum() <= 0.002 * len(ring), int(mask.sum())


def _convector_run(days: float, seed: int = 4) -> tuple[list[Sample], list[int]]:
    """Two-node convector room: the heater warms the air (small capacity), the air the
    walls. After the heater stops the air falls fast towards the walls (≈ 0.8 K, at up to
    ≈ 6 K/h), then the room cools slowly: what a 1R1C model sees as a normal switch-off.
    Minute samples (0.1 K sensor on the air); returns the samples and the minutes at which
    the heater stopped."""
    rng = random.Random(seed)
    start = syn.DEFAULT_START
    air = wall = 18.0
    heating = False
    out_samples: list[Sample] = []
    stops: list[int] = []
    for m in range(int(days * 1440)):
        ts = start + timedelta(minutes=m)
        hour = (m % 1440) / 60.0
        sp = 21.0 if 6.5 <= hour < 8.5 or 17.0 <= hour < 22.5 else 17.0
        tout = 5.0 + 3.0 * math.sin(2 * math.pi * (hour - 9.0) / 24.0)
        was = heating
        if air < sp - 0.2:
            heating = True
        elif air > sp + 0.2:
            heating = False
        if was and not heating:
            stops.append(m)
        u = 1.0 if heating else 0.0
        meas = round((air + rng.gauss(0.0, 0.03)) / 0.1) * 0.1
        out_samples.append(Sample(ts, round(meas, 2), round(tout, 1), u, False, sp))
        # air: heater 10 K/h, exchange 8/h with the walls (1.25 K above them at full
        # heat); walls: 1.6/h with the air, 0.06/h to outdoors (a well insulated room:
        # modelled loss ≈ 1 K/h)
        dt = 1.0 / 60.0
        d_air = 10.0 * u - 8.0 * (air - wall)
        d_wall = 1.6 * (air - wall) - 0.06 * (wall - tout)
        air += d_air * dt
        wall += d_wall * dt
    return out_samples, stops


@cache
def _convector() -> tuple[ZoneModel, list[Sample], list[int]]:
    samples, stops = _convector_run(14)
    model = ZoneModel(ModelConfig(emitter_type="convector"))
    model.load_history(samples, replace=True)
    model.fit(samples[-1].ts)
    return model, samples, stops


@pytest.mark.parametrize("with_params", [True, False])
def test_a_heating_switch_off_is_not_masked(with_params):
    model, samples, stops = _convector()
    p = model.zone_params()
    assert p.reliable
    ring = _ring(samples)
    # the switch-offs really are fast: ≥ 2.4 K/h (4 × the modelled loss) for ≥ 10 min
    t = np.array([np.nan if v is None else v for v in ring.indoor])
    k0 = int(stops[-1] * 60 // ring.step_s)
    assert t[k0] - t[k0 + 2] >= 0.4
    mask = window_mask(ring, p if with_params else None, None, fast_air=True)
    assert not mask.any(), np.flatnonzero(mask)[:10]
    # the zone's own path: a convector zone passes fast_air
    assert model._fast_air


def test_an_opening_right_after_the_heat_stopped_is_still_masked():
    model, samples, stops = _convector()
    m = stops[-3] + 10  # 10 min after a switch-off: the air falls 2 K in 15 min more
    opened = [
        replace(s, indoor_c=round(s.indoor_c - min(15, max(0, i - m)) * 2.0 / 15, 2))
        if i >= m and s.indoor_c is not None
        else s
        for i, s in enumerate(samples[: m + 40])
    ]
    ring = _ring(opened)
    mask = window_mask(ring, model.zone_params(), None, fast_air=True)
    k = int(m * 60 // ring.step_s)
    assert mask[k : k + 4].any()


# -- the mask's shape ---------------------------------------------------------------------
def _flat_ring(values: list[float], effort: float = 0.0) -> FineRing:
    ring = FineRing(5, 0.0)
    n = len(values)
    ring.indoor = list(values)
    ring.outdoor = [5.0] * n
    ring.effort = [effort] * n
    ring.excluded = [False] * n
    ring.setpoint = [None] * n
    ring.neighbor = [None] * n
    ring.weather = [None] * n
    ring.window = [False] * n
    ring.cloud = [None] * n
    return ring


def test_a_drop_is_marked_until_the_trend_is_back_or_an_hour():
    # 20 °C (a sensor flickering by one 0.1 K step: no plateau for the interpolation to
    # spread the first step over), then −3 K in 15 min (12 K/h), then flat: marked from
    # the fall to its end
    vals = [20.0 + 0.1 * (k % 2) for k in range(24)] + [19.0, 18.0, 17.0] + [17.0] * 30
    mask = window_mask(_flat_ring(vals), None, None)
    assert mask[23:26].all() and not mask[:23].any()
    assert mask.sum() <= 5
    # a fall that never ends (−3 K/h for 3 h): one hour marked, then a new episode
    vals = [20.0 - 0.25 * k for k in range(40)]
    mask = window_mask(_flat_ring(vals), None, None)
    assert mask[:12].all()
    # a single fast row is noise, not an opening (≥ 2 rows, 10 min, are needed)
    vals = [20.0] * 10 + [19.7] + [19.7] * 20
    assert not window_mask(_flat_ring(vals), None, None).any()


def test_the_threshold_is_four_times_the_modelled_loss():
    from rtm_core.types import ZoneParams

    # loss b_o·(T − T_out) = 0.2 × 15 = 3 K/h: a 6 K/h fall is the room, 15 K/h is not
    p = ZoneParams(1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0, (), True, None)
    slow = [20.0] * 12 + [20.0 - 0.5 * k for k in range(1, 5)] + [18.0] * 12
    fast = [20.0] * 12 + [20.0 - 1.25 * k for k in range(1, 5)] + [15.0] * 12
    assert not window_mask(_flat_ring(slow), p, None).any()
    assert window_mask(_flat_ring(fast), p, None).any()
    # without parameters the floor alone (1.5 K/h) decides
    assert window_mask(_flat_ring(slow), None, None).any()


def test_reported_openings_are_or_ed():
    vals = [20.0] * 30
    rep = np.zeros(30, dtype=bool)
    rep[5:9] = True
    mask = window_mask(_flat_ring(vals), None, rep)
    assert mask.tolist() == rep.tolist()
    assert not window_mask(_flat_ring(vals), None, None).any()


# -- the model: masked rows out of the fit, the live status ---------------------------------
def _trained_ready() -> ZoneModel:
    run = syn.generate(syn.radiator_room(), 21, windows=False)
    model = ZoneModel(ModelConfig())
    model.load_history(run.samples, replace=True)
    model.fit(run.samples[-1].ts)
    return model


@cache
def _trained_state() -> dict:
    return _trained_ready().to_dict()


def _model() -> ZoneModel:
    return ZoneModel.from_dict(_trained_state(), ModelConfig())


def _continue(model: ZoneModel, minutes: int, fall_k_per_min: float = 0.0, **kw):
    """Minute samples after the model's last one: flat (or falling) room, no heat."""
    t0 = model._last_sample_ts
    ind = model.ring.indoor[-1] or 20.0
    for i in range(1, minutes + 1):
        ind -= fall_k_per_min
        s = Sample(dt_of(t0 + 60 * i), round(ind, 1), 5.0, 0.0, False, 17.0, **kw)
        model.add_sample(s)
    return dt_of(t0 + 60 * minutes)


def test_the_zone_reports_window_open_while_masked():
    model = _model()
    now = _continue(model, 30)
    before = model.status(now)
    assert before != Status.WINDOW_OPEN and model.window_suspected() is False
    now = _continue(model, 20, fall_k_per_min=0.12)  # 2.4 K in 20 min
    assert model.status(now) == Status.WINDOW_OPEN
    assert model.window_suspected() is True
    now = _continue(model, 90)  # closed: the room is flat again
    assert model.status(now) == before
    assert model.window_suspected() is False


def test_a_window_sensor_reports_window_open_at_once():
    model = _model()
    now = _continue(model, 30)
    now = _continue(model, 1, window_open=True)
    assert model.status(now) == Status.WINDOW_OPEN
    now = _continue(model, 30, window_open=True)
    assert any(model.ring.window[-6:])  # the reported flag reaches the ring (and archive)
    now = _continue(model, 10, window_open=False)
    assert model.status(now) != Status.WINDOW_OPEN


def test_a_closed_sensor_does_not_hide_an_unflagged_opening():
    """The live state ORs the sensor with the detector (another window, or a contact that
    missed the opening): the fit masks those rows, so the zone reports them too."""
    model = _model()
    now = _continue(model, 30, window_open=False)
    before = model.status(now)
    assert before != Status.WINDOW_OPEN
    now = _continue(model, 20, fall_k_per_min=0.12, window_open=False)  # 2.4 K in 20 min
    assert model.status(now) == Status.WINDOW_OPEN
    assert model.window_suspected() is True
    now = _continue(model, 90, window_open=False)
    assert model.status(now) == before


def test_an_opening_the_sensor_reported_is_not_held_after_it_closed():
    """The fall while the sensor said open is the sensor's opening: once it reports
    closed, the detector does not keep the status open for that fall."""
    model = _model()
    now = _continue(model, 30, window_open=False)
    before = model.status(now)
    now = _continue(model, 20, fall_k_per_min=0.12, window_open=True)
    assert model.status(now) == Status.WINDOW_OPEN
    now = _continue(model, 5, window_open=False)
    assert model.status(now) == before


def test_refits_on_the_same_data_converge():
    """A refit masks with the parameters the previous fit published, so a refit on the
    same rows is not strictly idempotent; it settles within a few refits."""
    run = _windowed(3)
    model = ZoneModel(ModelConfig())
    model.load_history(run.samples, replace=True)
    rows, b_o = [], []
    orig = model._flag_windows

    def spy(ring):
        prep = orig(ring)
        rows.append(int(sum(ring.window)))
        return prep

    model._flag_windows = spy
    t = run.samples[-1].ts
    for k in range(5):
        model.fit(t + timedelta(minutes=k))  # no new sample: the same rows every time
        b_o.append(model.zone_params().b_o)
    assert rows[2] == rows[3] == rows[4], rows
    assert b_o[3] == pytest.approx(b_o[2], rel=1e-3) and b_o[4] == pytest.approx(b_o[3], rel=1e-3)
    assert b_o[4] == pytest.approx(b_o[1], rel=0.01), b_o


def test_masked_rows_reach_the_fit_snapshot_only():
    from rtm_core.types import F_WINDOW

    run = _windowed(1)
    model = ZoneModel(ModelConfig())
    for s in run.samples:
        model.add_sample(s)
    seen = []
    orig = model._flag_windows

    def spy(ring):
        prep = orig(ring)
        seen.append(sum(ring.window))
        return prep

    model._flag_windows = spy
    model.fit(run.samples[-1].ts)
    model.fit(run.samples[-1].ts + timedelta(hours=1))
    # the first fit masks with provisional parameters, the refit with the published ones
    assert seen[0] > 0 and seen[1] > 0
    assert not any(model.ring.window)
    flags = np.asarray(model.archive.columns()["flags"], dtype=int)
    assert not (flags & F_WINDOW).any()


def test_pending_window_flag_survives_a_restart_and_old_rows_load():
    model = _model()
    _continue(model, 3, window_open=True)
    data = model.to_dict()
    assert all(len(r) == 10 for r in data["pending"])
    again = ZoneModel.from_dict(data, ModelConfig())
    assert all(s.window_open for _t, s in again._pending[-3:])
    for row in data["pending"]:
        del row[9:]
    old = ZoneModel.from_dict(data, ModelConfig())
    assert all(s.window_open is None for _t, s in old._pending)
