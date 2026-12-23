"""Exchange with the neighbouring rooms (``k_n·(T − T_nb)``) through the facade."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from functools import cache

import pytest

from rtm_core import ModelConfig, Sample, ZoneModel
from rtm_core.ring import FineRing, resample

START = datetime(2026, 1, 5, tzinfo=UTC)
A, B_OUT, C, DEAD_STEPS = 2.0, 0.02, 0.0, 2


def _simulate(k_neighbor: float, days: float = 14.0, seed: int = 3) -> list[Sample]:
    """A room heated twice a day, losing heat outdoors (b) and to its neighbours (k).

    The neighbours follow their own schedule (warm in the evening), the outdoor air a daily
    cycle plus slow weather fronts; sensors report on a 0.05 K quantum every 5 minutes.
    """
    rng = random.Random(seed)
    step_h = 1.0 / 60.0
    temp = 18.0
    efforts: list[float] = []
    samples: list[Sample] = []
    for minute in range(int(days * 1440)):
        ts = START + timedelta(minutes=minute)
        hour = minute / 60.0
        day_h = hour % 24.0
        outdoor = 6.0 + 4.0 * math.sin(2 * math.pi * (day_h - 9.0) / 24.0)
        outdoor += 3.0 * math.sin(2 * math.pi * hour / (24.0 * 4.3))
        neighbor = 19.0 + 2.0 * math.sin(2 * math.pi * (day_h - 14.0) / 24.0)
        neighbor += 1.0 * math.sin(2 * math.pi * hour / (24.0 * 2.7))
        heating = (6.0 <= day_h < 8.0) or (17.0 <= day_h < 19.5)
        effort = 1.0 if heating and temp < 21.5 else 0.0
        efforts.append(effort)
        u = efforts[minute - DEAD_STEPS * 5] if minute >= DEAD_STEPS * 5 else 0.0
        temp += step_h * (A * u - B_OUT * (temp - outdoor) - k_neighbor * (temp - neighbor) + C)
        if minute % 5 == 0:
            noisy = temp + rng.gauss(0.0, 0.02)
            samples.append(
                Sample(
                    ts=ts,
                    indoor_c=round(noisy / 0.05) * 0.05,
                    outdoor_c=round(outdoor, 1),
                    effort=effort,
                    neighbor_c=round(neighbor, 2),
                )
            )
    return samples


@cache
def _trained(k_neighbor: float) -> dict:
    samples = _simulate(k_neighbor)
    model = ZoneModel(ModelConfig())
    model.load_history(samples, replace=True)
    model.fit(samples[-1].ts)
    return model.to_dict()


def _model(k_neighbor: float) -> ZoneModel:
    return ZoneModel.from_dict(_trained(k_neighbor), ModelConfig())


NOW = START + timedelta(days=14)


def test_strong_coupling_is_learnt():
    model = _model(0.06)
    p = model.zone_params()
    assert p is not None and p.reliable
    assert "neighbor" in p.terms
    assert p.k_n == pytest.approx(0.06, rel=0.35)
    assert p.b_o + p.k_n == pytest.approx(B_OUT + 0.06, rel=0.35)
    params = model.parameters()
    assert params is not None and params.neighbor_weight > 0.4
    assert params.loss_rate_per_h == pytest.approx(p.b_o + p.k_n)


def test_no_coupling_keeps_the_term_out():
    p = _model(0.0).zone_params()
    assert p is not None
    assert "neighbor" not in p.terms or p.k_n < 0.005
    assert p.a == pytest.approx(A, rel=0.05) and p.b_o == pytest.approx(B_OUT, rel=0.1)
    # (this test room's steady rise a/b = 100 K is outside the plausible 3–80 K: the
    # parameters are right but not published)
    assert p.reason == "implausible"


def test_predictions_use_current_neighbor():
    model = _model(0.06)
    later = NOW + timedelta(hours=1)
    warm = model.coast(later, 20.0, 240.0, 5.0)
    # a colder neighbourhood cools the room faster
    model.add_sample(Sample(later, 20.0, 5.0, 0.0, neighbor_c=15.0))
    cold = model.coast(later, 20.0, 240.0, 5.0)
    assert warm is not None and cold is not None
    assert cold < warm
    est = model.preheat(later, 18.0, 20.0, 5.0)
    assert est.reason["k_n_per_h"] == pytest.approx(model.zone_params().k_n)
    assert est.outdoor_used_c == pytest.approx(5.0)  # the outdoor, not a blend
    assert model.hold_cost(20.0, 5.0) is not None


def test_unknown_neighbor_is_frozen_at_the_room_temperature():
    """No current neighbour value: the exchange starts at 0 (imputed as the room)."""
    model = _model(0.06)
    model.ring.neighbor = [None] * len(model.ring)
    model._pending = []
    est = model.preheat(NOW, 18.0, 20.0, 5.0)
    assert est.reachable and est.minutes is not None


def test_dead_neighbour_keeps_the_last_good_exchange():
    """Ledger 79: the sensor dies, the refit keeps ``k_n`` of the last good set."""
    model = _model(0.06)
    old = model.zone_params()
    ring = model.ring
    cut = len(ring) - 9 * 288  # no neighbour value in the last 9 of 14 days
    ring.neighbor = ring.neighbor[:cut] + [None] * (len(ring) - cut)
    model._pending = []
    model.reset_parameters()
    model._last_good = old
    model.fit(NOW + timedelta(hours=1))
    p = model.zone_params()
    assert "neighbor" not in p.terms and "neighbor" in p.dropped_inputs
    assert p.k_n == pytest.approx(old.k_n)
    assert p.reliable


def test_neighbor_ring_short_round_trip():
    """Ledger 125: ``neighbor_ring_short`` survives to_dict/from_dict."""
    model = _model(0.06)
    model._params = model._params._replace(neighbor_ring_short=True)
    again = ZoneModel.from_dict(model.to_dict(), ModelConfig())
    assert again.zone_params().neighbor_ring_short is True
    assert again.zone_params() == model.zone_params()


def test_ring_neighbor_column():
    samples = _simulate(0.0, days=1.0)
    ring = resample(samples, 5.0, 15.0, 180.0)
    assert len(ring.neighbor) == len(ring)
    assert ring.neighbor[10] is not None
    head = ring.head(20)
    assert head.neighbor == ring.neighbor[:20]
    assert isinstance(ring, FineRing)


def test_drop_outdoor_and_fill_neighbor_cover_ring_and_archive():
    samples = _simulate(0.0, days=16.0)
    model = ZoneModel(ModelConfig())
    model.load_history(samples, replace=True)
    ring = model.ring
    assert len(model.archive) > 0  # two days rolled up
    cut = ring.ts(100)
    cleared = model.drop_outdoor(cut, lambda ts: int(ts / 3600) % 2 == 0)
    assert cleared > 0
    assert all(ring.outdoor[k] is None for k in range(100) if int(ring.ts(k) / 3600) % 2 == 1)
    assert ring.outdoor[100] is not None  # rows from the cut on are untouched
    arch = model.archive.rows()
    assert all(r.out_sensor is None for r in arch if int(r.ts / 3600) % 2 == 1)
    ring.neighbor = [None] * len(ring)
    t0 = ring.ts(0)
    points = [(t0 - 1800.0, 18.0), (t0 + 1800.0, 20.0), (t0 + 3 * 3600.0, 21.0)]
    filled = model.fill_neighbor(points, ring.ts(30))
    assert filled >= 6  # the first gap (≤ 2 h) is bridged: rows 0-5
    assert ring.neighbor[0] == pytest.approx(19.0)
    assert ring.neighbor[6] is None


def test_sun_elevation():
    from rtm_core.sun import elevation_deg

    noon = datetime(2026, 6, 21, 11, 22, tzinfo=UTC).timestamp()  # solar noon at 10° E
    assert elevation_deg(noon, 45.0, 10.0) == pytest.approx(68.4, abs=1.0)
    midnight = datetime(2026, 12, 21, 23, 0, tzinfo=UTC).timestamp()
    assert elevation_deg(midnight, 45.0, 10.0) < -60.0
