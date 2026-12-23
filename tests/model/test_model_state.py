"""ZoneModel state edges carried to Task 4.2 (ledger): stale without ring data (N1),
vectorised outdoor curves (N2), parameters and seasonal profile published together."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.base import ForecastPoint, Sample
from rtm_core.evaluate import Status
from rtm_core.ring import dt_of

T0 = datetime(2026, 1, 5, tzinfo=UTC)


def _samples(start: datetime, hours: float, indoor: float | None) -> list[Sample]:
    n = int(hours * 12)
    return [
        Sample(start + timedelta(minutes=5 * k), indoor, 5.0, 0.0, False, 20.0) for k in range(n)
    ]


def test_stale_once_the_ring_holds_no_indoor_values():
    """N1: a zone that had room temperatures, then none for longer than the ring (the
    ring restarts with no indoor value), is ``stale``, not ``no_temperature``: the age
    is taken from the last indoor sample when the ring has no usable row."""
    m = ZoneModel(ModelConfig())
    for s in _samples(T0, 24, 20.0):
        m.add_sample(s)
    later = T0 + timedelta(days=20)  # HA down for 19 days, the room sensor dead since
    for s in _samples(later, 24, None):
        m.add_sample(s)
    assert len(m.ring) and all(v is None for v in m.ring.indoor)  # restarted, no indoor
    now = later + timedelta(days=1)
    assert m.status(now) is Status.STALE
    # a zone that never had a room temperature stays no_temperature
    fresh = ZoneModel(ModelConfig())
    for s in _samples(T0, 24, None):
        fresh.add_sample(s)
    assert fresh.status(T0 + timedelta(days=1)) is Status.NO_TEMPERATURE


def test_the_outdoor_curves_take_arrays():
    """N2: the forecast curve and the seasonal profile return arrays for an array of
    minutes, so ``simulate.series`` makes one vectorised call."""
    m = ZoneModel(ModelConfig())
    now = T0
    fc = [ForecastPoint(now + timedelta(hours=h), 5.0 + h) for h in range(1, 6)]
    fn, source = m._outdoor_fn(now, 4.0, fc)
    assert source == "forecast"
    minutes = np.arange(0.0, 300.0, 60.0)
    out = fn(minutes)
    assert isinstance(out, np.ndarray) and out.shape == minutes.shape
    assert np.allclose(out, [4.0, 6.0, 7.0, 8.0, 9.0])
    assert float(fn(0.0)) == 4.0
    m._published = (None, (3.0, 2.0, {}))  # a zone on the seasonal profile
    fn, source = m._outdoor_fn(now, None, ())
    assert source == "seasonal_constant"
    out = fn(minutes)
    assert isinstance(out, np.ndarray) and out.shape == minutes.shape
    assert np.allclose(out, [float(fn(float(x))) for x in minutes])


def test_a_fit_publishes_parameters_and_season_in_one_assignment():
    """Ledger (Task 3.4 round-2 minor): the parameters and the seasonal profile they
    were fitted with are one tuple, replaced by a single assignment, so no reader ever
    pairs new parameters with the old profile (or the reverse)."""
    run = syn.generate(syn.no_outdoor_room(), 12, windows=False)
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples)
    writes: list[str] = []
    cls = type(m)

    class Spy(cls):
        def __setattr__(self, name, value):
            writes.append(name)
            super().__setattr__(name, value)

    m.__class__ = Spy
    m.fit(run.samples[-1].ts)
    m.__class__ = cls
    assert writes.count("_published") == 1
    for name in ("_params", "_seasonal_c", "_seasonal_amp", "_seasonal_days"):
        assert name not in writes
    params, season, house = m._published  # the companion node joins them (Task 6.2 M5)
    assert house == (m.house, m._house_scores)
    assert params is m.zone_params()
    assert season[0] == m.seasonal_outdoor_c and season[0] is not None
    assert season[1] == m.seasonal_outdoor_amp
    # the published pair survives the store round trip
    again = ZoneModel.from_dict(m.to_dict(), ModelConfig())
    assert again._published[1][0] == season[0]
    # (the stored selection scores are rounded)
    assert again.zone_params()._replace(selection=()) == params._replace(selection=())
    now = dt_of(m.ring.end_ts)
    assert again.preheat(now, 17.0, 21.0, None) == m.preheat(now, 17.0, 21.0, None)
