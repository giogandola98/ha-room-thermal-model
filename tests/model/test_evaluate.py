from __future__ import annotations

import pytest
from ring_helpers import ring_from

from rtm_core.evaluate import heatup_targets, open_loop_errors, summarize
from rtm_core.grid import Grid
from rtm_core.synthetic import generate, radiator_room


def test_summarize_counts_late_heatups():
    s = summarize([100.0, 200.0, None, 50.0], [140.0, 190.0, 120.0, 50.0])
    assert s["n"] == 3
    assert s["bias"] == pytest.approx((-40 + 10 + 0) / 3)
    assert s["mae"] == pytest.approx(50 / 3)
    assert s["late30_share"] == pytest.approx(1 / 3)


def test_summarize_empty():
    s = summarize([None], [10.0])
    assert s["n"] == 0


def test_heatup_targets_on_synthetic_room():
    run = generate(radiator_room(seed=1), days=14)
    ups = heatup_targets(ring_from(run))
    assert len(ups) >= 10
    assert all(u.actual_min > 0 and u.target_c > u.t0_c + 0.5 for u in ups)


def test_open_loop_errors_persistence_and_perfect_predictor():
    ring = ring_from(generate(radiator_room(seed=1), days=14))
    perfect = open_loop_errors(lambda k, n: ring.indoor[k + n], ring)
    assert perfect[("coast", 3)]["n"] > 0
    assert perfect[("heat", 3)]["n"] > 0
    assert perfect[("coast", 3)]["mae"] == pytest.approx(0.0)
    assert ("coast_persist", 3) in perfect and ("heat_persist", 24) in perfect
    assert perfect[("coast_persist", 3)]["mae"] > 0


def test_frozen_baseline_is_importable_and_distinct():
    import baseline_v05

    import rtm_core

    assert baseline_v05.__file__ != rtm_core.__file__
    assert hasattr(baseline_v05, "RCThermalModel")


def test_open_loop_rejects_fractional_horizons():
    ring = ring_from(generate(radiator_room(seed=1), days=3))
    with pytest.raises(ValueError, match="horizon"):
        open_loop_errors(lambda k, n: None, ring, horizons_h=(1.5,))
    with pytest.raises(ValueError, match="horizon"):
        open_loop_errors(lambda k, n: None, ring, horizons_h=(True,))
    assert ("coast", 2) in open_loop_errors(lambda k, n: None, ring, horizons_h=(2.0,))


def _ring(
    n: int, on: list[tuple[int, int]], slope: float, setpoint: float = 22.0, start: float = 18.0
) -> Grid:
    """5-min ring: indoor rises ``slope`` K/row from row 0 of the first run; ``on`` = row spans."""
    first = on[0][0]
    effort: list[float | None] = [0.0] * n
    for a, b in on:
        for k in range(a, b + 1):
            effort[k] = 1.0
    indoor: list[float | None] = [start + slope * max(0, k - first) for k in range(n)]
    return Grid(
        step_minutes=5.0,
        start_ts=0.0,
        indoor=indoor,
        outdoor=[5.0] * n,
        effort=effort,
        excluded=[False] * n,
        setpoint=[setpoint] * n,
    )


def test_heatup_targets_interpolated_minutes():
    # 20 idle rows, heating rows 20..29, +0.25 K/row; setpoint 20 -> target 19.7
    ups = heatup_targets(_ring(46, [(20, 29)], 0.25, setpoint=20.0))
    assert len(ups) == 1
    u = ups[0]
    assert (u.k0, u.t0_c) == (20, 18.0)
    assert u.target_c == pytest.approx(19.7)
    # crossing between row 6 (19.5) and 7 (19.75): (6 + 0.8) rows * 5 min
    assert u.actual_min == pytest.approx(34.0)


def test_heatup_targets_merges_pauses_up_to_three_rows():
    # pause of 3 rows (25..27): one run 20..34; window to 34 + 6 rows -> top 23 -> target 21.7
    ups = heatup_targets(_ring(50, [(20, 24), (28, 34)], 0.25))
    assert len(ups) == 1
    assert ups[0].target_c == pytest.approx(21.7)
    assert ups[0].actual_min == pytest.approx(74.0)


def test_heatup_targets_splits_on_four_row_pause():
    # pause of 4 rows (25..28): the first run ends at 24 -> top 20.5 -> target 20.2; the
    # second run has only 4 idle rows before it and is not a heat-up
    ups = heatup_targets(_ring(50, [(20, 24), (29, 34)], 0.25))
    assert len(ups) == 1
    assert ups[0].target_c == pytest.approx(20.2)
    assert ups[0].actual_min == pytest.approx(44.0)


def test_heatup_targets_needs_twelve_idle_rows():
    assert heatup_targets(_ring(40, [(11, 20)], 0.25)) == []
    assert len(heatup_targets(_ring(40, [(12, 21)], 0.25))) == 1


def test_heatup_targets_skips_rise_below_point_eight_kelvin():
    # 0.04 K/row over 10 + 6 rows = 0.6 K
    assert heatup_targets(_ring(46, [(20, 29)], 0.04)) == []


@pytest.mark.parametrize("protocol", ["rolling", "block"])
def test_evaluate_model_protocols(protocol):
    from baseline_v05 import ModelConfig, RCThermalModel

    from rtm_core.evaluate import evaluate_model

    run = generate(radiator_room(seed=1), days=24)
    res = evaluate_model(lambda: RCThermalModel(ModelConfig()), run, protocol)
    assert res["protocol"] == protocol and res["n"] > 0 and res["mae"] < 60
    with pytest.raises(ValueError):
        evaluate_model(lambda: RCThermalModel(ModelConfig()), run, "other")  # type: ignore[arg-type]


def test_heatup_targets_skips_runs_with_excluded_rows():
    ring = _ring(46, [(20, 29)], 0.25, setpoint=20.0)
    assert len(heatup_targets(ring)) == 1
    ring.excluded[22] = True
    assert heatup_targets(ring) == []


class _SpyModel:
    """Delegates to the v0.5 model and records what it was trained on / asked about."""

    log: list[tuple[list[float], list[float]]] = []

    def __init__(self):
        from baseline_v05 import ModelConfig, RCThermalModel

        self._m = RCThermalModel(ModelConfig())
        self.train: list[float] = []
        self.asked: list[float] = []
        _SpyModel.log.append((self.train, self.asked))

    def load_history(self, samples, replace=False):
        samples = list(samples)
        self.train += [s.ts.timestamp() for s in samples]
        self._m.load_history(samples, replace=replace)

    def fit(self, now):
        return self._m.fit(now)

    def preheat(self, now, *args, **kw):
        self.asked.append(now.timestamp())
        return self._m.preheat(now, *args, **kw)


def test_block_protocol_never_trains_inside_the_predicted_block():
    from rtm_core.evaluate import BLOCK_DAYS, evaluate_model

    run = generate(radiator_room(seed=1), days=24)
    t0 = ring_from(run).start_ts
    length = BLOCK_DAYS * 86400.0
    _SpyModel.log = []
    res = evaluate_model(_SpyModel, run, "block")
    assert res["n"] > 0 and len(_SpyModel.log) >= 3
    for train, asked in _SpyModel.log:
        assert asked
        for t in asked:
            lo = t0 + ((t - t0) // length) * length
            assert not any(lo <= x < lo + length for x in train)
        # data on both sides of the held-out block (except at the run's edges)
        assert train
    assert any(
        min(train) < min(asked) and max(train) > max(asked) for train, asked in _SpyModel.log
    )


def test_evaluate_reexports_no_private_name():
    """M12 (Task 3.4 fix round 1): the module's namespace holds no private name of
    another module, and the facade imports no private name from it."""
    import inspect

    import rtm_core.evaluate as ev
    import rtm_core.model as model_mod

    foreign = [
        name
        for name, obj in vars(ev).items()
        if name.startswith("_")
        and not name.startswith("__")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
        and obj.__module__ != ev.__name__
    ]
    assert foreign == []
    private = [
        name
        for name, obj in vars(model_mod).items()
        if name.startswith("_")
        and not name.startswith("__")
        and inspect.isfunction(obj)
        and obj.__module__ == ev.__name__
    ]
    assert private == []


class _FedSpy(_SpyModel):
    """Also records the samples fed after the fit (``add_sample``)."""

    def __init__(self):
        super().__init__()
        self.fed: list[float] = []
        self.fed_at_ask: list[float] = []

    def add_sample(self, sample):
        self.fed.append(sample.ts.timestamp())
        self._m.add_sample(sample)

    def preheat(self, now, *args, **kw):
        self.fed_at_ask.append(max(self.fed, default=-1.0))
        return super().preheat(now, *args, **kw)


def test_live_rolling_feeds_the_samples_up_to_each_heat_up_start():
    """``live=True``: the model fitted at the fold start is given the fold's samples up to
    each heat-up start before it predicts it (the emitter state and the current readings
    of a live zone), never a sample after the start."""
    from rtm_core.evaluate import evaluate_model

    run = generate(radiator_room(seed=1), days=16)
    _SpyModel.log = []
    spies: list[_FedSpy] = []

    def factory():
        spies.append(_FedSpy())
        return spies[-1]

    res = evaluate_model(factory, run, "rolling", live=True)
    assert res["n"] > 0
    for spy in spies:
        assert spy.asked
        fit_end = max(spy.train)
        assert all(t > fit_end for t in spy.fed)
        for asked, last in zip(spy.asked, spy.fed_at_ask, strict=True):
            assert fit_end < last <= asked  # fed up to the start, not beyond
    with pytest.raises(ValueError):
        evaluate_model(factory, run, "block", live=True)


def test_quantile_coverage_is_the_share_of_heat_ups_done_within_the_quantile():
    """``quantile=0.8``: each heat-up is also predicted at that quantile and ``coverage``
    is the share of heat-ups (with a prediction) finished within it; without the
    argument the result keeps its keys (the stored v0.5 baselines compare them)."""
    from rtm_core.evaluate import evaluate_model
    from rtm_core.model import ZoneModel

    run = generate(radiator_room(seed=1), days=16)
    plain = evaluate_model(ZoneModel, run, "rolling")
    assert "coverage" not in plain
    res = evaluate_model(ZoneModel, run, "rolling", quantile=0.8)
    assert {k: v for k, v in res.items() if k not in ("coverage", "n_coverage")} == plain
    assert 0 < res["n_coverage"] <= res["n"]
    assert 0.0 <= res["coverage"] <= 1.0
    lo = evaluate_model(ZoneModel, run, "rolling", quantile=0.05)
    hi = evaluate_model(ZoneModel, run, "rolling", quantile=0.99)
    assert lo["coverage"] <= res["coverage"] <= hi["coverage"]
