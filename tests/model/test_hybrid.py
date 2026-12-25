"""Coasting forecasts from two branches (rtm_core.hybrid): the zone model and the 0.5 fit,
chosen per zone and horizon from the data."""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.hybrid import (
    LEGACY,
    MIN_ORIGINS,
    MODEL,
    LegacyCooling,
    branch_at,
    choose,
    coast_scores,
    legacy_coast,
)
from rtm_core.ring import FineRing


def test_legacy_coast_relaxes_towards_the_environment():
    lc = LegacyCooling(b=0.1, c=0.2, w=0.5, use_outdoor=True)
    # environment 0.5·5 + 0.5·19 = 12, equilibrium 12 + 0.2/0.1 = 14
    got = legacy_coast(lc, 20.0, 600.0, 5.0, 19.0)
    assert got == pytest.approx(14.0 + 6.0 * math.exp(-1.0))
    assert legacy_coast(lc, 20.0, 0.0, 5.0, 19.0) == pytest.approx(20.0)
    # a neighbour weight needs the neighbours, an outdoor branch the outdoor
    assert legacy_coast(lc, 20.0, 600.0, 5.0, None) is None
    assert legacy_coast(lc, 20.0, 600.0, None, 19.0) is None
    alone = lc._replace(w=0.0)
    assert legacy_coast(alone, 20.0, 600.0, 5.0, None) == pytest.approx(7.0 + 13.0 * math.exp(-1.0))


def test_legacy_cooling_round_trips_and_rejects_junk():
    lc = LegacyCooling(0.05, -0.01, 0.3, True)
    assert LegacyCooling.from_dict(lc.to_dict()) == lc
    assert LegacyCooling.from_dict(None) is None
    assert LegacyCooling.from_dict({"b": "x"}) is None


def test_choose_takes_the_lower_error_per_horizon():
    def n(h):
        return MIN_ORIGINS * h

    scores = {
        3: (0.2, 0.3, n(3)),
        6: (0.4, 0.3, n(6)),
        12: (0.8, 0.5, n(12)),
        24: (1.0, 1.2, n(24)),
    }
    assert choose(scores, True) == {3: MODEL, 6: LEGACY, 12: LEGACY, 24: MODEL}


def test_choose_without_enough_origins_keeps_the_05_branch():
    # 6 · 8 origins are enough at 3 h, not at 6 h (they overlap more)
    few = MIN_ORIGINS * 6 - 1
    scores = {3: (0.2, 0.3, few), 6: (0.2, 0.9, few), 24: (0.1, 0.9, few)}
    assert choose(scores, True) == {3: MODEL, 6: LEGACY, 12: LEGACY, 24: LEGACY}
    # nothing scored out of sample yet: the 0.5 branch (the 0.5.0 forecast)
    assert set(choose({}, True).values()) == {LEGACY}
    # no 0.5 branch: always the zone model
    assert set(choose(scores, False).values()) == {MODEL}


def test_branch_at_uses_the_longest_horizon_at_or_below():
    choice = {3: MODEL, 6: LEGACY, 12: LEGACY, 24: MODEL}
    assert branch_at(choice, 60) == MODEL  # below the shortest: the shortest
    assert branch_at(choice, 6 * 60) == LEGACY
    assert branch_at(choice, 20 * 60) == LEGACY
    assert branch_at(choice, 30 * 60) == MODEL
    assert branch_at({}, 600) == MODEL


def _ring(hours: int, heat_every: int | None) -> FineRing:
    """A room cooling exponentially towards 5 °C (b 0.05/h), reheated to 20 °C at the
    start of every ``heat_every`` hours (one heating row)."""
    indoor: list[float | None] = []
    effort: list[float | None] = []
    t = 20.0
    for k in range(hours * 12):
        heating = heat_every is not None and k % (heat_every * 12) == 0
        if heating:
            t = 20.0
        indoor.append(t)
        effort.append(1.0 if heating else 0.0)
        t = 5.0 + (t - 5.0) * math.exp(-0.05 / 12)
    n = len(indoor)
    return FineRing(
        5.0,
        1_700_000_000.0,
        indoor=indoor,
        outdoor=[5.0] * n,
        effort=effort,
        excluded=[False] * n,
        setpoint=[None] * n,
    )


def test_coast_scores_replay_both_branches_from_the_coasting_hours():
    ring = _ring(24 * 6, heat_every=30)
    out = np.full(len(ring), 5.0)
    true = LegacyCooling(0.05, 0.0, 0.0, True)
    t = np.array(ring.indoor, dtype=float)

    def persistence(ks, rows):
        return t[ks]

    def legacy_of(ks):
        return [true] * len(ks)

    s = coast_scores(ring, out, persistence, legacy_of)
    assert set(s) == {3, 6, 12, 24}
    for rm, rl, n in s.values():
        assert n >= 1
        assert rl < 0.02  # the true decay
        assert rm > rl  # holding the temperature is worse
    # a 24-hour coast never fits between heatings every 20 hours
    assert 24 not in coast_scores(_ring(24 * 6, heat_every=20), out, persistence, legacy_of)
    # origins without 0.5 parameters before them are not scored
    none = coast_scores(ring, out, persistence, lambda ks: [None] * len(ks))
    assert all(math.isnan(rl) for _, rl, _ in none.values())


@pytest.mark.slow
def test_a_radiator_zone_gets_a_coasting_branch_per_horizon():
    run = syn.generate(syn.radiator_room(), 21)
    model = ZoneModel(ModelConfig(emitter_type="radiator"))
    model.load_history(run.samples, replace=True)
    now = run.samples[-1].ts + timedelta(minutes=5)
    s = model.fit(now)
    coasting = s["coasting"]
    assert coasting["legacy"] is not None
    assert set(coasting["choice"]) == {"3", "6", "12", "24"}
    # persisted: a restored model forecasts with the same branches
    again = ZoneModel.from_dict(model.to_dict(), model.config)
    t0 = run.samples[-1].indoor_c
    assert t0 is not None
    for minutes in (120.0, 720.0):
        a = model.coast(now, t0, minutes, 5.0)
        b = again.coast(now, t0, minutes, 5.0)
        assert a == pytest.approx(b)


@pytest.mark.slow
def test_the_branch_with_the_lower_out_of_sample_error_is_chosen():
    """The switch between the branches, on a synthetic radiator room: the coasting hours
    after a logged refit are scored with that refit's parameters, and the branch whose
    parameters predict them better is chosen, whichever it is."""
    run = syn.generate(syn.radiator_room(), 21)
    model = ZoneModel(ModelConfig(emitter_type="radiator"))
    model.load_history(run.samples, replace=True)
    model.fit(run.samples[-1].ts + timedelta(minutes=5))
    p, lc = model._last_good, model._legacy
    assert p is not None and lc is not None
    ring = model._ring.snapshot()
    end = float(ring.start_ts) + 2 * 86400.0
    wrong_lc = lc._replace(b=lc.b * 4.0)
    wrong_p = p._replace(b_o=p.b_o * 4.0, k_n=p.k_n * 4.0)

    model._coast_log = [(end, p, wrong_lc)]
    scores = model._prequential_scores(ring)
    assert scores[3][2] >= MIN_ORIGINS * 3
    assert choose(scores, True)[3] == MODEL

    model._coast_log = [(end, wrong_p, lc)]
    scores = model._prequential_scores(ring)
    assert scores[3][2] >= MIN_ORIGINS * 3
    assert set(choose(scores, True).values()) == {LEGACY}

    # no entry before the scored hours: nothing scored, the 0.5 branch
    model._coast_log = [(float(ring.end_ts), p, wrong_lc)]
    assert not any(n for _, _, n in model._prequential_scores(ring).values())
    assert set(choose(model._prequential_scores(ring), True).values()) == {LEGACY}
