"""Companion node of the rest of the house and the house scenarios (Task 6.2, spec §3.1
"Rest of the house", §3.3 house scenario, §4.2 row "neighbours").

The synthetic house (:func:`rtm_core.synthetic.generate_house`): three coupled rooms,
one unheated. Zone A (room 0) is the zone under test: an inner room coupled strongly
to the others, so the rest of the house matters for its heat-ups. Room B (1) is a
heated sibling with its own schedule; room C (2) is unheated. A's neighbour sensor is
the mean of B and C; its house signal ``q_h`` is the emitter state of its heated
sibling B.

Truth: the generator continued from the true state of the house at the origin
(:meth:`HouseRun.continue_from`): pre-heat ``together`` = A and B at full heat,
``alone`` = A only, coasting = nobody heats.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from rtm_core import synthetic as syn

DAYS = 42
# A's conductances to B and C differ (0.135 vs 0.115 1/h): the exchange is not
# k_n·(T − mean) as the zone model assumes. The `alone` error grows with that difference
# (equal: ~6 %, 0.14/0.11: ~14 %, 0.15/0.10: ~21 %; Task 6.2 report)
COUPLING = [[0.0, 0.135, 0.115], [0.135, 0.0, 0.06], [0.115, 0.06, 0.0]]


def _specs() -> list[syn.RoomSpec]:
    a = syn.RoomSpec(
        name="inner",
        a=3.0,
        b=0.06,
        c=0.1,
        dead_time_minutes=15.0,
        emitter_tau_minutes=20.0,
        eco_c=16.0,
        comfort_c=21.0,
        seed=31,
    )
    b = syn.RoomSpec(
        name="sibling",
        a=3.0,
        b=0.08,
        c=0.1,
        dead_time_minutes=10.0,
        emitter_tau_minutes=30.0,
        eco_c=16.0,
        comfort_c=21.0,
        weekday_comfort=((6.0, 9.0), (17.5, 23.0)),
        weekend_comfort=((8.5, 22.5),),
        seed=32,
    )
    c = syn.RoomSpec(
        name="unheated",
        a=0.0,
        b=0.10,
        c=0.2,
        dead_time_minutes=0.0,
        forced_effort=0.0,
        seed=33,
    )
    return [a, b, c]


@cache
def _house(seed: int) -> syn.HouseRun:
    return syn.generate_house(_specs(), COUPLING, DAYS, seed)


# ----- the generator ------------------------------------------------------------------
def test_house_generator_couples_the_rooms_and_reports_the_neighbour_mean():
    h = _house(1)
    assert h.temps.shape == (DAYS * 1440, 3)
    assert not h.u[:, 2].any()  # the unheated room never heats
    s = h.rooms[0].samples[100]
    others = [h.rooms[j].samples[100].indoor_c for j in (1, 2)]
    assert s.neighbor_c == pytest.approx(np.mean(others), abs=0.011)
    # continuing the run with the recorded signals reproduces it (exact physics)
    m = 20 * 1440 + 3 * 60
    recorded = h.u[m]
    if (h.u[m : m + 120] == recorded).all():
        np.testing.assert_allclose(
            h.continue_from(m, tuple(recorded), 120), h.temps[m : m + 121], atol=1e-9
        )
    # heating the sibling warms the zone
    alone = h.continue_from(m, (1.0, 0.0, 0.0), 360)[:, 0]
    together = h.continue_from(m, (1.0, 1.0, 0.0), 360)[:, 0]
    assert together[-1] > alone[-1] + 0.3


def test_house_signal_is_the_hourly_emitter_state_of_the_siblings():
    h = _house(1)
    sig = h.heat_signal([1])
    assert sig.shape == (DAYS * 24, 2)
    assert sig[1, 0] - sig[0, 0] == 3600.0
    assert sig[5, 1] == pytest.approx(h.emitter[300:360, 1].mean())
