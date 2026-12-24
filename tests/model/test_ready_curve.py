"""Phase 3 review I2: the held-out evidence grows with a young ring (the newest block
shrinks to ``(span − 2 d)/2`` while the ring is short), so a zone becomes ready."""

from __future__ import annotations

from datetime import timedelta
from functools import cache

import pytest

from rtm_core import ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.evaluate import Status


@cache
def _curve(days: int = 10) -> dict[int, tuple[int, str]]:
    """Day → (held-out blocks, status), fed online as ``scripts/simulate.py`` does
    (fit_due checked hourly, at most one fit per 24 h)."""
    run = syn.generate(syn.radiator_room(), days)
    model = ZoneModel(ModelConfig(emitter_type="radiator"))
    out: dict[int, tuple[int, str]] = {}
    nxt = run.start + timedelta(hours=1)
    last = None
    day = 1
    for s in run.samples:
        while s.ts >= nxt:
            if model.fit_due(nxt) and (last is None or nxt - last >= timedelta(hours=24)):
                model.fit(nxt)
                last = nxt
            if nxt - run.start >= timedelta(days=day):
                blocks = int(model.last_fit_summary().get("rolling", {}).get("blocks") or 0)
                out[day] = (blocks, model.status(nxt).value)
                day += 1
            nxt += timedelta(hours=1)
        model.add_sample(s)
    return out


# The review's targets. Not met: the 3–4-day block fits fail ``no_heating_contrast``
# (the thermostat throttles most heating windows: 12–21 heating windows left after the
# throttle drop and the acceptance test, 24 needed), so days 5–7 have no reliable block.
@pytest.mark.xfail(strict=True, reason="3-4-day block fits: no_heating_contrast (days 5-7)")
def test_held_out_blocks_from_day_four():
    curve = _curve()
    print("\n" + ", ".join(f"d{d}: {b} {st}" for d, (b, st) in curve.items()))
    assert all(curve[d][0] >= 1 for d in curve if d >= 4), curve


# Met since the open-window mask (Task 7.3): ready on day 9 before (8 held-out origins on
# day 8, 10 needed); the openings dropped from the fits leave enough on day 8.
def test_a_radiator_room_is_ready_by_day_eight():
    curve = _curve()
    ready = [d for d, (_, st) in curve.items() if st == Status.READY.value]
    assert ready and ready[0] <= 8, curve


def test_the_newest_block_shrinks_while_the_ring_is_short():
    """What the shrinking block does reach: held-out blocks on days 3–4 and from day 8,
    ready on day 9 at the latest (13 with the fixed 7-day block, whose training stayed at
    2 days; day 8 with the open-window mask)."""
    curve = _curve()
    assert curve[3][0] >= 1 and curve[4][0] >= 1
    assert all(curve[d][0] >= 1 for d in curve if d >= 8), curve
    ready = [d for d, (_, st) in curve.items() if st == Status.READY.value]
    assert ready and ready[0] <= 9, curve
