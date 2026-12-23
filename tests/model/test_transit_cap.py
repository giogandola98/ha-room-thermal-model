"""The heat in transit when a heated room holds its setpoint (Task 3.4 fix round 1).

A thermostatic valve that holds the room at its setpoint delivers only the heat the
room loses, while it still reports full heat. If the reported heat goes "in transit"
when the heating stops, a coast from then on starts 10-15 minutes of full heat too
warm: +0.25-0.3 K after 6 h on ``trv_cycling_room`` seed 1 at the weekend 23:00
switch-offs. v0.5 had no transit, and that was the open-loop gap.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from rtm_core import ForecastPoint, ModelConfig, ZoneModel
from rtm_core import synthetic as syn
from rtm_core.ring import dt_of, resample, ts_of

CUT = datetime(2025, 1, 25, 23, 0, tzinfo=syn.UTC)  # a Saturday: comfort ends at 23:00


def _setup(cut: datetime = CUT):
    run = syn.generate(syn.trv_cycling_room(seed=1), 30)
    cfg = ModelConfig()
    m = ZoneModel(cfg)
    m.load_history([s for s in run.samples if s.ts <= cut], replace=True)
    m.fit(cut)
    ring = resample(run.samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)
    return m, ring


def test_a_room_holding_its_setpoint_has_only_the_balance_heat_in_transit():
    m, _ = _setup()
    p = m.zone_params()
    u = m._effort_now()
    assert np.nanmin(u[-6:]) == 1.0  # the valve reports full heat up to the switch-off
    q0, h = m._transit(p, u, len(u))
    # the room is flat at ~20.4 °C: the heat that holds it is b·(T − T_out) − c over a,
    # about 0.2 of full heat
    assert q0 < 0.5 and all(v < 0.5 for v in h), (q0, h)


def test_the_coast_after_a_plateau_does_not_start_too_warm():
    m, ring = _setup()
    k = int(round((ts_of(CUT) - ring.start_ts) / ring.step_s))
    t0, t1 = ring.indoor[k], ring.indoor[k + 72]
    assert t0 is not None and t1 is not None
    fc = [
        ForecastPoint(dt_of(ring.ts(j)), v)
        for j in range(k, k + 73, 12)
        if (v := ring.outdoor[j]) is not None
    ]
    pred = m.coast(CUT, t0, 360, ring.outdoor[k], fc)
    assert pred == pytest.approx(t1, abs=0.12)  # was +0.31 K


def test_a_climbing_room_keeps_its_full_heat_in_transit():
    # 30 min into a heat-up the room climbs: the reported heat is the delivered heat
    m, _ = _setup(datetime(2025, 1, 27, 17, 30, tzinfo=syn.UTC))
    p = m.zone_params()
    u = m._effort_now()
    assert np.nanmin(u[-6:]) == 1.0
    q0, h = m._transit(p, u, len(u))
    assert all(v == 1.0 for v in h) and q0 > 0.9, (q0, h)


@pytest.mark.parametrize("name", ["underfloor", "trv"])
def test_the_cap_never_fires_during_a_heat_up_below_the_setpoint(name):
    """Fix round 2: a slow room starts its heat-ups flat (a slab, a large radiator that
    warms) while it heats at full power, well below its setpoint. That is no valve holding
    the setpoint: the reported heat is delivered and must stay in transit. Before the fix
    the cap fired on 62 (underfloor) / 33 (trv) heating rows > 1 K below the setpoint
    and lengthened full-power pre-heats by up to +50 %."""
    run = syn.generate(syn.ROOMS[name](), 30, windows=False)
    m = ZoneModel(ModelConfig(emitter_type="floor" if name == "underfloor" else "radiator"))
    m.load_history(run.samples, replace=True)
    m.fit(run.samples[-1].ts)
    p, ring = m.zone_params(), m.ring
    u = np.array([np.nan if e is None else e for e in ring.effort])
    flat_far = fired = 0
    for k in range(7, len(ring)):
        t, sp = ring.indoor[k - 1], ring.setpoint[k - 1]
        if t is None or sp is None or sp - t <= 1.0 or not (u[k - 6 : k] > 0.5).all():
            continue
        temps = [ring.indoor[i] for i in range(k - 6, k)]
        if None not in temps and max(temps) - min(temps) <= 0.15:
            flat_far += 1
        fired += m._plateau_heat(p, u, k, ring) is not None
    assert flat_far > 0  # the flat starts exist
    assert fired == 0


def test_a_room_held_below_its_setpoint_by_partial_heat_keeps_the_cap_off():
    # one heating row among the six (a short burner blip): not a held plateau
    m, _ = _setup()
    p = m.zone_params()
    u = m._effort_now().copy()
    u[-6:-1] = 0.0
    assert m._plateau_heat(p, u, len(u), m.ring) is None
