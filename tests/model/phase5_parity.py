"""Golden frozen-neighbour values of the Phase 5 core (Phase 6 review M2a).

``tests/fixtures/phase5_parity.json`` was written by this module run against the core of
9c4e7da (the Phase 5 merge, exported with ``git archive``)::

    python -I tests/model/phase5_parity.py <export>/custom_components/heatcast \\
        tests/fixtures/phase5_parity.json

``test_phase5_parity.py`` recomputes the same values with the current core (no house
signal, no companion node) and compares them. The runs have no open windows (regenerated
so from 9c4e7da in Task 7.3: the open-window mask changes what a run with openings fits).
"""

import json
import sys
from datetime import timedelta

if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])

from rtm_core import ModelConfig, ZoneModel  # noqa: E402
from rtm_core import synthetic as syn  # noqa: E402

ROOMS = {
    "radiator": dict(),
    "neighbour": dict(k_n=0.08, neighbor_c=18.0),
}
OUTDOOR = (-5.0, 0.0, 5.0, 10.0)
STARTS = (16.0, 18.5)
TARGET = 20.5
ARRIVALS_H = (3.0, 8.0, 20.0)
COAST_H = (3.0, 12.0, 24.0, 36.0)


def r(x):
    return None if x is None else round(float(x), 9)


def capture() -> dict:
    out = {}
    for name, kw in ROOMS.items():
        # no openings: the Phase 5 core fitted them in, the open-window mask (Task 7.3)
        # drops them; without them the two cores fit the same rows
        run = syn.generate(syn.radiator_room(**kw), days=21, sample_minutes=5, windows=False)
        m = ZoneModel(ModelConfig())
        end = run.samples[-1].ts
        m.load_history(run.samples, replace=True)
        m.fit(end)
        now = end + timedelta(minutes=5)
        p = m.parameters()
        rows = []
        for o in OUTDOOR:
            for t0 in STARTS:
                e = m.preheat(now, t0, TARGET, o, (), None, 0.8)
                row = {
                    "outdoor": o,
                    "start": t0,
                    "minutes": r(e.minutes),
                    "p50": r(e.minutes_p50),
                    "p80": r(e.minutes_p80),
                    "p90": r(e.minutes_p90),
                    "full": r(e.minutes_full_power),
                    "max_reachable": r(e.max_reachable_c),
                    "reachable": e.reachable,
                    "status": e.reason.get("status"),
                    "latest_start": [
                        r(
                            m.latest_start(
                                now, t0, TARGET, now + timedelta(hours=a), o, quantile=0.8
                            )
                        )
                        for a in ARRIVALS_H
                    ],
                    "coast": [r(m.coast(now, t0, h * 60.0, o, branch="model")) for h in COAST_H],
                }
                rows.append(row)
        out[name] = {
            "params": None if p is None else [r(p.heating_rate_k_per_h), r(p.loss_rate_per_h)],
            "rows": rows,
        }
    return out


if __name__ == "__main__":
    data = capture()
    text = json.dumps(data, indent=1, sort_keys=True)
    if sys.argv[2] == "-":
        print(text)
    else:
        with open(sys.argv[2], "w") as fh:
            fh.write(text + "\n")
