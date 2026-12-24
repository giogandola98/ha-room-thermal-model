"""Phase 6 review M2(a): without a companion node the current core gives the Phase 5
(9c4e7da) heat-ups, leads and coasts, at several outdoor temperatures, start
temperatures, arrival and coast horizons, with and without neighbours (golden numbers
in ``tests/fixtures/phase5_parity.json``, written by ``phase5_parity.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from phase5_parity import capture

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "phase5_parity.json"


def _flat(d, path=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _flat(v, f"{path}/{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _flat(v, f"{path}[{i}]")
    else:
        yield path, d


def test_frozen_values_equal_phase5():
    golden = dict(_flat(json.loads(GOLDEN.read_text())))
    now = dict(_flat(capture()))
    assert set(now) == set(golden)
    assert len(golden) > 200
    for key, want in golden.items():
        got = now[key]
        if isinstance(want, float):
            assert got == pytest.approx(want, rel=1e-9, abs=1e-9), key
        else:
            assert got == want, key
