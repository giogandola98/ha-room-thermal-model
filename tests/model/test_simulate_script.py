"""scripts/simulate.py labels what it compares (Phase 3 review M8)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "simulate.py"


def test_the_preheat_column_says_it_is_the_full_power_climb():
    text = SCRIPT.read_text()
    assert "full-power" in text.split("def _report")[0]  # the table header
    res = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--days", "2"],
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    assert "full-power pred/true" in res.stdout
