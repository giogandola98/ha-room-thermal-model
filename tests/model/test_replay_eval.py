"""scripts/replay/replay_eval.py on synthetic dumps (Task 8.2; never real data)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import baseline_v05

from rtm_core import synthetic as syn

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "replay" / "replay_eval.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def test_a_v05_download_is_scored_for_both_versions(tmp_path: Path) -> None:
    run = syn.generate(syn.radiator_room(), 12, windows=False)
    model = baseline_v05.RCThermalModel(baseline_v05.ModelConfig(history_days=12.0))
    model.load_history(run.samples, replace=True)
    model.fit(run.samples[-1].ts)
    path = tmp_path / "download.json"
    path.write_text(json.dumps({"data": {"model": model.to_dict()}}), encoding="utf-8")
    res = _run(str(path), "--horizons", "3")
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "live model v0.5" in out
    assert "| metric | v0.5 | v1 | baseline |" in out
    row = next(line for line in out.splitlines() if line.startswith("| heat-up MAE (block CV)"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert all(c != "-" for c in cells[1:4]), row  # v0.5, v1 and the naive baseline
    assert "coast RMSE 3 h" in out and "coast RMSE 6 h" not in out


def test_not_a_dump_exits_2(tmp_path: Path) -> None:
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"data": {"entry": {}}}), encoding="utf-8")
    res = _run(str(path))
    assert res.returncode == 2
    assert "not a diagnostics dump" in res.stderr
