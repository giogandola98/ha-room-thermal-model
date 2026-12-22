"""Test helper: build the 5-minute grid ("ring") the model works on from a synthetic run."""

from __future__ import annotations

from rtm_core import ModelConfig
from rtm_core.grid import Grid, resample
from rtm_core.synthetic import SyntheticRun


def ring_from(run: SyntheticRun, cfg: ModelConfig | None = None) -> Grid:
    cfg = cfg or ModelConfig()
    return resample(run.samples, cfg.step_minutes, cfg.max_gap_minutes, cfg.outdoor_max_gap_minutes)
