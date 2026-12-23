"""The archive retention follows ``ModelConfig.archive_days`` (option, Task 5.3)."""

from __future__ import annotations

from test_archive import synthetic_hours

from custom_components.room_thermal_model.rtm_core import ModelConfig, ZoneModel
from custom_components.room_thermal_model.rtm_core.types import F_BACKFILL


def _backfill(days: int):
    return [r._replace(flags=F_BACKFILL) for r in synthetic_hours(days)]


def test_default_keeps_730_days() -> None:
    model = ZoneModel(ModelConfig())
    model.import_backfill(_backfill(200))
    assert len(model.archive) == 200 * 24


def test_shorter_retention_trims_the_archive() -> None:
    model = ZoneModel(ModelConfig(archive_days=90))
    model.import_backfill(_backfill(200))
    assert len(model.archive) == 90 * 24 + 1
