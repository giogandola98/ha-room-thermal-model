"""allow_free_step is consumed by the next fit, even one that returns early."""

from __future__ import annotations

from datetime import UTC, datetime

from custom_components.room_thermal_model.rtm_core import ModelConfig, ZoneModel


def test_free_step_is_consumed_by_an_early_return() -> None:
    model = ZoneModel(ModelConfig())
    model.allow_free_step()
    summary = model.fit(datetime(2026, 1, 10, tzinfo=UTC))  # empty ring: returns early
    assert summary["status"] == "insufficient_data"
    assert model._free_step is False
