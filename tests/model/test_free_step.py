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


def test_free_step_passes_the_daily_limit_once() -> None:
    """M6 (Phase 5 review): with the real model and ``_was_ready``, ``allow_free_step``
    lets one refit move past the 20 %/day limit; the next refit is limited again."""
    import pytest

    from custom_components.room_thermal_model.rtm_core import synthetic as syn

    run = syn.generate(syn.radiator_room(), 14, windows=False)
    now = run.samples[-1].ts
    m = ZoneModel(ModelConfig())
    m.load_history(run.samples, replace=True)
    m.fit(now)
    assert m._was_ready
    free_a = m.zone_params().a

    def offset(factor: float) -> None:
        m._params = m._params._replace(a=free_a * factor)
        m._params_fit_ts = now.timestamp() - 0.05 * 86400.0  # 1 % allowed
        m._was_ready = True

    offset(0.98)
    m.allow_free_step()
    m.fit(now)
    assert m.last_fit_summary()["better_by"] < 0.10  # not free by its own merit
    # 2 % in one step (1 % allowed); not to 1e-9: the open-window mask of a refit reads
    # the published parameters, here the edited ones (Task 7.3)
    assert m.zone_params().a == pytest.approx(free_a, rel=2e-3)
    offset(0.98)
    m.fit(now)
    assert m.zone_params().a == pytest.approx(free_a * 0.98 * 1.01, rel=1e-6)
