"""The coordinator with the real ZoneModel (Phase 3 review M6) and the model lock under
cancellation (ledger, Task 4.2)."""

from __future__ import annotations

import asyncio
import threading
from datetime import timedelta
from typing import Any

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.room_thermal_model.rtm_core.synthetic import generate, radiator_room

from .conftest import ARRIVAL, CLIMATE, SLUG, climate_attrs, make_entry, set_inputs, setup_entry

NOW_SENSOR = f"binary_sensor.{SLUG}_preheat_now"
START = f"sensor.{SLUG}_preheat_start"


async def test_the_real_model_gives_a_lead_latches_and_predicts_in_the_executor(
    hass: HomeAssistant, no_history: Any, freezer: FrozenDateTimeFactory
) -> None:
    run = await hass.async_add_executor_job(
        lambda: generate(
            radiator_room(), days=10, start=dt_util.utcnow() - timedelta(days=10), sample_minutes=5
        )
    )
    no_history.return_value = run.samples
    set_inputs(hass)
    arrival = dt_util.utcnow() + timedelta(hours=3)
    hass.states.async_set(ARRIVAL, arrival.isoformat(), {"device_class": "timestamp"})
    entry = await setup_entry(hass, make_entry(hass, arrival=True))
    coordinator = entry.runtime_data
    model = coordinator.model
    assert type(model).__name__ == "ZoneModel"
    threads: dict[str, str] = {}
    for name in ("preheat", "coast", "latest_start", "quality", "hold_cost"):
        real = getattr(model, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            threads[_name] = threading.current_thread().name
            return _real(*args, **kwargs)

        setattr(model, name, spy)
    await coordinator.async_refresh()
    data = coordinator.data
    # the heat-up lead from 19.0 °C to 20.5 °C before the arrival
    assert data.lead_minutes is not None and 0 < data.lead_minutes < 180
    assert data.preheat_start == arrival - timedelta(minutes=data.lead_minutes)
    assert hass.states.get(NOW_SENSOR).state == "off"
    main = threading.main_thread().name
    assert set(threads) == {"preheat", "coast", "latest_start", "quality", "hold_cost"}
    assert all(t != main for t in threads.values()), threads
    # at the start preheat_now turns on and stays on once the room is at the target
    freezer.move_to(data.preheat_start + timedelta(seconds=30))
    await coordinator.async_refresh()
    assert coordinator.data.latched
    assert hass.states.get(NOW_SENSOR).state == "on"
    hass.states.async_set(CLIMATE, "heat", climate_attrs(current=21.0))
    await hass.async_block_till_done(wait_background_tasks=True)
    await coordinator.async_refresh()
    assert coordinator.data.latched
    assert hass.states.get(NOW_SENSOR).state == "on"


@pytest.mark.parametrize("path", ["fit", "job"])
async def test_a_cancelled_model_job_keeps_the_lock_until_it_finishes(
    hass: HomeAssistant, fake_model: None, path: str
) -> None:
    """A cancelled refresh or fit must not release the model lock while its executor
    job still runs: the next model call waits for the job to finish."""
    set_inputs(hass)
    entry = await setup_entry(hass, make_entry(hass))
    coordinator = entry.runtime_data
    started, release = threading.Event(), threading.Event()
    active: list[int] = []
    seen: list[int] = []

    def slow(*_args: Any) -> dict[str, Any]:
        active.append(1)
        started.set()
        release.wait(10)
        active.pop()
        return {"ok": True}

    def other() -> None:
        seen.append(len(active))

    if path == "fit":
        coordinator.model.fit = slow
        first = hass.async_create_task(coordinator._async_fit_if_due(dt_util.utcnow(), force=True))
    else:
        first = hass.async_create_task(coordinator._async_model_job(slow))
    assert await hass.async_add_executor_job(started.wait, 5)
    first.cancel()
    await asyncio.sleep(0)
    second = hass.async_create_task(coordinator._async_model_job(other))
    for _ in range(5):
        await asyncio.sleep(0.01)
    assert not second.done()  # waits: the cancelled job still holds the lock
    assert coordinator._lock.locked()
    release.set()
    await second
    with pytest.raises(asyncio.CancelledError):
        await first
    assert seen == [0]  # never ran next to the slow job
    assert not coordinator._lock.locked()


# -- Phase 4 review: a slow room beyond the lead cap still pre-heats ---------------------

SLOW = dict(
    a=0.4, b_o=0.014, k_n=0.0, c=0.05, s=0.0, a1=0.0, tau_h_min=0.0, d_min=50,
    terms=(), reliable=True, reason=None,
)  # fmt: skip
PREHEAT = f"sensor.{SLUG}_preheat_minutes"


async def _slow_zone(hass: HomeAssistant, no_history: Any, **options: Any):
    run = await hass.async_add_executor_job(
        lambda: generate(
            radiator_room(), days=10, start=dt_util.utcnow() - timedelta(days=10), sample_minutes=5
        )
    )
    no_history.return_value = run.samples
    set_inputs(hass)
    arrival = dt_util.utcnow() + timedelta(hours=14)
    hass.states.async_set(ARRIVAL, arrival.isoformat(), {"device_class": "timestamp"})
    entry = await setup_entry(
        hass, make_entry(hass, arrival=True, target_temperature=21.5, **options)
    )
    coordinator = entry.runtime_data
    model = coordinator.model
    model._params = model._params._replace(**SLOW)
    model.fit_due = lambda _now: False  # keep the slow parameters
    await coordinator.async_refresh()
    return coordinator, arrival


async def test_a_slow_room_starts_at_the_cap_with_beyond_horizon(
    hass: HomeAssistant, no_history: Any
) -> None:
    """~10 h needed, cap 360 min: preheat_minutes keeps the computed minutes (capped),
    the start is arrival − 360 min, the reason is beyond_horizon, not unreachable."""
    coordinator, arrival = await _slow_zone(hass, no_history)
    data = coordinator.data
    assert data.status == "beyond_horizon"
    assert data.lead_minutes == pytest.approx(360.0)
    assert data.preheat_start == arrival - timedelta(minutes=360)
    state = hass.states.get(PREHEAT)
    assert float(state.state) > 360.0
    assert state.attributes["capped"] is True
    assert state.attributes["reason"] == "beyond_horizon"


async def test_the_max_preheat_option_widens_the_lead(hass: HomeAssistant, no_history: Any) -> None:
    coordinator, _ = await _slow_zone(hass, no_history, max_preheat_minutes=1440)
    data = coordinator.data
    assert coordinator.model_config.preheat_cap_minutes == 1440
    assert data.status == "ok"
    assert 360.0 < data.lead_minutes < 1440.0
