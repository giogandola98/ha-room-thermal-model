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
