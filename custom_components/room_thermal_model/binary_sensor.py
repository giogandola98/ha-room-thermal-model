"""Binary sensor platform: preheat now (only with an arrival sensor), window suspected."""

from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import (
    DOMAIN as BINARY_SENSOR_DOMAIN,
)
from homeassistant.components.binary_sensor import (
    ENTITY_ID_FORMAT,
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from .const import KEY_PREHEAT_NOW, KEY_WINDOW_SUSPECTED
from .coordinator import RTMConfigEntry, RTMCoordinator
from .entity import RTMEntity, async_drop_unheated_entities

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    entry: RTMConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up binary sensors (none for an unheated zone: it never pre-heats)."""
    coordinator = entry.runtime_data
    if coordinator.inputs.unheated:
        async_drop_unheated_entities(hass, entry, BINARY_SENSOR_DOMAIN)
        return
    entities: list[BinarySensorEntity] = [WindowSuspectedBinarySensor(coordinator)]
    if coordinator.inputs.arrival_sensor:
        entities.insert(0, PreheatNowBinarySensor(coordinator))
    async_add_entities(entities)


class PreheatNowBinarySensor(RTMEntity, BinarySensorEntity):
    """On from the preheat start until the arrival (held on once started)."""

    def __init__(self, coordinator: RTMCoordinator) -> None:
        """Initialize the binary sensor."""
        super().__init__(coordinator, KEY_PREHEAT_NOW, ENTITY_ID_FORMAT)

    @property
    def is_on(self) -> bool | None:
        """Evaluated against the current time (timers refresh it at the edges).

        Once on, it stays on until the arrival even if the room reaches the target early,
        and for ``arrival_hold_minutes`` after an arrival time that passed without anyone
        arriving (the coordinator releases it, see ``coordinator.Latch``).
        """
        zone = self.zone
        return zone.preheat_now(dt_util.utcnow()) if zone else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Arrival and start used."""
        zone = self.zone
        if zone is None:
            return {}
        return {
            "arrival": zone.arrival.isoformat() if zone.arrival else None,
            "preheat_start": zone.preheat_start.isoformat() if zone.preheat_start else None,
            "preheat_minutes": (
                round(zone.preheat_minutes) if zone.preheat_minutes is not None else None
            ),
            "reason": zone.status,
            "latched": zone.latched,
            "arrival_at_latch": (
                zone.arrival_at_latch.isoformat() if zone.arrival_at_latch else None
            ),
            "hold_until": zone.hold_until.isoformat() if zone.hold_until else None,
            "lead_minutes": round(zone.lead_minutes) if zone.lead_minutes is not None else None,
            "lead_quantile": zone.lead_quantile,
        }


class WindowSuspectedBinarySensor(RTMEntity, BinarySensorEntity):
    """Diagnostic: a window open now (spec §3.5): a window sensor of the zone reports it,
    or (sensor or not) an unflagged opening, a fall faster than the model explains, runs
    on the newest rows; unknown without data. While on, the status is ``window_open``."""

    _attr_device_class = BinarySensorDeviceClass.WINDOW
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    def __init__(self, coordinator: RTMCoordinator) -> None:
        """Initialize the binary sensor."""
        super().__init__(coordinator, KEY_WINDOW_SUSPECTED, ENTITY_ID_FORMAT)

    @property
    def is_on(self) -> bool | None:
        zone = self.zone
        return zone.window_suspected if zone else None
