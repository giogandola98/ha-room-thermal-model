"""House registry: the loaded zones, so a zone can find its siblings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.core import HomeAssistant

from .const import DOMAIN

if TYPE_CHECKING:
    from .coordinator import RTMCoordinator

REGISTRY_KEY = "registry"


class HouseRegistry:
    """Loaded zone coordinators by config entry id."""

    def __init__(self) -> None:
        self._zones: dict[str, RTMCoordinator] = {}

    @property
    def entry_ids(self) -> list[str]:
        return list(self._zones)

    def register(self, coordinator: RTMCoordinator) -> None:
        """Add a loaded zone. The zones that list it as a sibling, and the zone itself
        when it has siblings (its setup may have run before they were registered), are
        told (:meth:`RTMCoordinator.async_sibling_registered`): they re-gather their
        house signal and refit (review 6.3 I1)."""
        self._zones[coordinator.config_entry.entry_id] = coordinator
        for other in list(self._zones.values()):
            if other is not coordinator and coordinator in self.siblings_of(other):
                other.async_sibling_registered()
        if self.siblings_of(coordinator):
            coordinator.async_sibling_registered()

    def unregister(self, entry_id: str) -> None:
        self._zones.pop(entry_id, None)

    def siblings(self, entry_id: str) -> list[RTMCoordinator]:
        """Other zones whose room sensor is in this zone's neighbour list."""
        zone = self._zones.get(entry_id)
        if zone is None:
            return []
        return self.siblings_of(zone)

    def siblings_of(self, zone: RTMCoordinator) -> list[RTMCoordinator]:
        """:meth:`siblings` of a zone that need not be registered yet (a zone being set
        up asks for its siblings before it is registered)."""
        entry_id = zone.config_entry.entry_id
        neighbours = set(zone.inputs.neighbor_sensors)
        return [
            other
            for other_id, other in self._zones.items()
            if other_id != entry_id and other.inputs.indoor_entity in neighbours
        ]

    def shares_arrival(self, a: str, b: str) -> bool:
        """Two zones that use the same arrival sensor entity."""
        za, zb = self._zones.get(a), self._zones.get(b)
        if za is None or zb is None or a == b:
            return False
        return same_arrival(za, zb)


def same_arrival(a: RTMCoordinator, b: RTMCoordinator) -> bool:
    """Two zones (registered or not) that use the same arrival sensor entity."""
    sensor = a.inputs.arrival_sensor
    return a is not b and sensor is not None and sensor == b.inputs.arrival_sensor


def async_get_registry(hass: HomeAssistant) -> HouseRegistry:
    """The registry of this Home Assistant instance (created on first use)."""
    domain_data = hass.data.setdefault(DOMAIN, {})
    registry: HouseRegistry = domain_data.setdefault(REGISTRY_KEY, HouseRegistry())
    return registry
