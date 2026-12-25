"""Base entity: device per zone, translated names, explicit entity_id."""

from __future__ import annotations

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity import async_generate_entity_id
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN, KEY_ARRIVAL_TEMPERATURE, NAME, UNHEATED_KEYS
from .coordinator import RTMConfigEntry, RTMCoordinator, ZoneData


@callback
def async_drop_unheated_entities(
    hass: HomeAssistant, entry: RTMConfigEntry, platform_domain: str
) -> None:
    """An unheated zone has no preheat entities (spec §3.7): registry entries of this
    zone that an unheated zone does not have (left by a zone reconfigured to unheated, or
    the arrival temperature after its arrival sensor was removed) are
    removed instead of staying behind as unavailable. Only for unheated zones: a heated
    zone's entities (and their history) are never touched."""
    inputs = entry.runtime_data.inputs
    if not inputs.unheated:
        return
    # the arrival temperature only with an arrival sensor (as for a heated zone)
    keep = UNHEATED_KEYS if inputs.arrival_sensor else UNHEATED_KEYS - {KEY_ARRIVAL_TEMPERATURE}
    registry = er.async_get(hass)
    prefix = f"{entry.entry_id}_"
    for reg in er.async_entries_for_config_entry(registry, entry.entry_id):
        if reg.domain != platform_domain or not reg.unique_id.startswith(prefix):
            continue
        if reg.unique_id.removeprefix(prefix) not in keep:
            registry.async_remove(reg.entity_id)


class RTMEntity(CoordinatorEntity[RTMCoordinator]):
    """Common base for all zone entities."""

    _attr_has_entity_name = True

    def __init__(self, coordinator: RTMCoordinator, key: str, entity_id_format: str) -> None:
        """Initialize the entity."""
        super().__init__(coordinator)
        entry_id = coordinator.config_entry.entry_id
        self._key = key
        self._attr_translation_key = key
        self._attr_unique_id = f"{entry_id}_{key}"
        # Explicit entity_id (``<platform>.<zone>_<key>``), independent of the UI language.
        self.entity_id = async_generate_entity_id(
            entity_id_format, f"{coordinator.zone_name}_{key}", hass=coordinator.hass
        )
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry_id)},
            name=coordinator.zone_name,
            manufacturer=NAME,
            model="RC thermal model",
            entry_type=DeviceEntryType.SERVICE,
        )

    @property
    def zone(self) -> ZoneData | None:
        """Latest zone data."""
        return self.coordinator.data

    @property
    def available(self) -> bool:
        """Available when the coordinator has data."""
        return super().available and self.coordinator.data is not None
