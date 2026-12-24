"""Heatcast: learns how fast each zone heats up and when to start heating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import voluptuous as vol
from homeassistant.const import ATTR_ENTITY_ID, Platform
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    callback,
)
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.json import ExtendedJSONEncoder
from homeassistant.helpers.typing import ConfigType
from homeassistant.util import dt as dt_util

from .const import (
    ATTR_CONFIG_ENTRY_ID,
    ATTR_DAYS,
    BACKFILL_DAYS,
    CONF_EMITTER_TYPE,
    CONF_HOUSE_SCENARIO,
    CONF_MAX_PREHEAT_MINUTES,
    CONFIG_MINOR_VERSION,
    CONFIG_VERSION,
    DEFAULT_EMITTER_TYPE,
    DEFAULT_HOUSE_SCENARIO,
    DEFAULT_MAX_PREHEAT_MINUTES,
    DOMAIN,
    EMITTER_FLOOR,
    SERVICE_BACKFILL_STATISTICS,
    SERVICE_EXPORT_DIAGNOSTICS,
    SERVICE_RESET,
    SERVICE_RETRAIN,
)
from .coordinator import RTMConfigEntry, RTMCoordinator
from .diagnostics import async_build_diagnostics
from .legacy import async_adopt_legacy, async_start_legacy_import
from .registry import async_get_registry
from .repairs import async_delete_zone_issues
from .storage import RTMStorage

PLATFORMS: list[Platform] = [Platform.BINARY_SENSOR, Platform.SENSOR]

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

TARGET_SCHEMA = vol.Schema(
    {
        vol.Optional(ATTR_ENTITY_ID): cv.entity_ids,
        vol.Optional(ATTR_CONFIG_ENTRY_ID): cv.string,
    }
)

ATTR_REPLACE = "replace"
ATTR_ANONYMIZE = "anonymize"
EXPORT_SCHEMA = TARGET_SCHEMA.extend({vol.Optional(ATTR_ANONYMIZE, default=False): cv.boolean})
RETRAIN_SCHEMA = TARGET_SCHEMA.extend({vol.Optional(ATTR_REPLACE, default=False): cv.boolean})
BACKFILL_SCHEMA = TARGET_SCHEMA.extend(
    {vol.Optional(ATTR_DAYS): vol.All(vol.Coerce(int), vol.Range(min=1, max=BACKFILL_DAYS))}
)


def _zone_entities(hass: HomeAssistant, entry: RTMConfigEntry) -> set[str]:
    """Inputs of the zone plus the entities it provides."""
    registry = er.async_get(hass)
    own = {e.entity_id for e in er.async_entries_for_config_entry(registry, entry.entry_id)}
    return own | set(entry.runtime_data.inputs.all_entities)


def _target_entries(hass: HomeAssistant, call: ServiceCall) -> list[RTMConfigEntry]:
    """Zones targeted by a service call (no target = every loaded zone)."""
    entries: list[RTMConfigEntry] = hass.config_entries.async_loaded_entries(DOMAIN)
    if not entries:
        raise ServiceValidationError(translation_domain=DOMAIN, translation_key="not_loaded")
    entry_id: str | None = call.data.get(ATTR_CONFIG_ENTRY_ID)
    entity_ids: list[str] = call.data.get(ATTR_ENTITY_ID) or []
    if entry_id is None and not entity_ids:
        return entries
    selected: list[RTMConfigEntry] = []
    if entry_id is not None:
        match = [e for e in entries if e.entry_id == entry_id]
        if not match:
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="unknown_zone",
                translation_placeholders={"target": entry_id},
            )
        selected += match
    for entity_id in entity_ids:
        match = [e for e in entries if entity_id in _zone_entities(hass, e)]
        if not match:
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="unknown_zone",
                translation_placeholders={"target": entity_id},
            )
        selected += [e for e in match if e not in selected]
    return selected


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register services (once, independent of config entries) and import the zones of
    the former domain ``room_thermal_model``."""

    async def _retrain(call: ServiceCall) -> ServiceResponse:
        result: dict[str, Any] = {}
        for entry in _target_entries(hass, call):
            coordinator: RTMCoordinator = entry.runtime_data
            samples = await coordinator.async_retrain(
                replace=bool(call.data.get(ATTR_REPLACE)), backfill=True
            )
            result[coordinator.zone_name] = {"samples": samples}
        return result

    async def _backfill(call: ServiceCall) -> ServiceResponse:
        result: dict[str, Any] = {}
        for entry in _target_entries(hass, call):
            coordinator: RTMCoordinator = entry.runtime_data
            result[coordinator.zone_name] = await coordinator.async_backfill_statistics(
                call.data.get(ATTR_DAYS)
            )
        return result

    async def _reset(call: ServiceCall) -> None:
        for entry in _target_entries(hass, call):
            await entry.runtime_data.async_reset()

    async def _export(call: ServiceCall) -> ServiceResponse:
        zones: dict[str, Any] = {}
        for entry in _target_entries(hass, call):
            zones[entry.entry_id] = await async_build_diagnostics(
                hass, entry, anonymize_ids=bool(call.data.get(ATTR_ANONYMIZE))
            )
        stamp = dt_util.now().strftime("%Y%m%d_%H%M%S")
        path = hass.config.path(f"{DOMAIN}_diagnostics_{stamp}.json")
        payload = {"generated_at": dt_util.utcnow(), "zones": zones}

        def _write() -> None:
            Path(path).write_text(
                json.dumps(payload, cls=ExtendedJSONEncoder, indent=2), encoding="utf-8"
            )

        await hass.async_add_executor_job(_write)
        return {"path": path}

    hass.services.async_register(
        DOMAIN,
        SERVICE_RETRAIN,
        _retrain,
        schema=RETRAIN_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_BACKFILL_STATISTICS,
        _backfill,
        schema=BACKFILL_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )
    hass.services.async_register(DOMAIN, SERVICE_RESET, _reset, schema=TARGET_SCHEMA)
    hass.services.async_register(
        DOMAIN,
        SERVICE_EXPORT_DIAGNOSTICS,
        _export,
        schema=EXPORT_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )
    async_start_legacy_import(hass)
    return True


def migrate_entry_payload(
    version: int, minor: int, data: dict[str, Any], options: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Config entry data and options of version ``version.minor`` brought to the current
    version: 1.1 (v0.5) → 1.2 (spec §3.8), ``climate_entity`` becomes optional and the
    new keys take their defaults: ``emitter_type`` radiator (data), ``house_scenario`` auto
    (option). Also used for the zones imported from ``room_thermal_model``."""
    data, options = {**data}, {**options}
    if version == 1 and minor < 2:
        data.setdefault(CONF_EMITTER_TYPE, DEFAULT_EMITTER_TYPE)
        options.setdefault(CONF_HOUSE_SCENARIO, DEFAULT_HOUSE_SCENARIO)
    return data, options


async def async_migrate_entry(hass: HomeAssistant, entry: RTMConfigEntry) -> bool:
    """Bring an older config entry to the current version (:func:`migrate_entry_payload`).
    The outdoor mode, the inputs, every existing option and the entity registry are
    unchanged. A newer entry is refused."""
    if entry.version > CONFIG_VERSION:
        return False
    if entry.version == 1 and entry.minor_version < 2:
        data, options = migrate_entry_payload(
            entry.version, entry.minor_version, dict(entry.data), dict(entry.options)
        )
        hass.config_entries.async_update_entry(
            entry,
            data=data,
            options=options,
            version=CONFIG_VERSION,
            minor_version=CONFIG_MINOR_VERSION,
        )
    return True


@callback
def _async_normalise_entry(hass: HomeAssistant, entry: RTMConfigEntry) -> None:
    """Entries written before Task 5.3 (already 1.2, so not migrated): the house scenario
    moves from the data to the options, and a stored ``max_preheat_minutes`` equal to the
    radiator default (360, the old form's pre-filled value) is dropped on a non-floor zone,
    so the cap follows the emitter type. A 360 on a floor zone is a real choice: kept."""
    data, options = dict(entry.data), dict(entry.options)
    if CONF_HOUSE_SCENARIO in data:
        scenario = data.pop(CONF_HOUSE_SCENARIO)
        options.setdefault(CONF_HOUSE_SCENARIO, scenario or DEFAULT_HOUSE_SCENARIO)
    if (
        options.get(CONF_MAX_PREHEAT_MINUTES) == DEFAULT_MAX_PREHEAT_MINUTES
        and data.get(CONF_EMITTER_TYPE) != EMITTER_FLOOR
    ):
        options.pop(CONF_MAX_PREHEAT_MINUTES)
    if data != entry.data or options != entry.options:
        hass.config_entries.async_update_entry(entry, data=data, options=options)


async def async_setup_entry(hass: HomeAssistant, entry: RTMConfigEntry) -> bool:
    """Set up one zone (a zone imported from ``room_thermal_model`` takes over the old
    zone's stores, device and entities first)."""
    await async_adopt_legacy(hass, entry)
    _async_normalise_entry(hass, entry)
    coordinator = RTMCoordinator(hass, entry)
    await coordinator.async_config_entry_first_refresh()
    entry.runtime_data = coordinator
    try:
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except BaseException:
        async_get_registry(hass).unregister(entry.entry_id)
        raise
    async_get_registry(hass).register(coordinator)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: RTMConfigEntry) -> bool:
    """Unload a zone and persist its model."""
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded:
        async_get_registry(hass).unregister(entry.entry_id)
        await entry.runtime_data.async_unload()
    return unloaded


async def async_remove_entry(hass: HomeAssistant, entry: RTMConfigEntry) -> None:
    """Delete the stores of the zone (main, archive, v1 backup) when it is removed."""
    async_delete_zone_issues(hass, entry.entry_id)
    await RTMStorage(hass, entry.entry_id).async_remove()
