"""Import of the zones of the former integration domain ``room_thermal_model`` (< 1.0).

Roomcast 1.0 moved from the domain ``room_thermal_model`` to ``roomcast``. There is no
bridge release. Home Assistant does not load a custom integration that has no config
entry and no YAML key, so nothing of Roomcast runs on its own after the update: the
import starts from the config flow (Add integration → Roomcast offers "Import my Room
Thermal Model zones" while old zones exist, :func:`async_import_legacy`), and also from
``async_setup`` (``roomcast:`` in YAML, or once any Roomcast zone exists).

1. One import flow per old config entry (``source`` import) creates the new entry with
   the same title, data, options and unique id, and the old entry id under
   :data:`CONF_LEGACY_ENTRY_ID` in its data.
2. :func:`async_adopt_legacy` (first thing in ``async_setup_entry``, before any entity
   exists) unloads the old entry if it is loaded, copies its stores (main, archive, v1
   backup), moves its device and entities to the new entry (same entity ids, so history,
   long-term statistics, customisations and automations keep working), removes the old
   entry and its stores, and finally drops the marker from the new entry's data.

Every step is idempotent: an interrupted import resumes at the next start.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from homeassistant.config_entries import SOURCE_IMPORT, ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.storage import Store

from .const import DOMAIN
from .storage import _Reader

_LOGGER = logging.getLogger(__name__)

LEGACY_DOMAIN = "room_thermal_model"
CONF_LEGACY_ENTRY_ID = "legacy_entry_id"
_STORE_SUFFIXES = ("", ".archive", ".v1_backup")
_MOVE_DEVICE = (
    "new_config_entry_id" in inspect.signature(dr.DeviceRegistry.async_update_device).parameters
)


def legacy_entries(hass: HomeAssistant) -> list[ConfigEntry]:
    """The zones of the former domain still to import."""
    return hass.config_entries.async_entries(LEGACY_DOMAIN)


async def async_import_legacy(hass: HomeAssistant) -> list[str]:
    """Import every zone of the former domain now (one import flow each, awaited); the
    titles of those that have a Roomcast zone afterwards. One failing does not stop the
    others."""
    done: list[str] = []
    for old in legacy_entries(hass):
        try:
            result = await hass.config_entries.flow.async_init(
                DOMAIN,
                context={"source": SOURCE_IMPORT},
                data={CONF_LEGACY_ENTRY_ID: old.entry_id},
            )
        except Exception:
            _LOGGER.exception("Could not import %s from %s", old.title, LEGACY_DOMAIN)
            continue
        # already_configured: another import flow (async_setup) created it first
        if result.get("type") is FlowResultType.CREATE_ENTRY or (
            result.get("reason") == "already_configured"
        ):
            done.append(old.title)
    return done


def async_start_legacy_import(hass: HomeAssistant) -> None:
    """Start one import flow per zone of the former domain."""
    for old in legacy_entries(hass):
        hass.async_create_task(
            hass.config_entries.flow.async_init(
                DOMAIN,
                context={"source": SOURCE_IMPORT},
                data={CONF_LEGACY_ENTRY_ID: old.entry_id},
            ),
            f"{DOMAIN}_legacy_import",
        )


def legacy_entry(hass: HomeAssistant, entry_id: str) -> ConfigEntry | None:
    """The old config entry ``entry_id``, if it still exists."""
    old = hass.config_entries.async_get_entry(entry_id)
    return old if old is not None and old.domain == LEGACY_DOMAIN else None


async def _async_copy_stores(hass: HomeAssistant, old_id: str, new_id: str) -> None:
    """Copy the old zone's store files to the new keys, versions unchanged (the new
    entry's storage upgrades them as usual when it loads)."""
    for suffix in _STORE_SUFFIXES:
        # version 1.0 never occurs in a file (Store writes minor 1 at least), so the
        # reader always goes through its migrate hook and records the file's version
        reader = _Reader(hass, f"{LEGACY_DOMAIN}.{old_id}{suffix}", 1, 0)
        data = await reader.async_load()
        if data is None:
            continue
        major, minor = reader.loaded
        await Store(hass, major, f"{DOMAIN}.{new_id}{suffix}", minor_version=minor).async_save(data)


async def _async_remove_old_stores(hass: HomeAssistant, old_id: str) -> None:
    for suffix in _STORE_SUFFIXES:
        await Store(hass, 1, f"{LEGACY_DOMAIN}.{old_id}{suffix}").async_remove()


def _move_registries(hass: HomeAssistant, old_id: str, new_id: str) -> None:
    """The old entry's devices and entities now belong to the new entry, with the new
    domain in their identifiers and unique ids; entity ids and device ids are kept."""
    dev_reg = dr.async_get(hass)
    ent_reg = er.async_get(hass)
    for device in dr.async_entries_for_config_entry(dev_reg, old_id):
        identifiers = {
            (DOMAIN, ident) if domain == LEGACY_DOMAIN else (domain, ident)
            for domain, ident in device.identifiers
        }
        identifiers = {
            (DOMAIN, new_id) if pair == (DOMAIN, old_id) else pair for pair in identifiers
        }
        if _MOVE_DEVICE:  # a device belongs to one config entry (newer cores)
            dev_reg.async_update_device(
                device.id, new_config_entry_id=new_id, new_identifiers=identifiers
            )
        else:  # pragma: no cover - cores before the single-entry devices
            dev_reg.async_update_device(
                device.id, add_config_entry_id=new_id, new_identifiers=identifiers
            )
    for entity in er.async_entries_for_config_entry(ent_reg, old_id):
        if entity.platform != LEGACY_DOMAIN:
            continue
        unique_id = entity.unique_id
        if unique_id.startswith(f"{old_id}_"):
            unique_id = f"{new_id}_{unique_id.removeprefix(f'{old_id}_')}"
        clash = ent_reg.async_get_entity_id(entity.domain, DOMAIN, unique_id)
        if clash is not None and clash != entity.entity_id:
            _LOGGER.warning(
                "Not importing %s: %s already has its unique id", entity.entity_id, clash
            )
            continue
        ent_reg.async_update_entity_platform(
            entity.entity_id, DOMAIN, new_config_entry_id=new_id, new_unique_id=unique_id
        )
    if not _MOVE_DEVICE:  # pragma: no cover - cores before the single-entry devices
        for device in dr.async_entries_for_config_entry(dev_reg, new_id):
            if old_id in device.config_entries:
                dev_reg.async_update_device(device.id, remove_config_entry_id=old_id)


def _remove_old_issues(hass: HomeAssistant, old_id: str) -> None:
    issues = ir.async_get(hass)
    for domain, issue_id in list(issues.issues):
        if domain == LEGACY_DOMAIN and old_id in issue_id:
            ir.async_delete_issue(hass, LEGACY_DOMAIN, issue_id)


async def async_adopt_legacy(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Take over the old zone named in ``entry``'s data (see the module docstring)."""
    old_id = entry.data.get(CONF_LEGACY_ENTRY_ID)
    if not old_id:
        return
    old = legacy_entry(hass, old_id)
    if old is not None:
        if old.state is ConfigEntryState.SETUP_IN_PROGRESS:
            raise ConfigEntryNotReady("the old room_thermal_model zone is still starting")
        if old.state is ConfigEntryState.LOADED and not await hass.config_entries.async_unload(
            old_id
        ):
            raise ConfigEntryNotReady("the old room_thermal_model zone did not unload")
        await _async_copy_stores(hass, old_id, entry.entry_id)
        _move_registries(hass, old_id, entry.entry_id)
        _remove_old_issues(hass, old_id)
        await hass.config_entries.async_remove(old_id)
        _LOGGER.info("Imported the zone %s from room_thermal_model", entry.title)
    # also when the old entry is already gone (an import interrupted after its removal)
    await _async_remove_old_stores(hass, old_id)
    data: dict[str, Any] = dict(entry.data)
    data.pop(CONF_LEGACY_ENTRY_ID, None)
    hass.config_entries.async_update_entry(entry, data=data)
