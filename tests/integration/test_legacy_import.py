"""1.0 domain change: the zones of ``room_thermal_model`` are imported at the first start
(no bridge release). The new zone keeps the title, data, options, entity ids, device and
learnt data; the old entry, its stores and its registry links are gone."""

from __future__ import annotations

import copy
from typing import Any

from freezegun.api import FrozenDateTimeFactory
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.roomcast.const import (
    CONF_ARRIVAL_SENSOR,
    CONF_CLIMATE,
    CONF_EMITTER_TYPE,
    CONF_HOUSE_SCENARIO,
    CONF_OUTDOOR_SENSOR,
    CONF_TARGET_MODE,
    CONF_TARGET_TEMPERATURE,
    CONF_ZONE_NAME,
    DEFAULT_EMITTER_TYPE,
    DEFAULT_HOUSE_SCENARIO,
    DOMAIN,
)
from custom_components.roomcast.legacy import CONF_LEGACY_ENTRY_ID, LEGACY_DOMAIN

from .conftest import ARRIVAL, SLUG, ZONE
from .test_storage_migration import CLIMATE, NOW, OUTDOOR, V05_ENTITIES, fixture, set_states

OLD_ID = "0123456789abcdef0123456789abcdef"
PREHEAT = f"sensor.{SLUG}_preheat_minutes"


def _legacy_zone(
    hass: HomeAssistant, hass_storage: dict[str, Any], minor_version: int = 1
) -> MockConfigEntry:
    """A v0.5 zone of the old domain: entry 1.1, its store, device and entities."""
    old = MockConfigEntry(
        domain=LEGACY_DOMAIN,
        entry_id=OLD_ID,
        version=1,
        minor_version=minor_version,
        title=ZONE,
        unique_id=CLIMATE,
        data={
            CONF_ZONE_NAME: ZONE,
            CONF_CLIMATE: CLIMATE,
            CONF_OUTDOOR_SENSOR: OUTDOOR,
            CONF_ARRIVAL_SENSOR: ARRIVAL,
        },
        options={CONF_TARGET_MODE: "fixed", CONF_TARGET_TEMPERATURE: 20.5},
    )
    old.add_to_hass(hass)
    doc = copy.deepcopy(fixture(3, 4))
    doc["key"] = f"{LEGACY_DOMAIN}.{OLD_ID}"
    hass_storage[doc["key"]] = doc
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=OLD_ID, identifiers={(LEGACY_DOMAIN, OLD_ID)}, name=ZONE
    )
    ent_reg = er.async_get(hass)
    for platform, keys in V05_ENTITIES.items():
        for key in keys:
            ent_reg.async_get_or_create(
                platform,
                LEGACY_DOMAIN,
                f"{OLD_ID}_{key}",
                suggested_object_id=f"{SLUG}_{key}",
                config_entry=old,
                device_id=device.id,
            )
    return old


async def _start(hass: HomeAssistant) -> None:
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done(wait_background_tasks=True)


async def test_a_legacy_zone_is_imported_with_its_entities_device_and_data(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    old = _legacy_zone(hass, hass_storage)
    [device] = dr.async_entries_for_config_entry(dr.async_get(hass), OLD_ID)
    device_id = device.id

    await _start(hass)

    assert hass.config_entries.async_entries(LEGACY_DOMAIN) == []
    [entry] = hass.config_entries.async_entries(DOMAIN)
    assert entry.state is ConfigEntryState.LOADED
    assert entry.title == ZONE and entry.unique_id == CLIMATE
    assert CONF_LEGACY_ENTRY_ID not in entry.data
    assert entry.data[CONF_CLIMATE] == CLIMATE
    assert entry.data[CONF_EMITTER_TYPE] == DEFAULT_EMITTER_TYPE  # 1.1 → 1.2 on the way
    assert entry.options[CONF_TARGET_TEMPERATURE] == 20.5
    assert entry.options[CONF_HOUSE_SCENARIO] == DEFAULT_HOUSE_SCENARIO

    ent_reg = er.async_get(hass)
    for platform, keys in V05_ENTITIES.items():
        for key in keys:
            reg = ent_reg.async_get(f"{platform}.{SLUG}_{key}")
            assert reg is not None, key
            assert reg.platform == DOMAIN
            assert reg.config_entry_id == entry.entry_id
            assert reg.unique_id == f"{entry.entry_id}_{key}"
            assert reg.device_id == device_id
    assert not [e for e in ent_reg.entities.values() if e.entity_id.endswith("_2")]
    assert not [e for e in ent_reg.entities.values() if e.platform == LEGACY_DOMAIN]

    device = dr.async_get(hass).async_get(device_id)
    assert device.identifiers == {(DOMAIN, entry.entry_id)}
    assert dr.async_entries_for_config_entry(dr.async_get(hass), entry.entry_id) == [device]

    # the learnt model came along: a numeric preheat right away, as after a v0.5 upgrade
    assert hass.states.get(PREHEAT).state not in ("unknown", "unavailable")
    assert f"{DOMAIN}.{entry.entry_id}" in hass_storage
    assert f"{DOMAIN}.{entry.entry_id}.v1_backup" in hass_storage
    assert not [k for k in hass_storage if k.startswith(f"{LEGACY_DOMAIN}.")]
    assert old.entry_id not in {e.entry_id for e in hass.config_entries.async_entries()}


async def test_the_import_runs_once(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    _legacy_zone(hass, hass_storage)
    await _start(hass)
    [entry] = hass.config_entries.async_entries(DOMAIN)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert [e.entry_id for e in hass.config_entries.async_entries(DOMAIN)] == [entry.entry_id]
    assert hass.states.get(PREHEAT).state not in ("unknown", "unavailable")


async def test_an_existing_roomcast_zone_for_the_same_room_keeps_the_legacy_one(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """The user already added the room to Roomcast by hand: nothing is merged."""
    freezer.move_to(NOW)
    set_states(hass)
    _legacy_zone(hass, hass_storage)
    MockConfigEntry(
        domain=DOMAIN,
        title=ZONE,
        unique_id=CLIMATE,
        data={CONF_ZONE_NAME: ZONE, CONF_CLIMATE: CLIMATE},
        options={CONF_TARGET_MODE: "fixed", CONF_TARGET_TEMPERATURE: 20.5},
    ).add_to_hass(hass)
    await _start(hass)
    assert len(hass.config_entries.async_entries(DOMAIN)) == 1
    assert len(hass.config_entries.async_entries(LEGACY_DOMAIN)) == 1
    assert f"{LEGACY_DOMAIN}.{OLD_ID}" in hass_storage


async def test_a_legacy_zone_from_a_newer_release_is_not_imported(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to(NOW)
    set_states(hass)
    _legacy_zone(hass, hass_storage, minor_version=9)
    await _start(hass)
    assert hass.config_entries.async_entries(DOMAIN) == []
    assert len(hass.config_entries.async_entries(LEGACY_DOMAIN)) == 1


async def test_an_import_interrupted_after_the_old_entry_removal_finishes(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """The new entry still has the marker but the old entry is gone: the setup only
    cleans up (old stores) and drops the marker."""
    freezer.move_to(NOW)
    set_states(hass)
    doc = copy.deepcopy(fixture(3, 4))
    hass_storage[f"{LEGACY_DOMAIN}.{OLD_ID}"] = doc
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=ZONE,
        unique_id=CLIMATE,
        data={CONF_ZONE_NAME: ZONE, CONF_CLIMATE: CLIMATE, CONF_LEGACY_ENTRY_ID: OLD_ID},
        options={CONF_TARGET_MODE: "fixed", CONF_TARGET_TEMPERATURE: 20.5},
    )
    entry.add_to_hass(hass)
    await _start(hass)
    assert entry.state is ConfigEntryState.LOADED
    assert CONF_LEGACY_ENTRY_ID not in entry.data
    assert f"{LEGACY_DOMAIN}.{OLD_ID}" not in hass_storage


# ----- a real installation: nothing calls async_setup ---------------------------------
async def test_the_import_starts_from_the_config_flow_without_async_setup(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """After the update Home Assistant does not load Roomcast (no entry, no YAML key):
    the user opens Add integration → Roomcast and picks the import from the menu."""
    freezer.move_to(NOW)
    set_states(hass)
    _legacy_zone(hass, hass_storage)
    assert DOMAIN not in hass.config.components

    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": "user"})
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "legacy"
    assert result["menu_options"] == ["import_legacy", "new_zone"]
    assert result["description_placeholders"] == {"zones": ZONE}

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "import_legacy"}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "legacy_imported"
    assert result["description_placeholders"] == {"zones": ZONE}
    await hass.async_block_till_done(wait_background_tasks=True)

    assert hass.config_entries.async_entries(LEGACY_DOMAIN) == []
    [entry] = hass.config_entries.async_entries(DOMAIN)
    assert entry.state is ConfigEntryState.LOADED
    assert entry.title == ZONE and entry.unique_id == CLIMATE
    assert CONF_LEGACY_ENTRY_ID not in entry.data
    reg = er.async_get(hass).async_get(PREHEAT)
    assert reg is not None and reg.platform == DOMAIN
    assert reg.config_entry_id == entry.entry_id
    assert f"{LEGACY_DOMAIN}.{OLD_ID}" not in hass_storage
    assert f"{DOMAIN}.{entry.entry_id}" in hass_storage
    assert hass.states.get(PREHEAT) is not None


async def test_the_menu_offers_a_new_zone_instead(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    _legacy_zone(hass, hass_storage)
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": "user"})
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "new_zone"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"


async def test_without_legacy_zones_the_flow_asks_for_the_room(hass: HomeAssistant) -> None:
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": "user"})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
