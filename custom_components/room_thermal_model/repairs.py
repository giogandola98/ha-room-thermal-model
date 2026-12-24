"""Repair issues of a zone (spec §3.7 "Repairs").

Kept from v0.5: ``setpoint_below_current`` (coordinator). Phase 4:
``storage_newer_version`` (coordinator setup). Task 5.4: ``input_missing`` (one issue per
input entity gone from the entity registry) and ``heat_signal_never_on`` (14 days of the
heating season without the heat signal on). Task 7.1: ``outdoor_sun_exposure`` (the
outdoor sensor reads the sun, informational: the ``auto`` outdoor mode corrects it).
None is fixable from the UI: every issue says what to change and goes away by itself
once the cause is gone.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import issue_registry as ir

from .const import (
    DOMAIN,
    ISSUE_HEAT_SIGNAL_NEVER_ON,
    ISSUE_INPUT_MISSING,
    ISSUE_OUTDOOR_SUN_EXPOSURE,
    ISSUE_SETPOINT_BELOW_CURRENT,
    ISSUE_STORAGE_NEWER_VERSION,
)
from .rtm_core.outdoor import OutdoorCalibration


def input_issue_id(entry_id: str, entity_id: str) -> str:
    """One issue per zone and input."""
    return f"{ISSUE_INPUT_MISSING}_{entry_id}_{entity_id}"


def heat_signal_issue_id(entry_id: str) -> str:
    return f"{ISSUE_HEAT_SIGNAL_NEVER_ON}_{entry_id}"


def sun_exposure_issue_id(entry_id: str) -> str:
    return f"{ISSUE_OUTDOOR_SUN_EXPOSURE}_{entry_id}"


def _zone_issue_ids(hass: HomeAssistant, prefix: str) -> list[str]:
    return [
        issue_id
        for (domain, issue_id) in ir.async_get(hass).issues
        if domain == DOMAIN and issue_id.startswith(prefix)
    ]


@callback
def async_update_input_issues(
    hass: HomeAssistant, entry_id: str, zone: str, missing: Iterable[str]
) -> None:
    """Exactly the issues of ``missing``: new ones created, the others of this zone
    (an input back, or no longer configured) deleted. Creating an existing issue again
    only updates it, so repeated updates never duplicate one."""
    prefix = f"{ISSUE_INPUT_MISSING}_{entry_id}_"
    wanted = {input_issue_id(entry_id, e): e for e in missing}
    for issue_id in _zone_issue_ids(hass, prefix):
        if issue_id not in wanted:
            ir.async_delete_issue(hass, DOMAIN, issue_id)
    for issue_id, entity_id in wanted.items():
        ir.async_create_issue(
            hass,
            DOMAIN,
            issue_id,
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=ISSUE_INPUT_MISSING,
            translation_placeholders={"zone": zone, "entity": entity_id},
        )


@callback
def async_update_heat_signal_issue(
    hass: HomeAssistant, entry_id: str, zone: str, check: dict[str, Any] | None
) -> None:
    """Raise ``heat_signal_never_on`` while the check says so, delete it otherwise."""
    issue_id = heat_signal_issue_id(entry_id)
    if check is None or not check.get("never_on"):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=ISSUE_HEAT_SIGNAL_NEVER_ON,
        translation_placeholders={"zone": zone, "days": str(int(check.get("cold_days", 0)))},
    )


@callback
def async_update_sun_exposure_issue(
    hass: HomeAssistant, entry_id: str, zone: str, cal: OutdoorCalibration | None
) -> None:
    """Raise ``outdoor_sun_exposure`` (with the episode's largest sun excess) while the
    calibration's exposure episode lasts (:attr:`OutdoorCalibration.sun_issue`: raised
    with the exposure, cleared after 3 days in a row below the release level), delete it
    otherwise (``cal`` None: no outdoor sensor). Within an episode the issue is only
    updated, never deleted and recreated, so one the user ignored stays ignored."""
    issue_id = sun_exposure_issue_id(entry_id)
    excess = cal.issue_excess_k if cal is not None else None
    if cal is None or not cal.sun_issue or excess is None:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=ISSUE_OUTDOOR_SUN_EXPOSURE,
        translation_placeholders={"zone": zone, "excess": f"{excess:.1f}"},
    )


@callback
def async_delete_zone_issues(hass: HomeAssistant, entry_id: str) -> None:
    """Every issue of a removed zone."""
    for issue_id in (
        f"{ISSUE_STORAGE_NEWER_VERSION}_{entry_id}",
        f"{ISSUE_SETPOINT_BELOW_CURRENT}_{entry_id}",
        heat_signal_issue_id(entry_id),
        sun_exposure_issue_id(entry_id),
        *_zone_issue_ids(hass, f"{ISSUE_INPUT_MISSING}_{entry_id}_"),
    ):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
