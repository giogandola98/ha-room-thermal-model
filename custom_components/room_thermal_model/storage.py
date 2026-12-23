"""Persistent storage of a zone: two Store files and the v0.5 backup (spec §3.8).

* ``room_thermal_model.<entry_id>`` — main store **2.1**, small, saved as before::

    {
      "schema": 2,
      "model": {...},              # ZoneModel.to_dict() without "archive", or null
      "last_fit": "2026-...",      # ISO timestamp of the last successful fit or null
      "bootstrapped": true,        # recorder history already merged once
      "inputs": ["climate...", ...] # sorted sample entities the model was learnt from
      "history_merged": 2,         # version of the last one-off recorder re-merge
      "latch": {...} | null,       # latched preheat_now
      "backfill_end_ts": 1.7e9 | null, # statistics back-fill pending (null once done)
      "v1_backup_at": "2026-..." | null, # when the v1 backup was written
      "backup_ok_hours": 0 | null  # successful hourly runs since; the backup goes at 720
    }

* ``room_thermal_model.<entry_id>.archive`` — archive store **1.1**:
  ``{"schema": 1, "archive": HourlyArchive.to_dict()}``, saved at most hourly (delayed)
  and on stop;
* ``room_thermal_model.<entry_id>.v1_backup`` — the untouched v0.5 document (store 1.x),
  written once by the upgrade.

Every file is read with a read-only reader that accepts any version (so a load never
rewrites a file, and never waits for another load: HA bounds concurrent loads).
Upgrade (main store 1.x met by this code, :func:`rtm_core.migrate.upgrade_store_v1`):
the backup is written first, then the archive store, then the main store 2.1; a crash
in between migrates the same document again with the same result.

Downgrade guard (Review Focus 5): a main or archive store of a newer major, or a model
state newer than this code knows, raises :class:`StorageNewerVersionError` before
anything is written; the caller fails the setup with a repair issue.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import (
    ARCHIVE_SAVE_DELAY_SECONDS,
    ARCHIVE_STORAGE_MINOR_VERSION,
    ARCHIVE_STORAGE_VERSION,
    DOMAIN,
    SAVE_DELAY_SECONDS,
    STORAGE_MINOR_VERSION,
    STORAGE_VERSION,
)
from .rtm_core.migrate import (
    MAIN_SCHEMA,
    UnsupportedStateError,
    check_state_version,
    upgrade_store_v1,
)

try:  # recent cores refuse a newer major before the migrate func is called
    from homeassistant.exceptions import UnsupportedStorageVersionError
except ImportError:  # pragma: no cover - older cores: the migrate funcs refuse it

    class UnsupportedStorageVersionError(Exception):  # type: ignore[no-redef]
        """Placeholder: never raised by this core."""


_LOGGER = logging.getLogger(__name__)

STORAGE_SCHEMA = MAIN_SCHEMA
ARCHIVE_SCHEMA = 1

type StoredData = dict[str, Any]


class StorageNewerVersionError(Exception):
    """A store of this zone was written by a newer release (downgrade): it must not be
    read as, or overwritten with, this release's data."""

    def __init__(self, key: str, detail: str) -> None:
        super().__init__(f"{key}: {detail}")
        self.key = key
        self.detail = detail


def empty_document() -> StoredData:
    """Main document used when nothing is stored yet."""
    return {
        "schema": STORAGE_SCHEMA,
        "model": None,
        "last_fit": None,
        "bootstrapped": False,
        "inputs": None,
        "history_merged": 0,
        "latch": None,
        "backfill_end_ts": None,
        "v1_backup_at": None,
        "backup_ok_hours": None,
    }


class _Reader(Store[StoredData]):
    """Read-only access to a store file of any version: ``loaded`` is the
    ``(major, minor)`` of the file read (the reader's own when nothing had to be
    migrated). Read-only, so HA's Store never rewrites the file after a load."""

    def __init__(self, hass: HomeAssistant, key: str, version: int, minor: int) -> None:
        try:
            super().__init__(
                hass,
                version,
                key,
                minor_version=minor,
                read_only=True,
                max_readable_version=1 << 30,
            )
        except TypeError:  # pragma: no cover - cores without max_readable_version
            super().__init__(hass, version, key, minor_version=minor, read_only=True)
        self.loaded = (version, minor)

    async def _async_migrate_func(
        self, old_major_version: int, old_minor_version: int, old_data: StoredData
    ) -> StoredData:
        self.loaded = (old_major_version, old_minor_version)
        return old_data


class _Writer(Store[StoredData]):
    """Writes a store; never used to load (the reader does)."""

    async def _async_migrate_func(
        self, old_major_version: int, old_minor_version: int, old_data: StoredData
    ) -> StoredData:  # pragma: no cover - never loaded
        raise StorageNewerVersionError(self.key, "the writer does not load")


def _check_model(key: str, data: Any) -> None:
    if not isinstance(data, dict):
        return
    try:
        check_state_version(data.get("model"))
    except UnsupportedStateError as err:
        raise StorageNewerVersionError(key, str(err)) from err


class RTMStorage:
    """The stores of one zone."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Initialize the storage for one zone."""
        self.hass = hass
        key = f"{DOMAIN}.{entry_id}"
        self.key = key
        self.archive_key = f"{key}.archive"
        self.backup_key = f"{key}.v1_backup"
        self._store = _Writer(hass, STORAGE_VERSION, key, minor_version=STORAGE_MINOR_VERSION)
        self._archive = _Writer(
            hass,
            ARCHIVE_STORAGE_VERSION,
            self.archive_key,
            minor_version=ARCHIVE_STORAGE_MINOR_VERSION,
        )

    async def _async_read(
        self, key: str, version: int, minor: int
    ) -> tuple[StoredData | None, tuple[int, int]]:
        reader = _Reader(self.hass, key, version, minor)
        try:
            data = await reader.async_load()
        except UnsupportedStorageVersionError as err:  # pragma: no cover - not with the reader
            raise StorageNewerVersionError(key, str(err)) from err
        return data, reader.loaded

    async def _async_read_archive(self) -> StoredData | None:
        data, (major, _) = await self._async_read(
            self.archive_key, ARCHIVE_STORAGE_VERSION, ARCHIVE_STORAGE_MINOR_VERSION
        )
        if data is not None and major > ARCHIVE_STORAGE_VERSION:
            raise StorageNewerVersionError(self.archive_key, f"store version {major}")
        return data

    async def _async_upgrade_v1(self, minor: int, data: StoredData | None) -> StoredData | None:
        """Main store 1.x → 2.1, or no main store at all (``data`` ``None``) with a v1
        backup (the zone comes back from the backup): write the backup (unless the
        existing one is kept), the archive store, then the main store; return the main
        document (``None``: no main store and no backup, a new zone)."""
        doc = (
            None
            if data is None
            else {"version": 1, "minor_version": minor, "key": self.key, "data": data}
        )
        backup, (b_major, b_minor) = await self._async_read(self.backup_key, 1, 1)
        backup_doc = (
            {"version": b_major, "minor_version": b_minor, "key": self.key, "data": backup}
            if backup is not None
            else None
        )
        if doc is None and (b_major != 1 or not isinstance(backup, dict)):
            return None
        archive = await self._async_read_archive()
        try:
            # CPU work (0.1-0.5 s for 30-90 days of 5-minute grid): never on the loop
            main, archive_doc, new_backup = await self.hass.async_add_executor_job(
                upgrade_store_v1, doc, backup_doc, archive
            )
        except UnsupportedStateError as err:
            raise StorageNewerVersionError(self.key, str(err)) from err
        if new_backup is not None:
            writer = _Writer(self.hass, 1, self.backup_key, minor_version=minor, atomic_writes=True)
            await writer.async_save(new_backup["data"])
        await self._archive.async_save(archive_doc)
        main["v1_backup_at"] = dt_util.utcnow().isoformat()
        main["backup_ok_hours"] = 0  # successful hourly runs since the upgrade
        await self._store.async_save(main)
        _LOGGER.info(
            "Store of %s upgraded from 1.%s to %s.%s (data from the %s; backup %s)",
            self.key,
            minor,
            STORAGE_VERSION,
            STORAGE_MINOR_VERSION,
            "main store" if doc is not None and new_backup is not None else "backup",
            self.backup_key,
        )
        return main

    async def async_load(self) -> tuple[StoredData, dict[str, Any] | None]:
        """``(main document, archive document or None)``; a v0.5 main store is upgraded
        first.

        Raises :class:`StorageNewerVersionError` when a store was written by a newer
        release (a newer major, or a model state version this code does not know); no
        file is written then.
        """
        data, (major, minor) = await self._async_read(
            self.key, STORAGE_VERSION, STORAGE_MINOR_VERSION
        )
        if data is not None and major > STORAGE_VERSION:
            raise StorageNewerVersionError(self.key, f"store version {major}")
        if data is not None:
            _check_model(self.key, data)  # also a newer 2.x minor
        archive = await self._async_read_archive()
        if data is None or major < STORAGE_VERSION:
            upgraded = await self._async_upgrade_v1(minor, data)
            if upgraded is not None:
                data = upgraded
                archive = await self._async_read_archive()
        document = empty_document()
        if isinstance(data, dict):
            document.update(data)
        if not isinstance(archive, dict) or not isinstance(archive.get("archive"), dict):
            archive = None
        return document, archive

    def async_schedule_save(
        self, data_func: Callable[[], StoredData], delay: float = SAVE_DELAY_SECONDS
    ) -> None:
        """Delayed save of the main store (Store also flushes it on HA's final write)."""
        self._store.async_delay_save(data_func, delay)

    async def async_save(self, data: StoredData) -> None:
        """Save the main store now."""
        await self._store.async_save(data)

    def async_schedule_save_archive(
        self, data_func: Callable[[], StoredData], delay: float = ARCHIVE_SAVE_DELAY_SECONDS
    ) -> None:
        """Delayed save of the archive store (flushed on HA's final write too)."""
        self._archive.async_delay_save(data_func, delay)

    async def async_save_archive(self, data: StoredData) -> None:
        """Save the archive store now."""
        await self._archive.async_save(data)

    async def async_remove_backup(self) -> None:
        """Delete the v1 backup."""
        await _Writer(self.hass, 1, self.backup_key).async_remove()

    async def async_remove(self) -> None:
        """Delete every store of the zone."""
        await self._store.async_remove()
        await self._archive.async_remove()
        await self.async_remove_backup()
