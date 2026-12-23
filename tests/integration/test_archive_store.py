"""On-disk format of the archive store (Phase 4 review I3, M2, M4).

The store document is ``{"schema": 1, "format": 2, "archive": base64(zlib(compact
JSON of HourlyArchive.to_dict()))}``; ``format`` absent = the plain dict (development
builds only: 0.6.0b0 never shipped with it).
"""

from __future__ import annotations

import base64
import json
import zlib
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import json as json_helper

from custom_components.room_thermal_model.rtm_core import synthetic as syn
from custom_components.room_thermal_model.rtm_core.archive import HourlyArchive
from custom_components.room_thermal_model.rtm_core.types import HourRow
from custom_components.room_thermal_model.storage import (
    RTMStorage,
    StorageNewerVersionError,
    decode_archive_doc,
    encode_archive_doc,
)

ENTRY = "01TESTARCHIVESTORE000000000"
KEY = f"room_thermal_model.{ENTRY}"


def two_years() -> HourlyArchive:
    cols = syn.seasonal_archive(syn.radiator_room(), days=730, end_ts=1_767_225_600)
    a = HourlyArchive()
    for i in range(len(cols["ts"])):
        kw: dict[str, Any] = {}
        for f in HourRow._fields:
            if f not in cols:
                continue
            v = cols[f][i]
            if f in ("ts", "valid_min", "flags"):
                kw[f] = int(v)
            else:
                v = float(v)
                kw[f] = None if v != v else v
        a.append(HourRow(**kw))
    return a


def test_two_years_fit_in_one_megabyte_on_disk() -> None:
    """Spec §3.8: the archive store stays ≤ 1 MB for 730 days (as HA's Store writes it)."""
    a = two_years()
    assert len(a) >= 730 * 24 - 1
    doc = encode_archive_doc({"schema": 1, "archive": a.to_dict()})
    _, data = json_helper.prepare_save_json(
        {"version": 1, "minor_version": 1, "key": f"{KEY}.archive", "data": doc}
    )
    assert len(data) <= 1_000_000
    assert doc["format"] == 2 and isinstance(doc["archive"], str)
    back = decode_archive_doc(doc)
    assert back["archive"] == a.to_dict()


def test_plain_development_documents_still_read() -> None:
    a = two_years()
    plain = {"schema": 1, "archive": a.to_dict()}
    assert decode_archive_doc(plain) == plain


def _stored(doc: dict[str, Any]) -> dict[str, Any]:
    return {"version": 1, "minor_version": 1, "key": f"{KEY}.archive", "data": doc}


def _main() -> dict[str, Any]:
    return {
        "version": 2,
        "minor_version": 1,
        "key": KEY,
        "data": {"schema": 2, "model": None, "bootstrapped": False},
    }


@pytest.mark.parametrize(
    "doc",
    [
        {"schema": 1, "format": 3, "archive": "AAAA"},  # newer payload format
        {"schema": 1, "archive": {"version": 2, "ts": []}},  # newer archive version
    ],
)
async def test_a_newer_archive_payload_is_refused(
    hass: HomeAssistant, hass_storage: dict[str, Any], doc: dict[str, Any]
) -> None:
    """Review M2: a newer inner format or archive version is a downgrade, not
    corruption: refused (repair issue upstream), never overwritten."""
    hass_storage[KEY] = _main()
    hass_storage[f"{KEY}.archive"] = _stored(doc)
    with pytest.raises(StorageNewerVersionError):
        await RTMStorage(hass, ENTRY).async_load()


async def test_a_corrupt_archive_is_dropped_with_a_warning(
    hass: HomeAssistant, hass_storage: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    hass_storage[KEY] = _main()
    bad = base64.b64encode(zlib.compress(b"{not json")).decode()
    hass_storage[f"{KEY}.archive"] = _stored({"schema": 1, "format": 2, "archive": bad})
    _, archive = await RTMStorage(hass, ENTRY).async_load()
    assert archive is None
    assert any(r.levelname == "WARNING" and "archive" in r.getMessage() for r in caplog.records)


async def test_the_archive_store_is_written_compressed_and_atomically(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """Review M4: atomic writes; I3: the written payload is the compressed one."""
    st = RTMStorage(hass, ENTRY)
    assert st._archive._atomic_writes
    a = two_years()
    await st.async_save_archive({"schema": 1, "archive": a.to_dict()})
    written = hass_storage[f"{KEY}.archive"]["data"]
    assert written["format"] == 2
    payload = json.loads(zlib.decompress(base64.b64decode(written["archive"])))
    assert payload == a.to_dict()
