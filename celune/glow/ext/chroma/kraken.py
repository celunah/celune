# SPDX-License-Identifier: Apache-2.0
"""Exact-collection direct HID driver for the Razer Kraken V4."""

from __future__ import annotations

import time
import importlib
import contextlib
from typing import Union, Optional, Protocol, cast
from collections.abc import Mapping

from ....typing.common import RGB

VID = 0x1532
PID = 0x056C
USAGE_PAGE = 0xFF14
USAGE = 1
REPORT_ID = 0x02
REPORT_BYTES = 64
ZONE_COUNT = 9
MAX_UPDATE_HZ = 5.0
HEADER = bytes.fromhex("020060000000210f03800000000008")
TAIL = bytes(22)


class HidDevice(Protocol):
    """Minimal hidapi handle used by this driver."""

    def open_path(self, path: Union[bytes, str]) -> None:
        """Open one enumerated collection path."""

    def write(self, data: bytes) -> int:
        """Write one complete HID output report."""

    def close(self) -> None:
        """Close this HID handle."""


class HidApi(Protocol):
    """Minimal injectable hidapi surface for the Kraken adapter."""

    def enumerate(self, vendor_id: int, product_id: int) -> list[dict[str, object]]:
        """Enumerate devices matching a VID/PID pair."""

    def device(self) -> HidDevice:
        """Create a HID handle."""


def validate_rgb(rgb: RGB) -> RGB:
    """Validate byte-valued RGB channels before encoding a report."""
    if len(rgb) != 3 or any(
        not isinstance(channel, int)
        or isinstance(channel, bool)
        or not 0 <= channel <= 255
        for channel in rgb
    ):
        raise ValueError("RGB channels must be integers from 0 to 255")
    return rgb


def fix_color_rendering(rgb: RGB) -> RGB:
    """Apply the measured one-anchor Kraken V4 lavender correction."""
    validate_rgb(rgb)
    red, green, blue = rgb
    scaled = [red * (163 / 206), green * (107 / 186), float(blue)]
    peak = max(scaled)
    scale = min(1.0, 255.0 / peak) if peak else 1.0
    return (
        round(max(0.0, min(255.0, scaled[0] * scale))),
        round(max(0.0, min(255.0, scaled[1] * scale))),
        round(max(0.0, min(255.0, scaled[2] * scale))),
    )


def encode_frame(rgb: RGB) -> bytes:
    """Encode one verified 64-byte uniform-color report."""
    validate_rgb(rgb)
    packet = HEADER + bytes(rgb) * ZONE_COUNT + TAIL
    if len(packet) != REPORT_BYTES:
        raise ValueError("Kraken HID report has an invalid length")
    return packet


def is_lighting_collection(record: Mapping[str, object]) -> bool:
    """Match only MI_05 Col04 with vendor usage 0xFF14:1."""
    path = record.get("path")
    usage_page = record.get("usage_page")
    usage = record.get("usage")
    if not isinstance(path, (bytes, str)):
        return False

    path_text = (
        path.decode("ascii", errors="ignore") if isinstance(path, bytes) else path
    )
    normalized_path = path_text.upper()
    return (
        "&MI_05&COL04" in normalized_path
        and usage_page == USAGE_PAGE
        and usage == USAGE
    )


class KrakenV4Driver:
    """Stream conservatively to only the verified Kraken lighting collection."""

    name = "razer-kraken-v4"
    supports_realtime = True
    supports_low_rate_updates = False

    def __init__(self, hid_api: Optional[HidApi] = None) -> None:
        """Create a lazy HID adapter.

        Args:
            hid_api: Optional hidapi-compatible implementation for tests.
        """
        self._hid_api = hid_api
        self._handle: Optional[HidDevice] = None
        self._last_rgb: Optional[RGB] = None
        self._last_write_at: Optional[float] = None

    @property
    def connected(self) -> bool:
        """Return whether the exact Kraken HID collection is open."""
        return self._handle is not None

    def connect(self) -> bool:
        """Open exactly one matching MI_05 Col04 collection, if present."""
        if self._handle is not None:
            return True

        try:
            if self._hid_api is None:
                hid_api = cast(HidApi, importlib.import_module("hid"))
            else:
                hid_api = self._hid_api
            matches = [
                record
                for record in hid_api.enumerate(VID, PID)
                if is_lighting_collection(record)
            ]
            if len(matches) != 1:
                return False
            path = matches[0].get("path")
            if not isinstance(path, (bytes, str)):
                return False
            handle = hid_api.device()
            handle.open_path(path)
            self._handle = handle
            self._last_rgb = None
            self._last_write_at = None
        except Exception:
            self.disconnect()
            return False
        return True

    def set_color(self, rgb: RGB) -> bool:
        """Write a corrected report at no more than five frames per second.

        Black is permitted immediately so shutdown can turn off the device even
        directly after a throttled color update.
        """
        if self._handle is None:
            return False

        corrected = fix_color_rendering(validate_rgb(rgb))
        if corrected == self._last_rgb:
            return False

        now = time.monotonic()
        min_interval = 1.0 / MAX_UPDATE_HZ
        if (
            corrected != (0, 0, 0)
            and self._last_write_at is not None
            and now - self._last_write_at < min_interval
        ):
            return False

        try:
            packet = encode_frame(corrected)
            written = self._handle.write(packet)
            if written != REPORT_BYTES:
                raise OSError(
                    f"Kraken HID write returned {written}, expected {REPORT_BYTES}"
                )
        except Exception:
            self.disconnect()
            return False

        self._last_rgb = corrected
        self._last_write_at = now
        return True

    def disconnect(self) -> None:
        """Release the Kraken handle and clear deduplication state."""
        handle = self._handle
        self._handle = None
        self._last_rgb = None
        self._last_write_at = None
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.close()
