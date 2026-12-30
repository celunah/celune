# SPDX-License-Identifier: Apache-2.0
"""Profile codec and guarded live readback for the flash-backed Thor 660."""

from __future__ import annotations

import json
import time
import logging
import threading
from typing import Optional, Protocol
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Mapping

from ...typing.common import RGB

VID = 0x331A
PID = 0x5006
REPORT_BYTES = 64
BLOCK_COUNT = 18
PROFILE_BYTES = BLOCK_COUNT * REPORT_BYTES
KEY_COUNT = 144
KEY_BASE = 8 * REPORT_BYTES
ACTIVE_BASE = 17 * REPORT_BYTES


@dataclass(frozen=True)
class ThorCapture:
    """One captured, checksum-validated Thor profile transaction."""

    profile: bytes
    nonce: bytes
    replies: tuple[bytes, ...]


def validate_color(rgb: RGB) -> RGB:
    """Validate byte-valued RGB channels."""
    if len(rgb) != 3 or any(
        not isinstance(channel, int)
        or isinstance(channel, bool)
        or not 0 <= channel <= 255
        for channel in rgb
    ):
        raise ValueError("RGB channels must be integers from 0 to 255")
    return rgb


def is_lighting_collection(record: Mapping[str, object]) -> bool:
    """Match only the Thor VID/PID and MI_00 keyboard feature collection."""
    path = record.get("path")
    if not isinstance(path, (bytes, str)):
        return False
    path_text = (
        path.decode("ascii", errors="ignore") if isinstance(path, bytes) else path
    )
    normalized_path = path_text.upper()
    return (
        record.get("vendor_id") == VID
        and record.get("product_id") == PID
        and record.get("interface_number") == 0
        and "&MI_00" in normalized_path
        and record.get("usage_page") == 1
        and record.get("usage") == 6
    )


def fix_color_rendering(rgb: RGB) -> RGB:
    """Apply the proposed, still-provisional Thor 660 lavender correction."""
    validate_color(rgb)
    red, green, blue = rgb
    scaled = [red * (180 / 206), green * (176 / 186), float(blue)]
    peak = max(scaled)
    scale = min(1.0, 255.0 / peak) if peak else 1.0
    return (
        round(max(0.0, min(255.0, scaled[0] * scale))),
        round(max(0.0, min(255.0, scaled[1] * scale))),
        round(max(0.0, min(255.0, scaled[2] * scale))),
    )


def validate_profile(profile: bytes) -> None:
    """Reject profiles that do not match the observed 1.03 layout."""
    if len(profile) != PROFILE_BYTES:
        raise ValueError(f"Expected exactly {PROFILE_BYTES} lighting bytes")

    for position in range(KEY_BASE, ACTIVE_BASE, 4):
        if profile[position] != 0x80:
            raise ValueError(f"Unexpected per-key marker at {position}")

    for position in range(0, 5 * REPORT_BYTES, 16):
        record = profile[position : position + 16]
        if record == bytes(16):
            continue
        expected_mode = position // 16 + 1 if position < 304 else 0x80
        if record[0] != expected_mode or record[14:16] != b"\xaa\x55":
            raise ValueError("Unknown Thor mode record signature")

    active_record = profile[ACTIVE_BASE : ACTIVE_BASE + 16]
    if active_record[0] not in range(1, 21) and active_record[0] != 0x80:
        raise ValueError("Unknown active lighting record")
    if active_record[14:16] != b"\xaa\x55":
        raise ValueError("Missing active mode marker")


def encode_static_profile(profile: bytes, rgb: RGB) -> bytes:
    """Prepare a static color profile while retaining all unrelated bytes."""
    validate_profile(profile)
    validate_color(rgb)
    result = bytearray(profile)
    result[1:4] = bytes(rgb)
    result[ACTIVE_BASE : ACTIVE_BASE + 16] = result[:16]
    prepared = bytes(result)
    validate_profile(prepared)
    return prepared


def encode_per_key_profile(
    profile: bytes,
    updates: dict[int, RGB],
    custom_active: bytes,
) -> bytes:
    """Prepare selected custom-key colors without changing other profile data."""
    validate_profile(profile)
    if (
        len(custom_active) != 16
        or custom_active[0] != 0x80
        or custom_active[-2:] != b"\xaa\x55"
    ):
        raise ValueError("Use a verified custom-mode record from this hardware")

    result = bytearray(profile)
    for slot, rgb in updates.items():
        if (
            isinstance(slot, bool)
            or not isinstance(slot, int)
            or not 0 <= slot < KEY_COUNT
        ):
            raise ValueError("Thor key slot is outside the 144-entry table")
        offset = KEY_BASE + 4 * slot
        result[offset : offset + 4] = bytes((0x80, *validate_color(rgb)))
    result[ACTIVE_BASE : ACTIVE_BASE + 16] = custom_active
    prepared = bytes(result)
    validate_profile(prepared)
    return prepared


def profile_checksum(profile: bytes) -> int:
    """Return the observed additive 32-bit profile checksum."""
    validate_profile(profile)
    return sum(profile) & 0xFFFFFFFF


def challenge_value(nonce: bytes) -> int:
    """Calculate the challenge response verified across captured sessions."""
    if len(nonce) != REPORT_BYTES:
        raise ValueError("Thor handshake nonce must contain 64 bytes")
    fields = bytes(
        (
            (nonce[12] + nonce[3]) & 0xFF,
            (nonce[63] * 8) & 0xFF,
            (nonce[6] - nonce[13]) & 0xFF,
            nonce[36] & 0xA5,
        )
    )
    return int.from_bytes(fields, "big") ^ 0x54711688


def profile_packets(profile: bytes) -> list[bytes]:
    """Split one validated profile into the captured 18 reports."""
    validate_profile(profile)
    return [
        profile[offset : offset + REPORT_BYTES]
        for offset in range(0, len(profile), REPORT_BYTES)
    ]


def captured_profiles(path: Path) -> list[ThorCapture]:
    """Parse captured profile transfers and validate their replies/checksums."""
    groups: list[list[dict[str, object]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError("Thor capture records must be JSON objects")
        hex_value = row.get("hex")
        if not isinstance(hex_value, str):
            raise TypeError("Thor capture record hex field must be a string")
        kind = row.get("kind", "set")
        raw = bytes.fromhex(hex_value)
        if kind == "set" and raw.startswith(b"\x04\xab"):
            groups.append([])
        if groups:
            groups[-1].append(row)

    result: list[ThorCapture] = []
    for group in groups:
        output = [
            bytes.fromhex(row["hex"])
            for row in group
            if row.get("kind", "set") == "set" and isinstance(row.get("hex"), str)
        ]
        replies = [
            bytes.fromhex(row["hex"])
            for row in group
            if row.get("kind") == "get" and isinstance(row.get("hex"), str)
        ]
        start = next(
            (
                index
                for index, packet in enumerate(output)
                if packet.startswith(b"\x04\x13")
            ),
            -1,
        )
        if start < 0 or len(output) < start + BLOCK_COUNT + 1:
            continue

        profile = b"".join(output[start + 1 : start + BLOCK_COUNT + 1])
        validate_profile(profile)
        nonce = output[1]
        if len(nonce) != REPORT_BYTES:
            raise ValueError("Captured Thor nonce has an invalid length")
        if replies:
            if len(replies) < 4:
                raise ValueError("Captured Thor transaction has incomplete replies")
            if replies[0][:4] != b"\x04\xab\x00\x01":
                raise ValueError("Captured Thor handshake acknowledgement is invalid")
            if replies[1][:4] != b"\x04\x02\x00\x01":
                raise ValueError("Captured Thor status acknowledgement is invalid")
            if int.from_bytes(replies[1][4:8], "little") != challenge_value(nonce):
                raise ValueError("Captured Thor challenge response does not match")
            if replies[2][:4] != b"\x04\x13\x00\x01":
                raise ValueError("Captured Thor profile acknowledgement is invalid")
            if int.from_bytes(replies[3][4:8], "little") != profile_checksum(profile):
                raise ValueError("Captured Thor profile checksum does not match")
        result.append(ThorCapture(profile, nonce, tuple(replies)))
    return result


class Thor660ProfileTransport(Protocol):
    """The profile transport contract used by the Thor driver."""

    last_error: Optional[str]

    @property
    def connected(self) -> bool:
        """Return whether the exact feature collection is open."""

    def connect(self) -> bool:
        """Open the exact HID collection."""

    def read_profile(self) -> bytes:
        """Return a validated profile from the connected device."""

    def write_profile(self, profile: bytes) -> None:
        """Commit a profile derived from the latest live readback."""

    def disconnect(self) -> None:
        """Close the feature handle."""


class Thor660Driver:
    """Queue low-rate Thor fades through a verified flash-profile writer."""

    name = "genesis-thor-660"
    supports_realtime = False
    supports_low_rate_updates = True
    supports_per_key = True
    native_effects = True
    persistence = "flash"
    correction_is_provisional = True
    MAX_UPDATE_HZ = 5.0
    LOGGER = logging.getLogger(__name__)

    def __init__(self, transport: Optional[Thor660ProfileTransport] = None) -> None:
        """Create a profile driver with an injectable HID transport.

        Args:
            transport: Optional transport, primarily for deterministic tests.
        """
        if transport is None:
            from .transport.thor660 import Thor660Transport

            transport = Thor660Transport()
        self._transport = transport
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._io_lock = threading.Lock()
        self._profile: Optional[bytes] = None
        self._pending_rgb: Optional[RGB] = None
        self._last_requested_rgb: Optional[RGB] = None
        self._writer_stop = False
        self._writer_failed = False
        self._writer_thread: Optional[threading.Thread] = None
        self.last_error: Optional[str] = None

    @property
    def connected(self) -> bool:
        """Return whether the exact keyboard feature collection is open."""
        return self._transport.connected

    def connect(self) -> bool:
        """Connect and require a verified live profile before accepting writes."""
        with self._condition:
            if self._writer_thread is not None and self._writer_thread.is_alive():
                return self._transport.connected
            if not self._transport.connect():
                detail = self._transport.last_error or "Thor 660 HID connection failed"
                self.last_error = detail
                return False
            try:
                with self._io_lock:
                    profile = self._transport.read_profile()
                if (
                    profile[ACTIVE_BASE] != 1
                    or profile[ACTIVE_BASE : ACTIVE_BASE + 16] != profile[:16]
                ):
                    self.last_error = (
                        "Thor 660 low-rate effects require the verified static mode"
                    )
                    self._transport.disconnect()
                    return False
                self._profile = profile
            except Exception as error:
                self.last_error = str(error)
                self._transport.disconnect()
                return False

            self._pending_rgb = None
            self._last_requested_rgb = None
            self._writer_failed = False
            self._writer_stop = False
            self.last_error = None
            self._writer_thread = threading.Thread(
                target=self._write_pending_colors,
                name="celune-thor660-writer",
                daemon=True,
            )
            self._writer_thread.start()
        return True

    def read_profile(self) -> bytes:
        """Read and validate the current profile from the connected device.

        Returns:
            bytes: The current, checksum-verified lighting profile.

        Raises:
            RuntimeError: If the exact device or a complete live read is unavailable.
            ValueError: If the live profile has an unknown structure.
        """
        opened_here = not self._transport.connected
        if opened_here and not self._transport.connect():
            detail = self._transport.last_error or "Thor 660 HID connection failed"
            raise RuntimeError(detail)
        try:
            with self._io_lock:
                profile = self._transport.read_profile()
            with self._condition:
                self._profile = profile
            return profile
        finally:
            if opened_here:
                self._transport.disconnect()

    def set_color(self, rgb: RGB) -> bool:
        """Queue a corrected profile update for the low-rate writer thread."""
        validate_color(rgb)
        with self._condition:
            if (
                not self._transport.connected
                or self._writer_failed
                or self._profile is None
            ):
                return False
            if rgb == self._last_requested_rgb:
                return False
            self._last_requested_rgb = rgb
            self._pending_rgb = rgb
            self._condition.notify()
        return True

    def _write_pending_colors(self) -> None:
        """Serialize coalesced colors, never exceeding five profile writes/sec."""
        last_write_at = 0.0
        minimum_interval = 1.0 / self.MAX_UPDATE_HZ
        while True:
            with self._condition:
                while self._pending_rgb is None and not self._writer_stop:
                    self._condition.wait()
                if self._writer_stop and self._pending_rgb is None:
                    return
                delay = minimum_interval - (time.monotonic() - last_write_at)
                if delay > 0.0:
                    self._condition.wait(delay)
                    continue
                rgb = self._pending_rgb
                self._pending_rgb = None
                profile = self._profile

            if rgb is None or profile is None:
                continue
            candidate = encode_static_profile(profile, fix_color_rendering(rgb))
            if candidate == profile:
                last_write_at = time.monotonic()
                continue
            try:
                with self._io_lock:
                    self._transport.write_profile(candidate)
            except Exception as error:
                with self._condition:
                    self.last_error = str(error)
                    self._writer_failed = True
                    self._writer_stop = True
                    self._pending_rgb = None
                    self._condition.notify_all()
                self.LOGGER.error("Thor 660 profile update stopped: %s", error)
                return

            with self._condition:
                self._profile = candidate
            last_write_at = time.monotonic()

    def disconnect(self) -> None:
        """Drain queued low-rate output and verify the final profile by readback."""
        with self._condition:
            self._writer_stop = True
            self._condition.notify_all()
            worker = self._writer_thread
        if worker is not None and worker is not threading.current_thread():
            worker.join()

        if self._transport.connected:
            try:
                with self._io_lock:
                    actual = self._transport.read_profile()
                with self._condition:
                    expected = self._profile
                if expected is not None and actual != expected:
                    raise RuntimeError(
                        "Error: Thor 660 final readback differs from committed profile"
                    )
            except Exception as error:
                self.last_error = str(error)
                self.LOGGER.error("Thor 660 final profile readback failed: %s", error)
            finally:
                self._transport.disconnect()

        with self._condition:
            self._writer_thread = None
            self._profile = None
            self._pending_rgb = None
            self._last_requested_rgb = None
            self._writer_stop = False

    def prepare_static_color(self, rgb: RGB) -> bytes:
        """Prepare a static profile only after a successful live readback.

        Args:
            rgb: Canonical RGB color to prepare for the active static mode.

        Returns:
            bytes: Prepared profile bytes. No hardware write is performed.

        Raises:
            RuntimeError: If live readback cannot be completed and verified.
            ValueError: If the color or live profile is invalid.
        """
        profile = self.read_profile()
        return encode_static_profile(profile, fix_color_rendering(rgb))

    def prepare_per_key_colors(
        self,
        updates: dict[int, RGB],
        custom_active: bytes,
    ) -> bytes:
        """Prepare per-key bytes from a successful current-profile readback.

        Args:
            updates: Key slots and canonical RGB values to update.
            custom_active: Verified custom-mode record for this keyboard.

        Returns:
            bytes: Prepared profile bytes. No hardware write is performed.

        Raises:
            RuntimeError: If live readback cannot be completed and verified.
            ValueError: If the profile, key slots, colors, or custom mode is invalid.
        """
        profile = self.read_profile()
        corrected = {slot: fix_color_rendering(rgb) for slot, rgb in updates.items()}
        return encode_per_key_profile(profile, corrected, custom_active)
