# SPDX-License-Identifier: Apache-2.0
"""Transport-free static profile codec for the flash-backed Thor 660."""

from __future__ import annotations

import json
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


class Thor660Driver:
    """Prepare static Thor profiles without exposing a flash-write transport."""

    name = "genesis-thor-660"
    supports_realtime = False
    supports_per_key = True
    native_effects = True
    persistence = "flash"
    correction_is_provisional = True

    @property
    def connected(self) -> bool:
        """Return false because no verified live transport is enabled."""
        return False

    def connect(self) -> bool:
        """Decline runtime connection until safe profile readback is verified."""
        return False

    def set_color(self, rgb: RGB) -> bool:
        """Reject realtime output so the glow loop cannot write flash."""
        del rgb
        raise RuntimeError("Thor 660 lighting is flash-backed, not realtime")

    def disconnect(self) -> None:
        """No live transport is opened by this codec-only driver."""

    def prepare_static_color(self, profile: bytes, rgb: RGB) -> bytes:
        """Prepare one corrected static profile from a caller-supplied snapshot.

        This method does not transmit the profile. The snapshot must be current
        before any separately authorized transport is implemented.
        """
        return encode_static_profile(profile, fix_color_rendering(rgb))

    def prepare_per_key_colors(
        self,
        profile: bytes,
        updates: dict[int, RGB],
        custom_active: bytes,
    ) -> bytes:
        """Prepare calibrated per-key profile data without writing hardware."""
        corrected = {slot: fix_color_rendering(rgb) for slot, rgb in updates.items()}
        return encode_per_key_profile(profile, corrected, custom_active)
