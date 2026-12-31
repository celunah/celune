# SPDX-License-Identifier: Apache-2.0
"""Tests for device-specific glow drivers and profile safety."""

from __future__ import annotations

from typing import Optional
from unittest import mock

import pytest

from celune.glow.core import AudioRGBGlow
from celune.glow.registry import GlowRegistry
from celune.glow.ext.openrgb import OpenRGBDriver
from celune.glow.ext.thor660 import (
    KEY_BASE,
    ACTIVE_BASE,
    PROFILE_BYTES,
    Thor660Driver,
    Thor660ProfileTransport,
    profile_checksum,
    validate_profile,
    encode_static_profile,
    encode_per_key_profile,
)
from celune.glow.ext.thor660 import fix_color_rendering as fix_thor_color
from celune.glow.ext.thor660 import is_lighting_collection as is_thor_collection
from celune.glow.ext.chroma.kraken import (
    PID,
    VID,
    TAIL,
    HEADER,
    MAX_UPDATE_HZ,
    KrakenV4Driver,
    encode_frame,
    is_lighting_collection,
)
from celune.glow.ext.chroma.kraken import fix_color_rendering as fix_kraken_color


class FakeHidDevice:
    """Record exact HID operations without opening hardware."""

    def __init__(self) -> None:
        self.path: bytes | str | None = None
        self.reports: list[bytes] = []
        self.closed = False

    def open_path(self, path: bytes | str) -> None:
        """Record the HID path chosen by the driver."""
        self.path = path

    def write(self, data: bytes) -> int:
        """Capture one output frame and report its full length."""
        self.reports.append(data)
        return len(data)

    def close(self) -> None:
        """Record that the fake HID handle was closed."""
        self.closed = True


class FakeHidApi:
    """Expose exact Kraken and decoy collections to the driver."""

    def __init__(self, device: FakeHidDevice) -> None:
        self.device_handle = device
        self.records: list[dict[str, object]] = [
            {
                "path": b"usb#vid_1532&pid_056c&mi_05&col05",
                "usage_page": 0xFF14,
                "usage": 1,
            },
            {
                "path": b"usb#vid_1532&pid_056c&mi_05&col04",
                "usage_page": 0xFF14,
                "usage": 1,
            },
        ]
        self.enumeration: tuple[int, int] | None = None

    def enumerate(self, vendor_id: int, product_id: int) -> list[dict[str, object]]:
        """Return the supported collection and one decoy."""
        self.enumeration = (vendor_id, product_id)
        return self.records

    def device(self) -> FakeHidDevice:
        """Return the fake HID handle used to capture writes."""
        return self.device_handle


def valid_thor_profile() -> bytes:
    """Build a structurally valid synthetic profile for codec tests."""
    profile = bytearray(PROFILE_BYTES)
    for offset in range(0, 320, 16):
        profile[offset] = offset // 16 + 1 if offset < 304 else 0x80
        profile[offset + 14 : offset + 16] = b"\xaa\x55"
    for offset in range(KEY_BASE, ACTIVE_BASE, 4):
        profile[offset] = 0x80
    profile[ACTIVE_BASE : ACTIVE_BASE + 16] = profile[:16]
    return bytes(profile)


class TestKrakenV4:
    """Verify Kraken collection matching, correction, encoding, and pacing."""

    def test_exact_capture_frame_and_device_color_correction(self) -> None:
        """Preserve the captured Kraken frame layout and color correction."""
        corrected = fix_kraken_color((206, 186, 255))
        assert corrected == (163, 107, 255)
        assert encode_frame(corrected) == (HEADER + bytes.fromhex("a36bff") * 9 + TAIL)
        assert len(encode_frame(corrected)) == 64

    def test_only_exact_verified_hid_collection_matches(self) -> None:
        """Reject other Kraken HID collections and usages."""
        target = {
            "path": b"usb#vid_1532&pid_056c&mi_05&col04",
            "usage_page": 0xFF14,
            "usage": 1,
        }
        assert is_lighting_collection(target)
        assert not is_lighting_collection(
            {**target, "path": b"usb#vid_1532&pid_056c&mi_05&col05"}
        )
        assert not is_lighting_collection({**target, "usage": 2})
        assert not is_lighting_collection({**target, "usage_page": 1})

    def test_driver_writes_exact_report_and_limits_rate(self) -> None:
        """Send the captured frame and enforce the conservative update interval."""
        handle = FakeHidDevice()
        api = FakeHidApi(handle)
        driver = KrakenV4Driver(api)
        assert driver.connect()
        assert api.enumeration == (VID, PID)
        assert handle.path == b"usb#vid_1532&pid_056c&mi_05&col04"

        with mock.patch(
            "celune.glow.ext.chroma.kraken.time.monotonic",
            side_effect=[10.0, 10.1, 10.21, 10.25],
        ):
            assert driver.set_color((206, 186, 255))
            assert not driver.set_color((200, 180, 240))
            assert driver.set_color((200, 180, 240))
            assert driver.set_color((0, 0, 0))

        assert MAX_UPDATE_HZ == 5.0
        assert len(handle.reports) == 3
        assert handle.reports[0] == encode_frame((163, 107, 255))
        assert handle.reports[-1] == encode_frame((0, 0, 0))
        driver.disconnect()
        assert handle.closed

    def test_invalid_rgb_is_rejected(self) -> None:
        """Reject channel values that cannot be encoded as RGB bytes."""
        with pytest.raises(ValueError, match="RGB channels"):
            encode_frame((256, 0, 0))


class TestOpenRGB:
    """Verify the existing OpenRGB route owns its correction and dedupe."""

    def test_adapter_corrects_once_and_deduplicates_output(self) -> None:
        """Apply correction once and skip duplicate device output."""
        calls: list[tuple[tuple[int, int, int], bool]] = []

        class Device:
            """Record output calls from the fake OpenRGB device."""

            def set_color(self, color: tuple[int, int, int], fast: bool) -> None:
                """Capture the requested color and transfer mode."""
                calls.append((color, fast))

        driver = OpenRGBDriver()
        driver.client = object()
        driver.devices = [Device()]
        with mock.patch("openrgb.utils.RGBColor", side_effect=lambda *rgb: rgb):
            assert driver.set_color((206, 186, 255))
            assert not driver.set_color((206, 186, 255))
        assert calls == [(OpenRGBDriver.fix_color_rendering((206, 186, 255)), True)]


class TestThor660:
    """Verify profile preservation and prohibit realtime flash writes."""

    def test_exact_feature_collection_is_required(self) -> None:
        """Reject Thor interfaces and usages outside the verified collection."""
        target = {
            "vendor_id": 0x331A,
            "product_id": 0x5006,
            "interface_number": 0,
            "path": b"usb#vid_331a&pid_5006&mi_00",
            "usage_page": 1,
            "usage": 6,
        }
        assert is_thor_collection(target)
        assert not is_thor_collection({**target, "interface_number": 1})
        assert not is_thor_collection(
            {**target, "path": b"usb#vid_331a&pid_5006&mi_01&col05"}
        )
        assert not is_thor_collection({**target, "usage": 1})
        assert not is_thor_collection({**target, "product_id": 0x5007})

    def test_calibration_is_applied_once_at_profile_output(self) -> None:
        """Apply provisional device correction only at the profile boundary."""
        profile = valid_thor_profile()
        assert fix_thor_color((206, 186, 255)) == (180, 176, 255)
        prepared = encode_static_profile(profile, fix_thor_color((206, 186, 255)))
        validate_profile(prepared)
        assert prepared[1:4] == bytes((180, 176, 255))
        assert prepared[ACTIVE_BASE : ACTIVE_BASE + 16] == prepared[:16]
        assert profile_checksum(prepared) != profile_checksum(profile)

    def test_static_codec_preserves_unrelated_profile_data(self) -> None:
        """Change only the static RGB and matching active record."""
        profile = valid_thor_profile()
        changed = encode_static_profile(profile, (1, 2, 3))
        for offset, (before, after) in enumerate(zip(profile, changed)):
            if offset in range(1, 4) or offset in range(ACTIVE_BASE, ACTIVE_BASE + 16):
                continue
            assert before == after

    def test_per_key_codec_changes_only_requested_slots_and_active_record(self) -> None:
        """Keep every per-key profile entry except the requested slot intact."""
        profile = valid_thor_profile()
        active = bytearray(profile[:16])
        active[0] = 0x80
        active = bytes(active)
        prepared = encode_per_key_profile(profile, {56: (0, 255, 0)}, active)
        assert prepared[KEY_BASE + 56 * 4 : KEY_BASE + 56 * 4 + 4] == bytes(
            (0x80, 0, 255, 0)
        )
        assert prepared[:KEY_BASE] == profile[:KEY_BASE]
        assert (
            prepared[KEY_BASE + 57 * 4 : ACTIVE_BASE]
            == profile[KEY_BASE + 57 * 4 : ACTIVE_BASE]
        )

    def test_static_writer_is_separate_from_realtime_support(self) -> None:
        """Advertise static profile changes separately from realtime output."""
        driver = Thor660Driver()
        assert not driver.supports_realtime
        assert driver.supports_static_updates
        assert driver.MAX_STATIC_UPDATE_HZ == 5.0
        assert not driver.native_effects
        assert driver.persistence == "flash"
        assert not driver.connected
        assert not driver.set_color((1, 2, 3))

    def test_static_preparation_uses_live_readback_and_preserves_other_bytes(
        self,
    ) -> None:
        """Prepare color output only from a fresh preserved profile snapshot."""
        profile = valid_thor_profile()

        class Transport(Thor660ProfileTransport):
            """Return a stable profile without allowing write operations."""

            last_error: Optional[str] = None

            def __init__(self) -> None:
                self.read_count = 0
                self.disconnect_count = 0

            @property
            def connected(self) -> bool:
                return False

            def connect(self) -> bool:
                return True

            def read_profile(self) -> bytes:
                self.read_count += 1
                return profile

            def write_profile(self, profile: bytes) -> None:
                del profile
                raise AssertionError("profile preparation must not write")

            def disconnect(self) -> None:
                self.disconnect_count += 1

        transport = Transport()
        prepared = Thor660Driver(transport).prepare_static_color((206, 186, 255))
        assert transport.read_count == 1
        assert transport.disconnect_count == 1
        assert prepared[1:4] == bytes((180, 176, 255))
        assert prepared[4:ACTIVE_BASE] == profile[4:ACTIVE_BASE]

    def test_failed_live_readback_prevents_profile_preparation(self) -> None:
        """Reject profile preparation when the fresh readback cannot connect."""

        class Transport(Thor660ProfileTransport):
            """Represent a feature collection that failed before opening."""

            last_error: Optional[str] = "Error: checksum mismatch"

            @property
            def connected(self) -> bool:
                return False

            def connect(self) -> bool:
                return False

            def read_profile(self) -> bytes:
                raise AssertionError("failed connection must not read")

            def write_profile(self, profile: bytes) -> None:
                del profile
                raise AssertionError("failed connection must not write")

            def disconnect(self) -> None:
                raise AssertionError("failed connection has no handle")

        driver = Thor660Driver(Transport())
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            driver.prepare_static_color((1, 2, 3))

    def test_unknown_profile_and_slot_are_rejected(self) -> None:
        """Reject profiles with invalid sizes and per-key slot indices."""
        profile = valid_thor_profile()
        with pytest.raises(ValueError, match="exactly 1152"):
            validate_profile(profile[:-1])
        custom_active = bytearray(profile[:16])
        custom_active[0] = 0x80
        with pytest.raises(ValueError, match="outside"):
            encode_per_key_profile(profile, {144: (1, 2, 3)}, bytes(custom_active))


class TestGlowRegistry:
    """Verify the shared engine keeps colors canonical across adapters."""

    def test_core_does_not_apply_openrgb_correction_before_dispatch(self) -> None:
        """Keep adapter-specific color correction out of canonical engine output."""
        glow = AudioRGBGlow(celune=None, color="#cebaff", registry=GlowRegistry(()))
        assert tuple(glow.base_color.astype(int)) == (206, 186, 255)
        assert OpenRGBDriver.fix_color_rendering((206, 186, 255)) != (206, 186, 255)
