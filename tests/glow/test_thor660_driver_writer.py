# SPDX-License-Identifier: Apache-2.0
"""Verify the Thor driver queues output only after live readback."""

from __future__ import annotations

import threading
import time
from typing import Optional

from celune.glow.ext.thor660 import (
    ACTIVE_BASE,
    KEY_BASE,
    PROFILE_BYTES,
    Thor660Driver,
    Thor660ProfileTransport,
    encode_static_profile,
    fix_color_rendering,
)


def valid_profile() -> bytes:
    """Build a profile with all observed mode and key markers."""
    profile = bytearray(PROFILE_BYTES)
    for offset in range(0, 320, 16):
        profile[offset] = offset // 16 + 1 if offset < 304 else 0x80
        profile[offset + 14 : offset + 16] = b"\xaa\x55"
    for offset in range(KEY_BASE, ACTIVE_BASE, 4):
        profile[offset] = 0x80
    profile[ACTIVE_BASE : ACTIVE_BASE + 16] = profile[:16]
    return bytes(profile)


class FakeTransport(Thor660ProfileTransport):
    """Keep a deterministic live profile and record serialized commits."""

    last_error: Optional[str] = None

    def __init__(self) -> None:
        self.profile = valid_profile()
        self.write_started = threading.Event()
        self.read_count = 0
        self.writes: list[bytes] = []
        self.write_times: list[float] = []
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> bool:
        self._connected = True
        return True

    def read_profile(self) -> bytes:
        self.read_count += 1
        return self.profile

    def write_profile(self, profile: bytes) -> None:
        self.write_times.append(time.monotonic())
        self.writes.append(profile)
        self.profile = profile
        self.write_started.set()

    def disconnect(self) -> None:
        self._connected = False


class TestThor660LowRateWriter:
    """Check the worker reads first, queues one corrected update, then verifies."""

    def test_driver_requires_live_readback_before_low_rate_write(self) -> None:
        """Read and validate the profile before allowing a queued write."""
        transport = FakeTransport()
        driver = Thor660Driver(transport)
        assert driver.supports_low_rate_updates
        assert not driver.supports_realtime
        assert driver.connect()
        assert transport.read_count == 1

        assert driver.set_color((206, 186, 255))
        assert transport.write_started.wait(timeout=1.0)
        driver.disconnect()

        expected = encode_static_profile(
            valid_profile(), fix_color_rendering((206, 186, 255))
        )
        assert transport.writes == [expected]
        assert transport.read_count == 2
        assert transport.profile == expected
        assert driver.last_error is None
        assert not transport.connected

    def test_writer_coalesces_stale_colors_and_keeps_five_fps_ceiling(self) -> None:
        """Drop stale queued colors and space commits at the five FPS ceiling."""

        class BlockingTransport(FakeTransport):
            """Hold one mock commit until the test releases it."""

            def __init__(self) -> None:
                """Prepare synchronization events for a blocked write."""
                super().__init__()
                self.write_entered = threading.Event()
                self.release_write = threading.Event()

            def write_profile(self, profile: bytes) -> None:
                self.write_entered.set()
                if not self.release_write.wait(timeout=2.0):
                    raise RuntimeError("write test timed out")
                super().write_profile(profile)

        transport = BlockingTransport()
        driver = Thor660Driver(transport)
        assert driver.connect()
        assert driver.set_color((206, 186, 255))
        assert transport.write_entered.wait(timeout=1.0)
        assert driver.set_color((200, 180, 240))
        assert driver.set_color((190, 170, 230))
        transport.release_write.set()
        driver.disconnect()

        original = valid_profile()
        assert transport.writes == [
            encode_static_profile(original, fix_color_rendering((206, 186, 255))),
            encode_static_profile(original, fix_color_rendering((190, 170, 230))),
        ]
        assert transport.write_times[1] - transport.write_times[0] >= 1.0 / 5.0
        assert driver.last_error is None
