# SPDX-License-Identifier: Apache-2.0
"""Verify static-only drivers receive discrete color changes, never animation."""

from __future__ import annotations

from unittest import mock

from celune.glow.core import AudioRGBGlow
from celune.glow.registry import GlowRegistry
from celune.typing.common import RGB


class FakeStaticDriver:
    """Record static color changes without writing hardware."""

    name = "fake-static-driver"
    supports_realtime = False
    supports_static_updates = True

    def __init__(self) -> None:
        """Initialize an isolated fake static adapter."""
        self.colors: list[RGB] = []
        self.connected = False

    def connect(self) -> bool:
        """Mark the fake adapter connected."""
        self.connected = True
        return True

    def set_color(self, rgb: RGB) -> bool:
        """Record one discrete color change without touching a device."""
        self.colors.append(rgb)
        return True

    def disconnect(self) -> None:
        """Mark the fake adapter disconnected."""
        self.connected = False


class TestStaticGlow:
    """Keep static-only output separate from realtime animation paths."""

    def make_glow(self, driver: FakeStaticDriver) -> AudioRGBGlow:
        """Create one glow controller around a fake static adapter."""
        return AudioRGBGlow(
            celune=None,
            color="#cebaff",
            registry=GlowRegistry((lambda: driver,)),
        )

    def test_static_driver_alone_can_start_the_glow_engine(self) -> None:
        """Connect with only a static adapter available."""
        driver = FakeStaticDriver()
        glow = self.make_glow(driver)
        assert glow.connect()
        assert driver.connected
        assert not glow.connect_failed
        driver.disconnect()

    def test_connect_attempts_static_driver_alongside_realtime_drivers(
        self,
    ) -> None:
        """Connect every eligible adapter even when realtime output is ready."""
        realtime = FakeStaticDriver()
        realtime.supports_realtime = True
        realtime.supports_static_updates = False
        realtime.connected = True
        static = FakeStaticDriver()
        glow = AudioRGBGlow(
            celune=None,
            color="#cebaff",
            registry=GlowRegistry((lambda: realtime, lambda: static)),
        )
        assert glow.connect()
        assert static.connected
        static.disconnect()

    def test_engine_start_sends_one_color_then_stop_sends_one_reset(self) -> None:
        """Keep startup and stop to one static update each, without fade frames."""
        driver = FakeStaticDriver()
        glow = self.make_glow(driver)

        def stop_after_one_frame(
            _delay: float,
            current_glow: AudioRGBGlow = glow,
        ) -> None:
            current_glow._stop_event.set()

        with mock.patch(
            "celune.glow.core.time.sleep", side_effect=stop_after_one_frame
        ):
            assert glow.start()
            worker = glow._worker
            assert worker is not None
            worker.join(timeout=1.0)

        assert not worker.is_alive()
        assert driver.colors == [(206, 186, 255), (0, 0, 0)]

    def test_color_change_is_sent_once_without_brightness_scaling(self) -> None:
        """Send the requested color directly instead of feeding fade frames."""
        driver = FakeStaticDriver()
        assert driver.connect()
        glow = self.make_glow(driver)
        glow._current_brightness = 0.05

        glow.set_color("#ff3300", transition_seconds=2.0)

        assert driver.colors == [(255, 51, 0)]
        driver.disconnect()

    def test_seasonal_changes_are_single_static_color_shifts(self) -> None:
        """Send a seasonal color once and restore the pack color on reset."""
        driver = FakeStaticDriver()
        assert driver.connect()
        glow = self.make_glow(driver)

        glow.activate_special_effect("halloween")
        glow.reset_special_effects()

        assert driver.colors == [(157, 16, 23), (206, 186, 255)]
        driver.disconnect()

    def test_degraded_glow_turns_yellow_and_restores_pack_color(self) -> None:
        """Use a stable yellow recovery color, then restore the selected color."""
        driver = FakeStaticDriver()
        glow = self.make_glow(driver)

        glow.degraded()

        assert glow._state == "degraded"
        assert driver.colors[-1] == (240, 230, 140)

        glow.enter()

        assert glow._state == "entering"
        assert tuple(glow._target_color.astype(int)) == (206, 186, 255)
        assert driver.colors[-1] == (206, 186, 255)
        glow.stop(reset=False, wait=True)

    def test_lifecycle_and_speech_frames_never_reach_static_driver(self) -> None:
        """Keep startup, shutdown, and speech animation off static adapters."""
        for state in ("entering", "leaving", "normal"):
            driver = FakeStaticDriver()
            assert driver.connect()
            glow = self.make_glow(driver)
            glow._state = state
            glow._speaking = state == "normal"
            glow._audio_reactivity_active = state == "normal"

            def stop_after_one_frame(
                _delay: float,
                current_glow: AudioRGBGlow = glow,
            ) -> None:
                current_glow._stop_event.set()

            with mock.patch(
                "celune.glow.core.time.sleep", side_effect=stop_after_one_frame
            ):
                glow._run()

            assert driver.colors == [(0, 0, 0)]
            driver.disconnect()
