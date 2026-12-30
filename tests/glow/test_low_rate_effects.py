# SPDX-License-Identifier: Apache-2.0
"""Verify flash-backed glow output is event-only and never speech-reactive."""

from __future__ import annotations

from unittest import mock

from celune.glow.core import AudioRGBGlow
from celune.glow.registry import GlowRegistry
from celune.typing.common import RGB


class FakeSlowDriver:
    """Record low-rate events without writing hardware."""

    name = "fake-slow-driver"
    supports_realtime = False
    supports_low_rate_updates = True

    def __init__(self) -> None:
        """Initialize an isolated fake low-rate adapter."""
        self.colors: list[RGB] = []
        self.connected = False

    def connect(self) -> bool:
        """Mark the fake adapter connected."""
        self.connected = True
        return True

    def set_color(self, rgb: RGB) -> bool:
        """Record one color update without touching a device."""
        self.colors.append(rgb)
        return True

    def disconnect(self) -> None:
        """Mark the fake adapter disconnected."""
        self.connected = False


class TestLowRateGlow:
    """Keep slow effects bounded to lifecycle fades and static seasonal shifts."""

    def make_glow(self, driver: FakeSlowDriver) -> AudioRGBGlow:
        """Create one glow controller around a fake persistent adapter."""
        return AudioRGBGlow(
            celune=None,
            color="#cebaff",
            registry=GlowRegistry((lambda: driver,)),
        )

    def test_slow_driver_alone_can_start_the_glow_engine(self) -> None:
        """Allow the engine to start with only a low-rate adapter available."""
        driver = FakeSlowDriver()
        glow = self.make_glow(driver)
        assert glow.connect()
        assert driver.connected
        assert not glow.connect_failed
        driver.disconnect()

    def test_connect_attempts_low_rate_driver_when_realtime_is_already_connected(
        self,
    ) -> None:
        """Connect every eligible adapter even when realtime output is ready."""
        realtime = FakeSlowDriver()
        realtime.supports_realtime = True
        realtime.supports_low_rate_updates = False
        realtime.connected = True
        slow = FakeSlowDriver()
        glow = AudioRGBGlow(
            celune=None,
            color="#cebaff",
            registry=GlowRegistry((lambda: realtime, lambda: slow)),
        )
        assert glow.connect()
        assert slow.connected
        slow.disconnect()

    def test_slow_driver_is_capped_at_five_updates_per_second(self) -> None:
        """Drop early frames when the shared update interval has not elapsed."""
        driver = FakeSlowDriver()
        assert driver.connect()
        glow = self.make_glow(driver)
        with mock.patch(
            "celune.glow.core.time.monotonic",
            side_effect=(10.0, 10.05, 10.21),
        ):
            glow._set_low_rate_devices((1, 2, 3))
            glow._set_low_rate_devices((4, 5, 6))
            glow._set_low_rate_devices((7, 8, 9))
        assert driver.colors == [(1, 2, 3), (7, 8, 9)]

    def test_speech_frames_never_reach_slow_driver(self) -> None:
        """Keep audio-reactive frames away from persistent flash devices."""
        driver = FakeSlowDriver()
        assert driver.connect()
        glow = self.make_glow(driver)
        glow._state = "normal"
        glow._speaking = True
        glow._audio_reactivity_active = True
        glow._slow_effect_dirty = True

        def stop_after_one_frame(_delay: float) -> None:
            glow._stop_event.set()

        with mock.patch(
            "celune.glow.core.time.sleep", side_effect=stop_after_one_frame
        ):
            glow._run()
        assert driver.colors == [(0, 0, 0)]

    def test_lifecycle_fades_reach_the_driver_and_force_final_black(self) -> None:
        """Route startup and shutdown fades, then ensure both end at black."""
        for state in ("entering", "leaving"):
            driver = FakeSlowDriver()
            assert driver.connect()
            glow = self.make_glow(driver)
            glow._manual_special_effect = True
            glow._special_effect = None
            glow._state = state
            glow._slow_effect_dirty = False
            glow._current_brightness = (
                glow.idle_brightness * 0.5
                if state == "entering"
                else glow.idle_brightness
            )
            glow._low_rate_current_brightness = glow.max_brightness

            def stop_after_one_frame(
                _delay: float,
                current_glow: AudioRGBGlow = glow,
            ) -> None:
                current_glow._stop_event.set()

            with mock.patch(
                "celune.glow.core.time.sleep", side_effect=stop_after_one_frame
            ):
                glow._run()
            assert len(driver.colors) == 2
            assert driver.colors[0] != (0, 0, 0)
            assert driver.colors[-1] == (0, 0, 0)
            driver.disconnect()

    def test_startup_fade_forces_maximum_thor_brightness(self) -> None:
        """Reach full brightness even when the shared update gate is closed."""
        driver = FakeSlowDriver()
        assert driver.connect()
        glow = self.make_glow(driver)
        glow._state = "entering"
        glow._special_effect = None
        glow._current_color = glow.base_color.copy()
        glow._target_color = glow.base_color.copy()
        glow._current_brightness = 0.0
        glow._low_rate_current_brightness = 0.0
        glow.transition_rate = 1.0
        glow._last_slow_update_at = 100.0

        def stop_after_one_frame(_delay: float) -> None:
            glow._stop_event.set()

        with (
            mock.patch("celune.glow.core.time.monotonic", return_value=100.1),
            mock.patch("celune.glow.core.time.sleep", side_effect=stop_after_one_frame),
        ):
            glow._run()

        expected = tuple(int(channel) for channel in glow.base_color)
        assert driver.colors == [expected, (0, 0, 0)]
        driver.disconnect()

    def test_seasonal_change_sends_one_static_color(self) -> None:
        """Send one seasonal palette update without cycling brightness or color."""
        driver = FakeSlowDriver()
        assert driver.connect()
        glow = self.make_glow(driver)
        glow._manual_special_effect = True
        glow._special_effect = "christmas"
        glow._state = "normal"
        glow._slow_effect_dirty = True

        def stop_after_one_frame(_delay: float) -> None:
            glow._stop_event.set()

        with mock.patch(
            "celune.glow.core.time.sleep", side_effect=stop_after_one_frame
        ):
            glow._run()
        assert len(driver.colors) == 2
        assert driver.colors[0] == glow._low_rate_seasonal_rgb(glow.max_brightness)
        assert driver.colors[-1] == (0, 0, 0)
        driver.disconnect()

    def test_seasonal_output_uses_one_static_palette_color(self) -> None:
        """Choose one fixed color per seasonal effect without cycling."""
        driver = FakeSlowDriver()
        glow = self.make_glow(driver)
        glow._special_effect = "christmas"
        assert glow._low_rate_seasonal_rgb(0.5) == (79, 103, 127)
        glow._special_effect = None
        assert glow._low_rate_seasonal_rgb(0.5) == (103, 93, 127)
