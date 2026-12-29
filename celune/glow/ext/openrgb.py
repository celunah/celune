# SPDX-License-Identifier: Apache-2.0
"""OpenRGB network adapter and its legacy device color correction."""

from __future__ import annotations

import contextlib
from typing import Optional

from ...typing.common import RGB


class OpenRGBDriver:
    """Preserve Celune's existing OpenRGB service output route."""

    name = "openrgb"
    supports_realtime = True
    supports_low_rate_updates = False

    def __init__(self, host: str = "127.0.0.1", port: int = 6742) -> None:
        """Configure the OpenRGB service endpoint without connecting.

        Args:
            host: OpenRGB server address.
            port: OpenRGB server port.
        """
        self.host = host
        self.port = port
        self.client = None
        self.devices = []
        self.fast = True
        self._last_rgb: Optional[RGB] = None

    @property
    def connected(self) -> bool:
        """Return whether the OpenRGB client is connected."""
        return self.client is not None

    def connect(self) -> bool:
        """Connect to OpenRGB and select custom mode on its devices."""
        if self.client is not None:
            return True

        try:
            from openrgb import OpenRGBClient

            self.client = OpenRGBClient(address=self.host, port=self.port)
            self.devices = list(self.client.ee_devices)
            self._last_rgb = None
            for device in self.devices:
                with contextlib.suppress(Exception):
                    device.set_custom_mode()
        except Exception:
            self.disconnect()
            return False
        return True

    def set_color(self, rgb: RGB) -> bool:
        """Apply the historical OpenRGB correction once at device output."""
        if self.client is None:
            return False

        from openrgb.utils import RGBColor

        current_rgb = self.fix_color_rendering(rgb)
        if current_rgb == self._last_rgb:
            return False
        color = RGBColor(*current_rgb)
        for device in self.devices:
            with contextlib.suppress(Exception):
                device.set_color(color, fast=self.fast)
        self._last_rgb = current_rgb
        return bool(self.devices)

    def disconnect(self) -> None:
        """Close the OpenRGB network session when supported by the client."""
        client = self.client
        self.client = None
        self.devices = []
        self._last_rgb = None
        if client is not None:
            with contextlib.suppress(Exception):
                client.disconnect()

    @staticmethod
    def fix_color_rendering(rgb: RGB) -> RGB:
        """Preserve the previous global OpenRGB green-suppression mapping."""
        red, green, blue = map(float, rgb)
        green *= 0.65
        red *= 1.12
        green *= 1.12
        blue *= 1.12

        peak = max(red, green, blue)
        if peak > 255.0:
            scale = 255.0 / peak
            red *= scale
            green *= scale
            blue *= scale

        return (
            int(max(0.0, min(255.0, red))),
            int(max(0.0, min(255.0, green))),
            int(max(0.0, min(255.0, blue))),
        )
