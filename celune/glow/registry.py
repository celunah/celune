# SPDX-License-Identifier: Apache-2.0
"""Registry and runtime contract for glow output drivers."""

from __future__ import annotations

from typing import Optional, Protocol
from collections.abc import Callable, Sequence

from ..typing.common import RGB


class GlowDriver(Protocol):
    """One output adapter managed by the glow controller."""

    name: str
    supports_realtime: bool
    supports_low_rate_updates: bool

    @property
    def connected(self) -> bool:
        """Return whether the adapter currently owns an open connection."""

    def connect(self) -> bool:
        """Connect to the exact device or service owned by this adapter."""

    def set_color(self, rgb: RGB) -> bool:
        """Send one canonical RGB value when the driver supports output."""

    def disconnect(self) -> None:
        """Release any adapter-owned connection."""


GlowDriverFactory = Callable[[], GlowDriver]


class GlowRegistry:
    """Create the configured output adapters without importing hardware SDKs."""

    def __init__(self, factories: Optional[Sequence[GlowDriverFactory]] = None) -> None:
        """Store driver factories in registration order.

        Args:
            factories: Optional explicit driver factories, primarily for tests and
                embedding applications.
        """
        self._factories = list(factories or ())

    @classmethod
    def default(cls, host: str, port: int) -> GlowRegistry:
        """Return the standard OpenRGB and exact-device HID registrations."""
        from .ext.chroma import KrakenV4Driver
        from .ext.openrgb import OpenRGBDriver
        from .ext.thor660 import Thor660Driver

        return cls(
            (
                lambda: OpenRGBDriver(host=host, port=port),
                KrakenV4Driver,
                Thor660Driver,
            )
        )

    def create_drivers(self) -> list[GlowDriver]:
        """Instantiate a fresh set of registered adapters."""
        return [factory() for factory in self._factories]
