# SPDX-License-Identifier: Apache-2.0
"""Slot assignment and routing for the versioned CEDTS backend pipe."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Literal, Optional, Union

from ..backends.tts.base import CeluneBackend
from ..backends.vc.base import CeluneVCBackend

__all__ = ["BackendSlot", "BackendSlotKind", "BackendSlotName", "VBackendPipe"]

BackendSlotName = Literal["left", "right"]
BackendSlotKind = Literal["tts", "vc", "singing"]
SlotBackend = Union[CeluneBackend, CeluneVCBackend]


@dataclass(frozen=True)
class BackendSlot:
    """One loaded backend assigned to a V-pipe slot."""

    name: BackendSlotName
    kind: BackendSlotKind
    backend: SlotBackend


class VBackendPipe:
    """Synchronize slot changes and enforce left/right backend roles."""

    def __init__(self) -> None:
        """Create an empty, thread-safe V-pipe."""
        self._left: Optional[BackendSlot] = None
        self._right: Optional[BackendSlot] = None
        self._lock = threading.RLock()

    @property
    def left(self) -> Optional[BackendSlot]:
        """Return the currently loaded left-slot backend."""
        with self._lock:
            return self._left

    @property
    def right(self) -> Optional[BackendSlot]:
        """Return the currently loaded right-slot backend."""
        with self._lock:
            return self._right

    @property
    def right_enabled(self) -> bool:
        """Return whether the right slot is routable under the left-slot rules."""
        with self._lock:
            return self._right is not None and not (
                self._left is not None and self._left.kind == "vc"
            )

    @property
    def speech_available(self) -> bool:
        """Return whether the loaded left slot can synthesize speech."""
        with self._lock:
            return self._left is not None and self._left.kind == "tts"

    @property
    def singing_available(self) -> bool:
        """Return whether the loaded right slot can sing."""
        with self._lock:
            return self.right_enabled

    @property
    def safe(self) -> bool:
        """Return whether at least one backend slot is loaded."""
        with self._lock:
            return self._left is not None or self._right is not None

    def assign(
        self,
        name: BackendSlotName,
        kind: BackendSlotKind,
        backend: SlotBackend,
    ) -> None:
        """Assign a loaded backend after validating its slot role."""
        if name == "left":
            is_tts = (
                kind == "tts"
                and isinstance(backend, CeluneBackend)
                and not backend.singing
            )
            is_vc = kind == "vc" and isinstance(backend, CeluneVCBackend)
            if not (is_tts or is_vc):
                raise ValueError("left slot accepts TTS or VC backends only")
        elif (
            kind != "singing"
            or not isinstance(backend, CeluneBackend)
            or not backend.singing
        ):
            raise ValueError("right slot accepts singing backends only")

        slot = BackendSlot(name, kind, backend)
        with self._lock:
            if name == "left":
                self._left = slot
            else:
                self._right = slot

    def clear(self, name: BackendSlotName) -> None:
        """Remove a backend from one slot."""
        with self._lock:
            if name == "left":
                self._left = None
            else:
                self._right = None

    def resolve(
        self,
        operation: Literal["say", "sing", "convert"],
        cedts_version: tuple[int, int],
    ) -> Optional[BackendSlot]:
        """Resolve an operation without exposing the right slot to CEDTS 1.x."""
        major, minor = cedts_version
        with self._lock:
            if major == 1:
                return self._left
            if major != 2 or minor != 0:
                return None
            if operation == "sing":
                return self._right if self.right_enabled else None
            if operation == "convert":
                return (
                    self._left
                    if self._left is not None and self._left.kind == "vc"
                    else None
                )
            return self._left if self.speech_available else None
