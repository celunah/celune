# SPDX-License-Identifier: Apache-2.0
"""Slot assignment and routing for the versioned CEDTS backend pipe."""

from __future__ import annotations

import threading
from typing import Union, Literal, Optional
from dataclasses import dataclass

from .protocol import CEDTS_VERSION, SUPPORTED_CEDTS_VERSIONS
from ..backends.vc.base import CeluneVCBackend
from ..backends.tts.base import CeluneBackend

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
        """Return whether a current-version singer is routable."""
        with self._lock:
            return (
                self._right is not None
                and _supports_unified_vpipe(self._right.backend)
                and not (self._left is not None and self._left.kind == "vc")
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
        """Return whether at least one transport-compatible slot is loaded."""
        with self._lock:
            return self._left is not None or self.right_enabled

    def validate_assignment(
        self,
        name: BackendSlotName,
        kind: BackendSlotKind,
        backend: SlotBackend,
    ) -> None:
        """Validate slot role and the worker transport version it requires."""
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

        worker_version = _backend_worker_version(backend)
        if worker_version not in SUPPORTED_CEDTS_VERSIONS:
            raise ValueError("backend worker uses an unsupported CEDTS version")
        if name == "right" and worker_version != CEDTS_VERSION:
            raise ValueError("right slot requires a CEDTS 2.0 worker")

    def assign(
        self,
        name: BackendSlotName,
        kind: BackendSlotKind,
        backend: SlotBackend,
    ) -> None:
        """Assign a loaded backend after validating its slot role and worker."""
        self.validate_assignment(name, kind, backend)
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
    ) -> Optional[BackendSlot]:
        """Resolve a core operation to its committed V-pipe slot."""
        with self._lock:
            if operation == "sing":
                return self._right if self.right_enabled else None
            if operation == "convert":
                return (
                    self._left
                    if self._left is not None and self._left.kind == "vc"
                    else None
                )
            return self._left if self.speech_available else None


def _backend_worker_version(backend: SlotBackend) -> Optional[tuple[int, int]]:
    """Return a validated worker version, treating in-process backends as current."""
    version = getattr(backend, "cedts_version", CEDTS_VERSION)
    if not isinstance(version, tuple) or len(version) != 2:
        return None
    major, minor = version
    if (
        not isinstance(major, int)
        or isinstance(major, bool)
        or not isinstance(minor, int)
        or isinstance(minor, bool)
    ):
        return None
    return major, minor


def _supports_unified_vpipe(backend: SlotBackend) -> bool:
    """Return whether the assigned worker uses the CEDTS 2.0 transport."""
    return _backend_worker_version(backend) == CEDTS_VERSION
