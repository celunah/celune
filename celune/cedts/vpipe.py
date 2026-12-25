# SPDX-License-Identifier: Apache-2.0
"""Slot assignment and routing for the versioned CEDTS backend pipe."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Union, Literal, Optional

from .middle import MiddleSlot
from .protocol import CEDTS_VERSION, SUPPORTED_CEDTS_VERSIONS
from ..backends.vc.base import CeluneVCBackend
from ..backends.tts.base import CeluneBackend

__all__ = [
    "BackendOperation",
    "BackendPipeSlotName",
    "BackendSlot",
    "BackendSlotKind",
    "BackendSlotName",
    "VBackendPipe",
]

BackendSlotName = Literal["left", "right"]
BackendPipeSlotName = Literal["left", "middle", "right"]
BackendSlotKind = Literal["tts", "vc", "singing"]
BackendOperation = Literal["say", "sing", "convert"]
SlotBackend = Union[CeluneBackend, CeluneVCBackend]


@dataclass(frozen=True)
class BackendSlot:
    """One loaded backend assigned to a V-pipe slot."""

    name: BackendPipeSlotName
    kind: BackendSlotKind
    backend: SlotBackend
    operations: tuple[BackendOperation, ...] = ()


class VBackendPipe:
    """Manage routed backend slots and serialize transient generation batches."""

    def __init__(self) -> None:
        """Create an empty, thread-safe V-pipe."""
        self._left: Optional[BackendSlot] = None
        self._middle: Optional[BackendSlot] = None
        self._right: Optional[BackendSlot] = None
        self._middle_batch = MiddleSlot()
        self._lock = threading.RLock()

    @property
    def middle_batch(self) -> MiddleSlot:
        """Return the serialized, non-routable transient generation slot."""
        return self._middle_batch

    @property
    def left(self) -> Optional[BackendSlot]:
        """Return the currently loaded left-slot backend."""
        with self._lock:
            return self._left

    @property
    def middle(self) -> Optional[BackendSlot]:
        """Return the ephemeral backend assigned to the middle slot."""
        with self._lock:
            return self._middle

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
        """Return whether an assigned TTS backend can synthesize speech."""
        with self._lock:
            return (
                self._left is not None and self._left.kind == "tts"
            ) or self._middle_can_route("say")

    @property
    def singing_available(self) -> bool:
        """Return whether an assigned singing backend can sing CESN."""
        with self._lock:
            return self.right_enabled or self._middle_can_route("sing")

    @property
    def safe(self) -> bool:
        """Return whether at least one transport-compatible slot is loaded."""
        with self._lock:
            return (
                self._left is not None or self._middle_supported() or self.right_enabled
            )

    @staticmethod
    def validate_assignment(
        name: BackendPipeSlotName,
        kind: BackendSlotKind,
        backend: SlotBackend,
        operations: tuple[BackendOperation, ...] = (),
    ) -> None:
        """Validate slot role, operation routing, and worker transport version."""
        is_tts = (
            kind == "tts" and isinstance(backend, CeluneBackend) and not backend.singing
        )
        is_vc = kind == "vc" and isinstance(backend, CeluneVCBackend)
        is_singing = (
            kind == "singing" and isinstance(backend, CeluneBackend) and backend.singing
        )
        if name == "left" and not (is_tts or is_vc):
            raise ValueError("left slot accepts TTS or VC backends only")
        if name == "right" and not is_singing:
            raise ValueError("right slot accepts singing backends only")
        if name == "middle" and not (is_tts or is_vc or is_singing):
            raise ValueError("middle slot accepts TTS, VC, or singing backends only")
        if name != "middle" and operations:
            raise ValueError(
                "operation routing is only configurable for the middle slot"
            )

        expected_operation: Optional[BackendOperation] = None
        if is_tts:
            expected_operation = "say"
        elif is_vc:
            expected_operation = "convert"
        elif is_singing:
            expected_operation = "sing"
        if name == "middle" and any(
            operation != expected_operation for operation in operations
        ):
            raise ValueError("middle slot operation does not match its backend role")

        worker_version = _backend_worker_version(backend)
        if worker_version not in SUPPORTED_CEDTS_VERSIONS:
            raise ValueError("backend worker uses an unsupported CEDTS version")
        if name == "right" and worker_version != CEDTS_VERSION:
            raise ValueError("right slot requires a CEDTS 2.0 worker")

    def assign(
        self,
        name: BackendPipeSlotName,
        kind: BackendSlotKind,
        backend: SlotBackend,
        operations: tuple[BackendOperation, ...] = (),
    ) -> None:
        """Assign a backend with an optional middle-slot operation allow-list."""
        self.validate_assignment(name, kind, backend, operations)
        slot = BackendSlot(name, kind, backend, operations)
        with self._lock:
            if name == "left":
                self._left = slot
            elif name == "middle":
                self._middle = slot
            else:
                self._right = slot

    def clear(self, name: BackendPipeSlotName) -> None:
        """Remove a backend from one slot."""
        with self._lock:
            if name == "left":
                self._left = None
            elif name == "middle":
                self._middle = None
            else:
                self._right = None

    def resolve(self, operation: BackendOperation) -> Optional[BackendSlot]:
        """Resolve an operation to its persistent slot or explicit middle fallback."""
        with self._lock:
            if operation == "sing":
                if self.right_enabled:
                    return self._right
                return self._middle if self._middle_can_route("sing") else None
            if operation == "convert":
                if self._left is not None and self._left.kind == "vc":
                    return self._left
                return self._middle if self._middle_can_route("convert") else None
            if self._left is not None and self._left.kind == "tts":
                return self._left
            return self._middle if self._middle_can_route("say") else None

    def resolve_speech_backend(
        self,
        operation: Literal["say", "sing"],
    ) -> Optional[CeluneBackend]:
        """Return the TTS backend committed to one speech operation."""
        slot = self.resolve(operation)
        if slot is None or isinstance(slot.backend, CeluneVCBackend):
            return None
        return slot.backend

    def _middle_can_route(self, operation: BackendOperation) -> bool:
        """Return whether the middle slot explicitly permits an operation."""
        middle = self._middle
        if middle is None or operation not in middle.operations:
            return False
        if operation == "say":
            return middle.kind == "tts"
        if operation == "convert":
            return middle.kind == "vc"
        return (
            middle.kind == "singing"
            and _supports_unified_vpipe(middle.backend)
            and not (self._left is not None and self._left.kind == "vc")
        )

    def _middle_supported(self) -> bool:
        """Return whether the middle slot explicitly permits a valid operation."""
        middle = self._middle
        return middle is not None and any(
            self._middle_can_route(operation) for operation in middle.operations
        )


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
