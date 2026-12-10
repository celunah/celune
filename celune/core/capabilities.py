# SPDX-License-Identifier: Apache-2.0
"""Helpers for inspecting loaded runtime capabilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..celune import Celune


def speech_backend_capabilities(engine: Celune) -> tuple[bool, bool]:
    """Return whether the loaded runtimes can speak text and sing CESN."""
    pipe = getattr(engine, "backend_pipe", None)
    if pipe is not None:
        return pipe.resolve("say") is not None, pipe.resolve("sing") is not None

    backend = getattr(engine, "backend", None)
    right_backend = getattr(engine, "right_backend", None)
    speech_available = backend is not None and not getattr(backend, "singing", False)
    singing_available = bool(
        getattr(backend, "singing", False) or getattr(right_backend, "singing", False)
    )
    return speech_available, singing_available
