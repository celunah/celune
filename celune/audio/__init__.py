"""Celune's host-audio, resampling, and DSP implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING
from collections.abc import Callable

if TYPE_CHECKING:
    from ..typing.aliases import AudioChunk


def __getattr__(name: str) -> Callable[..., AudioChunk]:
    """Load selected audio helpers on demand from their owning modules."""
    if name == "pad_note":
        from .dsp import pad_note

        return pad_note
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
