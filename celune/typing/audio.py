# SPDX-License-Identifier: Apache-2.0
"""Audio capture, recognition, and streaming callback aliases."""

from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Optional, Protocol

from .aliases import AudioChunk

if TYPE_CHECKING:
    import numpy as np

    # noinspection PyProtectedMember
    from ..audio.duplex import _AudioProcessor


class _OnlineStream(Protocol):
    """Minimal streaming contract exposed by sherpa-onnx."""

    def accept_waveform(self, sample_rate: int, samples: "np.ndarray") -> None:
        """Append mono samples to this streaming recognizer."""


class _KeywordSpotter(Protocol):
    """Minimal keyword-spotting operations used by this adapter."""

    def create_stream(self) -> _OnlineStream:
        """Create a stream with the configured wake phrases."""

    def is_ready(self, stream: _OnlineStream) -> bool:
        """Return whether the stream has enough frames to decode."""

    def decode_stream(self, stream: _OnlineStream) -> None:
        """Decode the next available frames."""

    def get_result(self, stream: _OnlineStream) -> str:
        """Return one detected keyword, or an empty string."""

    def reset_stream(self, stream: _OnlineStream) -> None:
        """Reset the stream after a detected keyword."""


type CaptureKind = Literal["microphone", "converted"]
type CaptureItem = tuple[CaptureKind, AudioChunk, int]

type TranscriptCallback = Callable[[str], None]
type TranscriptionCallback = Callable[[str, Optional[Exception]], None]
type RecordingErrorCallback = Callable[[Exception], None]
type RecordingStoppingCallback = Callable[[], None]
type RecordingItem = tuple[AudioChunk, bool]

type VoiceSessionStateCallback = Callable[[str], None]
type VoiceSessionPartialCallback = Callable[[str], None]
type VoiceSessionCompleteCallback = Callable[[str, Optional[Exception]], None]
type VoiceSessionErrorCallback = Callable[[Exception], None]

type KeywordSpotterFactory = Callable[..., _KeywordSpotter]
type KeywordTokenizer = Callable[..., object]
type ArchiveDownloader = Callable[[str, Path], None]
type AudioProcessorFactory = Callable[..., "_AudioProcessor"]
type WhisperCppDownloader = Callable[
    [Path, bool, Optional[Callable[[Optional[float], Optional[float]], None]]],
    Path,
]
