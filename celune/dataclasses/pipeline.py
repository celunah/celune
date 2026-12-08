# SPDX-License-Identifier: Apache-2.0
"""Speech pipeline dataclasses."""

from __future__ import annotations

import time
import queue
import threading
from pathlib import Path
from typing import Literal, Union, Optional
from dataclasses import field, dataclass

import numpy as np
import numpy.typing as npt

from ..constants import N_A_NUMERIC
from ..typing.aliases import AudioChunk, AudioChunks


@dataclass(frozen=True)
class PreparedSpeechAudio:
    """Generated section audio kept in order for deferred playback."""

    sections: tuple[AudioChunk, ...]


@dataclass(frozen=True)
class CaptionAlignmentSection:
    """Known audio and transcript ranges for one prepared speech passage."""

    audio_start_frame: int
    audio_end_frame: int
    transcript_word_start: int
    transcript_word_end: int
    display_word_start: int
    display_word_end: int


@dataclass(frozen=True)
class SpeechRequest:
    """Queued speech input, submission time, and output persistence preference."""

    text: str
    display_text: str
    language: str = "Auto"
    save: bool = True
    stream_queue: Optional[queue.Queue[Optional[Union[AudioChunk, Exception]]]] = None
    pipeline_reserved: bool = True
    play_audio: bool = True
    speed: Optional[float] = None
    instructions: Optional[str] = None
    normalize: bool = False
    silent_retry_count: int = 0
    generation: int = 0
    synthesis_sections: tuple[str, ...] = ()
    audio_capture_queue: Optional[
        queue.Queue[Union[PreparedSpeechAudio, Exception]]
    ] = None
    prepared_audio: Optional[AudioChunk] = None
    playback_source_queue: Optional[queue.Queue[Union[int, Exception]]] = None
    caption_alignment_sections: tuple[CaptionAlignmentSection, ...] = ()
    restore_status: Optional[str] = None
    submitted_at: float = field(default_factory=time.monotonic)
    request_id: Optional[str] = None
    cancel_event: Optional[threading.Event] = None
    backend_slot: Literal["left", "right"] = "left"
    sequence_id: Optional[int] = None
    kept_sfx_audio: Optional[AudioChunks] = None
    pause: float = 0.0


@dataclass(frozen=True)
class AudioInputRequest:
    """Engine-level audio input accepted for future non-TTS modes."""

    audio: npt.NDArray[np.float32]
    sample_rate: int
    label: str = "audio input"
    f0_condition: Optional[bool] = None
    log_playback: bool = True
    reset_ready_announcement: bool = True


@dataclass(frozen=True)
class VoiceConversionRequest:
    """Audio input plus target voice metadata for voice conversion backends."""

    source_audio: npt.NDArray[np.float32]
    sample_rate: int
    target_voice: Optional[str] = None
    target_character: Optional[str] = None
    target_references: tuple[Path, ...] = ()
    label: str = "audio input"
    f0_condition: Optional[bool] = None


@dataclass(frozen=True)
class AudioOutput:
    """Decoded playable audio returned by speech or conversion pipelines."""

    audio: npt.NDArray[np.float32]
    sample_rate: int
    label: str = "audio output"


@dataclass(frozen=True)
class SpeechDone:
    """Playback completion marker for one generated utterance."""

    saved_path: Optional[str] = None
    analysis_audio: Optional[AudioChunk] = None


@dataclass(frozen=True)
class PlaybackChunk:
    """One playback-source chunk routed through the shared DSP mixer."""

    source_id: int
    audio: npt.NDArray[np.float32]
    sample_rate: int
    timing: Optional[SpeechTiming] = None
    generation: int = 0


@dataclass(frozen=True)
class PlaybackSourceDone:
    """Completion marker for one playback source in the shared DSP mixer."""

    source_id: int
    release_pipeline: bool = False
    notify_idle: bool = True
    saved_path: Optional[str] = None
    analysis_audio: Optional[AudioChunk] = None
    generation: int = 0
    analysis_text: Optional[str] = None
    analysis_language: Optional[str] = None
    analysis_backend: Optional[str] = None
    analysis_latency_ms: Optional[float] = None
    analysis_realtime_speed: Optional[float] = None


@dataclass(frozen=True)
class CaptionPlaybackSegment:
    """Map one generated text chunk onto its queued playback frames."""

    start_frame: int
    end_frame: int
    word_start: int
    word_end: int
    timing_words: tuple[str, ...] = ()
    word_start_frames: tuple[int, ...] = ()


@dataclass(frozen=True)
class CaptionPlaybackSection:
    """Map one generated CESN section onto its queued playback frames."""

    start_frame: int
    end_frame: int
    display_text: str


@dataclass
class CaptionPlaybackState:
    """Track spoken words or sung sections for one playback source."""

    total_words: int
    segments: list[CaptionPlaybackSegment] = field(default_factory=list)
    section_segments: list[CaptionPlaybackSection] = field(default_factory=list)
    active_section_index: Optional[int] = None
    section_audio_frames: int = 0
    pending_section_start: Optional[int] = None
    pending_section_text: Optional[str] = None


@dataclass
class SpeechTiming:
    """Timing data from request submission through generated speech playback."""

    start_time: float
    first_chunk_time: Optional[float] = None
    first_playback_time: Optional[float] = None
    worker_started_time: Optional[float] = None
    preparation_duration_ms: Optional[float] = None
    normalization_duration_ms: Optional[float] = None
    inference_wait_duration_ms: Optional[float] = None
    language_resolution_duration_ms: Optional[float] = None
    language_reload_duration_ms: Optional[float] = None
    backend_started_time: Optional[float] = None
    backend_first_frame_time: Optional[float] = None
    first_audio_queued_time: Optional[float] = None
    writer_submitted_time: Optional[float] = None

    def mark_first_chunk(self) -> None:
        """Record when the pipeline has its first usable audio chunk."""
        if self.first_chunk_time is None:
            self.first_chunk_time = time.monotonic()

    def mark_first_playback(self, timestamp: Optional[float] = None) -> None:
        """Record when the first audio chunk is sent to the output stream."""
        if self.first_playback_time is None:
            self.first_playback_time = (
                time.monotonic() if timestamp is None else timestamp
            )

    def mark_first_audio_queued(self, timestamp: Optional[float] = None) -> None:
        """Record when the first audio chunk enters Celune's playback queue."""
        if self.first_audio_queued_time is None:
            self.first_audio_queued_time = (
                time.monotonic() if timestamp is None else timestamp
            )

    def ttfc_ms(self) -> float:
        """Return time to the first usable pipeline audio chunk in milliseconds.

        Returns:
            float: Elapsed milliseconds until the first usable chunk is buffered.
        """
        if self.first_chunk_time is None:
            return N_A_NUMERIC
        return (self.first_chunk_time - self.start_time) * 1000

    def ttfp_seconds(self) -> float:
        """Return time until the first audio chunk reaches the output stream.

        Returns:
            float: Elapsed seconds until the first chunk reaches the output stream.
        """
        if self.first_playback_time is None:
            return N_A_NUMERIC
        return self.first_playback_time - self.start_time
