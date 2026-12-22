# SPDX-License-Identifier: Apache-2.0
"""Bounded playback-reference handoff for duplex audio processing."""

from __future__ import annotations

import queue
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..typing.aliases import AudioChunk


@dataclass(frozen=True)
class PlaybackReferenceFrame:
    """One final-mix block submitted to the output device."""

    sequence: int
    audio: AudioChunk
    sample_rate: int
    submitted_at: float
    output_latency_seconds: float
    discontinuity_before: bool


class PlaybackReferenceTap:
    """Publish final-mix blocks without allowing consumers to stall playback."""

    def __init__(self) -> None:
        """Initialize an inactive, single-subscriber reference tap."""
        self._lock = threading.Lock()
        self._queue: queue.Queue[PlaybackReferenceFrame] | None = None
        self._sequence = 0
        self._dropped_blocks = 0
        self._discontinuity_pending = True

    @property
    def dropped_blocks(self) -> int:
        """Return the number of reference blocks dropped for a full queue."""
        with self._lock:
            return self._dropped_blocks

    def subscribe(self, maxsize: int = 4) -> queue.Queue[PlaybackReferenceFrame]:
        """Create one bounded consumer queue for a duplex audio session."""
        if maxsize <= 0:
            raise ValueError("playback reference queue size must be positive")
        with self._lock:
            if self._queue is not None:
                raise RuntimeError("playback reference tap already has a subscriber")
            subscriber: queue.Queue[PlaybackReferenceFrame] = queue.Queue(
                maxsize=maxsize
            )
            self._queue = subscriber
            self._discontinuity_pending = True
            return subscriber

    def unsubscribe(self, subscriber: queue.Queue[PlaybackReferenceFrame]) -> None:
        """Detach the matching consumer and discard its queued reference audio."""
        with self._lock:
            if self._queue is not subscriber:
                return
            self._clear_queue(subscriber)
            self._queue = None
            self._discontinuity_pending = True

    def publish(
        self,
        audio: AudioChunk,
        *,
        sample_rate: int,
        submitted_at: float,
        output_latency_seconds: float,
    ) -> bool:
        """Copy and enqueue one output block, returning immediately on overflow."""
        with self._lock:
            subscriber = self._queue
            if subscriber is None:
                return False

            self._sequence += 1
            frame = PlaybackReferenceFrame(
                sequence=self._sequence,
                audio=np.array(audio, dtype=np.float32, copy=True),
                sample_rate=sample_rate,
                submitted_at=submitted_at,
                output_latency_seconds=output_latency_seconds,
                discontinuity_before=self._discontinuity_pending,
            )
            try:
                subscriber.put_nowait(frame)
            except queue.Full:
                self._dropped_blocks += 1
                self._discontinuity_pending = True
                return False

            self._discontinuity_pending = False
            return True

    def mark_discontinuity(self, *, clear_pending: bool = True) -> None:
        """Flag the next reference block after output abort or stream restart."""
        with self._lock:
            self._discontinuity_pending = True
            if clear_pending and self._queue is not None:
                self._clear_queue(self._queue)

    @staticmethod
    def _clear_queue(subscriber: queue.Queue[PlaybackReferenceFrame]) -> None:
        """Discard queued references without waiting for a consumer."""
        while True:
            try:
                subscriber.get_nowait()
            except queue.Empty:
                return
            subscriber.task_done()


def _reference_channels(audio: AudioChunk, channels: int) -> np.ndarray:
    """Convert final-mix channels to the capture processor's mono/stereo layout."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or samples.shape[1] == 0:
        return np.zeros((0, channels), dtype=np.float32)
    if channels == 1:
        return np.asarray(
            np.mean(samples, axis=1, dtype=np.float32),
            dtype=np.float32,
        )[:, None]
    if samples.shape[1] == 1:
        return np.repeat(samples, 2, axis=1)
    return samples[:, :2]


class PlaybackReferenceAligner:
    """Resample timestamped render blocks onto the microphone sample timeline."""

    def __init__(
        self,
        subscriber: queue.Queue[PlaybackReferenceFrame],
        max_history_seconds: float = 2.0,
    ) -> None:
        """Bind one bounded render queue and cap retained history."""
        self._subscriber = subscriber
        self._max_history_seconds = max(0.1, max_history_seconds)
        self._segments: deque[PlaybackReferenceFrame] = deque()
        self._output_latency_seconds = 0.0

    @property
    def output_latency_seconds(self) -> float:
        """Return the most recently reported output-device latency."""
        return self._output_latency_seconds

    def align(
        self,
        captured_at: float,
        sample_count: int,
        sample_rate: int,
        channels: int,
    ) -> tuple[AudioChunk, bool]:
        """Return render samples on the capture clock and report reference gaps."""
        if sample_count < 0 or sample_rate <= 0 or channels not in {1, 2}:
            raise ValueError("invalid microphone frame geometry")
        reference_gap = self._drain_references()
        far = np.zeros((sample_count, channels), dtype=np.float32)
        if sample_count == 0:
            return far, reference_gap

        while self._segments:
            oldest = self._segments[0]
            oldest_end = oldest.submitted_at + len(oldest.audio) / oldest.sample_rate
            if oldest_end > captured_at:
                break
            self._segments.popleft()

        capture_end = captured_at + sample_count / sample_rate
        target_times = (
            captured_at + np.arange(sample_count, dtype=np.float64) / sample_rate
        )
        for segment in self._segments:
            segment_audio = _reference_channels(segment.audio, channels)
            if segment_audio.size == 0:
                continue
            segment_end = (
                segment.submitted_at + len(segment_audio) / segment.sample_rate
            )
            overlap = (target_times >= segment.submitted_at) & (
                target_times < segment_end
            )
            if not np.any(overlap):
                continue
            source_times = segment.submitted_at + (
                np.arange(len(segment_audio), dtype=np.float64) / segment.sample_rate
            )
            for channel in range(channels):
                far[overlap, channel] = np.interp(
                    target_times[overlap],
                    source_times,
                    segment_audio[:, channel],
                    left=0.0,
                    right=float(segment_audio[-1, channel]),
                )

        cutoff = capture_end - self._max_history_seconds
        while self._segments:
            oldest = self._segments[0]
            oldest_end = oldest.submitted_at + len(oldest.audio) / oldest.sample_rate
            if oldest_end >= cutoff:
                break
            self._segments.popleft()
        return far, reference_gap

    def _drain_references(self) -> bool:
        """Drain available output blocks and forget history across any gap."""
        reference_gap = False
        while True:
            try:
                frame = self._subscriber.get_nowait()
            except queue.Empty:
                return reference_gap
            self._subscriber.task_done()
            if frame.discontinuity_before:
                self._segments.clear()
                reference_gap = True
            self._output_latency_seconds = frame.output_latency_seconds
            self._segments.append(frame)
