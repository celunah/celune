# SPDX-License-Identifier: Apache-2.0
"""Optional WebRTC audio processing for aligned near/far duplex audio."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Protocol, cast

import numpy as np

from ..typing.aliases import AudioChunk


class _AudioProcessor(Protocol):
    """Minimal contract exposed by the optional WebRTC binding."""

    def process(self, near: np.ndarray, far: np.ndarray) -> np.ndarray:
        """Cancel far-end echo and suppress noise from one aligned block."""
        raise NotImplementedError("protocol not defined")

    stream_delay_ms: int

    def reset(self) -> None:
        """Reset adaptive filters after reference discontinuity."""
        raise NotImplementedError("protocol not defined")


AudioProcessorFactory = Callable[..., _AudioProcessor]


class DuplexAudioProcessor:
    """Apply WebRTC AEC and noise suppression to a matched audio block pair."""

    def __init__(
        self,
        sample_rate: int,
        channels: int = 1,
        stream_delay_ms: int = 0,
        processor_factory: AudioProcessorFactory | None = None,
    ) -> None:
        """Create an optional WebRTC processor for aligned near/far audio.

        Args:
            sample_rate: Shared microphone and playback sample rate.
            channels: Shared channel count, either mono or stereo.
            stream_delay_ms: Estimated render-to-capture delay used by WebRTC AEC.
            processor_factory: Test seam for the optional native binding.

        Raises:
            ValueError: If the sample rate, channel count, or delay is invalid.
            RuntimeError: If the optional ``duplex-voice`` extra is unavailable.
        """
        if sample_rate <= 0:
            raise ValueError("duplex audio sample rate must be positive")
        if channels not in {1, 2}:
            raise ValueError("duplex audio supports mono or stereo input")
        if stream_delay_ms < 0:
            raise ValueError("duplex audio stream delay cannot be negative")

        self._channels = channels
        self._processor = self._create_processor(
            sample_rate,
            channels,
            stream_delay_ms,
            processor_factory,
        )

    def process(self, near: AudioChunk, far: AudioChunk) -> AudioChunk:
        """Process equally shaped microphone and render-reference blocks.

        Args:
            near: Microphone audio after capture, in mono or frame-major stereo.
            far: Time-aligned final-mix playback reference in the same format.

        Returns:
            AudioChunk: Echo-cancelled and noise-suppressed microphone audio.

        Raises:
            ValueError: If the microphone and reference blocks do not align.
        """
        near_array = np.asarray(near, dtype=np.float32)
        far_array = np.asarray(far, dtype=np.float32)
        if near_array.shape != far_array.shape:
            raise ValueError("duplex microphone and reference blocks must align")
        if near_array.ndim == 2 and near_array.shape[1] != self._channels:
            raise ValueError("duplex audio channel count does not match the processor")
        if near_array.ndim not in {1, 2}:
            raise ValueError("duplex audio must be mono or frame-major multichannel")
        if near_array.ndim == 1 and self._channels != 1:
            raise ValueError("stereo duplex audio must use frame-major channel arrays")
        if near_array.size == 0:
            return np.array(near_array, dtype=np.float32, copy=True)

        output = self._processor.process(
            np.ascontiguousarray(near_array.reshape(-1)),
            np.ascontiguousarray(far_array.reshape(-1)),
        )
        return np.asarray(output, dtype=np.float32).reshape(near_array.shape)

    def reset(self) -> None:
        """Reset adaptive AEC and noise-suppression state after a reference gap."""
        self._processor.reset()

    def set_stream_delay_ms(self, delay_ms: int) -> None:
        """Update WebRTC's render-to-capture delay hint from device timing."""
        if delay_ms < 0:
            raise ValueError("duplex audio stream delay cannot be negative")
        self._processor.stream_delay_ms = delay_ms

    @staticmethod
    def _create_processor(
        sample_rate: int,
        channels: int,
        stream_delay_ms: int,
        processor_factory: AudioProcessorFactory | None,
    ) -> _AudioProcessor:
        """Build the optional native provider without importing it at core startup."""
        if processor_factory is None:
            try:
                module = importlib.import_module("pywebrtc_audio")
            except ImportError as error:
                raise RuntimeError(
                    "Duplex AEC requires the optional 'duplex-voice' extra"
                ) from error
            audio_processor = vars(module).get("AudioProcessor")
            if not callable(audio_processor):
                raise RuntimeError("WebRTC AudioProcessor is unavailable")
            processor_factory = cast(AudioProcessorFactory, audio_processor)
        return processor_factory(
            sample_rate=sample_rate,
            num_channels=channels,
            echo_cancellation=True,
            noise_suppression=True,
            auto_gain_control=False,
            stream_delay_ms=stream_delay_ms,
        )
