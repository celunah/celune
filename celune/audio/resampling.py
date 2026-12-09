# SPDX-License-Identifier: Apache-2.0
"""Dependency-light audio resampling shared by Celune runtimes."""

import math
from typing import Optional

import numpy as np
from scipy.signal import resample_poly


class StreamingResampler:
    """Resample ordered chunks with enough filter context to avoid edge clicks."""

    def __init__(self, source_sample_rate: int, target_sample_rate: int) -> None:
        if source_sample_rate <= 0 or target_sample_rate <= 0:
            raise ValueError("sample rates must be positive")
        factor = math.gcd(source_sample_rate, target_sample_rate)
        self._up = target_sample_rate // factor
        self._down = source_sample_rate // factor
        self._context = math.ceil(10 * max(self._up, self._down) / self._up) + 2
        self._buffer: Optional[np.ndarray] = None
        self._buffer_start = 0
        self._total_input = 0
        self._next_output = 0
        self._closed = False

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Append source samples and return output whose filter context is ready."""
        if self._closed:
            raise RuntimeError("resampler is already finalized")
        chunk = np.asarray(audio, dtype=np.float32)
        if chunk.ndim == 0:
            raise ValueError("audio must have a sample axis")
        if len(chunk) == 0:
            return np.ascontiguousarray(chunk)

        start = self._total_input
        self._total_input += len(chunk)
        if self._buffer is None:
            self._buffer_start = start
            self._buffer = chunk.copy()
        else:
            self._buffer = np.concatenate((self._buffer, chunk), axis=0)

        safe_input_end = max(self._buffer_start, self._total_input - self._context)
        safe_output_end = safe_input_end * self._up // self._down
        output = self._resample_buffer(self._next_output, safe_output_end)
        self._next_output = safe_output_end
        self._discard_old_context(safe_input_end)
        return output

    def finalize(self) -> np.ndarray:
        """Return the remaining output using the same edge padding as one-shot resampling."""
        if self._closed:
            return np.empty((0,), dtype=np.float32)
        self._closed = True
        if self._buffer is None:
            return np.empty((0,), dtype=np.float32)

        output_end = math.ceil(self._total_input * self._up / self._down)
        output = self._resample_buffer(self._next_output, output_end)
        self._buffer = None
        return output

    def _resample_buffer(self, output_start: int, output_end: int) -> np.ndarray:
        """Resample the retained context and select one global output interval."""
        if self._buffer is None or output_end <= output_start:
            return np.empty((0,), dtype=np.float32)
        global_buffer_output_start = self._buffer_start * self._up // self._down
        local_start = output_start - global_buffer_output_start
        local_end = output_end - global_buffer_output_start
        resampled = resample_poly(self._buffer, self._up, self._down, axis=0)
        return np.ascontiguousarray(resampled[local_start:local_end], dtype=np.float32)

    def _discard_old_context(self, safe_input_end: int) -> None:
        """Retain the FIR history and keep the next resampling phase aligned."""
        if self._buffer is None or safe_input_end <= self._buffer_start:
            return
        new_start = max(0, safe_input_end - self._context)
        new_start -= new_start % self._down
        discard_count = new_start - self._buffer_start
        if discard_count > 0:
            self._buffer = self._buffer[discard_count:]
            self._buffer_start = new_start


def resample_audio(
    audio: np.ndarray,
    source_sample_rate: int,
    target_sample_rate: int,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Resample audio with Celune's shared polyphase implementation."""
    if source_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_sample_rate == target_sample_rate:
        return np.ascontiguousarray(audio, dtype=np.float32)

    factor = math.gcd(source_sample_rate, target_sample_rate)
    return np.ascontiguousarray(
        resample_poly(
            np.asarray(audio, dtype=np.float32),
            up=target_sample_rate // factor,
            down=source_sample_rate // factor,
            axis=axis,
        ),
        dtype=np.float32,
    )
