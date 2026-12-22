# SPDX-License-Identifier: Apache-2.0
"""Tests for the optional aligned near/far WebRTC processor adapter."""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from celune.audio.duplex import DuplexAudioProcessor


class FakeProcessor:
    """Record native-provider calls without loading an audio model."""

    def __init__(self) -> None:
        self.processed: list[tuple[np.ndarray, np.ndarray]] = []
        self.reset_count = 0
        self.stream_delay_ms = 0

    def process(self, near: np.ndarray, far: np.ndarray) -> np.ndarray:
        self.processed.append((near.copy(), far.copy()))
        return near - far

    def reset(self) -> None:
        self.reset_count += 1


def test_duplex_processor_builds_webrtc_with_aec_and_noise_suppression() -> None:
    """Enable AEC and noise suppression while leaving AGC disabled."""
    options: dict[str, object] = {}
    fake = FakeProcessor()

    def factory(**kwargs: object) -> FakeProcessor:
        options.update(kwargs)
        return fake

    DuplexAudioProcessor(
        sample_rate=48000,
        channels=2,
        stream_delay_ms=80,
        processor_factory=factory,
    )

    assert options == {
        "sample_rate": 48000,
        "num_channels": 2,
        "echo_cancellation": True,
        "noise_suppression": True,
        "auto_gain_control": False,
        "stream_delay_ms": 80,
    }


def test_duplex_processor_flattens_stereo_and_restores_frame_shape() -> None:
    """Pass WebRTC interleaved samples and preserve Celune's frame-major shape."""
    fake = FakeProcessor()
    processor = DuplexAudioProcessor(
        sample_rate=48000,
        channels=2,
        processor_factory=lambda **_kwargs: fake,
    )
    near = np.full((480, 2), 0.5, dtype=np.float32)
    far = np.full((480, 2), 0.1, dtype=np.float32)

    cleaned = processor.process(near, far)

    assert cleaned.shape == near.shape
    np.testing.assert_allclose(cleaned, 0.4)
    assert fake.processed[0][0].shape == (960,)
    assert fake.processed[0][1].shape == (960,)


def test_duplex_processor_rejects_misaligned_blocks() -> None:
    """Never pass mismatched near and far durations into WebRTC AEC."""
    processor = DuplexAudioProcessor(
        sample_rate=48000,
        processor_factory=lambda **_kwargs: FakeProcessor(),
    )

    with pytest.raises(ValueError, match="blocks must align"):
        processor.process(
            np.zeros((480,), dtype=np.float32),
            np.zeros((479,), dtype=np.float32),
        )


def test_duplex_processor_updates_provider_delay_hint() -> None:
    """Feed the output device latency estimate into WebRTC AEC."""
    fake = FakeProcessor()
    processor = DuplexAudioProcessor(
        sample_rate=48000,
        processor_factory=lambda **_kwargs: fake,
    )

    processor.set_stream_delay_ms(75)

    assert fake.stream_delay_ms == 75


def test_duplex_processor_resets_provider_state() -> None:
    """Allow the session to flush adaptive filters after reference loss."""
    fake = FakeProcessor()
    processor = DuplexAudioProcessor(
        sample_rate=48000,
        processor_factory=lambda **_kwargs: fake,
    )

    processor.reset()

    assert fake.reset_count == 1


def test_duplex_processor_reports_missing_optional_provider() -> None:
    """Explain how to install the native AEC when it is not present."""
    with (
        mock.patch(
            "celune.audio.duplex.importlib.import_module",
            side_effect=ImportError("not installed"),
        ),
        pytest.raises(RuntimeError, match="optional 'duplex-voice' extra"),
    ):
        DuplexAudioProcessor(sample_rate=48000)


def test_duplex_processor_validates_stream_configuration() -> None:
    """Reject configurations the provider adapter cannot process safely."""
    with pytest.raises(ValueError, match="sample rate must be positive"):
        DuplexAudioProcessor(
            sample_rate=0, processor_factory=lambda **_kwargs: FakeProcessor()
        )
    with pytest.raises(ValueError, match="mono or stereo"):
        DuplexAudioProcessor(
            sample_rate=48000,
            channels=3,
            processor_factory=lambda **_kwargs: FakeProcessor(),
        )
    with pytest.raises(ValueError, match="cannot be negative"):
        DuplexAudioProcessor(
            sample_rate=48000,
            stream_delay_ms=-1,
            processor_factory=lambda **_kwargs: FakeProcessor(),
        )
