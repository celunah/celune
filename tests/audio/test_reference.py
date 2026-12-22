# SPDX-License-Identifier: Apache-2.0
"""Tests for the bounded final-playback reference tap."""

from __future__ import annotations

import queue

import numpy as np
import pytest

from celune.audio.reference import PlaybackReferenceAligner, PlaybackReferenceTap


def test_reference_tap_copies_and_timestamps_final_mix() -> None:
    """Keep a stable sample copy and preserve output timing metadata."""
    tap = PlaybackReferenceTap()
    subscriber = tap.subscribe(maxsize=1)
    audio = np.ones((480, 2), dtype=np.float32)

    assert tap.publish(
        audio,
        sample_rate=48000,
        submitted_at=12.5,
        output_latency_seconds=0.04,
    )
    audio.fill(0.0)

    frame = subscriber.get_nowait()
    assert frame.sequence == 1
    assert frame.sample_rate == 48000
    assert frame.submitted_at == 12.5
    assert frame.output_latency_seconds == 0.04
    assert frame.discontinuity_before
    np.testing.assert_array_equal(frame.audio, np.ones((480, 2), dtype=np.float32))


def test_reference_tap_marks_queue_overflow_as_discontinuity() -> None:
    """Drop references rather than blocking the playback writer on a full queue."""
    tap = PlaybackReferenceTap()
    subscriber = tap.subscribe(maxsize=1)
    audio = np.zeros((480, 2), dtype=np.float32)

    assert tap.publish(
        audio,
        sample_rate=48000,
        submitted_at=1.0,
        output_latency_seconds=0.0,
    )
    assert not tap.publish(
        audio,
        sample_rate=48000,
        submitted_at=1.01,
        output_latency_seconds=0.0,
    )
    assert tap.dropped_blocks == 1
    assert subscriber.get_nowait().sequence == 1

    assert tap.publish(
        audio,
        sample_rate=48000,
        submitted_at=1.02,
        output_latency_seconds=0.0,
    )
    next_frame = subscriber.get_nowait()
    assert next_frame.sequence == 3
    assert next_frame.discontinuity_before


def test_reference_aligner_resamples_and_downmixes_timestamped_audio() -> None:
    """Align 48 kHz stereo output onto a 44.1 kHz mono capture frame."""
    tap = PlaybackReferenceTap()
    subscriber = tap.subscribe(maxsize=1)
    audio = np.column_stack(
        (np.full(480, 0.2, dtype=np.float32), np.full(480, 0.4, dtype=np.float32))
    )
    assert tap.publish(
        audio,
        sample_rate=48000,
        submitted_at=10.0,
        output_latency_seconds=0.03,
    )
    aligner = PlaybackReferenceAligner(subscriber)

    far, discontinuity = aligner.align(
        captured_at=10.0,
        sample_count=441,
        sample_rate=44100,
        channels=1,
    )

    assert far.shape == (441, 1)
    np.testing.assert_allclose(far, 0.3, atol=1e-6)
    assert discontinuity
    tap.unsubscribe(subscriber)


def test_reference_aligner_reports_silence_and_reference_gaps() -> None:
    """Use silence without a render block and reset after an explicit gap."""
    tap = PlaybackReferenceTap()
    subscriber = tap.subscribe(maxsize=2)
    aligner = PlaybackReferenceAligner(subscriber)

    silence, gap_before_audio = aligner.align(1.0, 480, 48000, 1)
    assert not gap_before_audio
    assert not np.any(silence)

    tap.mark_discontinuity()
    assert tap.publish(
        np.ones((480, 2), dtype=np.float32),
        sample_rate=48000,
        submitted_at=1.01,
        output_latency_seconds=0.0,
    )
    far, discontinuity = aligner.align(1.01, 480, 48000, 1)
    assert discontinuity
    np.testing.assert_array_equal(far, np.ones((480, 1), dtype=np.float32))
    tap.unsubscribe(subscriber)


def test_reference_tap_rejects_multiple_subscribers() -> None:
    """Keep reference consumption single-owner so block ordering stays explicit."""
    tap = PlaybackReferenceTap()
    tap.subscribe()

    with pytest.raises(RuntimeError, match="already has a subscriber"):
        tap.subscribe()


def test_unsubscribe_discards_pending_reference_audio() -> None:
    """Do not deliver stale reference samples into a later audio session."""
    tap = PlaybackReferenceTap()
    subscriber = tap.subscribe(maxsize=1)
    audio = np.zeros((480, 2), dtype=np.float32)
    assert tap.publish(
        audio,
        sample_rate=48000,
        submitted_at=2.0,
        output_latency_seconds=0.0,
    )

    tap.unsubscribe(subscriber)
    with pytest.raises(queue.Empty):
        subscriber.get_nowait()
    assert not tap.publish(
        audio,
        sample_rate=48000,
        submitted_at=2.01,
        output_latency_seconds=0.0,
    )
