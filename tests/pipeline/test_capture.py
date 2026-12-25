# SPDX-License-Identifier: Apache-2.0
"""Tests for request-scoped Persona speech capture."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional, cast
from unittest import mock

import numpy as np

from celune.celune import Celune
from celune.pipeline import submission
from celune.pipeline.capture import SpeechCapture, use_speech_capture
from celune.typing.pipeline import SpeechStreamQueue


def test_queue_speech_forwards_each_captured_utterance_in_order() -> None:
    """Capture multiple queued utterances without changing host playback."""
    capture = SpeechCapture()
    chunks = (
        np.full((4, 2), 0.25, dtype=np.float32),
        np.full((4, 2), -0.25, dtype=np.float32),
    )
    accepted_streams: list[SpeechStreamQueue] = []

    def accept_speech(
        _engine: Celune,
        _text: str,
        *,
        stream_queue: Optional[SpeechStreamQueue],
        **_kwargs: object,
    ) -> bool:
        assert stream_queue is not None
        accepted_streams.append(stream_queue)
        stream_queue.put(chunks[len(accepted_streams) - 1])
        stream_queue.put(None)
        return True

    with (
        use_speech_capture(capture),
        mock.patch(
            "celune.pipeline.submission._queue_speech_request",
            side_effect=accept_speech,
        ),
    ):
        engine = cast(Celune, SimpleNamespace())
        assert submission.queue_speech(engine, "first")
        assert submission.queue_speech(engine, "second")

    capture.finish()
    assert len(accepted_streams) == 2
    for expected in chunks:
        actual = capture.stream_queue.get(timeout=1.0)
        assert isinstance(actual, np.ndarray)
        assert np.array_equal(actual, expected)
    assert capture.stream_queue.get(timeout=1.0) is None
