# SPDX-License-Identifier: Apache-2.0
"""Submission-order coordination for concurrent speech synthesis."""

import asyncio
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Optional, cast
from unittest import mock

import numpy as np

from celune.celune import Celune
from celune.chroma import AudioRGBGlow
from celune.constants import BASE_SR, PipelineStates
from celune.core.concurrency import InferencePriority, PriorityInferenceScheduler
from celune.dataclasses.pipeline import SpeechRequest
from celune.pipeline import buffering, generation
from celune.pipeline.captions import (
    CaptionAlignmentWorker,
    register_playback_source,
)
from celune.pipeline.sequencing import get_speech_sequencer

from ..support import FakeStream, make_pipeline_engine
from .helpers import run_playback_worker


def test_speech_sequencer_stages_later_audio_until_prior_source_finishes() -> None:
    """Host chunks and done markers follow submission order, not generation order."""
    engine = cast(Celune, make_pipeline_engine())
    sequencer = get_speech_sequencer(engine)
    first = sequencer.register_request(
        SpeechRequest("first", "first", pipeline_reserved=False)
    )
    second = sequencer.register_request(
        SpeechRequest("second", "second", pipeline_reserved=False)
    )
    assert first.sequence_id is not None
    assert second.sequence_id is not None
    register_playback_source(
        engine,
        1,
        kind="speech",
        sequence_id=first.sequence_id,
    )
    register_playback_source(
        engine,
        2,
        kind="speech",
        sequence_id=second.sequence_id,
    )
    events: list[str] = []

    def enqueue(label: str) -> bool:
        events.append(label)
        return True

    assert sequencer.route_chunk(engine, 1, lambda: enqueue("first audio")) is None
    events.append("first audio")
    assert sequencer.route_chunk(engine, 2, lambda: enqueue("second audio"))
    assert sequencer.route_done(2, lambda: enqueue("second done"))
    assert sequencer.route_done(1, lambda: enqueue("first done")) is None
    events.append("first done")
    assert events == ["first audio", "first done"]

    sequencer.generation_finished(engine, first.sequence_id)
    sequencer.source_finished(engine, 1)

    assert events == [
        "first audio",
        "first done",
        "second audio",
        "second done",
    ]
    sequencer.generation_finished(engine, second.sequence_id)
    sequencer.source_finished(engine, 2)
    assert not sequencer.has_pending


def test_speech_sequencer_drops_chunks_for_cancelled_staged_request() -> None:
    """Per-request cancellation cannot leak staged host audio into playback."""
    engine = cast(Celune, make_pipeline_engine())
    sequencer = get_speech_sequencer(engine)
    first = sequencer.register_request(
        SpeechRequest("first", "first", pipeline_reserved=False)
    )
    cancel_event = threading.Event()
    second = sequencer.register_request(
        SpeechRequest(
            "second",
            "second",
            pipeline_reserved=False,
            cancel_event=cancel_event,
        )
    )
    assert first.sequence_id is not None
    assert second.sequence_id is not None
    sequencer.register_source(first.sequence_id, 1)
    sequencer.register_source(second.sequence_id, 2)
    cancel_event.set()
    assert not sequencer.route_chunk(engine, 2, lambda: True)


def test_playback_mixes_sequenced_utterances_without_overlap() -> None:
    """The playback host never mixes two submitted speech utterances together."""
    engine = cast(Celune, make_pipeline_engine())
    engine.sentinel = PipelineStates.TERMINATE
    engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
    engine.dev = False
    engine.idle_callback = mock.Mock()
    engine.queue_avail_callback = mock.Mock()
    engine.glow = cast(
        AudioRGBGlow,
        SimpleNamespace(schedule=mock.Mock()),
    )
    sequencer = get_speech_sequencer(engine)
    first = sequencer.register_request(
        SpeechRequest("first", "first", pipeline_reserved=False)
    )
    second = sequencer.register_request(
        SpeechRequest("second", "second", pipeline_reserved=False)
    )
    assert first.sequence_id is not None
    assert second.sequence_id is not None
    register_playback_source(
        engine,
        1,
        kind="speech",
        sequence_id=first.sequence_id,
    )
    register_playback_source(
        engine,
        2,
        kind="speech",
        sequence_id=second.sequence_id,
    )

    second_audio = np.full((2400, 2), 0.3, dtype=np.float32)
    first_audio = np.full((2400, 2), 0.2, dtype=np.float32)
    assert buffering.queue_playback_chunk(engine, 2, second_audio, BASE_SR)
    assert buffering.queue_playback_done(engine, 2)
    assert buffering.queue_playback_chunk(engine, 1, first_audio, BASE_SR)
    assert buffering.queue_playback_done(engine, 1)
    sequencer.generation_finished(engine, first.sequence_id)
    sequencer.generation_finished(engine, second.sequence_id)
    engine.audio_queue.put(engine.sentinel)
    fake_stream = FakeStream()

    with mock.patch(
        "celune.pipeline.playback.sd.OutputStream",
        return_value=fake_stream,
    ):
        asyncio.run(run_playback_worker(engine))

    audio = np.concatenate(fake_stream.written)
    assert audio.shape == (4800, 2)
    np.testing.assert_allclose(audio[:2400], 0.2, atol=1e-6)
    np.testing.assert_allclose(audio[2400:], 0.3, atol=1e-6)
    start_sources = [
        message
        for message, _severity in cast(SimpleNamespace, engine).messages
        if "[PLAY] playback_start" in message
    ]
    assert len(start_sources) == 2
    assert "source=1" in start_sources[0]
    assert "source=2" in start_sources[1]


def test_generation_worker_dispatches_different_slots_concurrently() -> None:
    """Independent backend requests can synthesize at the same time."""
    engine = make_pipeline_engine()
    engine.backend.worker_running = True
    engine.right_backend = SimpleNamespace(worker_running=True)
    engine.sentinel = object()
    engine._speech_generation = 0
    engine.text_queue.put(
        SpeechRequest(
            "left",
            "left",
            pipeline_reserved=False,
            backend_slot="left",
        )
    )
    engine.text_queue.put(
        SpeechRequest(
            "right",
            "right",
            pipeline_reserved=False,
            backend_slot="right",
        )
    )
    engine.text_queue.put(engine.sentinel)
    overlap = threading.Barrier(2)

    def generate(
        _engine: Celune,
        _request: SpeechRequest,
        _caption_worker: Optional[CaptionAlignmentWorker],
        _reload_language_model: Callable[[Optional[str]], None],
    ) -> None:
        overlap.wait(timeout=2)

    with mock.patch.object(generation, "_process_generation_request", generate):
        asyncio.run(generation.generation_worker_job(cast(Celune, engine), mock.Mock()))


def test_inference_scheduler_runs_distinct_speech_lanes_concurrently() -> None:
    """Independent backend lanes may overlap on the shared inference scheduler."""
    scheduler = PriorityInferenceScheduler()
    left_entered = threading.Event()
    right_entered = threading.Event()
    release = threading.Event()

    def run_lane(lane: str, entered: threading.Event) -> None:
        with scheduler.inference(InferencePriority.SPEECH, lane=lane):
            entered.set()
            release.wait(timeout=2)

    left = threading.Thread(target=run_lane, args=("left", left_entered))
    right = threading.Thread(target=run_lane, args=("right", right_entered))
    left.start()
    assert left_entered.wait(timeout=2)
    right.start()
    try:
        assert right_entered.wait(timeout=1)
    finally:
        release.set()
    left.join(timeout=2)
    right.join(timeout=2)
    assert not left.is_alive()
    assert not right.is_alive()
