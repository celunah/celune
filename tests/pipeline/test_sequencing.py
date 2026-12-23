# SPDX-License-Identifier: Apache-2.0
"""Submission-order coordination for concurrent speech synthesis."""

import time
import queue
import asyncio
import threading
from types import SimpleNamespace
from typing import Any, Optional, cast
from unittest import mock
from collections.abc import Callable

import numpy as np

from celune.celune import Celune
from celune.chroma import AudioRGBGlow
from celune.pipeline import buffering, generation
from celune.constants import BASE_SR, PipelineStates
from celune.events.bus import runtime_event_bus
from celune.typing.pipeline import SpeechStreamQueue
from celune.core.concurrency import InferencePriority, PriorityInferenceScheduler
from celune.pipeline.captions import (
    CaptionAlignmentWorker,
    register_playback_source,
)
from celune.pipeline.sequencing import get_speech_sequencer
from celune.dataclasses.pipeline import PlaybackSourceDone, SpeechRequest

from .helpers import run_playback_worker
from ..support import FakeStream, make_pipeline_engine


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
    assert engine.playback_source_meta[1]["sequence_id"] == first.sequence_id
    assert isinstance(engine.playback_source_meta[1]["sequence_id"], int)
    events: list[str] = []

    def enqueue(label: str) -> bool:
        events.append(label)
        return True

    assert sequencer.route_chunk(1, lambda: enqueue("first audio")) is None
    events.append("first audio")
    assert sequencer.route_chunk(2, lambda: enqueue("second audio"))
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


def test_speech_wait_completes_only_after_host_playback_drains() -> None:
    """Waiters stay blocked between generation completion and playback drain."""
    engine = cast(Celune, make_pipeline_engine())
    sequencer = get_speech_sequencer(engine)
    request = sequencer.register_request(
        SpeechRequest("spoken", "spoken", pipeline_reserved=False)
    )
    assert request.sequence_id is not None
    register_playback_source(
        engine,
        1,
        kind="speech",
        sequence_id=request.sequence_id,
    )
    engine.playback_source_meta[1]["total_frames"] = 1.0
    assert sequencer.route_done(1, lambda: True) is None

    wait_finished = threading.Event()
    wait_results: list[bool] = []

    def wait_for_speech() -> None:
        wait_results.append(sequencer.wait_until_empty(timeout=1.0))
        wait_finished.set()

    waiter = threading.Thread(target=wait_for_speech)
    waiter.start()
    sequencer.generation_finished(engine, request.sequence_id)
    assert not wait_finished.wait(timeout=0.03)

    sequencer.source_finished(engine, 1)
    assert wait_finished.wait(timeout=1.0)
    waiter.join()
    assert wait_results == [True]


def test_pause_starts_after_source_completion_and_gates_later_host_audio() -> None:
    """Pause delays the next host utterance after source-local completion."""
    engine = cast(Celune, make_pipeline_engine())
    sequencer = get_speech_sequencer(engine)
    first = sequencer.register_request(
        SpeechRequest("first", "first", pipeline_reserved=False, pause=0.1)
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
    engine.playback_source_meta[1]["total_frames"] = 2400
    later_audio_started = threading.Event()
    assert sequencer.route_chunk(
        2,
        lambda: later_audio_started.set() or True,
    )

    sequencer.generation_finished(engine, first.sequence_id)
    sequencer.source_finished(engine, 1)
    assert not later_audio_started.wait(timeout=0.03)
    assert later_audio_started.wait(timeout=1.0)
    assert sequencer.active_sequence == second.sequence_id
    sequencer.invalidate()


def test_cancel_during_host_pause_promotes_later_host_audio() -> None:
    """Cancel an inter-utterance pause without stranding later host audio."""
    engine = cast(Celune, make_pipeline_engine())
    sequencer = get_speech_sequencer(engine)
    cancel_event = threading.Event()
    first = sequencer.register_request(
        SpeechRequest(
            "first",
            "first",
            pipeline_reserved=False,
            cancel_event=cancel_event,
            pause=5.0,
        )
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
    engine.playback_source_meta[1]["total_frames"] = 2400
    later_audio_started = threading.Event()
    assert sequencer.route_done(1, lambda: True) is None
    assert sequencer.route_chunk(
        2,
        lambda: later_audio_started.set() or True,
    )

    sequencer.generation_finished(engine, first.sequence_id)
    sequencer.source_finished(engine, 1)
    assert not later_audio_started.wait(timeout=0.03)
    cancel_event.set()
    assert later_audio_started.wait(timeout=1.0)
    assert sequencer.active_sequence == second.sequence_id
    sequencer.invalidate()


def test_client_only_pause_does_not_delay_stream_completion() -> None:
    """A client stream finishes without waiting for a host-only pause."""
    engine = cast(Celune, make_pipeline_engine())
    sequencer = get_speech_sequencer(engine)
    stream_queue: SpeechStreamQueue = queue.Queue()
    stream_queue.put(None)
    request = sequencer.register_request(
        SpeechRequest(
            "client-only",
            "client-only",
            pipeline_reserved=False,
            play_audio=False,
            stream_queue=stream_queue,
            pause=5.0,
        )
    )
    assert request.sequence_id is not None

    started_at = time.monotonic()
    sequencer.generation_finished(engine, request.sequence_id)

    assert time.monotonic() - started_at < 1.0
    assert stream_queue.get_nowait() is None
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
    assert not sequencer.route_chunk(2, lambda: True)


def test_cancel_sequence_stops_its_sources_without_invalidating_other_audio() -> None:
    """Cancel one speech sequence while preserving unrelated playback sources."""
    engine = cast(Celune, make_pipeline_engine())
    sequencer = get_speech_sequencer(engine)
    request = sequencer.register_request(
        SpeechRequest(
            "interrupted response",
            "interrupted response",
            pipeline_reserved=False,
            request_id="voice-turn",
        )
    )
    assert request.sequence_id is not None
    register_playback_source(
        engine,
        41,
        kind="speech",
        sequence_id=request.sequence_id,
        request_id="voice-turn",
    )
    register_playback_source(engine, 42, kind="sfx")
    cancel_backend = mock.Mock(return_value=True)
    backend = engine.backend
    assert backend is not None
    cast(Any, backend).cancel_active_request = cancel_backend
    engine.active_speech_requests[request.sequence_id] = request

    assert sequencer.cancel_sequence(engine, request.sequence_id)

    assert request.cancel_event is not None and request.cancel_event.is_set()
    assert sequencer.is_source_cancelled(41)
    assert not sequencer.is_source_cancelled(42)
    cancel_backend.assert_called_once_with("voice-turn", wait_for_ack=False)
    assert isinstance(engine.audio_queue.get_nowait(), PlaybackSourceDone)
    assert not sequencer.cancel_sequence(engine, request.sequence_id)


def test_cancelled_speech_source_leaves_overlapping_sfx_playing() -> None:
    """Barge-in removes speech from the mixer but preserves concurrent SFX."""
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
    request = sequencer.register_request(
        SpeechRequest("response", "response", pipeline_reserved=False)
    )
    assert request.sequence_id is not None
    register_playback_source(
        engine,
        51,
        kind="speech",
        sequence_id=request.sequence_id,
    )
    register_playback_source(engine, 52, kind="sfx")
    assert buffering.queue_playback_chunk(
        engine,
        51,
        np.full((2400, 2), 0.2, dtype=np.float32),
        BASE_SR,
    )
    assert buffering.queue_playback_done(engine, 51)
    assert buffering.queue_playback_chunk(
        engine,
        52,
        np.full((2400, 2), 0.3, dtype=np.float32),
        BASE_SR,
    )
    assert buffering.queue_playback_done(engine, 52)
    assert sequencer.cancel_sequence(engine, request.sequence_id)
    sequencer.generation_finished(engine, request.sequence_id)
    engine.audio_queue.put(engine.sentinel)
    fake_stream = FakeStream()

    with mock.patch(
        "celune.pipeline.playback.sd.OutputStream",
        return_value=fake_stream,
    ):
        asyncio.run(run_playback_worker(engine))

    audio = np.concatenate(fake_stream.written)
    assert audio.shape == (2400, 2)
    np.testing.assert_allclose(audio, 0.3, atol=1e-6)
    assert not sequencer.has_pending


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
        SpeechRequest(
            "first",
            "first",
            pipeline_reserved=False,
            request_id="mcp-task-1",
        )
    )
    second = sequencer.register_request(
        SpeechRequest(
            "second",
            "second",
            pipeline_reserved=False,
            request_id="mcp-task-2",
            backend_slot="right",
        )
    )
    assert first.sequence_id is not None
    assert second.sequence_id is not None
    register_playback_source(
        engine,
        1,
        kind="speech",
        sequence_id=first.sequence_id,
        request_id="mcp-task-1",
        operation="say",
    )
    register_playback_source(
        engine,
        2,
        kind="speech",
        sequence_id=second.sequence_id,
        request_id="mcp-task-2",
        operation="sing",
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

    with (
        mock.patch(
            "celune.pipeline.playback.sd.OutputStream",
            return_value=fake_stream,
        ),
        mock.patch(
            "celune.pipeline.playback.runtime_event_bus.publish",
            wraps=runtime_event_bus.publish,
        ) as publish_event,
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
    published_starts = [
        call.args[1]
        for call in publish_event.call_args_list
        if call.args and call.args[0] == "playback_start"
    ]
    assert published_starts == [
        {
            "source_id": 1,
            "kind": "speech",
            "request_id": "mcp-task-1",
            "operation": "say",
        },
        {
            "source_id": 2,
            "kind": "speech",
            "request_id": "mcp-task-2",
            "operation": "sing",
        },
    ]
    request_completions = [
        call.args[1]
        for call in publish_event.call_args_list
        if call.args and call.args[0] == "speech_request_done"
    ]
    assert request_completions == [
        {
            "operation": "say",
            "cancelled": False,
            "request_id": "mcp-task-1",
            "sequence_id": first.sequence_id,
        },
        {
            "operation": "sing",
            "cancelled": False,
            "request_id": "mcp-task-2",
            "sequence_id": second.sequence_id,
        },
    ]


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


def test_generation_worker_drains_each_slot_in_fifo_order() -> None:
    """Only one request per slot may enter generation, in queue order."""
    engine = make_pipeline_engine()
    engine.backend.worker_running = True
    engine.sentinel = object()
    engine._speech_generation = 0
    requests = tuple(
        SpeechRequest(text, text, backend_slot="left")
        for text in ("first", "second", "third")
    )
    for request in requests:
        engine.text_queue.put(request)
    engine.text_queue.put(engine.sentinel)

    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    started: list[str] = []
    worker_errors: list[BaseException] = []

    def generate(
        _engine: Celune,
        request: SpeechRequest,
        _caption_worker: Optional[CaptionAlignmentWorker],
        _reload_language_model: Callable[[Optional[str]], None],
    ) -> None:
        started.append(request.text)
        if request.text == "first":
            first_started.set()
            if not release_first.wait(timeout=3):
                raise TimeoutError("first request was not released")
        elif request.text == "second":
            second_started.set()

    def run_worker() -> None:
        try:
            asyncio.run(
                generation.generation_worker_job(cast(Celune, engine), mock.Mock())
            )
        except BaseException as error:  # pragma: no cover - assertion aid
            worker_errors.append(error)

    with mock.patch.object(generation, "_process_generation_request", generate):
        worker = threading.Thread(target=run_worker, daemon=True)
        worker.start()
        assert first_started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while len(engine.active_speech_requests) < len(requests):
            if time.monotonic() >= deadline:
                break
            threading.Event().wait(0.01)
        assert len(engine.active_speech_requests) == len(requests)
        assert not second_started.wait(timeout=0.05)
        release_first.set()
        worker.join(timeout=3)

    assert not worker.is_alive()
    assert not worker_errors
    assert started == ["first", "second", "third"]
    assert not engine.active_speech_requests


def test_generation_worker_skips_a_cancelled_request_queued_in_its_slot() -> None:
    """A cancelled FIFO waiter is retired without entering backend generation."""
    engine = make_pipeline_engine()
    engine.backend.worker_running = True
    engine.sentinel = object()
    engine._speech_generation = 0
    release_first = threading.Event()
    first_started = threading.Event()
    cancel_event = threading.Event()
    stream = queue.Queue()
    engine.text_queue.put(SpeechRequest("first", "first"))
    engine.text_queue.put(
        SpeechRequest(
            "cancelled",
            "cancelled",
            stream_queue=stream,
            cancel_event=cancel_event,
        )
    )
    engine.text_queue.put(engine.sentinel)
    started: list[str] = []

    def generate(
        _engine: Celune,
        request: SpeechRequest,
        _caption_worker: Optional[CaptionAlignmentWorker],
        _reload_language_model: Callable[[Optional[str]], None],
    ) -> None:
        started.append(request.text)
        first_started.set()
        if not release_first.wait(timeout=3):
            raise TimeoutError("first request was not released")

    worker_errors: list[BaseException] = []

    def run_worker() -> None:
        try:
            asyncio.run(
                generation.generation_worker_job(cast(Celune, engine), mock.Mock())
            )
        except BaseException as error:  # pragma: no cover - assertion aid
            worker_errors.append(error)

    with mock.patch.object(generation, "_process_generation_request", generate):
        worker = threading.Thread(target=run_worker, daemon=True)
        worker.start()
        assert first_started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while len(engine.active_speech_requests) < 2:
            if time.monotonic() >= deadline:
                break
            threading.Event().wait(0.01)
        assert len(engine.active_speech_requests) == 2
        cancel_event.set()
        release_first.set()
        worker.join(timeout=3)

    assert not worker.is_alive()
    assert not worker_errors
    assert started == ["first"]
    assert stream.get_nowait() is None
    assert stream.empty()
    assert not engine.active_speech_requests


def test_later_ready_audio_waits_for_earlier_overlapping_synthesis() -> None:
    """Parallel slots synthesize independently while host audio stays ordered."""
    engine = make_pipeline_engine()
    engine.backend.worker_running = True
    engine.right_backend = SimpleNamespace(worker_running=True)
    engine.sentinel = PipelineStates.TERMINATE
    engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
    engine.dev = False
    engine.idle_callback = mock.Mock()
    engine.queue_avail_callback = mock.Mock()
    engine.glow = cast(
        AudioRGBGlow,
        SimpleNamespace(schedule=mock.Mock()),
    )
    engine._speech_generation = 0
    engine.text_queue.put(SpeechRequest("first", "first", backend_slot="left"))
    engine.text_queue.put(SpeechRequest("second", "second", backend_slot="right"))
    engine.text_queue.put(engine.sentinel)

    first_started = threading.Event()
    second_ready = threading.Event()
    order: list[str] = []
    first_audio = np.full((2400, 2), 0.2, dtype=np.float32)
    second_audio = np.full((2400, 2), 0.3, dtype=np.float32)

    def generate(
        active_engine: Celune,
        request: SpeechRequest,
        _caption_worker: Optional[CaptionAlignmentWorker],
        _reload_language_model: Callable[[Optional[str]], None],
    ) -> None:
        assert request.sequence_id is not None
        source_id = request.sequence_id
        register_playback_source(
            active_engine,
            source_id,
            kind="speech",
            sequence_id=request.sequence_id,
        )
        if request.text == "first":
            first_started.set()
            if not second_ready.wait(timeout=3):
                raise TimeoutError("later synthesis did not finish first")
            audio = first_audio
        else:
            if not first_started.wait(timeout=3):
                raise TimeoutError("first synthesis did not start")
            audio = second_audio
        assert buffering.queue_playback_chunk(
            active_engine,
            source_id,
            audio,
            BASE_SR,
        )
        assert buffering.queue_playback_done(active_engine, source_id)
        order.append(request.text)
        if request.text == "second":
            second_ready.set()

    with mock.patch.object(generation, "_process_generation_request", generate):
        asyncio.run(generation.generation_worker_job(cast(Celune, engine), mock.Mock()))

    assert order == ["second", "first"]
    fake_stream = FakeStream()
    with mock.patch(
        "celune.pipeline.playback.sd.OutputStream",
        return_value=fake_stream,
    ):
        asyncio.run(run_playback_worker(cast(Celune, engine)))

    audio = np.concatenate(fake_stream.written)
    assert audio.shape == (4800, 2)
    np.testing.assert_allclose(audio[:2400], first_audio, atol=1e-6)
    np.testing.assert_allclose(audio[2400:], second_audio, atol=1e-6)


def test_priority_scheduler_retains_blocked_persona_waiter() -> None:
    """A later compatible speech lane must not erase the Persona heap head."""
    persona_blocked = threading.Event()

    class ObservableScheduler(PriorityInferenceScheduler):
        """Signal when the Persona waiter is blocked for test synchronization."""

        def _can_acquire(
            self,
            waiter: tuple[int, int, Optional[str]],
            priority: InferencePriority,
            lane: str,
        ) -> bool:
            can_acquire = super()._can_acquire(waiter, priority, lane)
            if priority is InferencePriority.PERSONA and not can_acquire:
                persona_blocked.set()
            return can_acquire

    scheduler = ObservableScheduler()
    left_entered = threading.Event()
    right_entered = threading.Event()
    persona_entered = threading.Event()
    release_left = threading.Event()
    release_right = threading.Event()
    persona_runs: list[int] = []

    def hold_lane(
        lane: str, entered: threading.Event, release: threading.Event
    ) -> None:
        with scheduler.inference(InferencePriority.SPEECH, lane=lane):
            entered.set()
            release.wait(timeout=2)

    def run_persona() -> None:
        with scheduler.inference(InferencePriority.PERSONA):
            persona_runs.append(1)
            persona_entered.set()

    left = threading.Thread(
        target=hold_lane,
        args=("left", left_entered, release_left),
        daemon=True,
    )
    persona = threading.Thread(target=run_persona, daemon=True)
    right = threading.Thread(
        target=hold_lane,
        args=("right", right_entered, release_right),
        daemon=True,
    )
    left.start()
    assert left_entered.wait(timeout=2)
    persona.start()
    assert persona_blocked.wait(timeout=2)
    right.start()
    try:
        assert right_entered.wait(timeout=2)
        release_left.set()
        assert not persona_entered.wait(timeout=0.05)
        release_right.set()
        assert persona_entered.wait(timeout=2)
    finally:
        release_left.set()
        release_right.set()
        left.join(timeout=2)
        right.join(timeout=2)
        persona.join(timeout=2)

    assert persona_runs == [1]
    assert not left.is_alive()
    assert not right.is_alive()
    assert not persona.is_alive()


def test_priority_scheduler_preserves_same_lane_ticket_order() -> None:
    """Block a newer lane waiter even when the waitlist places it first."""
    scheduler = PriorityInferenceScheduler()
    earlier_left = (int(InferencePriority.SPEECH), 1, "left")
    persona = (int(InferencePriority.PERSONA), 2, "shared")
    earlier_right = (int(InferencePriority.SPEECH), 3, "right")
    later_right = (int(InferencePriority.SPEECH), 4, "right")

    with scheduler._condition:
        scheduler._waiters.extend((earlier_left, later_right, earlier_right, persona))

        assert scheduler._can_acquire(earlier_right, InferencePriority.SPEECH, "right")
        assert not scheduler._can_acquire(
            later_right, InferencePriority.SPEECH, "right"
        )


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
