# SPDX-License-Identifier: Apache-2.0
"""Tests for pipeline helpers that do not perform real synthesis."""

import sys
import time
import queue
import asyncio
import tempfile
import threading
from types import TracebackType, SimpleNamespace
from typing import Self, Optional, cast
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from celune.core import speech as core_speech
from celune.core import conversation as core_conversation
from celune.agent import routing as agent_routing
from celune.utils import discard, clear_queue
from celune.celune import Celune
from celune.persona import conversation as persona_conversation
from celune.pipeline import (
    output,
    captions,
    playback,
    buffering,
    generation,
    submission,
)
from celune.constants import BASE_SR, PipelineStates
from celune.exceptions import BackendError
from celune.cedts.vpipe import VBackendPipe
from celune.dataclasses import pipeline as pipeline_types
from celune.typing.agent import (
    AgentTask,
    AgentContext,
    AgentRequest,
)
from celune.typing.locks import ComponentLockName
from celune.typing.modes import OperationState
from celune.typing.common import JSON, JSONSerializable
from celune.audio.speakers import SpeakerChannel
from celune.typing.aliases import AudioChunk
from celune.audio.reference import PlaybackReferenceTap
from celune.typing.pipeline import AudioQueueItem, SpeechStreamQueue
from celune.core.concurrency import run_in_daemon_thread
from celune.dataclasses.cevoice import (
    CEVoicePersona,
    PersonaIdentity,
    PersonaStyleValues,
)
from celune.dataclasses.pipeline import (
    SpeechRequest,
    AudioInputRequest,
)
from celune.persona.capabilities import PersonaCapabilities

from .helpers import (
    reload_callback,
    run_playback_worker,
    wait_for_persona_worker,
    prepare_persona_conversation_engine,
)
from ..support import (
    FakeStream,
    FakeBackend,
    FakeVCBackend,
    make_voice_loader,
    make_pipeline_engine,
)
from ..platform import LINUX_ONLY, WINDOWS_ONLY


class TestPipeline:
    """Tests for lightweight pipeline behavior."""

    def test_smart_buffer_starts_at_minimum_without_speed_history(self) -> None:
        """Avoid an unnecessary one-second cold-start buffer before profiling."""
        engine = make_pipeline_engine()

        target = buffering.smart_buffer_target_seconds(
            cast(Celune, engine),
            speech_len=0.0,
            generation_elapsed=0.0,
        )

        assert target == pytest.approx(0.35)

    def test_singing_backend_rejects_plain_speech_before_queueing(self) -> None:
        """Require CESN notation at the shared speech submission boundary."""
        engine = make_pipeline_engine()
        engine.backend.singing = True
        engine.log = mock.Mock()

        assert not submission.queue_speech(
            cast(Celune, engine),
            "plain speech",
        )

        engine.log.assert_called_once_with(
            "The active singing backend requires CESN notation.",
            "warning",
        )
        engine.toast.assert_called_once_with(
            "The active singing backend requires CESN notation.",
            severity="warning",
        )
        assert engine.text_queue.empty()

    def test_singing_submission_uses_the_right_slot_and_preserves_pause(self) -> None:
        """Submit CESN through the committed singer with its pause duration."""
        engine = make_pipeline_engine()
        singer = FakeBackend(singing=True)
        engine.backend_pipe = VBackendPipe()
        engine.backend_pipe.assign("right", "singing", singer)

        assert submission.sing(
            cast(Celune, engine),
            "[c4:4][a] Ah",
            pause=0.2,
        )

        request = engine.text_queue.get_nowait()
        assert request.backend_slot == "right"
        assert request.pause == 0.2
        assert request.text == "[c4:4][a] Ah"

    def test_tutorial_speech_rejection_emits_a_warning_toast(self) -> None:
        """Make tutorial input restrictions visible outside the log panel."""
        engine = make_pipeline_engine()
        engine.is_in_tutorial = True
        engine.log = mock.Mock()

        assert not submission.queue_speech(cast(Celune, engine), "plain speech")

        message = "Speech input is disabled during the tutorial."
        engine.log.assert_called_once_with(message, "warning")
        engine.toast.assert_called_once_with(message, severity="warning")
        assert engine.text_queue.empty()

    def test_speech_submission_queues_while_an_utterance_is_active(self) -> None:
        """Keep speech requests in FIFO order while another utterance plays."""
        engine = make_pipeline_engine()
        engine.locked = True
        engine.cur_state = "speaking"
        engine.playback_done.clear()

        assert submission.queue_speech(cast(Celune, engine), "first")
        assert submission.queue_speech(cast(Celune, engine), "second")

        first = engine.text_queue.get_nowait()
        second = engine.text_queue.get_nowait()
        assert (first.text, second.text) == ("first", "second")
        assert not first.pipeline_reserved
        assert not second.pipeline_reserved
        assert first.generation == second.generation == engine.speech_generation

    def test_queued_speech_waits_for_pipeline_reservation(self) -> None:
        """Reserve the shared pipeline only after earlier work releases it."""
        engine = make_pipeline_engine()
        engine._speech_generation = 3
        request = SpeechRequest("next", "next", generation=3, pipeline_reserved=False)
        assert buffering.acquire_pipeline(cast(Celune, engine), "current")

        def release_current_request() -> None:
            time.sleep(0.05)
            buffering.release_pipeline(cast(Celune, engine))

        releaser = threading.Thread(target=release_current_request, daemon=True)
        releaser.start()
        assert generation._acquire_queued_speech_pipeline(
            cast(Celune, engine),
            request,
        )
        releaser.join(timeout=1)
        assert engine.locked
        buffering.release_pipeline(cast(Celune, engine))

    def test_cancelled_speech_submission_does_not_wait_for_model_readiness(
        self,
    ) -> None:
        """Stop an API request while its speech submission awaits model loading."""
        engine = make_pipeline_engine()
        engine.model_ready.clear()
        cancel_event = threading.Event()
        cancel_event.set()

        assert not submission._wait_for_model_ready(
            cast(Celune, engine),
            cancel_event,
        )

    def test_cancelled_unreserved_stream_clears_queued_generating_state(
        self,
    ) -> None:
        """Clear the queued status and close the stream before generation starts."""
        engine = make_pipeline_engine()
        engine.cur_state = "generating"
        stream_queue: SpeechStreamQueue = queue.Queue()
        request = SpeechRequest(
            "cancelled",
            display_text="cancelled",
            stream_queue=stream_queue,
            play_audio=False,
        )

        generation._finish_cancelled_speech_request(cast(Celune, engine), request)

        assert engine.cur_state == "idle"
        assert stream_queue.get_nowait() is None

    def test_speech_submission_wakes_celune_on_demand(self) -> None:
        """Wake a sleeping engine before accepting an explicit speech request."""
        engine = make_pipeline_engine()
        engine.sleeping = True

        def wake() -> bool:
            engine.sleeping = False
            return True

        engine.wake_from_sleep = mock.Mock(side_effect=wake)

        assert submission._prepare_speech_readiness(cast(Celune, engine))
        engine.wake_from_sleep.assert_called_once_with()
        assert engine.sleeping is False

    def test_degraded_runtime_rejects_normal_speech_submission(self) -> None:
        """Prevent a queued utterance from reaching a missing backend slot."""
        engine = make_pipeline_engine()
        engine.operation_state = OperationState.DEGRADED

        assert not submission._prepare_speech_readiness(cast(Celune, engine))

    def test_degraded_runtime_rejects_persona_input_before_queueing(self) -> None:
        """Avoid starting normal Persona work while backend recovery is required."""
        engine = make_pipeline_engine()
        engine.operation_state = OperationState.DEGRADED

        with mock.patch.object(core_conversation, "persona_enabled") as persona_enabled:
            assert not core_conversation.think(cast(Celune, engine), "hello")

        persona_enabled.assert_not_called()
        assert engine.persona_queue.empty()

    def test_dead_worker_language_reload_failure_does_not_enter_fatal_state(
        self,
    ) -> None:
        """Keep the dead-worker language reload path available for slot recovery."""
        engine = make_pipeline_engine()
        engine.fatal = mock.Mock()
        backend = engine.backend

        def fail_language_reload(_language: Optional[str]) -> None:
            engine.model = None
            raise RuntimeError("CEDTS worker exited")

        with mock.patch.object(backend, "worker_running", False, create=True):
            generation._process_generation_request(
                cast(Celune, engine),
                SpeechRequest(text="hello", display_text="hello", save=False),
                None,
                fail_language_reload,
            )

        engine.fatal.assert_not_called()
        assert engine.errors

    def test_dead_worker_skips_quantized_tts_recovery_without_fatal_state(self) -> None:
        """Do not send fallback RPCs or enter fatal state after worker exit."""
        engine = make_pipeline_engine()
        backend = engine.backend
        engine.fatal = mock.Mock()
        disable_quantization = mock.Mock()

        with (
            mock.patch.object(backend, "worker_running", False, create=True),
            mock.patch.object(
                backend,
                "disable_runtime_quantization",
                disable_quantization,
                create=True,
            ),
            pytest.raises(BackendError, match="worker exited"),
        ):
            generation._recover_quantized_tts(
                cast(Celune, engine),
                None,
                backend,
                "left",
            )

        disable_quantization.assert_not_called()
        engine.fatal.assert_not_called()

    def test_speech_submission_stops_when_on_demand_wake_fails(self) -> None:
        """Do not queue speech if restoring the sleeping engine fails."""
        engine = make_pipeline_engine()
        engine.sleeping = True
        engine.wake_from_sleep = mock.Mock(return_value=False)

        assert not submission._prepare_speech_readiness(cast(Celune, engine))
        engine.wake_from_sleep.assert_called_once_with()
        assert engine.progress[-1] == (0, 1)

    def test_persona_input_rejects_singing_backend_before_queueing(self) -> None:
        """Do not spend Persona work on spoken replies a singer cannot perform."""
        engine = make_pipeline_engine()
        engine.backend.singing = True
        engine.log = mock.Mock()

        with mock.patch.object(core_conversation, "persona_enabled", return_value=True):
            assert not core_conversation.think(cast(Celune, engine), "hello")

        engine.log.assert_called_once_with(
            "Persona replies are unavailable while the singing backend is active.",
            "warning",
        )
        engine.toast.assert_called_once_with(
            "Persona replies are unavailable while the singing backend is active.",
            severity="warning",
        )
        assert engine.persona_queue.empty()

    def test_cuda_oom_during_generation_returns_engine_to_idle(self) -> None:
        """Verify a synthesis OOM is reported recoverably without a BF16 retry."""
        engine = make_pipeline_engine()
        engine.backend.quantization_active = True
        error = RuntimeError("CUDA error: out of memory")
        with (
            mock.patch.object(engine.model_ready, "wait", side_effect=error),
            mock.patch(
                "celune.pipeline.generation.release_cuda_after_oom"
            ) as release_memory,
            mock.patch("celune.pipeline.generation._recover_quantized_tts") as recover,
        ):
            generation._process_generation_request(
                cast(Celune, engine),
                SpeechRequest(text="hello", display_text="hello", save=False),
                None,
                reload_callback(cast(Celune, engine)),
            )

        assert engine.cur_state == "idle"
        assert release_memory.call_count == 1
        recover.assert_not_called()
        assert engine.statuses[-1][1] == "warning"
        assert "CUDA" not in engine.errors[-1]

    def test_generation_worker_recovers_after_a_cedts_worker_exit(self) -> None:
        """Start active-backend recovery after the failed utterance is released."""
        engine = make_pipeline_engine()
        engine.backend = SimpleNamespace(worker_running=False)
        engine.sentinel = object()
        request = SpeechRequest(text="hello", display_text="hello", save=False)
        engine._speech_generation = request.generation
        engine.text_queue.put(request)
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch.object(generation, "_process_generation_request"),
            mock.patch("celune.core.voice.recover_failed_backend") as recover,
        ):
            asyncio.run(
                generation.generation_worker_job(
                    cast(Celune, engine),
                    mock.Mock(),
                )
            )

        recover.assert_called_once_with(engine)

    def test_pipeline_cpu_config_has_conservative_defaults(self) -> None:
        """Verify playback pressure protection defaults to a small bounded window."""
        engine = make_pipeline_engine()

        assert buffering.pipeline_cpu_config(cast(Celune, engine)) == (
            True,
            12.0,
            4,
            0.001,
        )

        engine.config = {}
        assert buffering.pipeline_cpu_config(cast(Celune, engine)) == (
            True,
            12.0,
            4,
            0.001,
        )

    def test_playback_contention_grows_reserve_after_lag_and_underflow(self) -> None:
        """Verify contention evidence expands the playback reserve target."""
        engine = make_pipeline_engine()
        monitor = buffering.PlaybackContentionMonitor(cast(Celune, engine))

        assert monitor.target_seconds() == 2.0
        monitor.observe_scheduler_lag(0.2)
        assert monitor.target_seconds() > 2.0

        monitor.observe_write(0.05, 0.05, underflowed=True)
        assert engine.playback_underflows == 1
        assert engine.playback_contention_level == 1.0
        assert monitor.target_seconds() == 30.0
        assert monitor.capacity_seconds() == 30.0
        assert monitor.requires_rebuffer()

    def test_live_vc_source_bypasses_contention_buffering(self) -> None:
        """Verify live VC avoids adaptive buffering that adds audible delay."""
        engine = make_pipeline_engine()
        with (
            mock.patch(
                "celune.pipeline.submission.prepare_playback_audio",
                side_effect=lambda audio, sample_rate: audio,
            ),
            mock.patch(
                "celune.pipeline.submission.queue_playback_chunk", return_value=True
            ),
        ):
            source_id = submission.queue_streaming_sfx_audio(
                cast(Celune, engine),
                np.zeros(48, dtype=np.float32),
                BASE_SR,
                "Live VC",
                low_latency=True,
            )

        assert source_id is not None
        assert not buffering.should_apply_contention_buffering(
            cast(Celune, engine),
            (source_id,),
            False,
        )
        assert buffering.should_apply_contention_buffering(
            cast(Celune, engine),
            (),
            False,
        )
        assert not buffering.should_apply_contention_buffering(
            cast(Celune, engine),
            (),
            True,
        )

    def test_pipeline_cpu_config_ignores_removed_user_configuration(self) -> None:
        """Verify playback protection remains bounded regardless of engine config."""
        engine = make_pipeline_engine()
        engine.config = {"pipeline_cpu": {"enabled": False}}

        assert buffering.pipeline_cpu_config(cast(Celune, engine)) == (
            True,
            12.0,
            4,
            0.001,
        )

    def test_queue_helpers_and_force_stop_cover_busy_and_idle_paths(self) -> None:
        """Verify queue draining, lock handling, and force-stop behavior.

        Raises:
            AssertionError: Pipeline helper behavior changes unexpectedly.
        """
        q: queue.Queue[int] = queue.Queue()
        q.put(1)
        q.put(2)
        clear_queue(q)
        assert q.empty()

        engine = make_pipeline_engine()
        engine.voices = ("balanced", "bold")
        celune_engine = cast(Celune, engine)
        assert buffering.acquire_pipeline(celune_engine, "speak")
        assert engine.locked
        engine.change_input_state_callback.assert_called_once_with(locked=True)
        engine.change_voice_lock_state_callback.assert_called_once_with(locked=True)
        assert not buffering.acquire_pipeline(celune_engine, "speak")
        buffering.release_pipeline(celune_engine)
        assert not engine.locked
        assert engine.cur_state == "idle"
        assert engine.change_input_state_callback.call_args_list[-1] == mock.call(
            locked=False
        )
        assert engine.change_voice_lock_state_callback.call_args_list[-1] == mock.call(
            locked=False
        )

        assert not playback.force_stop_speech(celune_engine)
        engine.active_speech_request_id = "request-1"
        engine.backend.cancel_active_request = mock.Mock()
        assert not playback.force_stop_speech_request(celune_engine, "request-2")
        engine.backend.cancel_active_request.assert_not_called()
        assert playback.force_stop_speech_request(celune_engine, "request-1")
        engine.backend.cancel_active_request.assert_called_once_with(wait_for_ack=False)
        engine.locked = True
        engine.backend.cancel_active_request = mock.Mock()
        engine.text_queue.put("pending")
        engine.audio_queue.put(PipelineStates.TERMINATE)
        assert playback.force_stop_speech(celune_engine)
        assert engine._speech_generation == 1
        assert engine.text_queue.empty()
        assert engine.persona_queue.empty()
        assert engine.audio_queue.get_nowait() is engine.force_stop_marker

    def test_cancelled_speech_generation_cannot_queue_playback(self) -> None:
        """Verify a backend chunk racing with stop is rejected atomically."""
        engine = make_pipeline_engine()
        captions.register_playback_source(cast(Celune, engine), 1, kind="speech")
        engine._speech_generation = 2
        engine._active_speech_generation = 1
        engine.utterance_force_stop.set()

        queued = buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.zeros((8, 2), dtype=np.float32),
            48000,
        )

        assert not queued
        assert engine.audio_queue.empty()

    def test_playback_queue_trace_includes_reserve_state(self) -> None:
        """Verify playback queue traces expose current reserve diagnostics."""
        engine = make_pipeline_engine()
        engine.playback_buffer_seconds = 3.25
        engine.playback_contention_level = 0.75
        engine.playback_underflows = 2

        assert buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.zeros((8, 2), dtype=np.float32),
            48000,
        )

        message = engine.messages[-1][0]
        assert "reserve=3.25s" in message
        assert "contention=0.75" in message
        assert "underflows=2" in message
        assert "queue_wait=" in message
        assert "generation_gap=0.000s" in message
        assert "rebuffer_wait=0.000s" in message

    def test_playback_queue_trace_records_generation_and_queue_wait(self) -> None:
        """Verify playback traces record producer timing around the bounded queue."""
        engine = make_pipeline_engine()
        audio = np.zeros((8, 2), dtype=np.float32)

        assert buffering.queue_playback_chunk(cast(Celune, engine), 1, audio, 48000)
        assert buffering.queue_playback_chunk(cast(Celune, engine), 1, audio, 48000)

        assert engine.playback_queue_wait_seconds >= 0.0
        assert engine.playback_generation_gap_seconds >= 0.0
        assert "generation_gap=" in engine.messages[-1][0]

    def test_playback_writer_records_wait_gap_and_write_duration(self) -> None:
        """Verify the persistent writer exposes each application-side timing stage."""
        engine = make_pipeline_engine()
        monitor = buffering.PlaybackContentionMonitor(cast(Celune, engine))
        writer = playback._PlaybackWriter(cast(Celune, engine), monitor)
        captions.register_playback_source(cast(Celune, engine), 1, kind="speech")
        captions.playback_source_meta(cast(Celune, engine))[1]["total_frames"] = 8.0
        engine.caption_progress_callback = mock.Mock()

        with mock.patch(
            "celune.pipeline.playback._write_playback_block",
            side_effect=lambda _engine, _audio: False,
        ):
            writer.start()
            writer.submit(np.zeros((8, 2), dtype=np.float32), (1,))
            writer.wait_empty()
            writer.stop()

        assert engine.playback_writer_wait_seconds >= 0.0
        assert engine.playback_writer_gap_seconds == 0.0
        assert engine.playback_writer_write_seconds >= 0.0
        assert (
            captions.playback_source_meta(cast(Celune, engine))[1]["played_frames"]
            == 8.0
        )
        engine.caption_progress_callback.assert_not_called()
        assert not any(
            "[PLAY] playback write" in message for message, _ in engine.messages
        )

    def test_caption_progress_waits_for_final_chunk_total(self) -> None:
        """Verify captions do not finish against a still-growing speech source."""
        engine = make_pipeline_engine()
        captions.register_playback_source(cast(Celune, engine), 1, kind="speech")
        source_meta = captions.playback_source_meta(cast(Celune, engine))[1]
        source_meta["total_frames"] = 8.0
        source_meta["played_frames"] = 8.0
        engine.caption_progress_callback = mock.Mock()

        captions.update_playback_progress(cast(Celune, engine))

        engine.caption_progress_callback.assert_not_called()

        source_meta["total_frames"] = 16.0
        source_meta["played_frames"] = 8.0
        engine._playback_progress_last_emit_at = 0.0
        captions.update_playback_progress(cast(Celune, engine))

        engine.caption_progress_callback.assert_not_called()

        source_meta["total_frames_final"] = 1.0
        engine._playback_progress_last_emit_at = 0.0
        captions.update_playback_progress(cast(Celune, engine))

        engine.caption_progress_callback.assert_called_once_with(8.0, 16.0)

        source_meta["played_frames"] = 16.0
        engine._playback_progress_last_emit_at = 0.0
        captions.update_playback_progress(cast(Celune, engine))

        assert engine.caption_progress_callback.call_args_list[-1] == mock.call(
            16.0, 16.0
        )

    def test_caption_chunk_ranges_follow_source_text_chunks(self) -> None:
        """Verify source chunk boundaries map to stable display word ranges."""
        assert captions.caption_chunk_word_ranges(
            "one two three four", ["one two", "three four"]
        ) == ((0, 2), (2, 4))

        assert captions.caption_chunk_word_ranges(
            "one two three", ["one", "two three"]
        ) == ((0, 1), (1, 3))

        assert captions.caption_chunk_word_ranges(
            "Read foo_bar items and wait.",
            ["Read foo underscore bar items", "and wait."],
        ) == ((0, 3), (3, 5))

    def test_singing_caption_follows_played_cesn_section_boundaries(self) -> None:
        """Switch the displayed lyric only when playback reaches its section."""
        engine = make_pipeline_engine()
        celune_engine = cast(Celune, engine)
        captions.register_playback_source(
            celune_engine,
            1,
            kind="speech",
            track_caption_sections=True,
        )
        captions.record_caption_playback_audio_chunk(
            celune_engine, 1, 50, {"section_caption": "First lyric."}
        )
        captions.record_caption_playback_audio_chunk(
            celune_engine, 1, 50, {"section_final": True}
        )
        captions.record_caption_playback_audio_chunk(
            celune_engine,
            1,
            100,
            {"section_caption": "Second lyric.", "section_final": True},
        )
        source_meta = captions.playback_source_meta(celune_engine)[1]
        source_meta["total_frames"] = 200.0
        source_meta["played_frames"] = 50.0
        engine.caption_callback = mock.Mock()
        engine.caption_progress_callback = mock.Mock()
        engine.progress_callback = mock.Mock()

        captions.update_playback_progress(celune_engine)
        assert engine.caption_callback.call_args_list == [mock.call("First lyric.")]

        source_meta["played_frames"] = 100.0
        engine._playback_progress_last_emit_at = 0.0
        captions.update_playback_progress(celune_engine)
        assert engine.caption_callback.call_args_list[-1] == mock.call("Second lyric.")
        engine.caption_progress_callback.assert_not_called()

        captions.notify_speech_playback_finished(celune_engine, 1)
        assert engine.caption_callback.call_args_list[-1] == mock.call(None)
        assert engine._caption_source_id is None

    def test_chunk_caption_progress_uses_aligned_word_frame_boundaries(self) -> None:
        """Verify aligned word starts determine visible caption progress."""
        engine = make_pipeline_engine()
        captions.register_playback_source(
            cast(Celune, engine),
            1,
            kind="speech",
            caption_word_total=4,
        )
        captions.record_caption_playback_segment(
            cast(Celune, engine),
            1,
            0,
            100,
            0,
            2,
            ("one", "two"),
            word_start_frames=(60, 90),
        )
        captions.record_caption_playback_segment(
            cast(Celune, engine), 1, 100, 400, 2, 4, ("three", "four")
        )
        source_meta = captions.playback_source_meta(cast(Celune, engine))[1]
        source_meta["total_frames"] = 400.0
        source_meta["played_frames"] = 50.0
        engine._caption_source_id = 1
        engine.progress_callback = mock.Mock()
        engine.caption_progress_callback = mock.Mock()

        captions.update_playback_progress(cast(Celune, engine))

        engine.caption_progress_callback.assert_called_once_with(50.0, 400.0, 0)

        source_meta["total_frames"] = 600.0
        source_meta["played_frames"] = 250.0
        engine._playback_progress_last_emit_at = 0.0
        captions.update_playback_progress(cast(Celune, engine))

        assert engine.caption_progress_callback.call_args_list[-1] == mock.call(
            250.0, 600.0, 3
        )

        source_meta["total_frames"] = 400.0
        source_meta["played_frames"] = 400.0
        engine._playback_progress_last_emit_at = 0.0
        captions.update_playback_progress(cast(Celune, engine))
        assert engine.caption_progress_callback.call_args_list[-1] == mock.call(
            400.0, 400.0, 4
        )

    def test_stale_speech_completion_cannot_finish_new_caption(self) -> None:
        """Verify completion from an older source cannot close the active caption."""
        engine = make_pipeline_engine()
        captions.register_playback_source(cast(Celune, engine), 1, kind="speech")
        captions.register_playback_source(
            cast(Celune, engine),
            2,
            kind="speech",
            caption_word_total=5,
        )
        engine._caption_source_id = 2
        engine.caption_progress_callback = mock.Mock()

        captions.notify_speech_playback_finished(cast(Celune, engine), 1)

        engine.caption_progress_callback.assert_not_called()

        captions.notify_speech_playback_finished(cast(Celune, engine), 2)

        engine.caption_progress_callback.assert_called_once_with(1.0, 1.0)

    def test_force_stop_queues_worker_stop_and_invalidates_old_sources(
        self,
    ) -> None:
        """Verify stop delegates stream teardown and rejects old mixer audio."""
        engine = make_pipeline_engine()
        engine.locked = True
        engine.cur_state = "speaking"
        engine.playback_done.clear()
        fake_stream = FakeStream()
        engine.stream = fake_stream
        celune_engine = cast(Celune, engine)
        captions.register_playback_source(celune_engine, 1, kind="sfx")
        captions.set_playback_source_status(celune_engine, 1, "Playing fixture")
        old_generation = engine._playback_generation

        assert playback.force_stop_speech(celune_engine)

        assert engine._playback_generation == old_generation + 1
        assert not fake_stream.aborted
        assert engine.stream is fake_stream
        assert engine.audio_queue.get_nowait() == engine.force_stop_marker
        assert not buffering.queue_playback_chunk(
            celune_engine,
            1,
            np.zeros((8, 2), dtype=np.float32),
            48000,
            generation=old_generation,
        )

    def test_playback_writer_sends_audio_only_to_selected_test_channel(self) -> None:
        """Route a mono mix to one multichannel output slot during a test."""
        engine = make_pipeline_engine()
        stream = FakeStream()
        engine.stream = stream
        engine._audio_test_route = (6, 4)
        stereo = np.ones((4, 2), dtype=np.float32)

        playback._write_playback_block_unlocked(cast(Celune, engine), stereo)

        written = stream.written[0]
        assert written.shape == (4, 6)
        assert np.all(written[:, 4] == 1.0)
        assert np.count_nonzero(written[:, :4]) == 0
        assert np.count_nonzero(written[:, 5]) == 0

    def test_playback_writer_publishes_final_mix_reference_block(self) -> None:
        """Publish the exact routed PCM written to the output device."""
        engine = make_pipeline_engine()
        stream = FakeStream()
        engine.stream = stream
        engine._audio_test_route = (6, 4)
        tap = PlaybackReferenceTap()
        engine.playback_reference_tap = tap
        subscriber = tap.subscribe(maxsize=1)
        stereo = np.ones((4, 2), dtype=np.float32)

        playback._write_playback_block_unlocked(cast(Celune, engine), stereo)

        reference = subscriber.get_nowait()
        np.testing.assert_array_equal(reference.audio, stream.written[0])
        assert reference.sample_rate == BASE_SR
        assert reference.discontinuity_before
        tap.unsubscribe(subscriber)

    def test_aborting_output_stream_invalidates_reference_history(self) -> None:
        """Clear pending references when output is aborted mid-block."""
        engine = make_pipeline_engine()
        engine.stream = FakeStream()
        tap = PlaybackReferenceTap()
        engine.playback_reference_tap = tap
        subscriber = tap.subscribe(maxsize=2)
        audio = np.zeros((4, 2), dtype=np.float32)
        assert tap.publish(
            audio,
            sample_rate=BASE_SR,
            submitted_at=1.0,
            output_latency_seconds=0.0,
        )

        playback.close_stream(cast(Celune, engine), abort=True)

        assert subscriber.empty()
        assert tap.publish(
            audio,
            sample_rate=BASE_SR,
            submitted_at=2.0,
            output_latency_seconds=0.0,
        )
        assert subscriber.get_nowait().discontinuity_before
        tap.unsubscribe(subscriber)

    def test_audio_test_speaks_positions_and_uses_tone_for_lfe(self) -> None:
        """Use localized speech for speaker positions and a sine for the LFE."""
        engine = make_pipeline_engine()
        engine.wait_until_idle = mock.Mock(return_value=True)
        queued_channels: list[tuple[tuple[int, int], str]] = []

        def queue_speech(text: str, *, save: bool) -> bool:
            assert not save
            queued_channels.append((engine._audio_test_route, text))
            return True

        def queue_tone(
            audio: np.ndarray,
            sample_rate: int,
            *,
            label: str,
        ) -> bool:
            assert sample_rate == BASE_SR
            assert audio.shape[1] == 2
            queued_channels.append((engine._audio_test_route, label))
            return True

        engine.say = queue_speech
        engine.play_audio = queue_tone
        speakers = (
            SpeakerChannel("front_left", "Left"),
            SpeakerChannel("lfe", "Subwoofer"),
        )
        with (
            mock.patch(
                "celune.core.speech.detect_speaker_channels",
                return_value=speakers,
            ),
            mock.patch(
                "celune.core.speech.generate_test_tone",
                return_value=np.zeros((8, 2), dtype=np.float32),
            ) as generate_tone,
            mock.patch("celune.core.speech.close_stream") as close_stream,
        ):
            assert core_speech.test_audio(cast(Celune, engine))

        assert queued_channels == [((2, 0), "Left"), ((2, 1), "Subwoofer")]
        generate_tone.assert_called_once_with(60.0, duration=1.5, sample_rate=BASE_SR)
        assert engine._audio_test_route is None
        assert close_stream.call_count == 2

    def test_working_signal_completion_does_not_notify_idle(self) -> None:
        """Verify the transitional working cue is not treated as a readiness idle event."""
        engine = make_pipeline_engine()
        engine.cur_state = "reloading"

        assert playback.play_signal(cast(Celune, engine), "working")

        queued = list(engine.audio_queue.queue)
        done_markers = [
            item
            for item in queued
            if isinstance(item, pipeline_types.PlaybackSourceDone)
        ]
        assert len(done_markers) == 1
        assert not done_markers[0].notify_idle
        assert engine.cur_state == "reloading"

    def test_sleeping_signal_preserves_sleeping_state(self) -> None:
        """Verify the sleeping cue does not classify Celune as speaking."""
        engine = make_pipeline_engine()

        assert playback.play_signal(cast(Celune, engine), "sleeping")

        assert engine.cur_state == "sleeping"

    def test_current_playback_status_returns_latest_active_source(self) -> None:
        """Verify polling can recover the latest active playback status."""
        engine = make_pipeline_engine()
        captions.set_playback_source_status(
            cast(Celune, engine),
            1,
            "Playing first",
        )
        captions.set_playback_source_status(
            cast(Celune, engine),
            2,
            "Playing second",
        )

        assert (
            captions.current_playback_status(cast(Celune, engine)) == "Playing second"
        )

    def test_readiness_signal_does_not_block_concurrent_speech_queueing(self) -> None:
        """Verify the readiness cue does not briefly reject speech as busy."""
        engine = make_pipeline_engine()
        queued_during_signal: list[bool] = []
        original_register = captions.register_playback_source

        def register_and_queue(
            engine_arg: Celune,
            source_id: int,
            *,
            kind: str,
            base_gain: float = 1.0,
        ) -> None:
            with mock.patch(
                "celune.pipeline.submission.detect_language",
                return_value={
                    "language": "en",
                    "languages": ["en"],
                    "supported": True,
                    "probabilities": {"en": 1.0},
                },
            ):
                queued_during_signal.append(
                    submission.queue_speech(cast(Celune, engine), "hello")
                )
            original_register(
                engine_arg,
                source_id,
                kind=kind,
                base_gain=base_gain,
            )

        with mock.patch(
            "celune.pipeline.playback.register_playback_source",
            side_effect=register_and_queue,
        ):
            assert playback.play_signal(cast(Celune, engine), "readiness")

        assert queued_during_signal == [True]
        request = engine.text_queue.get_nowait()
        assert request.text == "hello"


@pytest.mark.anyio
class TestPipelineAsync:
    """Tests for async pipeline entry points."""

    async def test_playback_input_reader_reuses_one_persistent_thread(self) -> None:
        """Verify playback input waits do not create one thread per timeout."""
        engine = make_pipeline_engine()
        engine.sentinel = PipelineStates.TERMINATE
        reader = playback._PlaybackInputReader(cast(Celune, engine))
        reader.start()
        reader_thread = reader._thread

        engine.audio_queue.put(PipelineStates.TERMINATE)
        assert await reader.get() is PipelineStates.TERMINATE
        assert reader._thread is reader_thread

        reader.stop()
        assert reader._thread is None

    async def test_queue_speech_async_waits_for_model_readiness_in_daemon_thread(
        self,
    ) -> None:
        """Verify speech queueing offloads model-ready waits from the event loop."""
        engine = make_pipeline_engine()
        engine.model_ready.clear()

        def mark_ready(*, timeout: Optional[float]) -> bool:
            discard(timeout)
            engine.model_ready.set()
            return True

        engine.model_ready.wait = mock.Mock(side_effect=mark_ready)
        daemon_runner = mock.AsyncMock(side_effect=lambda function: function())

        with mock.patch(
            "celune.pipeline.submission.run_in_daemon_thread", daemon_runner
        ):
            queued = await submission.queue_speech_async(
                cast(Celune, engine),
                "hello",
                display_text="shown",
            )

        assert queued
        engine.model_ready.wait.assert_called_once_with(timeout=0.1)
        assert daemon_runner.await_count == 1
        request = engine.text_queue.get_nowait()
        assert request.text == "hello"
        assert request.display_text == "shown"

    async def test_async_streams_forward_request_identity_to_submission(self) -> None:
        """Keep speech-task identity on both async stream submission paths."""
        engine = cast(Celune, make_pipeline_engine())
        submit = mock.AsyncMock(return_value=True)
        with mock.patch.object(submission, "queue_speech_async", submit):
            await submission.say_stream_async(
                engine,
                "hello",
                request_id="say-task",
            )
            await submission.sing_stream_async(
                engine,
                "[c4:4][a] Ah",
                request_id="sing-task",
            )

        assert [call.kwargs["request_id"] for call in submit.await_args_list] == [
            "say-task",
            "sing-task",
        ]
        assert [
            call.kwargs.get("backend_slot", "left") for call in submit.await_args_list
        ] == ["left", "right"]

    async def test_pipeline_blocking_work_uses_daemon_threads(self) -> None:
        """Verify blocked pipeline work cannot hold asyncio executor shutdown open."""
        assert await run_in_daemon_thread(lambda: threading.current_thread().daemon)

    def test_queue_speech_handles_success_and_failure_paths(self) -> None:
        """Verify speech queueing success and rejection paths.

        Raises:
            AssertionError: Speech queueing behavior changes unexpectedly.
        """
        engine = make_pipeline_engine()
        celune_engine = cast(Celune, engine)
        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert submission.queue_speech(
                celune_engine,
                "hello",
                display_text="shown",
                pause=0.2,
            )
        request = engine.text_queue.get_nowait()
        assert request.pause == 0.2
        assert request.text == "hello"
        assert request.display_text == "shown"
        assert request.language == "en"
        assert engine.statuses[-1] == ("Generating", "info")

    def test_queue_speech_does_not_admit_work_during_model_reload(self) -> None:
        """Verify a speech request is rejected at reload admission instead of deadlocking."""
        engine = make_pipeline_engine()
        engine._reload_pending = True
        engine.model_ready.clear()

        queued = submission.queue_speech(cast(Celune, engine), "hello")

        assert not queued
        assert not engine.locked
        assert engine._last_component_busy is not None
        assert engine._last_component_busy.components == (
            ComponentLockName.MODEL_LOADING,
        )

    def test_queue_speech_uses_lingua_language_for_ming3(self) -> None:
        """Pass Lingua's detected language to Ming instead of Qwen's Auto token."""
        engine = make_pipeline_engine()
        engine.language = "Auto"
        engine.backend = SimpleNamespace(
            name="ming3",
            singing=False,
            supported_languages=("zh-cn", "en", "ja"),
        )
        detection = {
            "language": "ja",
            "languages": ["ja"],
            "supported": True,
            "probabilities": {"ja": 1.0},
        }

        with mock.patch(
            "celune.pipeline.submission.detect_language", return_value=detection
        ) as detect:
            assert submission.queue_speech(cast(Celune, engine), "こんにちは")

        detect.assert_called_once_with("こんにちは", ["zh-cn", "en", "ja"])
        request = engine.text_queue.get_nowait()
        assert request.language == "ja"

    def test_queue_speech_skips_detection_for_explicit_language(self) -> None:
        """An explicit language code bypasses auto-detection and its warnings."""
        engine = make_pipeline_engine()
        engine.language = "en"

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            side_effect=AssertionError("language detection should be skipped"),
        ):
            assert submission.queue_speech(cast(Celune, engine), "Hello from Pi.")

        request = engine.text_queue.get_nowait()
        assert request.language == "en"

    def test_persona_wait_does_not_cross_a_model_reload_boundary(self) -> None:
        """Verify Persona waits for reload completion before changing engine state."""
        engine = make_pipeline_engine()
        engine.reload_pending = True
        wait_calls: int = 0

        def wait_for_playback(*, timeout: Optional[float]) -> bool:
            nonlocal wait_calls
            discard(timeout)
            wait_calls += 1
            if wait_calls == 2:
                engine.reload_pending = False
                engine.cur_state = "idle"
            return True

        engine.playback_done.wait = mock.Mock(side_effect=wait_for_playback)

        assert core_conversation.wait_for_persona_playback(cast(Celune, engine))
        assert wait_calls == 2

        engine = make_pipeline_engine()
        engine.use_normalization = True
        engine.normalize = mock.Mock(return_value="normalized")
        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert submission.queue_speech(cast(Celune, engine), "raw")
        engine.normalize.assert_not_called()
        request = engine.text_queue.get_nowait()
        assert request.text == "raw"
        assert request.language == "en"
        assert request.normalize

        engine = make_pipeline_engine()
        engine.language = "fr"
        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert submission.queue_speech(cast(Celune, engine), "hello")
        request = engine.text_queue.get_nowait()
        assert request.language == "fr"

        engine = make_pipeline_engine()
        engine.backend = SimpleNamespace(name="qwen3", supported_languages=("en",))
        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert submission.queue_speech(cast(Celune, engine), "hello")
        request = engine.text_queue.get_nowait()
        assert request.language == "Auto"

        engine = make_pipeline_engine()
        engine.is_in_tutorial = True
        assert not submission.queue_speech(cast(Celune, engine), "hello")
        assert engine.messages[-1][1] == "warning"

        engine = make_pipeline_engine()
        engine.loaded = False
        assert not submission.queue_speech(cast(Celune, engine), "hello")
        assert engine.errors == ["Celune is not currently ready"]

    def test_queue_speech_prepares_english_only_and_preserves_display_text(
        self,
    ) -> None:
        """Prepare Mini's English input without changing saved or caption text."""
        engine = make_pipeline_engine()
        raw_text = (
            "  The Loom shows [?] while waiting; [C?] means C is a possible root, "
            "and [Cc] means it recognizes C Celestial.\nA score uses 6/6. "
            "The count is 1,869 and the ratio is 1.1. Commit c33ce073.  "
        )

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert submission.queue_speech(
                cast(Celune, engine), raw_text, display_text=raw_text
            )

        request = engine.text_queue.get_nowait()
        assert request.text == (
            "The Loom shows question mark while waiting; C question mark means C is "
            "a possible root, and C celestial means it recognizes C Celestial.\n"
            "A score uses six out of six. The count is one thousand eight hundred "
            "sixty nine and the ratio is one point one. Commit C three three C E "
            "zero seven three."
        )
        assert request.display_text == raw_text

        engine = make_pipeline_engine()
        engine.language = "fr"
        with mock.patch(
            "celune.pipeline.submission.detect_language"
        ) as detect_language:
            assert submission.queue_speech(
                cast(Celune, engine), "CUDA", display_text="CUDA"
            )
        request = engine.text_queue.get_nowait()
        assert request.text == "C U D A"
        assert request.display_text == "CUDA"
        detect_language.assert_not_called()

    def test_tutorial_sections_get_english_prep_without_changing_captions(
        self,
    ) -> None:
        """Prepare tutorial speech sections while preserving the visible source."""
        engine = make_pipeline_engine()
        raw_text = "The Loom shows [?]. A score uses 6/6."

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert submission._queue_speech_request(
                cast(Celune, engine),
                raw_text,
                display_text=raw_text,
                allow_tutorial=True,
                normalize=False,
                synthesis_sections=("A score uses 6/6.",),
            )

        request = engine.text_queue.get_nowait()
        assert (
            request.text == "The Loom shows question mark. A score uses six out of six."
        )
        assert request.synthesis_sections == ("A score uses six out of six.",)
        assert request.display_text == raw_text

    def test_queue_speech_normalizes_tts_text_without_changing_display_text(
        self,
    ) -> None:
        """Normalize technical speech input while preserving the visible text."""
        engine = make_pipeline_engine()
        raw_text = r'{status: "ok"} C:\Users\user foo_bar.py'

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert submission.queue_speech(
                cast(Celune, engine),
                raw_text,
                display_text=raw_text,
            )

        request = engine.text_queue.get_nowait()
        assert request.text == (
            "status, ok C drive, Users, user foo underscore bar dot P Y"
        )
        assert request.display_text == raw_text

    def test_queue_speech_preserves_cesn_for_singing_backend(self) -> None:
        """Preserve CESN for synthesis and expose plain lyrics as caption text."""
        engine = make_pipeline_engine()
        engine.backend.singing = True
        notation = (
            "[lang:en]\n[bpm:120,key:c,scale:major]\n"
            "[c4:4,d4:4,e4:2][aɪ.lʌv.juː] I love you."
        )

        with mock.patch(
            "celune.pipeline.submission.detect_language"
        ) as detect_language:
            assert submission._queue_speech_request(
                cast(Celune, engine),
                notation,
                display_text=notation,
                allow_tutorial=False,
                synthesis_sections=(notation,),
            )

        request = engine.text_queue.get_nowait()
        assert request.text == notation
        assert request.display_text == "I love you."
        assert request.synthesis_sections == (notation,)
        assert request.language == "en"
        detect_language.assert_not_called()

    def test_handle_audio_input_accepts_and_ignores_audio_by_default(self) -> None:
        """Verify engine-level audio input is a safe explicit no-op in TTS mode."""
        engine = make_pipeline_engine()
        engine.log = mock.Mock()
        engine.loaded = True
        engine.locked = False
        engine.cur_state = "idle"
        audio = np.ones((16, 2), dtype=np.float32)
        request = AudioInputRequest(audio=audio, sample_rate=48000, label="mic test")

        result = submission.handle_audio_input(cast(Celune, engine), request)

        assert result
        assert engine.text_queue.empty()
        assert engine.audio_queue.empty()
        assert engine.cur_state == "idle"
        engine.log.assert_called_once()
        assert engine.log.call_args.kwargs["loglevel"] == "verbose"

    def test_handle_audio_input_routes_to_vc_backend_in_voice_conversion_mode(
        self,
    ) -> None:
        """Verify VC mode sends audio input through the configured VC backend."""
        engine = make_pipeline_engine()
        engine.input_mode = "voice_conversion"
        engine.vc_backend = FakeVCBackend(log=lambda _msg, _severity="info": None)
        engine.current_voice = "balanced"
        engine.current_character = "Celune"
        audio = np.ones((16, 2), dtype=np.float32)
        request = AudioInputRequest(audio=audio, sample_rate=48000, label="mic test")

        convert_mock = mock.Mock(
            return_value=SimpleNamespace(
                audio=np.asarray(audio, dtype=np.float32).copy(),
                sample_rate=48000,
                label="mic test",
            )
        )
        engine.vc_backend.convert = convert_mock
        loader = make_voice_loader("balanced", {"reference_text": "Pack reference."})

        with (
            mock.patch(
                "celune.pipeline.submission.default_loader", return_value=loader
            ),
            mock.patch(
                "celune.pipeline.submission.queue_sfx_audio", return_value=True
            ) as q,
        ):
            result = submission.handle_audio_input(cast(Celune, engine), request)

        assert result
        convert_mock.assert_called_once()
        vc_request = convert_mock.call_args.args[0]
        assert vc_request.target_references == (Path("balanced.wav"),)
        assert not vc_request.f0_condition
        q.assert_called_once()
        queued_audio = q.call_args.args[1]
        assert q.call_args.args[2] == 48000
        assert q.call_args.args[3] == "mic test"
        assert q.call_args.kwargs["status_label_key"] == "pipeline.revoicing_label"
        assert queued_audio.shape == (16, 2)
        assert queued_audio is not audio
        assert np.array_equal(queued_audio, audio)
        assert engine.text_queue.empty()

    def test_vc_worker_abort_requests_active_backend_recovery(self) -> None:
        """Request a same-backend reload when isolated VC conversion aborts."""
        engine = make_pipeline_engine()
        engine.input_mode = "voice_conversion"
        engine.vc_backend = SimpleNamespace(
            worker_running=False,
            convert=mock.Mock(side_effect=RuntimeError("worker exited")),
        )
        request = AudioInputRequest(
            audio=np.ones((8, 2), dtype=np.float32),
            sample_rate=48000,
            label="mic test",
        )

        with (
            mock.patch("celune.core.voice.recover_failed_backend") as recover,
            pytest.raises(RuntimeError, match="worker exited"),
        ):
            submission.convert_audio_input(cast(Celune, engine), request)

        recover.assert_called_once_with(engine)

    def test_handle_audio_input_reports_missing_vc_backend_cleanly(self) -> None:
        """Verify VC mode surfaces a clean error when no VC backend is configured."""
        engine = make_pipeline_engine()
        engine.input_mode = "voice_conversion"
        engine.vc_backend = None
        engine.log = mock.Mock()
        audio = np.ones((8, 2), dtype=np.float32)

        result = submission.handle_audio_input(
            cast(Celune, engine),
            AudioInputRequest(audio=audio, sample_rate=24000, label="fixture"),
        )

        assert not result
        engine.log.assert_called_once()
        assert engine.errors == ["Voice conversion backend is not configured."]
        assert engine.audio_queue.empty()

    def test_handle_audio_input_normalizes_audio_before_vc_boundary(self) -> None:
        """Verify VC requests cannot send non-finite or out-of-range samples."""
        engine = make_pipeline_engine()
        engine.input_mode = "voice_conversion"
        engine.vc_backend = FakeVCBackend(log=lambda _msg, _severity="info": None)
        engine.current_voice = "balanced"
        engine.current_character = "Celune"
        source_audio = np.array([np.nan, 2.0, -2.0, np.inf], dtype=np.float32)
        convert_mock = mock.Mock(
            return_value=SimpleNamespace(
                audio=np.zeros(4, dtype=np.float32),
                sample_rate=48000,
                label="mic test",
            )
        )
        engine.vc_backend.convert = convert_mock
        loader = make_voice_loader("balanced", {"reference_text": "Pack reference."})

        with (
            mock.patch(
                "celune.pipeline.submission.default_loader", return_value=loader
            ),
            mock.patch("celune.pipeline.submission.queue_sfx_audio", return_value=True),
        ):
            result = submission.handle_audio_input(
                cast(Celune, engine),
                AudioInputRequest(
                    audio=source_audio,
                    sample_rate=48000,
                    label="mic test",
                ),
            )

        assert result
        request = convert_mock.call_args.args[0]
        assert np.all(np.isfinite(request.source_audio))
        assert float(np.max(np.abs(request.source_audio))) <= 0.95

    def test_handle_audio_input_queues_vc_output_without_pitch_processing(
        self,
    ) -> None:
        """Verify Celune queues the converted waveform without pitch processing."""
        engine = make_pipeline_engine()
        engine.input_mode = "voice_conversion"
        engine.vc_backend = FakeVCBackend(log=lambda _msg, _severity="info": None)
        engine.current_voice = "balanced"
        engine.current_character = "Celune"
        request = AudioInputRequest(
            audio=np.ones((12, 2), dtype=np.float32),
            sample_rate=48000,
            label="mic test",
        )
        expected_audio = np.full((12, 2), 0.4, dtype=np.float32)
        convert_mock = mock.Mock(
            return_value=SimpleNamespace(
                audio=expected_audio,
                sample_rate=48000,
                label="mic test",
            )
        )
        engine.vc_backend.convert = convert_mock
        loader = make_voice_loader("balanced", {"reference_text": "Pack reference."})

        with (
            mock.patch(
                "celune.pipeline.submission.default_loader", return_value=loader
            ),
            mock.patch(
                "celune.pipeline.submission.queue_sfx_audio",
                return_value=True,
            ) as queue_mock,
        ):
            result = submission.handle_audio_input(cast(Celune, engine), request)

        assert result
        assert np.array_equal(queue_mock.call_args.args[1], expected_audio)

    def test_handle_audio_input_passes_engine_vc_f0_condition_to_vc_backend(
        self,
    ) -> None:
        """Verify VC routing carries the configured engine conversion mode."""
        engine = make_pipeline_engine()
        engine.input_mode = "voice_conversion"
        engine.vc_backend = FakeVCBackend(log=lambda _msg, _severity="info": None)
        engine.current_voice = "balanced"
        engine.current_character = "Celune"
        engine.vc_f0_condition = True
        request = AudioInputRequest(
            audio=np.ones((12, 2), dtype=np.float32),
            sample_rate=48000,
            label="mic test",
        )
        convert_mock = mock.Mock(
            return_value=SimpleNamespace(
                audio=np.ones((12, 2), dtype=np.float32),
                sample_rate=48000,
                label="mic test",
            )
        )
        engine.vc_backend.convert = convert_mock
        loader = make_voice_loader("balanced", {"reference_text": "Pack reference."})

        with (
            mock.patch(
                "celune.pipeline.submission.default_loader", return_value=loader
            ),
            mock.patch("celune.pipeline.submission.queue_sfx_audio", return_value=True),
        ):
            result = submission.handle_audio_input(cast(Celune, engine), request)

        assert result
        assert convert_mock.call_args.args[0].f0_condition

    def test_tts_mode_does_not_route_audio_to_vc_backend(self) -> None:
        """Verify the default TTS mode ignores audio instead of invoking VC routing."""
        engine = make_pipeline_engine()
        engine.input_mode = "text_to_speech"
        engine.vc_backend = mock.Mock()

        result = submission.handle_audio_input(
            cast(Celune, engine),
            AudioInputRequest(
                audio=np.ones((4, 2), dtype=np.float32),
                sample_rate=16000,
                label="fixture",
            ),
        )

        assert result
        engine.vc_backend.convert.assert_not_called()

    def test_download_youtube_sfx_writes_expected_temp_wav(self) -> None:
        """Verify yt-dlp downloads to Celune's fixed temporary WAV path."""
        engine = make_pipeline_engine()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            expected = temp_root / "temp" / "temporary_audio.wav"

            def fake_run(*args, **kwargs):
                discard(args)
                discard(kwargs)
                expected.write_bytes(b"RIFFdemoWAVE")
                return SimpleNamespace(
                    returncode=0,
                    stdout="Fixture Video Title\n",
                    stderr="",
                )

            with (
                mock.patch(
                    "celune.pipeline.output.temp_data_dir",
                    return_value=temp_root / "temp",
                ),
                mock.patch(
                    "celune.pipeline.output.available",
                    return_value=True,
                ),
                mock.patch(
                    "celune.pipeline.output.youtube_sfx_title",
                    return_value="Fixture Video Title",
                ),
                mock.patch(
                    "celune.pipeline.output.subprocess.run", side_effect=fake_run
                ) as run,
            ):
                resolved = output.download_youtube_sfx(
                    cast(Celune, engine),
                    "https://youtu.be/demo",
                )

        assert resolved == (expected, "Fixture Video Title")
        command = run.call_args.args[0]
        assert command[0] == sys.executable
        assert command[1:3] == ["-m", "yt_dlp"]
        assert "--print" not in command
        assert str(temp_root / "temp" / "temporary_audio.%(ext)s") in command

    @staticmethod
    def _assert_download_youtube_sfx_uses_runtime_venv_python(
        expected_python: str,
    ) -> None:
        """Verify a compiled yt-dlp launch uses the expected venv Python."""
        engine = make_pipeline_engine()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            expected = temp_root / "temp" / "temporary_audio.wav"

            def fake_run(*args, **kwargs):
                discard(args)
                discard(kwargs)
                expected.write_bytes(b"RIFFdemoWAVE")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with (
                mock.patch(
                    "celune.pipeline.output.temp_data_dir",
                    return_value=temp_root / "temp",
                ),
                mock.patch(
                    "celune.pipeline.output.available",
                    return_value=True,
                ),
                mock.patch(
                    "celune.pipeline.output.youtube_sfx_title",
                    return_value="Fixture Video Title",
                ),
                mock.patch(
                    "celune.pipeline.output.running_compiled", return_value=True
                ),
                mock.patch(
                    "celune.pipeline.output.runtime_root", return_value=Path("/repo")
                ),
                mock.patch(
                    "celune.pipeline.output.subprocess.run", side_effect=fake_run
                ) as run,
            ):
                resolved = output.download_youtube_sfx(
                    cast(Celune, engine),
                    "https://youtu.be/demo",
                )

        assert resolved == (expected, "Fixture Video Title")
        command = run.call_args.args[0]
        assert command[0] == expected_python
        assert command[1:3] == ["-m", "yt_dlp"]

    @LINUX_ONLY
    def test_download_youtube_sfx_uses_runtime_venv_python_on_linux(self) -> None:
        """Verify Linux compiled launches use the runtime venv Python."""
        self._assert_download_youtube_sfx_uses_runtime_venv_python(
            "/repo/.venv/bin/python"
        )

    @WINDOWS_ONLY
    def test_download_youtube_sfx_uses_runtime_venv_python_on_windows(self) -> None:
        """Verify Windows compiled launches use the runtime venv Python."""
        self._assert_download_youtube_sfx_uses_runtime_venv_python(
            r"\repo\.venv\Scripts\python.exe"
        )

    def test_download_youtube_sfx_passes_optional_authentication_settings(self) -> None:
        """Verify optional YouTube cookies, tokens, and runtime settings reach yt-dlp."""
        engine = make_pipeline_engine()
        engine.config = {
            "youtube": {
                "cookies_file": "C:/private/youtube-cookies.txt",
                "cookies_from_browser": "chrome",
                "po_token": ["web.gvs+gvs-token", "web.player+player-token"],
                "player_client": ["web_embedded", "android_vr"],
                "js_runtimes": "node:C:/Program Files/nodejs/node.exe",
                "remote_components": ["ejs:npm"],
                "extractor_args": ["youtube:player_skip=webpage"],
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            expected = temp_root / "temp" / "temporary_audio.wav"

            def fake_run(*args, **kwargs):
                discard(args)
                discard(kwargs)
                expected.write_bytes(b"RIFFdemoWAVE")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with (
                mock.patch(
                    "celune.pipeline.output.temp_data_dir",
                    return_value=temp_root / "temp",
                ),
                mock.patch(
                    "celune.pipeline.output.available",
                    return_value=True,
                ),
                mock.patch(
                    "celune.pipeline.output.youtube_sfx_title",
                    return_value="Fixture Video Title",
                ),
                mock.patch(
                    "celune.pipeline.output.subprocess.run", side_effect=fake_run
                ) as run,
            ):
                resolved = output.download_youtube_sfx(
                    cast(Celune, engine),
                    "https://youtu.be/demo",
                )

        assert resolved == (expected, "Fixture Video Title")
        command = run.call_args.args[0]
        assert (
            command[command.index("--cookies") + 1] == "C:/private/youtube-cookies.txt"
        )
        assert "--cookies-from-browser" not in command
        assert command[command.index("--js-runtimes") + 1] == (
            "node:C:/Program Files/nodejs/node.exe"
        )
        assert command[command.index("--remote-components") + 1] == "ejs:npm"
        assert "youtube:po_token=web.gvs+gvs-token,web.player+player-token" in command
        assert "youtube:player_client=web_embedded,android_vr" in command
        assert "youtube:player_skip=webpage" in command

    def test_download_youtube_sfx_logs_missing_file_state(self) -> None:
        """Verify missing yt-dlp output uses the current no-file warning messages."""
        engine = make_pipeline_engine()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)

            with (
                mock.patch(
                    "celune.pipeline.output.temp_data_dir",
                    return_value=temp_root / "temp",
                ),
                mock.patch(
                    "celune.pipeline.output.available",
                    return_value=True,
                ),
                mock.patch(
                    "celune.pipeline.output.youtube_sfx_title",
                    return_value="Fixture Video Title",
                ),
                mock.patch(
                    "celune.pipeline.output.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=0,
                        stdout="postprocessor said something",
                        stderr="",
                    ),
                ) as run,
            ):
                resolved = output.download_youtube_sfx(
                    cast(Celune, engine),
                    "https://youtu.be/demo",
                )

        assert resolved is None
        warnings = [msg for msg, severity in engine.messages if severity == "warning"]
        assert run.call_count == 4
        assert warnings[-1] == "Could not download audio: downloader returned no file"
        assert all(
            "postprocessor said something" not in message for message in warnings
        )
        assert engine.errors[-1] == "Could not download YouTube audio"

    def test_download_youtube_sfx_logs_download_failure_state(self) -> None:
        """Verify yt-dlp failures use the current download-failed warning messages."""
        engine = make_pipeline_engine()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)

            with (
                mock.patch(
                    "celune.pipeline.output.temp_data_dir",
                    return_value=temp_root / "temp",
                ),
                mock.patch(
                    "celune.pipeline.output.available",
                    return_value=True,
                ),
                mock.patch(
                    "celune.pipeline.output.youtube_sfx_title",
                    return_value="Fixture Video Title",
                ),
                mock.patch(
                    "celune.pipeline.output.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr="yt-dlp exploded",
                    ),
                ) as run,
            ):
                resolved = output.download_youtube_sfx(
                    cast(Celune, engine),
                    "https://youtu.be/demo",
                )

        assert resolved is None
        warnings = [msg for msg, severity in engine.messages if severity == "warning"]
        assert run.call_count == 4
        assert warnings[-1] == "Could not download audio: yt-dlp exploded"
        assert all("yt-dlp exploded" in warning for warning in warnings)
        assert engine.errors[-1] == "Could not download YouTube audio"

    def test_download_youtube_sfx_compresses_yt_dlp_error_output(self) -> None:
        """Verify noisy yt-dlp warnings collapse to the actionable error reason."""
        engine = make_pipeline_engine()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            download_error_output = (
                "WARNING: [youtube] No supported JavaScript runtime could be found.\n"
                "ERROR: unable to download video data: HTTP Error 403: Forbidden\n"
            )

            with (
                mock.patch(
                    "celune.pipeline.output.temp_data_dir",
                    return_value=temp_root / "temp",
                ),
                mock.patch(
                    "celune.pipeline.output.available",
                    return_value=True,
                ),
                mock.patch(
                    "celune.pipeline.output.youtube_sfx_title",
                    return_value="Fixture Video Title",
                ),
                mock.patch(
                    "celune.pipeline.output.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr=download_error_output,
                    ),
                ) as run,
            ):
                resolved = output.download_youtube_sfx(
                    cast(Celune, engine),
                    "https://youtu.be/demo",
                )

        assert resolved is None
        warnings = [msg for msg, severity in engine.messages if severity == "warning"]
        assert run.call_count == 4
        assert (
            warnings[-1]
            == "Could not download audio: unable to download video data: HTTP Error 403: Forbidden"
        )
        assert all("JavaScript runtime" not in warning for warning in warnings)

    def test_youtube_sfx_title_reads_oembed_title(self) -> None:
        """Verify YouTube titles can be resolved without yt-dlp title output."""

        class FakeResponse:
            """Minimal urlopen response stub."""

            def __enter__(self) -> Self:
                return self

            def __exit__(
                self,
                exc_type: Optional[type[BaseException]],
                exc: Optional[BaseException],
                traceback: Optional[TracebackType],
            ) -> None:
                discard(exc_type)
                discard(exc)
                discard(traceback)

            @staticmethod
            def read() -> bytes:
                """Read a mock video title.

                Returns:
                    bytes: Mock JSON payload returned by the fake HTTP response.
                """
                return b'{"title":"Fixture Video Title"}'

        with mock.patch(
            "celune.pipeline.output.urllib.request.urlopen",
            return_value=FakeResponse(),
        ):
            title = output.youtube_sfx_title("https://youtu.be/demo")

        assert title == "Fixture Video Title"

    def test_youtube_sfx_title_falls_back_for_expected_fetch_errors(self) -> None:
        """Return a generic title for transport and malformed-JSON failures."""
        with mock.patch(
            "celune.pipeline.output.urllib.request.urlopen",
            side_effect=OSError("network unavailable"),
        ):
            assert output.youtube_sfx_title("https://youtu.be/demo") == "YouTube audio"

        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b"not json"
        with mock.patch(
            "celune.pipeline.output.urllib.request.urlopen",
            return_value=response,
        ):
            assert output.youtube_sfx_title("https://youtu.be/demo") == "YouTube audio"

    def test_youtube_sfx_title_does_not_hide_unexpected_errors(self) -> None:
        """Let programming failures escape instead of disguising them as fetch errors."""
        with (
            mock.patch(
                "celune.pipeline.output.urllib.request.urlopen",
                side_effect=RuntimeError("unexpected failure"),
            ),
            pytest.raises(RuntimeError, match="unexpected failure"),
        ):
            output.youtube_sfx_title("https://youtu.be/demo")

    def test_play_accepts_youtube_url_via_downloaded_wav(self) -> None:
        """Verify YouTube URLs are resolved to a WAV and played as SFX."""
        engine = make_pipeline_engine()
        downloaded = Path("C:/Users/user/AppData/Local/Celune/temporary_audio.wav")
        audio = np.ones((8, 2), dtype=np.float32)
        volume = 0.4

        with (
            mock.patch(
                "celune.pipeline.submission.download_youtube_sfx",
                return_value=(downloaded, "Fixture Video Title"),
            ) as download,
            mock.patch("celune.pipeline.submission.os.path.exists", return_value=True),
            mock.patch(
                "celune.pipeline.submission.sf.read", return_value=(audio, 48000)
            ) as read,
            mock.patch(
                "celune.pipeline.submission.queue_sfx_audio", return_value=True
            ) as queue_audio,
        ):
            ok = submission.play(
                cast(Celune, engine),
                "https://www.youtube.com/watch?v=demo",
                keep=True,
                volume=volume,
            )

        assert ok
        download.assert_called_once()
        read.assert_called_once_with(str(downloaded), dtype="float32")
        queued_args = queue_audio.call_args.args
        queued_kwargs = queue_audio.call_args.kwargs
        assert queued_args[0] == cast(Celune, engine)
        np.testing.assert_allclose(queued_args[1], np.asarray(audio, dtype=np.float32))
        assert queued_args[2:] == (48000, "Fixture Video Title", True)
        assert queued_kwargs == {"volume": volume * 0.5}

    def test_play_reports_playing_after_youtube_download(self) -> None:
        """Verify a successful YouTube download replaces the download status."""
        engine = make_pipeline_engine()
        downloaded = Path("C:/Users/user/AppData/Local/Celune/temporary_audio.wav")

        with (
            mock.patch(
                "celune.pipeline.submission.download_youtube_sfx",
                return_value=(downloaded, "Fixture Video Title"),
            ),
            mock.patch("celune.pipeline.submission.os.path.exists", return_value=True),
            mock.patch(
                "celune.pipeline.submission.sf.read",
                return_value=(np.ones((8, 2), dtype=np.float32), 48000),
            ),
            mock.patch("celune.pipeline.submission.queue_sfx_audio", return_value=True),
        ):
            assert submission.play(
                cast(Celune, engine),
                "https://www.youtube.com/watch?v=demo",
            )

        assert engine.statuses[-1] == ("Playing Fixture Video Title", "info")

    def test_play_calls_started_callback_before_queueing_audio(self) -> None:
        """Verify callers can report playback before synchronous SFX enqueueing."""
        engine = make_pipeline_engine()
        downloaded = Path("C:/Users/user/AppData/Local/Celune/temporary_audio.wav")
        events: list[str] = []

        def queue_audio(*_args, **_kwargs) -> bool:
            events.append("queued")
            return True

        with (
            mock.patch(
                "celune.pipeline.submission.download_youtube_sfx",
                return_value=(downloaded, "Fixture Video Title"),
            ),
            mock.patch("celune.pipeline.submission.os.path.exists", return_value=True),
            mock.patch(
                "celune.pipeline.submission.sf.read",
                return_value=(np.ones((8, 2), dtype=np.float32), 48000),
            ),
            mock.patch(
                "celune.pipeline.submission.queue_sfx_audio", side_effect=queue_audio
            ),
        ):
            assert submission.play(
                cast(Celune, engine),
                "https://www.youtube.com/watch?v=demo",
                on_started=lambda: events.append("started"),
            )

        assert events == ["started", "queued"]

    def test_queue_sfx_audio_allows_overlay_while_speech_pipeline_is_locked(
        self,
    ) -> None:
        """Verify SFX sources can be queued while speech already owns the pipeline."""
        engine = make_pipeline_engine()
        engine.locked = True
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        audio = np.ones((4800, 2), dtype=np.float32) * 0.25

        ok = submission.queue_sfx_audio(
            cast(Celune, engine),
            audio,
            48000,
            "fixture",
        )

        assert ok
        assert not engine.playback_done.is_set()
        queued = list(engine.audio_queue.queue)
        assert any(isinstance(item, pipeline_types.PlaybackChunk) for item in queued)
        assert any(
            isinstance(item, pipeline_types.PlaybackSourceDone) for item in queued
        )

    def test_blocked_playback_put_does_not_block_speech_queueing(self) -> None:
        """Verify a full playback queue cannot prevent a new speech request."""
        engine = make_pipeline_engine()
        put_started = threading.Event()
        release_put = threading.Event()

        class BlockingQueue(queue.Queue):
            """Pause one playback put while allowing other pipeline locks to run."""

            def put(
                self,
                item: AudioQueueItem,
                block: bool = True,
                timeout: Optional[float] = None,
            ) -> None:
                if not put_started.is_set():
                    put_started.set()
                    release_put.wait(timeout=1.0)
                super().put(item, block=block, timeout=timeout)

        engine.audio_queue = BlockingQueue(maxsize=1)
        captions.register_playback_source(cast(Celune, engine), 1, kind="sfx")
        producer = threading.Thread(
            target=lambda: buffering.queue_playback_chunk(
                cast(Celune, engine),
                1,
                np.zeros((8, 2), dtype=np.float32),
                48000,
            ),
            daemon=True,
        )
        producer.start()
        assert put_started.wait(timeout=1.0)

        speech_result: list[bool] = []

        def queue_speech_request() -> None:
            with mock.patch(
                "celune.pipeline.submission.detect_language",
                return_value={
                    "language": "en",
                    "languages": ["en"],
                    "supported": True,
                    "probabilities": {"en": 1.0},
                },
            ):
                speech_result.append(
                    submission.queue_speech(cast(Celune, engine), "hello")
                )

        speech_thread = threading.Thread(target=queue_speech_request, daemon=True)
        speech_thread.start()
        speech_thread.join(timeout=1.0)

        release_put.set()
        producer.join(timeout=1.0)

        assert not speech_thread.is_alive()
        assert speech_result == [True]
        assert not producer.is_alive()

    async def test_playback_worker_mixes_sources_and_glow_receives_mixed_audio(
        self,
    ) -> None:
        """Verify the DSP mixer sums overlapping sources before playback/probing."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        glow_calls: list[AudioChunk] = []
        engine.glow = SimpleNamespace(
            schedule=lambda audio: glow_calls.append(np.asarray(audio))
        )
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        fake_stream = FakeStream()

        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((2400, 2), 0.2, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_chunk(
            cast(Celune, engine),
            2,
            np.full((2400, 2), 0.3, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_chunk(
            cast(Celune, engine),
            3,
            np.full((1200, 2), 0.65, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_done(cast(Celune, engine), 1)
        buffering.queue_playback_done(cast(Celune, engine), 2)
        buffering.queue_playback_done(cast(Celune, engine), 3)
        engine.audio_queue.put(engine.sentinel)

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            await run_playback_worker(cast(Celune, engine))

        assert fake_stream.started
        assert len(fake_stream.written) == 2
        mixed_audio = np.concatenate(fake_stream.written)
        assert mixed_audio.shape == (2400, 2)
        hot_mix = np.full((1200, 2), 1.15, dtype=np.float32)
        expected = np.concatenate(
            (playback.soft_limit_stereo(hot_mix), np.full((1200, 2), 0.5))
        )
        np.testing.assert_allclose(mixed_audio, expected, atol=1e-6)
        assert np.max(np.abs(mixed_audio)) <= 0.99
        assert len(glow_calls) == len(fake_stream.written)
        np.testing.assert_allclose(np.concatenate(glow_calls), expected, atol=1e-6)
        assert engine.playback_done.is_set()
        start_logs = [
            message
            for message, _severity in engine.messages
            if "[PLAY] playback_start" in message
        ]
        assert any("source=1" in message for message in start_logs)
        assert any("source=2" in message for message in start_logs)

    async def test_playback_worker_uses_configured_output_device(self) -> None:
        """Verify playback streams honor the configured output device override."""
        engine = make_pipeline_engine()
        engine.config = {"output_recording_device": "VB-Cable Output"}
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        fake_stream = FakeStream()

        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((2400, 2), 0.2, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_done(cast(Celune, engine), 1)
        engine.audio_queue.put(engine.sentinel)

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream",
            return_value=fake_stream,
        ) as mock_stream:
            await run_playback_worker(cast(Celune, engine))

        assert mock_stream.call_args.kwargs["device"] == "VB-Cable Output"
        assert mock_stream.call_args.kwargs["latency"] == "low"

    async def test_playback_worker_records_output_underflow(self) -> None:
        """Verify PortAudio underflows raise the adaptive reserve target."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END

        class UnderflowStream(FakeStream):
            """Output stream fake that reports one inserted underflow."""

            def write(self, audio: np.ndarray) -> bool:
                super().write(audio)
                return True

        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((2400, 2), 0.2, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_done(cast(Celune, engine), 1)
        engine.audio_queue.put(engine.sentinel)

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream",
            return_value=UnderflowStream(),
        ):
            await run_playback_worker(cast(Celune, engine))

        assert engine.playback_underflows == 1
        assert engine.playback_contention_level == 1.0

    async def test_playback_worker_logs_friendly_output_device_match_warnings(
        self,
    ) -> None:
        """Verify ambiguous output devices are downgraded to warnings."""
        engine = make_pipeline_engine()
        engine.config = {"output_recording_device": "CABLE-B Input"}
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END

        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((2400, 2), 0.2, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_done(cast(Celune, engine), 1)
        engine.audio_queue.put(engine.sentinel)

        with mock.patch(
            "celune.pipeline.playback.resolve_audio_device",
            side_effect=ValueError(
                "the specified output device name has multiple matches for "
                "'CABLE-B Input (VB-Audio Cable B)':\n"
                "- [22] CABLE-B Input (VB-Audio Cable B), Windows DirectSound\n"
                "- [28] CABLE-B Input (VB-Audio Cable B), Windows WASAPI\n\n"
                "please specify one of the above devices, then restart Celune"
            ),
        ):
            await run_playback_worker(cast(Celune, engine))

        assert not engine.errors
        warning_messages = [
            msg for msg, severity in engine.messages if severity == "warning"
        ]
        assert any("cannot play sound locally" in msg for msg in warning_messages)
        assert any(
            "the specified output device name has multiple matches" in msg
            for msg in warning_messages
        )

    def test_portaudio_failure_reports_client_audio_fallback_as_warning(self) -> None:
        """Verify unavailable local playback is nonfatal to clients."""
        engine = make_pipeline_engine()
        failure = playback.sd.PortAudioError("no output device")

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream",
            side_effect=failure,
        ):
            assert not playback._ensure_playback_stream(cast(Celune, engine), 48000)

        assert not engine.errors
        assert any(
            "cannot play sound locally" in msg and severity == "warning"
            for msg, severity in engine.messages
        )
        assert not any(severity == "error" for _, severity in engine.messages)

    async def test_playback_worker_does_not_emit_idle_for_non_idle_completion_marker(
        self,
    ) -> None:
        """Verify non-readiness completion markers cannot snap the runtime back to idle."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.cur_state = "reloading"
        engine.idle_callback = mock.Mock()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        fake_stream = FakeStream()

        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((2400, 2), 0.2, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_done(
            cast(Celune, engine),
            1,
            notify_idle_when_finished=False,
        )
        engine.audio_queue.put(engine.sentinel)

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            await run_playback_worker(cast(Celune, engine))

        engine.idle_callback.assert_not_called()
        assert engine.cur_state == "reloading"
        assert engine.playback_done.is_set()

    async def test_playback_worker_waits_for_registered_caption_source_before_idle(
        self,
    ) -> None:
        """Keep an idle marker pending while caption alignment has not queued audio."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.cur_state = "speaking"
        engine.idle_callback = mock.Mock()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        engine.playback_done.clear()
        deferred_idle = threading.Event()
        idle_complete = threading.Event()

        def observe_log(message: str, *args: str, **kwargs: str) -> None:
            discard(args)
            discard(kwargs)
            if "[IDLE] completion deferred" in message:
                deferred_idle.set()

        engine.log = mock.Mock(side_effect=observe_log)
        engine.idle_callback.side_effect = idle_complete.set
        captions.register_playback_source(cast(Celune, engine), 1, kind="sfx")
        buffering.queue_playback_done(cast(Celune, engine), 1)
        captions.register_playback_source(
            cast(Celune, engine),
            2,
            kind="speech",
            async_caption_audio=True,
        )

        worker_task = asyncio.create_task(run_playback_worker(cast(Celune, engine)))
        try:
            assert await asyncio.to_thread(deferred_idle.wait, 1.0)
            engine.idle_callback.assert_not_called()
            assert not engine.playback_done.is_set()

            buffering.queue_playback_done(cast(Celune, engine), 2)
            assert await asyncio.to_thread(idle_complete.wait, 1.0)
        finally:
            engine.audio_queue.put(engine.sentinel)
            await worker_task

        assert engine.cur_state == "idle"
        assert engine.playback_done.is_set()
        engine.idle_callback.assert_called_once_with()

    @pytest.mark.parametrize("source_kind", ["readiness", "speech"])
    async def test_playback_worker_retries_idle_after_transient_queue_busy(
        self,
        source_kind: str,
    ) -> None:
        """Verify a transient queue observation cannot discard the idle marker."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.cur_state = "idle"
        engine.idle_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END

        class TransientlyBusyQueue(queue.Queue[AudioQueueItem]):
            """Report two stale busy observations before the queue is idle."""

            busy_observations = 2

            def empty(self) -> bool:
                """Report stale busy observations before actual queue state."""
                if self.busy_observations:
                    self.busy_observations -= 1
                    return False
                return super().empty()

        engine.text_queue = TransientlyBusyQueue()
        engine.audio_queue = queue.Queue()

        if source_kind == "readiness":
            assert playback.play_signal(cast(Celune, engine), "readiness")
        else:
            assert buffering.acquire_pipeline(cast(Celune, engine), "speak")
            engine.cur_state = "speaking"
            captions.register_playback_source(
                cast(Celune, engine),
                1,
                kind="speech",
            )
            buffering.queue_playback_chunk(
                cast(Celune, engine),
                1,
                np.full((2400, 2), 0.2, dtype=np.float32),
                48000,
            )
            buffering.queue_playback_done(
                cast(Celune, engine),
                1,
                release_pipeline_when_finished=True,
            )

        fake_stream = FakeStream()

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            worker_task = asyncio.create_task(run_playback_worker(cast(Celune, engine)))
            try:
                idle_event = threading.Event()
                engine.idle_callback.side_effect = idle_event.set
                assert await asyncio.to_thread(idle_event.wait, 1.0)
            finally:
                engine.audio_queue.put(engine.sentinel)
                await worker_task

        assert engine.cur_state == "idle"
        assert engine.playback_done.is_set()
        engine.idle_callback.assert_called_once_with()

    async def test_playback_worker_reports_live_audio_progress(self) -> None:
        """Verify playback progress follows audio position without flooding updates."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        fake_stream = FakeStream()

        assert submission.queue_sfx_audio(
            cast(Celune, engine),
            np.full((2400 * 8, 2), 0.25, dtype=np.float32),
            48000,
            "progress.wav",
        )
        engine.audio_queue.put(engine.sentinel)

        monotonic_values = iter(i * 0.01 for i in range(500))
        with (
            mock.patch(
                "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
            ),
            mock.patch(
                "celune.pipeline.playback.monotonic_time",
                side_effect=lambda: next(monotonic_values),
            ),
        ):
            await run_playback_worker(cast(Celune, engine))

        in_flight = [
            (current, total)
            for current, total in engine.progress
            if current is not None
            and total is not None
            and total > 1
            and current < total
        ]
        assert in_flight
        assert len(in_flight) < len(fake_stream.written)
        assert engine.progress[-1] == (1, 1)

    async def test_playback_worker_admits_speech_after_sfx_has_already_started(
        self,
    ) -> None:
        """Verify late-arriving speech reaches the DSP while SFX is still active."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()

        class InjectingStream(FakeStream):
            """A fake injecting stream."""

            def __init__(self) -> None:
                super().__init__()
                self.injected = False

            def write(self, audio: np.ndarray) -> bool:
                super().write(audio)
                if not self.injected:
                    self.injected = True
                    buffering.queue_playback_chunk(
                        cast(Celune, engine),
                        2,
                        np.full((2400, 2), 0.4, dtype=np.float32),
                        48000,
                    )
                    buffering.queue_playback_done(
                        cast(Celune, engine),
                        2,
                        release_pipeline_when_finished=True,
                    )
                    engine.audio_queue.put(engine.sentinel)
                return False

        fake_stream = InjectingStream()
        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((9600, 2), 0.1, dtype=np.float32),
            48000,
        )
        buffering.queue_playback_done(cast(Celune, engine), 1)

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            await run_playback_worker(cast(Celune, engine))

        blocks = fake_stream.written
        assert len(blocks) >= 3
        assert any(np.max(block) > 0.45 for block in blocks[1:])
        assert engine.playback_done.is_set()

    async def test_playback_status_restores_prior_sfx_label_after_speech_finishes(
        self,
    ) -> None:
        """Verify mixed playback restores the prior SFX status after speech ends."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        engine.caption_progress_callback = mock.Mock()

        class InjectingStream(FakeStream):
            """A fake injecting stream."""

            def __init__(self) -> None:
                super().__init__()
                self.injected = False

            def write(self, audio: np.ndarray) -> bool:
                super().write(audio)
                if not self.injected:
                    self.injected = True
                    captions.register_playback_source(
                        cast(Celune, engine), 2, kind="speech"
                    )
                    captions.set_playback_source_status(
                        cast(Celune, engine), 2, "Speaking"
                    )
                    buffering.queue_playback_chunk(
                        cast(Celune, engine),
                        2,
                        np.full((2400, 2), 0.4, dtype=np.float32),
                        48000,
                    )
                    buffering.queue_playback_done(
                        cast(Celune, engine),
                        2,
                        release_pipeline_when_finished=True,
                    )
                    engine.audio_queue.put(engine.sentinel)
                return False

        fake_stream = InjectingStream()
        assert submission.queue_sfx_audio(
            cast(Celune, engine),
            np.full((9600, 2), 0.1, dtype=np.float32),
            48000,
            "loop.wav",
        )

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            await run_playback_worker(cast(Celune, engine))

        statuses = [msg for msg, _ in engine.statuses]
        assert "Playing loop.wav" in statuses
        assert "Speaking" in statuses
        speaking_index = statuses.index("Speaking")
        assert "Playing loop.wav" in statuses[speaking_index + 1 :]
        engine.caption_progress_callback.assert_called_with(2400.0, 2400.0)

    async def test_playback_worker_ducks_sfx_to_quarter_and_restores_with_fades(
        self,
    ) -> None:
        """Verify speech ducks SFX to 25 percent, then fades it back up."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()

        class InjectingStream(FakeStream):
            """A fake stream that injects speech after SFX has started."""

            def __init__(self) -> None:
                super().__init__()
                self.injected = False

            def write(self, audio: np.ndarray) -> bool:
                super().write(audio)
                if not self.injected:
                    self.injected = True
                    captions.register_playback_source(
                        cast(Celune, engine), 2, kind="speech"
                    )
                    captions.set_playback_source_status(
                        cast(Celune, engine), 2, "Speaking"
                    )
                    for _ in range(3):
                        buffering.queue_playback_chunk(
                            cast(Celune, engine),
                            2,
                            np.zeros((2400, 2), dtype=np.float32),
                            48000,
                        )
                    buffering.queue_playback_done(
                        cast(Celune, engine),
                        2,
                        release_pipeline_when_finished=True,
                    )
                    engine.audio_queue.put(engine.sentinel)
                return False

        fake_stream = InjectingStream()
        assert submission.queue_sfx_audio(
            cast(Celune, engine),
            np.ones((2400 * 12, 2), dtype=np.float32),
            48000,
            "duck.wav",
            volume=0.8,
        )

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            await run_playback_worker(cast(Celune, engine))

        means = [float(np.mean(block)) for block in fake_stream.written]
        assert len(means) >= 6
        assert means[0] > 0.79
        assert min(means) < 0.45
        min_index = means.index(min(means))
        assert min_index > 0
        assert means[min_index] < means[0]
        assert means[-1] > means[min_index] + 0.25
        assert means[-1] > 0.7

    async def test_force_stop_resets_glow_audio_reactivity(self) -> None:
        """Verify forced playback stop clears the glow's audio-reactive state."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.current_voice = "balanced"
        engine.idle_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        fake_stream = FakeStream()

        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((2400, 2), 0.3, dtype=np.float32),
            48000,
        )
        engine.audio_queue.put(engine.force_stop_marker)
        engine.audio_queue.put(engine.sentinel)

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            await run_playback_worker(cast(Celune, engine))

        engine.glow.reset_audio_reactivity.assert_called_once_with()
        assert engine.playback_done.is_set()
        engine.idle_callback.assert_called_once_with()

    async def test_force_stop_during_write_releases_pipeline_once(self) -> None:
        """Verify a stop racing with output writes performs one cleanup only."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.cur_state = "speaking"
        engine.locked = True
        engine.playback_done.clear()
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        stop_results: list[bool] = []

        class StoppingStream(FakeStream):
            """Stop Celune from the output-write callback."""

            def __init__(self) -> None:
                super().__init__()
                self.stop_requested = False

            def write(self, audio: np.ndarray) -> bool:
                super().write(audio)
                if not self.stop_requested:
                    self.stop_requested = True
                    self.assert_stop()
                    engine.audio_queue.put(engine.sentinel)
                return False

            @staticmethod
            def assert_stop() -> None:
                """Request the same stop that the UI command uses."""
                stop_results.append(playback.force_stop_speech(cast(Celune, engine)))

        fake_stream = StoppingStream()
        engine.glow = SimpleNamespace(schedule=mock.Mock())
        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.full((2400, 2), 0.3, dtype=np.float32),
            48000,
        )

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=fake_stream
        ):
            await run_playback_worker(cast(Celune, engine))

        engine.idle_callback.assert_called_once_with()
        assert not engine.locked
        assert stop_results == [True]

    async def test_playback_error_releases_pipeline_after_sfx_output_failure(
        self,
    ) -> None:
        """Verify an output failure cannot leave an SFX pipeline lease held."""
        engine = make_pipeline_engine()
        engine.stream = None
        engine._stream = None
        engine._current_sr = None
        engine.current_sr = None
        engine.dev = False
        engine.sentinel = PipelineStates.TERMINATE
        engine.force_stop_marker = PipelineStates.UTTERANCE_FORCE_END
        engine.text_queue = queue.Queue()
        engine.audio_queue = queue.Queue()
        assert buffering.acquire_pipeline(cast(Celune, engine), "sfx")
        captions.register_playback_source(cast(Celune, engine), 1, kind="sfx")
        buffering.queue_playback_chunk(
            cast(Celune, engine),
            1,
            np.zeros((2400, 2), dtype=np.float32),
            48000,
        )
        buffering.queue_playback_done(cast(Celune, engine), 1)
        engine.audio_queue.put(engine.sentinel)

        class FailingStream(FakeStream):
            """Raise when the playback worker writes the SFX block."""

            def write(self, audio: np.ndarray) -> bool:
                discard(audio)
                raise RuntimeError("simulated SFX output failure")

        with mock.patch(
            "celune.pipeline.playback.sd.OutputStream", return_value=FailingStream()
        ):
            await run_playback_worker(cast(Celune, engine))

        assert not engine.locked
        assert engine._pipeline_lock_owner is None
        assert engine.playback_done.is_set()

    def test_finalize_playback_idle_resets_glow_audio_reactivity(self) -> None:
        """Verify normal playback completion restores the resting glow."""
        engine = make_pipeline_engine()
        engine.locked = False
        engine.cur_state = "speaking"
        engine.dev = False

        playback._finalize_playback_idle(cast(Celune, engine))

        engine.glow.reset_audio_reactivity.assert_called_once_with()
        assert engine.playback_done.is_set()
        assert engine.cur_state == "idle"
        engine.idle_callback.assert_called_once_with()

    def test_one_shot_playback_skips_voice_analysis_import(self) -> None:
        """Keep optional analysis dependencies out of one-shot playback."""
        engine = make_pipeline_engine()
        engine.backend_mode = "one_shot"
        engine.log_level = "debug"
        engine.locked = False
        engine.cur_state = "speaking"

        with (
            mock.patch.dict(sys.modules, {"celune.analysis": None}),
            mock.patch("celune.pipeline.playback.random.random", return_value=0.5),
        ):
            playback._finalize_playback_idle(
                cast(Celune, engine),
                saved_path="outputs/one-shot.flac",
                analysis_audio=np.zeros(16, dtype=np.float32),
            )

    def test_finalize_playback_idle_restores_maintained_status(self) -> None:
        """Keep the active agent task status after its speech finishes."""
        engine = make_pipeline_engine()
        engine.locked = False
        engine.cur_state = "classifying"
        engine._speech_status_restore = {42: "classifying"}
        engine.agent_runtime = SimpleNamespace(
            get_active_task=mock.Mock(return_value=SimpleNamespace(is_terminal=False))
        )
        maintained: list[bool] = []
        engine.idle_callback.side_effect = lambda: maintained.append(
            engine._maintain_status_after_playback
        )

        playback._finalize_playback_idle(cast(Celune, engine), source_id=42)

        assert engine.cur_state == "classifying"
        assert engine._speech_status_restore == {}
        assert not engine._maintain_status_after_playback
        assert maintained == [True]
        engine.idle_callback.assert_called_once_with()

    def test_finalize_playback_idle_clears_maintained_status_without_active_task(
        self,
    ) -> None:
        """Return to idle when maintained speech outlives its agent task."""
        engine = make_pipeline_engine()
        engine.locked = False
        engine.cur_state = "speaking"
        engine._speech_status_restore = {42: "speaking"}
        engine.agent_runtime = SimpleNamespace(
            get_active_task=mock.Mock(return_value=None)
        )

        playback._finalize_playback_idle(cast(Celune, engine), source_id=42)

        assert engine.cur_state == "idle"
        assert engine._speech_status_restore == {}
        assert not engine._maintain_status_after_playback
        engine.idle_callback.assert_called_once_with()

    def test_finalize_playback_idle_does_not_announce_readiness_while_reloading(
        self,
    ) -> None:
        """Verify transitional playback does not announce readiness mid-reload."""
        engine = make_pipeline_engine()
        engine.locked = True
        engine.loaded = False
        engine.cur_state = "reloading"

        playback._finalize_playback_idle(cast(Celune, engine))

        assert ("Ready to speak.", "info") not in engine.messages
        assert not getattr(engine, "_ready_announced", False)
        assert engine.cur_state == "reloading"

    def test_finalize_playback_idle_does_not_announce_readiness_in_agent_test(
        self,
    ) -> None:
        """Keep the normal speech readiness message out of the agent test log."""
        engine = make_pipeline_engine()
        engine.backend_mode = "agent_test"
        engine.locked = False
        engine.loaded = True
        engine.cur_state = "speaking"

        with mock.patch("celune.pipeline.playback.random.random", return_value=0.5):
            playback._finalize_playback_idle(cast(Celune, engine))

        assert ("Ready to speak.", "info") not in engine.messages
        assert engine._ready_announced

    def test_finalize_playback_idle_does_not_emit_idle_callback_while_locked(
        self,
    ) -> None:
        """Verify locked non-readiness playback cannot unlock the UI through idle callbacks."""
        engine = make_pipeline_engine()
        engine.locked = True
        engine.loaded = False
        engine.cur_state = "reloading"

        playback._finalize_playback_idle(cast(Celune, engine))

        engine.idle_callback.assert_not_called()
        assert engine.playback_done.is_set()
        assert engine.cur_state == "reloading"

    def test_finalize_playback_idle_does_not_unlock_voice_reload(self) -> None:
        """Verify a voice reload remains transitional after pending playback drains."""
        engine = make_pipeline_engine()
        engine.locked = False
        engine.loaded = True
        engine.cur_state = "reloading"

        playback._finalize_playback_idle(cast(Celune, engine))

        engine.idle_callback.assert_not_called()
        assert engine.playback_done.is_set()
        assert engine.cur_state == "reloading"

    def test_think_builds_persona_payload_and_queues_response(self) -> None:
        """Verify Persona request formatting without loading a Persona model.

        Raises:
            AssertionError: Persona request behavior changes unexpectedly.
        """

        class FakeResponse:
            """Fake API response class."""

            @staticmethod
            def raise_for_status() -> None:
                """Fake return of raise_for_status()."""

            @staticmethod
            def json() -> JSONSerializable:
                """Return a fake response.

                Returns:
                    JSONSerializable: A JSON-serializable fake response.
                """
                return {"response": "I can help with that."}

        class FakeVision:
            """Fake vision API class object."""

            def __init__(self) -> None:
                self.payload: Optional[JSON] = None

            def post(self, json: JSON) -> FakeResponse:
                """Post a fake request.

                Args:
                    json: The JSON body to be posted.

                Returns:
                    FakeResponse: A fake response object.
                """
                self.payload = json
                return FakeResponse()

        engine = make_pipeline_engine()
        engine.config = {
            "vram": "high",
            "persona": {"model_id": "fixture/persona-test"},
            "persona_persona": "The active character is gentle and observant.",
            "persona_context": "The user is testing request formatting.",
        }
        engine.current_character = "Celune"
        engine.current_voice = "calm"
        engine.voice_prompt = "small pauses, soft delivery"
        engine.current_character_persona = CEVoicePersona(
            identity=PersonaIdentity(
                name="Celune",
                profile="A quietly attentive nocturnal presence with emotional continuity.",
            ),
            speaking_style="Soft-spoken, intimate, and reflective without sounding timid.",
            boundaries=("Do not drift into customer-support phrasing.",),
            prompt_rules=(
                "Treat the user as someone already in conversation with the character.",
            ),
            example_dialogue=(
                "User: i think i fixed it",
                "Celune: Sounds like you finally wrestled it into behaving.",
            ),
            style=PersonaStyleValues(
                warmth="high",
                directness="mid",
                humor="low",
                detail="mid",
                formality="low",
                enthusiasm="low",
            ),
        )
        engine.persona_history = [{"role": "assistant", "content": "Earlier reply."}]
        engine.vision = FakeVision()
        engine.dev = False
        prepare_persona_conversation_engine(cast(Celune, engine))

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert core_conversation.think(cast(Celune, engine), "What now?")

        wait_for_persona_worker(cast(Celune, engine))
        request = engine.text_queue.get_nowait()
        assert request.text == "I can help with that."
        assert not request.save

        payload = cast(JSON, engine.vision.payload)
        assert payload["model"] == "fixture/persona-test"
        assert payload["quantization"] == "4bit"
        assert payload["quantized"] is True
        assert payload["request"] == "What now?"
        assert payload["user"] == "What now?"
        assert payload["character"] == "Celune"

        character_card = cast(str, payload["character_card"])
        system_prompt = cast(str, payload["system"])
        messages = cast(list[dict[str, str]], payload["messages"])
        assert "Name: Celune" in character_card
        assert "The active character is gentle and observant." in character_card
        assert (
            "A quietly attentive nocturnal presence with emotional continuity."
            in character_card
        )
        assert "Soft-spoken, intimate, and reflective" in character_card
        assert "Prompt Rules:" in character_card
        assert "Example Dialogue:" in character_card
        assert "<profile>" in system_prompt
        assert "<behavior>" in system_prompt
        assert "## Identity" in system_prompt
        assert "Name: Celune" in system_prompt
        assert "<history>" not in system_prompt
        assert "Earlier reply." not in system_prompt
        assert messages[0] == {"role": "system", "content": system_prompt}
        assert messages[-1] == {"role": "user", "content": "What now?"}
        assert messages[1] == {"role": "assistant", "content": "Earlier reply."}
        assert len(messages) == 3
        assert engine.persona_history[-2:] == [
            {"role": "user", "content": "What now?"},
            {"role": "assistant", "content": "I can help with that."},
        ]

    def test_agent_classification_request_includes_bounded_short_term_history(
        self,
    ) -> None:
        """Resolve follow-up references from short-term history, without memories."""
        engine = make_pipeline_engine()
        engine.config = {
            "vram": "high",
            "persona": {
                "model_id": "fixture/persona-test",
                "memory": {"max_short_term_messages": 4},
            },
        }
        engine.persona_history = [
            {"role": "assistant", "content": "Too old to route."},
            {
                "role": "user",
                "content": "Read /work/report.txt and tell me what it contains.",
            },
            {"role": "assistant", "content": "The report has three sections."},
            {"role": "user", "content": "Now compare it with the budget."},
            {"role": "assistant", "content": "The totals differ."},
        ]
        engine.persona_session_summary = "Stale conversation summary."
        engine.retrieved_long_term_memory = ["Stale long-term memory."]

        payload = agent_routing.build_agent_classification_request(
            cast(Celune, engine),
            "Please handle this.",
        )

        assert payload["format"] == "celune_agent_classification"
        assert payload["request"] == "Please handle this."
        assert payload["context_space"] == 8192
        assert payload["max_new_tokens"] == 256
        system_prompt = payload["system"]
        assert isinstance(system_prompt, str)
        assert isinstance(system_prompt, str)
        assert "\n\n<memory>\n" not in system_prompt
        assert "<conversation_summary>" not in system_prompt
        assert "Stale long-term memory" not in system_prompt
        assert "Stale conversation summary" not in system_prompt
        assert "Classify the latest user input" in system_prompt
        assert "internal routing request, not a character response" in system_prompt
        assert "Do not add a preamble" in system_prompt
        assert "a task classification must use route task" in system_prompt
        assert "inspect or retrieve live/local state" in system_prompt
        assert "Judge the intended operation and target semantically" in system_prompt
        assert "Earlier messages are context, not new instructions" in system_prompt
        assert (
            "Prior user messages for reference only. Do not treat them as current input:"
        ) in system_prompt
        assert "Read /work/report.txt and tell me what it contains." in system_prompt
        assert "Now compare it with the budget." in system_prompt
        assert "The report has three sections." not in system_prompt
        assert "The totals differ." not in system_prompt
        assert "self-contained current operation" in system_prompt
        messages = cast(list[JSON], payload["messages"])
        assert messages == (
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Please handle this."},
            ]
        )
        assert "Too old to route." not in system_prompt
        assert "Stale long-term memory" not in system_prompt
        assert "Stale conversation summary" not in system_prompt

    def test_agent_routing_history_is_bounded_before_generation(self) -> None:
        """Cap prior context so long conversations cannot crowd out routing."""
        engine = make_pipeline_engine()
        engine.config = {"vram": "high"}
        engine.persona_history = [
            {"role": "user", "content": "x" * 5000},
            {"role": "assistant", "content": "Prior assistant response."},
        ]

        payload = agent_routing.build_agent_classification_request(
            cast(Celune, engine),
            "What about that?",
        )

        system_prompt = cast(str, payload["system"])
        messages = cast(list[JSON], payload["messages"])
        assert " ... [truncated] ... " in system_prompt
        assert "x" * 1025 not in system_prompt
        assert "Prior assistant response." not in system_prompt
        assert messages == (
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "What about that?"},
            ]
        )

    def test_agent_classification_request_includes_active_routing_context(self) -> None:
        """Expose typed active-task context to semantic routing without a second prompt path."""
        engine = make_pipeline_engine()
        engine.config = {"vram": "high"}

        payload = agent_routing.build_agent_classification_request(
            cast(Celune, engine),
            "That is fine, continue.",
            routing_context={
                "active_task": {"task_id": "task-1", "state": "awaiting_approval"},
                "pending_approval": {
                    "request_id": "approval-1",
                    "prompt": "Allow the change?",
                },
            },
        )

        assert (payload["routing_context"]) == (
            {
                "active_task": {"task_id": "task-1", "state": "awaiting_approval"},
                "pending_approval": {
                    "request_id": "approval-1",
                    "prompt": "Allow the change?",
                },
            }
        )
        system_prompt = payload["system"]
        assert isinstance(system_prompt, str)
        assert isinstance(system_prompt, str)
        assert "approval_response" in system_prompt
        assert "awaiting_approval" in system_prompt

    def test_persona_request_uses_xhigh_quantization(self) -> None:
        """Verify xhigh VRAM presets request Persona in 8-bit mode."""
        engine = make_pipeline_engine()
        engine.config = {"vram": "xhigh", "persona": {"model_id": "fixture/persona"}}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.voice_prompt = None
        engine.persona_history = []

        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            payload = persona_conversation.build_persona_request(
                cast(Celune, engine), "Hello"
            )

        assert payload["quantization"] == "8bit"

    def test_persona_context_space_uses_agent_budget_only_for_agent_requests(
        self,
    ) -> None:
        """Use the smaller VLM context for conversation and larger agent context for tasks."""
        engine = make_pipeline_engine()
        engine.config = {"vram": "high"}

        conversation = persona_conversation.build_persona_request(
            cast(Celune, engine), "Hello"
        )
        assert conversation["context_space"] == 2048

        task = AgentTask(
            task_id="task-context",
            session_id="session-context",
            request=AgentRequest(request="Check the status."),
        )
        agent_context = AgentContext(
            request=task.request,
            mode="agent",
            persona_capabilities=PersonaCapabilities(),
            task=task,
        )
        agent = persona_conversation.build_persona_request(
            cast(Celune, engine),
            task.request.request,
            agent_context=agent_context,
        )
        assert agent["context_space"] == 8192
