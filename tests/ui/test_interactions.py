# SPDX-License-Identifier: Apache-2.0
"""Tests for Textual recording, interaction, and runtime state behavior."""

import time
import asyncio
import logging
import tempfile
import threading
from pathlib import Path
from unittest import mock
from functools import partial
from types import SimpleNamespace
from typing import Optional, cast
from collections.abc import Callable, Iterator

import pytest
import numpy as np
from textual import events
from textual.widget import Widget
from textual.widgets import Label, TextArea, ProgressBar

from celune.ui.app import (
    Button,
    CeluneUI,
    VoiceButton,
    ButtonActions,
    ProgressLabel,
)
from celune.ui.log import SelectableRichLog as RichLog
from celune.i18n import string
from celune.theme import colors
from celune.celune import Celune
from celune.cedts.vpipe import VBackendPipe
from celune.config import Config
from celune.utils import discard
from celune.constants import APP_NAME
from celune.ui import app as ui_app
from celune.ui.theme import severity_color
from celune.ui import runtime as ui_runtime
from celune.typing.agent import AgentTaskState
from celune.typing.modes import OperationState
from celune.ui import resources as ui_resources
from celune.typing.common import JSONSerializable
from celune.dataclasses.events import AgentTaskFinishedEvent

from ..support import FakeBackend
from .fixtures import reset_ui_singletons


class TestUIInteractions:
    """Exercise interactive startup and shutdown behavior independently."""

    @pytest.fixture(autouse=True)
    def _pytest_setup_and_teardown(self) -> Iterator[None]:
        ui_app.ensure_ui_runtime_dependencies()
        yield
        reset_ui_singletons()

    def test_audition_startup_retains_the_configured_return_mode(self) -> None:
        """Initialize workspace state without adding an engine operation mode."""
        ui = CeluneUI(
            initial_workspace="audition",
            audition_return_mode="performance",
        )

        assert ui.active_workspace == "audition"
        assert ui.audition_return_mode == "performance"

    def test_escape_exits_audition_after_cleanup_without_reloading_voice(self) -> None:
        """Stop preview and generation while preserving the engine and active voice."""
        ui = CeluneUI()
        voice = object()
        engine = SimpleNamespace(mode="agent", voice=voice, config={})
        ui.celune = cast(Celune, engine)
        ui.enter_audition_workspace()
        cleanup_order: list[str] = []
        ui.set_audition_cleanup(
            stop_preview=lambda: cleanup_order.append("preview"),
            cancel_generation=lambda: cleanup_order.append("generation"),
        )
        event = SimpleNamespace(
            key="escape",
            prevent_default=mock.Mock(),
            stop=mock.Mock(),
        )

        ui.on_key(cast(events.Key, event))

        assert cleanup_order == ["preview", "generation"]
        assert ui.active_workspace == "speech"
        assert ui.audition_return_mode is None
        assert engine.mode == "agent"
        assert engine.voice is voice
        event.prevent_default.assert_called_once_with()
        event.stop.assert_called_once_with()

    def test_tts_queue_availability_keeps_controls_locked_until_playback_ends(
        self,
    ) -> None:
        """Keep TUI controls disabled after generation while audio is still playing."""
        celune = SimpleNamespace(
            test_finished=False,
            locked=True,
            is_in_tutorial=True,
            voices=("balanced", "bold"),
        )
        change_input_state = mock.Mock()
        change_voice_lock_state = mock.Mock()
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=celune,
                cur_state="idle",
                celune_ready=True,
                _is_agent_test_mode=mock.Mock(return_value=False),
                _cancel_sleep_timer=mock.Mock(),
                safe_status=mock.Mock(),
                input_box=SimpleNamespace(placeholder=""),
                change_input_state=change_input_state,
                change_voice_lock_state=change_voice_lock_state,
            ),
        )

        CeluneUI.tts_queue_avail(ui)

        assert not celune.locked
        change_input_state.assert_called_once_with(locked=True)
        change_voice_lock_state.assert_called_once_with(locked=True)
        assert ui.input_box.placeholder == string("ui.tutorial_placeholder")

    def test_cesn_input_uses_the_singing_api_before_persona_routing(self) -> None:
        """Route explicit notation to singing rather than TTS or Persona."""
        celune = SimpleNamespace(
            test_finished=False,
            operation_state=OperationState.NORMAL,
            cur_state="idle",
            sleeping=False,
            config={"ipa": True},
            sing=mock.Mock(return_value=True),
            say=mock.Mock(return_value=True),
            think=mock.Mock(return_value=True),
        )
        input_box = SimpleNamespace(placeholder="", load_text=mock.Mock())
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=celune,
                _is_ui_test_mode=mock.Mock(return_value=False),
                _is_agent_test_mode=mock.Mock(return_value=False),
                _cancel_sleep_timer=mock.Mock(),
                style_button=SimpleNamespace(actions=None),
                input_box=input_box,
                update_resources=mock.Mock(),
            ),
        )

        assert CeluneUI._submit_text(ui, "[c4:4][a] Ah")

        celune.sing.assert_called_once_with("[c4:4][a] Ah")
        celune.say.assert_not_called()
        celune.think.assert_not_called()

    def test_tts_queue_status_keeps_active_agent_state_visible(self) -> None:
        """Keep the agent task state visible while an agent utterance plays."""
        active_task = SimpleNamespace(
            task_id="active-task",
            state=AgentTaskState.WORKING,
            is_terminal=False,
        )
        celune = SimpleNamespace(
            test_finished=False,
            locked=True,
            is_in_tutorial=False,
            voices=("balanced", "bold"),
            agent_runtime=SimpleNamespace(
                get_active_task=mock.Mock(return_value=active_task)
            ),
        )
        safe_status = mock.Mock()
        refresh_status = mock.Mock()
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=celune,
                cur_state="idle",
                celune_ready=True,
                _is_agent_test_mode=mock.Mock(return_value=False),
                _cancel_sleep_timer=mock.Mock(),
                safe_status=safe_status,
                _refresh_agent_status=refresh_status,
                input_box=SimpleNamespace(placeholder=""),
                change_input_state=mock.Mock(),
                change_voice_lock_state=mock.Mock(),
            ),
        )

        CeluneUI.tts_queue_avail(ui)

        assert ui._agent_task_id == "active-task"
        refresh_status.assert_called_once()
        safe_status.assert_not_called()

    def test_finished_agent_status_returns_to_idle_after_playback(self) -> None:
        """Clear the last terminal task from the TUI once its speech is done."""
        playback_done = threading.Event()
        playback_done.set()
        terminal_task = SimpleNamespace(is_terminal=True)
        runtime = SimpleNamespace(
            get_active_task=mock.Mock(return_value=None),
            get_task=mock.Mock(return_value=terminal_task),
        )
        celune = SimpleNamespace(
            test_finished=False,
            agent_runtime=runtime,
            playback_done=playback_done,
            _maintain_status_after_playback=True,
            cur_state="idle",
            locked=True,
            sleeping=False,
            is_in_tutorial=False,
            voices=("balanced",),
        )
        safe_status = mock.Mock()
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=celune,
                cur_state="idle",
                celune_ready=True,
                _agent_task_id="finished-task",
                _agent_status_signature=("finished-task",),
                _hide_caption_widgets=mock.Mock(),
                _is_agent_test_mode=mock.Mock(return_value=False),
                change_input_state=mock.Mock(),
                change_voice_lock_state=mock.Mock(),
                safe_status=safe_status,
                safe_progress=mock.Mock(),
                _schedule_sleep_timer=mock.Mock(),
                input_box=SimpleNamespace(placeholder=""),
            ),
        )

        CeluneUI.tts_idle(ui)

        assert ui._agent_task_id is None
        assert ui._agent_status_signature is None
        assert celune.cur_state == "idle"
        assert not celune._maintain_status_after_playback
        safe_status.assert_called_once_with(string("status.idle"))

    def test_agent_status_stays_visible_when_playback_ends_during_active_task(
        self,
    ) -> None:
        """Preserve the running task status when one agent utterance finishes."""
        active_task = SimpleNamespace(task_id="active-task", is_terminal=False)
        celune = SimpleNamespace(
            test_finished=False,
            agent_runtime=SimpleNamespace(
                get_active_task=mock.Mock(return_value=active_task)
            ),
            _maintain_status_after_playback=True,
            cur_state="speaking",
            locked=True,
            sleeping=False,
            is_in_tutorial=False,
            voices=("balanced",),
        )
        refresh_status = mock.Mock()
        safe_status = mock.Mock()
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=celune,
                cur_state="idle",
                celune_ready=True,
                _agent_task_id="active-task",
                _hide_caption_widgets=mock.Mock(),
                _is_agent_test_mode=mock.Mock(return_value=False),
                _refresh_agent_status=refresh_status,
                change_input_state=mock.Mock(),
                change_voice_lock_state=mock.Mock(),
                safe_status=safe_status,
                _schedule_sleep_timer=mock.Mock(),
            ),
        )

        CeluneUI.tts_idle(ui)

        assert not celune._maintain_status_after_playback
        assert celune.cur_state == "speaking"
        refresh_status.assert_called_once()
        safe_status.assert_not_called()

    def test_approval_status_survives_the_approval_prompt_playback(self) -> None:
        """Restore the pending approval status after its speech finishes."""
        pending_task = SimpleNamespace(
            task_id="approval-task",
            state=AgentTaskState.AWAITING_APPROVAL,
            is_terminal=False,
            iterations=0,
            needs_context_compaction=False,
            config=SimpleNamespace(max_loops=20),
        )
        runtime = SimpleNamespace(
            get_active_task=mock.Mock(return_value=None),
            get_task=mock.Mock(return_value=pending_task),
        )
        celune = SimpleNamespace(
            test_finished=False,
            agent_runtime=runtime,
            _maintain_status_after_playback=True,
            cur_state="speaking",
            locked=True,
            sleeping=False,
            is_in_tutorial=False,
            voices=("balanced",),
            last_component_busy=None,
        )
        safe_status = mock.Mock()
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=celune,
                cur_state="idle",
                celune_ready=True,
                _agent_task_id="approval-task",
                _agent_status_signature=("approval-task", "stale-speaking"),
                _agent_status_text=ui_runtime._agent_status_text,
                _agent_task_for_display=lambda: ui_runtime._agent_task_for_display(ui),
                _refresh_agent_status=lambda: ui_runtime._refresh_agent_status(ui),
                _hide_caption_widgets=mock.Mock(),
                _is_agent_test_mode=mock.Mock(return_value=False),
                change_input_state=mock.Mock(),
                change_voice_lock_state=mock.Mock(),
                safe_status=safe_status,
                _schedule_sleep_timer=mock.Mock(),
            ),
        )

        CeluneUI.tts_idle(ui)

        assert not celune._maintain_status_after_playback
        assert celune.cur_state == "speaking"
        safe_status.assert_called_once_with(
            string("agent.status.awaiting_approval"), "info"
        )

    def test_approval_status_survives_queue_start(self) -> None:
        """Do not replace a pending approval label with the generic speaking label."""
        pending_task = SimpleNamespace(
            task_id="approval-task",
            state=AgentTaskState.AWAITING_APPROVAL,
            is_terminal=False,
            iterations=0,
            needs_context_compaction=False,
            config=SimpleNamespace(max_loops=20),
        )
        runtime = SimpleNamespace(
            get_active_task=mock.Mock(return_value=None),
            get_task=mock.Mock(return_value=pending_task),
        )
        celune = SimpleNamespace(
            test_finished=False,
            locked=True,
            is_in_tutorial=False,
            voices=("balanced",),
            agent_runtime=runtime,
            last_component_busy=None,
        )
        safe_status = mock.Mock()
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=celune,
                cur_state="idle",
                celune_ready=True,
                _agent_task_id="approval-task",
                _agent_status_signature=("approval-task", "stale-speaking"),
                _agent_status_text=ui_runtime._agent_status_text,
                _agent_task_for_display=lambda: ui_runtime._agent_task_for_display(ui),
                _refresh_agent_status=lambda: ui_runtime._refresh_agent_status(ui),
                _is_agent_test_mode=mock.Mock(return_value=False),
                _cancel_sleep_timer=mock.Mock(),
                safe_status=safe_status,
                input_box=SimpleNamespace(placeholder=""),
                change_input_state=mock.Mock(),
                change_voice_lock_state=mock.Mock(),
            ),
        )

        CeluneUI.tts_queue_avail(ui)

        safe_status.assert_called_once_with(
            string("agent.status.awaiting_approval"), "info"
        )

    def test_finished_task_event_does_not_restore_terminal_status_after_idle(
        self,
    ) -> None:
        """Ignore delayed finish events after playback already returned to idle."""
        playback_done = threading.Event()
        playback_done.set()
        safe_status = mock.Mock()
        ui = cast(
            CeluneUI,
            SimpleNamespace(
                celune=SimpleNamespace(
                    agent_runtime=SimpleNamespace(
                        get_active_task=mock.Mock(return_value=None)
                    ),
                    playback_done=playback_done,
                ),
                _run_on_ui_thread=lambda callback: callback(),
                safe_status=safe_status,
                _agent_task_id="old-task",
            ),
        )

        ui_runtime._on_agent_task_finished(
            ui,
            cast(AgentTaskFinishedEvent, SimpleNamespace(task_id="old-task")),
        )

        assert ui._agent_task_id is None
        safe_status.assert_called_once_with(string("status.idle"))

    def test_vc_recording_vad_plays_leading_silence(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify live VC converts and plays silence while its VAD gate is closed."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        converted_chunks: list[np.ndarray] = []
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                input_mode="voice_conversion",
                vc_backend=SimpleNamespace(),
                convert_audio=mock.Mock(
                    side_effect=lambda audio, sample_rate, label=None, **_kwargs: (
                        converted_chunks.append(
                            np.asarray(audio, dtype=np.float32).copy()
                        )
                        or SimpleNamespace(
                            audio=np.asarray(audio, dtype=np.float32).copy(),
                            sample_rate=sample_rate,
                            label=label or "Stereo Mix",
                        )
                    )
                ),
                is_in_tutorial=False,
                dev=False,
                config={"input_device": "Stereo Mix (Realtek)"},
            ),
        )
        ui.safe_log = mock.Mock()
        ui.update_resources = mock.Mock()
        captured_callback: Optional[ui_app.VCAudioCallback] = None

        def invoke_captured_callback(
            callback: ui_app.VCAudioCallback,
            audio: np.ndarray,
        ) -> None:
            callback(
                audio,
                len(audio),
                None,
                None,
            )

        class FakeInputStream:
            """Tiny input-stream fake for VC VAD recording tests."""

            def __init__(self, **kwargs) -> None:
                nonlocal captured_callback
                captured_callback = kwargs["callback"]
                self.start = mock.Mock()
                self.stop = mock.Mock()
                self.close = mock.Mock()

        with (
            mock.patch(
                "celune.ui.app.sd.query_devices",
                return_value={
                    "max_input_channels": 2,
                    "default_samplerate": 48000,
                    "name": "Stereo Mix",
                },
            ),
            mock.patch("celune.ui.app.sd.InputStream", side_effect=FakeInputStream),
            mock.patch(
                "celune.ui.app.queue_streaming_sfx_audio", return_value=1
            ) as queue_stream,
            mock.patch("celune.ui.app.finish_streaming_sfx_audio"),
        ):
            start_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, start_event))

            if captured_callback is None or not callable(captured_callback):
                pytest.fail("recording callback was not registered")
            else:
                invoke_captured_callback(
                    captured_callback,
                    np.full((48000, 2), 0.001, dtype=np.float32),
                )
                for _ in range(50):
                    if converted_chunks:
                        break
                    time.sleep(0.01)

            stop_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, stop_event))

        assert converted_chunks
        assert np.allclose(converted_chunks[0], 0.0)
        queue_stream.assert_called_once()

    def test_vc_recording_vad_preroll_keeps_speech_onset(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify live VC prepends a short preroll so VAD onset is not clipped."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        converted_chunks: list[np.ndarray] = []
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                input_mode="voice_conversion",
                vc_backend=SimpleNamespace(),
                convert_audio=mock.Mock(
                    side_effect=lambda audio, sample_rate, label=None, **_kwargs: (
                        converted_chunks.append(
                            np.asarray(audio, dtype=np.float32).copy()
                        )
                        or SimpleNamespace(
                            audio=np.asarray(audio, dtype=np.float32).copy(),
                            sample_rate=sample_rate,
                            label=label or "Stereo Mix",
                        )
                    )
                ),
                is_in_tutorial=False,
                dev=False,
                config={"input_device": "Stereo Mix (Realtek)"},
            ),
        )
        ui.safe_log = mock.Mock()
        ui.update_resources = mock.Mock()
        captured_callback: Optional[ui_app.VCAudioCallback] = None

        class FakeAIVAD:
            """Tiny AI VAD stub with a deterministic speech onset."""

            @staticmethod
            def has_voice(audio: np.ndarray, sample_rate: int) -> bool:
                """Report only the loud synthetic buffer as speech.

                Args:
                    audio: Input audio block inspected by the fake detector.
                    sample_rate: Input audio sample rate.

                Returns:
                    bool: Whether the fake detector considers speech active.
                """
                discard(sample_rate)
                return float(np.max(np.abs(audio))) >= 0.05

            def reset(self) -> None:
                """Reset the fake detector state."""

        fake_vad = FakeAIVAD()

        def invoke_captured_callback(
            callback: ui_app.VCAudioCallback,
            audio: np.ndarray,
        ) -> None:
            callback(
                audio,
                len(audio),
                None,
                None,
            )

        class FakeInputStream:
            """Tiny input-stream fake for VC VAD preroll tests."""

            def __init__(self, **kwargs) -> None:
                nonlocal captured_callback
                captured_callback = kwargs["callback"]

                def start_recording() -> None:
                    callback = captured_callback
                    if callback is None:
                        raise AssertionError("recording callback was not registered")
                    invoke_captured_callback(
                        callback,
                        np.full((1000, 2), 0.004, dtype=np.float32),
                    )

                self.start = mock.Mock(side_effect=start_recording)
                self.stop = mock.Mock()
                self.close = mock.Mock()

        with (
            mock.patch(
                "celune.ui.app.create_live_voice_activity_detector",
                return_value=fake_vad,
            ),
            mock.patch(
                "celune.ui.app.sd.query_devices",
                return_value={
                    "max_input_channels": 2,
                    "default_samplerate": 48000,
                    "name": "Stereo Mix",
                },
            ),
            mock.patch("celune.ui.app.sd.InputStream", side_effect=FakeInputStream),
            mock.patch("celune.ui.app.queue_streaming_sfx_audio", return_value=1),
            mock.patch("celune.ui.app.finish_streaming_sfx_audio"),
        ):
            start_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, start_event))

            if captured_callback is None or not callable(captured_callback):
                pytest.fail("recording callback was not registered")
            else:
                invoke_captured_callback(
                    captured_callback,
                    np.full((1000, 2), 0.004, dtype=np.float32),
                )
                invoke_captured_callback(
                    captured_callback,
                    np.full((2000, 2), 0.05, dtype=np.float32),
                )
                time.sleep(0.05)

            stop_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, stop_event))

        speech_chunks = [
            chunk for chunk in converted_chunks if not np.allclose(chunk, 0.0)
        ]
        assert speech_chunks
        assert len(speech_chunks[0]) >= 3000
        assert (float(speech_chunks[0][0, 0])) == pytest.approx(
            0.004, abs=10**-7, rel=0
        )
        assert (float(speech_chunks[0][-1, 0])) == pytest.approx(
            0.05, abs=10**-7, rel=0
        )

    def test_vc_recording_flushes_active_speech_before_end_of_phrase(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify live VC can submit one mid-speech chunk before silence arrives."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        converted_chunks: list[np.ndarray] = []
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                input_mode="voice_conversion",
                vc_backend=SimpleNamespace(),
                convert_audio=mock.Mock(
                    side_effect=lambda audio, sample_rate, label=None, **_kwargs: (
                        converted_chunks.append(
                            np.asarray(audio, dtype=np.float32).copy()
                        )
                        or SimpleNamespace(
                            audio=np.asarray(audio, dtype=np.float32).copy(),
                            sample_rate=sample_rate,
                            label=label or "Stereo Mix",
                        )
                    )
                ),
                is_in_tutorial=False,
                dev=False,
                config={"input_device": "Stereo Mix (Realtek)"},
            ),
        )
        ui.safe_log = mock.Mock()
        ui.update_resources = mock.Mock()
        captured_callback: Optional[ui_app.VCAudioCallback] = None

        def invoke_captured_callback(
            callback: ui_app.VCAudioCallback,
            audio: np.ndarray,
        ) -> None:
            callback(
                audio,
                len(audio),
                None,
                None,
            )

        class FakeInputStream:
            """Tiny input-stream fake for live VC mid-speech chunk flushing."""

            def __init__(self, **kwargs) -> None:
                nonlocal captured_callback
                captured_callback = kwargs["callback"]
                self.start = mock.Mock()
                self.stop = mock.Mock()
                self.close = mock.Mock()

        with (
            mock.patch(
                "celune.ui.app.create_live_voice_activity_detector",
                return_value=None,
            ),
            mock.patch(
                "celune.ui.app.sd.query_devices",
                return_value={
                    "max_input_channels": 2,
                    "default_samplerate": 48000,
                    "name": "Stereo Mix",
                },
            ),
            mock.patch("celune.ui.app.sd.InputStream", side_effect=FakeInputStream),
            mock.patch(
                "celune.ui.app.queue_streaming_sfx_audio", return_value=1
            ) as queue_stream,
            mock.patch("celune.ui.app.finish_streaming_sfx_audio"),
        ):
            start_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, start_event))

            if captured_callback is None or not callable(captured_callback):
                pytest.fail("recording callback was not registered")
            else:
                invoke_captured_callback(
                    captured_callback,
                    np.full((40000, 2), 0.05, dtype=np.float32),
                )
                invoke_captured_callback(
                    captured_callback,
                    np.full((40000, 2), 0.05, dtype=np.float32),
                )
                trailing_audio = np.full((1000, 2), 0.004, dtype=np.float32)
                invoke_captured_callback(captured_callback, trailing_audio)
                for _ in range(50):
                    if len(converted_chunks) >= 3:
                        break
                    time.sleep(0.01)

            assert len(converted_chunks) >= 3
            assert (
                queue_stream.call_args.kwargs["status_label_key"]
                == "pipeline.revoicing_label"
            )
            assert queue_stream.call_args.kwargs["low_latency"] is True

            stop_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, stop_event))

        assert converted_chunks
        assert converted_chunks[0].shape[0] >= 17000
        assert np.allclose(converted_chunks[-1], trailing_audio)

    def test_vc_recording_uses_energy_onset_with_ai_vad(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify current audio energy preserves onset while AI VAD catches up."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        converted_chunks: list[np.ndarray] = []
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                input_mode="voice_conversion",
                vc_backend=SimpleNamespace(),
                convert_audio=mock.Mock(
                    side_effect=lambda audio, sample_rate, label=None, **_kwargs: (
                        converted_chunks.append(
                            np.asarray(audio, dtype=np.float32).copy()
                        )
                        or SimpleNamespace(
                            audio=np.asarray(audio, dtype=np.float32).copy(),
                            sample_rate=sample_rate,
                            label=label or "Stereo Mix",
                        )
                    )
                ),
                is_in_tutorial=False,
                dev=False,
                config={"input_device": "Stereo Mix (Realtek)"},
            ),
        )
        ui.safe_log = mock.Mock()
        ui.update_resources = mock.Mock()
        captured_callback: Optional[ui_app.VCAudioCallback] = None

        class FakeAIVAD:
            """Tiny AI VAD stub forcing every callback to non-speech."""

            def __init__(self) -> None:
                self.calls = 0
                self.last_shape = ()
                self.last_sample_rate = 0

            def has_voice(self, audio: np.ndarray, sample_rate: int) -> bool:
                """Report every callback as non-speech.

                Args:
                    audio: Input audio block inspected by the fake detector.
                    sample_rate: Input audio sample rate.

                Returns:
                    bool: Always ``False`` so silent VC conversion is queued.
                """
                self.calls += 1
                self.last_shape = audio.shape
                self.last_sample_rate = sample_rate
                return False

            def reset(self) -> None:
                """Reset the fake detector state."""

        fake_vad = FakeAIVAD()

        def invoke_captured_callback(
            callback: ui_app.VCAudioCallback,
            audio: np.ndarray,
        ) -> None:
            callback(
                audio,
                len(audio),
                None,
                None,
            )

        class FakeInputStream:
            """Tiny input-stream fake for VC AI VAD tests."""

            def __init__(self, **kwargs) -> None:
                nonlocal captured_callback
                captured_callback = kwargs["callback"]
                self.start = mock.Mock()
                self.stop = mock.Mock()
                self.close = mock.Mock()

        with (
            mock.patch(
                "celune.ui.app.create_live_voice_activity_detector",
                return_value=fake_vad,
            ),
            mock.patch(
                "celune.ui.app.sd.query_devices",
                return_value={
                    "max_input_channels": 2,
                    "default_samplerate": 48000,
                    "name": "Stereo Mix",
                },
            ),
            mock.patch("celune.ui.app.sd.InputStream", side_effect=FakeInputStream),
            mock.patch("celune.ui.app.queue_streaming_sfx_audio", return_value=1),
            mock.patch("celune.ui.app.finish_streaming_sfx_audio"),
        ):
            start_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, start_event))

            if captured_callback is None or not callable(captured_callback):
                pytest.fail("recording callback was not registered")
            else:
                invoke_captured_callback(
                    captured_callback,
                    np.full((120000, 2), 0.2, dtype=np.float32),
                )
                for _ in range(50):
                    if converted_chunks:
                        break
                    time.sleep(0.01)

            stop_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, stop_event))

        assert fake_vad.calls >= 1
        assert converted_chunks
        assert np.any(np.abs(converted_chunks[0]) >= 0.05)

    def test_vc_recording_ai_vad_exception_keeps_detector_active(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify one AI VAD callback failure does not disable AI VAD forever."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                input_mode="voice_conversion",
                vc_backend=SimpleNamespace(),
                convert_audio=mock.Mock(
                    side_effect=lambda audio, sample_rate, label=None, **_kwargs: (
                        SimpleNamespace(
                            audio=np.asarray(audio, dtype=np.float32).copy(),
                            sample_rate=sample_rate,
                            label=label or "Stereo Mix",
                        )
                    )
                ),
                is_in_tutorial=False,
                dev=False,
                config={"input_device": "Stereo Mix (Realtek)"},
            ),
        )
        ui.safe_log = mock.Mock()
        ui.update_resources = mock.Mock()
        captured_callback: Optional[ui_app.VCAudioCallback] = None

        class FlakyAIVAD:
            """Tiny AI VAD stub that fails once and then keeps working."""

            def __init__(self) -> None:
                self.calls = 0
                self.reset_calls = 0

            def has_voice(self, audio: np.ndarray, sample_rate: int) -> bool:
                """Raise once, then report non-speech.

                Args:
                    audio: Input audio block inspected by the fake detector.
                    sample_rate: Input audio sample rate.

                Returns:
                    bool: ``False`` after the first forced failure.

                Raises:
                    RuntimeError: The first detector call fails intentionally.
                """
                self.calls += 1
                discard(audio)
                discard(sample_rate)
                if self.calls == 1:
                    raise RuntimeError("test failure")
                return False

            def reset(self) -> None:
                """Reset the fake detector state."""
                self.reset_calls += 1

        fake_vad = FlakyAIVAD()

        def invoke_captured_callback(
            callback: ui_app.VCAudioCallback,
            audio: np.ndarray,
        ) -> None:
            callback(
                audio,
                len(audio),
                None,
                None,
            )

        class FakeInputStream:
            """Tiny input-stream fake for VC AI VAD recovery tests."""

            def __init__(self, **kwargs) -> None:
                nonlocal captured_callback
                captured_callback = kwargs["callback"]
                self.start = mock.Mock()
                self.stop = mock.Mock()
                self.close = mock.Mock()

        with (
            mock.patch(
                "celune.ui.app.create_live_voice_activity_detector",
                return_value=fake_vad,
            ),
            mock.patch(
                "celune.ui.app.sd.query_devices",
                return_value={
                    "max_input_channels": 2,
                    "default_samplerate": 48000,
                    "name": "Stereo Mix",
                },
            ),
            mock.patch("celune.ui.app.sd.InputStream", side_effect=FakeInputStream),
            mock.patch("celune.ui.app.queue_streaming_sfx_audio", return_value=1),
            mock.patch("celune.ui.app.finish_streaming_sfx_audio"),
        ):
            start_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, start_event))

            if captured_callback is None or not callable(captured_callback):
                pytest.fail("recording callback was not registered")
            else:
                invoke_captured_callback(
                    captured_callback,
                    np.full((2048, 2), 0.2, dtype=np.float32),
                )
                invoke_captured_callback(
                    captured_callback,
                    np.full((2048, 2), 0.2, dtype=np.float32),
                )
                time.sleep(0.05)

            stop_event = SimpleNamespace(
                key="ctrl+r",
                prevent_default=mock.Mock(),
                stop=mock.Mock(),
            )
            ui.on_key(cast(events.Key, stop_event))

        assert fake_vad.calls == 2
        assert fake_vad.reset_calls == 1

    def test_ctrl_r_wakes_sleeping_celune_without_starting_recording(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify ^R wakes a sleeping VC runtime instead of starting capture."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                input_mode="voice_conversion",
                vc_backend=SimpleNamespace(),
                sleeping=True,
                cur_state="sleeping",
                config={},
            ),
        )
        ui.safe_status = mock.Mock()
        ui.change_input_state = mock.Mock()
        ui.wake_from_sleep = mock.Mock()
        ui._cancel_sleep_timer = mock.Mock()
        ui.toggle_vc_recording = mock.Mock(return_value=True)

        start_event = SimpleNamespace(
            key="ctrl+r",
            prevent_default=mock.Mock(),
            stop=mock.Mock(),
        )

        ui.on_key(cast(events.Key, start_event))

        ui._cancel_sleep_timer.assert_called_once()
        ui.safe_status.assert_called_once_with("Waking up")
        ui.change_input_state.assert_called_once_with(locked=True)
        ui.wake_from_sleep.assert_called_once_with()
        ui.toggle_vc_recording.assert_not_called()
        start_event.prevent_default.assert_called_once_with()
        start_event.stop.assert_called_once_with()

    def test_ctrl_t_preserves_config_order_when_saving_theme(self) -> None:
        """Keep the user's YAML key order when the theme shortcut saves config."""
        ui = CeluneUI()
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={"zebra": "first", "alpha": "second", "theme": "dark"},
                test_finished=False,
                cur_state="idle",
                operation_state=OperationState.NORMAL,
            ),
        )
        ui._apply_theme = mock.Mock()
        ui.update_resources = mock.Mock()
        event = SimpleNamespace(
            key="ctrl+t",
            prevent_default=mock.Mock(),
            stop=mock.Mock(),
        )

        with tempfile.TemporaryDirectory() as temporary:
            config_file = Path(temporary) / "config.yaml"
            with mock.patch.object(
                ui_app,
                "config_path",
                return_value=config_file,
                create=True,
            ):
                ui.on_key(cast(events.Key, event))

            saved_config = config_file.read_text(encoding="utf-8")

        assert saved_config.index("zebra:") < saved_config.index("alpha:")
        assert saved_config.index("alpha:") < saved_config.index("theme:")
        event.prevent_default.assert_called_once_with()

    def test_ctrl_j_submits_input_once_and_stops_key_propagation(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify the command shortcut consumes its key after one submission."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.input_box = TextArea()
        ui.input_box.load_text("/vram")
        ui._submit_text = mock.Mock(return_value=True)
        ui.celune = cast(Celune, SimpleNamespace(test_finished=False, cur_state="idle"))

        event = SimpleNamespace(
            key="ctrl+j",
            prevent_default=mock.Mock(),
            stop=mock.Mock(),
        )

        ui.on_key(cast(events.Key, event))

        ui._submit_text.assert_called_once_with("/vram")
        event.prevent_default.assert_called_once_with()
        event.stop.assert_called_once_with()

    def test_degraded_state_keeps_backend_recovery_command_submittable(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Allow the user to type and submit a backend reload while degraded."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.input_box = TextArea()
        ui.input_box.load_text("/backend left mini")
        ui._submit_text = mock.Mock(return_value=True)
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                test_finished=False,
                cur_state="degraded",
                operation_state=OperationState.DEGRADED,
            ),
        )

        event = SimpleNamespace(
            key="ctrl+j",
            prevent_default=mock.Mock(),
            stop=mock.Mock(),
        )

        ui.on_key(cast(events.Key, event))

        ui._submit_text.assert_called_once_with("/backend left mini")
        event.prevent_default.assert_called_once_with()
        event.stop.assert_called_once_with()

    def test_graceful_exit_uses_live_vc_shutdown_path(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify app exit stops live VC before closing the runtime."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.celune = cast(Celune, SimpleNamespace(close=mock.Mock()))
        ui._shutdown_live_vc_recording = mock.Mock()
        ui.exit = mock.Mock()

        ui._graceful_exit()

        assert ui.cur_state == "exiting"
        ui._shutdown_live_vc_recording.assert_called_once_with()
        cast(mock.Mock, ui.celune.close).assert_called_once_with()
        ui.exit.assert_called_once_with()

    def test_graceful_exit_fades_screen_before_unmounting(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify the visible screen fades before Textual is asked to exit."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui._shutdown_runtime = mock.Mock()
        ui.exit = mock.Mock()
        screen_styles = SimpleNamespace(
            opacity=1.0,
            scrollbar_size_vertical=2,
            scrollbar_size_horizontal=1,
        )
        screen = SimpleNamespace(
            styles=screen_styles,
            query=mock.Mock(),
            refresh=mock.Mock(),
            _vertical_scrollbar=SimpleNamespace(display=True),
            _horizontal_scrollbar=SimpleNamespace(display=True),
            _scrollbar_corner=SimpleNamespace(display=True),
            show_vertical_scrollbar=True,
            show_horizontal_scrollbar=True,
        )
        child_styles = SimpleNamespace(
            scrollbar_size_vertical=2,
            scrollbar_size_horizontal=1,
        )
        child = SimpleNamespace(
            styles=child_styles,
            refresh=mock.Mock(),
            _vertical_scrollbar=SimpleNamespace(display=True),
            _horizontal_scrollbar=SimpleNamespace(display=True),
            _scrollbar_corner=SimpleNamespace(display=True),
            show_vertical_scrollbar=True,
            show_horizontal_scrollbar=True,
        )
        screen.query.return_value = (child,)
        fade_complete: list[Callable[[], None]] = []
        after_refresh: list[Callable[[], None]] = []

        def capture_fade(*_args, on_complete=None, **_kwargs) -> None:
            if on_complete is not None:
                fade_complete.append(on_complete)

        def capture_after_refresh(callback: Callable[[], None]) -> None:
            after_refresh.append(callback)

        with (
            mock.patch.object(
                CeluneUI,
                "screen",
                new_callable=mock.PropertyMock,
                return_value=screen,
            ),
            mock.patch.object(ui, "_animate_opacity", side_effect=capture_fade) as fade,
            mock.patch.object(
                ui,
                "call_after_refresh",
                side_effect=capture_after_refresh,
            ),
        ):
            ui._graceful_exit()

            fade.assert_called_once_with(
                screen,
                0.0,
                on_complete=mock.ANY,
                duration=ui_app.EXIT_FADE_SECONDS,
            )
            ui._shutdown_runtime.assert_not_called()
            ui.exit.assert_not_called()
            assert len(fade_complete) == 1

            fade_complete[0]()

            assert screen.refresh.call_args == mock.call(repaint=True)
            assert screen.styles.opacity == 0.0
            for widget in (screen, child):
                assert widget.styles.scrollbar_size_vertical == 0
                assert widget.styles.scrollbar_size_horizontal == 0
                assert not widget.show_vertical_scrollbar
                assert not widget.show_horizontal_scrollbar
                assert not widget._vertical_scrollbar.display
                assert not widget._horizontal_scrollbar.display
                assert not widget._scrollbar_corner.display
            ui._shutdown_runtime.assert_not_called()
            ui.exit.assert_not_called()
            assert len(after_refresh) == 1

            after_refresh[0]()

        ui._shutdown_runtime.assert_called_once_with()
        ui.exit.assert_called_once_with()

    def test_graceful_exit_survives_shutdown_exception(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify a core shutdown error cannot escape the exit handler."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui._old_stderr = mock.Mock()
        ui._persist_log_entry = mock.Mock()
        ui._shutdown_runtime = mock.Mock(
            side_effect=RuntimeError("pipeline close failed")
        )
        ui.exit = mock.Mock()

        with mock.patch(
            "celune.ui.app.format_error_message",
            return_value="An internal error occurred: pipeline close failed",
        ):
            ui._graceful_exit()

        ui.exit.assert_called_once_with()
        ui._old_stderr.write.assert_called_once()
        assert "pipeline close failed" in (ui._old_stderr.write.call_args.args[0])
        ui._persist_log_entry.assert_any_call(
            mock.ANY,
            "error",
        )

    def test_shutdown_error_persists_traceback(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify shutdown diagnostics remain available after the UI closes."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui._old_stderr = mock.Mock()

        with tempfile.TemporaryDirectory() as temp_dir:
            ui._log_file_path = Path(temp_dir) / "celune.log"
            with mock.patch(
                "celune.ui.app.format_error_message",
                return_value=(
                    "An internal error occurred: pipeline close failed\ntraceback text"
                ),
            ):
                ui._report_shutdown_error(RuntimeError("pipeline close failed"))

            persisted = ui._log_file_path.read_text(encoding="utf-8")

        assert "pipeline close failed" in persisted
        assert "traceback text" in persisted

    def test_runtime_shutdown_continues_after_live_input_error(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify core teardown still runs when live input cleanup fails."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.celune = cast(Celune, SimpleNamespace(close=mock.Mock()))
        ui._shutdown_live_vc_recording = mock.Mock(
            side_effect=RuntimeError("input close failed")
        )
        ui._report_shutdown_error = mock.Mock()

        ui._shutdown_runtime()

        cast(mock.Mock, ui.celune.close).assert_called_once_with()
        ui._report_shutdown_error.assert_called_once()

    def test_unmount_survives_shutdown_exception(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify late unmount cleanup cannot turn normal exit into an app error."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui._shutdown_runtime = mock.Mock(
            side_effect=RuntimeError("runtime close failed")
        )
        ui._report_shutdown_error = mock.Mock()

        asyncio.run(ui.on_unmount())

        ui._report_shutdown_error.assert_called_once()

    def test_runtime_shutdown_is_idempotent(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify graceful exit and unmount close the core only once."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.celune = cast(Celune, SimpleNamespace(close=mock.Mock()))
        ui._shutdown_live_vc_recording = mock.Mock()
        ui.exit = mock.Mock()

        ui._graceful_exit()
        asyncio.run(ui.on_unmount())

        ui._shutdown_live_vc_recording.assert_called_once_with()
        cast(mock.Mock, ui.celune.close).assert_called_once_with()

    def test_launcher_loss_uses_graceful_exit_path(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify a launcher disconnect routes through normal UI cleanup."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.celune = cast(Celune, SimpleNamespace(close=mock.Mock()))
        ui._shutdown_live_vc_recording = mock.Mock()
        ui.exit = mock.Mock()

        with mock.patch("celune.ui.app.launcher_loss_requested", return_value=True):
            ui._check_launcher_loss()

        assert ui.cur_state == "exiting"
        ui._shutdown_live_vc_recording.assert_called_once_with()
        cast(mock.Mock, ui.celune.close).assert_called_once_with()
        ui.exit.assert_called_once_with()

    def test_start_vc_recording_logs_ambiguous_input_device_as_warning(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify ambiguous VC input device matches do not bubble up as exceptions."""
        ui = CeluneUI()
        request.addfinalizer(partial(setattr, CeluneUI, "_instance", None))
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                input_mode="voice_conversion",
                vc_backend=SimpleNamespace(),
                sleeping=False,
                cur_state="ready",
                config={"input_device": "Razer Kraken V4 - Chat"},
            ),
        )
        ui.safe_log = mock.Mock()

        with (
            mock.patch.object(ui_app, "_RUNTIME_DEPENDENCIES_LOADED", True),
            mock.patch(
                "celune.ui.app.resolve_audio_device_with_info",
                side_effect=ValueError("ambiguous input device"),
            ),
        ):
            assert not ui._start_vc_recording()

        ui.safe_log.assert_called_once_with("ambiguous input device", "warning")

    def test_gpu_usage_returns_cached_sample_without_starting_a_thread(self) -> None:
        """Verify synchronous footer rendering only reads the async sampler cache."""
        with mock.patch("celune.ui.resources._NVIDIA_SMI", "nvidia-smi"):
            previous_tasks = dict(ui_resources._NVIDIA_SMI_TASKS)
            previous_usage = ui_resources._NVIDIA_SMI_USAGE
            ui_resources._NVIDIA_SMI_TASKS.clear()
            ui_resources._NVIDIA_SMI_USAGE = 42
            try:
                assert ui_resources.gpu_usage() == 42
                assert not ui_resources._NVIDIA_SMI_TASKS
            finally:
                ui_resources._NVIDIA_SMI_TASKS.clear()
                ui_resources._NVIDIA_SMI_TASKS.update(previous_tasks)
                ui_resources._NVIDIA_SMI_USAGE = previous_usage

    def test_gpu_usage_worker_is_a_native_async_task(self) -> None:
        """Verify GPU polling is hosted by the current event loop."""

        async def start_and_stop() -> None:
            previous_tasks = dict(ui_resources._NVIDIA_SMI_TASKS)
            try:
                ui_resources._NVIDIA_SMI_TASKS.clear()
                with (
                    mock.patch("celune.ui.resources._NVIDIA_SMI", "nvidia-smi"),
                    mock.patch.object(
                        ui_resources,
                        "_gpu_usage_worker",
                        new=mock.AsyncMock(),
                    ),
                ):
                    ui_resources.start_gpu_usage_worker()
                    task = ui_resources._NVIDIA_SMI_TASKS.get(
                        asyncio.get_running_loop()
                    )
                    assert isinstance(task, asyncio.Task)
                    assert task.get_loop() is asyncio.get_running_loop()
                    await ui_resources.stop_gpu_usage_worker()
                    await asyncio.sleep(0)
            finally:
                ui_resources._NVIDIA_SMI_TASKS.clear()
                ui_resources._NVIDIA_SMI_TASKS.update(previous_tasks)

        asyncio.run(start_and_stop())

    def test_gpu_usage_query_times_out(self) -> None:
        """Keep timed-out GPU polling bounded without asyncio pipe transports."""
        process = SimpleNamespace(
            returncode=None,
            wait=mock.AsyncMock(side_effect=[TimeoutError, 0]),
            kill=mock.Mock(),
        )

        with (
            mock.patch("celune.ui.resources._NVIDIA_SMI", "nvidia-smi"),
            mock.patch(
                "celune.ui.resources.asyncio.create_subprocess_exec",
                new=mock.AsyncMock(return_value=process),
            ) as create_process,
        ):
            assert asyncio.run(ui_resources._query_gpu_usage()) is None

        assert create_process.call_args.args[0] == "nvidia-smi"
        assert create_process.call_args.kwargs["stdout"].closed
        process.kill.assert_called_once_with()
        assert process.wait.await_count == 2

    def test_gpu_usage_query_parses_one_device_sample(self) -> None:
        """Parse nvidia-smi output redirected to a temporary file."""
        process = SimpleNamespace(returncode=0, wait=mock.AsyncMock(return_value=0))

        async def spawn_process(*_args, stdout, **_kwargs):
            stdout.write(b"42\n")
            return process

        with (
            mock.patch("celune.ui.resources._NVIDIA_SMI", "nvidia-smi"),
            mock.patch(
                "celune.ui.resources.asyncio.create_subprocess_exec",
                new=mock.AsyncMock(side_effect=spawn_process),
            ),
        ):
            assert asyncio.run(ui_resources._query_gpu_usage()) == 42

    def test_textual_input_lock_update_with_persona_on_ui_thread(self) -> None:
        """Verify input state updates update with Persona."""
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        persona_config: Config = {"talkback": True}
        ui.celune = cast(
            Celune,
            SimpleNamespace(config={"persona": cast(JSONSerializable, persona_config)}),
        )

        with mock.patch.object(ui, "_persona_loaded") as available:
            ui.change_input_state(locked=True)

        assert ui.input_box.placeholder == "Please wait"
        assert ui.style_button.actions == ButtonActions(press=False, hold=False)
        assert ui.style_button.has_class("-actions-disabled")
        available.assert_not_called()

        with (
            mock.patch.object(ui, "_persona_loaded") as available,
            mock.patch("celune.ui.app.threading.Thread") as thread_cls,
        ):
            ui.change_input_state(locked=False)

        assert ui.input_box.placeholder == string("ui.input_placeholder")
        assert ui.style_button.actions == ButtonActions(press=True, hold=True)
        assert not ui.style_button.has_class("-actions-disabled")
        available.assert_called_once_with()
        thread_cls.return_value.start.assert_called_once()

    @pytest.mark.parametrize(
        ("operation_state", "placeholder_key"),
        (
            (OperationState.NORMAL, "ui.error_placeholder"),
            (OperationState.DEGRADED, "ui.degraded_placeholder"),
            (OperationState.SEMI_FATAL, "ui.fatal_error_placeholder"),
            (OperationState.FATAL, "ui.fatal_error_placeholder"),
        ),
    )
    def test_error_placeholder_reflects_operation_fatality(
        self,
        operation_state: OperationState,
        placeholder_key: str,
    ) -> None:
        """Use fatal wording only for fatal-class operation states."""
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        ui.update_resources = mock.Mock()
        ui.refresh_vc_controls = mock.Mock()
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={},
                cur_state="error",
                operation_state=operation_state,
            ),
        )

        ui.change_input_state(locked=True)

        expected_placeholder = (
            string(placeholder_key)
            if operation_state is OperationState.DEGRADED
            else string(placeholder_key, app_name=APP_NAME)
        )
        assert ui.input_box.placeholder == expected_placeholder

    def test_idle_error_restores_singing_input_placeholder(self) -> None:
        """Restore the active CESN prompt after a rejected singing request."""
        ui = CeluneUI()
        ui.cur_state = "idle"
        ui.input_box = TextArea(placeholder=string("ui.wait_placeholder"))
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        ui.safe_status = mock.Mock()
        ui.update_resources = mock.Mock()
        ui.refresh_vc_controls = mock.Mock()
        ui._schedule_sleep_timer = mock.Mock()
        ui._refresh_persona_availability = mock.Mock()
        ui._hide_caption_widgets = mock.Mock()
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                backend=SimpleNamespace(singing=True),
                config={},
                cur_state="idle",
                locked=False,
            ),
        )

        ui.error(string("cesn.no_notation_found"))

        assert ui.input_box.placeholder == string("ui.cesn_input_placeholder")
        assert ui.style_button.actions == ButtonActions(press=True, hold=True)
        ui.safe_status.assert_called_once_with(
            string("cesn.no_notation_found"), "error"
        )

    def test_change_input_state_reveals_vc_mode_after_backend_switch(self) -> None:
        """Verify the VC mode control appears after switching to voice conversion."""
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.vc_mode_button = Button(string("ui.vc_mode_talk"))
        ui.resources = cast(Label, None)
        ui._input_locked = True
        ui.vc_mode_button.display = False
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={},
                vc_backend=SimpleNamespace(),
                vc_f0_condition=False,
            ),
        )

        with mock.patch("celune.ui.app.threading.Thread") as thread_cls:
            ui.change_input_state(locked=False)

        assert ui.vc_mode_button.display
        assert ui.vc_mode_button.actions == ButtonActions(press=True)
        thread_cls.return_value.start.assert_called_once()

    def test_placeholder_uses_loaded_persona_not_runtime_capability(self) -> None:
        """Verify the input placeholder reflects whether Persona actually loaded."""
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        persona_config: Config = {"enabled": True, "talkback": True}
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={
                    "vram": "high",
                    "persona": cast(JSONSerializable, persona_config),
                },
                vision=None,
            ),
        )

        ui._persona_available = ui.persona_loaded()
        assert ui.normal_input_placeholder() == string("ui.input_placeholder")
        assert ui._normal_input_tooltip() == string(
            "ui.input_tooltip",
            action="think about",
        )
        assert string("ui.input_placeholder") == "Enter text here"

        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={
                    "vram": "high",
                    "persona": cast(JSONSerializable, persona_config),
                },
                vision=SimpleNamespace(),
            ),
        )
        ui._persona_available = ui.persona_loaded()
        assert ui.normal_input_placeholder() == string("ui.say_placeholder")
        assert ui._normal_input_tooltip() == string(
            "ui.input_tooltip",
            action="say",
        )
        assert string("ui.say_placeholder") == "Enter text here"

        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={"mode": "performance", "vram": "high"},
                vision=SimpleNamespace(),
            ),
        )
        assert ui._normal_input_tooltip() == string(
            "ui.input_tooltip",
            action="think about",
        )

    def test_persona_availability_refresh_updates_input_tooltip(self) -> None:
        """Update the tooltip when the background Persona probe completes."""
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui._input_locked = True
        ui._persona_available = False
        ui._run_on_ui_thread = lambda callback: callback()
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={
                    "vram": "high",
                    "persona": cast(JSONSerializable, {"enabled": True}),
                },
                persona_ready=True,
            ),
        )

        with mock.patch("celune.ui.capture.threading.Thread") as thread_cls:
            ui._refresh_persona_availability()
            thread_cls.call_args.kwargs["target"]()

        assert ui._persona_available
        assert ui.input_box.tooltip == string(
            "ui.input_tooltip",
            action="say",
        )

    def test_placeholder_requests_cesn_for_a_right_only_singer(self) -> None:
        """Require CESN when a singing backend is the only loaded text runtime."""
        pipe = VBackendPipe()
        singer = FakeBackend(singing=True)
        pipe.assign("right", "singing", singer)
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={},
                backend=None,
                backend_pipe=pipe,
                right_backend=singer,
                vision=None,
            ),
        )

        assert ui.normal_input_placeholder() == string("ui.cesn_input_placeholder")

    def test_placeholder_reflects_speech_and_singing_backend_availability(self) -> None:
        """Advertise CESN only when a singing runtime is actually loaded."""
        pipe = VBackendPipe()
        speech = FakeBackend()
        pipe.assign("left", "tts", speech)
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        ui.celune = cast(
            Celune,
            SimpleNamespace(config={}, backend_pipe=pipe, vision=None),
        )

        assert ui.normal_input_placeholder() == string("ui.input_placeholder")

        singer = FakeBackend(singing=True)
        pipe.assign("right", "singing", singer)
        assert ui.normal_input_placeholder() == string("ui.text_cesn_input_placeholder")

    def test_placeholder_uses_voice_changer_text_when_vc_backend_is_selected(
        self,
    ) -> None:
        """Verify the input placeholder follows VC backend selection."""
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={},
                vc_backend=SimpleNamespace(),
                vision=SimpleNamespace(),
            ),
        )

        assert ui.normal_input_placeholder() == string("ui.voice_changer_placeholder")

    def test_placeholder_requests_cesn_for_singing_backend(self) -> None:
        """Use a CESN-specific prompt when the active backend sings."""
        ui = CeluneUI()
        ui.input_box = TextArea()
        ui.style_button = VoiceButton(
            "Voice",
            actions=ButtonActions(press=False, hold=False),
        )
        ui.resources = cast(Label, None)
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                config={},
                backend=SimpleNamespace(singing=True),
                vision=SimpleNamespace(),
            ),
        )

        assert ui.normal_input_placeholder() == string("ui.cesn_input_placeholder")

    def test_refresh_vc_controls_hides_mode_button_outside_voice_conversion_mode(
        self,
    ) -> None:
        """Verify VC-only buttons collapse away while the UI is in TTS mode."""
        ui = CeluneUI()
        ui.vc_mode_button = Button(string("ui.vc_mode_talk"))
        ui._cancel_vc_recording = mock.Mock()
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                vc_backend=None,
                vc_f0_condition=False,
            ),
        )

        ui.refresh_vc_controls()

        assert not ui.vc_mode_button.display
        assert ui.vc_mode_button.actions == ButtonActions(press=False)
        ui._cancel_vc_recording.assert_called_once_with(announce=False)

    def test_refresh_vc_controls_shows_mode_button_in_voice_conversion_mode(
        self,
    ) -> None:
        """Verify VC-only buttons return when a VC backend is active."""
        ui = CeluneUI()
        ui._input_locked = False
        ui.vc_mode_button = Button(string("ui.vc_mode_talk"))
        ui._cancel_vc_recording = mock.Mock()
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                vc_backend=SimpleNamespace(),
                vc_f0_condition=True,
            ),
        )

        ui.refresh_vc_controls()

        assert ui.vc_mode_button.display
        assert ui.vc_mode_button.label == string("ui.vc_mode_sing")
        assert ui.vc_mode_button.actions == ButtonActions(press=True)
        ui._cancel_vc_recording.assert_not_called()

    def test_runtime_logger_warning_is_routed_into_ui_logs(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify external Python logger warnings are routed into the UI logs."""
        ui = CeluneUI()
        captured: list[tuple[str, str]] = []
        ui.safe_log = lambda msg, severity="info", **kwargs: captured.append(
            (msg, severity)
        )

        logger = logging.getLogger("torch.utils.flop_counter")

        ui.install_runtime_log_redirects()
        request.addfinalizer(ui._remove_runtime_log_redirects)

        logger.warning("test warning")

        assert captured == [
            (
                "Internal runtime warning: test warning",
                "warning",
            )
        ]

    def test_mcp_logger_is_tagged_and_routed_at_debug_level(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify MCP SDK diagnostics use the MCP tag and debug log level."""
        ui = CeluneUI()
        captured: list[tuple[str, str, str]] = []

        def capture_log(
            msg: str,
            severity: str = "info",
            *,
            loglevel: str = "info",
        ) -> None:
            captured.append((msg, severity, loglevel))

        ui.safe_log = capture_log
        logger = logging.getLogger("mcp.server.streamable_http")
        previous_level = logger.level
        logger.setLevel(logging.INFO)
        request.addfinalizer(partial(logger.setLevel, previous_level))

        ui.install_runtime_log_redirects()
        request.addfinalizer(ui._remove_runtime_log_redirects)

        logger.info("Created new transport with session ID: test-session")

        assert captured == [
            (
                "[MCP] Created new transport with session ID: test-session",
                "info",
                "debug",
            )
        ]

    def test_mcp_session_disconnect_callback_is_logged_as_info(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Map a teardown callback to its terminated session without changing SDK logs."""
        ui = CeluneUI()
        captured: list[tuple[str, str, str]] = []

        def capture_log(
            msg: str,
            severity: str = "info",
            *,
            loglevel: str = "info",
        ) -> None:
            captured.append((msg, severity, loglevel))

        ui.safe_log = capture_log
        logger = logging.getLogger("mcp.server.streamable_http")
        previous_level = logger.level
        logger.setLevel(logging.INFO)
        request.addfinalizer(partial(logger.setLevel, previous_level))

        ui.install_runtime_log_redirects()
        request.addfinalizer(ui._remove_runtime_log_redirects)

        logger.info("Terminating session: test-session")
        asyncio_logger = logging.getLogger("asyncio")
        previous_asyncio_level = asyncio_logger.level
        asyncio_logger.setLevel(logging.ERROR)
        request.addfinalizer(partial(asyncio_logger.setLevel, previous_asyncio_level))
        callback_message = (
            "Exception in callback "
            "_ProactorBasePipeTransport._call_connection_lost()\n"
            "handle: <Handle _ProactorBasePipeTransport._call_connection_lost()>"
        )
        asyncio_logger.error(callback_message)
        asyncio_logger.error(callback_message)

        assert captured == [
            ("[MCP] Terminating session: test-session", "info", "debug"),
            ("[MCP] Session test-session was terminated", "info", "info"),
        ]

    def test_forced_mcp_disconnect_is_a_warning(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Show an uncorrelated Proactor disconnect as an MCP warning."""
        ui = CeluneUI()
        captured: list[tuple[str, str, str]] = []

        def capture_log(
            msg: str,
            severity: str = "info",
            *,
            loglevel: str = "info",
        ) -> None:
            captured.append((msg, severity, loglevel))

        ui.safe_log = capture_log

        logger = logging.getLogger("asyncio")
        previous_level = logger.level
        logger.setLevel(logging.ERROR)
        request.addfinalizer(partial(logger.setLevel, previous_level))

        ui.install_runtime_log_redirects()
        request.addfinalizer(ui._remove_runtime_log_redirects)

        logger.error(
            "Exception in callback "
            "_ProactorBasePipeTransport._call_connection_lost()\n"
            "handle: <Handle _ProactorBasePipeTransport._call_connection_lost()>"
        )
        logger.error("RuntimeError: unrelated callback failure")

        assert captured == [
            ("[MCP] Connection lost", "warning", "info"),
            (
                "Internal runtime error: RuntimeError: unrelated callback failure",
                "error",
                "info",
            ),
        ]

    def test_runtime_huggingface_logger_error_is_routed_into_ui_logs(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify Hugging Face logger errors are routed into the UI log widget."""
        ui = CeluneUI()
        captured: list[tuple[str, str]] = []
        ui.safe_log = lambda msg, severity="info", **kwargs: captured.append(
            (msg, severity)
        )

        logger = logging.getLogger("huggingface_hub")
        ui.install_runtime_log_redirects()
        request.addfinalizer(ui._remove_runtime_log_redirects)

        logger.error("download failed because the connection dropped")

        assert captured == [
            (
                (
                    "Internal runtime error: download failed because the "
                    "connection dropped"
                ),
                "error",
            )
        ]

    def test_runtime_global_log_redirect_captures_unlisted_external_logger(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify arbitrary external loggers are captured without per-backend wiring."""
        ui = CeluneUI()
        captured: list[tuple[str, str]] = []
        ui.safe_log = lambda msg, severity="info", **kwargs: captured.append(
            (msg, severity)
        )

        logger = logging.getLogger("some.third_party.backend")

        ui.install_runtime_log_redirects()
        request.addfinalizer(ui._remove_runtime_log_redirects)

        logger.warning("backend emitted a warning")

        assert captured == [
            ("Internal runtime warning: backend emitted a warning", "warning")
        ]

    def test_runtime_logger_suppresses_filtered_messages(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify runtime logger redirection honors the shared suppression list."""
        ui = CeluneUI()
        captured: list[tuple[str, str]] = []
        ui.safe_log = lambda msg, severity="info", **kwargs: captured.append(
            (msg, severity)
        )

        logger = logging.getLogger("some.third_party.backend")

        ui.install_runtime_log_redirects()
        request.addfinalizer(ui._remove_runtime_log_redirects)

        logger.warning("Loading weights from C:/models/checkpoint.safetensors")

        assert not captured

    def test_safe_status_marquees_long_text_for_narrow_status_label(self) -> None:
        """Verify long status text scrolls instead of clipping."""

        class FakeLabel:
            """Tiny fake status label with a constrained width."""

            def __init__(self, width: int) -> None:
                self.size = SimpleNamespace(width=width)
                self.styles = SimpleNamespace(color=None)
                self.rendered = ""

            def update(self, value: str) -> None:
                """Update the marquee label text.

                Args:
                    value: New rendered text captured from the UI update call.
                """
                self.rendered = value

        ui = CeluneUI()
        fake_status = FakeLabel(width=14)
        ui.status = cast(Label, fake_status)
        ui.resources = cast(Label, None)

        ui.safe_status("Playing C:/Users/user/Music/really_long_filename_demo.wav")
        first = fake_status.rendered
        ui.advance_status_marquee()
        second = fake_status.rendered

        assert first != second
        assert first.startswith("  ")
        assert second.startswith("  ")

    def test_safe_status_keeps_short_text_static(self) -> None:
        """Verify short status text does not marquee."""

        class FakeLabel:
            """Tiny fake status label with a constrained width."""

            def __init__(self, width: int) -> None:
                self.size = SimpleNamespace(width=width)
                self.styles = SimpleNamespace(color=None)
                self.rendered = ""

            def update(self, value: str) -> None:
                """Update the marquee label text.

                Args:
                    value: New rendered text captured from the UI update call.
                """
                self.rendered = value

        ui = CeluneUI()
        fake_status = FakeLabel(width=40)
        ui.status = cast(Label, fake_status)
        ui.resources = cast(Label, None)

        ui.safe_status("Playing")
        first = fake_status.rendered
        ui.advance_status_marquee()

        assert first == fake_status.rendered

    def test_speech_caption_reveals_words_with_audio_progress(self) -> None:
        """Verify speech captions reveal words and restore the progress bar."""

        class FakeCaption:
            """Small caption widget test double."""

            is_attached = False

            def __init__(self) -> None:
                self.display = False
                self.styles = SimpleNamespace(opacity=1.0)
                self.rendered: str = ""

            def update(self, value: str) -> None:
                """Capture the visible caption words."""
                self.rendered = value

        class FakeProgressBar:
            """Small progress bar test double."""

            is_attached = False

            def __init__(self, parent: Optional[object] = None) -> None:
                self.display = True
                self.styles = SimpleNamespace(opacity=1.0)
                self.parent = parent

            def update(self, **_kwargs: object) -> None:
                """Accept progress updates without rendering a real Textual widget."""

        ui = CeluneUI()
        caption = FakeCaption()
        progress_row = SimpleNamespace(display=True)
        ui.caption = cast(Label, caption)
        ui.progress_label = ProgressLabel()
        ui.progress_bar = cast(ProgressBar, FakeProgressBar(progress_row))

        ui.tts_caption("No word timings")
        ui.safe_caption_progress(1, 3)
        assert not caption.display
        assert caption.rendered == ""

        ui.tts_caption("One two three")
        assert not progress_row.display
        assert caption.display
        assert not ui.progress_label.display
        ui.safe_caption_progress(1, 3, 1)
        assert cast(str, caption.rendered) == "One"
        ui.safe_caption_progress(2, 3, 2)
        assert cast(str, caption.rendered) == "One two"
        ui.safe_caption_progress(1, 3, 1)
        assert cast(str, caption.rendered) == "One two"
        assert ui._caption_progress == 2 / 3
        ui.safe_caption_progress(3, 3, 3)
        assert cast(str, caption.rendered) == "One two three"
        assert ui._caption_active
        ui.safe_caption_progress(3, 3)
        assert not ui._caption_active

        ui.tts_idle()
        assert not ui._caption_active
        assert not caption.display
        assert progress_row.display
        assert not ui.progress_label.display
        assert cast(FakeProgressBar, ui.progress_bar).display

        with mock.patch.object(ui, "_animate_opacity") as animate_opacity:
            ui.tts_idle()
        animate_opacity.assert_not_called()
        assert cast(FakeProgressBar, ui.progress_bar).styles.opacity == 1.0

        ui.tts_caption("Overlap")
        caption.is_attached = True
        cast(FakeProgressBar, ui.progress_bar).is_attached = True
        transition_callbacks: list[Optional[Callable[[], None]]] = []

        def capture_transition(
            _widget: Widget,
            _opacity: float,
            on_complete: Optional[Callable[[], None]] = None,
            **_kwargs: object,
        ) -> None:
            transition_callbacks.append(on_complete)

        with mock.patch.object(ui, "_animate_opacity", side_effect=capture_transition):
            ui.safe_caption_progress(1, 1)
            ui.safe_progress(1, 1)

        assert ui._caption_transitioning
        assert caption.display
        assert not progress_row.display
        assert transition_callbacks[0] is not None
        with mock.patch.object(ui, "set_timer", return_value=mock.Mock()):
            transition_callbacks[0]()
        assert not ui._caption_transitioning
        assert not caption.display
        assert progress_row.display
        ui._reset_playback_widgets()

        caption.is_attached = False
        cast(FakeProgressBar, ui.progress_bar).is_attached = False
        ui.tts_caption("Fade")
        caption.is_attached = True
        cast(FakeProgressBar, ui.progress_bar).is_attached = True
        transition_callbacks = []
        with mock.patch.object(ui, "_animate_opacity", side_effect=capture_transition):
            ui._hide_caption_widgets()
            ui.tts_idle()

        assert caption.display
        assert not progress_row.display
        assert transition_callbacks[0] is not None
        with mock.patch.object(ui, "set_timer", return_value=mock.Mock()):
            transition_callbacks[0]()
        assert not caption.display
        assert progress_row.display
        ui._reset_playback_widgets()

        with mock.patch.object(ui, "set_timer", return_value=mock.Mock()):
            ui.tts_caption("Wake me")
        ui.safe_progress(1, 1)
        assert not progress_row.display
        ui._reset_playback_widgets()
        assert not ui._caption_active
        assert not caption.display
        assert progress_row.display
        assert cast(FakeProgressBar, ui.progress_bar).display
        assert cast(FakeProgressBar, ui.progress_bar).styles.opacity == 1.0

        attached_progress = FakeProgressBar()
        attached_progress.is_attached = True

        def complete_timer(_delay: float, callback: Callable[[], None]) -> mock.Mock:
            """Complete the animation frame and return a stoppable timer double."""
            callback()
            return mock.Mock()

        with mock.patch.object(ui, "set_timer", side_effect=complete_timer):
            ui._animate_opacity(cast(ProgressBar, attached_progress), 0.0)
        assert attached_progress.styles.opacity == 0.0

        with mock.patch.object(ui, "call_from_thread") as call_from_thread:
            worker = threading.Thread(target=ui._hide_caption_widgets)
            worker.start()
            worker.join()
        call_from_thread.assert_called_once_with(ui._hide_caption_widgets)

    def test_chunk_caption_progress_does_not_regress_on_stale_updates(self) -> None:
        """Verify chunk progress reveals stable word counts and ignores stale counts."""
        ui = CeluneUI()

        class FakeCaption:
            """Small caption widget test double."""

            def __init__(self) -> None:
                self.display = False
                self.styles = SimpleNamespace(opacity=1.0, height=0)
                self.rendered = ""

            def update(self, value: str) -> None:
                """Capture visible caption words."""
                self.rendered = value

        ui.caption = cast(Label, FakeCaption())
        ui.tts_caption("One two three four")

        ui.safe_caption_progress(50.0, 400.0, 2)
        assert cast(FakeCaption, ui.caption).rendered == "One two"

        ui.safe_caption_progress(250.0, 600.0, 1)
        assert cast(FakeCaption, ui.caption).rendered == "One two"

    def test_singing_caption_updates_full_section_text_without_word_progress(
        self,
    ) -> None:
        """Fade a completed singing caption before restoring the progress bar."""
        ui = CeluneUI()
        ui.celune = cast(
            Celune,
            SimpleNamespace(backend=SimpleNamespace(singing=True)),
        )

        class FakeCaption:
            """Capture the caption text shown by the TUI."""

            is_attached = False

            def __init__(self) -> None:
                self.display = False
                self.styles = SimpleNamespace(opacity=1.0, height=0)
                self.rendered: str = ""

            def update(self, value: str) -> None:
                """Store the current caption text."""
                self.rendered = value

        class FakeProgressBar:
            """Capture progress bar display state during caption transitions."""

            is_attached = False

            def __init__(self, parent: object) -> None:
                self.display = True
                self.styles = SimpleNamespace(opacity=1.0)
                self.parent = parent

        caption = FakeCaption()
        progress_row = SimpleNamespace(display=True)
        ui.caption = cast(Label, caption)
        ui.progress_bar = cast(ProgressBar, FakeProgressBar(progress_row))

        ui.tts_caption("First section.")
        assert caption.rendered == "First section."
        assert ui._caption_active

        ui.tts_caption("Second section.")
        assert cast(str, caption.rendered) == "Second section."
        ui.safe_caption_progress(1, 1)
        assert cast(str, caption.rendered) == "Second section."
        assert ui._caption_active

        caption.is_attached = True
        cast(FakeProgressBar, ui.progress_bar).is_attached = True
        transition_callbacks: list[Optional[Callable[[], None]]] = []

        def capture_transition(
            _widget: Widget,
            _opacity: float,
            on_complete: Optional[Callable[[], None]] = None,
            **_kwargs: object,
        ) -> None:
            transition_callbacks.append(on_complete)

        with mock.patch.object(ui, "_animate_opacity", side_effect=capture_transition):
            ui.tts_caption(None)

        assert ui._caption_transitioning
        assert caption.display
        assert not progress_row.display
        assert transition_callbacks[0] is not None
        with mock.patch.object(ui, "_animate_opacity", side_effect=capture_transition):
            transition_callbacks[0]()

        assert not ui._caption_transitioning
        assert not ui._caption_active
        assert not caption.display
        assert progress_row.display
        assert len(transition_callbacks) == 2

    def test_status_ticker_recovers_active_playback_status(self) -> None:
        """Verify the TUI ticker displays the active playback-source status."""

        class FakeLabel:
            """Tiny fake status label for the playback ticker."""

            def __init__(self) -> None:
                self.size = SimpleNamespace(width=40)
                self.styles = SimpleNamespace(color=None)
                self.rendered = ""

            def update(self, value: str) -> None:
                """Capture the rendered status."""
                self.rendered = value

        ui = CeluneUI()
        ui.celune = cast(
            Celune,
            SimpleNamespace(playback_source_statuses={1: "Playing fixture.wav"}),
        )
        ui.status = cast(Label, FakeLabel())

        ui.advance_status_marquee()

        assert ui._status_text == "Playing fixture.wav"
        assert "Playing fixture.wav" in cast(FakeLabel, ui.status).rendered

    def test_safe_status_repaints_terminal_accent_for_error(self) -> None:
        """Verify error status repaints the terminal shell accent to the error color."""

        class FakeLabel:
            """Simple label test double with mutable styles."""

            def __init__(self) -> None:
                self.size = SimpleNamespace(width=40)
                self.styles = SimpleNamespace(color=None, border=None, border_top=None)
                self.rendered = ""

            def update(self, value: str) -> None:
                """Capture the rendered label value.

                Args:
                    value: The latest label content.
                """
                self.rendered = value

        class FakeWidget:
            """Simple widget test double with mutable styles."""

            def __init__(self) -> None:
                self.styles = SimpleNamespace(
                    color=None,
                    border=None,
                    border_top=None,
                    background=None,
                    scrollbar_color=None,
                    scrollbar_color_hover=None,
                    scrollbar_color_active=None,
                    scrollbar_background=None,
                    scrollbar_background_hover=None,
                    scrollbar_background_active=None,
                )
                self.rendered = ""

            def update(self, value: str = "") -> None:
                """Capture the rendered label value.

                Args:
                    value: The latest label content.
                """
                self.rendered = value

        ui = CeluneUI()
        ui.celune = cast(
            Celune,
            SimpleNamespace(config={}, backend=FakeBackend, is_in_tutorial=False),
        )
        ui.logs = cast(RichLog, FakeWidget())
        ui.input_box = cast(TextArea, FakeWidget())
        ui.style_button = cast(Button, FakeWidget())
        ui.resources = cast(Label, FakeWidget())
        ui.header = cast(Label, FakeWidget())
        ui.progress_bar = cast(Button, FakeWidget())
        ui.header_lines = (cast(Label, FakeWidget()), cast(Label, FakeWidget()))
        ui.status = cast(Label, FakeLabel())

        ui._fatal_error_active = True
        ui.safe_status("Could not start", "error")

        expected = severity_color(ui.active_theme_name, "error")
        assert ui.theme == "celune_error"
        assert ui.logs.styles.color is None
        assert ui.logs.styles.border is None
        assert ui.logs.styles.background is None
        assert ui.logs.styles.scrollbar_color is None
        assert ui.input_box.styles.border is None
        assert ui.input_box.styles.background is None
        assert ui.input_box.styles.scrollbar_color is None
        assert ui.style_button.styles.border is None
        assert ui.style_button.styles.background is None
        assert ui.resources.styles.color is None
        assert ui.header.styles.color is None
        assert ui.header_lines[0].styles.border_top is None
        assert ui.progress_bar.styles.color is None
        assert ui.progress_bar.styles.background is None
        assert ui.status.styles.color == expected
        error_theme = ui.get_theme("celune_error")
        assert error_theme is not None
        assert error_theme.primary == colors.ERROR_DARK_ACCENT
        assert error_theme.accent == expected
        assert error_theme.foreground == colors.ensure_contrast(
            colors.ERROR_HIGHLIGHT,
            colors.ERROR_BACKGROUND,
            7.0,
        )
        assert error_theme.background == colors.ERROR_BACKGROUND

    def test_nonfatal_error_status_keeps_normal_theme(self) -> None:
        """Verify ordinary error statuses do not switch into the fatal error theme."""
        ui = CeluneUI()
        ui.status = Label()

        ui.safe_status("Minor issue", "error")

        assert ui.theme == "celune"
        assert not ui._fatal_error_active

    def test_degraded_status_uses_yellow_theme_until_backend_returns(self) -> None:
        """Show a yellow recovery state, then restore the selected theme."""
        ui = CeluneUI()
        ui._is_ui_test_mode = mock.Mock(return_value=True)
        ui._ensure_themes_registered()
        dark_degraded_theme = ui.get_theme("celune_degraded")
        light_degraded_theme = ui.get_theme("celune_light_degraded")
        assert dark_degraded_theme is not None
        assert light_degraded_theme is not None
        assert dark_degraded_theme.background == "#2b2914"
        assert dark_degraded_theme.surface == "#2b2914"
        assert light_degraded_theme.background == "#fff9d6"
        assert light_degraded_theme.surface == "#fff9d6"
        ui.status = Label()
        ui.active_theme_name = "celune_light"
        ui.theme = "celune_light"
        ui.celune = cast(
            Celune,
            SimpleNamespace(
                test_finished=False,
                cur_state="degraded",
                operation_state=OperationState.DEGRADED,
            ),
        )
        ui.refresh_css = mock.Mock()

        ui.safe_status("Idle")

        assert ui._status_text == "No backends loaded"
        assert ui.status_severity == "warning"
        assert ui.theme == "celune_light_degraded"

        ui.celune.operation_state = OperationState.NORMAL
        ui.celune.cur_state = "idle"
        ui.safe_status("Idle")

        assert ui._status_text == "Idle"
        assert ui.theme == "celune_light"

    def test_wrapped_fatal_glow_activates_error_theme(self) -> None:
        """Verify the fatal theme only activates through wrapped ``glow.fatal()``."""
        ui = CeluneUI()
        ui.status = Label()
        ui.celune = cast(
            Celune,
            SimpleNamespace(glow=SimpleNamespace(fatal=mock.Mock())),
        )

        ui.wrap_runtime_fatal_glow()
        assert ui.celune.glow is not None
        ui.celune.glow.fatal()

        assert ui._fatal_error_active
        assert ui.theme == "celune_error"

    def test_fatal_theme_stays_pinned_after_later_nonfatal_status_updates(self) -> None:
        """Verify later routine events cannot clear the fatal UI theme once activated."""
        ui = CeluneUI()
        ui.status = Label()
        ui.celune = cast(
            Celune,
            SimpleNamespace(glow=SimpleNamespace(fatal=mock.Mock())),
        )

        ui.wrap_runtime_fatal_glow()
        assert ui.celune.glow is not None
        ui.celune.glow.fatal()
        ui.safe_status("Idle")
        ui.safe_status("Speaking")

        assert ui._fatal_error_active
        assert ui.theme == "celune_error"

    def test_fatal_status_text_ignores_later_idle_updates(self) -> None:
        """Verify fatal UI status text is not overwritten by later normal lifecycle events."""
        ui = CeluneUI()
        ui.status = Label()
        ui.safe_status("Celune could not warm up", "error")
        ui._fatal_error_active = True

        ui.safe_status("Idle")
        ui.safe_status("Speaking")

        assert ui._status_text == "Celune could not warm up"
        assert ui.status_severity == "error"

    def test_runtime_error_themes_cover_dark_and_light_modes(self) -> None:
        """Verify both dedicated runtime error themes are registered correctly."""
        ui = CeluneUI()

        ui.register_runtime_error_themes()

        dark_error = ui.get_theme("celune_error")
        light_error = ui.get_theme("celune_light_error")
        assert dark_error is not None
        assert light_error is not None
        assert dark_error.background == colors.ERROR_BACKGROUND
        assert light_error.background == colors.ERROR_LIGHT_BACKGROUND
        assert dark_error.accent == colors.THEME.error
        assert light_error.accent == colors.THEME_LIGHT.error
        assert dark_error.primary == colors.ERROR_DARK_ACCENT
        assert light_error.primary == colors.ERROR_DARK_ACCENT
        assert dark_error.foreground == colors.ensure_contrast(
            colors.ERROR_HIGHLIGHT,
            colors.ERROR_BACKGROUND,
            7.0,
        )
        assert light_error.foreground == colors.ensure_contrast(
            colors.ERROR_HIGHLIGHT,
            colors.ERROR_LIGHT_BACKGROUND,
            7.0,
        )

    def test_resize_repaints_status_after_width_change(self) -> None:
        """Verify widening the status label re-renders the current text immediately."""

        class FakeLabel:
            """Tiny fake status label with a mutable width."""

            def __init__(self, width: int) -> None:
                self.size = SimpleNamespace(width=width)
                self.styles = SimpleNamespace(color=None)
                self.rendered = ""

            def update(self, value: str) -> None:
                """Update the marquee label text.

                Args:
                    value: New rendered text captured from the UI update call.
                """
                self.rendered = value

        ui = CeluneUI()
        fake_status = FakeLabel(width=14)
        ui.status = cast(Label, fake_status)
        ui.resources = cast(Label, None)

        message = "Playing C:/Users/user/Music/really_long_filename_demo.wav"
        ui.safe_status(message)
        narrow = fake_status.rendered

        fake_status.size = SimpleNamespace(width=96)
        ui.on_resize(cast(events.Resize, SimpleNamespace()))

        assert narrow != fake_status.rendered
        assert fake_status.rendered == f"  {message}"

    def test_tutorial_typing_runs_as_a_native_async_worker(self) -> None:
        """Verify tutorial typing updates the UI loop without a worker thread."""

        async def run_typing() -> None:
            ui = CeluneUI()
            with mock.patch.object(CeluneUI, "on_text_area_changed"):
                async with ui.run_test(size=(80, 24)) as pilot:
                    ui.celune = cast(
                        Celune,
                        SimpleNamespace(sleeping=False),
                    )
                    ui.cur_state = "ready"
                    submitted = mock.Mock()
                    ui._submit_text = submitted
                    with (
                        mock.patch("celune.utils.typing_delay", return_value=0.0),
                        mock.patch.object(
                            ui,
                            "call_from_thread",
                            side_effect=AssertionError(
                                "native async typing must stay on the UI loop"
                            ),
                        ),
                    ):
                        ui.type_and_send("Hi", process_commands=True)
                        await pilot.pause()

                    assert ui.input_box.text == "Hi"
                    submitted.assert_called_once_with("Hi", True)

        asyncio.run(run_typing())
