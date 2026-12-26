# SPDX-License-Identifier: Apache-2.0
"""Tests for engine-owned wake activation and persistent ASR sessions."""

from __future__ import annotations

import ctypes
import os
import threading
from types import SimpleNamespace
from typing import Union, Optional, cast
from pathlib import Path
from unittest import mock
from collections.abc import Callable, Sequence

import numpy as np
import pytest
import sounddevice as sd

from celune.vc import LiveVoiceActivityDetector
from celune.celune import Celune
from celune.typing.locks import (
    ComponentLockName,
    ComponentLockOwner,
    ComponentLockRequirement,
)

# noinspection PyProtectedMember
from celune.audio.session import (
    WakeSpotter,
    VoiceSession,
    VoiceSessionState,
    _initialize_audio_com_apartment,
    _whisper_name_hint,
)
from celune.audio.reference import PlaybackReferenceTap
from celune.core.concurrency import ComponentLockManager


class FakeInputStream:
    """Capture the sounddevice callback without opening a device."""

    def __init__(self, **kwargs: object) -> None:
        callback = kwargs.get("callback")
        self.callback = cast(Callable[..., None], callback)
        self.stopped = False
        self.closed = False
        self.stop_threads: list[str] = []
        self.close_threads: list[str] = []

    def start(self) -> None:
        """Leave callback delivery under test control."""

    def stop(self) -> None:
        """Record stream shutdown."""
        self.stopped = True
        self.stop_threads.append(threading.current_thread().name)

    def close(self) -> None:
        """Record stream cleanup."""
        self.closed = True
        self.close_threads.append(threading.current_thread().name)


class FakeSpotter:
    """Detect the wake phrase once and record cleanup."""

    def __init__(self, phrase: str = "Cel") -> None:
        self.phrase = phrase
        self.detected = False
        self.calls = 0
        self.closed = False
        self.reset_count = 0

    def process(self, _audio: np.ndarray, _sample_rate: int) -> Optional[str]:
        """Return the configured phrase after one buffered frame."""
        self.calls += 1
        if self.detected or self.calls < 2:
            return None
        self.detected = True
        return self.phrase

    def reset(self) -> None:
        """Record decoder reset."""
        self.reset_count += 1

    def close(self) -> None:
        """Record decoder cleanup."""
        self.closed = True


class FakeVad:
    """Return scripted VAD results and record cleanup."""

    def __init__(self) -> None:
        self.results = iter((True, False))
        self.closed = False

    def has_voice(self, _audio: np.ndarray, _sample_rate: int) -> bool:
        """Return the next scripted voice-activity result."""
        return next(self.results, False)

    def reset(self) -> None:
        """Reset is intentionally a no-op in this test double."""

    def close(self) -> None:
        """Record detector cleanup."""
        self.closed = True


def _engine() -> SimpleNamespace:
    """Build the smallest engine surface used by VoiceSession."""
    playback_done = threading.Event()
    playback_done.set()
    return SimpleNamespace(
        config={"persona": {"talkback": True, "speech_end_delay_seconds": 0}},
        input_mode="text_to_speech",
        persona_ready=True,
        sleeping=False,
        exit_requested=False,
        playback_done=playback_done,
        component_locks=ComponentLockManager(),
        _last_component_busy=None,
        log=mock.Mock(),
        think=mock.Mock(return_value=True),
    )


@pytest.mark.parametrize(
    "metadata",
    (
        {"version": 5, "spec_version": "5.1"},
        {"version": 5, "spec_version": "5.1", "preferred_alias": None},
        {"version": 5, "spec_version": "5.1", "preferred_alias": ""},
        {"version": 5, "spec_version": "5.1", "preferred_alias": "   "},
        {"version": 4, "spec_version": "5.1", "preferred_alias": "Mimi"},
    ),
)
def test_whisper_name_hint_falls_back_to_full_identity_name(
    metadata: dict[str, Union[int, str, None]],
) -> None:
    """Use the full character name when no non-empty alias is available."""
    engine = _engine()
    engine.current_character_persona = SimpleNamespace(
        identity=SimpleNamespace(name="Mira")
    )
    loader = SimpleNamespace(bundle=SimpleNamespace(metadata=metadata))

    with mock.patch("celune.persona.impl.default_loader", return_value=loader):
        assert _whisper_name_hint(cast(Celune, engine), "Custom") == "Mira"


def test_wake_session_routes_final_transcript_and_reuses_active_asr(
    tmp_path: Path,
) -> None:
    """Use the CECHAR alias for ASR while preserving the full-name wake word."""
    engine = _engine()
    engine.current_character_persona = SimpleNamespace(
        identity=SimpleNamespace(name="Mira")
    )
    engine.current_character = "Different metadata fallback"
    stream_ready = threading.Event()
    armed = threading.Event()
    complete = threading.Event()
    off = threading.Event()
    completion_stopped: list[bool] = []
    states: list[str] = []
    stream_box: list[FakeInputStream] = []
    spotter = FakeSpotter("Mira")
    vad = FakeVad()
    transcriber = mock.Mock()
    loaded_model = object()
    transcriber.loaded_model = loaded_model
    transcriber.transcribe.return_value = "a test command"

    def stream_factory(**kwargs: object) -> FakeInputStream:
        transcriber.preload.assert_called_once_with()
        assert engine.component_locks.owner_for(ComponentLockName.ASR) is not None
        assert (
            engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is not None
        )
        inp_stream = FakeInputStream(**kwargs)
        stream_box.append(inp_stream)
        stream_ready.set()
        return inp_stream

    def make_spotter(model_dir: Path, phrases: Sequence[str]) -> FakeSpotter:
        assert model_dir == tmp_path
        assert phrases == ("Mira", "hey Mira", "alright Mira")
        return spotter

    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter], make_spotter
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, vad),
    )
    partials: list[str] = []

    def on_complete(text: str, error: Optional[Exception]) -> None:
        if text == "a test command" and error is None:
            completion_stopped.append(session.stop())
            complete.set()

    def on_state(state: str) -> None:
        states.append(state)
        if state == "armed":
            armed.set()
        elif state == "off":
            off.set()

    with (
        mock.patch(
            "celune.persona.impl.default_loader",
            return_value=SimpleNamespace(
                bundle=SimpleNamespace(
                    metadata={
                        "version": 5,
                        "spec_version": "5.1",
                        "aliases": ["Mimi"],
                        "preferred_alias": "Mimi",
                    }
                )
            ),
        ),
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch("celune.audio.session.vc_vad_hangover_frames", return_value=1),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ) as transcriber_factory,
    ):
        assert session.start(
            on_partial=partials.append,
            on_complete=on_complete,
            on_state=on_state,
        )
        assert session.wake_word == "Mira"
        assert stream_ready.wait(2.0)
        assert armed.wait(2.0)
        stream = stream_box[0]
        assert session.state == VoiceSessionState.ARMED
        assert session.loaded_model is loaded_model
        assert engine.component_locks.owner_for(ComponentLockName.ASR) is not None
        stream.callback(
            np.ones((1600, 1), dtype=np.float32),
            1600,
            None,
            None,
        )
        stream.callback(
            np.ones((1600, 1), dtype=np.float32),
            1600,
            None,
            None,
        )
        stream.callback(
            np.zeros((1600, 1), dtype=np.float32),
            1600,
            None,
            None,
        )
        assert complete.wait(2.0)
        assert off.wait(2.0)
        assert engine.think.call_args.args == ("a test command",)
        assert completion_stopped == [True]
        assert session.state == VoiceSessionState.OFF

    transcriber_factory.assert_called_once_with(
        "openai/whisper-large-v3-turbo",
        language=None,
    )
    transcriber.preload.assert_called_once_with()
    transcriber.transcribe.assert_called_once_with(
        mock.ANY,
        16000,
        initial_prompt="The name is Mimi.",
    )
    assert transcriber.transcribe.call_args.args[0].shape == (4800, 1)
    transcriber.unload.assert_called_once_with()
    assert spotter.closed
    assert vad.closed
    assert stream.stopped and stream.closed
    assert stream.stop_threads == ["celune-voice-session"]
    assert stream.close_threads == ["celune-voice-session"]
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None
    assert engine.component_locks.owner_for(ComponentLockName.ASR) is None
    assert session.loaded_model is None
    assert "armed" in states and "active" in states and "off" in states


def test_manual_stop_leaves_stream_teardown_to_session_worker(
    tmp_path: Path,
) -> None:
    """Close the PortAudio stream exactly once from its owner thread."""
    engine = _engine()
    stream_ready = threading.Event()
    armed = threading.Event()
    off = threading.Event()
    stream_box: list[FakeInputStream] = []
    spotter = FakeSpotter()
    vad = FakeVad()
    transcriber = mock.Mock()

    def stream_factory(**kwargs: object) -> FakeInputStream:
        transcriber.preload.assert_called_once_with()
        inp_stream = FakeInputStream(**kwargs)
        stream_box.append(inp_stream)
        stream_ready.set()
        return inp_stream

    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: spotter,
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, vad),
    )

    def on_state(state: str) -> None:
        if state == "armed":
            armed.set()
        elif state == "off":
            off.set()

    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ),
    ):
        assert session.start(on_state=on_state)
        assert stream_ready.wait(2.0)
        assert armed.wait(2.0)
        assert engine.component_locks.owner_for(ComponentLockName.ASR) is not None
        assert session.stop()
        assert off.wait(2.0)

    stream = stream_box[0]
    assert stream.stop_threads == ["celune-voice-session"]
    assert stream.close_threads == ["celune-voice-session"]
    transcriber.preload.assert_called_once_with()
    transcriber.unload.assert_called_once_with()
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None
    assert engine.component_locks.owner_for(ComponentLockName.ASR) is None


@pytest.mark.parametrize("with_utterance", (False, True))
def test_voice_session_retains_whisper_until_explicit_stop(
    tmp_path: Path,
    with_utterance: bool,
) -> None:
    """Keep preloaded ASR and both component leases through idle transitions."""
    engine = _engine()
    stream_ready = threading.Event()
    armed = threading.Event()
    active = threading.Event()
    complete = threading.Event()
    rearmed = threading.Event()
    off = threading.Event()
    stream_box: list[FakeInputStream] = []
    spotter = FakeSpotter()
    vad = FakeVad()
    if not with_utterance:
        vad.results = iter((False, False, False))
    transcriber = mock.Mock()
    loaded_model = object()
    transcriber.loaded_model = loaded_model
    transcriber.transcribe.return_value = "a retained session query"

    def stream_factory(**kwargs: object) -> FakeInputStream:
        transcriber.preload.assert_called_once_with()
        inp_stream = FakeInputStream(**kwargs)
        stream_box.append(inp_stream)
        stream_ready.set()
        return inp_stream

    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: spotter,
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, vad),
    )

    def on_complete(text: str, error: Optional[Exception]) -> None:
        if text == "a retained session query" and error is None:
            complete.set()

    def on_state(state: str) -> None:
        if state == "armed":
            if active.is_set():
                rearmed.set()
            else:
                armed.set()
        elif state == "active":
            active.set()
        elif state == "off":
            off.set()

    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch("celune.audio.session.vc_vad_hangover_frames", return_value=1),
        mock.patch(
            "celune.audio.session.PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS",
            0.05,
        ),
        mock.patch("celune.audio.session.VOICE_ACTIVE_IDLE_TIMEOUT_SECONDS", 0.05),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ) as transcriber_factory,
    ):
        assert session.start(on_complete=on_complete, on_state=on_state)
        assert stream_ready.wait(2.0)
        assert armed.wait(2.0)
        assert session.loaded_model is loaded_model
        assert engine.component_locks.owner_for(ComponentLockName.ASR) is not None
        assert (
            engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is not None
        )
        stream = stream_box[0]
        audio_blocks = (
            (np.ones((1600, 1), dtype=np.float32),) * 2
            + (np.zeros((1600, 1), dtype=np.float32),)
            if with_utterance
            else (np.zeros((1600, 1), dtype=np.float32),) * 2
        )
        for block in audio_blocks:
            stream.callback(block, len(block), None, None)
        assert active.wait(2.0)
        if with_utterance:
            assert complete.wait(2.0)
        assert rearmed.wait(2.0)
        assert session.state == VoiceSessionState.ARMED
        assert transcriber.unload.call_count == 0
        assert session.loaded_model is loaded_model
        assert engine.component_locks.owner_for(ComponentLockName.ASR) is not None
        assert (
            engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is not None
        )
        assert session.stop()
        assert off.wait(2.0)

    transcriber_factory.assert_called_once_with(
        "openai/whisper-large-v3-turbo",
        language=None,
    )
    transcriber.preload.assert_called_once_with()
    transcriber.unload.assert_called_once_with()
    assert session.loaded_model is None
    assert engine.component_locks.owner_for(ComponentLockName.ASR) is None
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None


@pytest.mark.parametrize(
    ("aec_available", "expected_interrupts"),
    ((True, 1), (False, 0)),
)
def test_wake_phrase_during_playback_interrupts_only_with_aec(
    tmp_path: Path,
    aec_available: bool,
    expected_interrupts: int,
) -> None:
    """Interrupt playback only with AEC, then retain the wake-activated query."""
    engine = _engine()
    engine.playback_done.clear()
    engine.cur_state = "thinking"
    if aec_available:
        engine.playback_reference_tap = PlaybackReferenceTap()
    stream_ready = threading.Event()
    armed = threading.Event()
    complete = threading.Event()
    off = threading.Event()
    stream_box: list[FakeInputStream] = []
    interrupt_calls: list[object] = []
    spotter = FakeSpotter()
    vad = FakeVad()
    transcriber = mock.Mock()
    transcriber.transcribe.return_value = "a new request"

    class FakeAligner:
        """Provide uninterrupted reference blocks without real DSP alignment."""

        output_latency_seconds = 0.02

        def __init__(self, _reference_queue: object) -> None:
            """Accept the subscribed reference queue."""

        @staticmethod
        def align(
            _captured_at: float,
            frames: int,
            _sample_rate: int,
            channels: int,
        ) -> tuple[np.ndarray, bool]:
            """Return a synchronized zero reference for the fake processor."""
            return np.zeros((frames, channels), dtype=np.float32), False

    class FakeProcessor:
        """Pass microphone blocks through while recording reset/configuration."""

        def set_stream_delay_ms(self, _delay_ms: int) -> None:
            """Accept the provider delay hint."""

        @staticmethod
        def process(near: np.ndarray, _far: np.ndarray) -> np.ndarray:
            """Return the microphone block as the AEC-clean test signal."""
            return near

        def reset(self) -> None:
            """No provider state needs resetting in this test."""

    def stream_factory(**kwargs: object) -> FakeInputStream:
        inp_stream = FakeInputStream(**kwargs)
        stream_box.append(inp_stream)
        stream_ready.set()
        return inp_stream

    def interrupt(engine_arg: object) -> bool:
        interrupt_calls.append(engine_arg)
        engine.playback_done.set()
        return True

    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: spotter,
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, vad),
    )

    def on_complete(text: str, error: Optional[Exception]) -> None:
        if text == "a new request" and error is None:
            session.stop()
            complete.set()

    def on_state(state: str) -> None:
        if state == "armed":
            armed.set()
        elif state == "off":
            off.set()

    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch("celune.audio.session.vc_vad_hangover_frames", return_value=1),
        mock.patch("celune.audio.session.PlaybackReferenceAligner", FakeAligner),
        mock.patch(
            "celune.audio.session.DuplexAudioProcessor",
            return_value=FakeProcessor(),
        ),
        mock.patch(
            "celune.core.listening.interrupt_voice_turn",
            side_effect=interrupt,
        ),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ),
    ):
        assert session.start(on_complete=on_complete, on_state=on_state)
        assert stream_ready.wait(2.0)
        assert armed.wait(2.0)
        stream = stream_box[0]
        for _ in range(2 if not aec_available else 3):
            stream.callback(
                np.ones((1600, 1), dtype=np.float32),
                1600,
                None,
                None,
            )
        if not aec_available:
            engine.playback_done.set()
            for _ in range(3):
                stream.callback(
                    np.ones((1600, 1), dtype=np.float32),
                    1600,
                    None,
                    None,
                )
        assert complete.wait(2.0)
        assert off.wait(2.0)

    assert len(interrupt_calls) == expected_interrupts
    assert engine.think.call_args.args == ("a new request",)
    assert transcriber.transcribe.call_count == 1


def test_sustained_speech_during_playback_interrupts_active_persona_turn(
    tmp_path: Path,
) -> None:
    """Debounced AEC-clean speech stops only the active response and is retained."""
    engine = _engine()
    engine.cur_state = "idle"
    engine.playback_reference_tap = PlaybackReferenceTap()
    engine.speech_sequencer = SimpleNamespace(active_sequence=7)
    stream_ready = threading.Event()
    armed = threading.Event()
    first_complete = threading.Event()
    barge_ready = threading.Event()
    second_complete = threading.Event()
    off = threading.Event()
    stream_box: list[FakeInputStream] = []
    interrupt_calls: list[object] = []
    spotter = FakeSpotter()
    vad = FakeVad()
    vad.results = iter((True, False, True, True, False))
    transcriber = mock.Mock()
    transcriber.transcribe.side_effect = (
        "first request",
        "interrupted request",
    )

    class FakeAligner:
        """Provide uninterrupted reference blocks without real DSP alignment."""

        output_latency_seconds = 0.02

        def __init__(self, _reference_queue: object) -> None:
            """Accept the subscribed reference queue."""

        @staticmethod
        def align(
            _captured_at: float,
            frames: int,
            _sample_rate: int,
            channels: int,
        ) -> tuple[np.ndarray, bool]:
            """Return a synchronized zero reference for the fake processor."""
            return np.zeros((frames, channels), dtype=np.float32), False

    class FakeProcessor:
        """Pass microphone blocks through as AEC-clean test audio."""

        def set_stream_delay_ms(self, _delay_ms: int) -> None:
            """Accept the provider delay hint."""

        @staticmethod
        def process(near: np.ndarray, _far: np.ndarray) -> np.ndarray:
            """Return the simulated clean microphone signal."""
            return near

        def reset(self) -> None:
            """No provider state needs resetting in this test."""

    def stream_factory(**kwargs: object) -> FakeInputStream:
        inp_stream = FakeInputStream(**kwargs)
        stream_box.append(inp_stream)
        stream_ready.set()
        return inp_stream

    def interrupt(engine_arg: object) -> bool:
        interrupt_calls.append(engine_arg)
        engine.playback_done.set()
        engine.cur_state = "idle"
        engine.speech_sequencer.active_sequence = None
        barge_ready.set()
        return True

    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: spotter,
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, vad),
    )

    def on_complete(text: str, error: Optional[Exception]) -> None:
        if error is not None:
            return
        if text == "first request":
            engine.cur_state = "speaking"
            engine.playback_done.clear()
            first_complete.set()
        elif text == "interrupted request":
            session.stop()
            second_complete.set()

    def on_state(state: str) -> None:
        if state == "armed":
            armed.set()
        elif state == "off":
            off.set()

    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch("celune.audio.session.vc_vad_hangover_frames", return_value=1),
        mock.patch("celune.audio.session.PlaybackReferenceAligner", FakeAligner),
        mock.patch(
            "celune.audio.session.DuplexAudioProcessor",
            return_value=FakeProcessor(),
        ),
        mock.patch(
            "celune.core.listening.interrupt_voice_turn",
            side_effect=interrupt,
        ),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ),
    ):
        assert session.start(on_complete=on_complete, on_state=on_state)
        assert stream_ready.wait(2.0)
        assert armed.wait(2.0)
        stream = stream_box[0]
        for _ in range(3):
            stream.callback(
                np.ones((1600, 1), dtype=np.float32),
                1600,
                None,
                None,
            )
        assert first_complete.wait(2.0)
        for _ in range(2):
            stream.callback(
                np.ones((1600, 1), dtype=np.float32),
                1600,
                None,
                None,
            )
        assert barge_ready.wait(2.0)
        assert len(interrupt_calls) == 1
        stream.callback(
            np.zeros((1600, 1), dtype=np.float32),
            1600,
            None,
            None,
        )
        assert second_complete.wait(2.0)
        assert off.wait(2.0)

    assert engine.think.call_args_list[0].args == ("first request",)
    assert engine.think.call_args_list[1].args == ("interrupted request",)
    assert transcriber.transcribe.call_count == 2


def test_stop_from_starting_callback_is_safe_before_worker_launch() -> None:
    """Allow an immediate stop without joining a thread that is not started."""
    engine = _engine()
    model_resolver = mock.Mock()
    off = threading.Event()
    session = VoiceSession(cast(Celune, engine), model_resolver=model_resolver)

    def stop_on_start(state: str) -> None:
        if state == "starting":
            assert session.stop()
        elif state == "off":
            off.set()

    assert session.start(on_state=stop_on_start)
    assert off.wait(2.0)

    model_resolver.assert_not_called()
    assert session.state == VoiceSessionState.OFF
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None


def test_missing_sherpa_runtime_fails_before_model_acquisition() -> None:
    """Avoid consent prompts or downloads when the optional runtime is absent."""
    engine = _engine()
    model_resolver = mock.Mock()
    errors: list[Exception] = []
    error_ready = threading.Event()
    session = VoiceSession(cast(Celune, engine), model_resolver=model_resolver)

    def on_error(error: Exception) -> None:
        errors.append(error)
        error_ready.set()

    with (
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch(
            "celune.audio.session.require_wake_runtime",
            side_effect=RuntimeError("wake extra missing"),
        ),
    ):
        assert session.start(on_error=on_error)
        assert error_ready.wait(2.0)
        thread = session._thread
        if thread is not None:
            thread.join(timeout=2.0)

    assert model_resolver.call_count == 0
    assert errors and str(errors[0]) == "wake extra missing"
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None


def test_consent_error_prevents_stream_creation_and_releases_microphone() -> None:
    """Surface consent failure before the engine opens its microphone stream."""
    engine = _engine()
    error_ready = threading.Event()
    errors: list[Exception] = []
    stream_factory = mock.Mock()
    consent_error = RuntimeError("consent required")

    def model_resolver() -> Path:
        raise consent_error

    def on_error(error: Exception) -> None:
        errors.append(error)
        error_ready.set()

    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=model_resolver,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            mock.Mock(),
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
    )
    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
    ):
        assert session.start(on_error=on_error)
        assert error_ready.wait(2.0)
    thread = session._thread
    if thread is not None:
        thread.join(timeout=2.0)

    assert session.state == VoiceSessionState.ERROR
    assert errors == [consent_error]
    stream_factory.assert_not_called()
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None
    assert engine.component_locks.owner_for(ComponentLockName.ASR) is None
    assert not session.active


def test_stop_during_whisper_preload_prevents_microphone_open(
    tmp_path: Path,
) -> None:
    """Finish canceled startup cleanup without opening the microphone stream."""
    engine = _engine()
    preload_started = threading.Event()
    release_preload = threading.Event()
    stopping = threading.Event()
    stop_finished = threading.Event()
    off = threading.Event()
    transcriber = mock.Mock()
    spotter = FakeSpotter()
    vad = FakeVad()
    stream_factory = mock.Mock()
    stop_results: list[bool] = []

    def block_preload() -> None:
        preload_started.set()
        release_preload.wait(5.0)

    transcriber.preload.side_effect = block_preload
    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: spotter,
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, vad),
    )

    def on_state(state: str) -> None:
        if state == "stopping":
            stopping.set()
        elif state == "off":
            off.set()

    def stop_session() -> None:
        stop_results.append(session.stop())
        stop_finished.set()

    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ),
    ):
        assert session.start(on_state=on_state)
        worker = session._thread
        assert preload_started.wait(2.0)
        assert engine.component_locks.owner_for(ComponentLockName.ASR) is not None
        assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None
        stopper = threading.Thread(target=stop_session, daemon=True)
        stopper.start()
        assert stopping.wait(2.0)
        release_preload.set()
        assert stop_finished.wait(3.0)
        stopper.join(timeout=1.0)
        if worker is not None:
            worker.join(timeout=1.0)
        assert off.wait(2.0)

    assert stop_results == [True]
    assert session.state == VoiceSessionState.OFF
    stream_factory.assert_not_called()
    transcriber.preload.assert_called_once_with()
    transcriber.unload.assert_called_once_with()
    assert spotter.closed and vad.closed
    assert engine.component_locks.owner_for(ComponentLockName.ASR) is None
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None


def test_voice_session_preload_failure_releases_owned_resources(
    tmp_path: Path,
) -> None:
    """Unload a failed Whisper preload and release ASR and microphone leases."""
    engine = _engine()
    stream_factory = mock.Mock()
    transcriber = mock.Mock()
    preload_error = RuntimeError("Whisper preload failed")
    transcriber.preload.side_effect = preload_error
    spotter = FakeSpotter()
    vad = FakeVad()
    error_ready = threading.Event()
    errors: list[Exception] = []
    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: spotter,
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, vad),
    )

    def on_error(error: Exception) -> None:
        errors.append(error)
        error_ready.set()

    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ),
    ):
        assert session.start(on_error=on_error)
        worker = session._thread
        assert error_ready.wait(2.0)
        if worker is not None:
            worker.join(timeout=2.0)

    assert session.state == VoiceSessionState.ERROR
    assert errors == [preload_error]
    stream_factory.assert_not_called()
    transcriber.preload.assert_called_once_with()
    transcriber.unload.assert_called_once_with()
    assert spotter.closed and vad.closed
    assert engine.component_locks.owner_for(ComponentLockName.ASR) is None
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None


def test_microphone_busy_after_preload_unloads_session_asr(
    tmp_path: Path,
) -> None:
    """Leave another microphone owner untouched after warmup and clean ASR."""
    engine = _engine()
    external_owner = ComponentLockOwner(operation_id="external-microphone")
    _, external_lease = engine.component_locks.try_acquire_lease(
        (ComponentLockRequirement(ComponentLockName.MICROPHONE),),
        external_owner,
    )
    assert external_lease is not None
    stream_factory = mock.Mock()
    transcriber = mock.Mock()
    error_ready = threading.Event()
    errors: list[Exception] = []
    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: FakeSpotter(),
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, FakeVad()),
    )

    def on_error(error: Exception) -> None:
        errors.append(error)
        error_ready.set()

    try:
        with (
            mock.patch(
                "celune.audio.session.resolve_audio_device_with_info",
                return_value=(
                    "microphone",
                    {"max_input_channels": 1, "default_samplerate": 16000},
                ),
            ),
            mock.patch("celune.audio.session.persona_enabled", return_value=True),
            mock.patch(
                "celune.audio.session.persona_talkback_enabled",
                return_value=True,
            ),
            mock.patch(
                "celune.audio.session.WhisperTranscriber",
                return_value=transcriber,
            ),
        ):
            assert session.start(on_error=on_error)
            worker = session._thread
            assert error_ready.wait(2.0)
            if worker is not None:
                worker.join(timeout=2.0)

        assert session.state is VoiceSessionState.ERROR
        assert errors and "microphone is busy" in str(errors[0])
        transcriber.preload.assert_called_once_with()
        transcriber.unload.assert_called_once_with()
        stream_factory.assert_not_called()
        assert engine.component_locks.owner_for(ComponentLockName.ASR) is None
        assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) == (
            external_owner
        )
    finally:
        external_lease.release()


def test_cancel_during_error_teardown_waits_for_worker_cleanup(
    tmp_path: Path,
) -> None:
    """Keep ERROR from appearing stopped while the worker still owns cleanup."""
    engine = _engine()
    error_ready = threading.Event()
    unload_started = threading.Event()
    release_unload = threading.Event()
    stopping = threading.Event()
    off = threading.Event()
    transcriber = mock.Mock()
    transcriber.preload.side_effect = RuntimeError("preload failed")

    def block_unload() -> None:
        unload_started.set()
        release_unload.wait(5.0)

    transcriber.unload.side_effect = block_unload
    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=lambda: tmp_path,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: FakeSpotter(),
        ),
        stream_factory=cast(Callable[..., sd.InputStream], mock.Mock()),
        vad_factory=lambda: cast(LiveVoiceActivityDetector, FakeVad()),
    )

    def on_error(_error: Exception) -> None:
        error_ready.set()

    def on_state(state: str) -> None:
        if state == "stopping":
            stopping.set()
        elif state == "off":
            off.set()

    with (
        mock.patch(
            "celune.audio.session.resolve_audio_device_with_info",
            return_value=(
                "microphone",
                {"max_input_channels": 1, "default_samplerate": 16000},
            ),
        ),
        mock.patch("celune.audio.session.persona_enabled", return_value=True),
        mock.patch(
            "celune.audio.session.persona_talkback_enabled",
            return_value=True,
        ),
        mock.patch(
            "celune.audio.session.WhisperTranscriber",
            return_value=transcriber,
        ),
    ):
        assert session.start(on_error=on_error, on_state=on_state)
        assert error_ready.wait(2.0)
        assert unload_started.wait(2.0)
        assert transcriber.preload.call_count == 1
        assert session.state is VoiceSessionState.ERROR
        stopper = threading.Thread(target=session.cancel, daemon=True)
        stopper.start()
        assert stopping.wait(2.0)
        assert session.state == VoiceSessionState.STOPPING
        release_unload.set()
        stopper.join(timeout=2.0)
        assert off.wait(2.0)

    assert session.state is VoiceSessionState.OFF
    assert engine.component_locks.owner_for(ComponentLockName.ASR) is None
    assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None


def test_asr_busy_prevents_voice_session_start_without_leaking_microphone(
    tmp_path: Path,
) -> None:
    """Leave another ASR owner's lease untouched when session startup is busy."""
    engine = _engine()
    external_owner = ComponentLockOwner(operation_id="external-asr-request")
    _, external_lease = engine.component_locks.try_acquire_lease(
        (ComponentLockRequirement(ComponentLockName.ASR),),
        external_owner,
    )
    assert external_lease is not None
    model_resolver = mock.Mock(return_value=tmp_path)
    stream_factory = mock.Mock()
    session = VoiceSession(
        cast(Celune, engine),
        model_resolver=model_resolver,
        spotter_factory=cast(
            Callable[[Path, Sequence[str]], WakeSpotter],
            lambda _path, _phrases: FakeSpotter(),
        ),
        stream_factory=cast(Callable[..., sd.InputStream], stream_factory),
    )
    error_ready = threading.Event()
    errors: list[Exception] = []

    def on_error(error: Exception) -> None:
        errors.append(error)
        error_ready.set()

    try:
        with (
            mock.patch("celune.audio.session.persona_enabled", return_value=True),
            mock.patch(
                "celune.audio.session.persona_talkback_enabled",
                return_value=True,
            ),
        ):
            assert session.start(on_error=on_error)
            worker = session._thread
            assert error_ready.wait(2.0)
            if worker is not None:
                worker.join(timeout=2.0)

        assert session.state == VoiceSessionState.ERROR
        assert errors and "ASR is busy" in str(errors[0])
        model_resolver.assert_not_called()
        stream_factory.assert_not_called()
        assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None
        assert engine.component_locks.owner_for(ComponentLockName.ASR) == external_owner
    finally:
        external_lease.release()


@pytest.mark.skipif(os.name != "nt", reason="Windows audio workers require COM setup")
def test_audio_worker_com_apartment_initializes_and_uninitializes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initialize and release the worker's Windows COM apartment on one thread."""
    initialized_threads: list[str] = []
    uninitialized_threads: list[str] = []

    def initialize_com(_reserved: Optional[ctypes.c_void_p], _flags: int) -> int:
        initialized_threads.append(threading.current_thread().name)
        return 0

    def uninitialize_com() -> None:
        uninitialized_threads.append(threading.current_thread().name)

    ole32 = SimpleNamespace(
        CoInitializeEx=mock.Mock(side_effect=initialize_com),
        CoUninitialize=mock.Mock(side_effect=uninitialize_com),
    )
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        mock.Mock(return_value=ole32),
        raising=False,
    )
    completed = threading.Event()
    errors: list[Exception] = []

    def worker() -> None:
        try:
            uninitialize = _initialize_audio_com_apartment()
            assert uninitialize is not None
            uninitialize()
        except Exception as error:
            errors.append(error)
        finally:
            completed.set()

    thread = threading.Thread(target=worker, name="test-audio-com-worker")
    thread.start()
    assert completed.wait(2.0)
    thread.join(timeout=2.0)

    assert not errors
    assert initialized_threads == [thread.name]
    assert uninitialized_threads == [thread.name]
