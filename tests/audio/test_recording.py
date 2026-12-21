# SPDX-License-Identifier: Apache-2.0
"""Tests for engine-owned Persona microphone recording."""

import threading
from types import SimpleNamespace
from typing import Optional, cast
from unittest import mock
from collections.abc import Callable

import numpy as np
import pytest

from celune.audio.recording import PersonaRecorder
from celune.celune import Celune
from celune.core.concurrency import ComponentLockManager
from celune.typing.locks import ComponentLockName
from celune.persona.asr import PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS


class FakeInputStream:
    """Capture the sounddevice callback without opening a device."""

    callback: Optional[Callable[..., None]] = None

    def __init__(self, **kwargs) -> None:
        callback = kwargs.get("callback")
        self.callback = (
            cast(Callable[..., None], callback) if callback is not None else None
        )
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        """Leave callback delivery under test control."""

    def stop(self) -> None:
        """Record stream shutdown."""
        self.stopped = True

    def close(self) -> None:
        """Record stream cleanup."""
        self.closed = True


def _configured_stream(
    stream: FakeInputStream,
    **kwargs: object,
) -> FakeInputStream:
    """Attach the callback passed by PersonaRecorder to a test stream."""
    stream.callback = cast(Callable[..., None], kwargs["callback"])
    return stream


class FakeVad:
    """Return scripted VAD results and record cleanup."""

    def __init__(self, results: list[bool]) -> None:
        self._results = iter(results)
        self.closed = False

    def has_voice(self, _audio: np.ndarray, _sample_rate: int) -> bool:
        """Return the next scripted voice-activity result."""
        return next(self._results, False)

    def reset(self) -> None:
        """Reset is intentionally a no-op in this test double."""

    def close(self) -> None:
        """Record VAD cleanup."""
        self.closed = True


@pytest.fixture
def engine() -> SimpleNamespace:
    """Build the smallest engine surface used by PersonaRecorder."""
    return SimpleNamespace(
        config={"persona": {"talkback": True, "speech_end_delay_seconds": 0}},
        input_mode="text_to_speech",
        persona_ready=True,
        sleeping=False,
        exit_requested=False,
        component_locks=ComponentLockManager(),
        _last_component_busy=None,
        log=mock.Mock(),
    )


class TestPersonaRecorder:
    """Verify engine session state and bounded transcription scheduling."""

    def test_vad_endpoint_transcribes_final_audio_off_callback(
        self,
        engine: SimpleNamespace,
    ) -> None:
        """Keep microphone callbacks independent from transcriber execution."""
        stream = FakeInputStream()
        vad = FakeVad([True, False])
        transcriber = mock.Mock()
        transcriber.model_id = "fixture/whisper"
        transcriber.language = None
        transcriber.transcribe.return_value = "hello there"
        partials: list[str] = []
        completions: list[tuple[str, Optional[Exception]]] = []
        stopping: list[int] = []
        recorder = PersonaRecorder(cast(Celune, engine))

        with (
            mock.patch(
                "celune.audio.recording.resolve_audio_device_with_info",
                return_value=(
                    "microphone",
                    {"max_input_channels": 1, "default_samplerate": 16000},
                ),
            ),
            mock.patch(
                "celune.audio.recording.sd",
                SimpleNamespace(
                    InputStream=lambda **kwargs: _configured_stream(stream, **kwargs)
                ),
            ),
            mock.patch(
                "celune.audio.recording.create_live_voice_activity_detector",
                return_value=vad,
            ),
            mock.patch(
                "celune.audio.recording.persona_enabled",
                return_value=True,
            ),
            mock.patch(
                "celune.audio.recording.persona_talkback_enabled",
                return_value=True,
            ),
            mock.patch(
                "celune.audio.recording.persona_config",
                return_value={
                    "speech_model_id": "fixture/whisper",
                    "speech_end_delay_seconds": 0,
                },
            ),
            mock.patch(
                "celune.audio.recording.vc_vad_hangover_frames",
                return_value=1,
            ),
            mock.patch(
                "celune.audio.recording.WhisperTranscriber",
                return_value=transcriber,
            ) as transcriber_factory,
        ):
            assert recorder.start(
                partials.append,
                lambda text, error: completions.append((text, error)),
                on_stopping=lambda: stopping.append(threading.get_ident()),
            )
            callback_thread_id = threading.get_ident()
            callback = stream.callback
            assert callback is not None
            callback(np.ones((1600, 1), dtype=np.float32), 1600, None, None)
            callback(np.zeros((5000, 1), dtype=np.float32), 5000, None, None)
            worker = recorder._worker
            assert worker is not None
            worker.join(timeout=2.0)

        transcriber_factory.assert_called_once_with(
            "fixture/whisper",
            language=None,
        )
        transcriber.transcribe.assert_called_once()
        assert transcriber.transcribe.call_args.args[0].shape == (6600, 1)
        transcriber.unload.assert_called_once_with()
        assert completions == [("hello there", None)]
        assert len(stopping) == 1
        assert stopping[0] != callback_thread_id
        assert not recorder.active
        assert not recorder.stopping
        assert stream.stopped and stream.closed
        assert vad.closed
        assert engine.component_locks.owner_for(ComponentLockName.MICROPHONE) is None

    def test_no_speech_timeout_completes_without_transcribing(
        self,
        engine: SimpleNamespace,
    ) -> None:
        """Finish the existing no-input timeout without invoking Whisper."""
        stream = FakeInputStream()
        vad = FakeVad([False])
        transcriber = mock.Mock()
        transcriber.model_id = "fixture/whisper"
        transcriber.language = None
        completions: list[tuple[str, Optional[Exception]]] = []
        recorder = PersonaRecorder(cast(Celune, engine))

        with (
            mock.patch(
                "celune.audio.recording.resolve_audio_device_with_info",
                return_value=(
                    "microphone",
                    {"max_input_channels": 1, "default_samplerate": 16000},
                ),
            ),
            mock.patch(
                "celune.audio.recording.sd",
                SimpleNamespace(
                    InputStream=lambda **kwargs: _configured_stream(stream, **kwargs)
                ),
            ),
            mock.patch(
                "celune.audio.recording.create_live_voice_activity_detector",
                return_value=vad,
            ),
            mock.patch(
                "celune.audio.recording.persona_enabled",
                return_value=True,
            ),
            mock.patch(
                "celune.audio.recording.persona_talkback_enabled",
                return_value=True,
            ),
            mock.patch(
                "celune.audio.recording.persona_config",
                return_value={"speech_model_id": "fixture/whisper"},
            ),
            mock.patch(
                "celune.audio.recording.time.monotonic",
                side_effect=(0.0, PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS),
            ),
            mock.patch(
                "celune.audio.recording.WhisperTranscriber",
                return_value=transcriber,
            ),
        ):
            assert recorder.start(
                on_complete=lambda text, error: completions.append((text, error))
            )
            callback = stream.callback
            assert callback is not None
            callback(np.zeros((1600, 1), dtype=np.float32), 1600, None, None)
            worker = recorder._worker
            assert worker is not None
            worker.join(timeout=2.0)

        transcriber.transcribe.assert_not_called()
        transcriber.unload.assert_called_once_with()
        assert completions == [("", None)]
        assert not recorder.active

    def test_cancel_discards_recording_without_completion_callback(
        self,
        engine: SimpleNamespace,
    ) -> None:
        """Cancel capture without submitting an empty Persona turn."""
        stream = FakeInputStream()
        vad = FakeVad([])
        transcriber = mock.Mock()
        transcriber.model_id = "fixture/whisper"
        transcriber.language = None
        complete = mock.Mock()
        recorder = PersonaRecorder(cast(Celune, engine))

        with (
            mock.patch(
                "celune.audio.recording.resolve_audio_device_with_info",
                return_value=(
                    "microphone",
                    {"max_input_channels": 1, "default_samplerate": 16000},
                ),
            ),
            mock.patch(
                "celune.audio.recording.sd",
                SimpleNamespace(
                    InputStream=lambda **kwargs: _configured_stream(stream, **kwargs)
                ),
            ),
            mock.patch(
                "celune.audio.recording.create_live_voice_activity_detector",
                return_value=vad,
            ),
            mock.patch(
                "celune.audio.recording.persona_enabled",
                return_value=True,
            ),
            mock.patch(
                "celune.audio.recording.persona_talkback_enabled",
                return_value=True,
            ),
            mock.patch(
                "celune.audio.recording.persona_config",
                return_value={"speech_model_id": "fixture/whisper"},
            ),
            mock.patch(
                "celune.audio.recording.WhisperTranscriber",
                return_value=transcriber,
            ),
        ):
            assert recorder.start(on_complete=complete)
            recorder.cancel()
            worker = recorder._worker
            if worker is not None:
                worker.join(timeout=2.0)

        complete.assert_not_called()
        transcriber.transcribe.assert_not_called()
        assert not recorder.active
        assert stream.stopped and stream.closed
        assert vad.closed
