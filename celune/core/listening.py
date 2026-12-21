# SPDX-License-Identifier: Apache-2.0
"""Engine coordination for Persona microphone recording."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional
from collections.abc import Callable

if TYPE_CHECKING:
    from ..audio.recording import PersonaRecorder
    from ..celune import Celune
    from ..typing.persona import WhisperModel


TranscriptCallback = Callable[[str], None]
TranscriptionCallback = Callable[[str, Optional[Exception]], None]
RecordingErrorCallback = Callable[[Exception], None]
RecordingStoppingCallback = Callable[[], None]


def start_persona_recording(
    engine: Celune,
    *,
    on_partial: Optional[TranscriptCallback] = None,
    on_complete: Optional[TranscriptionCallback] = None,
    on_error: Optional[RecordingErrorCallback] = None,
    on_stopping: Optional[RecordingStoppingCallback] = None,
) -> bool:
    """Start the engine-owned Persona input recorder."""
    recorder = _persona_recorder(engine, create=True)
    assert recorder is not None
    engine._last_component_busy = None
    return recorder.start(on_partial, on_complete, on_error, on_stopping)


def stop_persona_recording(engine: Celune) -> bool:
    """Queue final transcription for the active Persona recording."""
    recorder = _persona_recorder(engine, create=False)
    return recorder.stop() if recorder is not None else False


def cancel_persona_recording(engine: Celune) -> None:
    """Discard an active Persona recording during lifecycle teardown."""
    recorder = _persona_recorder(engine, create=False)
    if recorder is not None:
        recorder.cancel()


def persona_recording_active(engine: Celune) -> bool:
    """Return whether the engine still owns a Persona microphone stream."""
    recorder = _persona_recorder(engine, create=False)
    return recorder.active if recorder is not None else False


def persona_recording_stopping(engine: Celune) -> bool:
    """Return whether the active recording has queued final transcription."""
    recorder = _persona_recorder(engine, create=False)
    return recorder.stopping if recorder is not None else False


def persona_speech_model(engine: Celune) -> Optional[WhisperModel]:
    """Return the engine-owned Whisper model when it is loaded."""
    recorder = _persona_recorder(engine, create=False)
    return recorder.loaded_model if recorder is not None else None


def _persona_recorder(
    engine: Celune,
    *,
    create: bool,
) -> Optional[PersonaRecorder]:
    """Read or lazily construct the recorder under the audio-state lock."""
    audio_state = getattr(engine, "_audio_state", None)
    if audio_state is None:
        return None
    with audio_state.persona_recorder_lock:
        recorder = audio_state.persona_recorder
        if recorder is None and create:
            from ..audio.recording import PersonaRecorder

            recorder = PersonaRecorder(engine)
            audio_state.persona_recorder = recorder
        return recorder
