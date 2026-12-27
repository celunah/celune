# SPDX-License-Identifier: Apache-2.0
"""Engine coordination for Persona capture and wake-activated voice sessions."""

from __future__ import annotations

import queue
from typing import TYPE_CHECKING, Optional

from ..dataclasses.celune import PersonaTurnInput
from ..typing.audio import (
    RecordingErrorCallback,
    RecordingStoppingCallback,
    TranscriptCallback,
    TranscriptionCallback,
    VoiceSessionCompleteCallback,
    VoiceSessionPartialCallback,
    VoiceSessionStateCallback,
)

if TYPE_CHECKING:
    from ..celune import Celune
    from ..audio.session import VoiceSession
    from ..typing.persona import WhisperLoadedModel
    from ..audio.recording import PersonaRecorder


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


def persona_speech_model(engine: Celune) -> Optional[WhisperLoadedModel]:
    """Return the engine-owned Whisper model when it is loaded."""
    recorder = _persona_recorder(engine, create=False)
    return recorder.loaded_model if recorder is not None else None


def start_voice_session(
    engine: Celune,
    *,
    wake_word: Optional[str] = None,
    prefixes: tuple[str, ...] = ("hey", "alright"),
    on_partial: Optional[VoiceSessionPartialCallback] = None,
    on_complete: Optional[VoiceSessionCompleteCallback] = None,
    on_error: Optional[RecordingErrorCallback] = None,
    on_state: Optional[VoiceSessionStateCallback] = None,
) -> bool:
    """Start the engine-owned wake-activated voice session."""
    session = _voice_session(engine, create=True)
    assert session is not None
    engine._last_component_busy = None
    return session.start(
        wake_word=wake_word,
        prefixes=prefixes,
        on_partial=on_partial,
        on_complete=on_complete,
        on_error=on_error,
        on_state=on_state,
    )


def stop_voice_session(engine: Celune) -> bool:
    """Gracefully stop the listener and finalize a current utterance."""
    session = _voice_session(engine, create=False)
    return session.stop() if session is not None else False


def cancel_voice_session(engine: Celune) -> None:
    """Discard current voice-session audio during sleep or shutdown."""
    session = _voice_session(engine, create=False)
    if session is not None:
        session.cancel()


def voice_session_state(engine: Celune) -> str:
    """Return the engine-owned voice listener's current lifecycle state."""
    session = _voice_session(engine, create=False)
    return session.state.value if session is not None else "off"


def voice_session_active(engine: Celune) -> bool:
    """Return whether the engine owns a starting or running voice listener."""
    session = _voice_session(engine, create=False)
    return session.active if session is not None else False


def voice_session_wake_word(engine: Celune) -> str:
    """Return the session wake word or the currently selected pack's default."""
    session = _voice_session(engine, create=False)
    if session is not None and session.wake_word is not None:
        return session.wake_word

    from ..audio.session import default_wake_word

    return default_wake_word(engine)


def voice_session_display_name(engine: Celune) -> str:
    """Return the preferred character alias, falling back to the wake word."""
    from ..persona.impl import pack_preferred_alias

    preferred_alias = pack_preferred_alias()
    return preferred_alias or voice_session_wake_word(engine)


def voice_session_speech_model(engine: Celune) -> Optional[WhisperLoadedModel]:
    """Return the active listener's loaded Whisper model, if initialized."""
    session = _voice_session(engine, create=False)
    return session.loaded_model if session is not None else None


def interrupt_voice_turn(engine: Celune) -> bool:
    """Invalidate the active Persona turn and cancel only its current speech source."""
    from .conversation import invalidate_persona_turn
    from ..pipeline.sequencing import get_speech_sequencer

    sequence_id = get_speech_sequencer(engine).active_sequence
    turn_active = sequence_id is not None or engine.cur_state in {
        "thinking",
        "generating",
        "speaking",
    }
    if not turn_active:
        return False

    turn_generation = invalidate_persona_turn(engine)
    with engine.say_lock:
        retained_inputs: list[PersonaTurnInput] = []
        while True:
            try:
                queued_input = engine.persona_queue.get_nowait()
            except queue.Empty:
                break
            if (
                isinstance(queued_input, PersonaTurnInput)
                and queued_input.generation >= turn_generation
            ):
                retained_inputs.append(queued_input)
        for queued_input in retained_inputs:
            engine.persona_queue.put_nowait(queued_input)

        from . import agent as core_agent

        agent_interrupted = core_agent.interrupt_active_agent_for_input(engine, "")
        if not agent_interrupted:
            interrupt = getattr(engine.vision, "interrupt", None)
            if callable(interrupt):
                try:
                    interrupt()
                except Exception as error:
                    engine.log(
                        f"Persona turn cancellation was incomplete: {error}",
                        "warning",
                    )

    sequence_id = get_speech_sequencer(engine).active_sequence
    if sequence_id is not None:
        get_speech_sequencer(engine).cancel_sequence(engine, sequence_id)
    elif not agent_interrupted:
        notify_idle = False
        with engine.say_lock:
            if engine.persona_queue.empty() and engine.cur_state in {
                "thinking",
                "generating",
                "speaking",
            }:
                engine.cur_state = "idle"
                notify_idle = True
        if notify_idle:
            engine.idle_callback()
    return True


def _voice_session(
    engine: Celune,
    *,
    create: bool,
) -> Optional[VoiceSession]:
    """Read or lazily construct one engine-owned voice session."""
    audio_state = getattr(engine, "_audio_state", None)
    if audio_state is None:
        return None
    with audio_state.voice_session_lock:
        session = audio_state.voice_session
        if session is None and create:
            from ..audio.session import VoiceSession

            session = VoiceSession(engine)
            audio_state.voice_session = session
        return session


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
