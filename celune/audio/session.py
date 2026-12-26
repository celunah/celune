# SPDX-License-Identifier: Apache-2.0
"""Engine-owned wake-activated Persona voice session lifecycle."""

from __future__ import annotations

import contextlib
import ctypes
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Protocol, cast
from uuid import uuid4

import numpy as np
import sounddevice as sd

from ..vc import (
    LiveVoiceActivityDetector,
    vc_input_has_voice,
    vc_vad_hangover_frames,
    create_live_voice_activity_detector,
)
from .wake import (
    DEFAULT_WAKE_WORD,
    DEFAULT_WAKE_PREFIXES,
    SherpaWakeWordSpotter,
    wake_phrases,
    ensure_wake_model,
    require_wake_runtime,
)
from .duplex import DuplexAudioProcessor
from ..config import resolve_audio_device_with_info
from .recording import _shutdown_stream, _device_scalar_int, _capture_monotonic_time
from .reference import (
    PlaybackReferenceTap,
    PlaybackReferenceFrame,
    PlaybackReferenceAligner,
)
from ..persona.asr import (
    PERSONA_SPEECH_END_DELAY_SECONDS,
    PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS,
    WhisperTranscriber,
)
from ..persona.impl import (
    pack_preferred_alias,
    persona_config,
    persona_enabled,
    persona_talkback_enabled,
)
from ..registry.asr import DEFAULT_PERSONA_SPEECH_MODEL_ID
from ..typing.locks import (
    ComponentLockName,
    ComponentLockOwner,
    ComponentLockRequirement,
)
from ..typing.config import AudioDeviceInfo
from ..typing.aliases import AudioChunk
from ..typing.audio import (
    VoiceSessionCompleteCallback,
    VoiceSessionErrorCallback,
    VoiceSessionPartialCallback,
    VoiceSessionStateCallback,
)
from ..core.concurrency import ComponentLockLease

if TYPE_CHECKING:
    from ..celune import Celune
    from ..typing.persona import WhisperLoadedModel


def _initialize_audio_com_apartment() -> Optional[Callable[[], None]]:
    """Initialize an MTA for this worker before opening a Windows audio stream."""
    if os.name != "nt":
        return None

    loader_name = "WinDLL"
    dll_loader = cast(Callable[..., ctypes.CDLL], getattr(ctypes, loader_name))
    ole32 = dll_loader("ole32", use_last_error=True)
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None

    result = ole32.CoInitializeEx(None, 0)
    if result < 0:
        raise OSError(f"COM initialization failed: HRESULT 0x{result & 0xFFFFFFFF:08X}")

    def uninitialize() -> None:
        ole32.CoUninitialize()

    return uninitialize


VOICE_ACTIVE_IDLE_TIMEOUT_SECONDS = 30.0
_BARGE_IN_MINIMUM_SECONDS = 0.18
_CAPTURE_QUEUE_SIZE = 16
_TRANSCRIPTION_QUEUE_SIZE = 1


class VoiceSessionState(StrEnum):
    """Lifecycle states for one engine-owned wake-activated listener."""

    OFF = "off"
    STARTING = "starting"
    ARMED = "armed"
    ACTIVE = "active"
    STOPPING = "stopping"
    ERROR = "error"


def _assistant_turn_active(engine: Celune) -> bool:
    """Return whether an assistant response is thinking or producing speech."""
    if getattr(engine, "cur_state", None) == "thinking":
        return True
    sequencer = getattr(engine, "speech_sequencer", None)
    return getattr(sequencer, "active_sequence", None) is not None


class WakeSpotter(Protocol):
    """Minimal streaming wake-word provider contract."""

    def process(self, audio: AudioChunk, sample_rate: int) -> str | None:
        """Feed one microphone frame and return a wake phrase if detected."""
        raise NotImplementedError("protocol not defined")

    def reset(self) -> None:
        """Reset decoder state after playback or an input discontinuity."""
        raise NotImplementedError("protocol not defined")

    def close(self) -> None:
        """Release provider-owned resources."""
        raise NotImplementedError("protocol not defined")


@dataclass(frozen=True)
class _CapturePacket:
    """One copied microphone block with its host-clock capture time."""

    audio: AudioChunk
    captured_at: float
    discontinuity_before: bool


@dataclass(frozen=True)
class _TranscriptionTask:
    """One bounded snapshot sent to the persistent session transcriber."""

    audio: AudioChunk
    sample_rate: int
    final: bool
    transcriber: WhisperTranscriber
    initial_prompt: Optional[str]


class VoiceSession:
    """Own wake activation, continuous microphone capture, and ASR session state."""

    def __init__(
        self,
        engine: Celune,
        *,
        model_resolver: Callable[[], Path] = ensure_wake_model,
        spotter_factory: Callable[[Path, Sequence[str]], WakeSpotter] = (
            SherpaWakeWordSpotter
        ),
        stream_factory: Callable[..., sd.InputStream] = sd.InputStream,
        vad_factory: Callable[[], Optional[LiveVoiceActivityDetector]] = (
            create_live_voice_activity_detector
        ),
    ) -> None:
        """Bind one session coordinator to the engine.

        The provider factories are seams for deterministic lifecycle tests. Model
        acquisition itself remains consent-gated by :func:`ensure_wake_model`.
        """
        self._engine = engine
        self._model_resolver = model_resolver
        self._spotter_factory = spotter_factory
        self._stream_factory = stream_factory
        self._vad_factory = vad_factory
        self._lock = threading.RLock()
        self._capture_lock = threading.Lock()
        self._state = VoiceSessionState.OFF
        self._stop_event = threading.Event()
        self._discard_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stream: Optional[sd.InputStream] = None
        self._capture_discontinuity_pending = False
        self._last_error: Optional[Exception] = None
        self._wake_word: Optional[str] = None
        self._on_partial: Optional[VoiceSessionPartialCallback] = None
        self._on_complete: Optional[VoiceSessionCompleteCallback] = None
        self._on_error: Optional[VoiceSessionErrorCallback] = None
        self._on_state: Optional[VoiceSessionStateCallback] = None
        self._transcriber: Optional[WhisperTranscriber] = None
        self._asr_lease: Optional[ComponentLockLease] = None
        self._asr_threads: set[threading.Thread] = set()

    @property
    def state(self) -> VoiceSessionState:
        """Return the listener lifecycle state."""
        with self._lock:
            return self._state

    @property
    def active(self) -> bool:
        """Return whether the engine owns a starting or running listener."""
        return self.state in {
            VoiceSessionState.STARTING,
            VoiceSessionState.ARMED,
            VoiceSessionState.ACTIVE,
            VoiceSessionState.STOPPING,
        }

    @property
    def last_error(self) -> Optional[Exception]:
        """Return the most recent asynchronous startup or worker error."""
        with self._lock:
            return self._last_error

    @property
    def wake_word(self) -> Optional[str]:
        """Return the normalized wake word selected for this session."""
        with self._lock:
            return self._wake_word

    @property
    def loaded_model(self) -> Optional[WhisperLoadedModel]:
        """Return Whisper's loaded model while the active ASR session is warm."""
        with self._lock:
            transcriber = self._transcriber
        return transcriber.loaded_model if transcriber is not None else None

    def start(
        self,
        *,
        wake_word: Optional[str] = None,
        prefixes: Sequence[str] = DEFAULT_WAKE_PREFIXES,
        on_partial: Optional[VoiceSessionPartialCallback] = None,
        on_complete: Optional[VoiceSessionCompleteCallback] = None,
        on_error: Optional[VoiceSessionErrorCallback] = None,
        on_state: Optional[VoiceSessionStateCallback] = None,
    ) -> bool:
        """Start the asynchronous wake listener with optional phrase variants.

        Whisper's first-turn spelling hint prefers the selected CECHAR pack's
        non-empty alias, then falls back to the full character name. This does
        not change wake-phrase detection.

        Args:
            wake_word: Bare activation word. Defaults to the selected character's
                CECHAR identity name, or ``Cel`` when no usable name is available.
            prefixes: Optional spoken prefixes. Each creates an alternate phrase.
            on_partial: Receives partial Whisper transcripts from the ASR worker.
            on_complete: Receives finalized transcripts and any decode error.
            on_error: Receives startup, audio, and provider failures.
            on_state: Receives lifecycle state changes from the caller or workers.

        Returns:
            bool: ``True`` when startup was accepted, otherwise ``False``.

        Raises:
            ValueError: If a wake phrase or prefix is invalid.
        """
        selected_wake_word = (
            default_wake_word(self._engine) if wake_word is None else wake_word
        )
        phrases = wake_phrases(selected_wake_word, prefixes)
        selected_wake_word = phrases[0]
        with self._lock:
            if self._state not in {VoiceSessionState.OFF, VoiceSessionState.ERROR} or (
                self._thread is not None and self._thread.is_alive()
            ):
                return False
            self._state = VoiceSessionState.STARTING
            self._last_error = None
            self._wake_word = selected_wake_word
            self._on_partial = on_partial
            self._on_complete = on_complete
            self._on_error = on_error
            self._on_state = on_state
            self._stop_event.clear()
            self._discard_event.clear()
            thread = threading.Thread(
                target=self._run,
                args=(phrases,),
                daemon=True,
                name="celune-voice-session",
            )
            self._thread = thread
        self._emit_state(VoiceSessionState.STARTING)
        thread.start()
        return True

    def stop(self) -> bool:
        """Stop capture gracefully and finalize any current utterance."""
        return self._request_stop(discard=False)

    def cancel(self) -> None:
        """Discard current audio and stop the listener for teardown or sleep."""
        self._request_stop(discard=True)

    def _request_stop(self, *, discard: bool) -> bool:
        """Signal one stop mode and let the session worker close the stream."""
        with self._lock:
            if self._state in {VoiceSessionState.OFF, VoiceSessionState.ERROR}:
                if self._state is VoiceSessionState.ERROR:
                    self._state = VoiceSessionState.OFF
                return False
            self._stop_event.set()
            if discard:
                self._discard_event.set()
            self._state = VoiceSessionState.STOPPING
            thread = self._thread
            called_from_asr = threading.current_thread() in self._asr_threads
        self._emit_state(VoiceSessionState.STOPPING)
        if (
            thread is not None
            and thread is not threading.current_thread()
            and not called_from_asr
            and thread.is_alive()
        ):
            thread.join(timeout=3.0)
        return True

    def _run(self, phrases: tuple[str, ...]) -> None:
        """Acquire resources, run capture, and converge every teardown path."""
        mic_lease: Optional[ComponentLockLease] = None
        reference_tap: Optional[PlaybackReferenceTap] = None
        reference_queue: Optional[queue.Queue[PlaybackReferenceFrame]] = None
        vad: Optional[LiveVoiceActivityDetector] = None
        spotter: Optional[WakeSpotter] = None
        stream: Optional[sd.InputStream] = None
        asr_queue: queue.Queue[_TranscriptionTask | None] = queue.Queue(
            maxsize=_TRANSCRIPTION_QUEUE_SIZE
        )
        asr_idle = threading.Event()
        asr_idle.set()
        task_lock = threading.Lock()
        asr_worker: Optional[threading.Thread] = None
        failed = False
        com_uninitialize: Optional[Callable[[], None]] = None
        try:
            com_uninitialize = _initialize_audio_com_apartment()
            if self._stop_event.is_set():
                return
            engine = self._engine
            if (
                engine.exit_requested
                or engine.sleeping
                or engine.input_mode != "text_to_speech"
                or not engine.persona_ready
                or not persona_enabled(engine.config)
                or not persona_talkback_enabled(engine.config)
            ):
                raise RuntimeError("Persona voice listening is not currently available")
            if self._spotter_factory is SherpaWakeWordSpotter:
                require_wake_runtime()

            owner = ComponentLockOwner(operation_id=f"voice-session-mic:{uuid4().hex}")
            acquisition, mic_lease = engine.component_locks.try_acquire_lease(
                (ComponentLockRequirement(ComponentLockName.MICROPHONE),),
                owner,
            )
            if mic_lease is None:
                engine._last_component_busy = acquisition.busy
                raise RuntimeError("microphone is busy with another operation")

            input_device_key = (
                "input_recording_device"
                if "input_recording_device" in engine.config
                else "input_device"
            )
            input_device, direct_info = resolve_audio_device_with_info(
                engine.config,
                input_device_key,
                "input",
            )
            device_info: AudioDeviceInfo = (
                direct_info
                if direct_info is not None
                else sd.query_devices(device=input_device, kind="input")
            )
            channels = _device_scalar_int(device_info.get("max_input_channels"), 0)
            if channels <= 0:
                raise RuntimeError("Configured audio input has no input channels")
            sample_rate = _device_scalar_int(
                device_info.get("default_samplerate"), 48000
            )
            if sample_rate <= 0:
                sample_rate = 48000
            channel_count = 2 if channels >= 2 else 1

            if self._stop_event.is_set():
                return
            model_dir = self._model_resolver()
            if self._stop_event.is_set():
                return
            spotter = self._spotter_factory(model_dir, phrases)
            vad = self._vad_factory()
            capture_queue: queue.Queue[_CapturePacket] = queue.Queue(
                maxsize=_CAPTURE_QUEUE_SIZE
            )
            reference_tap = getattr(engine, "playback_reference_tap", None)
            reference_aligner: Optional[PlaybackReferenceAligner] = None
            duplex_processor: Optional[DuplexAudioProcessor] = None
            if isinstance(reference_tap, PlaybackReferenceTap):
                try:
                    reference_queue = reference_tap.subscribe()
                    reference_aligner = PlaybackReferenceAligner(reference_queue)
                    duplex_processor = DuplexAudioProcessor(
                        sample_rate=sample_rate,
                        channels=channel_count,
                    )
                except RuntimeError as error:
                    if "optional 'duplex-voice' extra" not in str(error):
                        raise
                    if reference_queue is not None:
                        reference_tap.unsubscribe(reference_queue)
                        reference_queue = None
                    reference_aligner = None
                    engine.log(
                        "Duplex AEC unavailable; wake listening will use raw input",
                        "warning",
                    )
                except Exception:
                    if reference_queue is not None:
                        reference_tap.unsubscribe(reference_queue)
                    raise

            if self._stop_event.is_set():
                return

            def callback(
                indata: np.ndarray,
                frames: int,
                time_info: object,
                status: sd.CallbackFlags,
            ) -> None:
                """Copy and enqueue audio without processing it in PortAudio."""
                callback_at = time.monotonic()
                callback_audio = np.asarray(indata, dtype=np.float32).copy()
                captured_at = _capture_monotonic_time(
                    time_info,
                    callback_at,
                    len(callback_audio),
                    sample_rate,
                )
                input_overflow = getattr(status, "input_overflow", False)
                del frames
                with self._capture_lock:
                    discontinuity = (
                        self._capture_discontinuity_pending or input_overflow
                    )
                    self._capture_discontinuity_pending = False
                    packet = _CapturePacket(callback_audio, captured_at, discontinuity)
                    try:
                        capture_queue.put_nowait(packet)
                    except queue.Full:
                        with contextlib.suppress(queue.Empty):
                            capture_queue.get_nowait()
                            capture_queue.task_done()
                        try:
                            capture_queue.put_nowait(
                                _CapturePacket(callback_audio, captured_at, True)
                            )
                        except queue.Full:
                            self._capture_discontinuity_pending = True

            stream = self._stream_factory(
                samplerate=sample_rate,
                channels=channel_count,
                dtype="float32",
                latency="low",
                callback=callback,
                device=input_device,
            )
            with self._lock:
                if self._stop_event.is_set():
                    raise RuntimeError("voice session was stopped during startup")
                self._stream = stream
            stream.start()
            asr_worker = threading.Thread(
                target=self._transcription_worker,
                args=(asr_queue, asr_idle, task_lock),
                daemon=True,
                name="celune-voice-asr",
            )
            asr_worker.start()
            with self._lock:
                self._asr_threads.add(asr_worker)
            self._emit_state(VoiceSessionState.ARMED)
            self._capture_loop(
                capture_queue,
                asr_queue,
                asr_idle,
                task_lock,
                spotter,
                vad,
                duplex_processor,
                reference_aligner,
                sample_rate,
                channel_count,
                phrases[0],
            )
        except Exception as error:
            failed = not self._stop_event.is_set()
            if failed:
                with self._lock:
                    self._last_error = error
                self._emit_error(error)
                self._emit_state(VoiceSessionState.ERROR)
        finally:
            _shutdown_stream(stream)
            if com_uninitialize is not None:
                com_uninitialize()
            with self._lock:
                if self._stream is stream:
                    self._stream = None
            if asr_worker is not None:
                if self._discard_event.is_set():
                    self._clear_transcription_queue(asr_queue, task_lock, asr_idle)
                with contextlib.suppress(queue.Full):
                    asr_queue.put(None, timeout=3.0)
                asr_worker.join(timeout=3.0)
            if spotter is not None:
                with contextlib.suppress(Exception):
                    spotter.close()
            if vad is not None:
                with contextlib.suppress(Exception):
                    vad.close()
            if reference_tap is not None and reference_queue is not None:
                reference_tap.unsubscribe(reference_queue)
            with self._lock:
                transcriber = self._transcriber
                self._transcriber = None
                asr_lease = self._asr_lease
                self._asr_lease = None
            if transcriber is not None:
                with contextlib.suppress(Exception):
                    transcriber.unload()
            if asr_lease is not None:
                asr_lease.release()
            if mic_lease is not None:
                mic_lease.release()
            with self._lock:
                self._thread = None
                if failed:
                    self._state = VoiceSessionState.ERROR
            if not failed:
                self._emit_state(VoiceSessionState.OFF)
            with self._lock:
                self._on_partial = None
                self._on_complete = None
                self._on_error = None
                self._on_state = None

    def _capture_loop(
        self,
        capture_queue: queue.Queue[_CapturePacket],
        asr_queue: queue.Queue[_TranscriptionTask | None],
        asr_idle: threading.Event,
        task_lock: threading.Lock,
        spotter: WakeSpotter,
        vad: Optional[LiveVoiceActivityDetector],
        duplex_processor: Optional[DuplexAudioProcessor],
        reference_aligner: Optional[PlaybackReferenceAligner],
        sample_rate: int,
        channels: int,
        wake_word: str,
    ) -> None:
        """Run KWS, endpointing, and bounded ASR snapshot submission."""
        name_prompt = f"The name is {_whisper_name_hint(self._engine, wake_word)}."
        hangover_frames = vc_vad_hangover_frames(sample_rate) + int(
            sample_rate * _speech_end_delay_seconds(self._engine)
        )
        asr_lease: Optional[ComponentLockLease] = None
        transcriber: Optional[WhisperTranscriber] = None
        chunks: list[AudioChunk] = []
        preroll: deque[AudioChunk] = deque()
        preroll_samples = 0
        max_preroll_samples = max(1, sample_rate // 2)
        speech_started = False
        silence_frames = 0
        had_utterance = False
        active_at = 0.0
        last_voice_at = 0.0
        last_partial_at = 0.0
        barge_in_samples = 0
        barge_in_triggered = False

        def buffer_preroll(audio: AudioChunk) -> None:
            """Retain at most half a second before voice endpointing begins."""
            nonlocal preroll_samples
            preroll.append(np.array(audio, dtype=np.float32, copy=True))
            preroll_samples += len(audio)
            while preroll and preroll_samples > max_preroll_samples:
                preroll_samples -= len(preroll.popleft())

        try:
            while not self._stop_event.is_set():
                try:
                    packet = capture_queue.get(timeout=0.05)
                except queue.Empty:
                    if self._state is VoiceSessionState.ACTIVE:
                        now = time.monotonic()
                        timeout = (
                            VOICE_ACTIVE_IDLE_TIMEOUT_SECONDS
                            if had_utterance
                            else PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS
                        )
                        last_activity = last_voice_at if had_utterance else active_at
                        if (
                            not speech_started
                            and now - last_activity >= timeout
                            and asr_idle.is_set()
                            and asr_queue.empty()
                        ):
                            if transcriber is not None:
                                transcriber.unload()
                                with self._lock:
                                    if self._transcriber is transcriber:
                                        self._transcriber = None
                            if asr_lease is not None:
                                asr_lease.release()
                                asr_lease = None
                                with self._lock:
                                    self._asr_lease = None
                            transcriber = None
                            chunks.clear()
                            preroll.clear()
                            preroll_samples = 0
                            had_utterance = False
                            barge_in_samples = 0
                            barge_in_triggered = False
                            spotter.reset()
                            if vad is not None:
                                vad.reset()
                            self._emit_state(VoiceSessionState.ARMED)
                    continue

                try:
                    if packet.discontinuity_before:
                        spotter.reset()
                        if vad is not None:
                            vad.reset()
                        if duplex_processor is not None:
                            duplex_processor.reset()
                        chunks.clear()
                        preroll.clear()
                        preroll_samples = 0
                        speech_started = False
                        silence_frames = 0
                        barge_in_samples = 0
                        barge_in_triggered = False

                    processed_audio = packet.audio
                    reference_gap = False
                    if duplex_processor is not None and reference_aligner is not None:
                        far_audio, reference_gap = reference_aligner.align(
                            packet.captured_at,
                            len(packet.audio),
                            sample_rate,
                            channels,
                        )
                        try:
                            if reference_gap:
                                duplex_processor.reset()
                            duplex_processor.set_stream_delay_ms(
                                round(reference_aligner.output_latency_seconds * 1000)
                            )
                            processed_audio = duplex_processor.process(
                                packet.audio,
                                far_audio,
                            )
                        except Exception as error:
                            self._engine.log(
                                "Duplex audio processing failed; using raw microphone "
                                f"audio: {error}",
                                "warning",
                            )
                            duplex_processor = None
                            reference_aligner = None
                            processed_audio = packet.audio

                    playback_active = not self._engine.playback_done.is_set()
                    if playback_active and (
                        duplex_processor is None
                        or reference_aligner is None
                        or reference_gap
                    ):
                        spotter.reset()
                        if vad is not None:
                            vad.reset()
                        chunks.clear()
                        preroll.clear()
                        preroll_samples = 0
                        speech_started = False
                        silence_frames = 0
                        barge_in_samples = 0
                        barge_in_triggered = False
                        if self._state is VoiceSessionState.ACTIVE:
                            last_voice_at = time.monotonic()
                        continue

                    if self._state is VoiceSessionState.ARMED:
                        detected = spotter.process(processed_audio, sample_rate)
                        if detected is None:
                            buffer_preroll(processed_audio)
                            continue
                        owner = ComponentLockOwner(
                            operation_id=f"voice-session-asr:{uuid4().hex}"
                        )
                        acquisition, candidate_lease = (
                            self._engine.component_locks.try_acquire_lease(
                                (ComponentLockRequirement(ComponentLockName.ASR),),
                                owner,
                            )
                        )
                        if candidate_lease is None:
                            self._engine._last_component_busy = acquisition.busy
                            self._emit_error(
                                RuntimeError(
                                    "ASR is busy; wake phrase was not accepted"
                                )
                            )
                            spotter.reset()
                            buffer_preroll(processed_audio)
                            continue
                        asr_lease = candidate_lease
                        if playback_active:
                            from ..core.listening import interrupt_voice_turn

                            interrupt_voice_turn(self._engine)
                        transcriber = self._get_transcriber()
                        with self._lock:
                            self._asr_lease = asr_lease
                            self._transcriber = transcriber
                        active_at = time.monotonic()
                        last_voice_at = active_at
                        last_partial_at = active_at
                        had_utterance = False
                        speech_started = False
                        silence_frames = 0
                        barge_in_samples = 0
                        barge_in_triggered = playback_active
                        chunks.clear()
                        if vad is not None:
                            vad.reset()
                        self._emit_state(VoiceSessionState.ACTIVE)

                    if self._state is not VoiceSessionState.ACTIVE:
                        continue

                    if vad is not None:
                        try:
                            voice_detected = vad.has_voice(processed_audio, sample_rate)
                        except (RuntimeError, AssertionError, ValueError):
                            vad.reset()
                            voice_detected = vc_input_has_voice(processed_audio)
                    else:
                        voice_detected = vc_input_has_voice(processed_audio)

                    captured_end = (
                        packet.captured_at + len(processed_audio) / sample_rate
                    )
                    assistant_turn_active = _assistant_turn_active(self._engine)
                    if assistant_turn_active and not barge_in_triggered:
                        if voice_detected:
                            barge_in_samples += len(processed_audio)
                        else:
                            barge_in_samples = 0
                        if barge_in_samples >= round(
                            sample_rate * _BARGE_IN_MINIMUM_SECONDS
                        ):
                            from ..core.listening import interrupt_voice_turn

                            interrupt_voice_turn(self._engine)
                            barge_in_triggered = True
                            barge_in_samples = 0
                    elif not assistant_turn_active:
                        barge_in_samples = 0
                        barge_in_triggered = False

                    if playback_active and assistant_turn_active and not speech_started:
                        buffer_preroll(processed_audio)
                        last_voice_at = time.monotonic()
                        if barge_in_triggered:
                            chunks.extend(preroll)
                            preroll.clear()
                            preroll_samples = 0
                            speech_started = True
                            silence_frames = 0
                            last_partial_at = captured_end
                        else:
                            continue
                        continue

                    if voice_detected:
                        if not speech_started:
                            chunks.extend(preroll)
                            preroll.clear()
                            preroll_samples = 0
                        speech_started = True
                        silence_frames = 0
                        last_voice_at = time.monotonic()
                    elif speech_started:
                        silence_frames += len(processed_audio)
                    else:
                        buffer_preroll(processed_audio)

                    if speech_started:
                        chunks.append(processed_audio)
                        if captured_end - last_partial_at >= 0.8:
                            self._queue_snapshot(
                                chunks,
                                final=False,
                                transcriber=transcriber,
                                sample_rate=sample_rate,
                                initial_prompt=(
                                    name_prompt if not had_utterance else None
                                ),
                                asr_queue=asr_queue,
                                asr_idle=asr_idle,
                                task_lock=task_lock,
                            )
                            last_partial_at = captured_end

                    if speech_started and silence_frames >= hangover_frames:
                        self._queue_snapshot(
                            chunks,
                            final=True,
                            transcriber=transcriber,
                            sample_rate=sample_rate,
                            initial_prompt=(name_prompt if not had_utterance else None),
                            asr_queue=asr_queue,
                            asr_idle=asr_idle,
                            task_lock=task_lock,
                        )
                        chunks.clear()
                        preroll.clear()
                        preroll_samples = 0
                        speech_started = False
                        silence_frames = 0
                        had_utterance = True
                        barge_in_samples = 0
                        barge_in_triggered = False
                        last_voice_at = time.monotonic()
                finally:
                    capture_queue.task_done()

            if (
                not self._discard_event.is_set()
                and speech_started
                and transcriber is not None
            ):
                self._queue_snapshot(
                    chunks,
                    final=True,
                    transcriber=transcriber,
                    sample_rate=sample_rate,
                    initial_prompt=(name_prompt if not had_utterance else None),
                    asr_queue=asr_queue,
                    asr_idle=asr_idle,
                    task_lock=task_lock,
                )
        finally:
            if asr_lease is not None:
                with self._lock:
                    self._asr_lease = asr_lease

    @staticmethod
    def _queue_snapshot(
        chunks: list[AudioChunk],
        *,
        final: bool,
        transcriber: Optional[WhisperTranscriber],
        sample_rate: int,
        initial_prompt: Optional[str],
        asr_queue: queue.Queue[_TranscriptionTask | None],
        asr_idle: threading.Event,
        task_lock: threading.Lock,
    ) -> None:
        """Enqueue the latest whole-utterance snapshot without stale partials."""
        if transcriber is None:
            return
        audio = (
            np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
            if chunks
            else np.zeros(0, dtype=np.float32)
        )
        task = _TranscriptionTask(
            audio.copy(), sample_rate, final, transcriber, initial_prompt
        )
        with task_lock:
            if final:
                while True:
                    try:
                        asr_queue.get_nowait()
                        asr_queue.task_done()
                    except queue.Empty:
                        break
            elif asr_queue.full():
                with contextlib.suppress(queue.Empty):
                    asr_queue.get_nowait()
                    asr_queue.task_done()
            asr_idle.clear()
            with contextlib.suppress(queue.Full):
                asr_queue.put_nowait(task)

    def _transcription_worker(
        self,
        asr_queue: queue.Queue[_TranscriptionTask | None],
        asr_idle: threading.Event,
        task_lock: threading.Lock,
    ) -> None:
        """Run every Whisper decode on one worker and route completed requests."""
        worker = threading.current_thread()
        try:
            while True:
                task = asr_queue.get()
                try:
                    if task is None:
                        return
                    error: Optional[Exception] = None
                    transcript = ""
                    try:
                        transcript = task.transcriber.transcribe(
                            task.audio,
                            task.sample_rate,
                            initial_prompt=task.initial_prompt,
                        )
                    except Exception as exc:
                        error = exc
                    if self._discard_event.is_set():
                        continue
                    if error is not None:
                        self._emit_error(error)
                        if task.final:
                            self._emit_complete("", error)
                    elif task.final:
                        self._emit_complete(transcript, None)
                        if transcript.strip():
                            try:
                                self._engine.think(transcript.strip())
                            except Exception as exc:
                                self._emit_error(exc)
                    elif transcript:
                        self._emit_partial(transcript)
                finally:
                    asr_queue.task_done()
                    with task_lock:
                        if asr_queue.empty():
                            asr_idle.set()
        finally:
            with self._lock:
                self._asr_threads.discard(worker)

    def _get_transcriber(self) -> WhisperTranscriber:
        """Create the configured Whisper decoder once for this active session."""
        settings = persona_config(self._engine.config)
        model_id = settings.get("speech_model_id")
        language = settings.get("speech_language")
        model_id = (
            model_id.strip() if isinstance(model_id, str) and model_id.strip() else None
        )
        language = (
            language.strip()
            if isinstance(language, str)
            and language.strip().lower() not in {"auto", ""}
            else None
        )
        return WhisperTranscriber(
            model_id or DEFAULT_PERSONA_SPEECH_MODEL_ID,
            language=language,
        )

    @staticmethod
    def _clear_transcription_queue(
        asr_queue: queue.Queue[_TranscriptionTask | None],
        task_lock: threading.Lock,
        asr_idle: threading.Event,
    ) -> None:
        """Discard queued audio snapshots during cancel without racing the worker."""
        with task_lock:
            while True:
                try:
                    asr_queue.get_nowait()
                    asr_queue.task_done()
                except queue.Empty:
                    break
            asr_idle.set()

    def _emit_state(self, state: VoiceSessionState) -> None:
        """Store and publish a state change without exposing callback failures."""
        with self._lock:
            if (
                state
                not in {
                    VoiceSessionState.STOPPING,
                    VoiceSessionState.OFF,
                    VoiceSessionState.ERROR,
                }
                and self._stop_event.is_set()
            ):
                return
            if self._state is not VoiceSessionState.ERROR:
                self._state = state
            callback = self._on_state
        if callback is not None:
            with contextlib.suppress(Exception):
                callback(state.value)

    def _emit_partial(self, transcript: str) -> None:
        """Publish one partial transcript on the ASR worker thread."""
        with self._lock:
            callback = self._on_partial
        if callback is not None:
            with contextlib.suppress(Exception):
                callback(transcript)

    def _emit_complete(
        self,
        transcript: str,
        error: Optional[Exception],
    ) -> None:
        """Publish one final transcript on the ASR worker thread."""
        with self._lock:
            callback = self._on_complete
        if callback is not None:
            with contextlib.suppress(Exception):
                callback(transcript, error)

    def _emit_error(self, error: Exception) -> None:
        """Publish one error and retain it for status inspection."""
        with self._lock:
            self._last_error = error
            callback = self._on_error
        with contextlib.suppress(Exception):
            self._engine.log(f"Voice session error: {error}", "warning")
        if callback is not None:
            with contextlib.suppress(Exception):
                callback(error)


def _whisper_name_hint(engine: Celune, wake_word: str) -> str:
    """Prefer the pack alias for Whisper spelling, then fall back to full name."""
    preferred_alias = pack_preferred_alias().strip()
    if preferred_alias:
        return preferred_alias

    persona = getattr(engine, "current_character_persona", None)
    identity = getattr(persona, "identity", None)
    candidates = (
        getattr(identity, "name", None),
        getattr(engine, "current_character", None),
        wake_word,
    )
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return DEFAULT_WAKE_WORD


def default_wake_word(engine: Celune) -> str:
    """Choose the selected CECHAR name or the legacy fallback wake word."""
    persona = getattr(engine, "current_character_persona", None)
    identity = getattr(persona, "identity", None)
    candidates = (
        getattr(identity, "name", None),
        getattr(engine, "current_character", None),
    )
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        try:
            return wake_phrases(candidate, ())[0]
        except ValueError:
            continue
    return DEFAULT_WAKE_WORD


def _speech_end_delay_seconds(engine: Celune) -> float:
    """Return the configured silence extension for Persona endpointing."""
    configured = persona_config(engine.config).get("speech_end_delay_seconds")
    if (
        isinstance(configured, (int, float))
        and not isinstance(configured, bool)
        and configured >= 0
    ):
        return float(configured)
    return PERSONA_SPEECH_END_DELAY_SECONDS
