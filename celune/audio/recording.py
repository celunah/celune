# SPDX-License-Identifier: Apache-2.0
"""Engine-owned push-to-talk recording and Persona transcription lifecycle."""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from uuid import uuid4
from dataclasses import dataclass
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import numpy as np
import sounddevice as sd

from .duplex import DuplexAudioProcessor
from .reference import (
    PlaybackReferenceAligner,
    PlaybackReferenceFrame,
    PlaybackReferenceTap,
)
from ..config import resolve_audio_device_with_info
from ..core.concurrency import ComponentLockLease
from ..persona.asr import (
    PERSONA_SPEECH_END_DELAY_SECONDS,
    PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS,
    WhisperTranscriber,
)
from ..registry.asr import DEFAULT_PERSONA_SPEECH_MODEL_ID
from ..persona.impl import persona_config, persona_enabled, persona_talkback_enabled
from ..typing.aliases import AudioChunk
from ..typing.config import AudioDeviceInfo, AudioDeviceInfoValue
from ..typing.locks import (
    ComponentLockName,
    ComponentLockOwner,
    ComponentLockRequirement,
)
from ..vc import (
    LiveVoiceActivityDetector,
    create_live_voice_activity_detector,
    vc_input_has_voice,
    vc_vad_hangover_frames,
)

if TYPE_CHECKING:
    from ..celune import Celune
    from ..typing.persona import WhisperLoadedModel

TranscriptCallback = Callable[[str], None]
TranscriptionCallback = Callable[[str, Optional[Exception]], None]
RecordingErrorCallback = Callable[[Exception], None]
RecordingStoppingCallback = Callable[[], None]
RecordingItem = tuple[AudioChunk, bool]


@dataclass(frozen=True)
class _CapturePacket:
    """One copied microphone block with its host-clock capture time."""

    audio: AudioChunk
    captured_at: float
    discontinuity_before: bool


class PersonaRecorder:
    """Capture one Persona utterance and transcribe it off the audio callback."""

    def __init__(self, engine: Celune) -> None:
        """Bind recording state to one engine's configuration and resource locks."""
        self._engine = engine
        self._lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._recording_queue: Optional[queue.Queue[RecordingItem]] = None
        self._capture_queue: Optional[queue.Queue[_CapturePacket | None]] = None
        self._worker: Optional[threading.Thread] = None
        self._capture_worker: Optional[threading.Thread] = None
        self._vad: Optional[LiveVoiceActivityDetector] = None
        self._component_lease: Optional[ComponentLockLease] = None
        self._reference_tap: Optional[PlaybackReferenceTap] = None
        self._reference_queue: Optional[queue.Queue[PlaybackReferenceFrame]] = None
        self._capture_discontinuity_pending = False
        self._transcriber: Optional[WhisperTranscriber] = None
        self._chunks: list[AudioChunk] = []
        self._sample_rate = 0
        self._silence_frames = 0
        self._speech_started = False
        self._stop_requested = False
        self._cancelled = False
        self._last_partial_at = 0.0
        self._on_partial: Optional[TranscriptCallback] = None
        self._on_complete: Optional[TranscriptionCallback] = None
        self._on_error: Optional[RecordingErrorCallback] = None
        self._on_stopping: Optional[RecordingStoppingCallback] = None

    @property
    def active(self) -> bool:
        """Return whether this recorder still owns an input stream."""
        with self._lock:
            return self._stream is not None

    @property
    def stopping(self) -> bool:
        """Return whether a final transcription has been queued."""
        with self._lock:
            return self._stop_requested

    @property
    def loaded_model(self) -> Optional[WhisperLoadedModel]:
        """Return the engine-owned Whisper model when it is loaded."""
        transcriber = self._transcriber
        return transcriber.loaded_model if transcriber is not None else None

    def start(
        self,
        on_partial: Optional[TranscriptCallback] = None,
        on_complete: Optional[TranscriptionCallback] = None,
        on_error: Optional[RecordingErrorCallback] = None,
        on_stopping: Optional[RecordingStoppingCallback] = None,
    ) -> bool:
        """Start microphone capture without processing audio in its callback."""
        with self._lock:
            if self._stream is not None:
                return True

        engine = self._engine
        if (
            engine.exit_requested
            or engine.sleeping
            or engine.input_mode != "text_to_speech"
            or not engine.persona_ready
            or not persona_enabled(engine.config)
            or not persona_talkback_enabled(engine.config)
        ):
            return False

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
        sample_rate = _device_scalar_int(device_info.get("default_samplerate"), 48000)
        if sample_rate <= 0:
            sample_rate = 48000

        owner = ComponentLockOwner(operation_id=f"persona-recording:{uuid4().hex}")
        acquisition, lease = engine.component_locks.try_acquire_lease(
            (
                ComponentLockRequirement(ComponentLockName.MICROPHONE),
                ComponentLockRequirement(ComponentLockName.ASR),
            ),
            owner,
        )
        if lease is None:
            engine._last_component_busy = acquisition.busy
            return False

        channel_count = 2 if channels >= 2 else 1
        hangover_frames = vc_vad_hangover_frames(sample_rate) + int(
            sample_rate * _speech_end_delay_seconds(engine)
        )
        vad: Optional[LiveVoiceActivityDetector] = None
        recording_queue: queue.Queue[RecordingItem] = queue.Queue(maxsize=1)
        capture_queue: queue.Queue[_CapturePacket | None] = queue.Queue(maxsize=16)
        recording_started_at = time.monotonic()
        reference_tap = getattr(engine, "playback_reference_tap", None)
        reference_queue: Optional[queue.Queue[PlaybackReferenceFrame]] = None
        reference_aligner: Optional[PlaybackReferenceAligner] = None
        duplex_processor: Optional[DuplexAudioProcessor] = None

        if isinstance(reference_tap, PlaybackReferenceTap):
            try:
                duplex_processor = DuplexAudioProcessor(
                    sample_rate=sample_rate,
                    channels=channel_count,
                )
            except RuntimeError as error:
                if "optional 'duplex-voice' extra" not in str(error):
                    lease.release()
                    raise
            except Exception:
                lease.release()
                raise
            else:
                try:
                    reference_queue = reference_tap.subscribe()
                    reference_aligner = PlaybackReferenceAligner(reference_queue)
                except Exception:
                    if reference_queue is not None:
                        reference_tap.unsubscribe(reference_queue)
                    lease.release()
                    raise

        def callback(
            indata: np.ndarray,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            callback_at = time.monotonic()
            callback_audio = np.asarray(indata, dtype=np.float32).copy()
            captured_at = _capture_monotonic_time(
                time_info,
                callback_at,
                len(callback_audio),
                sample_rate,
            )
            input_overflow = bool(getattr(status, "input_overflow", False))
            del frames

            with self._lock:
                if self._stream is None or self._stop_requested:
                    return
                pending_discontinuity = (
                    self._capture_discontinuity_pending or input_overflow
                )
                self._capture_discontinuity_pending = False
                packet = _CapturePacket(
                    callback_audio,
                    captured_at,
                    pending_discontinuity,
                )
                try:
                    capture_queue.put_nowait(packet)
                except queue.Full:
                    with contextlib.suppress(queue.Empty):
                        capture_queue.get_nowait()
                        capture_queue.task_done()
                    packet = _CapturePacket(callback_audio, captured_at, True)
                    try:
                        capture_queue.put_nowait(packet)
                    except queue.Full:
                        self._capture_discontinuity_pending = True

        stream: Optional[sd.InputStream] = None
        worker: Optional[threading.Thread] = None
        capture_worker: Optional[threading.Thread] = None
        with self._lock:
            self._recording_queue = recording_queue
            self._capture_queue = capture_queue
            self._component_lease = lease
            self._reference_tap = reference_tap if reference_queue is not None else None
            self._reference_queue = reference_queue
            self._capture_discontinuity_pending = False
            self._chunks = []
            self._sample_rate = sample_rate
            self._silence_frames = 0
            self._speech_started = False
            self._stop_requested = False
            self._cancelled = False
            self._last_partial_at = recording_started_at
            self._on_partial = on_partial
            self._on_complete = on_complete
            self._on_error = on_error
            self._on_stopping = on_stopping

        try:
            vad = create_live_voice_activity_detector()
            transcriber = self._get_transcriber()
            capture_worker = threading.Thread(
                target=self._process_capture_worker,
                args=(
                    capture_queue,
                    vad,
                    duplex_processor,
                    reference_aligner,
                    sample_rate,
                    channel_count,
                    recording_started_at,
                    hangover_frames,
                ),
                daemon=True,
                name="celune-persona-audio",
            )
            worker = threading.Thread(
                target=self._transcribe_worker,
                args=(recording_queue, transcriber),
                daemon=True,
                name="celune-persona-recorder",
            )
            with self._lock:
                self._worker = worker
                self._capture_worker = capture_worker
                self._vad = vad
                if self._cancelled:
                    raise RuntimeError("Persona recording was cancelled during startup")
            stream = sd.InputStream(
                samplerate=sample_rate,
                channels=channel_count,
                dtype="float32",
                latency="low",
                callback=callback,
                device=input_device,
            )
            with self._lock:
                if self._cancelled:
                    raise RuntimeError("Persona recording was cancelled during startup")
                self._stream = stream
            stream.start()
            with self._lock:
                if self._cancelled or self._stream is not stream:
                    raise RuntimeError("Persona recording was cancelled during startup")
                capture_worker.start()
                worker.start()
        except Exception:
            self._finish_start_failure(
                stream,
                vad,
                lease,
                capture_queue,
                capture_worker,
                reference_tap,
                reference_queue,
            )
            raise
        return True

    def stop(self) -> bool:
        """Drain queued microphone frames before final transcription."""
        with self._lock:
            if self._stream is None:
                return False
            if self._stop_requested:
                return True
            self._stop_requested = True
            capture_queue = self._capture_queue
            if capture_queue is not None:
                try:
                    capture_queue.put_nowait(None)
                except queue.Full:
                    with contextlib.suppress(queue.Empty):
                        capture_queue.get_nowait()
                        capture_queue.task_done()
                    self._capture_discontinuity_pending = True
                    with contextlib.suppress(queue.Full):
                        capture_queue.put_nowait(None)
        return True

    def cancel(self) -> None:
        """Discard the current utterance and close its input stream idempotently."""
        with self._lock:
            stream = self._stream
            capture_queue = self._capture_queue
            capture_worker = self._capture_worker
            recording_queue = self._recording_queue
            worker = self._worker
            if (
                stream is None
                and capture_worker is None
                and worker is None
                and recording_queue is None
            ):
                return
            self._cancelled = True
            self._stop_requested = True
            if capture_queue is not None:
                while True:
                    try:
                        capture_queue.get_nowait()
                        capture_queue.task_done()
                    except queue.Empty:
                        break
                with contextlib.suppress(queue.Full):
                    capture_queue.put_nowait(None)

        _shutdown_stream(stream)
        if (
            capture_worker is not None
            and capture_worker is not threading.current_thread()
            and capture_worker.is_alive()
        ):
            capture_worker.join(timeout=2.0)

        if recording_queue is not None:
            while True:
                try:
                    recording_queue.get_nowait()
                except queue.Empty:
                    break
            with contextlib.suppress(queue.Full):
                recording_queue.put_nowait((np.zeros(0, dtype=np.float32), True))
        if (
            worker is not None
            and worker is not threading.current_thread()
            and worker.is_alive()
        ):
            worker.join(timeout=2.0)

    def _get_transcriber(self) -> WhisperTranscriber:
        """Reuse the engine-owned transcriber unless its configured model changed."""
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
        configured_model_id = model_id or DEFAULT_PERSONA_SPEECH_MODEL_ID
        transcriber = self._transcriber
        if (
            transcriber is None
            or transcriber.model_id != configured_model_id
            or transcriber.language != language
        ):
            if transcriber is not None:
                with contextlib.suppress(Exception):
                    transcriber.unload()
            transcriber = WhisperTranscriber(
                configured_model_id,
                language=language,
            )
            self._transcriber = transcriber
        return transcriber

    def _queue_snapshot_locked(self, final: bool) -> None:
        """Queue the newest audio snapshot and discard stale partial snapshots."""
        recording_queue = self._recording_queue
        if recording_queue is None:
            return
        audio = (
            np.concatenate(self._chunks, axis=0).astype(np.float32, copy=False)
            if self._chunks
            else np.zeros(0, dtype=np.float32)
        )
        item = (audio.copy(), final)
        if final:
            while True:
                try:
                    recording_queue.get_nowait()
                except queue.Empty:
                    break
            recording_queue.put_nowait(item)
            return
        try:
            recording_queue.put_nowait(item)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                recording_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                recording_queue.put_nowait(item)

    def _process_capture_worker(
        self,
        capture_queue: queue.Queue[_CapturePacket | None],
        vad: Optional[LiveVoiceActivityDetector],
        duplex_processor: Optional[DuplexAudioProcessor],
        reference_aligner: Optional[PlaybackReferenceAligner],
        sample_rate: int,
        channels: int,
        recording_started_at: float,
        hangover_frames: int,
    ) -> None:
        """Align render audio, process microphone frames, then endpoint speech."""
        final_queued = False
        try:
            while True:
                packet = capture_queue.get()
                try:
                    if packet is None:
                        break
                    with self._lock:
                        if self._cancelled:
                            return
                        capture_gap = (
                            packet.discontinuity_before
                            or self._capture_discontinuity_pending
                        )
                        self._capture_discontinuity_pending = False

                    processed_audio = packet.audio
                    if duplex_processor is not None and reference_aligner is not None:
                        far_audio, reference_gap = reference_aligner.align(
                            packet.captured_at,
                            len(packet.audio),
                            sample_rate,
                            channels,
                        )
                        try:
                            if capture_gap or reference_gap:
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
                    with self._lock:
                        if self._cancelled:
                            return
                        if voice_detected:
                            self._speech_started = True
                            self._silence_frames = 0
                        elif self._speech_started:
                            self._silence_frames += len(processed_audio)

                        if self._speech_started:
                            self._chunks.append(processed_audio)
                            if captured_end - self._last_partial_at >= 0.8:
                                self._queue_snapshot_locked(final=False)
                                self._last_partial_at = captured_end

                        if (
                            self._speech_started
                            and self._silence_frames >= hangover_frames
                        ) or (
                            not self._speech_started
                            and captured_end - recording_started_at
                            >= PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS
                        ):
                            self._stop_requested = True
                            self._queue_snapshot_locked(final=True)
                            final_queued = True
                            break
                finally:
                    capture_queue.task_done()
        except Exception as error:
            with self._lock:
                cancelled = self._cancelled
                on_error = self._on_error
            if not cancelled and on_error is not None:
                with contextlib.suppress(Exception):
                    on_error(error)
        finally:
            with self._lock:
                if not self._cancelled and not final_queued:
                    self._stop_requested = True
                    self._queue_snapshot_locked(final=True)

    def _transcribe_worker(
        self,
        recording_queue: queue.Queue[RecordingItem],
        transcriber: WhisperTranscriber,
    ) -> None:
        """Transcribe bounded snapshots away from the sounddevice callback."""
        partial_error_reported = False
        completion: Optional[
            tuple[Optional[TranscriptionCallback], str, Optional[Exception]]
        ] = None
        cancelled = False
        try:
            while True:
                audio, final = recording_queue.get()
                with self._lock:
                    if self._cancelled:
                        return
                    sample_rate = self._sample_rate
                    on_partial = self._on_partial
                    on_complete = self._on_complete
                    on_error = self._on_error
                    on_stopping = self._on_stopping

                if final and on_stopping is not None:
                    with contextlib.suppress(Exception):
                        on_stopping()

                transcript = ""
                error: Optional[Exception] = None
                if audio.size:
                    try:
                        transcript = transcriber.transcribe(audio, sample_rate)
                    except Exception as exc:
                        error = exc

                with self._lock:
                    if self._cancelled:
                        return

                if not final:
                    if error is not None and not partial_error_reported:
                        partial_error_reported = True
                        if on_error is not None:
                            with contextlib.suppress(Exception):
                                on_error(error)
                    if transcript and on_partial is not None:
                        with contextlib.suppress(Exception):
                            on_partial(transcript)
                    continue

                completion = (on_complete, transcript, error)
                break
        finally:
            cancelled = self._finish()

        if completion is not None and not cancelled:
            on_complete, transcript, error = completion
            if on_complete is not None:
                with contextlib.suppress(Exception):
                    on_complete(transcript, error)

    def _finish_start_failure(
        self,
        stream: Optional[sd.InputStream],
        vad: Optional[LiveVoiceActivityDetector],
        lease: ComponentLockLease,
        capture_queue: queue.Queue[_CapturePacket | None],
        capture_worker: Optional[threading.Thread],
        reference_tap: Optional[PlaybackReferenceTap],
        reference_queue: Optional[queue.Queue[PlaybackReferenceFrame]],
    ) -> None:
        """Release all partially initialized capture resources after startup fails."""
        with self._lock:
            if self._stream is stream:
                self._stream = None
            self._recording_queue = None
            self._capture_queue = None
            self._worker = None
            self._capture_worker = None
            self._vad = None
            self._component_lease = None
            self._reference_tap = None
            self._reference_queue = None
            self._capture_discontinuity_pending = False
            self._chunks = []
            self._stop_requested = False
            self._cancelled = False
            self._on_partial = None
            self._on_complete = None
            self._on_error = None
            self._on_stopping = None
        _shutdown_stream(stream)
        while True:
            try:
                capture_queue.get_nowait()
                capture_queue.task_done()
            except queue.Empty:
                break
        with contextlib.suppress(queue.Full):
            capture_queue.put_nowait(None)
        if capture_worker is not None and capture_worker.is_alive():
            capture_worker.join(timeout=2.0)
        if reference_tap is not None and reference_queue is not None:
            reference_tap.unsubscribe(reference_queue)
        _close_vad(vad)
        lease.release()

    def _finish(self) -> bool:
        """Release session resources and return whether cancellation won."""
        with self._lock:
            stream = self._stream
            vad = self._vad
            lease = self._component_lease
            transcriber = self._transcriber
            capture_queue = self._capture_queue
            capture_worker = self._capture_worker
            reference_tap = self._reference_tap
            reference_queue = self._reference_queue
            self._stream = None
            self._recording_queue = None
            self._capture_queue = None
            self._worker = None
            self._capture_worker = None
            self._vad = None
            self._component_lease = None
            self._reference_tap = None
            self._reference_queue = None
            self._capture_discontinuity_pending = False
            self._chunks = []
            self._sample_rate = 0
            self._silence_frames = 0
            self._speech_started = False
            self._stop_requested = False
            cancelled = self._cancelled
            self._cancelled = False
            self._on_partial = None
            self._on_complete = None
            self._on_error = None
            self._on_stopping = None

        _shutdown_stream(stream)
        if capture_queue is not None:
            with contextlib.suppress(queue.Full):
                capture_queue.put_nowait(None)
        if (
            capture_worker is not None
            and capture_worker is not threading.current_thread()
            and capture_worker.is_alive()
        ):
            capture_worker.join(timeout=2.0)
        if reference_tap is not None and reference_queue is not None:
            reference_tap.unsubscribe(reference_queue)
        _close_vad(vad)
        if transcriber is not None:
            with contextlib.suppress(Exception):
                transcriber.unload()
        if lease is not None:
            lease.release()
        return cancelled


def _capture_monotonic_time(
    time_info: object,
    callback_at: float,
    frame_count: int,
    sample_rate: int,
) -> float:
    """Map PortAudio's ADC timestamp onto the process monotonic clock."""
    input_time = getattr(time_info, "inputBufferAdcTime", None)
    current_time = getattr(time_info, "currentTime", None)
    if isinstance(input_time, (int, float)) and isinstance(current_time, (int, float)):
        buffer_age = float(current_time) - float(input_time)
        if 0.0 <= buffer_age < 10.0:
            return callback_at - buffer_age
    return callback_at - max(0, frame_count) / sample_rate


def _device_scalar_int(value: Optional[AudioDeviceInfoValue], default: int) -> int:
    """Return one sounddevice metadata value as an integer when possible."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        try:
            return int(value)
        except (ValueError, OverflowError):
            return default
    return default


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


def _shutdown_stream(stream: Optional[sd.InputStream]) -> None:
    """Stop and close one microphone stream without leaking teardown failures."""
    if stream is None:
        return
    with contextlib.suppress(Exception):
        stream.stop()
    with contextlib.suppress(Exception):
        stream.close()


def _close_vad(vad: Optional[LiveVoiceActivityDetector]) -> None:
    """Close one optional streaming VAD worker."""
    if vad is not None:
        with contextlib.suppress(Exception):
            vad.close()
