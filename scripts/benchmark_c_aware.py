# SPDX-License-Identifier: Apache-2.0
"""Measure Celune's full conversational voice path through a local virtual cable.

The hardware suite exercises wake detection, Whisper transcription, Persona
response generation, TTS playback, and multi-turn context using configured
models and an explicitly selected VB-Audio Cable input/output pair.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, cast

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import correlate, correlation_lags, resample_poly

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from celune.audio.duplex import DuplexAudioProcessor
    from celune.audio.session import (
        VoiceSession,
        VoiceSessionState,
        default_wake_word,
    )
    from celune.audio.wake import SherpaWakeWordSpotter, ensure_wake_model, wake_phrases
    from celune.celune import Celune
    from celune.paths import config_path
    from celune.persona.impl import (
        persona_enabled,
        persona_model_id,
        persona_talkback_enabled,
    )
    from celune.registry import get_model_metadata
    from celune.registry.asr import KWS_WAKE_MODEL_ID
    from celune.registry.consent import consent_status
    from celune.typing.aliases import LogLevel
    from celune.typing.common import Config, JSON, JSONSerializable
except ModuleNotFoundError as error:
    if error.name is None or not error.name.startswith("celune"):
        raise
    sys.path.insert(0, str(_PROJECT_ROOT))
    from celune.audio.duplex import DuplexAudioProcessor
    from celune.audio.session import (
        VoiceSession,
        VoiceSessionState,
        default_wake_word,
    )
    from celune.audio.wake import SherpaWakeWordSpotter, ensure_wake_model, wake_phrases
    from celune.celune import Celune
    from celune.paths import config_path
    from celune.persona.impl import (
        persona_enabled,
        persona_model_id,
        persona_talkback_enabled,
    )
    from celune.registry import get_model_metadata
    from celune.registry.asr import KWS_WAKE_MODEL_ID
    from celune.registry.consent import consent_status
    from celune.typing.aliases import LogLevel
    from celune.typing.common import Config, JSON, JSONSerializable

_FIXTURE_PATH = _PROJECT_ROOT / "benchmarks" / "c_aware" / "fixtures.json"
_DEFAULT_RAW_PATH = _PROJECT_ROOT / "C-Aware-Benchmark.raw.json"
_DEFAULT_SUMMARY_PATH = _PROJECT_ROOT / "C-Aware-Benchmark.summary.json"
_SAMPLE_RATE = 48_000
_FRAME_SAMPLES = _SAMPLE_RATE // 100
_PRE_ROLL_SECONDS = 0.25
_POST_ROLL_SECONDS = 0.5
_ASR_MODEL_ID = "openai/whisper-large-v3-turbo"
_SELF_ECHO_TEXT = "The evening river is quiet, and the sky is clear."
_BARGE_IN_TEXT = (
    "The evening sky is clear. I can describe the stars, the quiet river, and "
    "the path winding through the garden. There is no hurry, and we can listen "
    "together while the night settles over the hills."
)


class SpeechLog:
    """Capture timing milestones emitted by one Celune speech request."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: JSON = {}
        self._diagnostics: list[JSONSerializable] = []
        self.playback_done = threading.Event()
        self.first_playback = threading.Event()
        self.generation_done = threading.Event()

    def reset(self) -> None:
        """Clear measurements before submitting a speech request."""
        with self._lock:
            self._current = {}
        self.playback_done.clear()
        self.first_playback.clear()
        self.generation_done.clear()

    def __call__(
        self,
        msg: str,
        severity: str = "info",
        *,
        loglevel: LogLevel = "info",
    ) -> None:
        """Store timing events while allowing ordinary Celune logs through."""
        now = time.perf_counter()
        if severity in {"warning", "error"}:
            with self._lock:
                self._diagnostics.append({"severity": severity, "message": msg})
        if msg.startswith("TTFC "):
            value = _number_before_suffix(msg, "ms")
            if value is not None:
                with self._lock:
                    self._current["ttfc_ms"] = value
        elif msg.startswith("TTFP "):
            value = _number_before_suffix(msg, "s")
            if value is not None:
                with self._lock:
                    self._current["ttfp_seconds"] = value
                    self._current["ttfp_at"] = now
                self.first_playback.set()
        elif loglevel == "debug" and msg.startswith("[PIPELINE_TIMING] "):
            try:
                timing = json.loads(msg.removeprefix("[PIPELINE_TIMING] "))
            except json.JSONDecodeError:
                return
            if isinstance(timing, dict):
                with self._lock:
                    self._current["pipeline_timing_ms"] = cast(JSONSerializable, timing)
        elif msg == "[GEN] done":
            with self._lock:
                self._current["generation_done_at"] = now
            self.generation_done.set()
        elif msg.startswith("[QUEUE] playback done"):
            with self._lock:
                self._current["playback_done_at"] = now
            self.playback_done.set()

    def snapshot(self) -> JSON:
        """Return the active request's timing values."""
        with self._lock:
            return dict(self._current)

    def diagnostics(self) -> list[JSONSerializable]:
        """Return warnings and errors emitted during the benchmark."""
        with self._lock:
            return list(self._diagnostics)


def _number_before_suffix(message: str, suffix: str) -> Optional[float]:
    """Parse a number and its expected suffix from a Celune timing log."""
    fields = message.split()
    if len(fields) != 2 or not fields[1].endswith(suffix):
        return None
    try:
        return float(fields[1][: -len(suffix)])
    except ValueError:
        return None


class DigitalCapture:
    """Collect one channel from a real virtual-cable input stream."""

    def __init__(self, device: int) -> None:
        self.device = device
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._first_signal_at: Optional[float] = None
        self._overflows = 0
        self.stream: Optional[sd.InputStream] = None

    def start(self) -> None:
        """Open the cable input at Celune's required 48 kHz rate."""
        self.stream = sd.InputStream(
            samplerate=_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            latency="low",
            device=self.device,
            callback=self._callback,
        )
        self.stream.start()

    def _callback(
        self,
        audio: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        """Record callback audio and its first audible timestamp."""
        del frames, time_info
        chunk = np.asarray(audio, dtype=np.float32).copy()
        now = time.perf_counter()
        peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
        with self._lock:
            self._frames.append(chunk)
            if getattr(status, "input_overflow", False):
                self._overflows += 1
            if peak >= 0.001 and self._first_signal_at is None:
                self._first_signal_at = now

    def clear(self) -> None:
        """Discard previous samples before a new speech request."""
        with self._lock:
            self._frames.clear()
            self._first_signal_at = None

    def snapshot(self) -> tuple[np.ndarray, Optional[float], int]:
        """Return collected mono audio, first signal time, and overflow count."""
        with self._lock:
            frames = list(self._frames)
            first_signal_at = self._first_signal_at
            overflows = self._overflows
        if not frames:
            return np.zeros(0, dtype=np.float32), first_signal_at, overflows
        return (
            np.asarray(np.concatenate(frames, axis=0).reshape(-1), dtype=np.float32),
            first_signal_at,
            overflows,
        )

    def close(self) -> None:
        """Close the virtual-cable capture stream."""
        stream = self.stream
        self.stream = None
        if stream is None:
            return
        with contextlib.suppress(sd.PortAudioError):
            stream.stop()
        stream.close()


class SessionProbe:
    """Record callback and bounded-queue loss while a voice session is live."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.callback_count = 0
        self.callback_samples = 0
        self.input_overflows = 0
        self.non_silent_callbacks = 0
        self.peak = 0.0
        self.capture_queue_full = 0
        self.asr_queue_full = 0

    def reset_signal(self) -> None:
        """Reset only signal activity fields between session trials."""
        with self._lock:
            self.callback_count = 0
            self.callback_samples = 0
            self.input_overflows = 0
            self.non_silent_callbacks = 0
            self.peak = 0.0

    def stream_factory(self, **kwargs: object) -> sd.InputStream:
        """Wrap the production stream callback without changing its audio path."""
        callback = cast(
            Optional[Callable[..., None]],
            kwargs.get("callback"),
        )
        if callback is None:
            raise ValueError("voice-session stream has no callback")

        def observe(
            audio: np.ndarray,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            """Count device callback status, then invoke the production callback."""
            values = np.asarray(audio, dtype=np.float32)
            peak = float(np.max(np.abs(values))) if values.size else 0.0
            with self._lock:
                self.callback_count += 1
                self.callback_samples += len(values)
                self.input_overflows += int(getattr(status, "input_overflow", False))
                self.non_silent_callbacks += int(peak >= 0.001)
                self.peak = max(self.peak, peak)
            callback(audio, frames, time_info, status)

        stream_options = dict(kwargs)
        stream_options["callback"] = observe
        return sd.InputStream(**stream_options)

    def queue_full(self, maxsize: int) -> None:
        """Count overflow in the production capture or ASR queue."""
        with self._lock:
            if maxsize == 16:
                self.capture_queue_full += 1
            elif maxsize == 1:
                self.asr_queue_full += 1

    def snapshot(self) -> JSON:
        """Return the current stream and queue counters."""
        with self._lock:
            return {
                "input_callbacks": self.callback_count,
                "input_samples": self.callback_samples,
                "portaudio_input_overflows": self.input_overflows,
                "non_silent_callbacks": self.non_silent_callbacks,
                "input_peak": self.peak,
                "capture_queue_full_events": self.capture_queue_full,
                "asr_queue_full_events": self.asr_queue_full,
            }


class _TrackedQueue(queue.Queue[object]):
    """Count queue-full exceptions in the instrumented voice-session module."""

    def __init__(self, maxsize: int, probe: SessionProbe) -> None:
        super().__init__(maxsize=maxsize)
        self._probe = probe

    def put_nowait(self, item: object) -> None:
        """Count a full queue before preserving the standard exception."""
        try:
            super().put_nowait(item)
        except queue.Full:
            self._probe.queue_full(self.maxsize)
            raise


class QueueInstrumentation:
    """Temporarily inject counted standard queues into VoiceSession only."""

    def __init__(self, probe: SessionProbe) -> None:
        self.probe = probe
        self.original: Optional[object] = None

    def install(self) -> None:
        """Replace the session module's queue namespace in this process."""
        import celune.audio.session as session_module

        self.original = session_module.queue
        probe = self.probe

        def tracked_queue(maxsize: int = 0) -> _TrackedQueue:
            return _TrackedQueue(maxsize, probe)

        session_module.__dict__["queue"] = SimpleNamespace(
            Queue=tracked_queue,
            Empty=queue.Empty,
            Full=queue.Full,
        )

    def restore(self) -> None:
        """Restore the unmodified standard queue module."""
        if self.original is None:
            return
        import celune.audio.session as session_module

        session_module.__dict__["queue"] = self.original
        self.original = None


def _write_json(path: Path, payload: JSON) -> None:
    """Atomically checkpoint one UTF-8 JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one local fixture file."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _package_version(package: str) -> Optional[str]:
    """Return a package version without importing its inference runtime."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _model_record(model_id: str) -> JSON:
    """Record the pinned revision and exact consent state for one model."""
    metadata = get_model_metadata(model_id)
    if metadata is None:
        return {"model_id": model_id, "metadata_available": False}
    acknowledged = consent_status(metadata) if metadata.requires_consent else None
    consent_state = (
        "not_required"
        if not metadata.requires_consent
        else "acknowledged"
        if acknowledged
        else "missing"
    )
    return {
        "model_id": metadata.model_id,
        "revision": metadata.revision,
        "license_id": metadata.license_id,
        "requires_consent": metadata.requires_consent,
        "consent_acknowledged": acknowledged,
        "consent_state": consent_state,
        "metadata_available": True,
    }


def _device_record(device_index: int, direction: str) -> JSON:
    """Describe one selected audio device and its host API."""
    info = sd.query_devices(device_index)
    host = sd.query_hostapis(int(info["hostapi"]))
    channel_key = (
        "max_input_channels" if direction == "input" else "max_output_channels"
    )
    return {
        "index": device_index,
        "name": str(info["name"]),
        "host_api": str(host["name"]),
        "max_channels": int(info[channel_key]),
        "default_sample_rate": float(info["default_samplerate"]),
    }


def _resolve_cable_pair(
    capture_device: Optional[int],
    playback_device: Optional[int],
    cable: str,
) -> tuple[int, int]:
    """Find a matching VB-Audio cable pair without falling back to speakers."""
    if capture_device is not None and playback_device is not None:
        return capture_device, playback_device

    capture_token = f"cable-{cable} output".casefold()
    playback_token = f"cable-{cable} input".casefold()
    capture_matches: list[int] = []
    playback_matches: list[int] = []
    devices = sd.query_devices()
    for index, info in enumerate(devices):
        name = str(info["name"]).casefold()
        host = str(sd.query_hostapis(int(info["hostapi"]))["name"]).casefold()
        if "wasapi" not in host:
            continue
        if capture_token in name and int(info["max_input_channels"]) > 0:
            capture_matches.append(index)
        if playback_token in name and int(info["max_output_channels"]) > 0:
            playback_matches.append(index)
    if capture_device is None:
        if not capture_matches:
            raise RuntimeError(
                f"no WASAPI VB-Audio Cable {cable} capture device was found"
            )
        capture_device = capture_matches[0]
    if playback_device is None:
        if not playback_matches:
            raise RuntimeError(
                f"no WASAPI VB-Audio Cable {cable} playback device was found"
            )
        playback_device = playback_matches[0]
    return capture_device, playback_device


def _audio_loopback(capture_device: int, playback_device: int) -> JSON:
    """Verify the selected virtual cable with a deterministic 997 Hz probe."""
    phase = np.arange(_SAMPLE_RATE, dtype=np.float32) / np.float32(_SAMPLE_RATE)
    source = np.asarray(
        (0.2 * np.sin(2.0 * math.pi * 997.0 * phase))[:, np.newaxis],
        dtype=np.float32,
    )
    captured = sd.playrec(
        source,
        samplerate=_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=(capture_device, playback_device),
        blocking=True,
        latency="low",
    )
    mono = np.asarray(captured[:, 0], dtype=np.float32)[4800:-4800]
    source_mono = source[4800:-4800, 0]
    source_rms = _rms(source_mono)
    capture_rms = _rms(mono)
    return {
        "sample_rate": _SAMPLE_RATE,
        "duration_seconds": 1.0,
        "source_rms": source_rms,
        "capture_rms": capture_rms,
        "capture_peak": float(np.max(np.abs(mono))) if mono.size else 0.0,
        "rms_error_db": 20.0
        * math.log10(max(capture_rms, 1e-12) / max(source_rms, 1e-12)),
        "nonzero_samples": int(np.count_nonzero(np.abs(mono) > 1e-5)),
        "passed": bool(
            capture_rms > 0.05 and np.count_nonzero(np.abs(mono) > 1e-5) > 1000
        ),
    }


def _list_sapi_voices() -> dict[str, str]:
    """Return installed Windows SAPI voices as name-to-culture values."""
    if os.name != "nt" or shutil.which("powershell.exe") is None:
        return {}
    command = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | ForEach-Object { "
        '"{0}|{1}" -f $_.VoiceInfo.Name, $_.VoiceInfo.Culture.Name '
        "}; $s.Dispose()"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        encoding="utf-8",
        errors="replace",
    )
    voices: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        name, separator, culture = line.strip().partition("|")
        if separator and name and culture:
            voices[name] = culture
    return voices


def _generate_sapi_audio(voice: str, text: str, destination: Path) -> None:
    """Synthesize one transient 48 kHz mono Windows SAPI fixture."""
    command = (
        "$ErrorActionPreference = 'Stop'; "
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoice($env:CELUNE_BENCH_VOICE); "
        "$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new("
        "48000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        "$s.SetOutputToWaveFile($env:CELUNE_BENCH_OUTPUT, $format); "
        "$s.Speak($env:CELUNE_BENCH_TEXT); $s.Dispose()"
    )
    environment = os.environ.copy()
    environment["CELUNE_BENCH_VOICE"] = voice
    environment["CELUNE_BENCH_TEXT"] = text
    environment["CELUNE_BENCH_OUTPUT"] = str(destination)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env=environment,
        encoding="utf-8",
        errors="replace",
    )


def _roundtrip_fixture(
    audio: np.ndarray,
    sample_rate: int,
    capture_device: int,
    playback_device: int,
) -> tuple[np.ndarray, float]:
    """Play one generated fixture through the cable and capture it digitally."""
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = np.asarray(np.mean(mono, axis=1, dtype=np.float32), dtype=np.float32)
    if mono.ndim != 1:
        raise ValueError("SAPI fixture must be mono or frame-major audio")
    if sample_rate != _SAMPLE_RATE:
        divisor = math.gcd(sample_rate, _SAMPLE_RATE)
        mono = np.asarray(
            resample_poly(
                mono,
                _SAMPLE_RATE // divisor,
                sample_rate // divisor,
            ),
            dtype=np.float32,
        )
    pre_roll = np.zeros(round(_SAMPLE_RATE * _PRE_ROLL_SECONDS), dtype=np.float32)
    post_roll = np.zeros(round(_SAMPLE_RATE * _POST_ROLL_SECONDS), dtype=np.float32)
    source = np.concatenate((pre_roll, mono, post_roll)).astype(np.float32, copy=False)
    captured = sd.playrec(
        source[:, np.newaxis],
        samplerate=_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=(capture_device, playback_device),
        blocking=True,
        latency="low",
    )
    return np.asarray(captured[:, 0], dtype=np.float32), _PRE_ROLL_SECONDS


def _spot_one(
    spotter: SherpaWakeWordSpotter,
    audio: np.ndarray,
    *,
    input_start_seconds: float = 0.0,
) -> tuple[Optional[str], Optional[float], float]:
    """Run one clip through streaming KWS and report detection latency."""
    spotter.reset()
    started = time.perf_counter()
    detection: Optional[str] = None
    detected_at: Optional[float] = None
    for offset in range(0, len(audio), _FRAME_SAMPLES):
        frame = audio[offset : offset + _FRAME_SAMPLES]
        detection = spotter.process(frame, _SAMPLE_RATE)
        if detection is not None:
            detected_at = offset / _SAMPLE_RATE - input_start_seconds
            break
    return detection, detected_at, time.perf_counter() - started


def _load_fixture_definition() -> JSON:
    """Read and validate the text-only benchmark corpus manifest."""
    payload = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        raise RuntimeError(f"unsupported C-Aware fixture manifest: {_FIXTURE_PATH}")
    return cast(JSON, payload)


def _configured_wake_word(engine: Celune, fixture_manifest: JSON) -> str:
    """Use a fixture's explicit wake word or the selected CECHAR identity."""
    value = fixture_manifest.get("wake_word")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default_wake_word(engine)


def _run_sapi_wake_corpus(
    spotter: SherpaWakeWordSpotter,
    fixture_manifest: JSON,
    capture_device: int,
    playback_device: int,
) -> tuple[JSON, dict[str, np.ndarray]]:
    """Generate and score short Windows SAPI wake and near-miss stimuli."""
    available_voices = _list_sapi_voices()
    configured_speakers = cast(
        list[JSONSerializable], fixture_manifest.get("sapi_speakers", [])
    )
    utterances = cast(list[JSONSerializable], fixture_manifest.get("utterances", []))
    trials: list[JSONSerializable] = []
    sources: dict[str, np.ndarray] = {}
    skipped: list[JSONSerializable] = []
    with tempfile.TemporaryDirectory(prefix="celune-c-aware-sapi-") as temporary:
        temporary_dir = Path(temporary)
        for raw_speaker in configured_speakers:
            speaker = cast(dict[str, JSONSerializable], raw_speaker)
            voice = str(speaker.get("name", ""))
            culture = available_voices.get(voice)
            if culture is None:
                skipped.append({"speaker": voice, "reason": "voice not installed"})
                continue
            for raw_utterance in utterances:
                utterance = cast(dict[str, JSONSerializable], raw_utterance)
                case_id = str(utterance.get("id", "unknown"))
                text = str(utterance.get("text", ""))
                kind = str(utterance.get("kind", "unknown"))
                destination = temporary_dir / f"{case_id}-{len(trials):02d}.wav"
                try:
                    _generate_sapi_audio(voice, text, destination)
                    source, source_rate = sf.read(
                        destination,
                        dtype="float32",
                        always_2d=False,
                    )
                    source = np.asarray(source, dtype=np.float32)
                    loopback, pre_roll = _roundtrip_fixture(
                        source,
                        source_rate,
                        capture_device,
                        playback_device,
                    )
                    detection, detected_at, process_seconds = _spot_one(
                        spotter,
                        loopback,
                        input_start_seconds=pre_roll,
                    )
                except (
                    OSError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as fixture_error:
                    skipped.append(
                        {
                            "speaker": voice,
                            "case_id": case_id,
                            "reason": (
                                "fixture failed: "
                                f"{type(fixture_error).__name__}: {fixture_error}"
                            ),
                        }
                    )
                    continue

                expected_phrase = utterance.get("expected_phrase")
                if kind == "wake":
                    correct = (
                        detection is not None
                        and detection.casefold() == str(expected_phrase).casefold()
                    )
                elif kind == "no_wake":
                    correct = detection is None
                else:
                    correct = None
                duration = len(loopback) / _SAMPLE_RATE
                sample_key = f"{voice}|{case_id}"
                if case_id in {
                    "wake_hey_cel",
                    "wake_alright_cel",
                    "wake_bare_cel",
                    "negative_ceiling",
                }:
                    sources[sample_key] = np.asarray(source, dtype=np.float32)
                trials.append(
                    {
                        "case_id": case_id,
                        "speaker": voice,
                        "culture": culture,
                        "text": text,
                        "kind": kind,
                        "expected_phrase": expected_phrase,
                        "detected_phrase": detection,
                        "correct": correct,
                        "detection_latency_seconds": detected_at,
                        "processing_seconds": process_seconds,
                        "duration_seconds": duration,
                        "processing_real_time_factor": process_seconds
                        / max(duration, 1e-9),
                        "sapi_wave_sha256": _sha256_file(destination),
                        "loopback_sha256": hashlib.sha256(
                            np.ascontiguousarray(loopback).tobytes()
                        ).hexdigest(),
                        "loopback_rms": _rms(loopback),
                    }
                )
    wake_trials = [
        cast(dict[str, JSONSerializable], trial)
        for trial in trials
        if cast(dict[str, JSONSerializable], trial).get("kind") == "wake"
    ]
    negative_trials = [
        cast(dict[str, JSONSerializable], trial)
        for trial in trials
        if cast(dict[str, JSONSerializable], trial).get("kind") == "no_wake"
    ]
    ambiguous_trials = [
        cast(dict[str, JSONSerializable], trial)
        for trial in trials
        if cast(dict[str, JSONSerializable], trial).get("kind") == "ambiguous"
    ]
    return (
        {
            "available_sapi_voices": [
                {"name": name, "culture": culture}
                for name, culture in sorted(available_voices.items())
            ],
            "trials": trials,
            "skipped": skipped,
            "positive_count": len(wake_trials),
            "positive_correct": sum(
                trial.get("correct") is True for trial in wake_trials
            ),
            "negative_count": len(negative_trials),
            "negative_correct": sum(
                trial.get("correct") is True for trial in negative_trials
            ),
            "ambiguous_count": len(ambiguous_trials),
            "ambiguous_detected": sum(
                trial.get("detected_phrase") is not None for trial in ambiguous_trials
            ),
        },
        sources,
    )


def _run_demo_wake_corpus(
    spotter: SherpaWakeWordSpotter,
    fixture_manifest: JSON,
) -> JSON:
    """Score available demo voice samples as near-name and narration negatives."""
    demo_config = cast(
        dict[str, JSONSerializable], fixture_manifest.get("demo_corpus", {})
    )
    manifest_path = _PROJECT_ROOT / str(
        demo_config.get("manifest", "demos/samples.json")
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = cast(dict[str, JSONSerializable], manifest.get("samples", {}))
    records: list[JSONSerializable] = []
    missing: list[str] = []
    for name in sorted(samples):
        path = _PROJECT_ROOT / "demos" / name
        if not path.is_file():
            missing.append(name)
            continue
        details = cast(dict[str, JSONSerializable], samples[name])
        actual_digest = _sha256_file(path)
        expected_digest = details.get("sha256")
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        mono = np.asarray(audio, dtype=np.float32)
        if mono.ndim == 2:
            mono = np.asarray(np.mean(mono, axis=1, dtype=np.float32), dtype=np.float32)
        if sample_rate != _SAMPLE_RATE:
            divisor = math.gcd(sample_rate, _SAMPLE_RATE)
            mono = np.asarray(
                resample_poly(
                    mono,
                    _SAMPLE_RATE // divisor,
                    sample_rate // divisor,
                ),
                dtype=np.float32,
            )
        detection, detected_at, process_seconds = _spot_one(spotter, mono)
        kind = "near_name_mention" if "_sc_" in name else "long_narration"
        records.append(
            {
                "file": name,
                "kind": kind,
                "expected_transcript": details.get("transcript"),
                "manifest_sha256": expected_digest,
                "actual_sha256": actual_digest,
                "hash_matches": actual_digest == expected_digest,
                "detected_phrase": detection,
                "detection_latency_seconds": detected_at,
                "duration_seconds": len(mono) / _SAMPLE_RATE,
                "processing_seconds": process_seconds,
                "processing_real_time_factor": process_seconds
                / max(len(mono) / _SAMPLE_RATE, 1e-9),
            }
        )
    near_name = [
        cast(dict[str, JSONSerializable], item)
        for item in records
        if cast(dict[str, JSONSerializable], item).get("kind") == "near_name_mention"
    ]
    narration = [
        cast(dict[str, JSONSerializable], item)
        for item in records
        if cast(dict[str, JSONSerializable], item).get("kind") == "long_narration"
    ]
    return {
        "manifest_entry_count": len(samples),
        "available_count": len(records),
        "missing_files": cast(list[JSONSerializable], missing),
        "near_name_mention_count": len(near_name),
        "near_name_mention_detections": sum(
            item.get("detected_phrase") is not None for item in near_name
        ),
        "long_narration_count": len(narration),
        "long_narration_detections": sum(
            item.get("detected_phrase") is not None for item in narration
        ),
        "trials": records,
    }


def _read_demo_audio(name: str) -> np.ndarray:
    """Read one 48 kHz mono demo sample for AEC/NS measurements."""
    audio, sample_rate = sf.read(
        _PROJECT_ROOT / "demos" / name,
        dtype="float32",
        always_2d=False,
    )
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = np.asarray(np.mean(mono, axis=1, dtype=np.float32), dtype=np.float32)
    if sample_rate != _SAMPLE_RATE:
        divisor = math.gcd(sample_rate, _SAMPLE_RATE)
        mono = np.asarray(
            resample_poly(
                mono,
                _SAMPLE_RATE // divisor,
                sample_rate // divisor,
            ),
            dtype=np.float32,
        )
    return mono


def _rms(audio: np.ndarray) -> float:
    """Compute an audio RMS with float64 accumulation."""
    values = np.asarray(audio, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0


def _process_duplex(
    near: np.ndarray,
    far: np.ndarray,
    stream_delay_ms: int,
) -> tuple[np.ndarray, float]:
    """Process aligned 10 ms blocks and return audio plus wall duration."""
    block_count = min(len(near), len(far)) // _FRAME_SAMPLES
    processor = DuplexAudioProcessor(
        sample_rate=_SAMPLE_RATE,
        channels=1,
        stream_delay_ms=stream_delay_ms,
    )
    outputs: list[np.ndarray] = []
    started = time.perf_counter()
    try:
        for index in range(block_count):
            start = index * _FRAME_SAMPLES
            stop = start + _FRAME_SAMPLES
            outputs.append(processor.process(near[start:stop], far[start:stop]))
    finally:
        processor.reset()
    return np.asarray(
        np.concatenate(outputs), dtype=np.float32
    ), time.perf_counter() - started


def _align_to_reference(
    output: np.ndarray,
    reference: np.ndarray,
    maximum_lag_samples: int = _SAMPLE_RATE // 5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align output to a target signal over a bounded 200 ms delay window."""
    probe_length = min(len(output), len(reference), _SAMPLE_RATE * 4)
    observed = np.asarray(output[:probe_length], dtype=np.float32)
    target = np.asarray(reference[:probe_length], dtype=np.float32)
    correlation = correlate(observed, target, mode="full", method="fft")
    lags = correlation_lags(len(observed), len(target), mode="full")
    valid = np.abs(lags) <= maximum_lag_samples
    lag = int(lags[valid][np.argmax(np.abs(correlation[valid]))])
    if lag > 0:
        return output[lag:], reference[:-lag], lag
    if lag < 0:
        return output[:lag], reference[-lag:], lag
    length = min(len(output), len(reference))
    return output[:length], reference[:length], 0


def _projected_snr(
    output: np.ndarray,
    target: np.ndarray,
    noise: np.ndarray,
) -> JSON:
    """Measure target preservation after compensating WebRTC's frame delay."""
    aligned_output, aligned_target, lag = _align_to_reference(output, target)
    if lag > 0:
        aligned_noise = noise[:-lag]
    elif lag < 0:
        aligned_noise = noise[-lag:]
    else:
        aligned_noise = noise[: len(aligned_target)]
    aligned_noise = aligned_noise[: len(aligned_target)]
    denominator = float(
        np.dot(aligned_target.astype(np.float64), aligned_target.astype(np.float64))
    )
    gain = float(
        np.dot(aligned_output.astype(np.float64), aligned_target.astype(np.float64))
        / max(denominator, 1e-12)
    )
    residual = aligned_output - np.float32(gain) * aligned_target
    input_snr = 20.0 * math.log10(
        max(_rms(aligned_target), 1e-12) / max(_rms(aligned_noise), 1e-12)
    )
    output_snr = 20.0 * math.log10(
        max(abs(gain) * _rms(aligned_target), 1e-12) / max(_rms(residual), 1e-12)
    )
    correlation = float(np.corrcoef(aligned_target, aligned_output)[0, 1])
    return {
        "alignment_lag_ms": lag / _SAMPLE_RATE * 1000.0,
        "input_snr_db": input_snr,
        "output_projected_snr_db": output_snr,
        "snr_improvement_db": output_snr - input_snr,
        "target_gain": gain,
        "target_correlation": correlation,
        "output_rms": _rms(aligned_output),
    }


def _run_aec_noise_benchmarks() -> JSON:
    """Measure pure echo, double-talk preservation, and controlled noise."""
    far_source = _read_demo_audio("balanced_lc_qwen.flac")
    near_source = _read_demo_audio("upbeat_sc_mini.flac")
    echo_length = min(len(far_source), len(near_source))
    far = far_source[:echo_length]
    far = far * np.float32(0.12 / max(_rms(far), 1e-8))
    delay_ms = 40
    delay_samples = round(_SAMPLE_RATE * delay_ms / 1000)
    delayed_echo = np.zeros_like(far)
    delayed_echo[delay_samples:] = far[:-delay_samples]

    echo_only, echo_wall = _process_duplex(
        delayed_echo,
        far,
        stream_delay_ms=delay_ms,
    )
    measure_from = _SAMPLE_RATE * 2
    pure_echo_input_rms = _rms(delayed_echo[measure_from:])
    pure_echo_output_rms = _rms(echo_only[measure_from:])
    pure_echo_erle = 20.0 * math.log10(
        max(pure_echo_input_rms, 1e-12) / max(pure_echo_output_rms, 1e-12)
    )

    near = near_source[:echo_length]
    near = near * np.float32(0.08 / max(_rms(near), 1e-8))
    echo = delayed_echo * np.float32(0.65)
    mixed = np.asarray(near + echo, dtype=np.float32)
    double_talk_output, double_talk_wall = _process_duplex(
        mixed,
        far,
        stream_delay_ms=delay_ms,
    )
    start = _SAMPLE_RATE * 3
    end = min(len(double_talk_output), echo_length - 4800)
    output_aligned, near_aligned, lag = _align_to_reference(
        double_talk_output[start:end],
        near[start:end],
    )
    echo_aligned = echo[start:end]
    if lag > 0:
        echo_aligned = echo_aligned[:-lag]
    elif lag < 0:
        echo_aligned = echo_aligned[-lag:]
    denominator = float(
        np.dot(near_aligned.astype(np.float64), near_aligned.astype(np.float64))
    )
    near_gain = float(
        np.dot(output_aligned.astype(np.float64), near_aligned.astype(np.float64))
        / max(denominator, 1e-12)
    )
    double_talk_residual = output_aligned - np.float32(near_gain) * near_aligned
    double_talk: JSON = {
        "synthetic_render_delay_ms": delay_ms,
        "alignment_lag_ms": lag / _SAMPLE_RATE * 1000.0,
        "near_input_rms": _rms(near_aligned),
        "echo_input_rms": _rms(echo_aligned),
        "output_rms": _rms(output_aligned),
        "near_target_gain": near_gain,
        "near_target_correlation": float(
            np.corrcoef(near_aligned, output_aligned)[0, 1]
        ),
        "residual_to_echo_ratio_db": 20.0
        * math.log10(
            max(_rms(double_talk_residual), 1e-12) / max(_rms(echo_aligned), 1e-12)
        ),
        "near_sample": "upbeat_sc_mini.flac",
        "far_sample": "balanced_lc_qwen.flac",
    }

    noise_target = _read_demo_audio("upbeat_sc_mini.flac")
    noise_target = noise_target * np.float32(0.08 / max(_rms(noise_target), 1e-8))
    rng = np.random.default_rng(20261225)
    noise = rng.normal(0.0, 1.0, len(noise_target)).astype(np.float32)
    noise = noise * np.float32(0.02 / max(_rms(noise), 1e-8))
    noisy = np.asarray(noise_target + noise, dtype=np.float32)
    silence_reference = np.zeros_like(noisy)
    noise_output, noise_wall = _process_duplex(
        noisy,
        silence_reference,
        stream_delay_ms=0,
    )
    noise_start = _SAMPLE_RATE
    noise_end = min(len(noise_output), len(noise_target) - 4800)
    noise_metrics: JSON = _projected_snr(
        noise_output[noise_start:noise_end],
        noise_target[noise_start:noise_end],
        noise[noise_start:noise_end],
    )
    noise_metrics["noise_seed"] = 20261225
    noise_metrics["noise_rms"] = _rms(noise[noise_start:noise_end])
    noise_metrics["speech_sample"] = "upbeat_sc_mini.flac"

    return {
        "processor": "pywebrtc_audio.AudioProcessor",
        "sample_rate": _SAMPLE_RATE,
        "block_ms": 10,
        "stream_delay_ms": delay_ms,
        "pure_echo": {
            "warmup_seconds_excluded": 2.0,
            "input_rms": pure_echo_input_rms,
            "output_rms": pure_echo_output_rms,
            "erle_style_db": pure_echo_erle,
            "processing_seconds": echo_wall,
            "audio_seconds": echo_length / _SAMPLE_RATE,
            "processing_real_time_factor": echo_wall
            / max(echo_length / _SAMPLE_RATE, 1e-9),
        },
        "double_talk": double_talk,
        "double_talk_processing_seconds": double_talk_wall,
        "noise_suppression": noise_metrics,
        "noise_processing_seconds": noise_wall,
    }


def _run_tts_request(
    engine: Celune,
    capture: Optional[DigitalCapture],
    speech_log: SpeechLog,
    text: str,
    timeout: float = 90.0,
) -> JSON:
    """Submit one speech request and measure engine and cable first-audio time."""
    if capture is not None:
        capture.clear()
    speech_log.reset()
    submitted_at = time.perf_counter()
    accepted = engine.say(text, save=False)
    if not accepted:
        raise RuntimeError("Celune rejected a benchmark speech request")
    if not speech_log.playback_done.wait(timeout):
        raise TimeoutError("Celune speech playback did not reach its completion log")
    time.sleep(0.05)
    if capture is None:
        audio = np.zeros(0, dtype=np.float32)
        first_audio_at = None
        overflows = 0
    else:
        audio, first_audio_at, overflows = capture.snapshot()
    timing = speech_log.snapshot()
    first_capture_latency = (
        (first_audio_at - submitted_at) * 1000.0 if first_audio_at is not None else None
    )
    first_active = np.flatnonzero(np.abs(audio) >= 0.001)
    audio_duration = (
        (int(first_active[-1]) - int(first_active[0])) / _SAMPLE_RATE
        if first_active.size > 1
        else 0.0
    )
    generation_done_at = timing.get("generation_done_at")
    generation_seconds = (
        float(generation_done_at) - submitted_at
        if isinstance(generation_done_at, (int, float))
        else None
    )
    return {
        "accepted": accepted,
        "voice": engine.current_voice,
        "text": text,
        "ttfc_ms": timing.get("ttfc_ms"),
        "ttfp_seconds": timing.get("ttfp_seconds"),
        "pipeline_timing_ms": timing.get("pipeline_timing_ms"),
        "captured_first_audio_ms": first_capture_latency,
        "generation_seconds": generation_seconds,
        "captured_audio_seconds": audio_duration,
        "generation_real_time_factor": (
            generation_seconds / audio_duration
            if generation_seconds is not None and audio_duration > 0.0
            else None
        ),
        "capture_overflows": overflows,
        "capture_rms": _rms(audio),
        "capture_peak": float(np.max(np.abs(audio))) if audio.size else 0.0,
    }


def _run_tts_latency(
    engine: Celune,
    capture: DigitalCapture,
    speech_log: SpeechLog,
) -> JSON:
    """Measure warmed TTS first-chunk and first-playback latency by voice."""
    text = "The moonlight rests on the quiet water."
    trials: list[JSONSerializable] = []
    for voice in engine.voices:
        if voice != engine.current_voice and not engine.set_voice_and_wait(
            voice, 120.0
        ):
            trials.append({"voice": voice, "skipped": "voice switch did not complete"})
            continue
        for repetition in range(3):
            row = _run_tts_request(engine, capture, speech_log, text)
            row["repetition"] = repetition + 1
            row["warmup"] = repetition == 0
            trials.append(row)
    return {
        "backend": engine.backend.name if engine.backend is not None else None,
        "model_id": engine.model_name,
        "inference_mode": getattr(engine.backend, "effective_inference_mode", None),
        "voices": list(engine.voices),
        "text": text,
        "trials": trials,
    }


def _wait_for_session_state(
    session: VoiceSession,
    target: VoiceSessionState,
    timeout: float,
) -> bool:
    """Wait for a voice-session state without blocking its worker thread."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if session.state is target:
            return True
        if session.state is VoiceSessionState.ERROR:
            return False
        time.sleep(0.01)
    return session.state is target


def _start_session(
    engine: Celune,
    probe: SessionProbe,
    *,
    wake_word: Optional[str] = None,
    on_state: Optional[Callable[[str], None]] = None,
    on_error: Optional[Callable[[Exception], None]] = None,
    startup_timeout_seconds: float = 240.0,
) -> tuple[VoiceSession, float, bool]:
    """Start the production VoiceSession with its explicit stream probe."""
    session = VoiceSession(engine, stream_factory=probe.stream_factory)
    started_at = time.perf_counter()
    accepted = session.start(
        wake_word=wake_word,
        on_state=on_state,
        on_error=on_error,
    )
    armed = accepted and _wait_for_session_state(
        session,
        VoiceSessionState.ARMED,
        startup_timeout_seconds,
    )
    return session, time.perf_counter() - started_at, armed


def _stop_session(
    session: VoiceSession,
    *,
    discard: bool = False,
    timeout_seconds: float = 5.0,
) -> float:
    """Stop one session and fail if its worker has not released resources."""
    started_at = time.perf_counter()
    if discard:
        session.cancel()
    else:
        session.stop()
    if session.state is VoiceSessionState.ERROR:
        session.cancel()
    deadline = started_at + timeout_seconds
    while time.perf_counter() < deadline:
        if session.state is VoiceSessionState.OFF:
            break
        time.sleep(0.01)
    if session.state is not VoiceSessionState.OFF:
        raise TimeoutError(
            "voice-session worker did not reach OFF within "
            f"{timeout_seconds:.1f} seconds (state: {session.state.value}). "
            "Stopping the benchmark to avoid reusing its microphone or ASR lease"
        )
    return time.perf_counter() - started_at


def _play_fixture(
    audio: np.ndarray,
    sample_rate: int,
    playback_device: int,
) -> None:
    """Send one synthesized user stimulus through the virtual cable."""
    source = np.asarray(audio, dtype=np.float32)
    if source.ndim == 2:
        source = np.asarray(np.mean(source, axis=1, dtype=np.float32), dtype=np.float32)
    if sample_rate != _SAMPLE_RATE:
        divisor = math.gcd(sample_rate, _SAMPLE_RATE)
        source = np.asarray(
            resample_poly(
                source,
                _SAMPLE_RATE // divisor,
                sample_rate // divisor,
            ),
            dtype=np.float32,
        )
    sd.play(source, samplerate=_SAMPLE_RATE, device=playback_device, blocking=False)


def _run_live_session_checks(
    engine: Celune,
    probe: SessionProbe,
    sources: dict[str, np.ndarray],
    speakers: list[str],
    capture_device: int,
    playback_device: int,
    speech_log: SpeechLog,
    cycle_count: int,
    wake_word: str,
    positive_wake_cases: dict[str, str],
    startup_timeout_seconds: float = 240.0,
) -> JSON:
    """Exercise live wake, non-wake, self-audio, barge-in, and recovery paths."""
    states: list[JSONSerializable] = []
    state_lock = threading.Lock()
    errors: list[JSONSerializable] = []

    def state_changed(state: str) -> None:
        """Collect state transitions with a monotonic timestamp."""
        with state_lock:
            states.append({"state": state, "at": time.perf_counter()})

    def record_error(exception: Exception) -> None:
        """Record session errors without allowing a model load to proceed."""
        errors.append({"type": type(exception).__name__, "message": str(exception)})

    def make_wake_state_callback(
        active_times: list[float],
        state_event: threading.Event,
    ) -> Callable[[str], None]:
        """Bind one wake trial's event and timestamp list to its callback."""

        def capture_active_state(state: str) -> None:
            """Capture the first active transition for the current speaker."""
            state_changed(state)
            if state == VoiceSessionState.ACTIVE.value:
                active_times.append(time.perf_counter())
                state_event.set()

        return capture_active_state

    cycles: list[JSONSerializable] = []
    for index in range(cycle_count):
        probe.reset_signal()
        session, start_seconds, armed = _start_session(
            engine,
            probe,
            wake_word=wake_word,
            on_state=state_changed,
            on_error=record_error,
            startup_timeout_seconds=startup_timeout_seconds,
        )
        stop_seconds = _stop_session(session, discard=True)
        cycles.append(
            {
                "cycle": index + 1,
                "start_to_armed_seconds": start_seconds,
                "stop_to_off_seconds": stop_seconds,
                "armed": armed,
                "final_state": session.state.value,
                "error": (
                    None
                    if session.last_error is None
                    else f"{type(session.last_error).__name__}: {session.last_error}"
                ),
            }
        )

    live_wake_trials: list[JSONSerializable] = []
    for speaker in speakers:
        case_id = positive_wake_cases.get(speaker)
        source = sources.get(f"{speaker}|{case_id}") if case_id is not None else None
        if source is None:
            live_wake_trials.append(
                {
                    "speaker": speaker,
                    "status": "skipped",
                    "reason": "no offline-positive SAPI wake fixture",
                }
            )
            continue
        probe.reset_signal()
        active_event = threading.Event()
        active_at: list[float] = []

        wake_state = make_wake_state_callback(active_at, active_event)
        session, startup_seconds, armed = _start_session(
            engine,
            probe,
            wake_word=wake_word,
            on_state=wake_state,
            on_error=record_error,
            startup_timeout_seconds=startup_timeout_seconds,
        )
        onset = time.perf_counter()
        status = "not_detected"
        activation_latency: Optional[float] = None
        if armed:
            _play_fixture(source, _SAMPLE_RATE, playback_device)
            deadline = time.perf_counter() + len(source) / _SAMPLE_RATE + 2.0
            while time.perf_counter() < deadline:
                if active_event.wait(0.01):
                    status = "wake_detected"
                    activation_latency = (
                        (active_at[0] - onset) * 1000.0 if active_at else None
                    )
                    break
                if session.state is VoiceSessionState.ERROR:
                    status = "session_error"
                    break
            if status == "wake_detected":
                session.cancel()
            else:
                session.stop()
            with contextlib.suppress(sd.PortAudioError):
                sd.wait()
        stop_seconds = _stop_session(session, discard=True)
        live_wake_trials.append(
            {
                "speaker": speaker,
                "case_id": case_id,
                "status": status if armed else "startup_failed",
                "startup_to_armed_seconds": startup_seconds,
                "wake_to_active_ms": activation_latency,
                "stop_to_off_seconds": stop_seconds,
                "final_state": session.state.value,
                "session_error": (
                    None
                    if session.last_error is None
                    else f"{type(session.last_error).__name__}: {session.last_error}"
                ),
            }
        )

    self_echo: JSON = {"status": "not_run"}
    if engine.voices and engine.current_voice is not None:
        probe.reset_signal()
        session, startup_seconds, armed = _start_session(
            engine,
            probe,
            wake_word=wake_word,
            on_state=state_changed,
            on_error=record_error,
            startup_timeout_seconds=startup_timeout_seconds,
        )
        if armed:
            capture = DigitalCapture(capture_device)
            capture.start()
            try:
                speech = _run_tts_request(
                    engine,
                    capture,
                    speech_log,
                    _SELF_ECHO_TEXT,
                )
            finally:
                capture.close()
            time.sleep(0.5)
            self_echo = {
                "status": "armed_after_playback"
                if session.state is VoiceSessionState.ARMED
                else session.state.value,
                "startup_to_armed_seconds": startup_seconds,
                "tts_playback": speech,
                "session_stats": probe.snapshot(),
                "no_wake_word_in_tts_text": "Cel" not in _SELF_ECHO_TEXT,
            }
        else:
            self_echo = {
                "status": "startup_failed",
                "startup_to_armed_seconds": startup_seconds,
                "session_error": (
                    None
                    if session.last_error is None
                    else f"{type(session.last_error).__name__}: {session.last_error}"
                ),
            }
        _stop_session(session, discard=True)

    barge_in: JSON = {"status": "not_run"}
    positive_source = next(
        (
            sources[f"{speaker}|{case_id}"]
            for speaker, case_id in positive_wake_cases.items()
            if f"{speaker}|{case_id}" in sources
        ),
        None,
    )
    if positive_source is not None:
        probe.reset_signal()
        active_event = threading.Event()
        active_at: list[float] = []

        def barge_state(state: str) -> None:
            """Capture the active state generated by a wake during playback."""
            state_changed(state)
            if state == VoiceSessionState.ACTIVE.value:
                active_at.append(time.perf_counter())
                active_event.set()

        session, startup_seconds, armed = _start_session(
            engine,
            probe,
            wake_word=wake_word,
            on_state=barge_state,
            on_error=record_error,
            startup_timeout_seconds=startup_timeout_seconds,
        )
        if armed:
            speech_log.reset()
            accepted = engine.say(_BARGE_IN_TEXT, save=False)
            first_audio_ready = speech_log.first_playback.wait(60.0)
            output_active = not engine.playback_done.is_set()
            stimulus_started: Optional[float] = None
            wake_detected = False
            interruption_seconds: Optional[float] = None
            playback_done = False
            playback_error: Optional[str] = None
            if accepted and first_audio_ready and output_active:
                time.sleep(0.1)
                stimulus_started = time.perf_counter()
                try:
                    _play_fixture(positive_source, _SAMPLE_RATE, playback_device)
                    deadline = (
                        time.perf_counter() + len(positive_source) / _SAMPLE_RATE + 2.0
                    )
                    while time.perf_counter() < deadline:
                        if active_event.wait(0.01):
                            wake_detected = True
                            break
                        if session.state is VoiceSessionState.ERROR:
                            break
                    if wake_detected:
                        session.cancel()
                        playback_done = speech_log.playback_done.wait(5.0)
                        timing = speech_log.snapshot()
                        done_at = timing.get("playback_done_at")
                        if isinstance(done_at, (int, float)):
                            interruption_seconds = float(done_at) - stimulus_started
                except (OSError, sd.PortAudioError, RuntimeError) as capture_error:
                    playback_error = f"{type(capture_error).__name__}: {capture_error}"
                with contextlib.suppress(sd.PortAudioError):
                    sd.wait()
            else:
                playback_error = "Celune did not reach active playback before timeout"
                speech_log.playback_done.wait(60.0)
            barge_in = {
                "status": "wake_interrupted_playback"
                if wake_detected and playback_done
                else "wake_detected_playback_not_confirmed"
                if wake_detected
                else "wake_not_detected",
                "startup_to_armed_seconds": startup_seconds,
                "speech_accepted": accepted,
                "ttfp_seconds": speech_log.snapshot().get("ttfp_seconds"),
                "playback_active_before_injection": output_active,
                "wake_detected": wake_detected,
                "wake_to_active_ms": (
                    (active_at[0] - stimulus_started) * 1000.0
                    if active_at and stimulus_started is not None
                    else None
                ),
                "injection_to_playback_done_ms": (
                    interruption_seconds * 1000.0
                    if interruption_seconds is not None
                    else None
                ),
                "playback_done_confirmed": playback_done,
                "error": playback_error,
                "session_stats": probe.snapshot(),
            }
        else:
            barge_in = {
                "status": "session_startup_failed",
                "startup_to_armed_seconds": startup_seconds,
                "error": (
                    None
                    if session.last_error is None
                    else f"{type(session.last_error).__name__}: {session.last_error}"
                ),
            }
        _stop_session(session, discard=True)

    return {
        "persona_model_ready": engine.persona_ready,
        "wake_word": wake_word,
        "positive_wake_speakers": cast(
            list[JSONSerializable], sorted(positive_wake_cases)
        ),
        "restart_cycles": cycles,
        "live_positive_wake": live_wake_trials,
        "self_output": self_echo,
        "barge_in": barge_in,
        "session_errors": errors,
        "session_probe": probe.snapshot(),
    }


def _synthesize_sapi_stimulus(voice: str, text: str) -> tuple[np.ndarray, int]:
    """Create one temporary SAPI prompt and return its mono audio samples."""
    with tempfile.TemporaryDirectory(prefix="celune-c-aware-turn-") as temporary:
        destination = Path(temporary) / "turn.wav"
        _generate_sapi_audio(voice, text, destination)
        audio, sample_rate = sf.read(
            destination,
            dtype="float32",
            always_2d=False,
        )
    return np.asarray(audio, dtype=np.float32), sample_rate


def _run_full_stack_conversations(
    engine: Celune,
    speech_log: SpeechLog,
    fixture_manifest: JSON,
    wake_sources: dict[str, np.ndarray],
    capture_device: int,
    playback_device: int,
    available_speakers: set[str],
    startup_timeout_seconds: float = 240.0,
) -> JSON:
    """Run the full-stack suite through the engine-owned session API."""
    from scripts.c_aware.conversation import run_full_stack_conversations

    return run_full_stack_conversations(
        engine,
        speech_log,
        fixture_manifest,
        wake_sources,
        capture_device,
        playback_device,
        DigitalCapture,
        _synthesize_sapi_stimulus,
        _play_fixture,
        _rms,
        _SAMPLE_RATE,
        available_speakers,
        startup_timeout_seconds,
    )


def _process_snapshot() -> tuple[Optional[float], Optional[int]]:
    """Return process-tree CPU seconds and resident bytes if psutil is present."""
    try:
        import psutil
    except ImportError:
        return None, None
    process = psutil.Process(os.getpid())
    processes = [process]
    with contextlib.suppress(psutil.Error):
        processes.extend(process.children(recursive=True))
    cpu_seconds = 0.0
    resident_bytes = 0
    for child in processes:
        try:
            cpu = child.cpu_times()
            memory = child.memory_info()
        except psutil.Error:
            continue
        cpu_seconds += cpu.user + cpu.system
        resident_bytes += memory.rss
    return cpu_seconds, resident_bytes


def _gpu_snapshot() -> JSON:
    """Return system GPU usage from nvidia-smi when available."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False}
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return {"available": False}
    if completed.returncode != 0 or not completed.stdout.strip():
        return {"available": False}
    fields = [field.strip() for field in completed.stdout.splitlines()[0].split(",")]
    if len(fields) < 4:
        return {"available": False}
    try:
        return {
            "available": True,
            "utilization_percent": int(fields[0]),
            "memory_used_mib": int(fields[1]),
            "memory_total_mib": int(fields[2]),
            "temperature_celsius": int(fields[3]),
        }
    except ValueError:
        return {"available": False}


def _run_soak(
    engine: Celune,
    probe: SessionProbe,
    duration_seconds: int,
    output_interval_seconds: int,
    resource_interval_seconds: int,
    speech_log: SpeechLog,
    startup_timeout_seconds: float = 240.0,
) -> JSON:
    """Keep the real wake/VAD/AEC session alive while TTS output self-tests."""
    transitions: list[JSONSerializable] = []
    errors: list[JSONSerializable] = []

    started_at = time.perf_counter()

    def on_state(state: str) -> None:
        """Record all lifecycle changes during the soak."""
        transitions.append(
            {"state": state, "elapsed_seconds": time.perf_counter() - started_at}
        )

    def on_error(exception: Exception) -> None:
        """Record asynchronous session errors during the soak."""
        errors.append({"type": type(exception).__name__, "message": str(exception)})

    probe.reset_signal()
    session, startup_seconds, armed = _start_session(
        engine,
        probe,
        on_state=on_state,
        on_error=on_error,
        startup_timeout_seconds=startup_timeout_seconds,
    )
    if not armed:
        stop_seconds = _stop_session(session, discard=True)
        return {
            "status": "startup_failed",
            "start_to_armed_seconds": startup_seconds,
            "stop_to_off_seconds": stop_seconds,
            "error": (
                None
                if session.last_error is None
                else f"{type(session.last_error).__name__}: {session.last_error}"
            ),
        }

    started = time.perf_counter()
    deadline = started + duration_seconds
    next_output = started + output_interval_seconds
    next_resource = started
    cpu_previous, _ = _process_snapshot()
    previous_sample_at = started
    samples: list[JSONSerializable] = []
    output_trials: list[JSONSerializable] = []
    false_active_transitions = 0
    status = "complete"

    while time.perf_counter() < deadline:
        now = time.perf_counter()
        if session.state is not VoiceSessionState.ARMED:
            status = f"session_left_armed:{session.state.value}"
            break
        if now >= next_output:
            speech = _run_tts_request(
                engine,
                None,
                speech_log,
                _SELF_ECHO_TEXT,
            )
            output_trials.append(speech)
            if session.state is not VoiceSessionState.ARMED:
                false_active_transitions += 1
                status = f"self_output_triggered:{session.state.value}"
                break
            next_output += output_interval_seconds
        if now >= next_resource:
            cpu_current, rss_current = _process_snapshot()
            elapsed = max(now - previous_sample_at, 1e-9)
            cpu_percent = (
                (cpu_current - cpu_previous) / elapsed * 100.0
                if cpu_current is not None and cpu_previous is not None
                else None
            )
            samples.append(
                {
                    "elapsed_seconds": now - started,
                    "process_tree_cpu_percent_of_one_core": cpu_percent,
                    "process_tree_rss_bytes": rss_current,
                    "gpu": _gpu_snapshot(),
                    "session_state": session.state.value,
                    "input_overflows": probe.input_overflows,
                    "capture_queue_full_events": probe.capture_queue_full,
                }
            )
            cpu_previous = cpu_current
            previous_sample_at = now
            next_resource = now + resource_interval_seconds
        time.sleep(min(0.25, max(0.01, deadline - time.perf_counter())))

    stop_seconds = _stop_session(session, discard=True)
    return {
        "status": status,
        "requested_duration_seconds": duration_seconds,
        "actual_duration_seconds": time.perf_counter() - started,
        "start_to_armed_seconds": startup_seconds,
        "stop_to_off_seconds": stop_seconds,
        "output_interval_seconds": output_interval_seconds,
        "self_output_trials": output_trials,
        "false_self_activation_count": false_active_transitions,
        "state_transitions": transitions,
        "session_errors": errors,
        "session_stats": probe.snapshot(),
        "resource_samples": samples,
        "resource_sample_count": len(samples),
    }


def _aggregate(results: JSON) -> JSON:
    """Aggregate recorded latency, wake, AEC, and soak values."""
    wake = cast(dict[str, JSONSerializable], results.get("wake", {}))
    live = cast(dict[str, JSONSerializable], results.get("live_session", {}))
    full_stack = cast(dict[str, JSONSerializable], results.get("full_stack", {}))
    soak = cast(dict[str, JSONSerializable], results.get("soak", {}))
    tts = cast(dict[str, JSONSerializable], results.get("tts_latency", {}))
    sapi = cast(dict[str, JSONSerializable], wake.get("sapi", {}))
    demo = cast(dict[str, JSONSerializable], wake.get("demo", {}))
    trials = cast(list[JSONSerializable], sapi.get("trials", []))
    clean_trials = [
        cast(dict[str, JSONSerializable], trial)
        for trial in trials
        if cast(dict[str, JSONSerializable], trial).get("kind") in {"wake", "no_wake"}
    ]
    positive = [
        trial
        for trial in clean_trials
        if trial.get("kind") == "wake" and isinstance(trial.get("correct"), bool)
    ]
    negative = [
        trial
        for trial in clean_trials
        if trial.get("kind") == "no_wake" and isinstance(trial.get("correct"), bool)
    ]
    tts_trials = [
        cast(dict[str, JSONSerializable], trial)
        for trial in cast(list[JSONSerializable], tts.get("trials", []))
        if isinstance(trial, dict) and trial.get("warmup") is False
    ]

    def numeric_values(
        records: list[dict[str, JSONSerializable]], key: str
    ) -> list[float]:
        """Select finite numeric measurements from one list of records."""
        values: list[float] = []
        for record in records:
            value = record.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                values.append(float(value))
        return values

    def describe(values: list[float]) -> JSON:
        """Return common aggregate statistics for one measurement vector."""
        if not values:
            return {"count": 0}
        ordered = sorted(values)
        p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
        return {
            "count": len(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "p95": ordered[p95_index],
            "minimum": min(values),
            "maximum": max(values),
        }

    pipeline_stage_names = (
        "ttfc_ms",
        "ttfp_ms",
        "request_wait_ms",
        "preparation_ms",
        "normalization_ms",
        "inference_wait_ms",
        "language_resolution_ms",
        "language_reload_ms",
        "backend_startup_ms",
        "backend_chunk_ms",
        "adaptive_buffer_ms",
        "playback_dispatch_ms",
        "output_queue_wait_ms",
    )

    def pipeline_values(stage: str) -> list[float]:
        """Select finite per-stage values from instrumented TTS trials."""
        values: list[float] = []
        for trial in tts_trials:
            stages = trial.get("pipeline_timing_ms")
            value = stages.get(stage) if isinstance(stages, dict) else None
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                values.append(float(value))
        return values

    positive_correct = sum(trial.get("correct") is True for trial in positive)
    negative_correct = sum(trial.get("correct") is True for trial in negative)
    live_trials = cast(list[JSONSerializable], live.get("live_positive_wake", []))
    live_tested = [
        cast(dict[str, JSONSerializable], trial)
        for trial in live_trials
        if isinstance(trial, dict) and trial.get("status") != "skipped"
    ]
    live_detected = [
        trial for trial in live_tested if trial.get("status") == "wake_detected"
    ]
    full_stack_passed = full_stack.get("passed") is True
    soak_passed = not soak or soak.get("status") == "complete"
    return {
        "wake": {
            "sapi_positive_count": len(positive),
            "sapi_positive_correct": positive_correct,
            "sapi_positive_recall": (
                positive_correct / len(positive) if positive else None
            ),
            "sapi_negative_count": len(negative),
            "sapi_negative_correct": negative_correct,
            "sapi_negative_false_accept_rate": (
                1.0 - negative_correct / len(negative) if negative else None
            ),
            "ambiguous_cell_detections": sapi.get("ambiguous_detected"),
            "demo_name_mention_detections": demo.get("near_name_mention_detections"),
            "demo_long_narration_detections": demo.get("long_narration_detections"),
        },
        "tts_latency": {
            "ttfc_ms": describe(numeric_values(tts_trials, "ttfc_ms")),
            "ttfp_seconds": describe(numeric_values(tts_trials, "ttfp_seconds")),
            "captured_first_audio_ms": describe(
                numeric_values(tts_trials, "captured_first_audio_ms")
            ),
            "generation_real_time_factor": describe(
                numeric_values(tts_trials, "generation_real_time_factor")
            ),
            "pipeline_timing_ms": {
                stage: describe(pipeline_values(stage))
                for stage in pipeline_stage_names
            },
        },
        "live_session": {
            "positive_wake_trials": len(live_tested),
            "positive_wake_skipped": len(live_trials) - len(live_tested),
            "positive_wake_detected": len(live_detected),
            "wake_to_active_ms": describe(
                numeric_values(live_detected, "wake_to_active_ms")
            ),
        },
        "full_stack": {
            "passed": full_stack_passed,
            "scenario_count": len(
                cast(list[JSONSerializable], full_stack.get("scenarios", []))
            ),
            "asr_inference_performed": full_stack.get("asr_inference_performed", False),
            "persona_response_performed": full_stack.get(
                "persona_response_performed", False
            ),
        },
        "soak_passed": soak_passed,
        "suite_passed": full_stack_passed and soak_passed,
        "status": results.get("status"),
    }


def _collect_environment(
    engine: Celune,
    capture_device: int,
    playback_device: int,
) -> JSON:
    """Record system, backend, device, model, and consent metadata."""
    import torch

    gpu_name: Optional[str] = None
    total_vram_bytes: Optional[int] = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
        _, total_vram_bytes = torch.cuda.mem_get_info(torch.cuda.current_device())
    tts_model = engine.model_name or "unknown"
    tts_metadata = get_model_metadata(tts_model)
    persona_model = persona_model_id(engine.config)
    persona_settings = engine.config.get("persona")
    speech_model = _ASR_MODEL_ID
    if isinstance(persona_settings, dict):
        configured_speech_model = persona_settings.get("speech_model_id")
        if isinstance(configured_speech_model, str) and configured_speech_model.strip():
            speech_model = configured_speech_model.strip()
    backend_name = engine.backend.name if engine.backend is not None else "unavailable"
    return {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_branch": _git_value("branch --show-current"),
        "git_head": _git_value("rev-parse HEAD"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu": {
            "name": gpu_name,
            "total_vram_bytes": total_vram_bytes,
            "nvidia_smi": _gpu_snapshot(),
        },
        "packages": {
            "celune": _package_version("celune"),
            "torch": torch.__version__,
            "sherpa_onnx": _package_version("sherpa-onnx"),
            "pywebrtc_audio": _package_version("pywebrtc-audio"),
            "silero_vad": _package_version("silero-vad"),
            "pywhispercpp": _package_version("pywhispercpp"),
            "transformers": _package_version("transformers"),
            "sounddevice": _package_version("sounddevice"),
            "soundfile": _package_version("soundfile"),
        },
        "runtime_config": {
            "configured_backend": engine.config.get("backend"),
            "loaded_backend": backend_name,
            "model_id": tts_model,
            "model_revision": (
                tts_metadata.revision if tts_metadata is not None else None
            ),
            "inference_mode_requested": engine.config.get("inference_mode"),
            "inference_mode_effective": getattr(
                engine.backend,
                "effective_inference_mode",
                None,
            ),
            "vram_preset": engine.config.get("vram"),
            "input_mode": engine.input_mode,
            "voice_pack": str(engine.voice_bundle_path)
            if getattr(engine, "voice_bundle_path", None) is not None
            else None,
            "voices": list(engine.voices),
            "api_enabled_in_benchmark": False,
            "backend_mode": engine.backend_mode,
        },
        "audio_devices": {
            "capture": _device_record(capture_device, "input"),
            "playback": _device_record(playback_device, "output"),
            "sample_rate": _SAMPLE_RATE,
        },
        "model_consent": {
            "wake": _model_record(KWS_WAKE_MODEL_ID),
            "tts": _model_record(tts_model),
            "persona": _model_record(persona_model),
            "asr": _model_record(speech_model),
        },
    }


def _git_value(arguments: str) -> Optional[str]:
    """Read one local git value without shell expansion."""
    completed = subprocess.run(
        ["git", *arguments.split()],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
        errors="replace",
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _make_engine(
    speech_log: SpeechLog,
    capture_device: int,
    playback_device: int,
    memory_directory: Path,
) -> Celune:
    """Load configured TTS and Persona models without API or caption services."""
    import yaml

    loaded = yaml.safe_load(config_path().read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("active Celune config must be a mapping")
    config = cast(Config, loaded)
    if not persona_enabled(config) or not persona_talkback_enabled(config):
        raise RuntimeError("full-stack benchmark requires Persona talkback enabled")
    persona_settings = config.get("persona")
    if not isinstance(persona_settings, dict):
        raise TypeError("active Celune config has no Persona settings")
    memory_settings = persona_settings.get("memory")
    if not isinstance(memory_settings, dict):
        memory_settings = {}
        persona_settings["memory"] = memory_settings
    memory_settings["storage_dir"] = str(memory_directory)

    config["api"] = False
    config["captions"] = False
    config["input_device"] = capture_device
    config["output_device"] = playback_device
    sleep_settings = config.get("sleep")
    if not isinstance(sleep_settings, dict):
        sleep_settings = {}
        config["sleep"] = sleep_settings
    sleep_settings["enabled"] = False
    engine = Celune(
        config,
        log_callback=speech_log,
        log_level="debug",
        backend_mode="normal",
    )
    try:
        if not engine.load(raise_on_error=True):
            raise RuntimeError("Celune did not load the configured TTS backend")
    except BaseException:
        with contextlib.suppress(Exception):
            engine.close()
        raise
    return engine


def _wait_for_persona_ready(
    engine: Celune,
    speech_log: SpeechLog,
    timeout: float = 300.0,
) -> float:
    """Wait for Celune's real configured Persona model to finish loading."""
    started_at = time.perf_counter()
    deadline = started_at + timeout
    while time.perf_counter() < deadline:
        if engine.persona_ready:
            return time.perf_counter() - started_at
        if engine.exit_requested:
            raise RuntimeError("Celune exited while its Persona model was loading")
        if not engine.persona_loading:
            diagnostics = speech_log.diagnostics()
            detail = f": {diagnostics[-1]}" if diagnostics else ""
            raise RuntimeError(f"Celune Persona model did not become ready{detail}")
        time.sleep(0.1)
    raise TimeoutError(f"Celune Persona model did not load within {timeout:.0f}s")


def _main(argv: Optional[list[str]] = None) -> int:
    """Run the selected hardware benchmark and checkpoint JSON results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cable", default="B", help="VB-Audio cable label, such as B")
    parser.add_argument("--capture-device", type=int)
    parser.add_argument("--playback-device", type=int)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument(
        "--session-startup-timeout-seconds",
        type=float,
        default=240.0,
        help="maximum wait for a voice session to reach armed state",
    )
    parser.add_argument("--soak-seconds", type=int, default=3600)
    parser.add_argument("--output-interval-seconds", type=int, default=300)
    parser.add_argument("--resource-interval-seconds", type=int, default=10)
    parser.add_argument("--raw-output", type=Path, default=_DEFAULT_RAW_PATH)
    parser.add_argument("--summary-output", type=Path, default=_DEFAULT_SUMMARY_PATH)
    arguments = parser.parse_args(argv)
    if arguments.cycles < 0 or arguments.soak_seconds < 0:
        parser.error("--cycles and --soak-seconds cannot be negative")
    if arguments.session_startup_timeout_seconds <= 0.0:
        parser.error("--session-startup-timeout-seconds must be positive")
    if (
        arguments.output_interval_seconds <= 0
        or arguments.resource_interval_seconds <= 0
    ):
        parser.error("sampling intervals must be positive")
    if arguments.raw_output.resolve() == arguments.summary_output.resolve():
        parser.error("--raw-output and --summary-output must be different paths")

    capture_device, playback_device = _resolve_cable_pair(
        arguments.capture_device,
        arguments.playback_device,
        arguments.cable,
    )
    capture_info = sd.query_devices(capture_device)
    playback_info = sd.query_devices(playback_device)
    if (
        float(capture_info["default_samplerate"]) != _SAMPLE_RATE
        or float(playback_info["default_samplerate"]) != _SAMPLE_RATE
    ):
        raise RuntimeError("selected VB-Audio endpoints must both support 48 kHz")
    if (
        "cable" not in str(capture_info["name"]).casefold()
        or "cable" not in str(playback_info["name"]).casefold()
    ):
        raise RuntimeError("refusing to benchmark through a non-virtual audio device")

    fixture_manifest = _load_fixture_definition()
    speech_log = SpeechLog()
    engine: Optional[Celune] = None
    memory_directory = Path(tempfile.mkdtemp(prefix="celune-c-aware-memory-"))
    probe = SessionProbe()
    queue_instrumentation = QueueInstrumentation(probe)
    results: JSON = {
        "schema_version": 2,
        "status": "running",
        "fixtures": str(_FIXTURE_PATH.relative_to(_PROJECT_ROOT)),
        "environment": {},
        "session_startup_timeout_seconds": arguments.session_startup_timeout_seconds,
        "loopback": {},
        "wake": {},
        "aec_noise": {},
        "tts_latency": {},
        "live_session": {},
        "full_stack": {},
        "soak": {},
    }
    _write_json(arguments.raw_output, results)
    try:
        loopback = _audio_loopback(capture_device, playback_device)
        results["loopback"] = loopback
        if loopback.get("passed") is not True:
            raise RuntimeError("virtual-cable loopback signal check failed")

        engine = _make_engine(
            speech_log,
            capture_device,
            playback_device,
            memory_directory,
        )
        persona_load_seconds = _wait_for_persona_ready(engine, speech_log)
        if not engine.wait_until_idle(timeout=30.0, wait_for_speech=True):
            raise RuntimeError("Celune did not finish its startup speech")
        wake_word = _configured_wake_word(engine, fixture_manifest)
        environment = _collect_environment(
            engine,
            capture_device,
            playback_device,
        )
        environment["persona_load_seconds"] = persona_load_seconds
        environment["wake_word"] = {
            "configured_default": default_wake_word(engine),
            "tested": wake_word,
            "fixture_override": wake_word != default_wake_word(engine),
        }
        results["environment"] = environment
        capture = DigitalCapture(capture_device)
        capture.start()
        try:
            tts_latency = _run_tts_latency(engine, capture, speech_log)
        finally:
            capture.close()
        results["tts_latency"] = tts_latency

        spotter = SherpaWakeWordSpotter(
            ensure_wake_model(),
            wake_phrases(wake_word),
        )
        try:
            sapi_results, wake_sources = _run_sapi_wake_corpus(
                spotter,
                fixture_manifest,
                capture_device,
                playback_device,
            )
            demo_results = _run_demo_wake_corpus(spotter, fixture_manifest)
        finally:
            spotter.close()
        results["wake"] = {"sapi": sapi_results, "demo": demo_results}

        results["aec_noise"] = _run_aec_noise_benchmarks()
        queue_instrumentation.install()
        try:
            configured_speakers = cast(
                list[JSONSerializable], fixture_manifest.get("sapi_speakers", [])
            )
            requested_names = [
                str(cast(dict[str, JSONSerializable], speaker).get("name", ""))
                for speaker in configured_speakers
            ]
            available_names = {
                str(cast(dict[str, JSONSerializable], trial).get("speaker", ""))
                for trial in cast(
                    list[JSONSerializable], sapi_results.get("trials", [])
                )
                if cast(dict[str, JSONSerializable], trial).get("case_id")
                == "wake_hey_cel"
            }
            speakers = [name for name in requested_names if name in available_names]
            positive_wake_cases: dict[str, str] = {}
            for raw_trial in cast(
                list[JSONSerializable], sapi_results.get("trials", [])
            ):
                trial = cast(dict[str, JSONSerializable], raw_trial)
                if trial.get("kind") == "wake" and trial.get("correct") is True:
                    speaker = str(trial.get("speaker", ""))
                    case_id = str(trial.get("case_id", ""))
                    positive_wake_cases.setdefault(speaker, case_id)
            live_session = _run_live_session_checks(
                engine,
                probe,
                wake_sources,
                speakers,
                capture_device,
                playback_device,
                speech_log,
                arguments.cycles,
                wake_word,
                positive_wake_cases,
                arguments.session_startup_timeout_seconds,
            )
            results["live_session"] = live_session
            full_stack = _run_full_stack_conversations(
                engine,
                speech_log,
                fixture_manifest,
                wake_sources,
                capture_device,
                playback_device,
                available_names,
                arguments.session_startup_timeout_seconds,
            )
            results["full_stack"] = full_stack
            _write_json(arguments.raw_output, results)
            if arguments.soak_seconds > 0:
                results["soak"] = _run_soak(
                    engine,
                    probe,
                    arguments.soak_seconds,
                    arguments.output_interval_seconds,
                    arguments.resource_interval_seconds,
                    speech_log,
                    arguments.session_startup_timeout_seconds,
                )
        finally:
            queue_instrumentation.restore()
        results["status"] = "complete"
    except TimeoutError as failure:
        results["status"] = "failed"
        results["failure"] = {
            "type": type(failure).__name__,
            "message": str(failure),
        }
    except BaseException as failure:
        results["status"] = "failed"
        results["failure"] = {
            "type": type(failure).__name__,
            "message": str(failure),
        }
        raise
    finally:
        if engine is not None:
            with contextlib.suppress(Exception):
                engine.close()
        shutil.rmtree(memory_directory, ignore_errors=True)
        results["summary"] = _aggregate(results)
        _write_json(arguments.raw_output, results)
        _write_json(arguments.summary_output, results["summary"])

    print(f"Raw measurements: {arguments.raw_output}")
    print(f"Aggregated results: {arguments.summary_output}")
    print(json.dumps(results["summary"], indent=2, sort_keys=True))
    return 0 if results["summary"].get("suite_passed") is True else 1


def main(argv: Optional[list[str]] = None) -> int:
    """Run the C-Aware benchmark CLI."""
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
