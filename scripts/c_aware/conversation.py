# SPDX-License-Identifier: Apache-2.0
"""Full-stack spoken-conversation probes for C-Aware hardware benchmarks."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from typing import Optional, Protocol, cast

import numpy as np
import sounddevice as sd

from celune.audio.session import VoiceSessionState, default_wake_word
from celune.celune import Celune
from celune.typing.common import JSON, JSONSerializable


class SpeechTiming(Protocol):
    """Timing events emitted by Celune speech generation and playback."""

    first_playback: threading.Event
    playback_done: threading.Event

    def reset(self) -> None:
        """Clear measurements for the next turn."""

    def snapshot(self) -> JSON:
        """Return the active speech request's timing values."""


class AudioCapture(Protocol):
    """Minimum capture interface required by a conversation probe."""

    def start(self) -> None:
        """Start capturing the selected virtual-cable input."""

    def clear(self) -> None:
        """Discard input samples before the assistant response."""

    def snapshot(self) -> tuple[np.ndarray, Optional[float], int]:
        """Return captured samples, first signal time, and overflow count."""

    def close(self) -> None:
        """Close the virtual-cable input stream."""


CaptureFactory = Callable[[int], AudioCapture]
StimulusSynthesizer = Callable[[str, str], tuple[np.ndarray, int]]
StimulusPlayer = Callable[[np.ndarray, int, int], None]
RmsCalculator = Callable[[np.ndarray], float]


def _wait_engine_session_state(
    engine: Celune,
    target: VoiceSessionState,
    timeout: float,
) -> bool:
    """Wait for the engine-owned production voice session to reach a state."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        state = engine.voice_session_state
        if state == target.value:
            return True
        if state == VoiceSessionState.ERROR.value:
            return False
        time.sleep(0.01)
    return engine.voice_session_state == target.value


def _persona_response_since(
    engine: Celune,
    starting_index: int,
    timeout: float,
) -> tuple[Optional[str], Optional[float]]:
    """Wait for a new assistant message in the real Persona conversation history."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        history = getattr(engine, "persona_history", None)
        if isinstance(history, list):
            for message in reversed(history[starting_index:]):
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip(), time.perf_counter()
        time.sleep(0.05)
    return None, None


def _text_matches_any(text: str, values: JSONSerializable) -> bool:
    """Return whether any expected phrase occurs in normalized text."""
    if not isinstance(values, list):
        return True
    expected = [value.casefold() for value in values if isinstance(value, str)]
    if not expected:
        return True
    normalized = " ".join(text.casefold().split())
    return any(" ".join(value.split()) in normalized for value in expected)


def _text_matches_all(text: str, values: JSONSerializable) -> bool:
    """Return whether every expected phrase occurs in normalized text."""
    if not isinstance(values, list):
        return True
    expected = [value.casefold() for value in values if isinstance(value, str)]
    normalized = " ".join(text.casefold().split())
    return all(" ".join(value.split()) in normalized for value in expected)


class FullStackConversationProbe:
    """Exercise the engine-owned voice session through ASR, Persona, and TTS."""

    def __init__(
        self,
        engine: Celune,
        speech_log: SpeechTiming,
        capture_device: int,
        playback_device: int,
        capture_factory: CaptureFactory,
        synthesize: StimulusSynthesizer,
        play: StimulusPlayer,
        rms: RmsCalculator,
        sample_rate: int,
        wake_word: Optional[str] = None,
        wake_attempt_limit: int = 3,
        wake_activation_timeout_seconds: float = 5.0,
        startup_timeout_seconds: float = 240.0,
        shutdown_timeout_seconds: float = 5.0,
    ) -> None:
        self.engine = engine
        self.speech_log = speech_log
        self.capture_device = capture_device
        self.playback_device = playback_device
        self.capture_factory = capture_factory
        self.synthesize = synthesize
        self.play = play
        self.rms = rms
        self.sample_rate = sample_rate
        self.wake_word = (
            wake_word.strip()
            if isinstance(wake_word, str) and wake_word.strip()
            else default_wake_word(engine)
        )
        self.wake_attempt_limit = max(1, wake_attempt_limit)
        self.wake_activation_timeout_seconds = max(0.1, wake_activation_timeout_seconds)
        self.startup_timeout_seconds = max(0.1, startup_timeout_seconds)
        self.shutdown_timeout_seconds = max(0.0, shutdown_timeout_seconds)
        self._active_event = threading.Event()
        self._completed_condition = threading.Condition()
        self._completed: list[dict[str, JSONSerializable]] = []
        self._active_capture: Optional[AudioCapture] = None
        self._state_lock = threading.Lock()
        self.state_transitions: list[JSONSerializable] = []
        self.errors: list[JSONSerializable] = []

    def _on_state(self, state: str) -> None:
        """Collect actual production-session lifecycle transitions."""
        with self._state_lock:
            self.state_transitions.append({"state": state, "at": time.perf_counter()})
        if state == VoiceSessionState.ACTIVE.value:
            self._active_event.set()

    def _on_complete(self, transcript: str, error: Optional[Exception]) -> None:
        """Record real Whisper results before Celune submits them to Persona."""
        completed_at = time.perf_counter()
        with self._completed_condition:
            capture = self._active_capture
            if capture is not None:
                capture.clear()
            self._completed.append(
                {
                    "transcript": transcript,
                    "error": (
                        None if error is None else f"{type(error).__name__}: {error}"
                    ),
                    "completed_at": completed_at,
                }
            )
            self._completed_condition.notify_all()

    def _on_error(self, error: Exception) -> None:
        """Retain real voice-session failures for the JSON report."""
        with self._state_lock:
            self.errors.append({"type": type(error).__name__, "message": str(error)})

    def start(self) -> tuple[float, bool]:
        """Start Celune's public voice-session entrypoint and wait until armed."""
        started_at = time.perf_counter()
        self._active_event.clear()
        accepted = self.engine.start_voice_session(
            wake_word=self.wake_word,
            on_complete=self._on_complete,
            on_error=self._on_error,
            on_state=self._on_state,
        )
        armed = accepted and _wait_engine_session_state(
            self.engine,
            VoiceSessionState.ARMED,
            self.startup_timeout_seconds,
        )
        return time.perf_counter() - started_at, armed

    def stop(self) -> float:
        """Cancel the engine-owned session and wait for its worker to close."""
        started_at = time.perf_counter()
        self.engine.cancel_voice_session()
        remaining = max(
            0.0,
            started_at + self.shutdown_timeout_seconds - time.perf_counter(),
        )
        stopped = _wait_engine_session_state(
            self.engine,
            VoiceSessionState.OFF,
            remaining,
        )
        if not stopped:
            raise TimeoutError(
                "engine voice-session worker did not reach OFF within "
                f"{self.shutdown_timeout_seconds:.1f} seconds. "
                "Stopping the benchmark before another session starts"
            )
        return time.perf_counter() - started_at

    def run_negative_wake(self, speaker: str, source: np.ndarray) -> JSON:
        """Verify a near-miss spoken through the real listener stays unhandled."""
        startup_seconds, armed = self.start()
        if not armed:
            stop_seconds = self.stop()
            return {
                "speaker": speaker,
                "status": "startup_failed",
                "startup_to_armed_seconds": startup_seconds,
                "stop_to_off_seconds": stop_seconds,
                "passed": False,
            }
        with self._completed_condition:
            completed_before = len(self._completed)
        history = getattr(self.engine, "persona_history", None)
        history_before = len(history) if isinstance(history, list) else 0
        result: JSON = {}
        try:
            self.play(source, self.sample_rate, self.playback_device)
            sd.wait()
            time.sleep(1.0)
            with self._completed_condition:
                no_completion = len(self._completed) == completed_before
            current_history = getattr(self.engine, "persona_history", None)
            no_response = (
                not isinstance(current_history, list)
                or len(current_history) == history_before
            )
            still_armed = (
                self.engine.voice_session_state == VoiceSessionState.ARMED.value
            )
            passed = no_completion and no_response and still_armed
            result = {
                "speaker": speaker,
                "status": "passed" if passed else "false_activation",
                "passed": passed,
                "startup_to_armed_seconds": startup_seconds,
                "transcription_completed": not no_completion,
                "persona_response_created": not no_response,
                "session_state": self.engine.voice_session_state,
            }
        except (
            OSError,
            RuntimeError,
            sd.PortAudioError,
            subprocess.SubprocessError,
        ) as error:
            result = {
                "speaker": speaker,
                "status": "error",
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
            }
        finally:
            stop_seconds = self.stop()
        result["stop_to_off_seconds"] = stop_seconds
        return result

    def run_turn(self, speaker: str, turn: dict[str, JSONSerializable]) -> JSON:
        """Inject one spoken prompt and verify ASR, Persona, TTS, and loopback."""
        turn_id = str(turn.get("id", "unknown"))
        text = str(turn.get("text", ""))
        if not text.strip():
            return {"turn_id": turn_id, "status": "invalid_fixture", "passed": False}
        capture: Optional[AudioCapture] = None
        try:
            audio, sample_rate = self.synthesize(speaker, text)
            stimulus_rms = self.rms(audio)
            if stimulus_rms <= 0.00001:
                return {
                    "turn_id": turn_id,
                    "status": "silent_stimulus",
                    "passed": False,
                    "stimulus_rms": stimulus_rms,
                }
            capture = self.capture_factory(self.capture_device)
            capture.start()
            with self._completed_condition:
                completed_before = len(self._completed)
                self._active_capture = capture
            history = getattr(self.engine, "persona_history", None)
            history_before = len(history) if isinstance(history, list) else 0
            self.speech_log.reset()
            session_active = (
                self.engine.voice_session_state == VoiceSessionState.ACTIVE.value
            )
            wake_detected = session_active
            wake_attempts = 0
            stimulus_started: Optional[float] = None
            if session_active:
                capture.clear()
                stimulus_started = time.perf_counter()
                self.play(audio, sample_rate, self.playback_device)
                sd.wait()
            else:
                self._active_event.clear()
                for attempt in range(1, self.wake_attempt_limit + 1):
                    capture.clear()
                    attempt_started = time.perf_counter()
                    self.play(audio, sample_rate, self.playback_device)
                    sd.wait()
                    wake_attempts = attempt
                    if self._active_event.wait(self.wake_activation_timeout_seconds):
                        wake_detected = True
                        stimulus_started = attempt_started
                        break
                    if self.engine.voice_session_state == VoiceSessionState.ERROR.value:
                        break
            if not wake_detected:
                capture.clear()
            turn_deadline = (stimulus_started or time.perf_counter()) + 180.0
            if wake_detected:
                with self._completed_condition:
                    received = self._completed_condition.wait_for(
                        lambda: len(self._completed) > completed_before,
                        timeout=max(0.0, turn_deadline - time.perf_counter()),
                    )
                    completion = (
                        dict(self._completed[completed_before]) if received else {}
                    )
            else:
                received = False
                completion = {}
            transcript = str(completion.get("transcript", ""))
            transcript_error = completion.get("error")
            completion_value = completion.get("completed_at")
            transcript_at = (
                float(completion_value)
                if isinstance(completion_value, (int, float))
                else None
            )
            if received and transcript and transcript_error is None:
                response, response_at = _persona_response_since(
                    self.engine,
                    history_before,
                    max(0.0, turn_deadline - time.perf_counter()),
                )
            else:
                response, response_at = None, None
            if response is not None:
                first_audio_ready = self.speech_log.first_playback.wait(
                    max(0.0, turn_deadline - time.perf_counter())
                )
                playback_done = (
                    first_audio_ready
                    and self.speech_log.playback_done.wait(
                        max(0.0, turn_deadline - time.perf_counter())
                    )
                )
            else:
                first_audio_ready = False
                playback_done = False
            timing = self.speech_log.snapshot()
            idle = playback_done and self.engine.wait_until_idle(
                timeout=max(0.0, turn_deadline - time.perf_counter()),
                wait_for_speech=True,
            )
            if not received:
                capture.clear()
            captured_audio, first_signal_at, overflows = capture.snapshot()
            capture_rms = self.rms(captured_audio)
            capture_peak = (
                float(np.max(np.abs(captured_audio))) if captured_audio.size else 0.0
            )
            expected_transcript = _text_matches_any(
                transcript,
                turn.get("expected_transcript_any", []),
            )
            response_matches = _text_matches_any(
                response or "",
                turn.get("expected_response_any", []),
            ) and _text_matches_all(
                response or "",
                turn.get("expected_response_all", []),
            )
            captured_output = bool(captured_audio.size and capture_peak >= 0.001)
            passed = bool(
                wake_detected
                and received
                and transcript
                and transcript_error is None
                and expected_transcript
                and response
                and response_matches
                and playback_done
                and idle
                and captured_output
            )
            ttfp_at = timing.get("ttfp_at")
            playback_done_at = timing.get("playback_done_at")
            return {
                "turn_id": turn_id,
                "status": "passed" if passed else "failed",
                "passed": passed,
                "input_text": text,
                "wake_word": self.wake_word,
                "wake_detected": wake_detected,
                "wake_attempts": wake_attempts,
                "transcript": transcript,
                "transcription_error": transcript_error,
                "expected_transcript_match": expected_transcript,
                "response_text": response,
                "expected_response_match": response_matches,
                "persona_response_received": response is not None,
                "speech_playback_completed": playback_done and idle,
                "captured_response_audio": captured_output,
                "captured_response_rms": capture_rms,
                "captured_response_peak": capture_peak,
                "captured_response_samples": captured_audio.size,
                "capture_overflows": overflows,
                "transcription_latency_ms": (
                    (transcript_at - stimulus_started) * 1000.0
                    if transcript_at is not None and stimulus_started is not None
                    else None
                ),
                "persona_latency_ms": (
                    (response_at - transcript_at) * 1000.0
                    if response_at is not None and transcript_at is not None
                    else None
                ),
                "ttfp_after_transcript_ms": (
                    (float(ttfp_at) - transcript_at) * 1000.0
                    if isinstance(ttfp_at, (int, float)) and transcript_at is not None
                    else None
                ),
                "pipeline_timing_ms": timing.get("pipeline_timing_ms"),
                "end_to_end_playback_ms": (
                    (float(playback_done_at) - stimulus_started) * 1000.0
                    if (
                        isinstance(playback_done_at, (int, float))
                        and stimulus_started is not None
                    )
                    else None
                ),
                "capture_first_audio_after_asr_ms": (
                    (first_signal_at - transcript_at) * 1000.0
                    if first_signal_at is not None and transcript_at is not None
                    else None
                ),
                "session_state_after_turn": self.engine.voice_session_state,
            }
        except (
            OSError,
            RuntimeError,
            ValueError,
            sd.PortAudioError,
            subprocess.SubprocessError,
        ) as error:
            return {
                "turn_id": turn_id,
                "status": "error",
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
            }
        finally:
            with self._completed_condition:
                if self._active_capture is capture:
                    self._active_capture = None
            if capture is not None:
                capture.close()


def run_full_stack_conversations(
    engine: Celune,
    speech_log: SpeechTiming,
    fixture_manifest: JSON,
    wake_sources: dict[str, np.ndarray],
    capture_device: int,
    playback_device: int,
    capture_factory: CaptureFactory,
    synthesize: StimulusSynthesizer,
    play: StimulusPlayer,
    rms: RmsCalculator,
    sample_rate: int,
    available_speakers: set[str],
    startup_timeout_seconds: float = 240.0,
) -> JSON:
    """Run consent-cleared, real-ASR, real-Persona multi-turn scenarios."""
    wake_word_value = fixture_manifest.get("wake_word")
    wake_word = (
        wake_word_value.strip()
        if isinstance(wake_word_value, str) and wake_word_value.strip()
        else None
    )
    probe = FullStackConversationProbe(
        engine,
        speech_log,
        capture_device,
        playback_device,
        capture_factory,
        synthesize,
        play,
        rms,
        sample_rate,
        wake_word=wake_word,
        startup_timeout_seconds=startup_timeout_seconds,
    )
    negative_speaker = ""
    speakers = cast(list[JSONSerializable], fixture_manifest.get("sapi_speakers", []))
    for raw_speaker in speakers:
        speaker = str(cast(dict[str, JSONSerializable], raw_speaker).get("name", ""))
        if (
            speaker in available_speakers
            and f"{speaker}|negative_ceiling" in wake_sources
        ):
            negative_speaker = speaker
            break
    negative_source = wake_sources.get(f"{negative_speaker}|negative_ceiling")
    negative_wake: JSON = (
        probe.run_negative_wake(negative_speaker, negative_source)
        if negative_speaker and negative_source is not None
        else {"status": "skipped_no_sapi_fixture", "passed": False}
    )
    scenario_results: list[JSONSerializable] = []
    scenarios = cast(
        list[JSONSerializable], fixture_manifest.get("conversation_scenarios", [])
    )
    if negative_wake.get("status") == "startup_failed":
        scenarios_to_skip = scenarios
        skip_reason = "the negative-wake session failed to start"
    else:
        scenarios_to_skip = []
        skip_reason = "a preceding conversation session failed to start"
    for raw_scenario in scenarios_to_skip:
        scenario = cast(dict[str, JSONSerializable], raw_scenario)
        scenario_results.append(
            {
                "scenario_id": str(scenario.get("id", "unknown")),
                "speaker": str(scenario.get("speaker", "")),
                "status": "skipped_after_startup_failure",
                "passed": False,
                "reason": skip_reason,
            }
        )
    if not scenarios_to_skip:
        for scenario_index, raw_scenario in enumerate(scenarios):
            scenario = cast(dict[str, JSONSerializable], raw_scenario)
            scenario_id = str(scenario.get("id", "unknown"))
            speaker = str(scenario.get("speaker", ""))
            turns = cast(list[JSONSerializable], scenario.get("turns", []))
            if speaker not in available_speakers:
                scenario_results.append(
                    {
                        "scenario_id": scenario_id,
                        "speaker": speaker,
                        "status": "skipped_voice_unavailable",
                        "passed": False,
                    }
                )
                continue
            startup_seconds, armed = probe.start()
            turn_results: list[JSONSerializable] = []
            if armed:
                for raw_turn in turns:
                    turn = cast(dict[str, JSONSerializable], raw_turn)
                    result = probe.run_turn(speaker, turn)
                    turn_results.append(result)
                    if result.get("passed") is not True:
                        break
            stop_seconds = probe.stop()
            passed = bool(armed and turns and len(turn_results) == len(turns)) and all(
                cast(dict[str, JSONSerializable], result).get("passed") is True
                for result in turn_results
            )
            scenario_results.append(
                {
                    "scenario_id": scenario_id,
                    "speaker": speaker,
                    "status": (
                        "passed" if passed else "failed" if armed else "startup_failed"
                    ),
                    "passed": passed,
                    "startup_to_armed_seconds": startup_seconds,
                    "stop_to_off_seconds": stop_seconds,
                    "turns": turn_results,
                }
            )
            if not armed:
                for raw_skipped in scenarios[scenario_index + 1 :]:
                    skipped = cast(dict[str, JSONSerializable], raw_skipped)
                    scenario_results.append(
                        {
                            "scenario_id": str(skipped.get("id", "unknown")),
                            "speaker": str(skipped.get("speaker", "")),
                            "status": "skipped_after_startup_failure",
                            "passed": False,
                            "reason": skip_reason,
                        }
                    )
                break
    passed = (
        negative_wake.get("passed") is True
        and bool(scenario_results)
        and all(
            cast(dict[str, JSONSerializable], result).get("passed") is True
            for result in scenario_results
        )
    )
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "persona_model_ready": engine.persona_ready,
        "wake_word": probe.wake_word,
        "asr_inference_performed": any(
            bool(cast(dict[str, JSONSerializable], turn).get("transcript"))
            for scenario in scenario_results
            for turn in cast(
                list[JSONSerializable],
                cast(dict[str, JSONSerializable], scenario).get("turns", []),
            )
        ),
        "persona_response_performed": any(
            bool(cast(dict[str, JSONSerializable], turn).get("response_text"))
            for scenario in scenario_results
            for turn in cast(
                list[JSONSerializable],
                cast(dict[str, JSONSerializable], scenario).get("turns", []),
            )
        ),
        "negative_wake": negative_wake,
        "scenarios": scenario_results,
        "state_transitions": probe.state_transitions,
        "session_errors": probe.errors,
    }
