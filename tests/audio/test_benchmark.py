# SPDX-License-Identifier: Apache-2.0
"""Tests for safe failure handling in the C-Aware benchmark harness."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import cast
from unittest import mock

import numpy as np
import pytest

from celune.audio.session import VoiceSession, VoiceSessionState
from celune.celune import Celune
from celune.typing.common import JSON, JSONSerializable
from scripts.benchmark_c_aware import SpeechLog, _aggregate, _stop_session
from scripts.c_aware.conversation import (
    CaptureFactory,
    FullStackConversationProbe,
    RmsCalculator,
    SpeechTiming,
    StimulusPlayer,
    StimulusSynthesizer,
    run_full_stack_conversations,
)


def test_speech_log_captures_structured_pipeline_timing() -> None:
    """Retain debug timing fields for the next C-Aware benchmark report."""
    speech_log = SpeechLog()
    stages = {"ttfp_ms": 2470.0, "backend_chunk_ms": 35.0}

    speech_log(
        "[PIPELINE_TIMING] " + json.dumps(stages),
        loglevel="debug",
    )

    assert speech_log.snapshot()["pipeline_timing_ms"] == stages


def test_c_aware_summary_aggregates_pipeline_stage_timings() -> None:
    """Expose stage percentiles alongside the aggregate TTFP metrics."""
    summary = _aggregate(
        cast(
            JSON,
            {
                "tts_latency": {
                    "trials": [
                        {
                            "warmup": False,
                            "pipeline_timing_ms": {
                                "backend_chunk_ms": 40.0,
                                "output_queue_wait_ms": 12.0,
                            },
                        },
                        {
                            "warmup": False,
                            "pipeline_timing_ms": {
                                "backend_chunk_ms": 60.0,
                                "output_queue_wait_ms": 18.0,
                            },
                        },
                    ]
                }
            },
        )
    )

    tts_summary = cast(dict[str, JSONSerializable], summary["tts_latency"])
    stage_summary = cast(dict[str, JSONSerializable], tts_summary["pipeline_timing_ms"])
    backend_chunk = cast(dict[str, JSONSerializable], stage_summary["backend_chunk_ms"])
    assert backend_chunk["count"] == 2
    assert backend_chunk["median"] == 50.0


def test_stop_session_fails_instead_of_reusing_a_busy_microphone() -> None:
    """Reject a session that remains stopping after the benchmark timeout."""
    session = SimpleNamespace(
        state=VoiceSessionState.STOPPING,
        cancel=mock.Mock(),
        stop=mock.Mock(),
    )

    with pytest.raises(TimeoutError, match="(?i)stopping the benchmark"):
        _stop_session(
            cast(VoiceSession, session),
            discard=True,
            timeout_seconds=0.0,
        )

    session.cancel.assert_called_once_with()


def test_full_stack_stop_fails_if_engine_session_is_still_stopping() -> None:
    """Do not let later scenarios run while an engine session owns resources."""
    engine = SimpleNamespace(
        voice_session_state=VoiceSessionState.STOPPING.value,
        cancel_voice_session=mock.Mock(),
    )
    probe = FullStackConversationProbe(
        cast(Celune, engine),
        cast(SpeechTiming, SimpleNamespace()),
        0,
        0,
        cast(CaptureFactory, mock.Mock()),
        cast(StimulusSynthesizer, mock.Mock()),
        cast(StimulusPlayer, mock.Mock()),
        cast(RmsCalculator, mock.Mock()),
        48_000,
        wake_word="Cel",
        shutdown_timeout_seconds=0.0,
    )

    with pytest.raises(TimeoutError, match="before another session starts"):
        probe.stop()

    engine.cancel_voice_session.assert_called_once_with()


def test_full_stack_skips_scenarios_after_negative_wake_startup_failure() -> None:
    """Do not repeatedly attempt sessions after the initial startup fails."""
    engine = SimpleNamespace(
        persona_ready=True,
        voice_session_state=VoiceSessionState.OFF.value,
        start_voice_session=mock.Mock(return_value=False),
        cancel_voice_session=mock.Mock(),
    )
    fixture_manifest = cast(
        JSON,
        {
            "wake_word": "Cel",
            "sapi_speakers": [{"name": "Microsoft SAPI"}],
            "conversation_scenarios": [
                {
                    "id": "first",
                    "speaker": "Microsoft SAPI",
                    "turns": [{"id": "turn-1", "text": "A test prompt."}],
                },
                {
                    "id": "second",
                    "speaker": "Microsoft SAPI",
                    "turns": [{"id": "turn-2", "text": "Another test prompt."}],
                },
            ],
        },
    )
    speech_log = SimpleNamespace(
        first_playback=threading.Event(),
        playback_done=threading.Event(),
        reset=mock.Mock(),
        snapshot=mock.Mock(return_value={}),
    )

    result = run_full_stack_conversations(
        cast(Celune, engine),
        cast(SpeechTiming, speech_log),
        fixture_manifest,
        {"Microsoft SAPI|negative_ceiling": np.ones(160, dtype=np.float32)},
        0,
        0,
        cast(CaptureFactory, mock.Mock()),
        cast(StimulusSynthesizer, mock.Mock()),
        cast(StimulusPlayer, mock.Mock()),
        cast(RmsCalculator, mock.Mock()),
        48_000,
        {"Microsoft SAPI"},
    )

    negative_wake = cast(dict[str, JSONSerializable], result["negative_wake"])
    scenarios = cast(list[JSONSerializable], result["scenarios"])
    assert negative_wake["status"] == "startup_failed"
    assert len(scenarios) == 2
    assert all(
        cast(dict[str, JSONSerializable], scenario)["status"]
        == "skipped_after_startup_failure"
        for scenario in scenarios
    )
    engine.start_voice_session.assert_called_once()
    engine.cancel_voice_session.assert_called_once_with()
