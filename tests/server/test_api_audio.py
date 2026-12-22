# SPDX-License-Identifier: Apache-2.0
"""Tests for API audio encoding helpers."""

import io
import json
import time
import queue
import asyncio
import threading
from types import SimpleNamespace
from typing import cast
from unittest import mock
from collections import deque
from collections.abc import Iterator

import numpy as np
import pytest
import soundfile as sf
from fastapi import UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from celune import api
from celune.celune import Celune
from celune.server import jobs
from celune.cedts.vpipe import VBackendPipe
from celune.server.session import ServerSession
from celune.typing.pipeline import SpeechStreamQueue

from ..celtest import celtest
from ..support import FakeBackend


class TestApiAudio:
    """Tests for API audio payload formatting."""

    @pytest.fixture(autouse=True)
    def _isolate_rate_limit_hits(self) -> Iterator[None]:
        """Keep unrelated API requests from exhausting this test client's quota."""
        previous_hits = {
            key: deque(hits) for key, hits in api.server_session.rate_limit_hits.items()
        }
        api.server_session.rate_limit_hits.clear()
        yield
        api.server_session.rate_limit_hits.clear()
        api.server_session.rate_limit_hits.update(previous_hits)

    @staticmethod
    def _wav_bytes(
        audio: np.ndarray,
        sample_rate: int = 24000,
    ) -> bytes:
        """Encode one in-memory WAV fixture for upload tests."""
        buffer = io.BytesIO()
        sf.write(buffer, audio, sample_rate, format="WAV")
        return buffer.getvalue()

    def test_openai_model_discovery_uses_the_speech_slot_resolver(self) -> None:
        """Advertise tts-1 only when the committed left slot accepts speech."""
        pipe = VBackendPipe()
        singer = FakeBackend(singing=True)
        pipe.assign("right", "singing", singer)
        engine = cast(
            Celune,
            SimpleNamespace(
                backend=None,
                backend_pipe=pipe,
                input_mode="voice_conversion",
                config={},
            ),
        )
        with mock.patch("celune.persona.impl.persona_enabled", return_value=False):
            models = api._openai_model_documents(engine)

        assert "tts-1" not in {model["id"] for model in models}

        speech_backend = FakeBackend()
        pipe.assign("left", "tts", speech_backend)
        with mock.patch("celune.persona.impl.persona_enabled", return_value=False):
            models = api._openai_model_documents(engine)
        assert "tts-1" in {model["id"] for model in models}

    @pytest.mark.parametrize(
        ("save", "expected_generation_speed"),
        ((False, 1.0), (True, 0.75)),
    )
    @pytest.mark.e2e
    @celtest("E2E: API accepts speech and serves the completed audio job")
    def test_async_speak_returns_accepted_job_and_later_audio(
        self,
        save: bool,
        expected_generation_speed: float,
    ) -> None:
        """Retrieve async audio with render-only speed applied after collection."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(np.zeros((2, 8), dtype=np.float32))
        chunks.put(np.full((2, 8), 0.25, dtype=np.float32))
        chunks.put(None)
        previous_celune = api.server_session.bound_celune
        previous_auth_token = api.server_session.auth_token
        model_ready = threading.Event()
        model_ready.set()
        say_stream = mock.Mock(return_value=chunks)

        try:
            api.server_session.auth_token = None
            api.server_session.bound_celune = cast(
                Celune,
                SimpleNamespace(
                    backend=SimpleNamespace(singing=False),
                    input_mode="text_to_speech",
                    exit_requested=False,
                    model_ready=model_ready,
                    say_lock=threading.Lock(),
                    locked=False,
                    cur_state="idle",
                    speed=1.0,
                    can_use_rubberband=True,
                    say_stream=say_stream,
                ),
            )

            def stretch_audio(
                audio: np.ndarray,
                sample_rate: int,
                speed: float,
            ) -> np.ndarray:
                assert audio.shape == (16, 2)
                assert sample_rate == 48000
                assert speed == 0.75
                return audio[:4]

            with (
                TestClient(api.api) as client,
                mock.patch(
                    "celune.audio.encoding.rb.time_stretch",
                    side_effect=stretch_audio,
                ) as time_stretch,
            ):
                response = client.post(
                    "/v1/speak/async",
                    json={"content": "hello", "save": save, "speed": 0.75},
                )
                payload = response.json()

                assert response.status_code == 202
                assert payload["status"] == "accepted"
                assert response.headers["location"] == payload["location"]

                deadline = time.monotonic() + 3
                while True:
                    result = client.get(payload["location"])
                    if result.status_code == 200:
                        break
                    if time.monotonic() >= deadline:
                        pytest.fail("async speech job did not complete")
                    time.sleep(0.01)

                assert result.status_code == 200
                assert result.content[:4] == b"fLaC"
                assert result.headers["X-Audio-Format"] == "flac-pcm24"
                assert result.headers["X-Sample-Rate"] == "48000"
                assert result.headers["X-Channels"] == "2"
                assert sf.info(io.BytesIO(result.content)).subtype == "PCM_24"
                audio, sample_rate = sf.read(
                    io.BytesIO(result.content),
                    dtype="float32",
                )
                assert sample_rate == 48000
                assert audio.shape == ((16, 2) if save else (4, 2))
                assert say_stream.call_args.kwargs["speed"] == expected_generation_speed
                if save:
                    time_stretch.assert_not_called()
                else:
                    time_stretch.assert_called_once()
        finally:
            api.server_session.bound_celune = previous_celune
            api.server_session.auth_token = previous_auth_token
            api.server_session.speech_jobs.clear()

    def test_speak_wakes_before_backend_availability_check(self) -> None:
        """Wake sleeping speech resources before returning an unavailable conflict."""
        previous_celune = api.server_session.bound_celune
        chunks: SpeechStreamQueue = queue.Queue()
        backend = FakeBackend()
        pipe = VBackendPipe()
        calls: list[str] = []
        engine = SimpleNamespace(backend_pipe=pipe, sleeping=True)

        def wake() -> bool:
            calls.append("wake")
            engine.sleeping = False
            engine.backend = backend
            pipe.assign("left", "tts", backend)
            return True

        def say_stream(_content: str, **_kwargs: bool) -> SpeechStreamQueue:
            calls.append("say")
            return chunks

        engine.wake_from_sleep = wake
        engine.say_stream = say_stream
        api.server_session.bound_celune = cast(Celune, engine)
        try:
            response = api.speak(api.SpeakRequest(content="hello"))
        finally:
            api.server_session.bound_celune = previous_celune

        assert isinstance(response, StreamingResponse)
        assert calls == ["wake", "say"]

    def test_speak_non_blocking_uses_the_shared_speech_job_path(self) -> None:
        """Accept async job behavior through the primary speech route parameter."""
        previous_celune = api.server_session.bound_celune
        previous_token = api.server_session.auth_token
        api.server_session.auth_token = None
        api.server_session.bound_celune = cast(
            Celune,
            SimpleNamespace(
                backend=SimpleNamespace(singing=False),
                input_mode="text_to_speech",
            ),
        )
        try:
            with (
                TestClient(api.api) as client,
                mock.patch.object(
                    api, "_enqueue_speech_job", return_value=True
                ) as enqueue,
            ):
                response = client.post(
                    "/v1/speak",
                    json={"content": "hello", "non_blocking": True, "pause": 0.2},
                )
        finally:
            api.server_session.bound_celune = previous_celune
            api.server_session.auth_token = previous_token

        assert response.status_code == 202
        payload = response.json()
        assert payload["status"] == "accepted"
        assert payload["location"].startswith("/v1/speak/jobs/")
        enqueue.assert_called_once()
        assert enqueue.call_args.kwargs["pause"] == 0.2

    def test_speech_routes_reject_active_singing_backend_without_queueing(self) -> None:
        """Require CESN requests to use the dedicated singing endpoint."""
        previous_celune = api.server_session.bound_celune
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=True),
            say_stream=mock.Mock(),
            dev=False,
        )
        api.server_session.bound_celune = cast(Celune, engine)
        try:
            with mock.patch.object(api, "_enqueue_speech_job") as enqueue:
                responses = (
                    api.speak(api.SpeakRequest(content="hello")),
                    api.speak_async(api.SpeakRequest(content="hello")),
                )

            for response in responses:
                payload = json.loads(bytes(response.body))
                assert response.status_code == 409
                assert payload["error"] == "unsupported_operation"
                assert payload["message"] == (
                    "Use /v1/sing with CESN while a singing backend is active."
                )
            enqueue.assert_not_called()
        finally:
            api.server_session.bound_celune = previous_celune

        engine.say_stream.assert_not_called()

    def test_uploaded_audio_is_rejected_before_decode_when_sample_count_is_too_large(
        self,
    ) -> None:
        """Inspect audio metadata before allocating the decoded waveform."""
        metadata = SimpleNamespace(frames=16 * 1024 * 1024 + 1, channels=1)
        with (
            mock.patch("celune.webui.actions.sf.info", return_value=metadata),
            mock.patch("celune.webui.actions.sf.read") as read_audio,
            pytest.raises(api.AudioUploadLimitError),
        ):
            api.decode_uploaded_audio(b"audio")

        read_audio.assert_not_called()

    def test_upload_body_limit_rejects_oversized_multipart_before_route(self) -> None:
        """Reject oversized HTTP bodies before Starlette spools multipart files."""
        previous_limit = api.server_session.max_sfx_upload_bytes
        previous_token = api.server_session.auth_token
        api.server_session.max_sfx_upload_bytes = 1024
        api.server_session.auth_token = None
        try:
            with TestClient(api.api) as client:
                response = client.post(
                    "/v1/sfx",
                    files={"file": ("large.wav", b"x" * (66 * 1024), "audio/wav")},
                )
        finally:
            api.server_session.max_sfx_upload_bytes = previous_limit
            api.server_session.auth_token = previous_token

        assert response.status_code == 413
        assert response.json()["error"] == "request_too_large"

    def test_rest_generation_requests_have_text_and_message_bounds(self) -> None:
        """Reject oversized text and chat item collections during model validation."""
        with pytest.raises(ValueError):
            api.SpeakRequest(content="x" * 65_537)
        for pause in (True, -0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                api.SpeakRequest(content="hello", pause=pause)
        assert api.SpeakRequest(content="hello", pause=0.2).pause == 0.2
        assert api.SpeakRequest(content="hello").speed is None
        for speed in (True, 0.2, 4.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                api.SpeakRequest(content="hello", speed=speed)
        with pytest.raises(ValueError):
            api.OpenAISpeechRequest(
                model="celune",
                input="x" * 65_537,
                voice="balanced",
            )
        with pytest.raises(ValueError):
            api.OpenAIChatCompletionRequest(
                model="celune",
                messages=[
                    api.OpenAIChatMessage(role="user", content="x") for _ in range(65)
                ],
            )

    def test_speech_job_queue_retains_pause_for_deferred_dispatch(self) -> None:
        """Store the requested pause on the accepted job before dispatch."""
        session = ServerSession()
        thread = mock.Mock()
        thread.is_alive.return_value = False
        with (
            mock.patch.object(api.server_jobs, "delete_expired_speech_jobs"),
            mock.patch.object(api.threading, "Thread", return_value=thread) as factory,
        ):
            assert api._enqueue_speech_job(
                "job-id",
                "hello",
                True,
                "flac",
                pause=0.2,
                session=session,
            )

        assert session.speech_jobs["job-id"].pause == 0.2
        assert session.speech_job_queue == deque([("job-id", "hello", True, "flac")])
        factory.assert_called_once()
        thread.start.assert_called_once()

    def test_speech_job_ttl_preserves_active_jobs_and_expires_terminal_jobs(
        self,
    ) -> None:
        """Keep queued work alive and base terminal retention on its last update."""
        previous_ttl = api.server_session.speech_job_ttl_seconds
        api.server_session.speech_job_ttl_seconds = 10
        api.server_session.speech_jobs.clear()
        try:
            api.server_session.speech_jobs["queued"] = api.SpeechJob(
                status="queued",
                created_at=time.time() - 100,
            )
            api.server_session.speech_jobs["running"] = api.SpeechJob(
                status="running",
                created_at=time.time() - 100,
            )
            api.server_session.speech_jobs["completed"] = api.SpeechJob(
                status="completed",
                created_at=time.time() - 100,
                updated_at=time.time(),
            )

            jobs.delete_expired_speech_jobs(time.time(), api.server_session)

            assert set(api.server_session.speech_jobs) == {
                "queued",
                "running",
                "completed",
            }
            api.server_session.speech_jobs["completed"].updated_at = time.time() - 11
            jobs.delete_expired_speech_jobs(time.time(), api.server_session)
            assert "completed" not in api.server_session.speech_jobs
        finally:
            api.server_session.speech_job_ttl_seconds = previous_ttl
            api.server_session.speech_jobs.clear()

    def test_terminal_speech_jobs_are_bounded_by_count_and_audio_size(self) -> None:
        """Prune the oldest completed jobs while preserving active work."""
        session = ServerSession()
        now = time.time()
        session.speech_jobs.update(
            {
                "oldest": api.SpeechJob(
                    status="completed",
                    created_at=now - 4,
                    updated_at=now - 4,
                    audio=b"aa",
                ),
                "older": api.SpeechJob(
                    status="cancelled",
                    created_at=now - 3,
                    updated_at=now - 3,
                    audio=b"bb",
                ),
                "newer": api.SpeechJob(
                    status="completed",
                    created_at=now - 2,
                    updated_at=now - 2,
                    audio=b"cc",
                ),
                "newest": api.SpeechJob(
                    status="completed",
                    created_at=now - 1,
                    updated_at=now - 1,
                    audio=b"dd",
                ),
                "active": api.SpeechJob(status="running", created_at=now - 5),
            }
        )

        with (
            mock.patch.object(jobs, "MAX_RETAINED_SPEECH_JOBS", 3),
            mock.patch.object(jobs, "MAX_RETAINED_SPEECH_JOB_AUDIO_BYTES", 4),
        ):
            jobs.delete_expired_speech_jobs(now, session)

        assert set(session.speech_jobs) == {"newer", "newest", "active"}
        assert (
            sum(len(job.audio) for job in session.speech_jobs.values() if job.audio)
            == 4
        )

    def test_speech_job_lookup_expires_old_jobs(self) -> None:
        """Verify async speech jobs are removed after their in-memory TTL."""
        previous_ttl = api.server_session.speech_job_ttl_seconds
        api.server_session.speech_job_ttl_seconds = 10
        api.server_session.speech_jobs.clear()
        try:
            api.server_session.speech_jobs["old"] = api.SpeechJob(
                status="completed",
                created_at=time.time() - 11,
                audio=b"old",
            )
            api.server_session.speech_jobs["fresh"] = api.SpeechJob(
                status="completed",
                created_at=time.time(),
                audio=b"fresh",
            )

            assert jobs.speech_job_snapshot("old") is None
            assert "old" not in api.server_session.speech_jobs
            assert jobs.speech_job_snapshot("fresh") is not None
        finally:
            api.server_session.speech_job_ttl_seconds = previous_ttl
            api.server_session.speech_jobs.clear()

    def test_convert_route_rejects_requests_outside_voice_conversion_mode(self) -> None:
        """Verify VC conversion uploads are rejected while running in TTS mode."""
        previous_celune = api.server_session.bound_celune
        audio = np.zeros((24, 2), dtype=np.float32)

        try:
            api.server_session.bound_celune = cast(
                Celune,
                SimpleNamespace(
                    input_mode="text_to_speech",
                    dev=False,
                ),
            )
            response = asyncio.run(
                api.convert_audio(
                    UploadFile(
                        file=io.BytesIO(self._wav_bytes(audio)),
                        filename="fixture.wav",
                    )
                )
            )
        finally:
            api.server_session.bound_celune = previous_celune

        assert response.status_code == 409
        payload = json.loads(bytes(cast(JSONResponse, response).body))
        assert "I am not currently able" in payload["message"]

    @pytest.mark.e2e
    @celtest("E2E: API converts an uploaded WAV into playable FLAC")
    def test_convert_route_returns_converted_audio(self) -> None:
        """Upload audio over HTTP and receive Celune's playable FLAC format."""
        previous_celune = api.server_session.bound_celune
        previous_auth_token = api.server_session.auth_token
        source_audio = np.zeros((24, 2), dtype=np.float32)
        converted_audio = np.ones((12, 2), dtype=np.float32) * 0.25

        try:
            api.server_session.auth_token = None
            api.server_session.bound_celune = cast(
                Celune,
                SimpleNamespace(
                    input_mode="voice_conversion",
                    dev=False,
                    convert_audio=mock.Mock(
                        return_value=SimpleNamespace(
                            audio=converted_audio,
                            sample_rate=24000,
                            label="fixture.wav",
                        )
                    ),
                ),
            )
            with TestClient(api.api) as client:
                response = client.post(
                    "/v1/convert",
                    files={
                        "file": (
                            "fixture.wav",
                            self._wav_bytes(source_audio, sample_rate=44100),
                            "audio/wav",
                        )
                    },
                )
        finally:
            api.server_session.bound_celune = previous_celune
            api.server_session.auth_token = previous_auth_token

        assert response.status_code == 200
        assert response.headers["x-sample-rate"] == "48000"
        payload = response.content
        assert payload[:4] == b"fLaC"
        decoded_audio, sample_rate = sf.read(
            io.BytesIO(payload),
            dtype="float32",
        )
        assert sample_rate == 48000
        assert decoded_audio.shape == (24, 2)
