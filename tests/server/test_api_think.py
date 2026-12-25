# SPDX-License-Identifier: Apache-2.0
"""Tests for Persona think API control routes."""

import asyncio
import io
import json
from typing import cast
from unittest import mock
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from celune import api
from celune.celune import Celune
from celune.pipeline.capture import active_speech_capture


class TestApiThink:
    """Tests for the ``/v1/think`` API endpoint."""

    def test_think_returns_accepted_when_persona_request_starts(self) -> None:
        """Verify the think endpoint accepts a request Celune can process."""
        previous_celune = api.server_session.bound_celune

        try:
            api.server_session.bound_celune = cast(
                Celune,
                SimpleNamespace(think=lambda content: content == "hello", dev=False),
            )
            response = api.think(api.ThinkRequest(content="hello"))
            payload = json.loads(bytes(response.body))

            assert response.status_code == 202
            assert payload == {"status": "accepted"}
        finally:
            api.server_session.bound_celune = previous_celune

    def test_think_can_return_the_generated_utterance_audio(self) -> None:
        """Return every utterance generated for the accepted Persona turn."""
        previous_celune = api.server_session.bound_celune

        def think(_content: str) -> bool:
            capture = active_speech_capture()
            assert capture is not None
            for value in (0.25, -0.25):
                stream_queue = capture.new_stream_queue()
                stream_queue.put(np.full((8, 2), value, dtype=np.float32))
                stream_queue.put(None)
            capture.finish()
            return True

        try:
            api.server_session.bound_celune = cast(
                Celune,
                SimpleNamespace(think=think, dev=False),
            )
            response = api.think(
                api.ThinkRequest(
                    content="hello",
                    return_utterance=True,
                    response_format="wav",
                )
            )
            assert isinstance(response, StreamingResponse)
            assert response.media_type == "audio/wav"

            async def collect_body() -> bytes:
                chunks: list[bytes] = []
                async for chunk in response.body_iterator:
                    chunks.append(cast(bytes, chunk))
                return b"".join(chunks)

            payload = asyncio.run(collect_body())
            assert payload[:4] == b"RIFF"
            audio, sample_rate = sf.read(io.BytesIO(payload), dtype="float32")
            assert sample_rate == 48000
            assert audio.shape == (16, 2)
            assert np.allclose(audio[:8], 0.25, atol=1 / 32768)
            assert np.allclose(audio[8:], -0.25, atol=1 / 32768)
        finally:
            api.server_session.bound_celune = previous_celune

    def test_think_returns_not_ready_when_celune_rejects_request(self) -> None:
        """Verify the think endpoint reports when Celune rejects a request."""
        previous_celune = api.server_session.bound_celune

        try:
            api.server_session.bound_celune = cast(
                Celune, SimpleNamespace(think=lambda _content: False, dev=False)
            )
            response = api.think(api.ThinkRequest(content="hello"))
            payload = json.loads(bytes(response.body))

            assert response.status_code == 409
            assert payload["error"] == "not_ready"
        finally:
            api.server_session.bound_celune = previous_celune

    def test_think_rejects_singing_backend_without_starting_persona(self) -> None:
        """Reject ordinary Persona replies while a singing backend is active."""
        previous_celune = api.server_session.bound_celune
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=True),
            think=mock.Mock(),
            dev=False,
        )
        try:
            api.server_session.bound_celune = cast(Celune, engine)
            response = api.think(api.ThinkRequest(content="hello"))
            payload = json.loads(bytes(response.body))

            assert response.status_code == 409
            assert payload["error"] == "unsupported_operation"
            engine.think.assert_not_called()
        finally:
            api.server_session.bound_celune = previous_celune

    def test_require_celune_still_guards_think_requests(self) -> None:
        """Verify the think endpoint fails when no Celune instance is bound."""
        previous_celune = api.server_session.bound_celune

        try:
            api.server_session.bound_celune = None
            with pytest.raises(HTTPException) as exc_info:
                api.think(api.ThinkRequest(content="hello"))

            assert exc_info.value.status_code == 503
        finally:
            api.server_session.bound_celune = previous_celune
