# SPDX-License-Identifier: Apache-2.0
"""Tests for Celune's Model Context Protocol tools."""

import queue
import base64
import asyncio
from types import SimpleNamespace
from typing import Optional, cast
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import mcp.types as mcp_types
import mcp.server.mcpserver.exceptions as mcp_exceptions
from fastapi.testclient import TestClient

from celune import api, mcp
from celune.celune import Celune
from celune.events.bus import runtime_event_bus
from celune.cedts.vpipe import VBackendPipe
from celune.typing.pipeline import SpeechStreamQueue

from ..support import FakeBackend, FakeVCBackend

AudioContent = mcp_types.AudioContent
CallToolResult = mcp_types.CallToolResult
ToolError = mcp_exceptions.ToolError


class TestMcpServer:
    """Verify the registered MCP tools share the Celune runtime."""

    def test_server_registers_the_nine_core_tools(self) -> None:
        """Expose lifecycle, event waiting, speech, Persona, voice, and backend tools."""
        tools = asyncio.run(mcp.mcp_server.list_tools())

        assert [tool.name for tool in tools] == [
            "status",
            "wait_for",
            "wake",
            "speak",
            "sing",
            "get_speech_task",
            "run_persona",
            "change_voice",
            "change_backend",
        ]

    def test_speech_tool_descriptions_explain_both_output_modes(self) -> None:
        """Make the FLAC-return and host-playback contract visible to MCP callers."""
        tools = asyncio.run(mcp.mcp_server.list_tools())
        descriptions = {tool.name: tool.description for tool in tools}

        for name in ("speak", "sing"):
            description = descriptions[name]
            assert description is not None
            assert "return_utterance=true (default)" in description
            assert "FLAC, no host playback" in description
            assert "false: host playback" in description
            assert "Poll by ID" in description

    def test_runtime_lookup_uses_server_runtime_helper(self) -> None:
        """Resolve Celune without routing MCP lookup through WebUI helpers."""
        engine = SimpleNamespace()
        with mock.patch(
            "celune.server.runtime.require_celune",
            return_value=engine,
        ) as require_celune:
            # test fixtures be like
            # noinspection PyNonOverlappingComparison
            assert mcp._require_celune() is engine

        require_celune.assert_called_once_with()

    def test_status_reports_sleep_and_readiness(self) -> None:
        """Report current runtime readiness without waking a sleeping engine."""
        engine = SimpleNamespace(
            cur_state="sleeping",
            loaded=False,
            sleeping=True,
            locked=False,
            model_ready=SimpleNamespace(is_set=mock.Mock(return_value=True)),
        )

        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = cast(
                CallToolResult,
                asyncio.run(mcp.mcp_server.call_tool("status", {})),
            )

        assert result.structured_content == {
            "engine_state": "sleeping",
            "loaded": False,
            "sleeping": True,
            "locked": False,
            "ready": False,
            "backend_slots": {
                "left": {
                    "backend": None,
                    "loaded": False,
                    "speech_available": False,
                    "conversion_available": False,
                },
                "right": {
                    "backend": None,
                    "loaded": False,
                    "singing_available": False,
                },
            },
        }

    def test_wait_for_returns_the_matching_runtime_event(self) -> None:
        """Wait asynchronously for a matching event and return its safe envelope."""

        async def receive_event():
            waiter = asyncio.create_task(mcp.wait_for("test.mcp_wait_for", timeout=1.0))
            await asyncio.sleep(0.01)
            runtime_event_bus.publish(
                "test.mcp_wait_for",
                {"source_id": 9},
                source="test",
            )
            return await waiter

        result = asyncio.run(receive_event())
        assert result["matched"] is True
        assert result["event"] == "test.mcp_wait_for"
        assert result["data"] == {"source_id": 9}

    def test_wait_for_returns_a_timeout_result(self) -> None:
        """Return a structured timeout without blocking the MCP event loop."""
        result = asyncio.run(mcp.wait_for("test.mcp_timeout", timeout=0.01))
        assert result == {
            "matched": False,
            "event": "test.mcp_timeout",
            "timeout": 0.01,
        }

    def test_wake_waits_for_core_wake_and_reports_resulting_status(self) -> None:
        """Wake through Celune's asynchronous lifecycle before returning status."""
        engine = SimpleNamespace(
            cur_state="idle",
            loaded=True,
            sleeping=False,
            locked=False,
            model_ready=SimpleNamespace(is_set=mock.Mock(return_value=True)),
            backend_pipe=VBackendPipe(),
            wake_from_sleep_async=mock.AsyncMock(return_value=True),
        )

        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = cast(
                CallToolResult,
                asyncio.run(mcp.mcp_server.call_tool("wake", {})),
            )

        assert result.structured_content == {
            "engine_state": "idle",
            "loaded": True,
            "sleeping": False,
            "locked": False,
            "ready": True,
            "awake": True,
            "backend_slots": {
                "left": {
                    "backend": None,
                    "loaded": False,
                    "speech_available": False,
                    "conversion_available": False,
                },
                "right": {
                    "backend": None,
                    "loaded": False,
                    "singing_available": False,
                },
            },
        }
        engine.wake_from_sleep_async.assert_awaited_once_with()

    def test_http_mount_runs_inside_the_api_lifespan(self) -> None:
        """Start the MCP session manager with the parent REST API lifecycle."""
        previous_token = api.server_session.auth_token
        api.server_session.auth_token = "test-token"
        try:
            with TestClient(
                api.api,
                base_url="http://127.0.0.1:2060",
            ) as client:
                response = client.get(
                    "/mcp",
                    headers={
                        "Authorization": "Bearer test-token",
                        "Accept": "text/event-stream",
                    },
                )
        finally:
            api.server_session.auth_token = previous_token

        assert response.status_code == 400
        assert "Missing session ID" in response.text

    def test_speak_returns_flac_audio_content(self) -> None:
        """Return generated audio as a native MCP audio result."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(np.zeros((2, 8), dtype=np.float32))
        chunks.put(None)
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=False),
            say_stream_async=mock.AsyncMock(return_value=chunks),
            playback_done=mock.Mock(wait=mock.Mock(return_value=True)),
        )

        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = cast(
                CallToolResult,
                asyncio.run(
                    mcp.mcp_server.call_tool(
                        "speak",
                        {
                            "content": "hello",
                            "save": False,
                            "wait_for_completion": True,
                            "pause": 0.2,
                        },
                    )
                ),
            )

        assert isinstance(result.content[0], AudioContent)
        assert result.content[0].mime_type == "audio/flac"
        assert base64.b64decode(result.content[0].data)[:4] == b"fLaC"
        engine.say_stream_async.assert_awaited_once_with(
            "hello",
            save=False,
            host_playback=False,
            pause=0.2,
        )
        engine.playback_done.wait.assert_not_called()

    def test_speak_returns_a_task_id_before_audio_is_ready(self) -> None:
        """Return promptly and let callers poll for the completed audio result."""
        gate = asyncio.Event()
        audio = mcp.Audio(data=b"fLaC", format="flac")

        request_ids: list[Optional[str]] = []
        task_ids: list[str] = []

        async def generate_audio(
            _content: str,
            _save: bool,
            _return_utterance: bool,
            *,
            singing: bool,
            concurrent: bool = False,
            pause: float = 0.0,
            request_id: Optional[str] = None,
        ) -> mcp.Audio:
            del concurrent, pause, singing
            request_ids.append(request_id)
            await gate.wait()
            return audio

        async def start_and_collect() -> mcp.Audio:
            started = await mcp.speak("hello")
            assert isinstance(started, str)
            task_id = started.split()[2]
            task_ids.append(task_id)
            status = await mcp.get_speech_task(task_id)
            assert status == mcp.string("mcp.speech_task_working", task_id=task_id)
            gate.set()
            await asyncio.sleep(0)
            res = await mcp.get_speech_task(task_id)
            assert isinstance(res, mcp.Audio)
            return res

        with mock.patch.object(mcp, "_generate_audio", side_effect=generate_audio):
            result = asyncio.run(start_and_collect())

        assert result is audio
        assert request_ids == task_ids

    @pytest.mark.parametrize(
        ("return_utterance", "mode_key"),
        [
            (True, "mcp.return_flac_mode"),
            (False, "mcp.host_playback_mode"),
        ],
    )
    def test_queued_speech_receipt_names_return_mode_and_task_id(
        self,
        return_utterance: bool,
        mode_key: str,
    ) -> None:
        """Name the selected output mode and preserve the ID callers poll."""
        task_id = f"mcp-speech-{return_utterance}"
        audio = mcp.Audio(data=b"fLaC", format="flac")
        generate_audio = mock.AsyncMock(return_value=audio)

        async def start_speech() -> tuple[str, mcp.Audio]:
            with (
                mock.patch.object(mcp, "_generate_audio", new=generate_audio),
                mock.patch.object(
                    mcp.uuid,
                    "uuid4",
                    return_value=SimpleNamespace(hex=task_id),
                ),
            ):
                recp = await mcp.speak(
                    "hello",
                    return_utterance=return_utterance,
                )
            assert isinstance(recp, str)
            task = mcp._SPEECH_TASKS[task_id][1]
            res = await task
            assert isinstance(res, mcp.Audio)
            del mcp._SPEECH_TASKS[task_id]
            return recp, res

        receipt, result = asyncio.run(start_speech())

        assert receipt == mcp.string(
            "mcp.speech_task_started",
            task_id=task_id,
            mode=mcp.string(mode_key),
        )
        assert result is audio
        generate_audio.assert_awaited_once_with(
            "hello",
            True,
            return_utterance,
            singing=False,
            concurrent=False,
            request_id=task_id,
        )

    def test_mcp_speech_wakes_before_resolving_a_sleeping_backend(self) -> None:
        """Reload unloaded backend slots before MCP speech availability checks."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(np.zeros((2, 8), dtype=np.float32))
        chunks.put(None)
        pipe = VBackendPipe()
        backend = FakeBackend()
        engine = SimpleNamespace(sleeping=True, backend_pipe=pipe)

        async def wake() -> bool:
            engine.sleeping = False
            engine.backend = backend
            pipe.assign("left", "tts", backend)
            return True

        engine.wake_from_sleep_async = wake
        engine.say_stream_async = mock.AsyncMock(return_value=chunks)
        with (
            mock.patch.object(mcp, "_require_celune", return_value=engine),
            mock.patch.object(mcp, "_audio_bytes", return_value=b"fLaC"),
        ):
            result = asyncio.run(
                mcp._generate_audio("hello", False, True, singing=False)
            )

        assert isinstance(result, mcp.Audio)
        engine.say_stream_async.assert_awaited_once()
        assert pipe.resolve("say") is not None

    def test_mcp_request_identity_reaches_speech_submission(self) -> None:
        """Pass an MCP task ID through to the queued core request."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(np.zeros((2, 8), dtype=np.float32))
        chunks.put(None)
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=False),
            say_stream_async=mock.AsyncMock(return_value=chunks),
        )
        with (
            mock.patch.object(mcp, "_require_celune", return_value=engine),
            mock.patch.object(mcp, "_audio_bytes", return_value=b"fLaC"),
        ):
            result = asyncio.run(
                mcp._generate_audio(
                    "hello",
                    False,
                    True,
                    singing=False,
                    request_id="mcp-task-123",
                )
            )

        assert isinstance(result, mcp.Audio)
        engine.say_stream_async.assert_awaited_once_with(
            "hello",
            save=False,
            host_playback=False,
            request_id="mcp-task-123",
        )

    def test_status_reports_usable_vpipe_slots(self) -> None:
        """Distinguish a loaded singer from speech and masked slot operations."""
        pipe = VBackendPipe()
        singer = FakeBackend(singing=True)
        pipe.assign("right", "singing", singer)
        engine = SimpleNamespace(
            cur_state="idle",
            loaded=True,
            sleeping=False,
            locked=False,
            model_ready=SimpleNamespace(is_set=mock.Mock(return_value=True)),
            backend_pipe=pipe,
        )

        status = mcp._runtime_status(cast(Celune, engine))

        assert status["backend_slots"] == {
            "left": {
                "backend": None,
                "loaded": False,
                "speech_available": False,
                "conversion_available": False,
            },
            "right": {
                "backend": "fake",
                "loaded": True,
                "singing_available": True,
            },
        }

        pipe.assign("left", "vc", FakeVCBackend(mock.Mock()))
        masked_status = mcp._runtime_status(cast(Celune, engine))
        assert masked_status["backend_slots"] == {
            "left": {
                "backend": "fake-vc",
                "loaded": True,
                "speech_available": False,
                "conversion_available": True,
            },
            "right": {
                "backend": "fake",
                "loaded": True,
                "singing_available": False,
            },
        }

    def test_speak_can_play_audio_on_the_host_without_returning_it(self) -> None:
        """Play generated speech locally and return only a textual acknowledgment."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(np.zeros((2, 8), dtype=np.float32))
        chunks.put(None)

        async def submit_speech(
            _text: str,
            *,
            request_id: str,
            **_kwargs: bool,
        ) -> SpeechStreamQueue:
            runtime_event_bus.publish(
                "speech_request_done",
                {"request_id": request_id, "operation": "say", "cancelled": False},
                source="pipeline",
            )
            return chunks

        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=False),
            say_stream_async=mock.AsyncMock(side_effect=submit_speech),
            playback_done=mock.Mock(wait=mock.Mock(return_value=True)),
        )

        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = asyncio.run(
                mcp.speak(
                    "hello",
                    save=False,
                    return_utterance=False,
                    wait_for_completion=True,
                )
            )

        assert isinstance(result, str)
        assert "Playing" in result
        call = engine.say_stream_async.await_args
        assert call is not None
        assert call.args == ("hello",)
        assert call.kwargs["save"] is False
        assert call.kwargs["host_playback"] is True
        assert isinstance(call.kwargs["request_id"], str)
        assert engine.playback_done.wait.call_count == 1

    def test_concurrent_host_speak_waits_for_its_own_playback(self) -> None:
        """Skip the global idle gate but await this request's terminal event."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(np.zeros((2, 8), dtype=np.float32))
        chunks.put(None)

        async def submit_speech(
            _text: str,
            *,
            request_id: str,
            **_kwargs: bool,
        ) -> SpeechStreamQueue:
            runtime_event_bus.publish(
                "speech_request_done",
                {"request_id": request_id, "operation": "say", "cancelled": False},
                source="pipeline",
            )
            return chunks

        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=False),
            say_stream_async=mock.AsyncMock(side_effect=submit_speech),
            playback_done=mock.Mock(wait=mock.Mock(return_value=True)),
        )
        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = asyncio.run(
                mcp._generate_audio(
                    "hello",
                    False,
                    False,
                    singing=False,
                    concurrent=True,
                    request_id="mcp-task-concurrent",
                )
            )

        assert isinstance(result, str)
        engine.playback_done.wait.assert_not_called()

    def test_sing_returns_flac_audio_content_after_validation(self) -> None:
        """Parse CESN before queueing and return the normal FLAC payload."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(np.zeros((2, 8), dtype=np.float32))
        chunks.put(None)
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=True),
            sing_stream_async=mock.AsyncMock(return_value=chunks),
            playback_done=mock.Mock(wait=mock.Mock(return_value=True)),
        )
        with (
            mock.patch.object(mcp, "_require_celune", return_value=engine),
            mock.patch.object(mcp, "validate_singing_notation", return_value=None),
        ):
            result = cast(
                CallToolResult,
                asyncio.run(
                    mcp.mcp_server.call_tool(
                        "sing",
                        {
                            "content": "[c4:4][a] Ah",
                            "save": False,
                            "wait_for_completion": True,
                            "pause": 0.2,
                        },
                    )
                ),
            )

        assert isinstance(result.content[0], AudioContent)
        assert result.content[0].mime_type == "audio/flac"
        assert base64.b64decode(result.content[0].data)[:4] == b"fLaC"
        engine.sing_stream_async.assert_awaited_once_with(
            "[c4:4][a] Ah",
            save=False,
            host_playback=False,
            pause=0.2,
        )

    def test_empty_audio_is_returned_as_a_tool_error(self) -> None:
        """Report a missing generated payload as a readable tool failure."""
        chunks: SpeechStreamQueue = queue.Queue()
        chunks.put(None)
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=False),
            say_stream_async=mock.AsyncMock(return_value=chunks),
        )

        with (
            mock.patch.object(mcp, "_require_celune", return_value=engine),
            pytest.raises(ToolError, match="there was no"),
        ):
            asyncio.run(
                mcp.mcp_server.call_tool(
                    "speak",
                    {
                        "content": "hello",
                        "save": False,
                        "wait_for_completion": True,
                    },
                )
            )

    def test_change_voice_accepts_both_current_pack_entries(self) -> None:
        """Route either active-pack voice through Celune's voice reload method."""
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=False),
            voices=("Voice A", "Voice B"),
            set_voice_async=mock.AsyncMock(return_value=True),
        )

        async def change_both() -> list[str]:
            with mock.patch.object(mcp, "_require_celune", return_value=engine):
                return [
                    await mcp.change_voice(voice_name="Voice A"),
                    await mcp.change_voice(voice_name="Voice B"),
                ]

        results = asyncio.run(change_both())

        assert len(results) == 2
        assert [call.args[0] for call in engine.set_voice_async.await_args_list] == [
            "Voice A",
            "Voice B",
        ]

    def test_change_voice_can_select_an_installed_pack(self, tmp_path: Path) -> None:
        """Resolve a pack name inside the voice directory and reload through Celune."""
        voice_directory = tmp_path / "voices"
        voice_directory.mkdir()
        (voice_directory / "alternate.cevoice").touch()
        engine = SimpleNamespace(
            backend=SimpleNamespace(singing=False),
            backend_pipe=VBackendPipe(),
            set_cevoice_async=mock.AsyncMock(return_value=True),
        )
        with (
            mock.patch.object(
                mcp,
                "bundled_voices_dir",
                return_value=voice_directory,
            ),
            mock.patch.object(mcp, "_require_celune", return_value=engine),
        ):
            result = asyncio.run(mcp.change_voice(pack_name="alternate"))

        assert result
        engine.set_cevoice_async.assert_awaited_once_with("alternate.cevoice")

    def test_change_voice_validates_singing_packs_for_a_right_only_engine(
        self,
        tmp_path: Path,
    ) -> None:
        """Reject packs without singer references when only right is active."""
        voice_directory = tmp_path / "voices"
        voice_directory.mkdir()
        (voice_directory / "alternate.cevoice").touch()
        pipe = VBackendPipe()
        pipe.assign("right", "singing", FakeBackend(singing=True))
        engine = SimpleNamespace(
            backend_pipe=pipe,
            set_cevoice_async=mock.AsyncMock(return_value=True),
        )
        with (
            mock.patch.object(mcp, "bundled_voices_dir", return_value=voice_directory),
            mock.patch.object(mcp, "_require_celune", return_value=engine),
            mock.patch.object(
                mcp.CEVoice,
                "open",
                return_value=SimpleNamespace(singing_voice=None),
            ),
            pytest.raises(ToolError, match="this character does not sing"),
        ):
            asyncio.run(mcp.change_voice(pack_name="alternate"))

        engine.set_cevoice_async.assert_not_awaited()

    def test_run_persona_uses_the_async_core_action(self) -> None:
        """Queue a Persona request through Celune's normal async entrypoint."""
        engine = SimpleNamespace(think_async=mock.AsyncMock(return_value=True))
        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = asyncio.run(mcp.run_persona("say hello"))

        assert result
        engine.think_async.assert_awaited_once_with("say hello")

    def test_run_persona_is_not_blocked_by_a_right_slot_singer(self) -> None:
        """Keep Persona policy independent of the separate singing slot."""
        pipe = VBackendPipe()
        pipe.assign("left", "tts", FakeBackend())
        pipe.assign("right", "singing", FakeBackend(singing=True))
        engine = SimpleNamespace(
            backend_pipe=pipe,
            think_async=mock.AsyncMock(return_value=True),
        )
        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = asyncio.run(mcp.run_persona("say hello"))

        assert result
        engine.think_async.assert_awaited_once_with("say hello")

    def test_change_backend_uses_a_registered_backend_name(self) -> None:
        """Switch backends only through Celune's installed backend registry."""
        engine = SimpleNamespace(set_backend_async=mock.AsyncMock(return_value=True))
        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = asyncio.run(mcp.change_backend("mini"))

        assert result
        engine.set_backend_async.assert_awaited_once_with("mini")

    def test_change_backend_can_manage_the_right_slot(self) -> None:
        """Load or unload a singer through explicit MCP slot control."""
        engine = SimpleNamespace(
            set_backend_slot_async=mock.AsyncMock(return_value=True),
        )
        with mock.patch.object(mcp, "_require_celune", return_value=engine):
            result = asyncio.run(mcp.change_backend("soulxsinger", slot="right"))
            unload_result = asyncio.run(mcp.change_backend("none", slot="right"))

        assert result == mcp.string(
            "mcp.backend_slot_changed",
            backend="soulxsinger",
            slot="right",
        )
        assert unload_result == mcp.string(
            "mcp.backend_slot_changed",
            backend="none",
            slot="right",
        )
        engine.set_backend_slot_async.assert_has_awaits(
            [
                mock.call("right", "soulxsinger"),
                mock.call("right", None),
            ]
        )
