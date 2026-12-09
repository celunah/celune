# SPDX-License-Identifier: Apache-2.0
"""Expose Celune's live runtime through Model Context Protocol tools."""

from __future__ import annotations

import math
import time
import uuid
import asyncio
import ipaddress
from typing import TYPE_CHECKING, Union, Literal, Optional
from pathlib import Path
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

import psutil
import mcp.server as mcp_server
import mcp.server.mcpserver as mcp_mcpserver
import mcp.server.transport_security as mcp_transport_security
import mcp.server.mcpserver.exceptions as mcp_exceptions
from starlette.types import Send, Scope, ASGIApp, Receive
from starlette.responses import Response

from .cesn import validate_singing_notation
from .i18n import string
from .cevoice import CEVoice, bundled_voices_dir
from .event_bus import EventSubscription, runtime_event_bus
from .exceptions import CEVoiceError
from .backends.vc import VC_BACKENDS
from .backends.tts import BACKENDS
from .typing.common import JSONSerializable
from .typing.pipeline import SpeechStreamQueue
from .core.concurrency import run_in_daemon_thread

if TYPE_CHECKING:
    from .celune import Celune
    from .backends.tts.base import CeluneBackend

MCPServer = mcp_server.MCPServer
Audio = mcp_mcpserver.Audio
ToolError = mcp_exceptions.ToolError
TransportSecuritySettings = mcp_transport_security.TransportSecuritySettings

_transport_security = TransportSecuritySettings(
    allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
)
_SPEECH_TASKS: dict[str, tuple[float, asyncio.Task[Union[Audio, str]]]] = {}
_SPEECH_TASK_TTL_SECONDS = 900.0
_SPEECH_TASK_LIMIT = 64


class _MCPApplication:
    """Dispatch requests to the server attached to the active API lifespan."""

    def __init__(self) -> None:
        self._app: Optional[ASGIApp] = None

    def set_app(self, app: Optional[ASGIApp]) -> None:
        """Set the Streamable HTTP application for the current API lifespan."""
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Forward one ASGI request or return unavailable while Celune is stopped."""
        app = self._app
        if app is None:
            await Response(status_code=503)(scope, receive, send)
            return
        await app(scope, receive, send)


mcp_app = _MCPApplication()


@asynccontextmanager
async def mcp_lifespan(_app: object) -> AsyncGenerator[None, None]:
    """Keep the MCP session manager running with Celune's API process."""
    server = _create_mcp_server()
    application = server.streamable_http_app(transport_security=_transport_security)
    async with server.session_manager.run():
        mcp_app.set_app(application)
        try:
            yield
        finally:
            mcp_app.set_app(None)


def configure_mcp_host_allowlist(bind_host: str) -> None:
    """Allow MCP requests addressed to loopback and this machine's interfaces."""
    hosts = {"127.0.0.1:*", "localhost:*", "[::1]:*"}
    if bind_host not in {"0.0.0.0", "::", ""}:
        address = _format_host(bind_host)
        if address is not None:
            hosts.add(f"{address}:*")

    for addresses in psutil.net_if_addrs().values():
        for address in addresses:
            try:
                parsed = ipaddress.ip_address(address.address.split("%", 1)[0])
            except ValueError:
                continue
            if parsed.is_unspecified:
                continue
            hosts.add(f"{_format_ip(parsed)}:*")

    _transport_security.allowed_hosts = sorted(hosts)


def _format_host(host: str) -> Optional[str]:
    """Return a normalized host literal suitable for an HTTP Host pattern."""
    try:
        return _format_ip(ipaddress.ip_address(host))
    except ValueError:
        if "/" in host or "\\" in host:
            return None
        return host.strip("[]") or None


def _format_ip(
    address: Union[ipaddress.IPv4Address, ipaddress.IPv6Address],
) -> str:
    """Format an address literal for the MCP HTTP Host allowlist."""
    if isinstance(address, ipaddress.IPv6Address):
        return f"[{address.compressed}]"
    return address.compressed


def _audio_bytes(chunks: SpeechStreamQueue) -> bytes:
    """Drain Celune's audio stream into one FLAC payload for MCP clients."""
    from .audio.encoding import audio_bytes

    return b"".join(audio_bytes(chunks))


def _drain_audio(chunks: SpeechStreamQueue) -> bool:
    """Consume generated chunks when MCP requested host playback only."""
    has_audio = False
    while True:
        chunk = chunks.get()
        if chunk is None:
            return has_audio
        if isinstance(chunk, Exception):
            raise chunk
        has_audio = True


def _require_celune() -> Celune:
    """Return the API-bound Celune instance without importing the API at startup."""
    from .server.runtime import require_celune

    return require_celune()


def _expire_speech_tasks() -> None:
    """Discard speech task results that have exceeded their retention period."""
    now = time.monotonic()
    expired = [
        task_id
        for task_id, (created_at, task) in _SPEECH_TASKS.items()
        if task.done() and now - created_at >= _SPEECH_TASK_TTL_SECONDS
    ]
    for task_id in expired:
        del _SPEECH_TASKS[task_id]


def _observe_speech_task(task: asyncio.Task[Union[Audio, str]]) -> None:
    """Observe background failures so unpolled tasks do not emit warnings."""
    if not task.cancelled():
        task.exception()


def _validate_pause(pause: float) -> float:
    """Return a finite non-negative pause duration in seconds."""
    if isinstance(pause, bool) or not isinstance(pause, (int, float)):
        raise ToolError("pause must be a finite non-negative duration")
    try:
        duration = float(pause)
    except (OverflowError, ValueError) as error:
        raise ToolError("pause must be a finite non-negative duration") from error
    if not math.isfinite(duration) or duration < 0.0:
        raise ToolError("pause must be a finite non-negative duration")
    return duration


def _resolve_speech_backend(
    engine: Celune,
    *,
    singing: bool,
) -> Optional[CeluneBackend]:
    """Return the committed backend selected for speech or CESN singing."""
    operation: Literal["say", "sing"] = "sing" if singing else "say"
    pipe = getattr(engine, "backend_pipe", None)
    if pipe is not None:
        resolved = pipe.resolve(operation)
        backend = None if resolved is None else resolved.backend
    elif singing:
        backend = getattr(engine, "right_backend", None)
        if backend is None and getattr(
            getattr(engine, "backend", None), "singing", False
        ):
            backend = engine.backend
    else:
        backend = getattr(engine, "backend", None)
    if backend is None or bool(getattr(backend, "singing", False)) != singing:
        return None
    return backend


async def _start_speech_task(
    content: str,
    save: bool,
    return_utterance: bool,
    *,
    singing: bool,
    concurrent: bool,
    pause: float,
) -> str:
    """Queue speech generation and return an opaque task ID immediately."""
    pause = _validate_pause(pause)
    _expire_speech_tasks()
    if len(_SPEECH_TASKS) >= _SPEECH_TASK_LIMIT:
        raise ToolError("too many pending speech tasks")
    task_id = uuid.uuid4().hex
    if pause == 0.0:
        generated = _generate_audio(
            content,
            save,
            return_utterance,
            singing=singing,
            concurrent=concurrent,
            request_id=task_id,
        )
    else:
        generated = _generate_audio(
            content,
            save,
            return_utterance,
            singing=singing,
            concurrent=concurrent,
            pause=pause,
            request_id=task_id,
        )
    task = asyncio.create_task(generated)
    task.add_done_callback(_observe_speech_task)
    _SPEECH_TASKS[task_id] = (time.monotonic(), task)
    return string("mcp.speech_task_started", task_id=task_id)


async def get_speech_task(task_id: str) -> Union[Audio, str]:
    """Return a speech task's status, or its completed audio result."""
    _expire_speech_tasks()
    entry = _SPEECH_TASKS.get(task_id)
    if entry is None:
        raise ToolError("speech task not found or expired")
    task = entry[1]
    if not task.done():
        return string("mcp.speech_task_working", task_id=task_id)
    del _SPEECH_TASKS[task_id]
    try:
        return task.result()
    except Exception as error:
        raise ToolError(f"speech task failed: {error}") from error


async def _wait_for_speech_request_completion(
    subscription: EventSubscription,
    request_id: str,
) -> None:
    """Wait for the matching utterance's source-local playback completion."""
    while True:
        event = await subscription.next_event()
        if event.data.get("request_id") != request_id:
            continue
        if event.data.get("cancelled", False):
            raise ToolError(string("mcp.speech_cancelled"))
        return


async def _generate_audio(
    content: str,
    save: bool,
    return_utterance: bool,
    *,
    singing: bool,
    concurrent: bool = False,
    pause: float = 0.0,
    request_id: Optional[str] = None,
) -> Union[Audio, str]:
    """Generate audio for MCP, optionally playing it on the Celune host."""
    engine = _require_celune()
    pause = _validate_pause(pause)
    backend = _resolve_speech_backend(engine, singing=singing)
    if backend is None:
        if singing:
            raise ToolError("an active singing backend is required")
        raise ToolError("an active speech backend is required")
    if singing:
        notation_error = validate_singing_notation(engine, content, backend)
        if notation_error is not None:
            raise ToolError(notation_error)

    if not concurrent and not return_utterance:
        await run_in_daemon_thread(engine.playback_done.wait)

    completion_request_id = request_id
    completion_subscription: Optional[EventSubscription] = None
    if not return_utterance:
        if completion_request_id is None:
            completion_request_id = uuid.uuid4().hex
        completion_subscription = runtime_event_bus.subscribe(
            asyncio.get_running_loop(),
            events=frozenset({"speech_request_done"}),
        )

    stream = engine.sing_stream_async if singing else engine.say_stream_async
    try:
        if completion_request_id is None:
            if pause == 0.0:
                chunks = await stream(
                    content,
                    save=save,
                    host_playback=not return_utterance,
                )
            else:
                chunks = await stream(
                    content,
                    save=save,
                    host_playback=not return_utterance,
                    pause=pause,
                )
        elif pause == 0.0:
            chunks = await stream(
                content,
                save=save,
                host_playback=not return_utterance,
                request_id=completion_request_id,
            )
        else:
            chunks = await stream(
                content,
                save=save,
                host_playback=not return_utterance,
                request_id=completion_request_id,
                pause=pause,
            )
        if chunks is None:
            raise ToolError("no chunks were returned")
        if return_utterance:
            audio_data = await run_in_daemon_thread(_audio_bytes, chunks)
            if not audio_data:
                raise ToolError("there was no audio data")
            return Audio(data=audio_data, format="flac")

        has_audio = await run_in_daemon_thread(_drain_audio, chunks)
        if not has_audio:
            raise ToolError("there was no audio data")
        if completion_subscription is not None and completion_request_id is not None:
            await _wait_for_speech_request_completion(
                completion_subscription,
                completion_request_id,
            )
        return string("mcp.playing_on_host")
    finally:
        if completion_subscription is not None:
            runtime_event_bus.unsubscribe(completion_subscription)


def _runtime_status(engine: Celune) -> dict[str, JSONSerializable]:
    """Return runtime readiness and committed slot-level operation availability."""
    pipe = getattr(engine, "backend_pipe", None)
    if pipe is None:
        backend_slots: dict[str, JSONSerializable] = {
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
        }
    else:
        left_slot = pipe.left
        right_slot = pipe.right
        backend_slots = {
            "left": {
                "backend": (None if left_slot is None else left_slot.backend.name),
                "loaded": left_slot is not None,
                "speech_available": pipe.resolve("say") is not None,
                "conversion_available": pipe.resolve("convert") is not None,
            },
            "right": {
                "backend": (None if right_slot is None else right_slot.backend.name),
                "loaded": right_slot is not None,
                "singing_available": pipe.resolve("sing") is not None,
            },
        }
    return {
        "engine_state": engine.cur_state,
        "loaded": engine.loaded,
        "sleeping": engine.sleeping,
        "locked": engine.locked,
        "ready": (
            engine.loaded
            and not engine.sleeping
            and not engine.locked
            and engine.model_ready.is_set()
        ),
        "backend_slots": backend_slots,
    }


async def status() -> dict[str, JSONSerializable]:
    """Read whether Celune is awake, loaded, and ready for runtime actions."""
    return _runtime_status(_require_celune())


async def wait_for(event: str, timeout: float = 30.0) -> dict[str, JSONSerializable]:
    """Wait asynchronously for one future event on Celune's unified event bus."""
    normalized_event = event.strip()
    if not normalized_event or len(normalized_event) > 80:
        raise ToolError(string("mcp.wait_for_invalid_event"))
    if timeout <= 0.0 or timeout > 300.0:
        raise ToolError(string("mcp.wait_for_invalid_timeout"))

    loop = asyncio.get_running_loop()
    after_id = runtime_event_bus.latest_event_id()
    subscription = runtime_event_bus.subscribe(
        loop,
        events=frozenset({normalized_event}),
        after_id=after_id,
    )
    try:
        event_result = await asyncio.wait_for(
            subscription.next_event(),
            timeout=timeout,
        )
    except TimeoutError:
        return {
            "matched": False,
            "event": normalized_event,
            "timeout": timeout,
        }
    finally:
        runtime_event_bus.unsubscribe(subscription)
    return {"matched": True, **event_result.to_dict()}


async def wake() -> dict[str, JSONSerializable]:
    """Wake Celune from sleep and return the resulting runtime status."""
    engine = _require_celune()
    awake = await engine.wake_from_sleep_async()
    return {**_runtime_status(engine), "awake": awake}


def _find_installed_pack(pack_name: str) -> Optional[Path]:
    """Find a voice pack by installed filename or stem, never by arbitrary path."""
    normalized_name = pack_name.casefold()
    if Path(pack_name).name != pack_name or "/" in pack_name or "\\" in pack_name:
        return None
    for pack_path in bundled_voices_dir().glob("*.cevoice"):
        if normalized_name in {pack_path.name.casefold(), pack_path.stem.casefold()}:
            return pack_path
    return None


async def speak(
    content: str,
    save: bool = True,
    return_utterance: bool = True,
    wait_for_completion: bool = False,
    concurrent: bool = False,
    pause: float = 0.0,
) -> Union[Audio, str]:
    """Start speech generation or wait for its FLAC result.

    When playing on the host, wait for current playback unless ``concurrent`` is
    true. Returned audio is not played and does not wait for host playback.
    """
    if wait_for_completion:
        return await _generate_audio(
            content,
            save,
            return_utterance,
            singing=False,
            concurrent=concurrent,
            pause=pause,
        )
    return await _start_speech_task(
        content,
        save,
        return_utterance,
        singing=False,
        concurrent=concurrent,
        pause=pause,
    )


async def sing(
    content: str,
    save: bool = True,
    return_utterance: bool = True,
    wait_for_completion: bool = False,
    concurrent: bool = False,
    pause: float = 0.0,
) -> Union[Audio, str]:
    """Start CESN singing or wait for its FLAC result.

    When playing on the host, wait for current playback unless ``concurrent`` is
    true. Returned audio is not played and does not wait for host playback.
    """
    if wait_for_completion:
        return await _generate_audio(
            content,
            save,
            return_utterance,
            singing=True,
            concurrent=concurrent,
            pause=pause,
        )
    return await _start_speech_task(
        content,
        save,
        return_utterance,
        singing=True,
        concurrent=concurrent,
        pause=pause,
    )


async def run_persona(content: str) -> str:
    """Submit text to Persona and report whether Celune accepted it."""
    engine = _require_celune()
    if not await engine.think_async(content):
        raise ToolError("asynchronous Persona call failed")
    return string("mcp.persona_accepted")


async def change_voice(
    voice_name: Optional[str] = None,
    pack_name: Optional[str] = None,
) -> str:
    """Select an active-pack voice or switch to an installed voice pack."""
    if (voice_name is None) == (pack_name is None):
        raise ToolError("must provide exactly one of `voice_name` or `pack_name`")

    engine = _require_celune()
    if voice_name is not None:
        if voice_name not in engine.voices:
            raise ToolError(f"voice {voice_name} not found")
        if not await engine.set_voice_async(voice_name):
            raise ToolError("asynchronous voice change call failed")
        return string("mcp.voice_changed", voice=voice_name)

    selected_pack = _find_installed_pack(pack_name or "")
    if selected_pack is None:
        raise ToolError(f"character {pack_name or ''} does not exist")

    if engine.backend_pipe.resolve("sing") is not None:
        try:
            bundle = CEVoice.open(selected_pack)
        except OSError as error:
            raise ToolError("could not open this voice pack") from error
        except CEVoiceError as error:
            raise ToolError(
                "CEVOICE validation failed, not a valid voice pack"
            ) from error
        if bundle.singing_voice is None:
            raise ToolError("this character does not sing")

    if not await engine.set_cevoice_async(selected_pack.name):
        raise ToolError("can't change voices at this time")
    return string("mcp.voice_pack_changed", pack=selected_pack.stem)


async def change_backend(
    backend_name: str,
    slot: Optional[Literal["left", "right"]] = None,
) -> str:
    """Switch the legacy active backend or explicitly manage one V-pipe slot."""
    normalized_backend = backend_name.strip().lower()
    engine = _require_celune()
    if slot is None:
        available_backends = tuple(BACKENDS) + tuple(VC_BACKENDS)
        if normalized_backend not in available_backends:
            raise ToolError(
                f"unknown backend: {backend_name} (available: {', '.join(available_backends)})"
            )
        if not await engine.set_backend_async(normalized_backend):
            raise ToolError("asynchronous backend change call failed")
        return string("mcp.backend_changed", backend=normalized_backend)

    if slot not in {"left", "right"}:
        raise ToolError(string("mcp.backend_slot_invalid"))
    available_backends = (
        tuple(BACKENDS) if slot == "right" else tuple(BACKENDS) + tuple(VC_BACKENDS)
    )
    if normalized_backend != "none" and normalized_backend not in available_backends:
        raise ToolError(
            f"unknown backend: {backend_name} (available: {', '.join(available_backends)})"
        )

    if not await engine.set_backend_slot_async(
        slot,
        None if normalized_backend == "none" else normalized_backend,
    ):
        raise ToolError("asynchronous backend change call failed")
    return string(
        "mcp.backend_slot_changed",
        backend=normalized_backend,
        slot=slot,
    )


def _create_mcp_server() -> MCPServer:
    """Create an MCP server with Celune's eight public control tools."""
    server = MCPServer("Celune")
    server.add_tool(status, description=string("mcp.status_description"))
    server.add_tool(wait_for, description=string("mcp.wait_for_description"))
    server.add_tool(wake, description=string("mcp.wake_description"))
    server.add_tool(speak, description=string("mcp.speak_description"))
    server.add_tool(sing, description=string("mcp.sing_description"))
    server.add_tool(
        get_speech_task,
        description=string("mcp.get_speech_task_description"),
    )
    server.add_tool(run_persona, description=string("mcp.run_persona_description"))
    server.add_tool(change_voice, description=string("mcp.change_voice_description"))
    server.add_tool(
        change_backend, description=string("mcp.change_backend_description")
    )
    return server


mcp_server = _create_mcp_server()
