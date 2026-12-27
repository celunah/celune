# SPDX-License-Identifier: Apache-2.0
"""API layer."""

import os
import re
import html
import json
import time
import uuid
import errno
import atexit
import shutil
import socket
import asyncio
import threading
import contextlib
import subprocess
from hmac import compare_digest
from typing import (
    Union,
    Literal,
    Optional,
    Annotated,
    cast,
)
from pathlib import Path
from collections import abc

import numpy as np
import gradio as gr
import fastapi
import uvicorn
from pydantic import Field, BaseModel, field_validator
from starlette import types, concurrency, datastructures
from starlette.middleware import base as middleware_base

from . import __version__
from .ui import resources as ui_resources
from .mcp import (
    mcp_app,
    mcp_lifespan,
    configure_mcp_host_allowlist,
)
from .cesn import validate_singing_notation
from .i18n import string
from .paths import runtime_root
from .utils import discard, format_error_message
from .webui import actions as webactions
from .webui import runtime as webui
from .celune import Celune
from .server import auth as server_auth
from .server import jobs as server_jobs
from .audio.dsp import resample_audio
from .pipeline.capture import SpeechCapture, use_speech_capture
from .constants import BASE_SR, APP_NAME
from .events.bus import EventSubscription, runtime_event_bus
from .exceptions import (
    ModelConsentDeclined,
    ModelConsentRequired,
    TaskSubscriptionClosed,
    ModelCommercialUseRestricted,
)
from .typing.api import TaskCommandName
from .server.auth import (
    clean_token,
    same_origin,
    rate_limited,
    mcp_rate_limited,
    authenticated,
    new_ui_session,
    rate_limit_response,
    webui_authenticated,
    is_browser_ui_request,
    is_public_api_request,
    set_ui_session_cookie,
    unauthorized_response,
    websocket_authenticated,
    refresh_ui_session_cookie,
    remember_webui_auth_client,
    is_webui_generation_request,
)
from .server.jobs import (
    SpeechJob,
    TaskEvent,
    TaskSubscription,
    TaskSubscriptionLimitExceeded,
    collect_speech_job,
)
from .typing.common import JSON, JSONSerializable
from .webui.actions import (
    AudioUploadLimitError,
    build_webui,
    decode_uploaded_audio,
    voice_conversion_unavailable_response,
)
from .webui.runtime import (
    api_log,
    seed_webui_logs,
    append_webui_log,
    set_webui_status,
    configure_webui_theme,
    wrap_celune_callbacks,
    subscribe_webui_events,
    get_webui_input_placeholder,
    subscribe_webui_timed_updates,
)
from .audio.encoding import (
    flac_bytes,
    audio_bytes,
    audio_payload,
    stream_headers,
    audio_media_type,
    flac_stream_parts,
)
from .server.runtime import require_celune, voice_conversion_mode_active
from .server.session import ServerSession, server_session
from .dataclasses.asr import WhisperSegment
from .typing.registry import ModelMetadata
from .registry.consent import (
    consent_status,
    consent_details,
    registered_models,
    consent_prompt_text,
    record_model_consent,
    exit_api_model_request,
    pending_model_consents,
    commercial_mode_enabled,
    enter_api_model_request,
    model_metadata_for_revision,
)
from .server.constants import (
    WEBUI_AUTH_PATH,
    MCP_ENDPOINT_PATH,
    MAX_PENDING_SPEECH_JOBS,
)
from .backends.tts.base import CeluneBackend
from .pipeline.playback import force_stop_streamed_speech
from .pipeline.submission import prepare_playback_audio
from .server.limits import UploadRequestBodyLimitMiddleware

Callable = abc.Callable
Iterator = abc.Iterator
Awaitable = abc.Awaitable
File = fastapi.File
Form = fastapi.Form
FastAPI = fastapi.FastAPI
Request = fastapi.Request
WebSocket = fastapi.WebSocket
UploadFile = fastapi.UploadFile
HTTPException = fastapi.HTTPException
WebSocketDisconnect = fastapi.WebSocketDisconnect
Response = fastapi.responses.Response
FileResponse = fastapi.responses.FileResponse
HTMLResponse = fastapi.responses.HTMLResponse
JSONResponse = fastapi.responses.JSONResponse
RedirectResponse = fastapi.responses.RedirectResponse
StreamingResponse = fastapi.responses.StreamingResponse
run_in_threadpool = concurrency.run_in_threadpool
Headers = datastructures.Headers
RequestResponseEndpoint = middleware_base.RequestResponseEndpoint
Send = types.Send
Scope = types.Scope
ASGIApp = types.ASGIApp
Receive = types.Receive

AUDIO_STREAM_BOUNDARY = "celune-audio"

receive_webui_timed_update = webui.receive_webui_timed_update
webui_audio_waveform_options = webui.webui_audio_waveform_options
input_update = webui.input_update
webui_resources_html = webui.webui_resources_html
send_button_update = webui.send_button_update
webui_status_html = webui.webui_status_html
webui_vc_controls_update = webui.webui_vc_controls_update
webui_convert_audio = webactions.webui_convert_audio
webui_cycle_voice = webactions.webui_cycle_voice
CeluneUI = webui.CeluneUI
api = FastAPI(title=f"{APP_NAME}API", lifespan=mcp_lifespan)
api.add_middleware(
    UploadRequestBodyLimitMiddleware,
    max_bytes=lambda: server_session.max_sfx_upload_bytes + 64 * 1024,
    message_keys={
        "/v1/audio/transcriptions": "api.transcription_too_large",
        "/v1/sfx": "api.sound_too_large",
        "/v1/convert": "api.source_audio_too_large",
    },
)


def generate_api_key() -> str:
    """Generate a new API key without persisting it."""
    return server_auth.generate_api_key()


def get_or_create_api_key(
    configured_key: Optional[str] = None,
    path: Optional[Path] = None,
) -> str:
    """Return a configured API key or load and persist a generated key."""
    return server_auth.get_or_create_api_key(configured_key, path)


def configure_api_security(
    token: Optional[str] = None,
    requests_per_minute: int = 60,
) -> None:
    """Configure API authentication and rate limiting."""
    return server_auth.configure_api_security(token, requests_per_minute)


def resolve_api_host(token: Optional[str] = None, host: Optional[str] = None) -> str:
    """Resolve the API bind host from authentication state."""
    return server_auth.resolve_api_host(token, host)


@api.exception_handler(ModelConsentRequired)
async def model_consent_required_response(
    request: Request,
    error: ModelConsentRequired,
) -> JSONResponse:
    """Return structured model terms when an operation needs acknowledgement."""
    discard(request)
    metadata = error.metadata
    return JSONResponse(
        status_code=428,
        content={
            "error": "model_consent_required",
            "model": metadata.to_dict(consented=consent_status(metadata)),
        },
    )


@api.exception_handler(ModelCommercialUseRestricted)
async def model_commercial_use_restricted_response(
    request: Request,
    error: ModelCommercialUseRestricted,
) -> JSONResponse:
    """Reject a model operation that conflicts with commercial-use mode."""
    discard(request)
    metadata = error.metadata
    return JSONResponse(
        status_code=403,
        content={
            "error": "commercial_model_restricted",
            "message": str(error),
            "model": metadata.to_dict(consented=consent_status(metadata)),
        },
    )


@api.exception_handler(ModelConsentDeclined)
async def model_consent_declined_response(
    request: Request,
    error: ModelConsentDeclined,
) -> JSONResponse:
    """Reject an operation after the user declines model terms."""
    discard(request)
    return JSONResponse(
        status_code=403,
        content={
            "error": "model_consent_declined",
            "message": string("registry.consent_declined"),
            "model": error.metadata.to_dict(consented=False),
        },
    )


class TaskCommand(BaseModel):
    """Typed command accepted by a task WebSocket."""

    command: TaskCommandName


class TaskCommandResponse(BaseModel):
    """Typed response for a command sent through a task WebSocket."""

    type: Literal["command_result"] = "command_result"
    task_id: str
    command: Optional[TaskCommandName] = None
    accepted: bool
    status: str


class ModelConsentRequest(BaseModel):
    """Exact-revision user decision submitted by an API or WebUI client."""

    model_id: str = Field(min_length=3, max_length=256)
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    accepted: bool


WEBUI_HEAD = webui.read_webui_asset("head.html")
WEBUI_CSS = webui.read_webui_asset("webui.css").replace(
    "__CELUNE_CONNECTION_LOST_MESSAGE__",
    json.dumps(string("webui.connection_lost", app_name=APP_NAME), ensure_ascii=False),
)


class StartedServer(uvicorn.Server):
    """Uvicorn server that reports when socket binding actually succeeds."""

    def __init__(
        self,
        config: uvicorn.Config,
        on_started: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(config)
        self.on_started = on_started

    async def startup(self, sockets: Optional[list[socket.socket]] = None) -> None:
        """Run Uvicorn startup and report only after the server is listening.

        Args:
            sockets: A list of sockets to bind the server to.
        """
        await super().startup(sockets=sockets)
        if self.started and self.on_started is not None:
            self.on_started()
        if self.started:
            ui_resources.start_gpu_usage_worker()

    async def shutdown(self, sockets: Optional[list[socket.socket]] = None) -> None:
        """Stop API-owned async resource workers before Uvicorn shuts down."""
        await ui_resources.stop_gpu_usage_worker()
        await super().shutdown(sockets=sockets)


def _is_port_in_use_error(error: OSError) -> bool:
    """Return whether an operating-system error indicates an occupied port."""
    return (
        error.errno in {errno.EADDRINUSE, 10048}
        or getattr(error, "winerror", None) == 10048
    )


def _bind_api_socket(host: str, port: int) -> socket.socket:
    """Bind the API socket before handing it to Uvicorn."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    api_socket = socket.socket(family=family)
    api_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        api_socket.bind((host, port))
    except OSError:
        api_socket.close()
        raise

    api_socket.set_inheritable(True)
    return api_socket


def _webui_auth_page() -> str:
    """Build the standalone, blocking WebUI API-key prompt."""
    values = {
        "title": string("api.webui_auth_title"),
        "message": string("api.webui_auth_message"),
        "placeholder": string("api.webui_auth_placeholder"),
        "submit": string("api.webui_auth_submit"),
        "invalid": string("api.webui_auth_invalid"),
        "error": string("api.webui_auth_error"),
    }
    page = webui.read_webui_asset("api_key.html")
    for key, value in values.items():
        page = page.replace(f"__{key.upper()}__", html.escape(value))
    return page


@api.middleware("http")
async def api_security(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    """Apply token authentication and a simple per-client rate limit.

    Args:
        request: The request that should be protected.
        call_next: What to run if security checks have passed.

    Returns:
        Response: The response returned by the protected route or security layer.
    """
    if is_public_api_request(request):
        return await call_next(request)

    if is_browser_ui_request(request):
        path = request.url.path.rstrip("/")
        if path.startswith("/ui/assets/") and request.method.upper() == "GET":
            asset_name = path.removeprefix("/ui/assets/")
            asset_response = _webui_asset_response(asset_name)
            if asset_response is not None:
                return asset_response

        if request.url.path == "/ui" and request.method.upper() == "GET":
            if webui_authenticated(request):
                return RedirectResponse(
                    "/ui/",
                    status_code=307,
                    headers={"Cache-Control": "no-store"},
                )
            return RedirectResponse(
                "/ui/key",
                status_code=307,
                headers={"Cache-Control": "no-store"},
            )

        if clean_token(server_session.auth_token) is None:
            model_request_token = enter_api_model_request()
            try:
                return await call_next(request)
            finally:
                exit_api_model_request(model_request_token)

        if path.startswith("/ui/assets/") and request.method.upper() == "GET":
            return await call_next(request)
        if path == WEBUI_AUTH_PATH and request.method.upper() == "GET":
            if webui_authenticated(request):
                return RedirectResponse(
                    "/ui/",
                    status_code=307,
                    headers={"Cache-Control": "no-store"},
                )
            return HTMLResponse(
                _webui_auth_page(),
                headers={
                    "Cache-Control": "no-store",
                    "Content-Security-Policy": (
                        "default-src 'none'; style-src 'self'; "
                        "script-src 'self'; connect-src 'self'; font-src 'self'; "
                        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
                    ),
                    "Referrer-Policy": "no-referrer",
                    "X-Frame-Options": "DENY",
                },
            )

        if path == WEBUI_AUTH_PATH and request.method.upper() == "POST":
            if not same_origin(request):
                return JSONResponse(status_code=403, content={"error": "forbidden"})
            if rate_limited(request):
                return rate_limit_response()
            return await call_next(request)

        if not webui_authenticated(request):
            return unauthorized_response()

        if request.method.upper() not in {"GET", "HEAD", "OPTIONS"}:
            if not same_origin(request):
                return JSONResponse(status_code=403, content={"error": "forbidden"})
            if await is_webui_generation_request(request) and rate_limited(request):
                return rate_limit_response()
        model_request_token = enter_api_model_request()
        try:
            response = await call_next(request)
        finally:
            exit_api_model_request(model_request_token)
        return refresh_ui_session_cookie(request, response)

    if not authenticated(request):
        return unauthorized_response()

    internal_sapi = server_auth.is_internal_sapi_request(request)
    is_sapi_speech_start = (
        internal_sapi
        and request.method.upper() == "POST"
        and request.url.path.rstrip("/") == "/v1/speak/async"
    )
    if request.url.path.rstrip("/") == MCP_ENDPOINT_PATH:
        if await mcp_rate_limited(request):
            return rate_limit_response()
    elif (not internal_sapi or is_sapi_speech_start) and rate_limited(request):
        return rate_limit_response()

    model_request_token = enter_api_model_request()
    try:
        return await call_next(request)
    finally:
        exit_api_model_request(model_request_token)


class WebUiWebSocketSecurityMiddleware:
    """Protect mounted WebUI WebSockets with the API token or browser session."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        path = str(scope.get("path", "")).rstrip("/")
        is_webui = path == "/ui" or path.startswith("/ui/")
        if (
            scope["type"] == "websocket"
            and is_webui
            and clean_token(server_session.auth_token) is not None
        ):
            websocket = WebSocket(scope, receive, send)
            if not webui_authenticated(websocket) or not same_origin(websocket):
                await send({"type": "websocket.close", "code": 4401})
                return
        await self.app(scope, receive, send)


api.add_middleware(WebUiWebSocketSecurityMiddleware)


def bind_celune(celune: Celune) -> None:
    """Bind the running Celune instance to API routes.

    Args:
        celune: The instance of Celune to bind.
    """
    server_session.bound_celune = celune
    server_session.webui_resource_page = 0
    server_session.webui_last_resource_advance = 0.0
    server_session.webui_last_probed_state = None
    server_session.webui_log_lines.clear()
    server_session.webui_logs_seeded = False
    server_session.webui_active_theme_name = "celune"
    server_session.webui_caption_text = ""
    server_session.webui_caption_progress = 0.0
    server_session.webui_caption_active = False
    server_session.webui_progress_current = None
    server_session.webui_progress_total = None
    server_session.webui_timed_update_sequence = 0
    server_session.webui_timed_update_received_at = 0.0
    server_session.webui_timed_update_source = "fallback"
    _unsubscribe_webui_events(server_session)
    subscribe_webui_events(celune, server_session)
    subscribe_webui_timed_updates(server_session)
    configure_webui_theme(server_session)
    has_voice = bool(celune.current_voice) or bool(celune.voices)
    server_session.webui_input_locked = celune.locked or not has_voice
    server_session.webui_input_placeholder = get_webui_input_placeholder(
        celune,
        server_session.webui_input_locked,
        has_voice,
    )
    server_session.webui_voice_locked = (
        len(celune.voices) < 2
        or celune.is_in_tutorial
        or not has_voice
        or getattr(getattr(celune, "backend", None), "singing", False)
    )
    seed_webui_logs(server_session)
    wrap_celune_callbacks(celune, server_session)
    if celune.current_voice:
        append_webui_log(
            string("webui.voice_ready", voice=celune.current_voice),
            session=server_session,
        )
    set_webui_status(
        string("status.idle")
        if celune.cur_state == "idle"
        else celune.cur_state.title(),
        source="probe",
        session=server_session,
    )


def _unsubscribe_webui_events(session: ServerSession = server_session) -> None:
    """Remove event subscriptions owned by the browser UI bridge."""
    if session.webui_event_dispatcher is not None:
        for event_name, callback in session.webui_event_callbacks:
            session.webui_event_dispatcher.unsubscribe(event_name, callback)
    session.webui_event_dispatcher = None
    session.webui_event_callbacks = ()


class RootResponse(BaseModel):
    """Response returned by the API root endpoint."""

    status: str


class VersionResponse(BaseModel):
    """Response returned by the API version endpoint."""

    version: str


class SpeakRequest(BaseModel):
    """Request body for asking the app to speak or sing."""

    content: str = Field(min_length=1, max_length=65_536)
    save: bool = True
    response_format: Literal["flac", "wav"] = "flac"
    non_blocking: bool = False
    speed: Optional[float] = Field(default=None, ge=0.25, le=4.0, strict=True)
    pause: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @field_validator("pause", mode="before")
    @classmethod
    def reject_boolean_pause(
        cls,
        value: Union[bool, float, str],
    ) -> Optional[Union[bool, float, str]]:
        """Keep booleans from being coerced to numeric pause durations."""
        return None if isinstance(value, bool) else value


class OpenAISpeechRequest(BaseModel):
    """OpenAI audio speech request accepted by Celune's compatibility route."""

    model: str = Field(min_length=1, max_length=128)
    input: str = Field(min_length=1, max_length=65_536)
    voice: str = Field(min_length=1, max_length=128)
    response_format: Literal["mp3", "flac", "wav"] = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    pause: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    instructions: Optional[str] = Field(default=None, max_length=4096)
    stream_format: Literal["audio"] = "audio"

    @field_validator("pause", mode="before")
    @classmethod
    def reject_boolean_pause(
        cls,
        value: Union[bool, float, str],
    ) -> Optional[Union[bool, float, str]]:
        """Keep booleans from being coerced to numeric pause durations."""
        return None if isinstance(value, bool) else value


def _speech_unavailable_message(celune: Celune) -> str:
    """Return a helpful error for a missing TTS backend or a legacy singer."""
    if getattr(celune, "backend_pipe", None) is None and getattr(
        getattr(celune, "backend", None), "singing", False
    ):
        return string("api.singing_backend_use_sing_endpoint")
    return string("pipeline.speech_unavailable")


def _wake_for_speech_request(celune: Celune) -> bool:
    """Restore sleeping speech resources before route-level backend checks."""
    if not getattr(celune, "sleeping", False):
        return True
    return celune.wake_from_sleep()


def _resolve_operation_backend(
    celune: Celune,
    operation: Literal["say", "sing"],
) -> Optional[CeluneBackend]:
    """Return the committed backend that can perform one speech operation."""
    pipe = getattr(celune, "backend_pipe", None)
    if pipe is not None:
        resolved = pipe.resolve(operation)
        backend = None if resolved is None else resolved.backend
    elif operation == "sing":
        backend = getattr(celune, "right_backend", None)
        if backend is None and getattr(
            getattr(celune, "backend", None), "singing", False
        ):
            backend = celune.backend
    else:
        backend = getattr(celune, "backend", None)

    if backend is None:
        return None
    is_singing = bool(getattr(backend, "singing", False))
    if (operation == "sing") != is_singing:
        return None
    return cast(CeluneBackend, backend)


class OpenAIChatMessage(BaseModel):
    """Text message accepted by the OpenAI chat-completions route."""

    role: Literal["system", "developer", "user", "assistant"]
    content: str = Field(max_length=16_384)


class OpenAIChatCompletionRequest(BaseModel):
    """Text chat-completion request handled by Celune's active Persona model."""

    model: str = Field(min_length=1, max_length=256)
    messages: list[OpenAIChatMessage] = Field(min_length=1, max_length=64)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    temperature: float = Field(default=0.75, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    n: Literal[1] = 1
    stream: bool = False


class ThinkRequest(BaseModel):
    """Request body for asking the app to think and reply."""

    content: str = Field(min_length=1, max_length=65_536)
    return_utterance: bool = False
    response_format: Literal["flac", "wav"] = "flac"


class VoiceRequest(BaseModel):
    """Request body for changing the active voice."""

    voice_name: str = Field(min_length=1)


class WebUiAuthRequest(BaseModel):
    """Request body used to establish an authenticated WebUI session."""

    api_key: str = Field(min_length=1, max_length=4096)


class ActionResponse(BaseModel):
    """Generic accepted control response."""

    status: str


class TaskCancelResponse(BaseModel):
    """Response returned after an explicit speech-task cancellation request."""

    task_id: str
    status: Literal["cancelled"] = "cancelled"


@api.post(WEBUI_AUTH_PATH, include_in_schema=False)
async def authenticate_webui(
    body: WebUiAuthRequest,
    request: Request,
) -> Response:
    """Exchange the configured application key for a WebUI session cookie."""
    provided_key = clean_token(body.api_key)
    auth_token = clean_token(server_session.auth_token)
    if auth_token is None:
        return JSONResponse(status_code=404, content={"error": "not_found"})
    if provided_key is None or not compare_digest(provided_key, auth_token):
        return JSONResponse(
            status_code=401,
            content={
                "error": "unauthorized",
                "message": string("api.webui_auth_invalid"),
            },
            headers={"Cache-Control": "no-store"},
        )

    response = JSONResponse(
        status_code=200,
        content={"authenticated": True},
        headers={"Cache-Control": "no-store"},
    )
    remember_webui_auth_client(request)
    set_ui_session_cookie(response, request, new_ui_session())
    return response


async def _cancel_speech_job(job_id: str) -> bool:
    """Cancel one pending speech job or its identity-bound active request."""
    event = TaskEvent(task_id=job_id, event="cancelled", status="cancelled")
    queued = False
    subscriptions: tuple[TaskSubscription, ...] = ()
    with server_session.speech_jobs_lock:
        job = server_session.speech_jobs.get(job_id)
        if job is None or job.status in {"completed", "failed", "cancelled"}:
            return False
        if job.status == "queued":
            for request in tuple(server_session.speech_job_queue):
                if request[0] == job_id:
                    server_session.speech_job_queue.remove(request)
                    break
            queued = True
        elif server_session.active_speech_task_id != job_id:
            return False
        job.cancel_event.set()
        job.status = "cancelled"
        job.updated_at = time.time()
        job.events.append(event)
        subscriptions = tuple(job.subscriptions)
        celune = server_session.bound_celune

    server_jobs.publish_runtime_task_event(event)
    for subscription in subscriptions:
        subscription.put(event)
    if queued:
        return True

    if celune is None:
        return True
    try:
        await celune.force_stop_speech_request_async(job_id)
    except Exception as error:
        celune.log(
            format_error_message(
                string("api.speech_cancel_failed"),
                error,
                getattr(celune, "log_level", "info"),
            ),
            "warning",
        )
    return True


async def _send_task_events(
    websocket: WebSocket,
    subscription: TaskSubscription,
) -> None:
    """Send retained and live task events until a terminal event is observed."""
    try:
        while True:
            event = await subscription.next_event()
            await websocket.send_json(event.model_dump(mode="json", exclude_none=True))
            if event.event in {"completed", "failed", "cancelled"}:
                break
    except (TaskSubscriptionClosed, WebSocketDisconnect, RuntimeError):
        pass


async def _receive_task_commands(websocket: WebSocket, job_id: str) -> None:
    """Receive API-layer commands without taking ownership of task execution."""
    try:
        while True:
            payload = await websocket.receive_json()
            try:
                command = TaskCommand.model_validate(payload)
            except (TypeError, ValueError):
                response = TaskCommandResponse(
                    task_id=job_id,
                    accepted=False,
                    status="invalid_command",
                )
            else:
                accepted = await _cancel_speech_job(job_id)
                response = TaskCommandResponse(
                    task_id=job_id,
                    command=command.command,
                    accepted=accepted,
                    status="cancelled" if accepted else "not_cancelled",
                )
            await websocket.send_json(
                response.model_dump(mode="json", exclude_none=True)
            )
    except (WebSocketDisconnect, RuntimeError):
        pass


@api.websocket("/v1/ws/tasks/{job_id}")
async def speech_task_websocket(websocket: WebSocket, job_id: str) -> None:
    """Stream one accepted speech task without owning its Core execution.

    Args:
        websocket: The client WebSocket connection.
        job_id: The speech task ID to stream.
    """
    if not websocket_authenticated(websocket):
        await websocket.close(code=4401)
        return

    try:
        subscription = server_jobs.subscribe_to_speech_job(job_id)
    except TaskSubscriptionLimitExceeded:
        await websocket.close(code=4429)
        return
    if subscription is None:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    sender = asyncio.create_task(_send_task_events(websocket, subscription))
    receiver = asyncio.create_task(_receive_task_commands(websocket, job_id))
    try:
        done, pending = await asyncio.wait(
            {sender, receiver},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in done:
            with contextlib.suppress(asyncio.CancelledError, RuntimeError):
                await task
    finally:
        server_jobs.unsubscribe_from_speech_job(job_id, subscription)
        if websocket.client_state.name != "DISCONNECTED":
            with contextlib.suppress(RuntimeError):
                await websocket.close()


@api.websocket("/events")
async def runtime_events_websocket(websocket: WebSocket) -> None:
    """Stream the unified runtime event bus to an authenticated client."""
    if not websocket_authenticated(websocket):
        await websocket.close(code=4401)
        return

    raw_events = websocket.query_params.get("events")
    events: Optional[frozenset[str]] = None
    if raw_events is not None:
        names = tuple(name.strip() for name in raw_events.split(",") if name.strip())
        if not names or len(names) > 32 or any(len(name) > 80 for name in names):
            await websocket.close(code=4400)
            return
        events = frozenset(names)
    raw_after_id = websocket.query_params.get("after_id")
    try:
        after_id = int(raw_after_id) if raw_after_id is not None else None
    except ValueError:
        await websocket.close(code=4400)
        return
    if after_id is not None and after_id < 0:
        await websocket.close(code=4400)
        return

    await websocket.accept()
    subscription = runtime_event_bus.subscribe(
        asyncio.get_running_loop(),
        events=events,
        after_id=after_id,
    )
    sender = asyncio.create_task(_send_runtime_events(websocket, subscription))
    receiver = asyncio.create_task(
        _receive_runtime_event_commands(websocket, subscription)
    )
    try:
        done, pending = await asyncio.wait(
            {sender, receiver},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in done:
            with contextlib.suppress(asyncio.CancelledError, RuntimeError):
                await task
    finally:
        runtime_event_bus.unsubscribe(subscription)
        if websocket.client_state.name != "DISCONNECTED":
            with contextlib.suppress(RuntimeError):
                await websocket.close()


async def _send_runtime_events(
    websocket: WebSocket,
    subscription: EventSubscription,
) -> None:
    """Send subscribed runtime events until the client disconnects."""
    try:
        while True:
            event = await subscription.next_event()
            await websocket.send_json(event.to_dict())
    except (WebSocketDisconnect, RuntimeError):
        pass


async def _receive_runtime_event_commands(
    websocket: WebSocket,
    subscription: EventSubscription,
) -> None:
    """Handle subscription filters and liveness pings for the event socket."""
    try:
        while True:
            payload = await websocket.receive_json()
            if not isinstance(payload, dict):
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": string("api.events_invalid_command"),
                    }
                )
                continue
            command = payload.get("type")
            if command == "ping":
                await websocket.send_json({"type": "pong"})
            elif command == "subscribe":
                names = payload.get("events")
                if names is None:
                    subscription.set_events(None)
                elif (
                    isinstance(names, list)
                    and 0 < len(names) <= 32
                    and all(
                        isinstance(name, str) and 0 < len(name) <= 80 for name in names
                    )
                ):
                    subscription.set_events(frozenset(names))
                else:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": string("api.events_invalid_filter"),
                        }
                    )
            else:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": string("api.events_unknown_command"),
                    }
                )
    except (WebSocketDisconnect, RuntimeError):
        pass


@api.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    """Favicon endpoint.

    Returns:
        FileResponse: The app favicon file.
    """

    return FileResponse(
        runtime_root() / "resources" / "celune.ico",
        media_type="image/x-icon",
    )


@api.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect the API root to Celune's mounted browser UI.

    Returns:
        RedirectResponse: Redirect response pointing at the mounted WebUI.
    """
    return RedirectResponse(url="/ui/")


@api.get("/v1", response_model=RootResponse)
def api_root() -> RootResponse:
    """API root endpoint.

    Returns:
        RootResponse: The response with Celune's underlying state.
    """
    try:
        celune = require_celune()
        return RootResponse(status=celune.cur_state)
    except HTTPException:
        return RootResponse(status="error")


@api.get("/v1/version", response_model=VersionResponse)
def version() -> VersionResponse:
    """API version endpoint.

    Returns:
        VersionResponse: The underlying app version the API is connected to.
    """
    return VersionResponse(version=f"{APP_NAME} {__version__}")


def _model_consent_document(
    metadata: ModelMetadata,
    *,
    include_prompt: bool = False,
) -> JSON:
    """Serialize catalog metadata and localized confirmation details."""
    consented = not metadata.requires_consent or consent_status(metadata)
    document = metadata.to_dict(consented=consented)
    if include_prompt:
        prompt, instruction = consent_prompt_text(metadata)
        document.update(
            {
                "prompt": prompt,
                "instruction": instruction,
                "details": cast(
                    JSONSerializable,
                    list(consent_details(metadata)),
                ),
                "source_url": metadata.license_url or metadata.repository_url,
                "entry_hint": string("registry.consent_entry_hint"),
                "consent_phrase": string("registry.consent_phrase"),
                "accept_label": string("registry.consent_accept"),
                "decline_label": string("registry.consent_decline"),
                "accepted_message": string("registry.consent_accepted_retry"),
                "declined_message": string("registry.consent_declined"),
                "submit_failed_message": string("registry.consent_submit_failed"),
            }
        )
    return document


def _openai_model_documents(celune: Optional[Celune]) -> list[JSON]:
    """Return OpenAI-style model records for features available in this mode."""
    if celune is None:
        return []

    model_ids: list[str] = []
    speech_available = _resolve_operation_backend(celune, "say") is not None
    if speech_available:
        model_ids.append("tts-1")

    from .persona.impl import persona_config, persona_enabled, persona_model_id

    if persona_enabled(celune.config):
        with celune.model_lock:
            persona_ready = celune.persona_ready and celune.vision is not None
        if persona_ready:
            model_ids.extend(("celune-current", persona_model_id(celune.config)))
            if not voice_conversion_mode_active(celune):
                from .registry.asr import (
                    WHISPER_TINY_MODEL_ID,
                    DEFAULT_PERSONA_SPEECH_MODEL_ID,
                )

                speech_model_id = persona_config(celune.config).get("speech_model_id")
                if not isinstance(speech_model_id, str) or not speech_model_id.strip():
                    speech_model_id = DEFAULT_PERSONA_SPEECH_MODEL_ID
                model_ids.extend(
                    (
                        "whisper-1",
                        speech_model_id,
                        "whisper-tiny",
                        WHISPER_TINY_MODEL_ID,
                    )
                )

    created = int(time.time())
    return [
        {
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": "celune",
        }
        for model_id in dict.fromkeys(model_ids)
    ]


@api.get("/v1/models")
def models() -> JSON:
    """List OpenAI-style available models and Celune's consent catalog."""
    catalog = {metadata.model_id: metadata for metadata in registered_models()}
    catalog.update(
        {
            metadata.model_id: metadata
            for metadata in pending_model_consents()
            if metadata.model_id not in catalog
        }
    )
    return {
        "object": "list",
        "data": cast(
            JSONSerializable,
            _openai_model_documents(server_session.bound_celune),
        ),
        "commercial_mode": commercial_mode_enabled(),
        "models": cast(
            JSONSerializable,
            [
                _model_consent_document(metadata)
                for metadata in sorted(
                    catalog.values(),
                    key=lambda item: (item.category, item.model_id),
                )
            ],
        ),
    }


def _webui_asset_response(asset_name: str) -> Optional[Response]:
    """Build a response for a Celune-owned WebUI asset, if it is recognized."""
    if asset_name == "theme.css":
        return Response(
            content=server_session.webui_theme_style,
            media_type="text/css",
            headers={"Cache-Control": "no-store"},
        )
    asset = webui.webui_asset_response_data(asset_name)
    if asset is None:
        return None
    content, media_type = asset
    return Response(
        content=content,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=3600"},
    )


def _submit_model_consent(body: ModelConsentRequest) -> JSON:
    """Apply one exact-revision acknowledgement submitted by a client."""
    metadata = model_metadata_for_revision(body.model_id, body.revision)
    record_model_consent(body.model_id, body.revision, body.accepted)
    return {
        "accepted": body.accepted,
        "model": _model_consent_document(metadata),
    }


@api.post("/v1/models/consent")
def submit_model_consent(body: ModelConsentRequest) -> JSON:
    """Acknowledge model terms for one exact Hugging Face commit."""
    return _submit_model_consent(body)


@api.get("/ui/models/pending", include_in_schema=False)
def webui_pending_model_consents() -> JSON:
    """Return localized pending prompts to the authenticated browser UI."""
    pending = pending_model_consents()
    return {
        "pending": [
            _model_consent_document(metadata, include_prompt=True)
            for metadata in pending
        ],
        "status": (
            string("registry.waiting_status")
            if pending
            else server_session.webui_status_text
        ),
    }


@api.post("/ui/models/consent", include_in_schema=False)
def webui_submit_model_consent(body: ModelConsentRequest) -> JSON:
    """Submit the browser UI's decision for one exact model revision."""
    return _submit_model_consent(body)


@api.post("/v1/speak", response_model=None)
def speak(body: SpeakRequest) -> Union[StreamingResponse, JSONResponse]:
    """Queue speech and stream audio, or accept a non-blocking job request.

    Args:
        body: A speech request body.

    Returns:
        Union[StreamingResponse, JSONResponse]: Audio chunks or the accepted job result.
    """
    if body.non_blocking:
        return _enqueue_speech_request(body)

    celune = require_celune()
    if not _wake_for_speech_request(celune):
        return JSONResponse(
            status_code=409,
            content={"error": "not_ready", "message": string("webui.busy_try_again")},
        )
    if _resolve_operation_backend(celune, "say") is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "unsupported_operation",
                "message": _speech_unavailable_message(celune),
            },
        )

    api_log("SPEAK(SYNC)", body.content)
    chunks = celune.say_stream(
        body.content, save=body.save, speed=body.speed, pause=body.pause
    )
    if chunks is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "not_ready",
                "message": string("webui.busy_try_again"),
            },
        )

    return StreamingResponse(
        audio_bytes(chunks, output_format=body.response_format),
        media_type=audio_media_type(body.response_format),
        headers=stream_headers(output_format=body.response_format),
    )


def _openai_error_response(
    status_code: int,
    message: str,
    *,
    code: str,
    param: Optional[str] = None,
) -> JSONResponse:
    """Build an OpenAI-shaped API error object."""
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": code,
            }
        },
    )


def _openai_persona_model_id(celune: Celune) -> str:
    """Return the configured model ID for Persona chat requests."""
    from .persona.impl import persona_model_id

    return persona_model_id(celune.config)


def _openai_persona_mode_enabled(celune: Celune) -> bool:
    """Return whether the current operation mode permits Persona inference."""
    from .persona.impl import persona_enabled

    return persona_enabled(celune.config)


def _openai_asr_model_id(celune: Celune, requested_model: str) -> Optional[str]:
    """Resolve supported OpenAI Whisper labels to Celune's reviewed ASR models."""
    from .persona.impl import persona_config
    from .registry.asr import WHISPER_TINY_MODEL_ID, DEFAULT_PERSONA_SPEECH_MODEL_ID

    configured = persona_config(celune.config).get("speech_model_id")
    configured_model = (
        configured.strip()
        if isinstance(configured, str) and configured.strip()
        else DEFAULT_PERSONA_SPEECH_MODEL_ID
    )
    model_aliases = {
        "whisper-1": configured_model,
        "whisper-tiny": WHISPER_TINY_MODEL_ID,
    }
    resolved = model_aliases.get(requested_model, requested_model)
    if resolved in {configured_model, WHISPER_TINY_MODEL_ID}:
        return resolved
    return None


def _run_openai_transcription(
    audio: np.ndarray,
    sample_rate: int,
    model_id: str,
    language: Optional[str],
    response_format: str,
) -> tuple[str, tuple[WhisperSegment, ...]]:
    """Run one Whisper request and release its temporary model resources."""
    from .persona.asr import WhisperTranscriber

    transcriber = WhisperTranscriber(model_id, language=language)
    try:
        if response_format in {"json", "text"}:
            return transcriber.transcribe(audio, sample_rate), ()
        segments = transcriber.transcribe_segments(audio, sample_rate)
        text = "".join(segment.text for segment in segments).strip()
        if not text:
            text = transcriber.transcribe(audio, sample_rate)
        return text, segments
    finally:
        transcriber.unload()


def _openai_subtitle_time(seconds: float, separator: str) -> str:
    """Format seconds as an SRT or WebVTT timestamp."""
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}{separator}{milliseconds:03d}"


def _openai_transcription_result(
    text: str,
    segments: tuple[WhisperSegment, ...],
    duration: float,
    response_format: str,
    language: Optional[str],
) -> Union[JSON, Response]:
    """Build a transcription response in the selected OpenAI format."""
    if response_format == "text":
        return Response(content=text, media_type="text/plain")

    resolved_segments = segments or (
        (WhisperSegment(text=text, start=0.0, end=duration),) if text else ()
    )
    if response_format in {"srt", "vtt"}:
        separator = "," if response_format == "srt" else "."
        parts = ["WEBVTT\n"] if response_format == "vtt" else []
        for index, segment in enumerate(resolved_segments, start=1):
            start = _openai_subtitle_time(segment.start, separator)
            end = _openai_subtitle_time(segment.end, separator)
            cue = f"{start} --> {end}\n{segment.text.strip()}\n"
            if response_format == "srt":
                parts.append(f"{index}\n{cue}")
            else:
                parts.append(cue)
        return Response(content="\n".join(parts), media_type="text/plain")

    if response_format == "json":
        return {"text": text}

    result: JSON = {
        "task": "transcribe",
        "duration": duration,
        "text": text,
        "segments": [
            {
                "id": index,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "words": [
                    {"word": word.text, "start": word.start, "end": word.end}
                    for word in segment.words
                ],
            }
            for index, segment in enumerate(resolved_segments)
        ],
    }
    if language:
        result["language"] = language
    return result


@api.post("/v1/audio/speech", response_model=None)
async def openai_speech(
    body: OpenAISpeechRequest,
) -> Union[StreamingResponse, JSONResponse]:
    """Generate audio through the OpenAI audio speech request shape."""
    celune = require_celune()
    if getattr(celune, "sleeping", False) and not await celune.wake_from_sleep_async():
        return _openai_error_response(
            409,
            string("webui.busy_try_again"),
            code="not_ready",
        )
    if _resolve_operation_backend(celune, "say") is None:
        return _openai_error_response(
            409,
            _speech_unavailable_message(celune),
            code="unsupported_operation",
        )
    if celune.input_mode != "text_to_speech":
        return _openai_error_response(
            409,
            string("webui.busy_try_again"),
            code="not_ready",
        )
    if body.voice not in celune.voices:
        return _openai_error_response(
            400,
            string("api.invalid_voice"),
            code="invalid_value",
            param="voice",
        )
    if body.voice != celune.current_voice and not await celune.set_voice_async(
        body.voice
    ):
        return _openai_error_response(
            409,
            string("webui.cannot_change_voice_right_now"),
            code="voice_unavailable",
            param="voice",
        )

    api_log("AUDIO(SPEECH)", body.input)
    chunks = celune.say_stream(
        body.input,
        save=False,
        speed=body.speed,
        instructions=body.instructions,
        pause=body.pause,
    )
    if chunks is None:
        return _openai_error_response(
            409,
            string("webui.busy_try_again"),
            code="not_ready",
        )

    return StreamingResponse(
        audio_bytes(chunks, output_format=body.response_format),
        media_type=audio_media_type(body.response_format),
        headers=stream_headers(output_format=body.response_format),
    )


@api.post("/v1/audio/transcriptions", response_model=None)
async def openai_transcriptions(
    file: Annotated[UploadFile, File()],
    model: str = Form(..., min_length=1, max_length=256),
    language: Optional[str] = Form(default=None, max_length=64),
    response_format: Literal["json", "text", "verbose_json", "srt", "vtt"] = Form(
        default="json"
    ),
) -> Union[JSON, Response, JSONResponse]:
    """Transcribe an audio upload with the active Persona Whisper service."""
    celune = require_celune()
    if not _openai_persona_mode_enabled(celune) or voice_conversion_mode_active(celune):
        return _openai_error_response(
            409,
            string("api.persona_mode_unavailable"),
            code="unsupported_operation",
        )
    with celune.model_lock:
        persona_ready = celune.persona_ready and celune.vision is not None
    if not persona_ready:
        return _openai_error_response(
            409,
            string("webui.busy_try_again"),
            code="not_ready",
        )

    model_id = _openai_asr_model_id(celune, model)
    if model_id is None:
        return _openai_error_response(
            400,
            string("api.invalid_model"),
            code="invalid_value",
            param="model",
        )

    data = await file.read(server_session.max_sfx_upload_bytes + 1)
    await file.close()
    if len(data) > server_session.max_sfx_upload_bytes:
        return _openai_error_response(
            413,
            string("api.transcription_too_large"),
            code="request_too_large",
            param="file",
        )
    if not data:
        return _openai_error_response(
            400,
            string("api.invalid_audio_file"),
            code="invalid_value",
            param="file",
        )

    try:
        audio, sample_rate = await run_in_threadpool(decode_uploaded_audio, data)
    except AudioUploadLimitError:
        return _openai_error_response(
            413,
            string("api.transcription_too_large"),
            code="request_too_large",
            param="file",
        )
    except (RuntimeError, ValueError):
        return _openai_error_response(
            400,
            string("api.invalid_audio_file"),
            code="invalid_value",
            param="file",
        )
    if audio.size == 0 or sample_rate <= 0:
        return _openai_error_response(
            400,
            string("api.invalid_audio_file"),
            code="invalid_value",
            param="file",
        )

    language_value = language.strip() if language and language.strip() else None
    if language_value is None or language_value.lower() == "auto":
        from .persona.impl import persona_config

        configured_language = persona_config(celune.config).get("speech_language")
        language_value = (
            configured_language.strip()
            if isinstance(configured_language, str)
            and configured_language.strip().lower() != "auto"
            else None
        )

    lease = None
    component_locks = getattr(celune, "component_locks", None)
    if component_locks is not None:
        from .typing.locks import (
            ComponentLockName,
            ComponentLockOwner,
            ComponentLockRequirement,
        )

        acquisition, lease = component_locks.try_acquire_lease(
            (ComponentLockRequirement(ComponentLockName.ASR),),
            ComponentLockOwner(operation_id=f"openai-asr:{uuid.uuid4().hex}"),
        )
        if not acquisition.acquired:
            return _openai_error_response(
                409,
                string("webui.busy_try_again"),
                code="not_ready",
            )

    try:
        text, segments = await run_in_threadpool(
            _run_openai_transcription,
            audio,
            sample_rate,
            model_id,
            language_value,
            response_format,
        )
    except ModelConsentDeclined:
        return _openai_error_response(
            403,
            string("api.invalid_model"),
            code="model_consent_declined",
            param="model",
        )
    except ModelConsentRequired:
        raise
    except Exception as error:
        celune.log(
            format_error_message(
                string("api.transcription_failed"),
                error,
                celune.log_level,
            ),
            "warning",
        )
        return _openai_error_response(
            500,
            string("api.transcription_failed"),
            code="server_error",
        )
    finally:
        if lease is not None:
            lease.release()

    duration = float(audio.shape[0] / sample_rate)
    return _openai_transcription_result(
        text,
        segments,
        duration,
        response_format,
        language_value,
    )


@api.post("/v1/chat/completions", response_model=None)
def openai_chat_completions(
    body: OpenAIChatCompletionRequest,
) -> Union[JSON, JSONResponse]:
    """Return a text completion from the active Persona language model."""
    celune = require_celune()
    if not _openai_persona_mode_enabled(celune):
        return _openai_error_response(
            409,
            string("api.persona_mode_unavailable"),
            code="unsupported_operation",
        )
    if body.stream:
        return _openai_error_response(
            400,
            string("api.openai_streaming_unavailable"),
            code="unsupported_value",
            param="stream",
        )

    active_model_id = _openai_persona_model_id(celune)
    if body.model not in {"celune-current", active_model_id}:
        return _openai_error_response(
            404,
            string("api.invalid_model"),
            code="model_not_found",
            param="model",
        )

    user_messages = [
        message.content.strip()
        for message in body.messages
        if message.role == "user" and message.content.strip()
    ]
    if not user_messages:
        return _openai_error_response(
            400,
            string("api.invalid_input"),
            code="invalid_value",
            param="messages",
        )

    with celune.model_lock:
        persona_ready = celune.persona_ready and celune.vision is not None
    if not persona_ready:
        return _openai_error_response(
            409,
            string("webui.busy_try_again"),
            code="not_ready",
        )

    from .persona.conversation import extract_persona_text, build_persona_request

    try:
        persona_payload = build_persona_request(celune, user_messages[-1])
        system_parts: list[str] = []
        persona_system = persona_payload.get("system")
        if isinstance(persona_system, str) and persona_system.strip():
            system_parts.append(persona_system.strip())
        client_messages: list[dict[str, str]] = []
        for message in body.messages:
            if message.role in {"system", "developer"}:
                content = message.content.strip()
                if content:
                    system_parts.append(content)
            else:
                client_messages.append(
                    {"role": message.role, "content": message.content}
                )
        persona_payload["messages"] = cast(
            JSONSerializable,
            [
                {"role": "system", "content": "\n\n".join(system_parts)},
                *client_messages,
            ],
        )
        persona_payload["max_new_tokens"] = (
            body.max_completion_tokens or body.max_tokens or 220
        )
        persona_payload["temperature"] = body.temperature
        persona_payload["top_p"] = body.top_p
    except Exception as error:
        celune.log(
            format_error_message(
                string("pipeline.persona_request_failed"),
                error,
                celune.log_level,
            ),
            "warning",
        )
        return _openai_error_response(
            500,
            string("pipeline.persona_request_failed"),
            code="server_error",
        )

    lease = None
    component_locks = getattr(celune, "component_locks", None)
    if component_locks is not None:
        from .typing.locks import (
            ComponentLockName,
            ComponentLockOwner,
            ComponentLockRequirement,
        )

        acquisition, lease = component_locks.try_acquire_lease(
            (ComponentLockRequirement(ComponentLockName.VLM),),
            ComponentLockOwner(operation_id=f"openai-chat:{uuid.uuid4().hex}"),
        )
        if not acquisition.acquired:
            return _openai_error_response(
                409,
                string("webui.busy_try_again"),
                code="not_ready",
            )

    try:
        with celune.model_lock:
            vision = celune.vision
            persona_ready = celune.persona_ready
        if vision is None or not persona_ready:
            return _openai_error_response(
                409,
                string("webui.busy_try_again"),
                code="not_ready",
            )

        response = vision.post(json=persona_payload)
        response.raise_for_status()
        completion = extract_persona_text(response.json())
        if not completion:
            return _openai_error_response(
                502,
                string("pipeline.persona_empty_response"),
                code="server_error",
            )
        prompt_tokens = response.prompt_tokens or 0
        completion_tokens = response.completion_tokens or 0
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": active_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": completion},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    except ModelConsentRequired:
        raise
    except Exception as error:
        celune.log(
            format_error_message(
                string("pipeline.persona_request_failed"),
                error,
                celune.log_level,
            ),
            "warning",
        )
        return _openai_error_response(
            500,
            string("pipeline.persona_request_failed"),
            code="server_error",
        )
    finally:
        if lease is not None:
            lease.release()


@api.post("/v1/speak/stream", response_model=None)
def speak_stream(body: SpeakRequest) -> Union[StreamingResponse, JSONResponse]:
    """Stream each generated speech chunk as a complete PCM24 FLAC or WAV part."""
    celune = require_celune()
    if not _wake_for_speech_request(celune):
        return JSONResponse(
            status_code=409,
            content={"error": "not_ready", "message": string("webui.busy_try_again")},
        )
    if _resolve_operation_backend(celune, "say") is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "unsupported_operation",
                "message": _speech_unavailable_message(celune),
            },
        )

    api_log("SPEAK(STREAM)", body.content)
    chunks = celune.say_stream(
        body.content, save=body.save, speed=body.speed, pause=body.pause
    )
    if chunks is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "not_ready",
                "message": string("webui.busy_try_again"),
            },
        )

    return StreamingResponse(
        flac_stream_parts(
            chunks,
            AUDIO_STREAM_BOUNDARY,
            on_disconnect=lambda: force_stop_streamed_speech(celune),
            output_format=body.response_format,
        ),
        media_type=f"multipart/mixed; boundary={AUDIO_STREAM_BOUNDARY}",
        headers={
            **stream_headers(output_format=body.response_format),
            "X-Audio-Format": f"multipart-{body.response_format}-pcm24",
        },
    )


@api.post("/v1/sing", response_model=None)
def sing(body: SpeakRequest) -> Union[StreamingResponse, JSONResponse]:
    """Validate CESN, queue singing, and stream generated audio to the caller."""
    celune = require_celune()
    if not _wake_for_speech_request(celune):
        return JSONResponse(
            status_code=409,
            content={"error": "not_ready", "message": string("webui.busy_try_again")},
        )
    backend = _resolve_operation_backend(celune, "sing")
    if backend is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "unsupported_operation",
                "message": string("api.singing_backend_required"),
            },
        )

    notation_error = validate_singing_notation(celune, body.content, backend)
    if notation_error is not None:
        return JSONResponse(
            status_code=422,
            content={"error": "invalid_notation", "message": notation_error},
        )

    api_log("SING", body.content)
    chunks = celune.sing_stream(
        body.content, save=body.save, speed=body.speed, pause=body.pause
    )
    if chunks is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "not_ready",
                "message": string("webui.busy_try_again"),
            },
        )

    return StreamingResponse(
        audio_bytes(chunks, output_format=body.response_format),
        media_type=f"audio/{body.response_format}",
        headers=stream_headers(output_format=body.response_format),
    )


def _speech_pipeline_is_busy(celune: Celune) -> bool:
    """Return whether the shared speech pipeline cannot accept an API job."""
    if not celune.model_ready.is_set():
        return True
    with celune.say_lock:
        return (
            celune.locked
            or getattr(celune, "_reload_pending", False)
            or celune.cur_state in {"generating", "speaking", "reloading"}
        )


def _remove_queued_speech_job(job_id: str, session: ServerSession) -> None:
    """Remove one queued API request and clear its dispatch marker."""
    with session.speech_jobs_lock:
        for request in tuple(session.speech_job_queue):
            if request[0] == job_id:
                session.speech_job_queue.remove(request)
                break


def _fail_queued_speech_job(
    job_id: str,
    error: Optional[Exception],
    session: ServerSession,
) -> None:
    """Mark one queued API request failed and publish its terminal event."""
    celune = session.bound_celune
    message = (
        format_error_message(
            string("pipeline.gen_error"),
            error,
            getattr(celune, "log_level", "info"),
        )
        if error is not None
        else string("webui.busy_try_again")
    )
    with session.speech_jobs_lock:
        job = session.speech_jobs.get(job_id)
        if job is None or job.status != "queued":
            return
        job.status = "failed"
        job.updated_at = time.time()
        job.error = message
        event = TaskEvent(
            task_id=job_id,
            event="failed",
            status="failed",
            error="speech_unavailable",
        )
        job.events.append(event)
        subscriptions = tuple(job.subscriptions)
        if session.active_speech_task_id == job_id:
            session.active_speech_task_id = None
    server_jobs.publish_runtime_task_event(event)
    for subscription in subscriptions:
        subscription.put(event)


def _dispatch_speech_jobs(session: ServerSession) -> None:
    """Run accepted API requests one at a time as the speech pipeline frees."""
    while True:
        with session.speech_jobs_lock:
            if not session.speech_job_queue:
                session.speech_job_worker = None
                return
            job_id, content, save, output_format = session.speech_job_queue[0]
            job = session.speech_jobs.get(job_id)
            cancel_event = job.cancel_event if job is not None else None
            pause = job.pause if job is not None else 0.0
            speed = job.speed if job is not None else None

        if server_jobs.task_status(job_id, session) != "queued":
            _remove_queued_speech_job(job_id, session)
            continue

        celune = session.bound_celune
        if celune is None or celune.exit_requested:
            _fail_queued_speech_job(job_id, None, session)
            _remove_queued_speech_job(job_id, session)
            continue
        if _speech_pipeline_is_busy(celune):
            time.sleep(0.05)
            continue

        request_speed = getattr(celune, "speed", 1.0) if speed is None else speed
        batch_speed = (
            not save
            and request_speed != 1.0
            and getattr(celune, "can_use_rubberband", False)
        )
        generation_speed = 1.0 if batch_speed else speed
        try:
            chunks = celune.say_stream(
                content,
                save=save,
                request_id=job_id,
                cancel_event=cancel_event,
                speed=generation_speed,
                pause=pause,
            )
        except Exception as error:
            _fail_queued_speech_job(job_id, error, session)
            _remove_queued_speech_job(job_id, session)
            continue

        if chunks is None:
            if _speech_pipeline_is_busy(celune):
                time.sleep(0.05)
                continue
            _fail_queued_speech_job(job_id, None, session)
            _remove_queued_speech_job(job_id, session)
            continue

        event: Optional[TaskEvent] = None
        subscriptions: tuple[TaskSubscription, ...] = ()
        with session.speech_jobs_lock:
            job = session.speech_jobs.get(job_id)
            accepted = job is not None and job.status == "queued"
            if job is not None and accepted:
                if (
                    session.speech_job_queue
                    and session.speech_job_queue[0][0] == job_id
                ):
                    session.speech_job_queue.popleft()
                job.status = "running"
                job.updated_at = time.time()
                session.active_speech_task_id = job_id
                event = TaskEvent(
                    task_id=job_id,
                    event="started",
                    status="running",
                )
                job.events.append(event)
                subscriptions = tuple(job.subscriptions)

        if not accepted:
            collect_speech_job(job_id, chunks, session, output_format)
            _remove_queued_speech_job(job_id, session)
            continue

        if event is not None:
            server_jobs.publish_runtime_task_event(event)
            for subscription in subscriptions:
                subscription.put(event)
        collect_speech_job(
            job_id,
            chunks,
            session,
            output_format,
            speed=request_speed if batch_speed else 1.0,
        )


def _enqueue_speech_job(
    job_id: str,
    content: str,
    save: bool,
    output_format: Literal["flac", "wav"],
    pause: float = 0.0,
    session: ServerSession = server_session,
    *,
    speed: Optional[float] = None,
) -> bool:
    """Add one bounded API speech job and start the shared dispatcher."""
    with session.speech_jobs_lock:
        server_jobs.delete_expired_speech_jobs(time.time(), session)
        if len(session.speech_job_queue) >= MAX_PENDING_SPEECH_JOBS:
            return False
        session.speech_jobs[job_id] = SpeechJob(
            status="queued",
            created_at=time.time(),
            audio_format=output_format,
            pause=pause,
            speed=speed,
        )
        session.speech_job_queue.append((job_id, content, save, output_format))
        worker = session.speech_job_worker
        if worker is None or not worker.is_alive():
            worker = threading.Thread(
                target=_dispatch_speech_jobs,
                args=(session,),
                daemon=True,
                name=f"{APP_NAME}SpeechQueue",
            )
            session.speech_job_worker = worker
            try:
                worker.start()
            except Exception:
                session.speech_job_worker = None
                session.speech_job_queue.pop()
                session.speech_jobs.pop(job_id, None)
                raise
    return True


def _enqueue_speech_request(body: SpeakRequest) -> JSONResponse:
    """Accept speech as a bounded task and return its polling location."""
    celune = require_celune()
    if not _wake_for_speech_request(celune):
        return JSONResponse(
            status_code=409,
            content={"error": "not_ready", "message": string("webui.busy_try_again")},
        )
    if _resolve_operation_backend(celune, "say") is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "unsupported_operation",
                "message": _speech_unavailable_message(celune),
            },
        )
    if celune.input_mode != "text_to_speech":
        return JSONResponse(
            status_code=409,
            content={
                "error": "unsupported_operation",
                "message": string("webui.busy_try_again"),
            },
        )

    api_log("SPEAK(NON_BLOCKING)", body.content)
    job_id = uuid.uuid4().hex
    location = f"/v1/speak/jobs/{job_id}"
    if not _enqueue_speech_job(
        job_id,
        body.content,
        body.save,
        body.response_format,
        pause=body.pause,
        speed=body.speed,
    ):
        return JSONResponse(
            status_code=429,
            content={
                "error": "queue_full",
                "message": string("webui.busy_try_again"),
            },
        )
    return JSONResponse(
        status_code=202,
        content={"status": "accepted", "job_id": job_id, "location": location},
        headers={"Location": location},
    )


@api.post("/v1/speak/async", response_model=None)
def speak_async(body: SpeakRequest) -> JSONResponse:
    """Queue speech, return immediately, and expose the eventual result as a job.

    Args:
        body: A speech request body.

    Returns:
        JSONResponse: A 202 response with the created job ID, or an error payload.

    Raises:
        Exception: If speech-job setup or queueing fails unexpectedly.
    """
    return _enqueue_speech_request(body)


@api.post("/v1/think", response_model=None)
def think(body: ThinkRequest) -> Union[StreamingResponse, JSONResponse]:
    """Ask Persona to reply, optionally returning the generated utterance audio.

    Args:
        body: A think request body.

    Returns:
        Union[StreamingResponse, JSONResponse]: Captured reply audio when requested,
        an accepted response, or a JSON error payload.
    """
    celune = require_celune()
    if getattr(getattr(celune, "backend", None), "singing", False):
        return JSONResponse(
            status_code=409,
            content={
                "error": "unsupported_operation",
                "message": string("celune.persona_unavailable_singing"),
            },
        )

    api_log(
        "THINK",
        body.content
        if getattr(celune, "log_level", "info") == "debug"
        else f"[{string('api.content_protected')}]",
    )
    capture = SpeechCapture() if body.return_utterance else None
    if capture is None:
        accepted = celune.think(body.content)
    else:
        with use_speech_capture(capture):
            accepted = celune.think(body.content)
    if not accepted:
        if capture is not None:
            capture.finish()
        return JSONResponse(
            status_code=409,
            content={
                "error": "not_ready",
                "message": string("webui.busy_try_again"),
            },
        )

    if capture is not None:
        return StreamingResponse(
            audio_bytes(capture.stream_queue, output_format=body.response_format),
            media_type=audio_media_type(body.response_format),
            headers=stream_headers(output_format=body.response_format),
        )
    return JSONResponse(status_code=202, content={"status": "accepted"})


@api.get("/v1/speak/jobs/{job_id}", response_model=None)
def speak_job(job_id: str) -> Union[Response, JSONResponse]:
    """Return speech job status or its completed audio payload.

    Args:
        job_id: The speech job ID returned by ``/v1/speak/async``.

    Returns:
        Union[Response, JSONResponse]: A pending/error status payload, or audio.
    """
    job = server_jobs.speech_job_snapshot(job_id)
    if job is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "not_found",
                "message": string("api.speech_job_unknown"),
            },
        )

    if job.status != "completed":
        status_code = 500 if job.status == "failed" else 202
        content = {"status": job.status, "job_id": job_id}
        if job.error is not None:
            content["error"] = job.error
        return JSONResponse(status_code=status_code, content=content)

    return Response(
        content=job.audio
        or audio_payload(
            np.empty((0, 2), dtype=np.float32),
            job.audio_format,
        ),
        media_type=f"audio/{job.audio_format}",
        headers=stream_headers(output_format=job.audio_format),
    )


@api.post(
    "/v1/speak/jobs/{job_id}/cancel",
    response_model=None,
)
async def cancel_speech_job(job_id: str) -> Union[TaskCancelResponse, JSONResponse]:
    """Request explicit cancellation of one accepted speech task.

    Args:
        job_id: The speech task ID returned by ``/v1/speak/async``.

    Returns:
        Union[TaskCancelResponse, JSONResponse]: The cancellation result or an API error payload.
    """
    if server_jobs.task_status(job_id) is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "not_found",
                "message": string("api.speech_job_unknown"),
            },
        )

    if await _cancel_speech_job(job_id):
        return TaskCancelResponse(task_id=job_id)

    return JSONResponse(
        status_code=409,
        content={
            "error": "not_ready",
            "message": string("webui.busy_try_again"),
        },
    )


@api.post("/v1/voice", response_model=ActionResponse)
async def voice(body: VoiceRequest) -> Union[ActionResponse, JSONResponse]:
    """Change the active voice.

    Args:
        body: A voice change request body.

    Returns:
        Union[ActionResponse, JSONResponse]: The voice change response, or a JSON error payload if the voice change
        failed.
    """
    celune = require_celune()
    api_log("VOICE", body.voice_name)

    if getattr(getattr(celune, "backend", None), "singing", False):
        return JSONResponse(
            status_code=409,
            content={
                "error": "unsupported_operation",
                "message": string("celune.singing_voice_change_unavailable"),
            },
        )

    if body.voice_name not in celune.voices:
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_value",
                "message": string("api.invalid_voice"),
            },
        )

    if not await celune.set_voice_async(body.voice_name):
        return JSONResponse(
            status_code=500,
            content={
                "error": "request_failed",
                "message": string("webui.cannot_change_voice_right_now"),
            },
        )

    return ActionResponse(status="ok")


@api.post("/v1/sfx", response_model=None)
async def sfx(
    file: Annotated[UploadFile, File()],
    keep: bool = Form(True),
) -> Union[StreamingResponse, JSONResponse]:
    """Play an uploaded sound effect file and stream the audio chunks back to the caller.

    Args:
        file: The sound effect file to use with the request.
        keep: Whether the app should hold this sound effect until the next utterance.

    Returns:
        Union[StreamingResponse, JSONResponse]: The corresponding audio stream, or a JSON error payload if playback
        failed.
    """
    celune = require_celune()
    filename = file.filename or f"sfx_{uuid.uuid4()}"
    api_log("SFX", filename, f" (keep={keep})")

    data = await file.read(server_session.max_sfx_upload_bytes + 1)
    if len(data) > server_session.max_sfx_upload_bytes:
        return JSONResponse(
            status_code=413,
            content={
                "error": "request_too_large",
                "message": string("api.sound_too_large"),
            },
        )

    try:
        audio, sr = decode_uploaded_audio(data)
        audio = resample_audio(audio, sr)
    except AudioUploadLimitError:
        return JSONResponse(
            status_code=413,
            content={
                "error": "request_too_large",
                "message": string("api.sound_too_large"),
            },
        )
    except Exception as error:
        celune.log(
            format_error_message(
                string("api.invalid_input"),
                error,
                getattr(celune, "log_level", "info"),
            ),
            "warning",
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_audio",
                "message": string("api.invalid_input"),
            },
        )

    if not await run_in_threadpool(
        celune.play_audio, audio, BASE_SR, label=filename, keep=keep
    ):
        return JSONResponse(
            status_code=409,
            content={
                "error": "not_ready",
                "message": string("api.cannot_play_now"),
            },
        )

    def chunks() -> Iterator[bytes]:
        yield flac_bytes(audio)

    return StreamingResponse(
        chunks(),
        media_type="audio/flac",
        headers=stream_headers(),
    )


@api.post("/v1/convert", response_model=None)
async def convert_audio(
    file: Annotated[UploadFile, File()],
    f0_condition: Optional[bool] = Form(None),
) -> Union[StreamingResponse, JSONResponse]:
    """Convert an uploaded source audio file through the active VC backend.

    Args:
        file: The uploaded source audio file to convert.
        f0_condition: Optional override enabling singing mode pitch conditioning.

    Returns:
        Union[StreamingResponse, JSONResponse]: The converted audio stream, or a JSON error payload if conversion
        failed.
    """
    celune = require_celune()
    if not voice_conversion_mode_active(celune):
        return voice_conversion_unavailable_response()

    filename = file.filename or f"convert_{uuid.uuid4()}"
    api_log("CONVERT", filename)

    data = await file.read(server_session.max_sfx_upload_bytes + 1)
    if len(data) > server_session.max_sfx_upload_bytes:
        return JSONResponse(
            status_code=413,
            content={
                "error": "request_too_large",
                "message": string("api.source_audio_too_large"),
            },
        )

    try:
        audio, sample_rate = decode_uploaded_audio(data)
    except AudioUploadLimitError:
        return JSONResponse(
            status_code=413,
            content={
                "error": "request_too_large",
                "message": string("api.source_audio_too_large"),
            },
        )
    except Exception as error:
        celune.log(
            format_error_message(
                string("api.invalid_input"),
                error,
                getattr(celune, "log_level", "info"),
            ),
            "warning",
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_audio",
                "message": string("api.invalid_input"),
            },
        )

    try:
        output = await run_in_threadpool(
            celune.convert_audio,
            audio,
            sample_rate,
            label=filename,
            f0_condition=f0_condition,
        )
    except Exception as error:
        celune.log(
            format_error_message(
                string("api.could_not_convert"),
                error,
                getattr(celune, "log_level", "info"),
            ),
            "error",
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "request_failed",
                "message": string("api.could_not_convert"),
            },
        )

    if output is None:
        return JSONResponse(
            status_code=409,
            content={
                "error": "not_ready",
                "message": string("api.cannot_convert"),
            },
        )

    def chunks() -> Iterator[bytes]:
        prepared_audio = prepare_playback_audio(output.audio, output.sample_rate)
        yield flac_bytes(
            prepared_audio,
            sample_rate=BASE_SR,
        )

    return StreamingResponse(
        chunks(),
        media_type="audio/flac",
        headers=stream_headers(BASE_SR),
    )


api = gr.mount_gradio_app(
    api,
    build_webui(server_session),
    path="/ui",
    footer_links=[],
    show_error=True,
    css=WEBUI_CSS,
    head=WEBUI_HEAD,
)
api.mount("/", app=mcp_app)


_TUNNEL_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com\b", re.IGNORECASE)
_STARTUP_ANNOUNCEMENT_TIMEOUT = 10.0


class CloudflaredQuickTunnel:
    """Own one ``cloudflared`` quick-tunnel process for Celune's lifetime."""

    def __init__(self, log: Callable[[str, str], None]) -> None:
        """Create a tunnel manager.

        Args:
            log: Callback used to report tunnel status and its public URL.
        """
        self._log = log
        self._process: Optional[subprocess.Popen[str]] = None
        self._reader: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._port: Optional[int] = None
        self._startup_announced = False
        self._startup_timer: Optional[threading.Timer] = None

    def start(self, port: int) -> bool:
        """Start the public quick tunnel and watch for its endpoint URL.

        Args:
            port: Local API port to expose through Cloudflare.

        Returns:
            bool: ``True`` when ``cloudflared`` started, otherwise ``False``.
        """
        with self._lock:
            if self._closed:
                return False
            if self._process is not None and self._process.poll() is None:
                return True

            executable = shutil.which("cloudflared")
            if executable is None:
                self._log(
                    string("celune.cloudflared_missing", app_name=APP_NAME),
                    "warning",
                )
                return False

            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            )
            try:
                process = subprocess.Popen(  # pylint: disable=R1732
                    [executable, "tunnel", "--url", f"http://127.0.0.1:{port}"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=creationflags,
                )
            except OSError:
                self._log(
                    string("celune.cloudflared_failed", app_name=APP_NAME),
                    "warning",
                )
                return False

            self._stopping.clear()
            self._process = process
            self._port = port
            self._startup_announced = False
            atexit.register(self.stop)
            self._startup_timer = threading.Timer(
                _STARTUP_ANNOUNCEMENT_TIMEOUT,
                self._announce_local_start,
            )
            self._startup_timer.daemon = True
            self._startup_timer.start()
            self._reader = threading.Thread(
                target=self._read_output,
                args=(process,),
                daemon=True,
                name=f"{APP_NAME}Cloudflared",
            )
            self._reader.start()
        return True

    def _read_output(self, process: subprocess.Popen[str]) -> None:
        """Read ``cloudflared`` output without blocking Celune's API thread."""
        output = process.stdout
        if output is not None:
            for line in output:
                match = _TUNNEL_URL.search(line)
                if match is not None:
                    url = match.group(0)
                    if not self._announce_startup(url):
                        self._log(
                            string(
                                "celune.public_api_endpoint",
                                app_name=APP_NAME,
                                url=url,
                            ),
                            "info",
                        )

        return_code = process.wait()
        if not self._stopping.is_set():
            self._announce_local_start()
        if return_code != 0 and not self._stopping.is_set():
            self._log(string("celune.cloudflared_failed", app_name=APP_NAME), "warning")

    def _announce_local_start(self) -> None:
        """Report the local API URL when the tunnel URL is not ready in time."""
        with self._lock:
            port = self._port
        if port is not None:
            self._announce_startup(f"http://127.0.0.1:{port}")

    def _announce_startup(self, url: str) -> bool:
        """Log the first usable API URL, returning whether this call announced it."""
        with self._lock:
            if self._startup_announced or self._stopping.is_set():
                return False
            self._startup_announced = True
            timer = self._startup_timer
            self._startup_timer = None

        if timer is not None and timer is not threading.current_thread():
            timer.cancel()
        self._log(
            string("celune.api_started", app_name=APP_NAME, url=url),
            "info",
        )
        return True

    def stop(self) -> None:
        """Terminate the quick tunnel and wait for its process to exit."""
        with self._lock:
            self._closed = True
            process = self._process
            timer = self._startup_timer
            self._startup_timer = None
            if timer is not None:
                timer.cancel()
            if process is None:
                return

            atexit.unregister(self.stop)
            self._stopping.set()
            if process.poll() is None:
                with contextlib.suppress(OSError):
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        process.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=2)

            reader = self._reader
            if reader is not None and reader is not threading.current_thread():
                reader.join(timeout=1)
            self._process = None
            self._reader = None


def run_api(
    celune: Optional[Celune] = None,
    host: Optional[str] = None,
    port: int = 2060,
    token: Optional[str] = None,
    requests_per_minute: int = 60,
    on_started: Optional[Callable[[str, int], None]] = None,
) -> None:
    """Start the API.

    Args:
        celune: Running app instance to expose through the API.
        host: The IP address to bind to.
        port: The port to bind to.
        token: Token required for API requests.
        requests_per_minute: Maximum requests allowed per client each minute.
        on_started: Callback called after the server socket is listening.
    """
    if celune is not None:
        bind_celune(celune)

    configure_api_security(token=token, requests_per_minute=requests_per_minute)
    bind_host = resolve_api_host(token=token, host=host)
    configure_mcp_host_allowlist(bind_host)

    # noinspection HttpUrlsUsage
    def _default_started(bhost: str, bport: int) -> None:
        message = string(
            "celune.api_started",
            app_name=APP_NAME,
            url=f"http://{bhost}:{bport}",
        )
        if celune is not None:
            celune.log(message)
        else:
            print(message, flush=True)

    started_callback = on_started or _default_started
    config = uvicorn.Config(
        api,
        host=bind_host,
        port=port,
        log_level="warning",
    )
    server = StartedServer(
        config,
        on_started=lambda: started_callback(bind_host, port),
    )
    api_socket = _bind_api_socket(bind_host, port)
    server_session.current_api_server = server
    try:
        server.run(sockets=[api_socket])
    finally:
        api_socket.close()
        server_session.current_api_server = None


def start_api(
    celune: Celune,
    host: Optional[str] = None,
    port: int = 2060,
    token: Optional[str] = None,
    requests_per_minute: int = 60,
    startup_timeout: float = 5.0,
    on_started: Optional[Callable[[str, int], None]] = None,
    defer_startup_log: bool = False,
) -> threading.Thread:
    """Start the API in a background thread.

    Args:
        celune: Running app instance to expose through the API.
        host: The IP address to bind to.
        port: The port to bind to.
        token: Token required for API requests.
        requests_per_minute: Maximum requests allowed per client each minute.
        startup_timeout: Seconds to wait for startup confirmation.
        on_started: Optional callback after the server socket begins listening.
        defer_startup_log: Leave startup URL reporting to ``on_started``.

    Returns:
        threading.Thread: The daemon thread running the API server.
    """

    started = threading.Event()
    failed = threading.Event()

    # noinspection HttpUrlsUsage
    def _started(bind_host: str, bind_port: int) -> None:
        if not defer_startup_log or on_started is None:
            celune.log(
                string(
                    "celune.api_started",
                    app_name=APP_NAME,
                    url=f"http://{bind_host}:{bind_port}",
                )
            )
        if on_started is not None:
            on_started(bind_host, bind_port)
        started.set()

    def _runner() -> None:
        bind_host = resolve_api_host(token=token, host=host)
        try:
            run_api(
                celune,
                host=bind_host,
                port=port,
                token=token,
                requests_per_minute=requests_per_minute,
                on_started=_started,
            )
        except SystemExit as exc:
            if exc.code not in (0, None):
                failed.set()
                celune.log(
                    string("celune.api_runner_exited", code=exc.code),
                    "warning",
                )
        except Exception as e:
            failed.set()
            if isinstance(e, OSError) and _is_port_in_use_error(e):
                celune.log(string("celune.api_port_in_use", port=port), "warning")
            else:
                celune.log(
                    format_error_message(
                        string("celune.api_start_failed"),
                        e,
                        getattr(celune, "log_level", "info"),
                    ),
                    "warning",
                )

    thread = threading.Thread(target=_runner, daemon=True, name=f"{APP_NAME}API")
    thread.start()
    deadline = time.monotonic() + max(0.0, startup_timeout)
    while not started.is_set() and not failed.is_set() and time.monotonic() < deadline:
        time.sleep(0.05)

    if not started.is_set() and not failed.is_set():
        celune.log(
            string(
                "celune.api_runner_timeout",
                seconds=f"{startup_timeout:.1f}",
            ),
            "warning",
        )

    return thread
