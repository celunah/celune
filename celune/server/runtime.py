# SPDX-License-Identifier: Apache-2.0
"""Synchronous bridges and process lifecycle operations for server clients."""

from __future__ import annotations

import asyncio
import inspect
from typing import TYPE_CHECKING, Optional
from collections.abc import Callable, Awaitable

from fastapi import HTTPException

from .session import ServerSession, server_session

from ..typing.aliases import LogLevel
from ..typing.common import JSONSerializable

if TYPE_CHECKING:
    from ..celune import Celune


def require_celune(session: ServerSession = server_session) -> Celune:
    """Return the bound Celune instance or fail the server request.

    Args:
        session: Server state containing the active Celune binding.

    Returns:
        Celune: The runtime bound to the server session.

    Raises:
        HTTPException: If Celune is not currently bound to this server.
    """
    if session.bound_celune is None:
        raise HTTPException(
            status_code=503,
            detail="i'm not currently available",
        )
    return session.bound_celune


def voice_conversion_mode_active(celune: Optional[Celune]) -> bool:
    """Return whether the bound runtime is in voice-conversion mode."""
    if celune is None:
        return False
    predicate = getattr(celune, "is_voice_conversion_mode", None)
    if callable(predicate):
        return bool(predicate())
    return bool(
        getattr(celune, "input_mode", "text_to_speech") == "voice_conversion"
        or getattr(celune, "vc_backend", None) is not None
    )


def run_async_runtime_call(
    awaitable: Awaitable[JSONSerializable],
) -> JSONSerializable:
    """Run one async runtime call from a synchronous API or WebUI callback."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:

        async def await_result() -> JSONSerializable:
            return await awaitable

        return asyncio.run(await_result())
    raise RuntimeError("synchronous runtime calls cannot run on an active event loop")


def invoke_message_callback(
    callback: Callable[..., None],
    msg: str,
    severity: str,
    loglevel: LogLevel,
) -> None:
    """Invoke a message callback while preserving legacy two-argument callbacks."""
    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        callback(msg, severity, loglevel=loglevel)
        return

    try:
        signature.bind(msg, severity, loglevel=loglevel)
    except TypeError:
        callback(msg, severity)
    else:
        callback(msg, severity, loglevel=loglevel)


def shutdown_api_for_fatal_error(session: ServerSession = server_session) -> None:
    """Gracefully stop the API and browser UI after a fatal runtime failure."""
    session.bound_celune = None
    if session.current_api_server is not None:
        session.current_api_server.should_exit = True
