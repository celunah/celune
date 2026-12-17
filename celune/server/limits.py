# SPDX-License-Identifier: Apache-2.0
"""Request-body limits for API routes that accept uploaded audio."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Optional

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..i18n import string


class _RequestBodyLimitExceeded(Exception):
    """Signal that an upload exceeded its route-specific body limit."""

    def __init__(self, message_key: str) -> None:
        self.message_key = message_key


class UploadRequestBodyLimitMiddleware:
    """Bound encoded request bodies before multipart parsing can spool files."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: Callable[[], int],
        message_keys: Mapping[str, str],
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.message_keys = dict(message_keys)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Reject oversized audio requests before they reach the form parser."""
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        message_key = self.message_keys.get(str(scope.get("path", "")))
        if message_key is None:
            await self.app(scope, receive, send)
            return

        limit = max(0, self.max_bytes())
        content_length = _content_length(scope)
        if content_length is not None and content_length > limit:
            await self._reject(scope, receive, send, message_key)
            return

        received_bytes = 0

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                if isinstance(body, bytes):
                    received_bytes += len(body)
                    if received_bytes > limit:
                        raise _RequestBodyLimitExceeded(message_key)
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _RequestBodyLimitExceeded:
            await self._reject(scope, receive, send, message_key)

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        message_key: str,
    ) -> None:
        """Return a localized 413 response without retaining the request body."""
        response = JSONResponse(
            status_code=413,
            content={
                "error": "request_too_large",
                "message": string(message_key),
            },
        )
        await response(scope, receive, send)


def _content_length(scope: Scope) -> Optional[int]:
    """Read a valid Content-Length value from an ASGI HTTP scope."""
    for name, value in scope.get("headers", []):
        if name.lower() != b"content-length":
            continue
        try:
            length = int(value)
        except (TypeError, ValueError):
            return None
        return length if length >= 0 else None
    return None
