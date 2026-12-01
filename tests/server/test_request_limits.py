# SPDX-License-Identifier: Apache-2.0
"""Tests for early request-body limits on audio upload routes."""

import asyncio
from typing import cast

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from celune.server.request_limits import UploadRequestBodyLimitMiddleware


def test_chunked_upload_is_rejected_before_the_body_is_fully_consumed() -> None:
    """Enforce the upload cap even when Content-Length is absent."""
    response_messages: list[Message] = []
    chunks = iter(
        (
            {"type": "http.request", "body": b"123", "more_body": True},
            {"type": "http.request", "body": b"456", "more_body": False},
        )
    )
    downstream_called = False

    async def receive() -> Message:
        return next(chunks)

    async def send(message: Message) -> None:
        response_messages.append(message)

    async def consume_body(
        _scope: Scope,
        limited_receive: Receive,
        _send: Send,
    ) -> None:
        nonlocal downstream_called
        downstream_called = True
        while True:
            message = await limited_receive()
            if not message.get("more_body", False):
                return

    app = UploadRequestBodyLimitMiddleware(
        cast(ASGIApp, consume_body),
        max_bytes=lambda: 5,
        message_keys={"/v1/sfx": "api.sound_too_large"},
    )
    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/sfx",
        "headers": [],
        "asgi": {"version": "3.0"},
    }

    asyncio.run(app(scope, receive, send))

    assert downstream_called
    assert response_messages[0]["type"] == "http.response.start"
    assert response_messages[0]["status"] == 413
    assert response_messages[-1]["type"] == "http.response.body"
