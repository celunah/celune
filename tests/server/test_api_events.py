# SPDX-License-Identifier: Apache-2.0
"""Tests for the public unified runtime event WebSocket."""

import threading
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from celune import api
from celune.events.bus import runtime_event_bus


def test_runtime_event_websocket_filters_and_streams_events() -> None:
    """Stream only requested runtime events through the authenticated route."""
    previous_token = api.server_session.auth_token
    api.server_session.auth_token = None
    try:
        with (
            TestClient(api.api) as client,
            client.websocket_connect("/events?events=probe.ready") as websocket,
        ):

            def publish_events() -> None:
                time.sleep(0.05)
                runtime_event_bus.publish("probe.ignored", {"value": 0})
                runtime_event_bus.publish("probe.ready", {"value": 1})

            publisher = threading.Thread(target=publish_events)
            publisher.start()
            event = websocket.receive_json()
            publisher.join()

        assert event["event"] == "probe.ready"
        assert event["source"] == "runtime"
        assert event["data"] == {"value": 1}
        assert isinstance(event["id"], int)
    finally:
        api.server_session.auth_token = previous_token


def test_runtime_event_websocket_rejects_bad_authentication() -> None:
    """Reject unauthenticated clients before accepting an event subscription."""
    previous_token = api.server_session.auth_token
    api.server_session.auth_token = "runtime-event-test-token"
    try:
        with (
            TestClient(api.api) as client,
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect("/events"),
        ):
            pass
    finally:
        api.server_session.auth_token = previous_token
