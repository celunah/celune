# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared runtime event bus."""

import asyncio
import threading
from types import SimpleNamespace
from typing import cast

from celune.events.bus import RuntimeEventBus, runtime_event_bus
from celune.celune import Celune
from celune.dataclasses.events import StateChangedEvent
from celune.extensions.events import EventDispatcher


def test_core_dispatcher_forwards_typed_events_to_the_runtime_bus() -> None:
    """Publish typed engine events with the live Celune reference removed."""
    after_id = runtime_event_bus.latest_event_id()
    dispatcher = EventDispatcher(log_warning=lambda _message, _severity: None)
    dispatcher.emit(
        "state_changed",
        StateChangedEvent(
            celune=cast(Celune, SimpleNamespace()),
            old_state="idle",
            new_state="speaking",
        ),
    )

    async def receive() -> None:
        subscription = runtime_event_bus.subscribe(
            asyncio.get_running_loop(),
            events=frozenset({"state_changed"}),
            after_id=after_id,
        )
        try:
            event = await asyncio.wait_for(subscription.next_event(), timeout=1.0)
        finally:
            runtime_event_bus.unsubscribe(subscription)
        assert event.source == "core"
        assert event.data == {"old_state": "idle", "new_state": "speaking"}

    asyncio.run(receive())


def test_event_bus_filters_and_replays_events_after_an_id() -> None:
    """Replay only matching events newer than the requested cursor."""
    bus = RuntimeEventBus()
    first = bus.publish("status", {"message": "idle"})
    second = bus.publish("playback_start", {"source_id": 4})

    async def receive() -> None:
        subscription = bus.subscribe(
            asyncio.get_running_loop(),
            events=frozenset({"playback_start"}),
            after_id=first.id,
        )
        try:
            event = await asyncio.wait_for(subscription.next_event(), timeout=1.0)
        finally:
            bus.unsubscribe(subscription)
        assert event.id == second.id
        assert event.event == "playback_start"
        assert event.data == {"source_id": 4}

    asyncio.run(receive())


def test_event_bus_reports_dropped_events_for_a_slow_subscriber() -> None:
    """Expose bounded-queue loss so consumers can detect missed events."""
    bus = RuntimeEventBus()

    async def receive() -> None:
        subscription = bus.subscribe(asyncio.get_running_loop())
        for value in range(600):
            bus.publish("progress", {"value": value})
        try:
            event = await asyncio.wait_for(subscription.next_event(), timeout=1.0)
        finally:
            bus.unsubscribe(subscription)
        assert event.data["value"] == 344
        assert event.dropped_before > 0

    asyncio.run(receive())


def test_event_bus_delivers_from_a_worker_thread() -> None:
    """Wake native async consumers when a runtime thread publishes an event."""
    bus = RuntimeEventBus()

    async def receive() -> None:
        subscription = bus.subscribe(asyncio.get_running_loop())
        publisher = threading.Thread(
            target=bus.publish,
            args=("cedts.packet", {"kind": "progress"}),
        )
        publisher.start()
        publisher.join()
        try:
            event = await asyncio.wait_for(subscription.next_event(), timeout=1.0)
        finally:
            bus.unsubscribe(subscription)
        assert event.source == "runtime"
        assert event.data["kind"] == "progress"

    asyncio.run(receive())
