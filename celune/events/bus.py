# SPDX-License-Identifier: Apache-2.0
"""Thread-safe, bounded event fan-out for Celune runtime observers."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from ..typing.common import JSON, JSONSerializable

_EVENT_HISTORY_SIZE = 512
_SUBSCRIBER_QUEUE_SIZE = 256
_MAX_PENDING_EVENTS = 512


@dataclass(frozen=True)
class RuntimeEvent:
    """One JSON-safe event published by a Celune runtime source."""

    id: int
    event: str
    source: str
    timestamp: float
    data: JSON
    dropped_before: int = 0

    def to_dict(self) -> JSON:
        """Return the event in its stable WebSocket and MCP wire shape."""
        return {
            "id": self.id,
            "event": self.event,
            "source": self.source,
            "timestamp": self.timestamp,
            "data": self.data,
            "dropped_before": self.dropped_before,
        }


@dataclass(eq=False)
class EventSubscription:
    """One bounded async subscriber fed safely from arbitrary runtime threads."""

    loop: asyncio.AbstractEventLoop
    events: Optional[frozenset[str]] = None
    queue: asyncio.Queue[RuntimeEvent] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_SIZE),
        repr=False,
    )
    pending: deque[RuntimeEvent] = field(default_factory=deque, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    scheduled: bool = False
    closed: bool = False
    dropped: int = 0

    def accepts(self, event_name: str) -> bool:
        """Return whether the current filter accepts one event name."""
        return self.events is None or event_name in self.events

    def set_events(self, events: Optional[frozenset[str]]) -> None:
        """Replace this subscriber's event filter and clear stale queued data."""
        with self.lock:
            self.events = events
            self.pending.clear()
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def put(self, event: RuntimeEvent) -> None:
        """Queue one event without blocking its producer thread."""
        with self.lock:
            if self.closed or not self.accepts(event.event):
                return
            if len(self.pending) >= _MAX_PENDING_EVENTS:
                self.pending.popleft()
                self.dropped += 1
            self.pending.append(event)
            if self.scheduled:
                return
            self.scheduled = True
        try:
            self.loop.call_soon_threadsafe(self._drain)
        except RuntimeError:
            with self.lock:
                self.pending.clear()
                self.scheduled = False
                self.closed = True

    def _drain(self) -> None:
        """Transfer pending events to the owning loop's bounded queue."""
        with self.lock:
            pending = tuple(self.pending)
            self.pending.clear()
            self.scheduled = False
            dropped = self.dropped
            self.dropped = 0
        for event in pending:
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                dropped += 1
            if dropped:
                event = RuntimeEvent(
                    id=event.id,
                    event=event.event,
                    source=event.source,
                    timestamp=event.timestamp,
                    data=event.data,
                    dropped_before=event.dropped_before + dropped,
                )
                dropped = 0
            self.queue.put_nowait(event)

    async def next_event(self) -> RuntimeEvent:
        """Wait asynchronously for the next event in this subscription."""
        if self.closed:
            raise RuntimeError("event subscription is closed")
        return await self.queue.get()

    def close(self) -> None:
        """Stop accepting events and discard queued work."""
        with self.lock:
            self.closed = True
            self.pending.clear()


class RuntimeEventBus:
    """Publish retained runtime events to WebSocket and MCP subscribers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._history: deque[RuntimeEvent] = deque(maxlen=_EVENT_HISTORY_SIZE)
        self._subscriptions: set[EventSubscription] = set()
        self._next_id = 1

    def publish(
        self, event_name: str, data: JSON, source: str = "runtime"
    ) -> RuntimeEvent:
        """Retain and fan out one JSON-safe event without blocking consumers."""
        with self._lock:
            event = RuntimeEvent(
                id=self._next_id,
                event=event_name,
                source=source,
                timestamp=time.time(),
                data=data,
            )
            self._next_id += 1
            self._history.append(event)
            subscribers = tuple(self._subscriptions)
        for subscription in subscribers:
            subscription.put(event)
        return event

    def subscribe(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        events: Optional[frozenset[str]] = None,
        after_id: Optional[int] = None,
    ) -> EventSubscription:
        """Register a subscriber and optionally replay events after an ID."""
        subscription = EventSubscription(loop=loop, events=events)
        with self._lock:
            self._subscriptions.add(subscription)
            if after_id is not None:
                for event in self._history:
                    if event.id > after_id and subscription.accepts(event.event):
                        subscription.put(event)
        return subscription

    def unsubscribe(self, subscription: EventSubscription) -> None:
        """Remove a subscriber and release its queued events."""
        with self._lock:
            self._subscriptions.discard(subscription)
        subscription.close()

    def known_events(self) -> tuple[str, ...]:
        """Return event names currently retained for discovery and validation."""
        with self._lock:
            return tuple(sorted({event.event for event in self._history}))

    def latest_event_id(self) -> int:
        """Return the ID of the latest published event, or zero when empty."""
        with self._lock:
            return self._next_id - 1


def _json_value(value: object) -> Optional[JSONSerializable]:
    """Convert one runtime value to bounded JSON-safe data."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:8192]
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {"byte_length": len(value)}
    if isinstance(value, BaseException):
        return str(value)[:2048]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: converted
            for item in fields(value)
            if item.name != "celune"
            and (converted := _json_value(getattr(value, item.name))) is not None
        }
    if isinstance(value, dict):
        return {
            str(key): converted
            for key, item in value.items()
            if (converted := _json_value(item)) is not None
        }
    if isinstance(value, (list, tuple)):
        return [
            converted for item in value if (converted := _json_value(item)) is not None
        ]
    return str(value)[:512]


def event_payload(event: object) -> JSON:
    """Return a JSON-safe event payload without its live runtime reference."""
    converted = _json_value(event)
    return converted if isinstance(converted, dict) else {"value": converted}


runtime_event_bus = RuntimeEventBus()
