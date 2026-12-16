# SPDX-License-Identifier: Apache-2.0
"""Dataclasses used by the API server."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional

from ..exceptions import TaskSubscriptionClosed
from ..server.constants import MAX_TASK_SUBSCRIPTION_EVENTS
from ..typing.api import TaskStatus

if TYPE_CHECKING:
    from ..server.jobs import TaskEvent


@dataclass
class TaskSubscription:
    """Event-loop-owned queue with a thread-safe event publisher."""

    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue[Optional[TaskEvent]] = field(
        default_factory=lambda: asyncio.Queue(maxsize=MAX_TASK_SUBSCRIPTION_EVENTS),
        repr=False,
    )
    closed: threading.Event = field(default_factory=threading.Event)
    pending_events: deque[Optional[TaskEvent]] = field(
        default_factory=deque,
        repr=False,
    )
    pending_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    drain_scheduled: bool = False

    def _enqueue(self, event: Optional[TaskEvent]) -> None:
        """Enqueue an event or the close sentinel on the owning loop."""
        if event is None or not self.closed.is_set():
            if self.events.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self.events.get_nowait()
            self.events.put_nowait(event)

    def _drain_pending(self) -> None:
        """Move a bounded batch of thread-published events onto the loop queue."""
        with self.pending_lock:
            events = list(self.pending_events)
            self.pending_events.clear()
            self.drain_scheduled = False
        for event in events:
            self._enqueue(event)

    def _queue_for_loop(self, event: Optional[TaskEvent]) -> None:
        """Bound cross-thread events before scheduling work on the owning loop."""
        with self.pending_lock:
            if event is None:
                self.pending_events.clear()
            elif len(self.pending_events) >= MAX_TASK_SUBSCRIPTION_EVENTS:
                self.pending_events.popleft()
            self.pending_events.append(event)
            if self.drain_scheduled:
                return
            self.drain_scheduled = True

        try:
            self.loop.call_soon_threadsafe(self._drain_pending)
        except RuntimeError:
            with self.pending_lock:
                self.pending_events.clear()
                self.drain_scheduled = False

    def put(self, event: TaskEvent) -> None:
        """Queue one event for the subscribed WebSocket."""
        if not self.closed.is_set():
            self._queue_for_loop(event)

    def close(self) -> None:
        """Stop waiting for events without affecting the underlying task."""
        if self.closed.is_set():
            return
        self.closed.set()
        self._queue_for_loop(None)

    async def next_event(self) -> TaskEvent:
        """Wait natively on the subscription's event-loop queue."""
        if self.closed.is_set():
            raise TaskSubscriptionClosed
        event = await self.events.get()
        if event is None:
            raise TaskSubscriptionClosed
        return event


@dataclass
class SpeechJob:
    """In-memory state for an accepted speech request."""

    status: TaskStatus
    created_at: float
    audio: Optional[bytes] = None
    audio_format: Literal["flac", "wav"] = "flac"
    error: Optional[str] = None
    events: deque[TaskEvent] = field(
        default_factory=lambda: deque(maxlen=256),
        repr=False,
    )
    subscriptions: list[TaskSubscription] = field(default_factory=list, repr=False)
    updated_at: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    pause: float = 0.0
    speed: Optional[float] = None
