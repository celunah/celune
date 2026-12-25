# SPDX-License-Identifier: Apache-2.0
"""Collect request-scoped speech streams across a Persona turn."""

from __future__ import annotations

import contextvars
import queue
import threading
from contextlib import contextmanager
from collections.abc import Generator
from typing import Optional

from ..typing.pipeline import SpeechStreamQueue


class SpeechCapture:
    """Merge every generated utterance for one request into a single stream."""

    def __init__(self) -> None:
        """Start a worker that forwards request speech streams in submission order."""
        self.stream_queue: SpeechStreamQueue = queue.Queue()
        self._streams: queue.Queue[Optional[SpeechStreamQueue]] = queue.Queue()
        self._lock = threading.Lock()
        self._finished = False
        self._worker = threading.Thread(
            target=self._collect,
            daemon=True,
            name="CeluneSpeechCapture",
        )
        self._worker.start()

    def new_stream_queue(self) -> SpeechStreamQueue:
        """Register one generated utterance stream for ordered collection."""
        with self._lock:
            if self._finished:
                raise RuntimeError("speech capture is already finished")
            stream_queue: SpeechStreamQueue = queue.Queue(maxsize=2)
            self._streams.put_nowait(stream_queue)
        return stream_queue

    def finish(self) -> None:
        """Close the capture after all utterances for its request are queued."""
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self._streams.put_nowait(None)

    def _collect(self) -> None:
        """Forward each registered utterance and terminate the merged stream."""
        while True:
            stream_queue = self._streams.get()
            if stream_queue is None:
                break
            while True:
                item = stream_queue.get()
                if item is None:
                    break
                self.stream_queue.put(item)
        self.stream_queue.put(None)


_active_capture: contextvars.ContextVar[Optional[SpeechCapture]] = (
    contextvars.ContextVar("celune_speech_capture", default=None)
)


def active_speech_capture() -> Optional[SpeechCapture]:
    """Return the capture bound to the current Persona request context."""
    return _active_capture.get()


@contextmanager
def use_speech_capture(
    capture: Optional[SpeechCapture],
    *,
    finish: bool = False,
) -> Generator[None, None, None]:
    """Bind a request capture and optionally finish it when the scope exits."""
    token = _active_capture.set(capture)
    try:
        yield
    finally:
        _active_capture.reset(token)
        if finish and capture is not None:
            capture.finish()
