# SPDX-License-Identifier: Apache-2.0
"""Submission-ordered speech generation and playback coordination."""

from __future__ import annotations

import time
import threading
import contextvars
from typing import TYPE_CHECKING, Optional
from contextlib import contextmanager
from collections import OrderedDict, abc, deque
from dataclasses import field, replace, dataclass

from ..events.bus import runtime_event_bus
from ..typing.common import JSON
from ..dataclasses.pipeline import SpeechRequest

if TYPE_CHECKING:
    from ..celune import Celune


_current_speech_sequence: contextvars.ContextVar[Optional[tuple[int, int]]] = (
    contextvars.ContextVar("celune_speech_sequence", default=None)
)


@dataclass
class _SequenceEntry:
    """Mutable state for one submitted speech request."""

    host_playback: bool
    request: SpeechRequest
    generation_done: bool = False
    source_ids: set[int] = field(default_factory=set)
    done_source_ids: set[int] = field(default_factory=set)
    staged_source_ids: set[int] = field(default_factory=set)
    pause_elapsed: bool = False
    pause_waiting: bool = False
    staged: deque[abc.Callable[[], bool]] = field(default_factory=deque)
    flushing: bool = False
    completion_published: bool = False
    cancelled: bool = False


class SpeechPipelineSequencer:
    """Track in-flight speech and admit host audio in submission order."""

    def __init__(self) -> None:
        """Create an empty utterance queue and shared pipeline lease state."""
        self._lock = threading.RLock()
        self._idle = threading.Condition(self._lock)
        self._entries: OrderedDict[int, _SequenceEntry] = OrderedDict()
        self._source_sequences: dict[int, int] = {}
        self._next_sequence_id = 0
        self._pipeline_owned = False

    def register_request(self, request: SpeechRequest) -> SpeechRequest:
        """Assign and register one utterance sequence before queue insertion."""
        if request.cancel_event is None:
            request = replace(request, cancel_event=threading.Event())
        with self._lock:
            sequence_id = request.sequence_id
            if sequence_id is None:
                self._next_sequence_id += 1
                sequence_id = self._next_sequence_id
                request = replace(request, sequence_id=sequence_id)
            else:
                self._next_sequence_id = max(self._next_sequence_id, sequence_id)
            if sequence_id not in self._entries:
                self._entries[sequence_id] = _SequenceEntry(
                    request.play_audio and request.audio_capture_queue is None,
                    request,
                )
            return request

    @property
    def pipeline_owned(self) -> bool:
        """Return whether the shared speech session holds the pipeline lease."""
        with self._lock:
            return self._pipeline_owned

    def claim_pipeline(self) -> None:
        """Record that the current speech session acquired the shared pipeline."""
        with self._lock:
            self._pipeline_owned = True

    def pipeline_released(self) -> None:
        """Clear the shared lease state after its owner releases the pipeline."""
        with self._lock:
            self._pipeline_owned = False

    @property
    def has_pending(self) -> bool:
        """Return whether requests or their host playback remain outstanding."""
        with self._lock:
            return bool(self._entries)

    def wait_until_empty(self, timeout: Optional[float] = None) -> bool:
        """Wait until all submitted speech requests and playback have drained."""
        with self._idle:
            return self._idle.wait_for(lambda: not self._entries, timeout)

    @property
    def active_sequence(self) -> Optional[int]:
        """Return the oldest pending request that can produce host playback."""
        with self._lock:
            return self._active_sequence_locked()

    def cancel_sequence(self, engine: Celune, sequence_id: int) -> bool:
        """Cancel one speech request and its host sources without stopping other audio."""
        with engine.queue_lock, self._lock:
            entry = self._entries.get(sequence_id)
            if entry is None:
                return False
            cancel_event = entry.request.cancel_event
            if cancel_event is None:
                cancel_event = threading.Event()
                entry.request = replace(entry.request, cancel_event=cancel_event)
            already_cancelled = entry.cancelled or cancel_event.is_set()
            cancel_event.set()
            entry.cancelled = True
            source_ids = tuple(entry.source_ids)

        if not already_cancelled:
            active_request = None
            with engine.say_lock:
                requests = getattr(engine, "active_speech_requests", {})
                if isinstance(requests, dict):
                    active_request = requests.get(sequence_id)
            if active_request is not None:
                backend = (
                    engine.backend
                    if active_request.backend_slot == "left"
                    else engine.right_backend
                )
                cancel_active_request = getattr(
                    backend,
                    "cancel_active_request",
                    None,
                )
                if callable(cancel_active_request):
                    try:
                        if active_request.request_id is None:
                            cancel_active_request(wait_for_ack=False)
                        else:
                            cancel_active_request(
                                active_request.request_id,
                                wait_for_ack=False,
                            )
                    except Exception as error:
                        engine.log(
                            f"Speech sequence cancellation was incomplete: {error}",
                            "warning",
                        )

        from .buffering import queue_playback_done

        for source_id in source_ids:
            queue_playback_done(engine, source_id)
        return not already_cancelled

    def is_source_cancelled(self, source_id: int) -> bool:
        """Return whether the speech request owning one source was canceled."""
        with self._lock:
            sequence_id = self._source_sequences.get(source_id)
            entry = self._entries.get(sequence_id) if sequence_id is not None else None
            event = entry.request.cancel_event if entry is not None else None
            return bool(
                entry is not None and (entry.cancelled or (event and event.is_set()))
            )

    def is_managed(self, sequence_id: int) -> bool:
        """Return whether the sequence is tracked by this coordinator."""
        with self._lock:
            return sequence_id in self._entries

    def register_source(self, sequence_id: Optional[int], source_id: int) -> None:
        """Associate one host playback source with its submitted utterance."""
        if sequence_id is None:
            return
        with self._lock:
            entry = self._entries.get(sequence_id)
            if entry is None:
                return
            entry.source_ids.add(source_id)
            self._source_sequences[source_id] = sequence_id

    def route_chunk(
        self,
        source_id: int,
        enqueue: abc.Callable[[], bool],
    ) -> Optional[bool]:
        """Stage a future utterance chunk until it owns the playback turn."""
        with self._lock:
            sequence_id = self._source_sequences.get(source_id)
            if sequence_id is None:
                return None
            entry = self._entries.get(sequence_id)
            if entry is None:
                return None
            if (
                entry.request.cancel_event is not None
                and entry.request.cancel_event.is_set()
            ):
                return False
            if sequence_id != self._active_sequence_locked() or entry.flushing:
                entry.staged_source_ids.add(source_id)
                entry.staged.append(
                    lambda: (
                        True
                        if entry.request.cancel_event is not None
                        and entry.request.cancel_event.is_set()
                        else enqueue()
                    )
                )
                return True
        return None

    def route_action(
        self,
        source_id: int,
        action: abc.Callable[[], object],
    ) -> Optional[bool]:
        """Delay a host-visible caption or status side effect until its turn."""
        with self._lock:
            sequence_id = self._source_sequences.get(source_id)
            if sequence_id is None:
                return None
            entry = self._entries.get(sequence_id)
            if entry is None:
                return None
            if sequence_id != self._active_sequence_locked() or entry.flushing:

                def run_action() -> bool:
                    if (
                        entry.request.cancel_event is None
                        or not entry.request.cancel_event.is_set()
                    ):
                        action()
                    return True

                entry.staged.append(run_action)
                return True
            if (
                entry.request.cancel_event is None
                or not entry.request.cancel_event.is_set()
            ):
                action()
            return True
        return None

    def route_done(
        self,
        source_id: int,
        enqueue: abc.Callable[[], bool],
    ) -> Optional[bool]:
        """Stage a source completion marker behind its audio and playback turn."""
        with self._lock:
            sequence_id = self._source_sequences.get(source_id)
            if sequence_id is None:
                return None
            entry = self._entries.get(sequence_id)
            if entry is None:
                return None
            if source_id in entry.done_source_ids:
                return True
            entry.done_source_ids.add(source_id)
            if sequence_id != self._active_sequence_locked() or entry.flushing:
                entry.staged.append(enqueue)
                return True
        return None

    def generation_finished(self, engine: Celune, sequence_id: int) -> None:
        """Mark synthesis complete and release sources that lack a terminal marker."""
        missing_done: list[int] = []
        should_release = False
        next_sequence: Optional[int] = None
        with engine.queue_lock, self._lock:
            entry = self._entries.get(sequence_id)
            if entry is None:
                return
            entry.generation_done = True
            source_meta = getattr(engine, "playback_source_meta", {})
            abandoned_sources: list[int] = []
            for source_id in entry.source_ids:
                metadata = source_meta.get(source_id, {})
                if metadata.get("async_caption_audio"):
                    continue
                if (
                    float(metadata.get("total_frames", 0.0)) <= 0.0
                    and source_id not in entry.staged_source_ids
                ):
                    abandoned_sources.append(source_id)
                elif source_id not in entry.done_source_ids:
                    missing_done.append(source_id)
            for source_id in abandoned_sources:
                entry.source_ids.discard(source_id)
                self._source_sequences.pop(source_id, None)
                source_meta.pop(source_id, None)
            if abandoned_sources:
                from .captions import playback_caption_states, playback_source_statuses

                for source_id in abandoned_sources:
                    playback_caption_states(engine).pop(source_id, None)
                    playback_source_statuses(engine).pop(source_id, None)
            if not entry.source_ids:
                next_sequence, should_release = self._retire_ready_locked(engine)
        if missing_done:
            from .buffering import queue_playback_done

            for source_id in missing_done:
                queue_playback_done(engine, source_id)
        if next_sequence is not None:
            self._flush_active(next_sequence)
        if should_release:
            from .buffering import release_pipeline

            release_pipeline(engine)
            if not engine.loaded and engine.cur_state == "error":
                engine.locked = True

    def source_finished(self, engine: Celune, source_id: int) -> None:
        """Release an utterance only after its mixer source and writer audio drain."""
        next_sequence: Optional[int] = None
        should_release = False
        with engine.queue_lock, self._lock:
            sequence_id = self._source_sequences.pop(source_id, None)
            if sequence_id is None:
                return
            entry = self._entries.get(sequence_id)
            if entry is None:
                return
            entry.source_ids.discard(source_id)
            if entry.generation_done and not entry.source_ids:
                next_sequence, should_release = self._retire_ready_locked(engine)
        if next_sequence is not None:
            self._flush_active(next_sequence)
        if should_release:
            from .buffering import release_pipeline

            release_pipeline(engine)

    def invalidate(self, engine: Optional[Celune] = None) -> None:
        """Discard staged requests, optionally publishing cancellation completion."""
        with self._lock:
            if engine is not None:
                for entry in self._entries.values():
                    self._publish_request_completion(entry, cancelled=True)
            self._entries.clear()
            self._source_sequences.clear()
            self._idle.notify_all()

    def should_defer_pipeline_release(self, engine: Celune) -> bool:
        """Return whether release is being requested inside managed synthesis."""
        current = _current_speech_sequence.get()
        if current is None or current[0] != id(engine):
            return False
        return self.is_managed(current[1])

    @staticmethod
    def _publish_request_completion(
        entry: _SequenceEntry,
        *,
        cancelled: bool = False,
    ) -> None:
        """Publish one source-local terminal event for an utterance request."""
        if entry.completion_published:
            return
        entry.completion_published = True
        request = entry.request
        event_data: JSON = {
            "operation": "sing" if request.backend_slot == "right" else "say",
            "cancelled": cancelled,
        }
        if request.request_id is not None:
            event_data["request_id"] = request.request_id
        if request.sequence_id is not None:
            event_data["sequence_id"] = request.sequence_id
        runtime_event_bus.publish(
            "speech_request_done",
            event_data,
            source="pipeline",
        )

    def _active_sequence_locked(self) -> Optional[int]:
        for sequence_id, entry in self._entries.items():
            if entry.host_playback:
                return sequence_id
        return None

    def _retire_ready_locked(self, engine: Celune) -> tuple[Optional[int], bool]:
        retired = False
        for sequence_id, entry in tuple(self._entries.items()):
            if not entry.host_playback:
                if entry.generation_done and not entry.source_ids:
                    self._publish_request_completion(
                        entry,
                        cancelled=entry.cancelled,
                    )
                    self._entries.pop(sequence_id)
                    entry.staged.clear()
                    retired = True
                continue
            if not entry.generation_done or entry.source_ids:
                break
            self._publish_request_completion(
                entry,
                cancelled=entry.cancelled,
            )
            if entry.request.pause > 0.0 and not entry.pause_elapsed:
                cancel_event = entry.request.cancel_event
                if cancel_event is not None and cancel_event.is_set():
                    entry.pause_elapsed = True
                elif not entry.pause_waiting:
                    entry.pause_waiting = True
                    threading.Thread(
                        target=self._wait_for_pause,
                        args=(engine, sequence_id, entry.request.pause, cancel_event),
                        daemon=True,
                        name=f"celune-speech-pause-{sequence_id}",
                    ).start()
                    return None, False
                else:
                    return None, False
            self._entries.pop(sequence_id)
            entry.staged.clear()
            retired = True
        if not retired:
            return None, False
        self._idle.notify_all()
        next_sequence = self._active_sequence_locked()
        should_release = not self._entries and self._pipeline_owned
        return next_sequence, should_release

    def _wait_for_pause(
        self,
        engine: Celune,
        sequence_id: int,
        pause: float,
        cancel_event: Optional[threading.Event],
    ) -> None:
        """Delay the next host utterance after source-local playback completion."""
        if cancel_event is None:
            time.sleep(pause)
        else:
            cancel_event.wait(pause)
        next_sequence: Optional[int] = None
        should_release = False
        with engine.queue_lock, self._lock:
            entry = self._entries.get(sequence_id)
            if entry is None:
                return
            entry.pause_elapsed = True
            entry.pause_waiting = False
            next_sequence, should_release = self._retire_ready_locked(engine)
        if next_sequence is not None:
            self._flush_active(next_sequence)
        if should_release:
            from .buffering import release_pipeline

            release_pipeline(engine)
            if not engine.loaded and engine.cur_state == "error":
                engine.locked = True

    def _flush_active(self, sequence_id: int) -> None:
        """Flush a promoted request's staged chunks in their original order."""
        with self._lock:
            entry = self._entries.get(sequence_id)
            if entry is None or entry.flushing:
                return
            entry.flushing = True

        while True:
            with self._lock:
                entry = self._entries.get(sequence_id)
                if entry is None:
                    return
                if not entry.staged:
                    entry.flushing = False
                    return
                queued = tuple(entry.staged)
                entry.staged.clear()
            for enqueue in queued:
                enqueue()


@contextmanager
def speech_request_context(
    engine: Celune,
    sequence_id: Optional[int],
) -> abc.Generator[None, None, None]:
    """Mark synchronous request work so its pipeline release stays request-scoped."""
    if sequence_id is None:
        yield
        return
    token = _current_speech_sequence.set((id(engine), sequence_id))
    try:
        yield
    finally:
        _current_speech_sequence.reset(token)


def get_speech_sequencer(engine: Celune) -> SpeechPipelineSequencer:
    """Return the engine-owned speech sequencer initialized with pipeline state."""
    return engine.speech_sequencer
