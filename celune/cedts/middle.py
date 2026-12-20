# SPDX-License-Identifier: Apache-2.0
"""Transient V-pipe slot for queued, short-lived backend generations."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Sequence
from functools import partial
from typing import Optional, Protocol, TypeVar

from ..typing.aliases import LogCallback

__all__ = ["MiddleSlot"]


class _EphemeralBackend(Protocol):
    """The worker lifecycle required by the transient middle slot."""

    worker_running: bool

    def close(self) -> None:
        """Gracefully close the worker process."""

    def abort(self) -> None:
        """Forcefully terminate the worker process."""


_BackendT = TypeVar("_BackendT", bound=_EphemeralBackend)


class MiddleSlot:
    """Run one queued batch on an ephemeral worker without routing speech."""

    def __init__(self) -> None:
        """Create an idle slot with no backend or pending generations."""
        self._batch_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._backend: Optional[_EphemeralBackend] = None
        self._generations: deque[Callable[[], None]] = deque()

    @property
    def backend(self) -> Optional[_EphemeralBackend]:
        """Return the ephemeral backend while its batch owns the slot."""
        with self._state_lock:
            return self._backend

    @property
    def pending_generations(self) -> int:
        """Return the number of queued jobs that have not started."""
        with self._state_lock:
            return len(self._generations)

    def run_batch(
        self,
        backend_factory: Callable[[], _BackendT],
        prepare: Callable[[_BackendT], None],
        generations: Sequence[Callable[[_BackendT], None]],
        cleanup: Callable[[_BackendT], None],
        log: LogCallback,
    ) -> None:
        """Run one prepared backend across a finite list of generation jobs.

        Args:
            backend_factory: Create the worker after this slot becomes available.
            prepare: Perform worker preflight and model setup once per batch.
            generations: Ordered jobs that share the prepared worker and model.
            cleanup: Release model state before the worker process is closed.
            log: Report cleanup failures without replacing a generation error.

        Raises:
            ValueError: The batch contains no generation jobs.

            Any exception raised by worker creation, preparation, or a
            generation job propagates after cleanup.

        Side effects:
            Serializes batches on this slot, publishes its active backend and
            pending job count, invokes cleanup, and closes or aborts the worker
            on every exit.
        """
        if not generations:
            raise ValueError("middle slot requires at least one generation")

        with self._batch_lock:
            backend = backend_factory()
            with self._state_lock:
                self._backend = backend
            try:
                with self._state_lock:
                    self._generations = deque(
                        partial(generation, backend) for generation in generations
                    )
                prepare(backend)
                self._run_pending_generations()
            finally:
                try:
                    try:
                        cleanup(backend)
                    except Exception as error:
                        log(f"V-pipe middle cleanup failed: {error}", "warning")
                finally:
                    try:
                        self._release_backend(backend, log)
                    finally:
                        with self._state_lock:
                            self._generations.clear()
                            if self._backend is backend:
                                self._backend = None

    def _run_pending_generations(self) -> None:
        """Run the queued jobs in order until the batch is drained."""
        while True:
            with self._state_lock:
                if not self._generations:
                    return
                generation = self._generations.popleft()
            generation()

    @staticmethod
    def _release_backend(backend: _EphemeralBackend, log: LogCallback) -> None:
        """Close the worker, escalating and logging if graceful shutdown fails."""
        try:
            if backend.worker_running:
                backend.close()
            else:
                backend.abort()
        except Exception as error:
            try:
                backend.abort()
            except Exception as abort_error:
                log(f"V-pipe middle worker abort failed: {abort_error}", "warning")
            log(f"V-pipe middle worker cleanup failed: {error}", "warning")
