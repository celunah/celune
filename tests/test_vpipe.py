# SPDX-License-Identifier: Apache-2.0
"""Tests for CEDTS V-pipe slot roles and routing."""

import pytest

from celune.cedts.vpipe import VBackendPipe
from celune.typing.aliases import LogCallback, LogLevel

from .support import FakeBackend, FakeVCBackend


def _capture_log(messages: list[str]) -> LogCallback:
    """Collect warning messages using Celune's standard log callback shape."""

    def capture(
        msg: str,
        severity: str = "info",
        *,
        loglevel: LogLevel = "info",
    ) -> None:
        del loglevel
        if severity == "warning":
            messages.append(msg)

    return capture


class LegacyWorkerBackend(FakeBackend):
    """Fake a backend worker that negotiated CEDTS 1.5."""

    @property
    def cedts_version(self) -> tuple[int, int]:
        """Return the negotiated legacy worker protocol version."""
        return 1, 5


class LegacyWorkerVCBackend(FakeVCBackend):
    """Fake a voice-conversion worker that negotiated CEDTS 1.5."""

    @property
    def cedts_version(self) -> tuple[int, int]:
        """Return the negotiated legacy worker protocol version."""
        return 1, 5


class MutableWorkerBackend(FakeBackend):
    """Fake a worker whose negotiated version can change after reconnect."""

    cedts_version: tuple[int, int]

    def __init__(self, *, singing: bool = False) -> None:
        super().__init__(singing=singing)
        self.cedts_version = (2, 0)


def test_empty_left_with_singing_right_is_safe_but_cannot_speak() -> None:
    """Keep a right-only runtime available without claiming speech support."""
    pipe = VBackendPipe()
    singer = FakeBackend(singing=True)
    pipe.assign("right", "singing", singer)

    assert pipe.safe
    assert not pipe.speech_available
    assert pipe.singing_available
    assert pipe.resolve("say") is None
    assert pipe.resolve_speech_backend("say") is None
    assert pipe.resolve_speech_backend("sing") is singer
    singing = pipe.resolve("sing")
    assert singing is not None
    assert singing.backend is singer


def test_middle_slot_accepts_and_routes_tts_vc_and_singing_backends() -> None:
    """Route any supported backend role through the ephemeral middle slot."""
    pipe = VBackendPipe()

    tts = FakeBackend()
    pipe.assign("middle", "tts", tts, operations=("say",))
    assert pipe.safe
    assert pipe.speech_available
    assert pipe.resolve_speech_backend("say") is tts
    speech = pipe.resolve("say")
    assert speech is not None
    assert speech.backend is tts

    vc = FakeVCBackend(log=lambda _message, _severity="info": None)
    pipe.assign("middle", "vc", vc, operations=("convert",))
    conversion = pipe.resolve("convert")
    assert conversion is not None
    assert conversion.backend is vc

    singer = FakeBackend(singing=True)
    pipe.assign("middle", "singing", singer, operations=("sing",))
    assert pipe.singing_available
    assert pipe.resolve_speech_backend("sing") is singer
    singing = pipe.resolve("sing")
    assert singing is not None
    assert singing.backend is singer

    pipe.clear("middle")
    assert pipe.middle is None
    assert not pipe.safe


def test_middle_slot_defaults_to_bookkeeping_only() -> None:
    """Do not route a middle backend unless its operation is explicitly enabled."""
    pipe = VBackendPipe()
    backend = FakeBackend()
    pipe.assign("middle", "tts", backend)

    with pytest.raises(ValueError, match="does not match its backend role"):
        pipe.assign("middle", "tts", backend, operations=("sing",))

    assert pipe.middle is not None
    assert not pipe.speech_available
    assert not pipe.safe
    assert pipe.resolve("say") is None


def test_middle_singing_fallback_requires_cedts_2_worker() -> None:
    """Do not route a middle singer through an unsupported worker version."""
    pipe = VBackendPipe()
    singer = LegacyWorkerBackend(singing=True)
    pipe.assign("middle", "singing", singer, operations=("sing",))

    assert not pipe.singing_available
    assert not pipe.safe
    assert pipe.resolve("sing") is None


def test_middle_slot_is_a_fallback_to_persistent_operation_slots() -> None:
    """Prefer persistent roles when both they and the middle slot can serve."""
    pipe = VBackendPipe()
    middle_tts = FakeBackend()
    left_tts = FakeBackend()
    pipe.assign("middle", "tts", middle_tts, operations=("say",))
    pipe.assign("left", "tts", left_tts)

    speech = pipe.resolve("say")

    assert speech is not None
    assert speech.backend is left_tts


def test_legacy_worker_is_left_only_and_core_routing_is_version_independent() -> None:
    """Use legacy workers on the left while core operations select their slots."""
    pipe = VBackendPipe()
    legacy_left = LegacyWorkerBackend()
    current_right = FakeBackend(singing=True)
    pipe.assign("left", "tts", legacy_left)
    pipe.assign("right", "singing", current_right)

    speech = pipe.resolve("say")
    singing = pipe.resolve("sing")
    assert speech is not None
    assert speech.backend is legacy_left
    assert singing is not None
    assert singing.backend is current_right

    with pytest.raises(ValueError, match="requires a CEDTS 2.0 worker"):
        pipe.assign("right", "singing", LegacyWorkerBackend(singing=True))

    legacy_vc_pipe = VBackendPipe()
    legacy_vc = LegacyWorkerVCBackend(log=lambda _message, _severity="info": None)
    legacy_vc_pipe.assign("left", "vc", legacy_vc)
    conversion = legacy_vc_pipe.resolve("convert")
    assert conversion is not None
    assert conversion.backend is legacy_vc


def test_right_slot_is_disabled_if_its_worker_reconnects_as_legacy() -> None:
    """Never route singing through a right worker after a legacy reconnect."""
    pipe = VBackendPipe()
    singer = MutableWorkerBackend(singing=True)
    pipe.assign("right", "singing", singer)
    assert pipe.resolve("sing") is not None

    singer.cedts_version = (1, 5)

    assert not pipe.right_enabled
    assert not pipe.singing_available
    assert not pipe.safe
    assert pipe.resolve("sing") is None


def test_voice_conversion_left_slot_masks_right_until_cleared() -> None:
    """Retain the singer assignment while VC prevents its use in the right slot."""
    pipe = VBackendPipe()
    vc = FakeVCBackend(log=lambda _message, _severity="info": None)
    singer = FakeBackend(singing=True)
    pipe.assign("right", "singing", singer)
    pipe.assign("left", "vc", vc)

    assert pipe.safe
    assert not pipe.right_enabled
    assert not pipe.singing_available
    assert pipe.resolve("sing") is None
    conversion = pipe.resolve("convert")
    assert conversion is not None
    assert conversion.backend is vc

    pipe.clear("left")

    assert pipe.singing_available
    singing = pipe.resolve("sing")
    assert singing is not None
    assert singing.backend is singer


def test_vpipe_rejects_singing_in_left_and_non_singing_in_right() -> None:
    """Enforce the slot role contract at assignment time."""
    pipe = VBackendPipe()

    with pytest.raises(ValueError, match="left slot"):
        pipe.assign("left", "singing", FakeBackend(singing=True))
    with pytest.raises(ValueError, match="left slot"):
        pipe.assign("left", "tts", FakeBackend(singing=True))
    with pytest.raises(ValueError, match="right slot"):
        pipe.assign("right", "tts", FakeBackend())
    with pytest.raises(ValueError, match="right slot"):
        pipe.assign("right", "singing", FakeBackend())


class FakeEphemeralWorker:
    """Track release behavior for one temporary middle-slot worker."""

    def __init__(self, *, close_fails: bool = False) -> None:
        self.worker_running = True
        self.close_fails = close_fails
        self.close_count = 0
        self.abort_count = 0

    def close(self) -> None:
        """Record graceful shutdown or raise its configured failure."""
        self.close_count += 1
        if self.close_fails:
            raise RuntimeError("close failed")
        self.worker_running = False

    def abort(self) -> None:
        """Record forced worker termination."""
        self.abort_count += 1
        self.worker_running = False


def test_middle_batch_runs_queued_generations_without_routing_them() -> None:
    """Drain the temporary job list and leave active speech slots untouched."""
    pipe = VBackendPipe()
    worker = FakeEphemeralWorker()
    events: list[str] = []
    warnings: list[str] = []

    def prepare(backend: FakeEphemeralWorker) -> None:
        assert backend is worker
        assert pipe.middle_batch.backend is worker
        assert pipe.middle_batch.pending_generations == 2
        events.append("prepare")

    def first(backend: FakeEphemeralWorker) -> None:
        assert backend is worker
        assert pipe.middle_batch.pending_generations == 1
        events.append("first")

    def second(backend: FakeEphemeralWorker) -> None:
        assert backend is worker
        assert pipe.middle_batch.pending_generations == 0
        events.append("second")

    def cleanup(backend: FakeEphemeralWorker) -> None:
        assert backend is worker
        events.append("cleanup")

    pipe.middle_batch.run_batch(
        lambda: worker,
        prepare,
        (first, second),
        cleanup,
        _capture_log(warnings),
    )

    assert events == ["prepare", "first", "second", "cleanup"]
    assert pipe.middle_batch.backend is None
    assert pipe.middle_batch.pending_generations == 0
    assert worker.close_count == 1
    assert worker.abort_count == 0
    assert not pipe.safe
    assert pipe.resolve("say") is None
    assert not warnings


def test_middle_batch_preserves_assigned_left_and_right_backends() -> None:
    """Keep the persistent speech and singing routes untouched by a batch."""
    pipe = VBackendPipe()
    left_backend = FakeBackend()
    right_backend = FakeBackend(singing=True)
    pipe.assign("left", "tts", left_backend)
    pipe.assign("right", "singing", right_backend)
    worker = FakeEphemeralWorker()

    def generate(_backend: FakeEphemeralWorker) -> None:
        assert pipe.resolve("say") is pipe.left
        assert pipe.resolve("sing") is pipe.right
        assert pipe.resolve("convert") is None

    pipe.middle_batch.run_batch(
        lambda: worker,
        lambda _backend: None,
        (generate,),
        lambda _backend: None,
        _capture_log([]),
    )

    assert pipe.safe
    assert pipe.left is not None
    assert pipe.left.backend is left_backend
    assert pipe.right is not None
    assert pipe.right.backend is right_backend
    assert pipe.resolve("say") is pipe.left
    assert pipe.resolve("sing") is pipe.right
    assert worker.close_count == 1
    assert pipe.middle_batch.backend is None


@pytest.mark.parametrize("failure_stage", ("prepare", "generation"))
def test_middle_batch_releases_worker_after_setup_or_generation_failure(
    failure_stage: str,
) -> None:
    """Clear the batch slot and close its backend on every failed batch."""
    pipe = VBackendPipe()
    worker = FakeEphemeralWorker()
    cleanup_count: int = 0

    def prepare(_backend: FakeEphemeralWorker) -> None:
        if failure_stage == "prepare":
            raise RuntimeError("prepare failed")

    def generate(_backend: FakeEphemeralWorker) -> None:
        if failure_stage == "generation":
            raise RuntimeError("generation failed")

    def cleanup(_backend: FakeEphemeralWorker) -> None:
        nonlocal cleanup_count
        cleanup_count += 1

    with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
        pipe.middle_batch.run_batch(
            lambda: worker,
            prepare,
            (generate,),
            cleanup,
            _capture_log([]),
        )

    assert cleanup_count == 1
    assert worker.close_count == 1
    assert worker.abort_count == 0
    assert pipe.middle_batch.backend is None
    assert pipe.middle_batch.pending_generations == 0


def test_middle_batch_preserves_generation_error_if_model_cleanup_fails() -> None:
    """Attempt worker shutdown even when model cleanup itself reports failure."""
    pipe = VBackendPipe()
    worker = FakeEphemeralWorker()
    warnings: list[str] = []

    def generate(_backend: FakeEphemeralWorker) -> None:
        raise ValueError("generation failed")

    def cleanup(_backend: FakeEphemeralWorker) -> None:
        raise RuntimeError("model unload failed")

    with pytest.raises(ValueError, match="generation failed"):
        pipe.middle_batch.run_batch(
            lambda: worker,
            lambda _backend: None,
            (generate,),
            cleanup,
            _capture_log(warnings),
        )

    assert worker.close_count == 1
    assert worker.abort_count == 0
    assert pipe.middle_batch.backend is None
    assert pipe.middle_batch.pending_generations == 0
    assert warnings == ["V-pipe middle cleanup failed: model unload failed"]


def test_middle_batch_aborts_a_worker_already_stopped_by_cancellation() -> None:
    """Release a worker that stopped before its generation callback returned."""
    pipe = VBackendPipe()
    worker = FakeEphemeralWorker()

    def cancel(_backend: FakeEphemeralWorker) -> None:
        worker.worker_running = False

    pipe.middle_batch.run_batch(
        lambda: worker,
        lambda _backend: None,
        (cancel,),
        lambda _backend: None,
        _capture_log([]),
    )

    assert worker.close_count == 0
    assert worker.abort_count == 1
    assert pipe.middle_batch.backend is None
    assert pipe.middle_batch.pending_generations == 0


def test_middle_batch_aborts_when_graceful_release_fails() -> None:
    """Escalate a failed close and preserve cleanup diagnostics."""
    pipe = VBackendPipe()
    worker = FakeEphemeralWorker(close_fails=True)
    warnings: list[str] = []

    pipe.middle_batch.run_batch(
        lambda: worker,
        lambda _backend: None,
        (lambda _backend: None,),
        lambda _backend: None,
        _capture_log(warnings),
    )

    assert worker.close_count == 1
    assert worker.abort_count == 1
    assert pipe.middle_batch.backend is None
    assert pipe.middle_batch.pending_generations == 0
    assert warnings == ["V-pipe middle worker cleanup failed: close failed"]
