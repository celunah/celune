# SPDX-License-Identifier: Apache-2.0
"""Tests for CEDTS V-pipe slot roles and routing."""

import pytest

from celune.cedts.vpipe import VBackendPipe

from .support import FakeBackend, FakeVCBackend


class LegacyWorkerBackend(FakeBackend):
    """Fake a backend worker that negotiated CEDTS 1.5."""

    @property
    def cedts_version(self) -> tuple[int, int]:
        """Return the negotiated legacy worker protocol version."""
        return (1, 5)


class LegacyWorkerVCBackend(FakeVCBackend):
    """Fake a voice-conversion worker that negotiated CEDTS 1.5."""

    @property
    def cedts_version(self) -> tuple[int, int]:
        """Return the negotiated legacy worker protocol version."""
        return (1, 5)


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
