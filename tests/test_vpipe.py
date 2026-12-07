# SPDX-License-Identifier: Apache-2.0
"""Tests for CEDTS V-pipe slot roles and routing."""

import pytest

from celune.cedts.vpipe import VBackendPipe

from .support import FakeBackend, FakeVCBackend


def test_empty_left_with_singing_right_is_safe_but_cannot_speak() -> None:
    """Keep a right-only runtime available without claiming speech support."""
    pipe = VBackendPipe()
    singer = FakeBackend(singing=True)
    pipe.assign("right", "singing", singer)

    assert pipe.safe
    assert not pipe.speech_available
    assert pipe.singing_available
    assert pipe.resolve("say", (2, 0)) is None
    singing = pipe.resolve("sing", (2, 0))
    assert singing is not None
    assert singing.backend is singer


def test_legacy_client_only_routes_through_left_slot() -> None:
    """Never expose the singing slot to a CEDTS 1.x client."""
    pipe = VBackendPipe()
    left = FakeBackend()
    right = FakeBackend(singing=True)
    pipe.assign("left", "tts", left)
    pipe.assign("right", "singing", right)

    legacy_speech = pipe.resolve("say", (1, 5))
    legacy_singing = pipe.resolve("sing", (1, 5))
    current_singing = pipe.resolve("sing", (2, 0))
    assert legacy_speech is not None
    assert legacy_speech.backend is left
    assert legacy_singing is not None
    assert legacy_singing.backend is left
    assert current_singing is not None
    assert current_singing.backend is right


def test_voice_conversion_left_slot_masks_right_until_cleared() -> None:
    """Retain the singer assignment while VC occupies the left slot."""
    pipe = VBackendPipe()
    vc = FakeVCBackend(log=lambda _message, _severity="info": None)
    singer = FakeBackend(singing=True)
    pipe.assign("right", "singing", singer)
    pipe.assign("left", "vc", vc)

    assert pipe.safe
    assert not pipe.right_enabled
    assert not pipe.singing_available
    assert pipe.resolve("sing", (2, 0)) is None
    conversion = pipe.resolve("convert", (2, 0))
    assert conversion is not None
    assert conversion.backend is vc

    pipe.clear("left")

    assert pipe.singing_available
    singing = pipe.resolve("sing", (2, 0))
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
