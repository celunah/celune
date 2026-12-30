# SPDX-License-Identifier: Apache-2.0
"""Tests for associated-file forwarding and runtime routing."""

from __future__ import annotations

import os
import threading
from uuid import uuid4
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from pathlib import Path
from unittest import mock

import pytest

from celune.files.open import (
    AssociatedFileBroker,
    _decode_request,
    _encode_request,
    handle_associated_file,
)

if TYPE_CHECKING:
    from celune.celune import Celune


def _route_file(engine: SimpleNamespace, path: Path) -> None:
    """Pass a lightweight runtime mock through the engine API boundary."""
    handle_associated_file(cast("Celune", engine), path)


def test_file_request_round_trips_absolute_cesn_path(tmp_path: Path) -> None:
    """Keep the pipe payload versioned and restricted to a supported extension."""
    score = tmp_path / "late night.cesn"

    assert _decode_request(_encode_request(score)) == score.resolve()


def test_file_request_rejects_unsupported_extension(tmp_path: Path) -> None:
    """Reject non-associated files before they reach the instance handler."""
    path = tmp_path / "notes.txt"

    with pytest.raises(ValueError, match="unsupported Celune associated-file"):
        _encode_request(path)


def test_character_pack_request_switches_active_bundle(tmp_path: Path) -> None:
    """Route CEVOICE and CECHAR requests through the engine's existing reload API."""
    pack = tmp_path / "voice.cevoice"
    pack.touch()
    engine = SimpleNamespace(
        log=mock.Mock(),
        set_cevoice_and_wait=mock.Mock(return_value=True),
    )

    _route_file(engine, pack)

    engine.set_cevoice_and_wait.assert_called_once_with(pack)


def test_cesn_request_loads_right_slot_and_submits_score(tmp_path: Path) -> None:
    """Load SoulX-Singer in the right slot when no singing backend is active."""
    score_path = tmp_path / "phrase.cesn"
    score_path.write_text("score", encoding="utf-8")
    singing_backend = SimpleNamespace(singing=True)
    engine = SimpleNamespace(
        right_backend=None,
        log=mock.Mock(),
        set_backend_slot=mock.Mock(return_value=True),
        sing=mock.Mock(return_value=True),
    )

    def load_right_slot(slot: str, backend_name: str) -> bool:
        engine.right_backend = singing_backend
        return slot == "right" and backend_name == "soulxsinger"

    engine.set_backend_slot.side_effect = load_right_slot
    with mock.patch("celune.cesn.validate_singing_notation", return_value=None):
        _route_file(engine, score_path)

    engine.set_backend_slot.assert_called_once_with("right", "soulxsinger")
    engine.sing.assert_called_once_with("score")


def test_cesn_request_uses_existing_singing_backend(tmp_path: Path) -> None:
    """Preserve an already loaded singing backend rather than reloading it."""
    score_path = tmp_path / "phrase.cesn"
    score_path.write_text("score", encoding="utf-8")
    singing_backend = SimpleNamespace(singing=True)
    engine = SimpleNamespace(
        right_backend=singing_backend,
        log=mock.Mock(),
        set_backend_slot=mock.Mock(return_value=False),
        sing=mock.Mock(return_value=True),
    )

    with mock.patch("celune.cesn.validate_singing_notation", return_value=None):
        _route_file(engine, score_path)

    engine.set_backend_slot.assert_not_called()
    engine.sing.assert_called_once_with("score")


def test_cesn_request_reports_submission_failure(tmp_path: Path) -> None:
    """Report a rejected singing request with its file name."""
    score_path = tmp_path / "phrase.cesn"
    score_path.write_text("score", encoding="utf-8")
    engine = SimpleNamespace(
        right_backend=SimpleNamespace(singing=True),
        log=mock.Mock(),
        set_backend_slot=mock.Mock(return_value=False),
        sing=mock.Mock(return_value=False),
    )

    with mock.patch("celune.cesn.validate_singing_notation", return_value=None):
        _route_file(engine, score_path)

    engine.log.assert_called_once_with(
        "Could not submit phrase.cesn for singing.",
        "warning",
    )


def test_cesn_request_does_not_submit_invalid_notation(tmp_path: Path) -> None:
    """Report validation failures without submitting malformed score text."""
    score_path = tmp_path / "phrase.cesn"
    score_path.write_text("score", encoding="utf-8")
    engine = SimpleNamespace(
        right_backend=SimpleNamespace(singing=True),
        log=mock.Mock(),
        set_backend_slot=mock.Mock(return_value=False),
        sing=mock.Mock(return_value=True),
    )

    with mock.patch(
        "celune.cesn.validate_singing_notation",
        return_value="invalid score",
    ):
        _route_file(engine, score_path)

    engine.sing.assert_not_called()
    engine.log.assert_called_once_with("invalid score", "warning")


@pytest.mark.skipif(os.name != "nt", reason="Windows named pipes are required")
def test_windows_broker_forwards_file_to_single_owner(tmp_path: Path) -> None:
    """Ensure a second Windows launch reaches the current owner without spawning UI."""
    address = rf"\\.\pipe\Celune.Test.{uuid4().hex}"
    score = tmp_path / "test.cesn"
    score.touch()
    broker = AssociatedFileBroker.try_create(address, initial_path=score)
    assert broker is not None
    received = threading.Event()
    handled_paths: list[Path] = []

    def handle(path: Path) -> None:
        """Record the path dispatched from the pipe."""
        handled_paths.append(path)
        received.set()

    broker.set_handler(handle)
    try:
        assert AssociatedFileBroker.try_create(address) is None
        assert received.wait(timeout=3)
        assert handled_paths == [score.resolve()]

        pack = tmp_path / "switch.cevoice"
        pack.touch()
        received.clear()
        assert AssociatedFileBroker.forward(pack, address)
        assert received.wait(timeout=3)
        assert handled_paths == [score.resolve(), pack.resolve()]
    finally:
        broker.close()
