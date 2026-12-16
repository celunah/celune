# SPDX-License-Identifier: Apache-2.0
"""Tests for lifecycle requests delivered to UI surfaces."""

import signal
from unittest import mock
from typing import Optional, cast
from collections.abc import Iterator

import pytest

from celune.celune import Celune
from celune.constants import ExitCodes
from celune.ui.headless import CeluneHeadlessUI
from celune.process_control import LifecycleAction
from celune.ui.app import CeluneUI, LifecycleControlMessage
from tests.ui.fixtures import reset_ui_singletons


@pytest.fixture(autouse=True)
def reset_ui_state() -> Iterator[None]:
    """Release the UI singleton after each process-control test."""
    yield
    reset_ui_singletons()


@pytest.mark.parametrize(
    ("action", "expected_code"),
    (("shutdown", None), ("restart", ExitCodes.EXIT_PENDING_RESTART.value)),
)
def test_ui_coalesces_lifecycle_requests(
    action: LifecycleAction,
    expected_code: Optional[int],
) -> None:
    """Only the first shutdown or restart request may start a UI transition."""
    ui = CeluneUI()
    ui._run_shutdown_step = mock.Mock()
    ui._graceful_exit = mock.Mock()

    ui.on_lifecycle_control_message(LifecycleControlMessage(action))
    ui.on_lifecycle_control_message(LifecycleControlMessage(action))
    other_action: LifecycleAction = "restart" if action == "shutdown" else "shutdown"
    ui.on_lifecycle_control_message(LifecycleControlMessage(other_action))

    if action == "restart":
        assert ui.cur_state == "restarting"
        ui._graceful_exit.assert_called_once_with(return_code=expected_code)
    else:
        ui._graceful_exit.assert_called_once_with(return_code=None)
    assert ui._interaction_state.lifecycle_action == action


@pytest.mark.parametrize(
    ("signal_name", "signum", "action"),
    (
        ("SIGUSR1", 10, "shutdown"),
        ("SIGTERM", signal.SIGTERM, "shutdown"),
        ("SIGUSR2", 12, "restart"),
    ),
)
def test_ui_linux_signals_enqueue_lifecycle_messages(
    signal_name: str,
    signum: int,
    action: LifecycleAction,
) -> None:
    """Route Linux signal handling through the Textual message queue."""
    ui = CeluneUI()
    ui.post_message = mock.Mock()

    with mock.patch.object(signal, signal_name, signum, create=True):
        ui._signal_handler(signum, None)

    message = ui.post_message.call_args.args[0]
    assert isinstance(message, LifecycleControlMessage)
    assert message.action == action


@pytest.mark.parametrize(
    ("signal_name", "signum", "expected_code"),
    (
        ("SIGUSR1", 10, None),
        ("SIGTERM", signal.SIGTERM, None),
        ("SIGUSR2", 12, ExitCodes.EXIT_PENDING_RESTART.value),
    ),
)
def test_headless_signals_request_shutdown_or_launcher_restart(
    signal_name: str,
    signum: int,
    expected_code: Optional[int],
) -> None:
    """Close headless mode or return the launcher restart status as requested."""
    ui = CeluneHeadlessUI()
    celune = mock.Mock()
    ui.celune = cast(Celune, celune)

    with (
        mock.patch.object(signal, signal_name, signum, create=True),
        mock.patch("celune.ui.headless.supports_ansi", return_value=False),
    ):
        ui._signal_handler(signum, None)
        ui.close()

    assert ui._exit
    assert ui.return_code == expected_code
    celune.close.assert_called_once_with()
