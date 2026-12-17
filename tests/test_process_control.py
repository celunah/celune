# SPDX-License-Identifier: Apache-2.0
"""Tests for local Celune process-control requests."""

import os
import sys
import queue
import signal
import subprocess
from pathlib import Path
from unittest import mock

import pytest

import main as app_main
from tests.platform import WINDOWS_ONLY
from celune.process.control import (
    LifecycleAction,
    WindowsControlEventListener,
    send_process_control,
)

entrypoint = app_main.load_entrypoint_module()


@pytest.mark.parametrize(
    ("command", "action"),
    (("shutdown", "shutdown"), ("restart", "restart")),
)
def test_cli_sends_a_process_control_request(command: str, action: str) -> None:
    """Expose shutdown and restart through the existing CLI dispatcher."""
    with (
        mock.patch("celune.process.control.send_process_control") as send_request,
        pytest.raises(SystemExit) as exit_info,
    ):
        entrypoint.main(["celune", command, "1234"])

    assert exit_info.value.code == entrypoint.EXIT_CODES.EXIT_SUCCESS.value
    send_request.assert_called_once_with(1234, action)


@pytest.mark.parametrize("command", ("shutdown", "restart"))
def test_cli_rejects_invalid_process_control_arguments(
    command: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Require one positive process ID for each control command."""
    with pytest.raises(SystemExit) as exit_info:
        entrypoint.main(["celune", command, "0"])

    assert exit_info.value.code == entrypoint.EXIT_CODES.EXIT_UNKNOWN_ARGS.value
    assert "<shutdown|restart> <pid>" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("action", "signal_name", "expected_signal"),
    (
        ("shutdown", "SIGUSR1", 10),
        ("restart", "SIGUSR2", 12),
    ),
)
def test_linux_cli_control_uses_user_signals(
    action: LifecycleAction,
    signal_name: str,
    expected_signal: int,
) -> None:
    """Map CLI lifecycle commands to the Linux user signals."""
    with (
        mock.patch("celune.process.control.sys.platform", "linux"),
        mock.patch.object(signal, signal_name, expected_signal, create=True),
        mock.patch("celune.process.control.os.kill") as kill,
    ):
        send_process_control(1234, action)

    kill.assert_called_once_with(1234, expected_signal)


@pytest.mark.parametrize("action", ("shutdown", "restart"))
@WINDOWS_ONLY
def test_windows_named_event_requests_are_received_and_closed(
    action: LifecycleAction,
) -> None:
    """Signal the real per-process event and ensure listener cleanup completes."""
    requests: queue.Queue[str] = queue.Queue()
    listener = WindowsControlEventListener(requests.put)
    listener.start()
    thread = listener._thread

    try:
        send_process_control(os.getpid(), action)
        assert requests.get(timeout=3) == action
    finally:
        listener.stop()

    assert thread is not None
    assert not thread.is_alive()
    assert not listener._handles


@WINDOWS_ONLY
def test_windows_cli_controls_a_separate_process(tmp_path: Path) -> None:
    """Verify a same-user CLI process can signal a Celune instance event."""
    result_path = tmp_path / "request.txt"
    worker = """
import os
import sys
import threading
from pathlib import Path
from celune.process.control import WindowsControlEventListener

result_path = Path(sys.argv[1])
received = threading.Event()

def record_request(action):
    result_path.write_text(action, encoding="utf-8")
    received.set()

listener = WindowsControlEventListener(record_request)
listener.start()
print(os.getpid(), flush=True)
if not received.wait(10):
    raise SystemExit(2)
listener.stop()
"""
    with subprocess.Popen(
        [sys.executable, "-c", worker, str(result_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            pid_line = process.stdout.readline()
            assert pid_line
            control = subprocess.run(
                [sys.executable, "main.py", "restart", pid_line.strip()],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            assert control.returncode == 0, control.stderr or control.stdout
            assert "Requested restart" in control.stdout
            assert process.wait(timeout=10) == 0
            assert result_path.read_text(encoding="utf-8") == "restart"
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
