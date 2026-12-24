# SPDX-License-Identifier: Apache-2.0
"""Run the configured CI checks with concise status output by default."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional, cast

import psutil

GRACE_PERIOD = 2.0
MEMORY = psutil.virtual_memory().total >> 30

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_HANDLE_ATTRIBUTE = "_celune_ci_job_handle"


class _JobObjectBasicLimitInformation(ctypes.Structure):
    """Subset of Windows job limits needed to kill a job on handle close."""

    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    """Windows job I/O counters included in the extended job limits structure."""

    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    """Windows structure used to enable kill-on-close job behavior."""

    _fields_ = [
        ("BasicLimitInformation", _JobObjectBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class _Check:
    """One configured CI check and its user-facing status label."""

    label: str
    command: tuple[str, ...]


def _checks() -> tuple[_Check, ...]:
    """Return the complete CI sequence, including its resource-based lint task."""
    lint_task = "lint" if MEMORY >= 16 else "lint_basic"
    prefix = ("uv", "run", "--no-sync", "poe", "--executor", "simple")
    return (
        _Check("Checking formatting...", (*prefix, "format")),
        _Check("Checking docstrings...", (*prefix, "pydoclint")),
        _Check("Linting...", (*prefix, "ruff")),
        _Check("Type checking...", (*prefix, "types")),
        _Check("Checking type coverage...", (*prefix, "type_coverage")),
        _Check("Linting comprehensively...", (*prefix, lint_task)),
        _Check("Checking safety...", (*prefix, "semgrep")),
        _Check("Running tests...", (*prefix, "test_basic")),
    )


def _status_column(checks: Sequence[_Check]) -> int:
    """Return the zero-based column where every result status should begin."""
    return max(len(check.label) for check in checks) + 1


def _status_prefix(label: str, column: int) -> str:
    """Return a padded status label with a shared result column."""
    return f"{label}{' ' * (column - len(label))}"


def _windows_kernel32() -> Optional[ctypes.CDLL]:
    """Return a configured Windows kernel API handle."""
    if not hasattr(ctypes, "WinDLL"):
        return None

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _attach_windows_job(process: subprocess.Popen[bytes]) -> None:
    """Attach a Windows process tree to a kill-on-close job object."""
    kernel32 = _windows_kernel32()
    if kernel32 is None:
        return

    if not hasattr(ctypes, "WinError") or not hasattr(ctypes, "get_last_error"):
        return

    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.INT,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    process_handle = getattr(process, "_handle", None)
    if not isinstance(process_handle, int):
        return

    job_handle = kernel32.CreateJobObjectW(None, None)
    if not job_handle:
        raise ctypes.WinError(ctypes.get_last_error())

    information = _JobObjectExtendedLimitInformation()
    information.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(
        job_handle,
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(information),
        ctypes.sizeof(information),
    ):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel32.CloseHandle(job_handle)
        raise error

    if not kernel32.AssignProcessToJobObject(job_handle, process_handle):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel32.CloseHandle(job_handle)
        raise error

    setattr(process, _JOB_HANDLE_ATTRIBUTE, job_handle)


def _close_windows_job(process: subprocess.Popen[bytes]) -> bool:
    """Close the process job, killing its descendants when configured."""
    if os.name != "nt":
        return False

    job_handle = getattr(process, _JOB_HANDLE_ATTRIBUTE, None)
    if not isinstance(job_handle, int):
        return False

    kernel32 = _windows_kernel32()
    if kernel32 is None:
        return False

    close_handle = getattr(kernel32, "CloseHandle", None)
    setattr(process, _JOB_HANDLE_ATTRIBUTE, None)

    if close_handle is not None:
        return bool(close_handle(job_handle))
    return False


def _start_process(command: Sequence[str], verbose: bool) -> subprocess.Popen[bytes]:
    """Start one check, capturing output unless verbose streaming was requested."""
    stdout = None if verbose else subprocess.PIPE
    stderr = None if verbose else subprocess.PIPE
    process = subprocess.Popen(  # pylint: disable=R1732
        command,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        start_new_session=os.name != "nt",
    )
    if os.name == "nt":
        with contextlib.suppress(OSError):
            _attach_windows_job(process)
    return process


def stop_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Immediately terminate the check and every child process it spawned."""
    if os.name == "nt":
        if not _close_windows_job(process):
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=GRACE_PERIOD)
        return

    getpgid = cast(Callable[[int], int], getattr(os, "getpgid", None))
    killpg = cast(Callable[[int, int], None], getattr(os, "killpg", None))
    sigkill = cast(int, getattr(signal, "SIGKILL", signal.SIGTERM))
    if getpgid is None or killpg is None:
        with contextlib.suppress(OSError):
            process.kill()
        return

    process_group_id = process.pid
    try:
        process_group_id = getpgid(process.pid)
    except ProcessLookupError:
        with contextlib.suppress(OSError):
            process.kill()
        return

    with contextlib.suppress(ProcessLookupError):
        killpg(process_group_id, sigkill)
    with contextlib.suppress(OSError):
        process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=GRACE_PERIOD)


def _wait_for_process(process: subprocess.Popen[bytes]) -> int:
    """Wait without a deadline while keeping console interrupts responsive."""
    while True:
        try:
            return process.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            continue


def _wait_for_output(
    process: subprocess.Popen[bytes],
) -> tuple[Optional[bytes], Optional[bytes]]:
    """Capture both output streams without risking a full-pipe deadlock."""
    while True:
        try:
            return process.communicate(timeout=0.1)
        except subprocess.TimeoutExpired:
            continue


def _color_enabled() -> bool:
    """Return whether ANSI colors are appropriate for the current output stream."""
    return (
        "NO_COLOR" not in os.environ
        and os.environ.get("TERM", "").lower() != "dumb"
        and sys.stdout.isatty()
    )


def _styled_status(status: str, color_enabled: bool) -> str:
    """Apply the requested status color when terminal color is available."""
    if not color_enabled:
        return status

    color = "32" if status == "OK" else "31"
    return f"\033[{color}m{status}\033[0m"


def _print_start(check: _Check, column: int, verbose: bool) -> None:
    """Display and flush the label before starting its command."""
    suffix = "\n" if verbose else ""
    sys.stdout.write(f"{_status_prefix(check.label, column)}{suffix}")
    sys.stdout.flush()


def _print_result(
    check: _Check,
    status: str,
    column: int,
    verbose: bool,
    color_enabled: bool,
) -> None:
    """Print a final result, aligning every status to the same terminal column."""
    if verbose:
        sys.stdout.write("\n")
        sys.stdout.write(_status_prefix(check.label, column))
    sys.stdout.write(f"{_styled_status(status, color_enabled)}\n")
    sys.stdout.flush()


def _decode_output(output: bytes) -> str:
    """Decode captured tool output while preserving replacement behavior."""
    text = output.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _print_diagnostics(stdout: Optional[bytes], stderr: Optional[bytes]) -> None:
    """Display all captured check output on failure."""
    if stdout:
        sys.stdout.write(_decode_output(stdout))
        sys.stdout.flush()
    if stderr:
        sys.stderr.write(_decode_output(stderr))
        sys.stderr.flush()


def _failure_exit_code(error: OSError) -> int:
    """Return the conventional shell status for a command launch failure."""
    if isinstance(error, FileNotFoundError):
        return 127
    if isinstance(error, PermissionError):
        return 126
    return 1


def _run_check(
    check: _Check,
    column: int,
    verbose: bool,
    color_enabled: bool,
) -> int:
    """Run one check and report its output only when needed."""
    _print_start(check, column, verbose)
    process: Optional[subprocess.Popen[bytes]] = None
    stdout: Optional[bytes] = None
    stderr: Optional[bytes] = None

    try:
        process = _start_process(check.command, verbose)
        if verbose:
            exit_code = _wait_for_process(process)
        else:
            stdout, stderr = _wait_for_output(process)
            exit_code = process.returncode
            if exit_code is None:
                exit_code = _wait_for_process(process)
    except KeyboardInterrupt:
        if process is not None:
            stop_process_tree(process)
            if not verbose:
                with contextlib.suppress(OSError):
                    stdout, stderr = process.communicate()
        _print_result(check, "FAILED", column, verbose, color_enabled)
        if not verbose:
            _print_diagnostics(stdout, stderr)
        return 130
    except OSError as error:
        _print_result(check, "FAILED", column, verbose, color_enabled)
        print(f"Error: {error}", file=sys.stderr, flush=True)
        return _failure_exit_code(error)
    finally:
        if process is not None:
            _close_windows_job(process)

    if exit_code == 0:
        _print_result(check, "OK", column, verbose, color_enabled)
        return 0

    _print_result(check, "FAILED", column, verbose, color_enabled)
    if not verbose:
        _print_diagnostics(stdout, stderr)
    return exit_code


def _print_success(color_enabled: bool) -> None:
    """Print the final success message in Celune's lavender accent."""
    message = "All checks passed. HEAT."
    if color_enabled:
        message = f"\033[38;2;206;186;255m{message}\033[0m"
    print(message, flush=True)


def _run_checks(verbose: bool, color_enabled: bool) -> int:
    """Run every configured check in order, stopping on the first failure."""
    checks = _checks()
    column = _status_column(checks)
    for check in checks:
        exit_code = _run_check(check, column, verbose, color_enabled)
        if exit_code != 0:
            return exit_code

    _print_success(color_enabled)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run CI, optionally streaming each tool's output in verbose mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="stream complete output from every CI check",
    )
    arguments = parser.parse_args(argv)
    verbose = arguments.verbose or os.environ.get("CI_VERBOSE") == "1"
    return _run_checks(verbose, _color_enabled())


if __name__ == "__main__":
    sys.exit(main())
