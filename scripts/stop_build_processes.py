# SPDX-License-Identifier: Apache-2.0
"""Stop Celune binaries belonging to the checkout being built."""

from __future__ import annotations

import os
import sys
import time
import signal
import subprocess
from typing import Optional
from pathlib import Path
from collections.abc import Sequence


def _canonical_path(path: str) -> str:
    """Return a normalized absolute path for process-image comparisons."""
    return os.path.normcase(os.path.realpath(path))


def _find_linux_processes(
    executable_paths: Sequence[str],
    process_root: Path = Path("/proc"),
) -> list[int]:
    """Find Linux processes executing one of the requested binary paths."""
    targets = {_canonical_path(path) for path in executable_paths}
    matching_processes: list[int] = []

    try:
        process_directories = process_root.iterdir()
        for process_directory in process_directories:
            try:
                process_id = int(process_directory.name)
                executable = os.readlink(process_directory / "exe")
            except (OSError, ValueError):
                continue

            if executable.endswith(" (deleted)"):
                executable = executable.removesuffix(" (deleted)")
            if _canonical_path(executable) in targets:
                matching_processes.append(process_id)
    except OSError:
        return []

    return matching_processes


def _terminate_linux_processes(executable_paths: Sequence[str]) -> None:
    """Gracefully stop matching Linux processes, then force-stop survivors."""
    for process_id in _find_linux_processes(executable_paths):
        try:
            if _process_matches_linux_path(process_id, executable_paths):
                os.kill(process_id, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            continue

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if not _find_linux_processes(executable_paths):
            return
        time.sleep(0.05)

    for process_id in _find_linux_processes(executable_paths):
        try:
            if _process_matches_linux_path(process_id, executable_paths):
                os.kill(process_id, getattr(signal, "SIGKILL", signal.SIGTERM))
        except (OSError, ProcessLookupError):
            continue


def _process_matches_linux_path(
    process_id: int,
    executable_paths: Sequence[str],
) -> bool:
    """Check that a Linux PID still runs one of the requested binaries."""
    try:
        executable = os.readlink(f"/proc/{process_id}/exe")
    except OSError:
        return False

    if executable.endswith(" (deleted)"):
        executable = executable.removesuffix(" (deleted)")
    return _canonical_path(executable) in {
        _canonical_path(path) for path in executable_paths
    }


def _powershell_literal(value: str) -> str:
    """Quote a path as a PowerShell single-quoted string."""
    return "'" + value.replace("'", "''") + "'"


def _windows_process_command(executable_paths: Sequence[str]) -> str:
    """Build a PowerShell command that stops only exact executable paths."""
    target_paths = ", ".join(_powershell_literal(path) for path in executable_paths)
    return (
        f"$targetPaths = @({target_paths}) | "
        "ForEach-Object { [IO.Path]::GetFullPath($_) }; "
        "Get-CimInstance -ClassName Win32_Process | "
        "Where-Object { $_.ExecutablePath -and "
        "$targetPaths -contains [IO.Path]::GetFullPath($_.ExecutablePath) } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force "
        "-ErrorAction SilentlyContinue }"
    )


def _terminate_windows_processes(executable_paths: Sequence[str]) -> None:
    """Stop Windows processes whose executable path belongs to this build."""
    subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            _windows_process_command(executable_paths),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """Stop this checkout's running Celune binaries, if any are in use."""
    executable_paths = list(sys.argv[1:] if arguments is None else arguments)
    if not executable_paths:
        return 0

    if os.name == "nt":
        _terminate_windows_processes(executable_paths)
    elif sys.platform.startswith("linux"):
        _terminate_linux_processes(executable_paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
