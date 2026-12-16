# SPDX-License-Identifier: Apache-2.0
"""Tests for checkout-scoped build process cleanup."""

import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from scripts import stop_build_processes


class TestStopBuildProcesses:
    """Verify cleanup selects binaries by their executable paths."""

    def test_linux_process_discovery_ignores_other_checkouts(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify same-named processes from another checkout are not selected."""
        current_binary = tmp_path / "checkout-a" / "bin" / "celune"
        other_binary = tmp_path / "checkout-b" / "bin" / "celune"
        current_binary.parent.mkdir(parents=True)
        other_binary.parent.mkdir(parents=True)
        current_binary.write_bytes(b"current")
        other_binary.write_bytes(b"other")

        process_root = tmp_path / "proc"
        for process_id in ("101", "202"):
            (process_root / process_id).mkdir(parents=True)

        executable_paths = {
            "101": str(current_binary),
            "202": str(other_binary),
        }
        with mock.patch.object(
            stop_build_processes.os,
            "readlink",
            side_effect=lambda path: executable_paths[Path(path).parent.name],
        ):
            assert stop_build_processes._find_linux_processes(
                [str(current_binary)],
                process_root,
            ) == [101]

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="Linux process termination uses /proc",
    )
    def test_termination_leaves_same_named_process_from_other_checkout_running(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify cleanup terminates only the process using this checkout's binary."""
        sleep_source = shutil.which("sleep")
        if sleep_source is None:
            pytest.skip("sleep executable is unavailable")

        binaries = [
            tmp_path / "checkout-a" / "bin" / "celune",
            tmp_path / "checkout-b" / "bin" / "celune",
        ]
        for binary in binaries:
            binary.parent.mkdir(parents=True)
            shutil.copy2(sleep_source, binary)
            binary.chmod(0o755)

        with (
            subprocess.Popen([str(binaries[0]), "30"]) as current_process,
            subprocess.Popen([str(binaries[1]), "30"]) as other_process,
        ):
            try:
                stop_build_processes._terminate_linux_processes([str(binaries[0])])

                assert current_process.wait(timeout=2) != 0
                assert other_process.poll() is None
            finally:
                for process in (current_process, other_process):
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=2)

    def test_windows_query_matches_executable_path_not_process_name(self) -> None:
        """Verify Windows cleanup filters exact checkout executable paths."""
        command = stop_build_processes._windows_process_command(
            [r"C:\celune-a\bin\celune.exe", r"C:\celune-a\bin\celune-bin.exe"]
        )

        assert "Get-CimInstance -ClassName Win32_Process" in command
        assert (
            "$targetPaths -contains [IO.Path]::GetFullPath($_.ExecutablePath)"
            in command
        )
        assert "Stop-Process -Id $_.ProcessId" in command
        assert "taskkill /IM" not in command

    def test_powershell_paths_escape_single_quotes(self) -> None:
        """Verify paths cannot break out of their PowerShell string literals."""
        command = stop_build_processes._windows_process_command(
            [r"C:\Celune's checkout\bin\celune.exe"]
        )

        assert "'C:\\Celune''s checkout\\bin\\celune.exe'" in command
