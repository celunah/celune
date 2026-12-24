# SPDX-License-Identifier: Apache-2.0
"""Tests for the CI runner and its Git hook integration."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

from scripts import run_ci

from .platform import LINUX_ONLY, WINDOWS_ONLY

ROOT = Path(__file__).resolve().parents[1]
HOOK_PATH = ROOT / ".githooks" / "pre-push"


class TestRunCi:
    """Verify staged output, failures, and process cleanup behavior."""

    def test_pydoclint_is_part_of_the_pre_push_check_sequence(self) -> None:
        """Run the docstring checker through the shared CI runner."""
        check = next(
            check
            for check in run_ci._checks()
            if check.label == "Checking docstrings..."
        )

        assert check.command == (
            "uv",
            "run",
            "--no-sync",
            "poe",
            "--executor",
            "simple",
            "pydoclint",
        )

    def test_pyrefly_coverage_is_part_of_the_pre_push_check_sequence(self) -> None:
        """Keep the strict type-coverage floor in the shared CI runner."""
        check = next(
            check
            for check in run_ci._checks()
            if check.label == "Checking type coverage..."
        )

        assert check.command == (
            "uv",
            "run",
            "--no-sync",
            "poe",
            "--executor",
            "simple",
            "type_coverage",
        )

    @WINDOWS_ONLY
    def test_windows_start_keeps_console_interrupts_on_runner(self) -> None:
        """Verify the child is not isolated from the runner's console group."""
        process = mock.Mock()
        check = run_ci._checks()[0]

        with (
            mock.patch.object(
                run_ci.subprocess, "Popen", return_value=process
            ) as popen,
            mock.patch.object(run_ci, "_attach_windows_job"),
        ):
            assert run_ci._start_process(check.command, verbose=False) is process

        popen.assert_called_once_with(
            check.command,
            stdin=run_ci.subprocess.DEVNULL,
            stdout=run_ci.subprocess.PIPE,
            stderr=run_ci.subprocess.PIPE,
            start_new_session=False,
        )

    @WINDOWS_ONLY
    def test_windows_cleanup_kills_tree_after_wrapper_exits(self) -> None:
        """Verify fallback cleanup still runs when the wrapper has exited."""
        process = mock.Mock()
        process.pid = 1234
        process.poll.return_value = 0

        with (
            mock.patch.object(run_ci, "_close_windows_job", return_value=False),
            mock.patch.object(run_ci.subprocess, "run") as taskkill,
            mock.patch.object(run_ci.subprocess, "CREATE_NO_WINDOW", 0, create=True),
        ):
            run_ci.stop_process_tree(process)

        taskkill.assert_called_once_with(
            ["taskkill", "/PID", "1234", "/T", "/F"],
            stdout=run_ci.subprocess.DEVNULL,
            stderr=run_ci.subprocess.DEVNULL,
            check=False,
            creationflags=0,
        )
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=run_ci.GRACE_PERIOD)

    @LINUX_ONLY
    def test_posix_cleanup_uses_immediate_process_group_kill(self) -> None:
        """Verify POSIX cleanup terminates the check's complete process group."""
        process = mock.Mock()
        process.pid = 1234

        with (
            mock.patch.object(
                run_ci.os, "getpgid", return_value=5678, create=True
            ) as getpgid,
            mock.patch.object(run_ci.os, "killpg", create=True) as killpg,
        ):
            run_ci.stop_process_tree(process)

        getpgid.assert_called_once_with(1234)
        sigkill = getattr(run_ci.signal, "SIGKILL", run_ci.signal.SIGTERM)
        killpg.assert_called_once_with(5678, sigkill)
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=run_ci.GRACE_PERIOD)

    def test_wait_for_process_polls_until_child_finishes(self) -> None:
        """Verify the runner does not block signal handling in one long wait."""
        process = mock.Mock()
        process.args = ["uv", "run", "poe", "ci"]
        process.wait.side_effect = [
            run_ci.subprocess.TimeoutExpired(process.args, 0.1),
            0,
        ]

        exit_code = run_ci._wait_for_process(process)

        assert exit_code == 0
        assert process.wait.call_count == 2

    def test_default_output_is_concise_and_status_columns_align(self) -> None:
        """Show only the ordered status lines when every check succeeds."""
        checks = run_ci._checks()
        processes = [mock.Mock(returncode=0) for _ in checks]
        for process in processes:
            process.communicate.return_value = (b"", b"")

        output = io.StringIO()
        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(io.StringIO()),
            mock.patch.object(run_ci, "_checks", return_value=checks),
            mock.patch.object(
                run_ci, "_start_process", side_effect=processes
            ) as start_process,
        ):
            assert run_ci._run_checks(verbose=False, color_enabled=False) == 0

        lines = output.getvalue().splitlines()
        assert lines[-1] == "All checks passed. HEAT."
        assert lines[:-1] == [
            f"{run_ci._status_prefix(check.label, run_ci._status_column(checks))}OK"
            for check in checks
        ]
        assert len({line.index("OK") for line in lines[:-1]}) == 1
        assert start_process.call_args_list == [
            mock.call(check.command, False) for check in checks
        ]

    def test_failure_prints_both_diagnostics_and_propagates_status(self) -> None:
        """Stop on failure, show complete captured output, and return its code."""
        checks = run_ci._checks()
        process = mock.Mock(returncode=23)
        process.communicate.return_value = (b"stdout detail\n", b"stderr detail\n")
        output = io.StringIO()
        errors = io.StringIO()

        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(errors),
            mock.patch.object(run_ci, "_checks", return_value=checks),
            mock.patch.object(
                run_ci, "_start_process", return_value=process
            ) as start_process,
        ):
            assert run_ci._run_checks(verbose=False, color_enabled=False) == 23

        status_line = output.getvalue().splitlines()[0]
        assert status_line == (
            f"{run_ci._status_prefix(checks[0].label, run_ci._status_column(checks))}"
            "FAILED"
        )
        assert output.getvalue().endswith("stdout detail\n")
        assert errors.getvalue() == "stderr detail\n"
        assert "All checks passed. HEAT." not in output.getvalue()
        start_process.assert_called_once_with(checks[0].command, False)

    def test_captured_diagnostics_replace_invalid_bytes(self, capfd) -> None:
        """Preserve captured failure output even when it is not valid text."""
        check = run_ci._Check(
            "Linting...",
            (
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "sys.stdout.buffer.write(bytes([255]) + b'stdout')\n"
                    "sys.stderr.buffer.write(bytes([254]) + b' stderr')\n"
                    "raise SystemExit(7)\n"
                ),
            ),
        )
        column = run_ci._status_column(run_ci._checks())

        assert run_ci._run_check(check, column, False, False) == 7
        captured = capfd.readouterr()

        assert "\ufffdstdout" in captured.out
        assert "\ufffd stderr" in captured.err

    def test_verbose_mode_streams_tool_output_and_keeps_status(self, capfd) -> None:
        """Stream successful command output while retaining its labeled result."""
        check = run_ci._Check(
            "Linting...",
            (
                sys.executable,
                "-c",
                "import sys; print('streamed stdout'); print('streamed stderr', file=sys.stderr)",
            ),
        )
        column = run_ci._status_column(run_ci._checks())

        assert run_ci._run_check(check, column, True, False) == 0
        captured = capfd.readouterr()

        assert "streamed stdout" in captured.out
        assert "Linting..." in captured.out
        assert " OK" in captured.out
        assert captured.err.replace("\r\n", "\n") == "streamed stderr\n"

    def test_verbose_failure_does_not_repeat_streamed_diagnostics(self, capfd) -> None:
        """Keep verbose failure output single-copy because it was already streamed."""
        check = run_ci._Check(
            "Checking safety...",
            (
                sys.executable,
                "-c",
                "import sys; print('failure stdout'); print('failure stderr', file=sys.stderr); raise SystemExit(9)",
            ),
        )
        column = run_ci._status_column(run_ci._checks())

        assert run_ci._run_check(check, column, True, False) == 9
        captured = capfd.readouterr()

        assert captured.out.count("failure stdout") == 1
        assert captured.err.count("failure stderr") == 1
        assert "FAILED" in captured.out

    def test_missing_executable_reports_failure_and_shell_status(self) -> None:
        """Report launch errors as failures with the conventional missing-command code."""
        check = run_ci._checks()[0]
        output = io.StringIO()
        errors = io.StringIO()

        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(errors),
            mock.patch.object(
                run_ci, "_start_process", side_effect=FileNotFoundError("uv")
            ),
        ):
            assert (
                run_ci._run_check(
                    check, run_ci._status_column(run_ci._checks()), False, False
                )
                == 127
            )

        assert "FAILED" in output.getvalue()
        assert "Error: uv" in errors.getvalue()

    def test_interruption_stops_process_and_returns_130(self) -> None:
        """Stop an active check, show captured partial diagnostics, and report interruption."""
        check = run_ci._checks()[0]
        process = mock.Mock()
        process.communicate.return_value = (b"partial stdout\n", b"partial stderr\n")
        output = io.StringIO()
        errors = io.StringIO()

        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(errors),
            mock.patch.object(run_ci, "_start_process", return_value=process),
            mock.patch.object(
                run_ci, "_wait_for_output", side_effect=KeyboardInterrupt
            ),
            mock.patch.object(run_ci, "stop_process_tree") as stop_process,
        ):
            assert (
                run_ci._run_check(
                    check, run_ci._status_column(run_ci._checks()), False, False
                )
                == 130
            )

        stop_process.assert_called_once_with(process)
        assert "FAILED" in output.getvalue()
        assert "partial stdout" in output.getvalue()
        assert "partial stderr" in errors.getvalue()

    def test_capture_mode_sends_no_stdin_to_checks(self) -> None:
        """Keep the Git pre-push ref stream away from tools that might read it."""
        process = mock.Mock(returncode=0)
        process.communicate.return_value = (b"", b"")
        check = run_ci._checks()[0]

        with mock.patch.object(
            run_ci.subprocess, "Popen", return_value=process
        ) as popen:
            run_ci._start_process(check.command, verbose=False)

        assert popen.call_args.kwargs["stdin"] == run_ci.subprocess.DEVNULL

    def test_color_requires_a_terminal_and_respects_no_color(self) -> None:
        """Disable ANSI when output is redirected or NO_COLOR is set."""

        class _Terminal(io.StringIO):
            def isatty(self) -> bool:
                return True

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(run_ci.sys, "stdout", io.StringIO()),
        ):
            assert not run_ci._color_enabled()

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(run_ci.sys, "stdout", _Terminal()),
        ):
            assert run_ci._color_enabled()
            with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
                assert not run_ci._color_enabled()
            with mock.patch.dict(os.environ, {"TERM": "dumb"}):
                assert not run_ci._color_enabled()

    def test_status_and_final_message_use_requested_colors(self) -> None:
        """Use green and red status colors plus Celune lavender for completion."""
        assert run_ci._styled_status("OK", True) == "\033[32mOK\033[0m"
        assert run_ci._styled_status("FAILED", True) == "\033[31mFAILED\033[0m"

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            run_ci._print_success(color_enabled=True)

        assert (
            output.getvalue()
            == "\033[38;2;206;186;255mAll checks passed. HEAT.\033[0m\n"
        )

    def test_cli_verbose_flag_and_hook_environment_enable_streaming(self) -> None:
        """Accept both direct verbose flags and CI_VERBOSE from the hook."""
        with (
            mock.patch.object(run_ci, "_color_enabled", return_value=False),
            mock.patch.object(run_ci, "_run_checks", return_value=0) as run_checks,
        ):
            assert run_ci.main(["-v"]) == 0
            run_checks.assert_called_once_with(True, False)
            run_checks.reset_mock()
            assert run_ci.main(["--verbose"]) == 0
            run_checks.assert_called_once_with(True, False)

        with (
            mock.patch.dict(os.environ, {"CI_VERBOSE": "1"}),
            mock.patch.object(run_ci, "_color_enabled", return_value=False),
            mock.patch.object(run_ci, "_run_checks", return_value=0) as run_checks,
        ):
            assert run_ci.main([]) == 0
            run_checks.assert_called_once_with(True, False)

    @LINUX_ONLY
    def test_pre_push_hook_delegates_to_setup_and_propagates_failure(self) -> None:
        """Pass push refs to Git LFS before running the setup helper."""
        bash = shutil.which("bash")
        assert bash is not None

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            capture_path = temporary_path / "hook.json"
            lfs_capture_path = temporary_path / "lfs.json"
            fake_git_lfs = temporary_path / "git-lfs"
            fake_git_lfs.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "with open(os.environ['LFS_CAPTURE'], 'w', encoding='utf-8') as capture:\n"
                "    json.dump(\n"
                "        {'args': sys.argv[1:], 'stdin': sys.stdin.read()},\n"
                "        capture,\n"
                "    )\n",
                encoding="utf-8",
            )
            fake_git_lfs.chmod(0o755)
            fake_uv = temporary_path / "uv"
            fake_uv.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "with open(os.environ['HOOK_CAPTURE'], 'w', encoding='utf-8') as capture:\n"
                "    json.dump(\n"
                "        {\n"
                "            'args': sys.argv[1:],\n"
                "            'verbose': os.environ.get('CI_VERBOSE'),\n"
                "            'stdin': sys.stdin.read(),\n"
                "        },\n"
                "        capture,\n"
                "    )\n"
                "raise SystemExit(int(os.environ['HOOK_EXIT']))\n",
                encoding="utf-8",
            )
            fake_uv.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = (
                f"{temporary_directory}{os.pathsep}{environment['PATH']}"
            )
            environment["HOOK_CAPTURE"] = str(capture_path)
            environment["LFS_CAPTURE"] = str(lfs_capture_path)
            environment["HOOK_EXIT"] = "19"
            environment["CI_VERBOSE"] = "1"
            push_refs = f"refs/heads/dev {'1' * 40} refs/heads/dev {'0' * 40}\n"

            result = subprocess.run(
                [bash, str(HOOK_PATH), "origin", "remote-url"],
                cwd=ROOT,
                env=environment,
                input=push_refs,
                text=True,
                capture_output=True,
                check=False,
            )

            assert lfs_capture_path.is_file(), result.stderr
            assert capture_path.is_file(), result.stderr
            lfs_captured = json.loads(lfs_capture_path.read_text(encoding="utf-8"))
            captured = json.loads(capture_path.read_text(encoding="utf-8"))

        assert result.returncode == 19
        assert lfs_captured["args"] == ["pre-push", "origin", "remote-url"]
        assert lfs_captured["stdin"] == push_refs
        assert captured["args"] == [
            "run",
            "--no-sync",
            "python",
            "-m",
            "scripts.pre_push",
        ]
        assert captured["verbose"] == "1"
        assert captured["stdin"] == ""
