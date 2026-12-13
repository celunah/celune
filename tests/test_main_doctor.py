# SPDX-License-Identifier: Apache-2.0
"""Tests for the lightweight `celune doctor` CLI path."""

import io
import sys
import datetime
import contextlib
import subprocess
from types import SimpleNamespace
from typing import Optional
from pathlib import Path, PureWindowsPath
from unittest import mock

import pytest

import main
from celune.config import config_bool
from tests.platform import LINUX_ONLY, WINDOWS_ONLY

entrypoint = main.load_entrypoint_module()


class TestDoctorCommand:
    """Verify `celune doctor` works without booting the full app."""

    def test_celine_day_override_uses_config_and_environment(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Allow a persistent config setting or the existing environment override."""
        monkeypatch.delenv("CELUNE_OVERRIDE_CELINE_DAY", raising=False)
        runtime = SimpleNamespace(
            has_name_day=mock.Mock(return_value=True),
            config_bool=config_bool,
        )
        date = datetime.datetime(2026, 12, 15, tzinfo=datetime.UTC)

        assert entrypoint._should_block_celine_day(
            runtime,
            {"ignore_celine_day": False},
            date,
        )
        assert not entrypoint._should_block_celine_day(
            runtime,
            {"ignore_celine_day": True},
            date,
        )

        monkeypatch.setenv("CELUNE_OVERRIDE_CELINE_DAY", "1")
        assert not entrypoint._should_block_celine_day(
            runtime,
            {"ignore_celine_day": False},
            date,
        )

        monkeypatch.setenv("CELUNE_OVERRIDE_CELINE_DAY", "0")
        assert entrypoint._should_block_celine_day(
            runtime,
            {"ignore_celine_day": True},
            date,
        )

    def test_startup_progress_is_delivered_immediately(self, capsys) -> None:
        """Write headless setup progress immediately when no UI sink exists."""
        with mock.patch.object(entrypoint, "_STARTUP_DIAGNOSTIC_SINK", None):
            entrypoint._report_startup_progress("Installing backend dependencies...")

        assert capsys.readouterr().out == "Installing backend dependencies...\n"

    def test_queued_startup_diagnostics_use_the_logging_callback(self, capsys) -> None:
        """Flush queued headless diagnostics through the configured log path."""
        diagnostics = ["Checking core imports"]
        callback = mock.Mock()

        with mock.patch.object(entrypoint, "_STARTUP_DIAGNOSTICS", diagnostics):
            entrypoint._flush_startup_diagnostics(callback)

        callback.assert_called_once_with("Checking core imports")
        assert not diagnostics
        assert capsys.readouterr().out == ""

    def test_startup_progress_uses_the_active_ui_sink(self, capsys) -> None:
        """Deliver live setup progress to the UI when its sink is available."""
        sink = mock.Mock()
        with mock.patch.object(entrypoint, "_STARTUP_DIAGNOSTIC_SINK", sink):
            entrypoint._report_startup_progress("Installing backend dependencies...")

        sink.assert_called_once_with("Installing backend dependencies...")
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize(
        ("cuda_version", "expected_ok"),
        (
            ("12.8", True),
            ("13.0", True),
            ("13.2", True),
            ("13.4", True),
            ("12.9", False),
        ),
    )
    def test_startup_accepts_each_selectable_cuda_index(
        self, cuda_version: str, expected_ok: bool
    ) -> None:
        """Verify startup accepts only the CUDA builds offered by Celune."""
        fake_torch = SimpleNamespace(version=SimpleNamespace(cuda=cuda_version))
        major, minor = cuda_version.split(".")
        cuda_version_tuple = (int(major), int(minor))

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            torch_ok, detected_version = entrypoint._check_torch()

        assert torch_ok is expected_ok
        assert detected_version == cuda_version_tuple

    def test_missing_dependency_help_identifies_launch_environment(self) -> None:
        """Verify recovery steps match the active interpreter and launcher."""
        with (
            mock.patch.object(entrypoint, "running_compiled", return_value=True),
            mock.patch.object(entrypoint, "LAUNCHED_VIA_LAUNCHER", False),
        ):
            assert entrypoint._missing_dependency_startup_help() == entrypoint.string(
                "ui.missing_dependency_launcher_windows"
                if entrypoint.os.name == "nt"
                else "ui.missing_dependency_launcher_linux",
                app_name=entrypoint.APP_NAME,
            )

        with (
            mock.patch.object(entrypoint, "running_compiled", return_value=False),
            mock.patch.object(
                entrypoint, "_doctor_venv_is_present", return_value=False
            ),
        ):
            assert entrypoint._missing_dependency_startup_help() == entrypoint.string(
                "ui.missing_dependency_setup_venv"
            )

        with (
            mock.patch.object(entrypoint, "running_compiled", return_value=False),
            mock.patch.object(entrypoint, "_doctor_venv_is_present", return_value=True),
            mock.patch.object(
                entrypoint, "_doctor_running_python", return_value=Path("C:/Python.exe")
            ),
            mock.patch.object(
                entrypoint,
                "_doctor_venv_python",
                return_value=Path("C:/repo/.venv/Scripts/python.exe"),
            ),
            mock.patch.object(entrypoint, "_doctor_same_path", return_value=False),
        ):
            assert entrypoint._missing_dependency_startup_help() == entrypoint.string(
                "ui.missing_dependency_use_venv", app_name=entrypoint.APP_NAME
            )

        with (
            mock.patch.object(entrypoint, "running_compiled", return_value=False),
            mock.patch.object(entrypoint, "_doctor_venv_is_present", return_value=True),
            mock.patch.object(entrypoint, "_doctor_same_path", return_value=True),
        ):
            assert entrypoint._missing_dependency_startup_help() == entrypoint.string(
                "ui.missing_dependency_repair_venv", app_name=entrypoint.APP_NAME
            )

    def test_missing_torch_help_uses_the_selected_index_setup(self, capsys) -> None:
        """Verify missing PyTorch guidance does not suggest a standalone install."""
        entrypoint._print_dependency_setup_help("torch")

        output = capsys.readouterr().out
        assert "uv sync --extra cu132" in output
        assert "pip install torch" not in output

    def test_non_core_commands_work_without_installed_runtime_packages(self) -> None:
        """Verify lightweight commands do not import Celune's core contract."""
        project_root = Path(__file__).resolve().parents[1]
        commands = (
            (["--version"], 0),
            (["help"], 0),
            (["test"], 0),
        )

        for arguments, expected_code in commands:
            check = subprocess.run(
                [sys.executable, "-S", "main.py", *arguments],
                cwd=project_root,
                capture_output=True,
                text=True,
                check=False,
            )

            assert check.returncode == expected_code, check.stderr
            assert check.stderr == ""
            if arguments == ["--version"]:
                assert entrypoint.git_checkout_hint() not in check.stdout

    def test_config_reports_its_single_missing_path_dependency(self) -> None:
        """Verify config commands do not require the full runtime dependency set."""
        project_root = Path(__file__).resolve().parents[1]
        check = subprocess.run(
            [sys.executable, "-S", "main.py", "config", "view"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        assert check.returncode == entrypoint.EXIT_CODES.EXIT_MISSING_DEPENDENCIES.value
        assert "platformdirs" in check.stdout
        assert check.stderr == ""

    @WINDOWS_ONLY
    def test_auto_headless_mode_on_windows(self) -> None:
        """Verify Windows always selects the graphical UI automatically."""
        streams = SimpleNamespace(
            stdin=SimpleNamespace(isatty=lambda: True),
            stdout=SimpleNamespace(isatty=lambda: True),
        )
        with (
            mock.patch.object(entrypoint.sys, "stdin", streams.stdin),
            mock.patch.object(entrypoint.sys, "stdout", streams.stdout),
        ):
            assert entrypoint._auto_detect_headless() is False

    @LINUX_ONLY
    def test_auto_headless_mode_on_linux_desktop(self) -> None:
        """Verify a desktop Linux session selects the graphical UI automatically."""
        streams = SimpleNamespace(
            stdin=SimpleNamespace(isatty=lambda: True),
            stdout=SimpleNamespace(isatty=lambda: True),
        )
        with (
            mock.patch.object(entrypoint.sys, "stdin", streams.stdin),
            mock.patch.object(entrypoint.sys, "stdout", streams.stdout),
            mock.patch.dict(entrypoint.os.environ, {"DISPLAY": ":0"}, clear=True),
        ):
            assert entrypoint._auto_detect_headless() is False

    @LINUX_ONLY
    def test_auto_headless_mode_on_linux_without_desktop(self) -> None:
        """Verify a Linux session without a desktop selects the headless UI."""
        streams = SimpleNamespace(
            stdin=SimpleNamespace(isatty=lambda: True),
            stdout=SimpleNamespace(isatty=lambda: True),
        )
        with (
            mock.patch.object(entrypoint.sys, "stdin", streams.stdin),
            mock.patch.object(entrypoint.sys, "stdout", streams.stdout),
            mock.patch.dict(entrypoint.os.environ, {}, clear=True),
        ):
            assert entrypoint._auto_detect_headless() is True

    @LINUX_ONLY
    def test_auto_headless_mode_on_linux_noninteractive_terminal(self) -> None:
        """Verify a non-interactive Linux terminal selects the headless UI."""
        non_interactive_streams = SimpleNamespace(
            stdin=SimpleNamespace(isatty=lambda: False),
            stdout=SimpleNamespace(isatty=lambda: True),
        )
        with (
            mock.patch.object(entrypoint.sys, "stdin", non_interactive_streams.stdin),
            mock.patch.object(
                entrypoint.sys,
                "stdout",
                non_interactive_streams.stdout,
            ),
            mock.patch.dict(entrypoint.os.environ, {"DISPLAY": ":0"}, clear=True),
        ):
            assert entrypoint._auto_detect_headless() is True

    @LINUX_ONLY
    def test_auto_headless_mode_falls_back_to_textual_on_detection_failure(
        self,
    ) -> None:
        """Verify detection failures preserve the normal UI attempt."""
        broken_stream = SimpleNamespace(
            isatty=mock.Mock(side_effect=OSError("terminal unavailable"))
        )
        with (
            mock.patch.object(entrypoint.sys, "stdin", broken_stream),
            mock.patch.object(entrypoint.sys, "stdout", broken_stream),
        ):
            assert entrypoint._auto_detect_headless() is None

        runtime = SimpleNamespace(
            config_value=lambda _config, _key: None,
            env_bool=lambda _name, fallback: fallback,
            config_bool=mock.Mock(),
        )
        with (
            mock.patch.dict(entrypoint.os.environ, {}, clear=True),
            mock.patch.object(entrypoint, "_auto_detect_headless", return_value=None),
        ):
            assert (
                entrypoint._resolve_headless_mode(runtime, {"headless": None}) is False
            )
        runtime.config_bool.assert_not_called()

    @staticmethod
    def test_close_existing_processes_never_kills_current_process() -> None:
        """Verify launcher cleanup excludes itself and waits for the old process."""
        current = SimpleNamespace(pid=101, name=lambda: "python.exe")
        launcher = SimpleNamespace(pid=303, name=lambda: "celune.exe")
        existing = SimpleNamespace(
            pid=202,
            name=lambda: "CELUNE-BIN.EXE",
            kill=mock.Mock(),
            wait=mock.Mock(),
        )
        psutil = SimpleNamespace(
            process_iter=lambda: [existing, launcher, current],
            AccessDenied=PermissionError,
            NoSuchProcess=ProcessLookupError,
            ZombieProcess=RuntimeError,
            TimeoutExpired=TimeoutError,
        )
        runtime = SimpleNamespace(
            psutil=psutil,
            SelectMenu=mock.Mock(
                return_value=SimpleNamespace(start=mock.Mock(return_value=True))
            ),
        )

        with (
            mock.patch.object(entrypoint.os, "getpid", return_value=101),
            mock.patch.object(entrypoint.os, "getppid", return_value=303),
            mock.patch.dict(entrypoint.os.environ, {"CELUNE_LAUNCHER_PID": ""}),
        ):
            entrypoint._close_existing_celune_processes(runtime)

        existing.kill.assert_called_once_with()
        existing.wait.assert_called_once_with(timeout=5)
        runtime.SelectMenu.assert_called_once()

    @staticmethod
    def test_close_existing_processes_ignores_own_appimage_runtime() -> None:
        """Ignore the AppImage mount process for the image currently launching."""
        appimage_runtime = SimpleNamespace(
            pid=404,
            name=lambda: "Celune.AppImage",
            exe=lambda: "/home/user/Celune.AppImage",
        )
        launcher = SimpleNamespace(pid=303, name=lambda: "celune")
        current = SimpleNamespace(pid=101, name=lambda: "celune-bin")
        psutil = SimpleNamespace(
            process_iter=lambda: [appimage_runtime, launcher, current],
            AccessDenied=PermissionError,
            NoSuchProcess=ProcessLookupError,
            ZombieProcess=RuntimeError,
            TimeoutExpired=TimeoutError,
        )
        runtime = SimpleNamespace(
            psutil=psutil,
            SelectMenu=mock.Mock(),
        )

        with (
            mock.patch.object(entrypoint.os, "getpid", return_value=101),
            mock.patch.object(entrypoint.os, "getppid", return_value=303),
            mock.patch.dict(
                entrypoint.os.environ,
                {
                    "CELUNE_LAUNCHER_PID": "",
                    "APPIMAGE": "/home/user/Celune.AppImage",
                },
            ),
            mock.patch.object(
                entrypoint.os.path, "samefile", return_value=True
            ) as samefile,
        ):
            entrypoint._close_existing_celune_processes(runtime)

        samefile.assert_called_once_with(
            "/home/user/Celune.AppImage",
            "/home/user/Celune.AppImage",
        )
        runtime.SelectMenu.assert_not_called()

    def test_ui_test_runtime_is_loaded_without_test_suite_modules(self) -> None:
        """Use the production lightweight runtime instead of test-suite fixtures."""
        runtime = entrypoint._load_ui_test_runtime()

        assert runtime.Celune.__name__ == "UITestRuntime"
        assert runtime.ExitCodes is entrypoint.EXIT_CODES

    def test_main_reports_unsupported_python_before_loading_entrypoint(self) -> None:
        """Verify doctor on Python 3.11 exits cleanly before importing 3.12-only modules."""
        with (
            mock.patch.object(main.sys, "version_info", (3, 11, 9)),
            mock.patch.object(main, "_load_entrypoint_module") as load_entrypoint,
            contextlib.redirect_stdout(io.StringIO()) as stdout,
            pytest.raises(SystemExit) as exit_info,
        ):
            main.main(["celune", "doctor"])

        assert exit_info.value.code == 6
        load_entrypoint.assert_not_called()
        output = stdout.getvalue()
        assert "will not run on Python 3.11.9" in output
        assert "use at least Python 3.12" in output
        assert "doctor" in output

    def test_main_routes_doctor_without_starting_app(self) -> None:
        """Verify the doctor branch exits through `run_doctor` instead of `start()`."""
        with (
            mock.patch.object(
                entrypoint, "main", side_effect=SystemExit(7)
            ) as entry_main,
            pytest.raises(SystemExit) as exit_info,
        ):
            main.main(["celune", "doctor"])

        assert exit_info.value.code == 7
        entry_main.assert_called_once_with(["celune", "doctor"])

    def test_run_doctor_fix_invokes_repo_configuration(self) -> None:
        """Verify `--fix` executes the repository-local configure.py helper."""
        checks = [entrypoint.DoctorCheck("Python", True, "3.12.0")]

        with (
            mock.patch.object(entrypoint, "_doctor_checks", return_value=checks),
            mock.patch.object(entrypoint.subprocess, "run") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run.return_value.returncode = 0
            exit_code = entrypoint.run_doctor(["celune", "doctor", "--fix"])

        assert exit_code == 0
        run.assert_called_once_with(
            [str(entrypoint.doctor_running_python()), str(entrypoint.CONFIGURE_PATH)],
            cwd=entrypoint.PROJECT_ROOT,
            check=False,
        )

    @WINDOWS_ONLY
    def test_run_doctor_fix_uses_repo_venv_python_when_compiled(self) -> None:
        """Verify compiled doctor fixups use the repo virtualenv Python."""
        checks = [entrypoint.DoctorCheck("Python", True, "3.12.0")]

        with (
            mock.patch.object(entrypoint, "_doctor_checks", return_value=checks),
            mock.patch.object(entrypoint, "running_compiled", return_value=True),
            mock.patch.object(
                entrypoint,
                "_doctor_venv_python",
                return_value=Path("C:/repo/.venv/Scripts/python.exe"),
            ),
            mock.patch.object(entrypoint.subprocess, "run") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run.return_value.returncode = 0
            exit_code = entrypoint.run_doctor(["celune", "doctor", "--fix"])

        assert exit_code == 0

        run.assert_called_once()
        args, kwargs = run.call_args
        command = args[0]

        assert PureWindowsPath(command[0]) == PureWindowsPath(
            r"C:\repo\.venv\Scripts\python.exe"
        )
        assert command[1] == str(entrypoint.CONFIGURE_PATH)
        assert kwargs["cwd"] == entrypoint.PROJECT_ROOT
        assert not kwargs["check"]

    def test_run_doctor_rejects_unknown_args(self) -> None:
        """Verify unsupported doctor flags produce usage output and a CLI error code."""
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            exit_code = entrypoint.run_doctor(["celune", "doctor", "--mystery"])

        assert exit_code == entrypoint.EXIT_CODES.EXIT_UNKNOWN_ARGS.value
        assert "usage: celune doctor [--fix]" in stdout.getvalue()

    def test_run_doctor_returns_failure_when_required_checks_fail(self) -> None:
        """Verify failed doctor checks propagate a failing exit status."""
        checks = [
            entrypoint.DoctorCheck("Python", True, "3.12.0"),
            entrypoint.DoctorCheck("uv", False, "not found", hint="Install uv."),
        ]

        with (
            mock.patch.object(entrypoint, "_doctor_checks", return_value=checks),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            exit_code = entrypoint.run_doctor(["celune", "doctor"])

        assert exit_code == entrypoint.EXIT_CODES.EXIT_FAILURE.value
        output = stdout.getvalue()
        assert "[FAIL] uv: not found" in output
        assert "Summary:" in output

    def test_run_doctor_reports_warning_only_state(self) -> None:
        """Verify warning-only doctor results do not masquerade as a clean pass."""
        checks = [
            entrypoint.DoctorCheck(
                "Accelerator backend",
                False,
                "Detected non-NVIDIA CUDA compatibility mode.",
                severity="warning",
            )
        ]

        with (
            mock.patch.object(entrypoint, "_doctor_checks", return_value=checks),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            exit_code = entrypoint.run_doctor(["celune", "doctor"])

        assert exit_code == 0
        output = stdout.getvalue()
        assert "[WARN] Accelerator backend" in output
        assert "slower or unavailable" in output

    @WINDOWS_ONLY
    def test_doctor_checks_warn_when_running_outside_project_venv(self) -> None:
        """Verify doctor prefers the project virtual environment over system Python."""
        with (
            mock.patch.object(entrypoint.platform, "machine", return_value="AMD64"),
            mock.patch.object(
                entrypoint.platform, "python_version", return_value="3.13.11"
            ),
            mock.patch.object(
                entrypoint, "_display_version", return_value=("4.0.1", "")
            ),
            mock.patch.object(entrypoint, "_doctor_import", return_value=True),
            mock.patch.object(
                entrypoint, "_doctor_binary_path", return_value=Path("C:/bin/sox.exe")
            ),
            mock.patch.object(
                entrypoint,
                "_doctor_config_path",
                return_value=Path("C:/runtime/config.yaml"),
            ),
            mock.patch.object(entrypoint, "_doctor_torch_details", return_value=[]),
            mock.patch.object(entrypoint, "is_git_checkout", return_value=False),
            mock.patch.object(entrypoint.shutil, "which", return_value="C:/bin/uv.exe"),
            mock.patch.object(
                entrypoint,
                "_doctor_running_python",
                return_value=Path("C:/Python313/python.exe"),
            ),
            mock.patch.object(
                entrypoint,
                "_doctor_venv_python",
                return_value=Path("C:/repo/.venv/Scripts/python.exe"),
            ),
            mock.patch.object(entrypoint.Path, "exists", return_value=True),
        ):
            checks = entrypoint.doctor_checks()

        python_env = next(
            check for check in checks if check.label == "Python environment"
        )
        assert not python_env.ok
        assert python_env.severity == "warning"
        assert "system interpreter" in python_env.detail
        git_checkout = next(
            check
            for check in checks
            if check.label == entrypoint.string("cli.doctor_git_checkout")
        )
        assert not git_checkout.ok
        assert git_checkout.severity == "warning"
        assert git_checkout.hint == entrypoint.git_checkout_hint()

    def test_doctor_keeps_backend_packages_isolated_and_espeak_optional(self) -> None:
        """Verify worker dependencies stay isolated and eSpeak only warns."""
        checked_imports: list[str] = []
        backend_packages = {
            "faster_qwen3_tts",
            "pocket_tts",
            "dots_tts",
            "voxcpm",
        }

        def binary_path(binary_name: str) -> Optional[Path]:
            if binary_name == "espeak-ng":
                return None
            return Path("C:/bin/sox.exe")

        with (
            mock.patch.object(
                entrypoint,
                "_doctor_import",
                side_effect=lambda name: checked_imports.append(name) or False,
            ),
            mock.patch.object(
                entrypoint, "_doctor_binary_path", side_effect=binary_path
            ),
            mock.patch.object(
                entrypoint,
                "_doctor_config_path",
                return_value=Path("C:/runtime/config.yaml"),
            ),
            mock.patch.object(entrypoint, "_doctor_torch_details", return_value=[]),
            mock.patch.object(entrypoint, "is_git_checkout", return_value=True),
            mock.patch.object(entrypoint.shutil, "which", return_value="C:/bin/uv.exe"),
            mock.patch.object(entrypoint.Path, "exists", return_value=True),
        ):
            checks = entrypoint.doctor_checks()

        assert backend_packages.isdisjoint(checked_imports)
        espeak_check = next(
            check
            for check in checks
            if check.label == entrypoint.string("cli.doctor_espeak_label")
        )
        assert not espeak_check.ok
        assert espeak_check.severity == "warning"

    def test_doctor_torch_details_detects_zluda_and_runs_compute_test(self) -> None:
        """Verify doctor mirrors the app's ZLUDA warning and CUDA compute smoke test."""
        fake_torch = mock.Mock()
        fake_torch.__version__ = "2.7.0+cu128"
        fake_torch.version = mock.Mock(cuda="12.8", hip=None)
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.device_count.return_value = 1
        fake_torch.cuda.get_device_name.return_value = "AMD Radeon RX 7800 XT"
        fake_torch.cuda.get_device_capability.return_value = (8, 9)
        fake_torch.backends = mock.Mock()
        fake_torch.backends.mps.is_available.return_value = False

        with (
            mock.patch.object(entrypoint, "_doctor_import", return_value=True),
            mock.patch.object(entrypoint, "import_module", return_value=fake_torch),
            mock.patch.object(
                entrypoint, "_doctor_run_compute_test", return_value="cuda:0"
            ),
        ):
            checks = entrypoint.doctor_torch_details()

        by_label = {check.label: check for check in checks}
        assert by_label["Accelerator backend"].severity == "warning"
        assert "ZLUDA" in by_label["Accelerator backend"].detail
        assert by_label["CUDA compute test"].ok
        assert by_label["CUDA compute test"].detail == "Succeeded on cuda:0"

    @pytest.mark.parametrize(
        ("cuda_version", "expected_ok"),
        (("12.8", True), ("13.4", True), ("12.9", True)),
    )
    def test_doctor_accepts_runtime_supported_cuda_versions(
        self, cuda_version: str, expected_ok: bool
    ) -> None:
        """Verify doctor uses the versions supported by the core runtime."""
        fake_torch = mock.Mock()
        fake_torch.__version__ = "2.13.0+cu130"
        fake_torch.version = mock.Mock(cuda=cuda_version, hip=None)
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.device_count.return_value = 0
        fake_torch.backends = mock.Mock()

        with (
            mock.patch.object(entrypoint, "_doctor_import", return_value=True),
            mock.patch.object(entrypoint, "import_module", return_value=fake_torch),
            mock.patch.object(
                entrypoint, "_doctor_detect_backend", return_value=("CUDA", True)
            ),
        ):
            checks = entrypoint.doctor_torch_details()

        by_label = {check.label: check for check in checks}
        assert by_label["CUDA runtime"].ok is expected_ok
        assert "12.8 to 13.4" in (by_label["CUDA runtime"].hint or "")
