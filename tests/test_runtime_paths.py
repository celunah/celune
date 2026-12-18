# SPDX-License-Identifier: Apache-2.0
"""Tests for Celune runtime path handling."""

import os
import sys
import json
import shutil
import zipfile
import tempfile
import threading
import subprocess
from pathlib import Path
from unittest import mock
from types import ModuleType
from typing import Optional, cast
from collections.abc import Iterator

import yaml
import pytest
from textual.widgets import RichLog

from celune.paths import (
    outputs_dir,
    app_data_dir,
    audition_drafts_dir,
    project_root,
    runtime_root,
    voices_data_dir,
    persona_data_dir,
    running_compiled,
    runtime_data_dir,
    ensure_config_path,
    default_config_path,
    extensions_data_dir,
    huggingface_home_dir,
    huggingface_progress,
    migrate_legacy_app_data,
    backend_environments_dir,
    huggingface_hub_cache_dir,
    configure_temp_environment,
    configure_huggingface_runtime,
    configure_huggingface_cache_environment,
)
from celune.utils import discard, format_error
from celune.ui.app import CeluneUI, UILogMessage
from celune.cevoice import bundled_voices_dir, default_bundle_path
from celune.constants import APP_SLUG
from celune.persona.memory import default_memory_dir

from .platform import LINUX_ONLY, WINDOWS_ONLY


class TestRuntimePath:
    """Verify runtime files are written into the user data directory."""

    def test_format_error_uses_log_level_detail_tiers(self) -> None:
        """Verify info is concise, verbose shows the message, and debug traces."""
        error = RuntimeError("tiered failure")

        assert format_error(error, log_level="info") == ""
        assert format_error(error, log_level="verbose") == "tiered failure"

        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / f"{APP_SLUG}_traceback.txt"
            with mock.patch("celune.utils.traceback_path", return_value=trace_path):
                output = format_error(error, log_level="debug")

            assert "RuntimeError: tiered failure" in output
            assert trace_path.exists()

    @pytest.fixture(autouse=True)
    def _pytest_setup_and_teardown(self) -> Iterator[None]:
        yield
        CeluneUI._instance = None

    def test_portable_data_directory_is_relative_to_runtime_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Portable builds keep mutable app data beside the runtime."""
        monkeypatch.setattr("celune.paths.runtime_root", lambda: tmp_path)
        monkeypatch.delenv("CELUNE_PORTABLE", raising=False)
        (tmp_path / "celune.portable").touch()

        assert app_data_dir() == tmp_path / "data"
        assert outputs_dir() == tmp_path / "data" / "outputs"

    def test_portable_environment_override_selects_runtime_data(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The portable environment flag selects a writable runtime data tree."""
        monkeypatch.setattr("celune.paths.runtime_root", lambda: tmp_path)
        monkeypatch.setenv("CELUNE_PORTABLE", "yes")

        assert app_data_dir() == tmp_path / "data"

    def test_distribution_paths_do_not_follow_the_git_checkout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bundled defaults follow the running distribution root."""
        monkeypatch.setattr("celune.paths.runtime_root", lambda: tmp_path)

        assert default_config_path() == tmp_path / "default_config.yaml"

    def test_runtime_root_follows_compiled_executable_not_repo_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Compiled runtime resources resolve beside the executable."""
        fake_main = type("CompiledMain", (), {"__compiled__": True})()
        executable = tmp_path / "portable" / "celune.exe"
        monkeypatch.setattr("sys.argv", [str(executable)])
        monkeypatch.setitem(sys.modules, "__main__", fake_main)

        assert runtime_root() == executable.parent

    def test_compiled_runtime_root_follows_bundle_markers_from_nested_bin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nested compiled runtimes resolve bundled resources from the AppDir root."""
        bundle_root = tmp_path / "Celune.AppDir"
        (bundle_root / "celune").mkdir(parents=True)
        (bundle_root / "default_config.yaml").touch()
        (bundle_root / "pyproject.toml").touch()
        executable = bundle_root / "usr" / "bin" / "celune-bin"
        executable.parent.mkdir(parents=True)
        executable.touch()

        fake_main = type("CompiledMain", (), {"__compiled__": True})()
        monkeypatch.setattr("sys.argv", [str(executable)])
        monkeypatch.setitem(sys.modules, "__main__", fake_main)

        assert runtime_root() == bundle_root
        assert project_root() == bundle_root
        assert default_config_path() == bundle_root / "default_config.yaml"

    def test_extracted_runtime_imports_its_packaged_worker_outside_checkout(
        self, tmp_path: Path
    ) -> None:
        """An extracted runtime resolves resources and CEDTS without the checkout."""
        source_root = project_root()
        staging = tmp_path / "staging"
        staging.mkdir()
        shutil.copytree(
            source_root / "celune",
            staging / "celune",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(source_root / "voices", staging / "voices")
        shutil.copytree(source_root / "resources", staging / "resources")
        for filename in (
            "default_config.yaml",
            "configure.py",
            "main.py",
            "pyproject.toml",
            "uv.lock",
        ):
            shutil.copy2(source_root / filename, staging / filename)
        (staging / "celune.portable").touch()

        archive_path = tmp_path / "release.zip"
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in staging.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(staging))

        extracted = tmp_path / "extracted"
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(extracted)
        outside_checkout = tmp_path / "outside-checkout"
        outside_checkout.mkdir()
        script = """
import json
from pathlib import Path
import celune
from celune.cedts import bootstrap
from celune.paths import app_data_dir, default_config_path, runtime_root

root = runtime_root()
assert Path(celune.__file__).resolve().is_relative_to(root)
print(json.dumps({
    "runtime": str(root),
    "data": str(app_data_dir()),
    "config": str(default_config_path()),
    "worker": str(Path(bootstrap.__file__).resolve()),
}))
"""
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(extracted)
        environment["PYTHONNOUSERSITE"] = "1"
        environment.pop("CELUNE_PORTABLE", None)
        process = subprocess.run(
            [sys.executable, "-c", script],
            cwd=outside_checkout,
            env=environment,
            capture_output=True,
            check=True,
            text=True,
        )
        paths = json.loads(process.stdout)

        assert Path(paths["runtime"]) == extracted
        assert Path(paths["data"]) == extracted / "data"
        assert Path(paths["config"]) == extracted / "default_config.yaml"
        assert Path(paths["worker"]) == extracted / "celune" / "cedts" / "bootstrap.py"

    def test_default_memory_dir_uses_persona_runtime_directory(self) -> None:
        """Verify Persona memory defaults to the shared character app-data path."""
        expected = Path("C:/runtime-data/persona")

        with mock.patch(
            "celune.persona.memory.persona_data_dir", return_value=expected
        ):
            assert default_memory_dir() == expected

    def test_persona_data_dir_uses_runtime_persona_directory(self) -> None:
        """Verify Persona character data lives below the shared app-data directory."""
        expected = Path("C:/runtime-data/persona")

        with mock.patch("celune.paths.user_data_dir", return_value="C:/runtime-data"):
            assert persona_data_dir() == expected

    def test_extensions_data_dir_uses_portable_data_directory(self) -> None:
        """Keep user extensions under the active Celune data root."""
        expected = Path("C:/runtime-data/extensions")

        with mock.patch("celune.paths.user_data_dir", return_value="C:/runtime-data"):
            assert extensions_data_dir() == expected

    def test_voices_data_dir_uses_runtime_voice_pack_directory(self) -> None:
        """Verify voice packs use a sibling directory in Celune's app data."""
        expected = Path("C:/runtime-data/voices")

        with mock.patch("celune.paths.user_data_dir", return_value="C:/runtime-data"):
            assert voices_data_dir() == expected

    def test_audition_drafts_use_a_dedicated_app_data_directory(self) -> None:
        """Keep voice-design drafts separate from installed voice packs."""
        expected_root = Path("C:/runtime-data")

        with mock.patch("celune.paths.user_data_dir", return_value=str(expected_root)):
            assert audition_drafts_dir() == expected_root / "audition" / "drafts"

    def test_audition_drafts_dir_creates_its_nested_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Create the dedicated Audition draft storage path on demand."""

        def app_data_root(create: bool = False) -> Path:
            """Stand in for Celune app data without writing outside the test."""
            del create
            return tmp_path

        monkeypatch.setattr("celune.paths.app_data_dir", app_data_root)

        path = audition_drafts_dir(create=True)

        assert path == tmp_path / "audition" / "drafts"
        assert path.is_dir()

    def test_runtime_and_environment_dirs_use_organized_app_data_paths(self) -> None:
        """Verify loose runtime data and backend environments use dedicated folders."""
        expected_root = Path("C:/runtime-data")

        with mock.patch("celune.paths.user_data_dir", return_value="C:/runtime-data"):
            assert runtime_data_dir() == expected_root / "runtime"
            assert backend_environments_dir() == expected_root / "environments"

    def test_migrate_legacy_app_data_moves_existing_directories(self) -> None:
        """Verify legacy loose data is moved without overwriting new data."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            legacy_directories = {
                "backends": ("mini", "environment-marker.txt"),
            }
            for name, parts in legacy_directories.items():
                path = root / name / Path(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name, encoding="utf-8")

            with mock.patch("celune.paths.user_data_dir", return_value=temp_dir):
                migrate_legacy_app_data()
                migrate_legacy_app_data()

            assert (
                root / "environments" / "mini" / "environment-marker.txt"
            ).read_text(encoding="utf-8") == "backends"

    def test_huggingface_cache_dirs_live_in_runtime_data(self) -> None:
        """Verify Celune's default Hugging Face caches live under user data."""
        expected_root = Path("C:/runtime-data")

        with mock.patch("celune.paths.user_data_dir", return_value=str(expected_root)):
            assert huggingface_home_dir() == expected_root / "huggingface"
            assert huggingface_hub_cache_dir() == expected_root / "huggingface" / "hub"

    def test_huggingface_cache_environment_defaults_to_runtime_data(self) -> None:
        """Verify Celune points Hugging Face caches at the runtime data directory."""
        expected_root = Path("C:/runtime-data")

        with (
            mock.patch("celune.paths.user_data_dir", return_value=str(expected_root)),
            mock.patch("celune.paths.running_compiled", return_value=True),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            configure_huggingface_cache_environment()

            assert os.environ["HF_HOME"] == str(expected_root / "huggingface")
            assert os.environ["HF_HUB_CACHE"] == str(
                expected_root / "huggingface" / "hub"
            )

    def test_temp_environment_uses_the_celune_temp_directory(self) -> None:
        """Route Python's temp APIs and child-process environment to app data."""
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "temp"
            with (
                mock.patch("celune.paths.user_data_dir", return_value=directory),
                mock.patch.dict(
                    os.environ,
                    {
                        "TMPDIR": "system-temp",
                        "TEMP": "system-temp",
                        "TMP": "system-temp",
                    },
                    clear=True,
                ),
                mock.patch.object(tempfile, "tempdir", None),
            ):
                configure_temp_environment()

                assert tempfile.gettempdir() == str(expected)
                assert all(
                    os.environ[name] == str(expected)
                    for name in ("TMPDIR", "TEMP", "TMP")
                )
                assert expected.is_dir()

    def test_huggingface_cache_environment_respects_existing_overrides(self) -> None:
        """Verify explicit cache env vars are preserved."""
        existing = {
            "HF_HOME": "X:/hf-home",
            "HF_HUB_CACHE": "X:/hf-hub",
        }

        with (
            mock.patch("celune.paths.running_compiled", return_value=True),
            mock.patch.dict(os.environ, existing.copy(), clear=True),
        ):
            configure_huggingface_cache_environment()
            assert os.environ["HF_HOME"] == existing["HF_HOME"]
            assert os.environ["HF_HUB_CACHE"] == existing["HF_HUB_CACHE"]

    def test_huggingface_cache_environment_defaults_to_runtime_data_in_source_tree(
        self,
    ) -> None:
        """Verify source-tree runs use Celune's Hugging Face cache defaults."""
        with (
            mock.patch("celune.paths.user_data_dir", return_value="C:/runtime-data"),
            mock.patch("celune.paths.running_compiled", return_value=False),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            configure_huggingface_cache_environment()
            assert os.environ["HF_HOME"] == str(Path("C:/runtime-data/huggingface"))
            assert os.environ["HF_HUB_CACHE"] == str(
                Path("C:/runtime-data/huggingface/hub")
            )

    def test_huggingface_cache_environment_keeps_celune_defaults_in_source_tree(
        self,
    ) -> None:
        """Verify source-tree runs do not discard Celune-owned cache defaults."""
        expected_root = Path("C:/runtime-data")

        with (
            mock.patch("celune.paths.user_data_dir", return_value=str(expected_root)),
            mock.patch("celune.paths.running_compiled", return_value=False),
            mock.patch.dict(
                os.environ,
                {
                    "HF_HOME": str(expected_root / "huggingface"),
                    "HF_HUB_CACHE": str(expected_root / "huggingface" / "hub"),
                },
                clear=True,
            ),
        ):
            configure_huggingface_cache_environment()
            assert os.environ["HF_HOME"] == str(expected_root / "huggingface")
            assert os.environ["HF_HUB_CACHE"] == str(
                expected_root / "huggingface" / "hub"
            )

    def test_huggingface_cache_environment_keeps_non_celune_overrides(
        self,
    ) -> None:
        """Verify source-tree runs preserve unrelated explicit Hugging Face overrides."""
        existing = {
            "HF_HOME": "X:/hf-home",
            "HF_HUB_CACHE": "X:/hf-hub",
        }

        with (
            mock.patch("celune.paths.running_compiled", return_value=False),
            mock.patch.dict(os.environ, existing.copy(), clear=True),
        ):
            configure_huggingface_cache_environment()
            assert os.environ["HF_HOME"] == existing["HF_HOME"]
            assert os.environ["HF_HUB_CACHE"] == existing["HF_HUB_CACHE"]

    def test_huggingface_runtime_disables_global_progress_bars(self) -> None:
        """Verify Celune suppresses Hugging Face progress bars without muting logs."""
        with (
            mock.patch(
                "transformers.utils.logging.disable_progress_bar"
            ) as disable_transformers,
            mock.patch("huggingface_hub.utils.disable_progress_bars") as disable_hub,
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            configure_huggingface_runtime()
            assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"

        disable_transformers.assert_called_once_with()
        disable_hub.assert_called_once_with()

    def test_huggingface_progress_forwards_disabled_transfer_updates(self) -> None:
        """Verify quiet Hugging Face bars still update Celune's progress callback."""
        # noinspection PyProtectedMember
        import importlib

        from huggingface_hub import file_download, _snapshot_download

        callback = mock.Mock()
        progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
        previous_tqdm = progress_module.__dict__["tqdm"]
        previous_hf_tqdm = _snapshot_download.hf_tqdm
        with huggingface_progress(callback):
            with file_download._get_progress_bar_context(
                total=100,
                initial=0,
                desc="model.safetensors",
                log_level=0,
                name="huggingface_hub.http_get",
            ) as progress_bar:
                progress_bar.update(25)
            aggregate_bar = _snapshot_download.hf_tqdm(
                total=200,
                initial=0,
                desc="aggregate",
                disable=True,
                name="huggingface_hub.snapshot_download.transfer",
            )
            aggregate_bar.update(50)
            aggregate_bar.close()
            unrelated_bar = _snapshot_download.hf_tqdm(
                total=3,
                initial=0,
                desc="Fetching 3 files",
                disable=True,
                name="huggingface_hub.snapshot_download",
            )
            unrelated_bar.update(2)
            unrelated_bar.close()

        assert progress_module.__dict__["tqdm"] is previous_tqdm
        assert _snapshot_download.hf_tqdm is previous_hf_tqdm
        callback.assert_any_call(25.0, 100.0)
        callback.assert_any_call(50.0, 200.0)

    def test_huggingface_progress_aggregates_concurrent_file_bars(self) -> None:
        """Combine parallel file transfers into one monotonic byte count."""
        import importlib

        callback = mock.Mock()
        progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
        with huggingface_progress(callback):
            first_bar = progress_module.tqdm(
                total=100,
                initial=0,
                desc="first.safetensors",
                disable=True,
                name="huggingface_hub.http_get",
            )
            second_bar = progress_module.tqdm(
                total=200,
                initial=0,
                desc="second.safetensors",
                disable=True,
                name="huggingface_hub.http_get",
            )
            first_bar.update(25)
            second_bar.update(50)
            first_bar.close()
            second_bar.close()

        callback.assert_any_call(75.0, 300.0)

    def test_huggingface_progress_forwards_generic_tqdm_bars(self) -> None:
        """Forward generic tqdm progress without library-specific integration."""
        from io import StringIO

        from tqdm.std import tqdm

        callback = mock.Mock()
        with huggingface_progress(callback):
            progress_bar = tqdm(
                total=100,
                initial=0,
                desc="generic model loading",
                disable=False,
                file=StringIO(),
            )
            progress_bar.update(25)
            progress_bar.close()

        callback.assert_any_call(25.0, 100.0)

    def test_huggingface_progress_keeps_one_generic_bar_primary(self) -> None:
        """Keep concurrent generic bars from making progress jump between totals."""
        from io import StringIO

        from tqdm.std import tqdm

        callback = mock.Mock()
        with huggingface_progress(callback):
            first_bar = tqdm(total=100, initial=0, disable=False, file=StringIO())
            second_bar = tqdm(total=1000, initial=0, disable=False, file=StringIO())
            first_bar.update(25)
            second_bar.update(500)

            assert mock.call(500.0, 1000.0) not in callback.call_args_list
            first_bar.close()

            callback.assert_any_call(500.0, 1000.0)
            second_bar.close()

    def test_huggingface_progress_resumes_generic_bars_after_transfers_close(
        self,
    ) -> None:
        """Resume generic progress after active Hub transfers have closed."""
        import importlib
        from io import StringIO

        from tqdm.std import tqdm

        callback = mock.Mock()
        progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
        with huggingface_progress(callback):
            transfer_bar = progress_module.tqdm(
                total=100,
                initial=0,
                desc="transfer.safetensors",
                disable=True,
                name="huggingface_hub.http_get",
            )
            generic_bar = tqdm(
                total=1000,
                initial=0,
                disable=False,
                file=StringIO(),
            )
            generic_bar.update(500)
            assert mock.call(500.0, 1000.0) not in callback.call_args_list

            transfer_bar.update(100)
            transfer_bar.close()
            generic_bar.update(1)
            generic_bar.close()

        callback.assert_any_call(501.0, 1000.0)

    def test_huggingface_progress_removes_closed_generic_primary_during_transfer(
        self,
    ) -> None:
        """Do not leave a closed generic primary blocking later progress bars."""
        import importlib
        from io import StringIO

        from tqdm.std import tqdm

        callback = mock.Mock()
        progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
        with huggingface_progress(callback):
            generic_bar = tqdm(
                total=1000,
                initial=0,
                disable=False,
                file=StringIO(),
            )
            transfer_bar = progress_module.tqdm(
                total=100,
                initial=0,
                desc="transfer.safetensors",
                disable=True,
                name="huggingface_hub.http_get",
            )
            generic_bar.close()
            transfer_bar.update(100)
            transfer_bar.close()

            resumed_bar = tqdm(
                total=20,
                initial=0,
                disable=False,
                file=StringIO(),
            )
            resumed_bar.update(10)
            resumed_bar.close()

        callback.assert_any_call(10.0, 20.0)

    def test_huggingface_progress_routes_overlapping_scopes_to_their_callbacks(
        self,
    ) -> None:
        """Keep overlapping Hub operations bound to their own progress receiver."""
        import importlib

        callbacks = (mock.Mock(), mock.Mock())
        barrier = threading.Barrier(2)

        def download(callback: mock.Mock, progress: float) -> None:
            progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
            with huggingface_progress(callback):
                progress_bar = progress_module.tqdm(
                    total=100,
                    initial=0,
                    desc="model.safetensors",
                    disable=True,
                    name="huggingface_hub.http_get",
                )
                barrier.wait(timeout=2)
                progress_bar.update(progress)
                progress_bar.close()

        threads = tuple(
            threading.Thread(target=download, args=(callback, progress))
            for callback, progress in zip(callbacks, (10.0, 20.0), strict=True)
        )
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)

        assert all(not thread.is_alive() for thread in threads)
        callbacks[0].assert_any_call(10.0, 100.0)
        callbacks[1].assert_any_call(20.0, 100.0)
        assert mock.call(20.0, 100.0) not in callbacks[0].call_args_list
        assert mock.call(10.0, 100.0) not in callbacks[1].call_args_list

    def test_format_error_writes_traceback_to_runtime_directory(self) -> None:
        """Verify developer tracebacks are saved via the runtime path helper.

        Raises:
            RuntimeError: An exception was raised for testing purposes and caught afterward.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / f"{APP_SLUG}_traceback.txt"

            try:
                raise RuntimeError("boom")
            except RuntimeError as exc:
                with mock.patch("celune.utils.traceback_path", return_value=trace_path):
                    output = format_error(exc, log_level="debug")

                assert "RuntimeError: boom" in output
                assert trace_path.exists()
                assert "RuntimeError: boom" in trace_path.read_text(encoding="utf-8")

    def test_format_error_keeps_traceback_after_exception_handler_returns(self) -> None:
        """Verify deferred UI error formatting does not report a blank traceback.

        Raises:
            RuntimeError: Raised by the test to verify deferred traceback formatting.
        """
        captured: Optional[RuntimeError] = None
        discard(captured)
        try:
            raise RuntimeError("deferred boom")
        except RuntimeError as exc:
            captured = exc

        if captured is None:
            pytest.fail("The test exception was not captured")

        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / f"{APP_SLUG}_traceback.txt"
            with mock.patch("celune.utils.traceback_path", return_value=trace_path):
                output = format_error(captured, log_level="debug")

        assert "RuntimeError: deferred boom" in output
        assert "NoneType: None" not in output

    def test_safe_log_persists_main_window_copy(self) -> None:
        """Verify UI log messages are mirrored into the runtime log file."""
        ui = CeluneUI()
        ui.logs = cast(RichLog, None)
        ui._log_file_initialized = False

        with tempfile.TemporaryDirectory() as temp_dir:
            ui._log_file_path = Path(temp_dir) / f"{APP_SLUG}.log"

            ui.safe_log("Hello from Celune")
            ui.safe_log("Something odd happened", "warning")

            persisted = ui._log_file_path.read_text(encoding="utf-8")

        assert "[INFO] Hello from Celune" in persisted
        assert "[WARNING] Something odd happened" in persisted

    def test_safe_log_from_worker_posts_without_waiting_for_ui_thread(self) -> None:
        """Verify background logging queues a message without a synchronous UI callback."""
        ui = CeluneUI()
        ui.logs = cast(RichLog, mock.Mock())
        ui._persist_log_entry = mock.Mock()
        ui.post_message = mock.Mock()
        ui.call_from_thread = mock.Mock()

        worker = threading.Thread(target=ui.safe_log, args=("worker log",))
        worker.start()
        worker.join(timeout=1.0)

        assert not worker.is_alive()
        ui.post_message.assert_called_once()
        ui.call_from_thread.assert_not_called()
        message = ui.post_message.call_args.args[0]
        assert isinstance(message, UILogMessage)
        assert message.message == "worker log"
        assert UILogMessage.handler_name == "on_uilog_message"

    def test_ensure_config_path_prefers_legacy_repo_config(self) -> None:
        """Verify first-run config creation prefers the historical repo-root config."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            runtime_config = temp_root / "user-data" / "config.yaml"
            legacy_config = temp_root / "config.yaml"
            bundled_default = temp_root / "default_config.yaml"

            legacy_payload = {"headless": True, "theme": "light", "dev": False}
            bundled_payload = {"headless": False, "theme": "dark", "dev": False}
            legacy_config.write_text(yaml.safe_dump(legacy_payload), encoding="utf-8")
            bundled_default.write_text(
                yaml.safe_dump(bundled_payload),
                encoding="utf-8",
            )

            created_path, was_created = ensure_config_path(
                active_path=runtime_config,
                default_path=bundled_default,
                legacy_path=legacy_config,
            )

            saved = yaml.safe_load(created_path.read_text(encoding="utf-8"))
            assert was_created
            assert saved["theme"] == "light"
            assert saved["headless"]

    def test_running_compiled_detects_compiled_main_module(self) -> None:
        """Verify compiled-mode detection checks the active main module."""

        class CompiledMainModule(ModuleType):
            """Represent a compiled main module for runtime detection."""

            __compiled__: bool

        main_module = CompiledMainModule("__main__")
        main_module.__compiled__ = True
        with mock.patch.dict(sys.modules, {"__main__": main_module}):
            assert running_compiled()

    @staticmethod
    def _assert_compiled_project_root_and_bundled_paths(
        expected_root: Path, executable: Path
    ) -> None:
        """Verify bundled files resolve beside a compiled executable."""
        fake_main = type("CompiledMain", (), {"__compiled__": True})()

        with (
            mock.patch.dict(sys.modules, {"__main__": fake_main}),
            mock.patch.object(sys, "argv", [str(executable)]),
            mock.patch(
                "celune.cevoice.base.voices_data_dir",
                return_value=Path("C:/runtime-data/voices"),
            ),
        ):
            assert project_root() == expected_root
            assert default_bundle_path() == Path("C:/runtime-data/voices/poc2.cevoice")
            assert bundled_voices_dir() == Path("C:/runtime-data/voices")

    @WINDOWS_ONLY
    def test_compiled_project_root_and_bundled_paths_follow_executable_on_windows(
        self,
    ) -> None:
        """Verify Windows bundled files resolve beside the compiled executable."""
        self._assert_compiled_project_root_and_bundled_paths(
            Path("C:/Apps/Celune"),
            Path("C:/Apps/Celune/celune.exe"),
        )

    @LINUX_ONLY
    def test_compiled_project_root_and_bundled_paths_follow_executable_on_linux(
        self,
    ) -> None:
        """Verify Linux bundled files resolve beside the compiled executable."""
        self._assert_compiled_project_root_and_bundled_paths(
            Path("/Apps/Celune"),
            Path("/Apps/Celune/celune"),
        )

    @staticmethod
    def _assert_compiled_project_root_from_bin(
        expected_root: Path, executable: Path
    ) -> None:
        """Verify a compiled launch from bin/ resolves the repository root."""
        fake_main = type("CompiledMain", (), {"__compiled__": True})()

        def fake_exists(path: Path) -> bool:
            normalized = str(path).replace("\\", "/")
            return normalized in {
                str(expected_root / "celune").replace("\\", "/"),
                str(expected_root / "default_config.yaml").replace("\\", "/"),
                str(expected_root / "pyproject.toml").replace("\\", "/"),
            }

        with (
            mock.patch.dict(sys.modules, {"__main__": fake_main}),
            mock.patch.object(sys, "argv", [str(executable)]),
            mock.patch.object(Path, "exists", fake_exists),
            mock.patch(
                "celune.cevoice.base.voices_data_dir",
                return_value=Path("C:/runtime-data/voices"),
            ),
        ):
            assert project_root() == expected_root
            assert default_bundle_path() == Path("C:/runtime-data/voices/poc2.cevoice")

    @WINDOWS_ONLY
    def test_compiled_project_root_uses_repo_parent_from_bin_on_windows(self) -> None:
        """Verify Windows compiled launches from bin/ resolve the repository root."""
        self._assert_compiled_project_root_from_bin(
            Path("C:/repo"),
            Path("C:/repo/bin/celune.exe"),
        )

    @LINUX_ONLY
    def test_compiled_project_root_uses_repo_parent_from_bin_on_linux(self) -> None:
        """Verify Linux compiled launches from bin/ resolve the repository root."""
        self._assert_compiled_project_root_from_bin(
            Path("/repo"),
            Path("/repo/bin/celune"),
        )
