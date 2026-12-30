# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint helpers."""

import os
import re
import sys
import time
import shutil
import datetime
import platform
import warnings
import contextlib
import subprocess
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Literal, NoReturn, Optional, cast
from pathlib import Path, PurePosixPath, PureWindowsPath
from importlib import util, import_module
from dataclasses import dataclass
from collections.abc import Callable

from celune import REVISION, __tagline__, __version__
from celune.vcs import is_git_checkout, git_checkout_hint
from celune.i18n import string
from celune.paths import (
    project_root,
    runtime_root,
    running_compiled,
    migrate_legacy_app_data,
    configure_huggingface_runtime,
)
from celune.config import config_log_level, normalize_log_level
from celune.terminal import set_terminal_status
from celune.constants import (
    APP_NAME,
    APP_SLUG,
    NVIDIA_DEVICE_KEYWORDS,
    SUPPORTED_CUDA_VERSIONS,
    ExitCodes,
)
from celune.exceptions import CEVoiceDependencyUnavailableError
from celune.typing.common import Config

if TYPE_CHECKING:
    from celune.celune import Celune
    from celune.cevoice import CEVoice


def _env_flag(name: str) -> bool:
    """Interpret common truthy environment variable values."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "on", "yes", "enabled"}


def _auto_detect_headless() -> Optional[bool]:
    """Detect whether a nullable headless setting should use the headless UI.

    Returns:
        Optional[bool]: ``True`` for a non-interactive or non-desktop Linux
            session, ``False`` for Windows or a desktop Linux session, or
            ``None`` when the environment cannot be inspected reliably.
    """
    try:
        system_name = platform.system()
        if system_name == "Windows":
            return False
        if system_name != "Linux":
            return None

        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return True

        desktop_variables = (
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XDG_CURRENT_DESKTOP",
            "DESKTOP_SESSION",
            "XDG_SESSION_DESKTOP",
        )
        if any(os.environ.get(name, "").strip() for name in desktop_variables):
            return False

        session_type = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()
        return session_type not in {"x11", "wayland"}
    except (AttributeError, OSError, ValueError):
        return None


def _resolve_headless_mode(runtime: SimpleNamespace, config: Config) -> bool:
    """Resolve explicit headless settings and nullable auto-detection."""
    if os.getenv("CELUNE_HEADLESS") is not None:
        return runtime.env_bool("CELUNE_HEADLESS", False)

    configured_headless = runtime.config_value(config, "headless")
    if configured_headless is None:
        detected_headless = _auto_detect_headless()
        return detected_headless if detected_headless is not None else False

    return runtime.config_bool(config, "CELUNE_HEADLESS", "headless")


def _warn_on_celine_day(
    runtime: SimpleNamespace,
    date: datetime.datetime,
) -> None:
    """Warn that today is a Celine name day without interrupting startup."""
    if runtime.has_name_day("Celine", date):
        print(string("cli.celine_day_warning"))


def _stdin_is_piped() -> bool:
    """Return whether standard input is available for a one-shot request."""
    try:
        return not sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        return False


def _check_torch() -> tuple[bool, Optional[tuple[int, int]]]:
    try:
        import torch

        cuda = torch.version.cuda

        if cuda is None:
            return False, None

        major, minor = map(int, cuda.split(".", maxsplit=1))
        return (major, minor) in {
            (12, 8),
            (13, 0),
            (13, 2),
            (13, 4),
        }, (major, minor)
    except ModuleNotFoundError:
        return False, (-1, -1)


# refer to the app configuration for details on these parameters
INITIAL_LOG_LEVEL = normalize_log_level(os.getenv("CELUNE_LOG_LEVEL", "info"))
INITIAL_HEADLESS = _env_flag("CELUNE_HEADLESS")
INITIAL_BACKEND = os.getenv("CELUNE_BACKEND")
_INITIAL_BACKEND_LABEL_KEYS = {
    "mini": "cli.backend_mini",
    "qwen3": "cli.backend_qwen3",
    "fireredtts3": "cli.backend_fireredtts3",
    "dotstts": "cli.backend_dotstts",
    "voxcpm2": "cli.backend_voxcpm2",
    "ming3": "cli.backend_ming3",
    "zonos3": "cli.backend_zonos3",
    "soulxsinger": "cli.backend_soulxsinger",
}

# these parameters are used by the app CLI and its commands, e.g. 'celune doctor'
LAUNCHED_VIA_LAUNCHER = _env_flag("CELUNE_LAUNCHER")
SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = project_root()
CONFIGURE_PATH = PROJECT_ROOT / "configure.py"
DEFAULT_CONFIG_PATH = runtime_root() / "default_config.yaml"
SCRIPT_NAME = "main.py"
EXIT_CODES = ExitCodes
_RUNTIME: Optional[SimpleNamespace] = None
_FORCE_STARTUP_DIAGNOSTICS = False
_STARTUP_DIAGNOSTICS: list[str] = []
_STARTUP_DIAGNOSTIC_SINK: Optional[Callable[[str], None]] = None
_CELUNE_PROCESS_NAMES = frozenset(
    {"celune", "celune-bin", "celune-bin.exe", "celune.appimage", "celune.exe"}
)


def _load_ui_test_runtime() -> SimpleNamespace:
    """Load only the runtime boundary needed to render the UI test screen."""
    from celune.test import UITestRuntime

    return SimpleNamespace(Celune=UITestRuntime, ExitCodes=ExitCodes)


def _load_test_runtime_config(runtime: SimpleNamespace) -> tuple[Config, Optional[str]]:
    """Load the user's runtime config without enabling normal services."""
    active_config_path, created_config = runtime.ensure_config_path(
        active_path=runtime.config_path(create_parent=True),
        default_path=runtime.default_config_path(),
    )
    if created_config:
        print(string("cli.config_created", app_name=APP_NAME))

    with open(active_config_path, encoding="utf-8") as cfg:
        config = runtime.yaml.safe_load(cfg)
    with open(runtime.default_config_path(), encoding="utf-8") as cfg:
        defaults = runtime.yaml.safe_load(cfg)

    if not isinstance(config, dict):
        config = {}
    if not isinstance(defaults, dict):
        defaults = {}
    merged, _ = runtime.merge_missing_defaults(config, defaults)
    merged["mode"] = "agent"
    configured_backend = INITIAL_BACKEND or runtime.config_value(merged, "backend")
    backend = configured_backend if isinstance(configured_backend, str) else None
    return merged, backend


def _startup_diagnostics_enabled(force: bool = False) -> bool:
    """Return whether pre-UI startup diagnostics should be printed."""
    return (
        force
        or _FORCE_STARTUP_DIAGNOSTICS
        or INITIAL_LOG_LEVEL != "info"
        or _env_flag("CELUNE_BOOT_DIAGNOSTICS")
    )


def _print_startup_diagnostic(message: str, force: bool = False) -> None:
    """Queue or forward one early-startup diagnostic line.

    Args:
        message: Diagnostic text to display during startup.
        force: Whether to include the diagnostic regardless of log level.
    """
    if not _startup_diagnostics_enabled(force=force):
        return

    _STARTUP_DIAGNOSTICS.append(message)
    if _STARTUP_DIAGNOSTIC_SINK is not None:
        _STARTUP_DIAGNOSTIC_SINK(message)


def _flush_startup_diagnostics(
    log_callback: Optional[Callable[[str], None]] = None,
) -> None:
    """Flush queued startup diagnostics to logging or plain console output."""
    for message in _STARTUP_DIAGNOSTICS:
        if log_callback is not None:
            log_callback(message)
        else:
            print(f"[startup] {message}", flush=True)
    _STARTUP_DIAGNOSTICS.clear()


def _report_startup_progress(message: str) -> None:
    """Deliver live startup progress to the active UI or headless console."""
    if _STARTUP_DIAGNOSTIC_SINK is not None:
        _STARTUP_DIAGNOSTIC_SINK(message)
    else:
        print(message, flush=True)


def normalize_argv0(argv: Optional[list[str]] = None) -> list[str]:
    """Return argv with the launcher-facing program name normalized when applicable.

    Args:
        argv: The arguments to normalize.

    Returns:
        list[str]: Normalized argument list.
    """
    resolved = list(sys.argv if argv is None else argv)
    if resolved and LAUNCHED_VIA_LAUNCHER:
        resolved[0] = "celune"
    return resolved


def _display_version() -> tuple[str, str]:
    """Return the user-facing version string together with the raw revision marker."""
    return __version__, REVISION


_CPU_FEATURE_LABELS = {
    "sse3": "SSE3",
    "ssse3": "SSSE3",
    "sse4.1": "SSE4.1",
    "sse4.2": "SSE4.2",
    "popcnt": "POPCNT",
    "cx16": "CMPXCHG16B",
    "lahf_lm": "LAHF/SAHF",
    "avx": "AVX",
    "avx2": "AVX2",
    "avx512f": "AVX-512F",
}


def _format_cpu_features(features: tuple[str, ...]) -> str:
    """Return canonical CPU feature names for user-facing diagnostics."""
    return ", ".join(_CPU_FEATURE_LABELS.get(feature, feature) for feature in features)


def _print_dependency_setup_help(package_name: str) -> None:
    """Print the shared missing-dependency guidance used by startup paths."""
    print(string("cli.dependency_missing", package_name=package_name))
    print(string("cli.dependency_required", app_name=APP_NAME))
    print()
    print(string("cli.setup_automatically", app_name=APP_NAME))
    print(string("cli.setup_cmd_configure_py"))
    print()
    print(string("cli.setup_with_uv"))
    print(string("cli.setup_cmd_uv_sync"))
    print()
    if package_name not in {"torch", "torchao", "torchaudio", "torchvision"}:
        print(string("cli.install_manually"))
        print(string("cli.setup_cmd_pip_install", package_name=package_name))
        print()

    print(string("cli.full_traceback"))
    if os.name == "nt":
        print(string("cli.traceback_cmd_set_dev"))
        print(string("cli.traceback_cmd_python", script_name=SCRIPT_NAME))
    else:
        print(string("cli.traceback_cmd_dev_python", script_name=SCRIPT_NAME))
    print()


def _load_runtime() -> SimpleNamespace:
    """Import lightweight CLI helpers without importing the engine or UI."""
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME

    try:
        import webbrowser

        import yaml
        import psutil

        from celune.ui import SelectMenu
        from celune.paths import (
            config_path,
            ensure_config_path,
            default_config_path,
        )
        from celune.utils import indent, title_case, detected_ide, supports_ansi
        from celune.config import (
            env_bool,
            config_bool,
            config_value,
            merge_missing_defaults,
        )
        from celune.updater import check_for_update, update_to_latest
        from celune.namedays import has_name_day
        from celune.exceptions import UpdateError
        from celune.backends.environment import BACKEND_MANIFESTS

        config_path()
    except ModuleNotFoundError as package:
        _handle_missing_dependency(package)

    _RUNTIME = SimpleNamespace(
        yaml=yaml,
        psutil=psutil,
        webbrowser=webbrowser,
        __version__=__version__,
        REVISION=REVISION,
        __tagline__=__tagline__,
        UpdateError=UpdateError,
        has_name_day=has_name_day,
        check_for_update=check_for_update,
        update_to_latest=update_to_latest,
        backend_choices=tuple(
            (
                backend_id,
                _INITIAL_BACKEND_LABEL_KEYS.get(
                    backend_id,
                    "cli.backend_choice_name",
                ),
            )
            for backend_id, manifest in BACKEND_MANIFESTS.items()
            if manifest.kind == "tts"
        ),
        SelectMenu=SelectMenu,
        config_bool=config_bool,
        config_value=config_value,
        env_bool=env_bool,
        merge_missing_defaults=merge_missing_defaults,
        config_path=config_path,
        default_config_path=default_config_path,
        ensure_config_path=ensure_config_path,
        detected_ide=detected_ide,
        supports_ansi=supports_ansi,
        indent=indent,
        title_case=title_case,
        ExitCodes=ExitCodes,
    )
    return _RUNTIME


def _select_initial_backend(
    runtime: SimpleNamespace,
    config: Config,
    active_config_path: Path,
    backend: Optional[str],
    headless: bool,
) -> Optional[str]:
    """Prompt for and persist the first interactive TTS backend choice.

    Args:
        runtime: Lightweight CLI services and registered backend choices.
        config: Active Celune configuration mapping.
        active_config_path: Path to the active configuration file.
        backend: Backend selected by the environment or configuration.
        headless: Whether Celune is starting without an interactive UI.

    Returns:
        Optional[str]: The selected backend, or the existing unset value.
    """
    if backend or headless or not runtime.supports_ansi():
        return backend

    backend_choices = tuple(runtime.backend_choices)
    if not backend_choices:
        return backend

    backend_ids = [backend_id for backend_id, _label_key in backend_choices]
    labels = [
        string(label_key, backend=backend_id)
        for backend_id, label_key in backend_choices
    ]
    try:
        selected_backend = runtime.SelectMenu(
            labels,
            backend_ids,
            string("cli.backend_picker_prompt"),
        ).start()
    except ModuleNotFoundError:
        print(string("celune.cannot_select_backend"))
        sys.exit(EXIT_CODES.EXIT_FAILURE.value)
    if not isinstance(selected_backend, str) or selected_backend not in backend_ids:
        return backend

    config["backend"] = selected_backend
    with open(active_config_path, "w", encoding="utf-8") as config_file:
        runtime.yaml.safe_dump(config, config_file, sort_keys=False)
    return selected_backend


def _handle_missing_dependency(package: ModuleNotFoundError) -> NoReturn:
    """Report one unavailable CLI dependency and terminate the command."""
    if package.name is not None:
        _print_dependency_setup_help(package.name)

    if INITIAL_LOG_LEVEL != "info":
        with contextlib.suppress(ModuleNotFoundError):
            from rich.traceback import install

            install()

        raise package

    sys.exit(EXIT_CODES.EXIT_MISSING_DEPENDENCIES.value)


def _load_config_runtime() -> SimpleNamespace:
    """Import only the services needed by configuration commands."""
    try:
        import webbrowser

        from celune.paths import config_path

        config_path()
    except ModuleNotFoundError as package:
        _handle_missing_dependency(package)

    return SimpleNamespace(
        config_path=config_path,
        webbrowser=webbrowser,
    )


def _load_core_runtime(*, defer_missing_dependency: bool = False) -> SimpleNamespace:
    """Import Celune's engine core after lightweight startup completes.

    Args:
        defer_missing_dependency: Leave a missing dependency for the mounted UI
            to report when runtime loading is happening in its startup worker.

    Returns:
        SimpleNamespace: The lazily populated runtime namespace.

    Raises:
        ModuleNotFoundError: If ``defer_missing_dependency`` is true and a core
            runtime dependency is unavailable.
    """
    runtime = _load_runtime()
    if hasattr(runtime, "Celune"):
        return runtime

    try:
        from celune.paths import configure_huggingface_cache_environment

        configure_huggingface_cache_environment()
        configure_huggingface_runtime()
        from celune.compat import torchao_compatibility

        with torchao_compatibility():
            from celune.celune import Celune
    except ModuleNotFoundError as package:
        if defer_missing_dependency:
            raise

        if package.name is not None:
            _print_dependency_setup_help(package.name)

        if INITIAL_LOG_LEVEL != "info":
            with contextlib.suppress(ModuleNotFoundError):
                from rich.traceback import install

                install()

            raise

        sys.exit(EXIT_CODES.EXIT_MISSING_DEPENDENCIES.value)

    runtime.Celune = Celune
    return runtime


@dataclass
class DoctorCheck:
    """One environment check reported by `celune doctor`."""

    label: str
    ok: bool
    detail: str
    severity: str = "error"
    hint: Optional[str] = None


def _doctor_status(check: DoctorCheck) -> str:
    """Return a compact status label for one doctor check."""
    if check.ok:
        return "OK"
    if check.severity == "warning":
        return "WARN"
    return "FAIL"


def _doctor_add(
    checks: list[DoctorCheck],
    label: str,
    ok: bool,
    detail: str,
    severity: str = "error",
    hint: Optional[str] = None,
) -> None:
    """Append one doctor check result to the active report."""
    checks.append(
        DoctorCheck(label=label, ok=ok, detail=detail, severity=severity, hint=hint)
    )


def _doctor_import(module_name: str) -> bool:
    """Return whether a module can be resolved without importing the full app."""
    return util.find_spec(module_name) is not None


def _doctor_distro_name(system_name: str) -> str:
    """Return a human-readable distribution or OS label for the current system."""
    if system_name != "Linux":
        return system_name

    try:
        return platform.freedesktop_os_release().get("NAME", "Linux")
    except OSError:
        return "Linux"


def _doctor_openrgb_path() -> Optional[Path]:
    """Resolve OpenRGB even when it was not added to PATH."""
    for binary_name in ("openrgb", "OpenRGB"):
        binary_path = shutil.which(binary_name)
        if binary_path:
            return Path(binary_path)

    if platform.system() == "Windows":
        candidates: list[Path] = []
        for env_name in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(env_name)
            if base:
                candidates.extend(
                    [
                        Path(base) / "OpenRGB" / "OpenRGB.exe",
                        Path(base) / "OpenRGB" / "openrgb.exe",
                    ]
                )

        scoop = os.environ.get("SCOOP") or str(Path.home() / "scoop")
        candidates.extend(
            [
                Path(scoop) / "apps" / "openrgb" / "current" / "OpenRGB.exe",
                Path(scoop) / "apps" / "openrgb" / "current" / "openrgb.exe",
            ]
        )
    else:
        candidates = [
            Path("/usr/bin/openrgb"),
            Path("/usr/local/bin/openrgb"),
            Path("/opt/OpenRGB/openrgb"),
            Path("/opt/OpenRGB/OpenRGB"),
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _doctor_binary_path(binary_name: str) -> Optional[Path]:
    """Resolve one external runtime binary used by the app."""
    if binary_name == "openrgb":
        return _doctor_openrgb_path()

    binary_path = shutil.which(binary_name)
    return Path(binary_path) if binary_path else None


def _doctor_venv_python() -> Path:
    """Return the interpreter path that the native launcher expects to find."""
    if os.name == "nt":
        return runtime_root() / ".venv" / "Scripts" / "python.exe"
    return runtime_root() / ".venv" / "bin" / "python"


def _doctor_running_python() -> Path:
    """Return the interpreter path currently running the doctor command."""
    return Path(sys.executable).resolve()


def _doctor_subprocess_python() -> Path:
    """Return the Python executable doctor fixups should invoke."""
    if running_compiled():
        return _doctor_venv_python()

    return _doctor_running_python()


def _doctor_same_path(left: Path, right: Path) -> bool:
    """Return whether two paths refer to the same normalized location."""
    return os.path.normcase(str(left.resolve())) == os.path.normcase(
        str(right.resolve())
    )


def _doctor_venv_is_present() -> bool:
    """Return whether the project virtual environment has its launch files."""
    venv_root = runtime_root() / ".venv"
    return _doctor_venv_python().is_file() and (venv_root / "pyvenv.cfg").is_file()


def _missing_dependency_startup_help() -> str:
    """Return localized recovery steps for the current launch environment."""
    if running_compiled() and not LAUNCHED_VIA_LAUNCHER:
        key = (
            "ui.missing_dependency_launcher_windows"
            if os.name == "nt"
            else "ui.missing_dependency_launcher_linux"
        )
        return string(key, app_name=APP_NAME)

    if not _doctor_venv_is_present():
        return string("ui.missing_dependency_setup_venv")

    if not running_compiled() and not _doctor_same_path(
        _doctor_running_python(), _doctor_venv_python()
    ):
        return string("ui.missing_dependency_use_venv", app_name=APP_NAME)

    return string("ui.missing_dependency_repair_venv", app_name=APP_NAME)


def _doctor_config_path() -> Optional[Path]:
    """Resolve the runtime config path when `platformdirs` is available."""
    try:
        from platformdirs import user_data_dir
    except ModuleNotFoundError:
        return None

    return Path(user_data_dir(APP_SLUG, appauthor=False)) / "config.yaml"


def _doctor_detect_backend(torch_module: ModuleType) -> tuple[str, bool]:
    """Mirror the app's backend detection without importing the full runtime."""
    if torch_module.cuda.is_available():
        if getattr(torch_module.version, "hip", None) is not None:
            return "ROCm", False

        if any(
            keyword in str(torch_module.cuda.get_device_name(0)).lower()
            for keyword in NVIDIA_DEVICE_KEYWORDS
        ):
            return "CUDA", True
        return "ZLUDA", True

    if (
        hasattr(torch_module.backends, "mps")
        and torch_module.backends.mps.is_available()
    ):
        return "MPS", False

    return "CPU", False


def _doctor_cuda_architecture(capability: tuple[int, int]) -> str:
    """Mirror Celune's CUDA architecture support mapping for doctor output."""
    major, minor = capability

    if major in [10, 11, 12] and minor == 0:
        return "Blackwell"
    if major == 9 and minor == 0:
        return "Hopper"
    if major == 8 and minor == 9:
        return "Ada Lovelace"
    if major == 8 and minor in [0, 6, 7]:
        return "Ampere"
    if major < 8:
        raise NotImplementedError("capability not supported")

    raise ValueError("invalid capability")


def _doctor_run_compute_test(torch_module: ModuleType, device: str = "cuda") -> str:
    """Mirror the app's CUDA compute smoke test and return the device used."""
    dtype = (
        torch_module.bfloat16
        if torch_module.cuda.is_bf16_supported()
        else torch_module.float16
    )

    x = torch_module.randn(2048, 2048, device=device, dtype=dtype)
    y = torch_module.randn(2048, 2048, device=device, dtype=dtype)

    torch_module.cuda.synchronize()
    z = x @ y

    torch_module.cuda.synchronize()
    for _ in range(25):
        z = x @ y
        z = torch_module.relu(z)

    torch_module.cuda.synchronize()
    check_tensor = z.mean().detach()
    result_device = str(check_tensor.device)

    return result_device


def _doctor_torch_details() -> list[DoctorCheck]:
    """Collect non-startup PyTorch and accelerator diagnostics."""
    checks: list[DoctorCheck] = []

    if not _doctor_import("torch"):
        _doctor_add(
            checks,
            "PyTorch",
            False,
            "Module 'torch' is not installed.",
            hint="Run `python configure.py` or `uv sync --extra cu132`.",
        )
        return checks

    try:
        torch = import_module("torch")
    except Exception as exc:
        _doctor_add(
            checks,
            "PyTorch",
            False,
            f"Import failed: {exc}",
            hint="Repair the environment with `celune doctor --fix`.",
        )
        return checks

    cuda_version = getattr(torch.version, "cuda", None)
    build_variant = getattr(torch, "__version__", "<unknown>")
    _doctor_add(
        checks,
        "PyTorch",
        True,
        f"{build_variant} (CUDA build: {cuda_version or 'none'})",
    )

    try:
        backend, usable = _doctor_detect_backend(torch)
    except (RuntimeError, AssertionError) as exc:
        _doctor_add(
            checks,
            "Accelerator backend",
            False,
            f"Probe failed: {exc}",
            hint="Check your GPU drivers, PyTorch, and any compatibility layers.",
        )
        return checks

    if backend == "CUDA":
        _doctor_add(checks, "Accelerator backend", True, "CUDA detected")
    elif backend == "ZLUDA":
        _doctor_add(
            checks,
            "Accelerator backend",
            False,
            "Detected non-NVIDIA CUDA compatibility mode (likely ZLUDA or similar).",
            severity="warning",
            hint=f"{APP_NAME}'s performance may be impacted.",
        )
    elif backend == "ROCm":
        _doctor_add(
            checks,
            "Accelerator backend",
            usable,
            "ROCm detected. CUDA compatibility is required for the main backends.",
            hint=string("cli.doctor_cpu_backend_hint", app_name=APP_NAME),
        )
        return checks
    elif backend == "MPS":
        _doctor_add(
            checks,
            "Accelerator backend",
            usable,
            "MPS detected. Celune does not support MPS execution.",
            hint=string("cli.doctor_cpu_backend_hint", app_name=APP_NAME),
        )
        return checks
    else:
        _doctor_add(
            checks,
            "Accelerator backend",
            usable,
            "No CUDA-capable backend detected.",
            severity="warning",
            hint=string("cli.doctor_cpu_backend_hint", app_name=APP_NAME),
        )
        return checks

    try:
        cuda_available = bool(torch.cuda.is_available())
    except (RuntimeError, AssertionError) as exc:
        _doctor_add(
            checks,
            "CUDA availability",
            False,
            f"Probe failed: {exc}",
            hint="Check your GPU drivers, PyTorch, and any compatibility layers.",
        )
        return checks

    if cuda_available:
        supported_versions = cuda_version in SUPPORTED_CUDA_VERSIONS
        _doctor_add(
            checks,
            "CUDA runtime",
            supported_versions,
            f"Detected CUDA {cuda_version or 'unknown'}",
            hint=string(
                "cli.doctor_cuda_runtime_hint",
                app_name=APP_NAME,
                minimum=SUPPORTED_CUDA_VERSIONS[0],
                maximum=SUPPORTED_CUDA_VERSIONS[-1],
            ),
        )

        try:
            device_count = int(torch.cuda.device_count())
        except (RuntimeError, AssertionError) as exc:
            _doctor_add(
                checks,
                "CUDA devices",
                False,
                f"Enumeration failed: {exc}",
                hint="Check whether the current user can access the GPU runtime.",
            )
            return checks

        _doctor_add(
            checks,
            "CUDA devices",
            device_count > 0,
            f"{device_count} detected",
            hint="Install or expose a CUDA-compatible GPU for GPU-based backends."
            "Ensure any compatibility layers work correctly.",
        )

        for index in range(device_count):
            try:
                gpu_name = str(torch.cuda.get_device_name(index))
                major, minor = torch.cuda.get_device_capability(index)
                try:
                    architecture = _doctor_cuda_architecture((major, minor))
                    supported = True
                    detail = f"{gpu_name} ({architecture}, compute capability {major}.{minor})"
                except (ValueError, NotImplementedError):
                    supported = False
                    detail = f"{gpu_name} (compute capability {major}.{minor})"
                hint = (
                    f"{APP_NAME} requires Ampere or newer for the CUDA-only backends."
                    f"If not using NVIDIA, try installing ZLUDA or another compatibility layer."
                    if not supported
                    else None
                )
                _doctor_add(
                    checks,
                    f"GPU {index}",
                    supported,
                    detail,
                    hint=hint,
                )
            except (RuntimeError, AssertionError) as exc:
                _doctor_add(
                    checks,
                    f"GPU {index}",
                    False,
                    f"Probe failed: {exc}",
                    hint="Check driver and CUDA runtime health.",
                )

        if device_count > 0:
            try:
                compute_device = _doctor_run_compute_test(torch)
                _doctor_add(
                    checks,
                    "CUDA compute test",
                    True,
                    f"Succeeded on {compute_device}",
                )
            except (RuntimeError, AssertionError) as exc:
                _doctor_add(
                    checks,
                    "CUDA compute test",
                    False,
                    f"Failed: {exc}",
                    hint="The CUDA runtime was detected, but the selected device is not usable.",
                )
    else:
        _doctor_add(
            checks,
            "CUDA runtime",
            False,
            "PyTorch did not report CUDA availability after backend detection succeeded.",
            hint="Check your GPU drivers, PyTorch, and any compatibility layers.",
        )

    return checks


def _doctor_checks() -> list[DoctorCheck]:
    """Collect a lightweight environment report without starting the app."""
    checks: list[DoctorCheck] = []
    system_name = platform.system()
    distro_name = _doctor_distro_name(system_name)

    _doctor_add(
        checks,
        "Operating system",
        system_name in {"Windows", "Linux"},
        f"{distro_name} ({platform.machine()})",
        hint=f"{APP_NAME} currently supports Windows and Linux only.",
    )

    from celune.cpu import check_cpu_features

    cpu_check = check_cpu_features()
    required_cpu = _format_cpu_features(cpu_check.required)
    if cpu_check.supported:
        cpu_detail = string(
            "cli.doctor_cpu_supported",
            features=required_cpu or string("cli.doctor_cpu_none"),
        )
        cpu_hint = None
    elif cpu_check.detectable:
        cpu_detail = string(
            "cli.doctor_cpu_missing",
            features=_format_cpu_features(cpu_check.missing),
        )
        cpu_hint = string("cli.doctor_cpu_required", features=required_cpu)
    else:
        cpu_detail = string("cli.doctor_cpu_unavailable")
        cpu_hint = string("cli.doctor_cpu_required", features=required_cpu)
    _doctor_add(
        checks,
        string("cli.doctor_cpu_label"),
        cpu_check.supported,
        cpu_detail,
        hint=cpu_hint,
    )

    python_ok = (3, 12) <= sys.version_info < (3, 15)
    python_detail = (
        f"{platform.python_version()} (supported: 3.12, 3.13, or 3.14)"
        if python_ok
        else f"{platform.python_version()} (unsupported: expected 3.12, 3.13, or 3.14)"
    )
    _doctor_add(
        checks,
        "Python",
        python_ok,
        python_detail,
        hint=f"{APP_NAME} currently supports Python 3.12, 3.13, and 3.14.",
    )

    for label, path, hint in (
        (
            "Repository root",
            PROJECT_ROOT,
            "Run the launcher from the cloned repository.",
        ),
        (
            "configure.py",
            CONFIGURE_PATH,
            "Repair uses the repo-local `configure.py` setup helper.",
        ),
        (
            "default_config.yaml",
            DEFAULT_CONFIG_PATH,
            f"This file ships {APP_NAME}'s bundled defaults.",
        ),
    ):
        _doctor_add(checks, label, path.exists(), str(path), hint=hint)

    if not running_compiled():
        git_checkout_present = is_git_checkout(PROJECT_ROOT)
        _doctor_add(
            checks,
            string("cli.doctor_git_checkout"),
            git_checkout_present,
            string("cli.doctor_git_checkout_present")
            if git_checkout_present
            else string("git.checkout_missing"),
            severity="warning",
            hint=None if git_checkout_present else git_checkout_hint(),
        )

    version, revision = _display_version()
    version_detail = version if not revision else f"{version} ({revision})"
    _doctor_add(checks, "Version metadata", True, version_detail)

    venv_python = _doctor_venv_python()
    current_python = _doctor_running_python()
    if _doctor_same_path(current_python, venv_python):
        _doctor_add(
            checks,
            "Python environment",
            True,
            f"virtual environment ({current_python})",
        )
    elif venv_python.exists():
        _doctor_add(
            checks,
            "Python environment",
            False,
            f"system interpreter ({current_python})",
            severity="warning",
            hint=f"Prefer the project virtual environment at {venv_python}.",
        )
    else:
        _doctor_add(
            checks,
            "Python environment",
            False,
            f"project virtual environment not found. Running {current_python}",
            hint="Run `python configure.py` or `uv sync --extra cu132`.",
        )

    _doctor_add(
        checks,
        "Launcher Python",
        venv_python.exists(),
        str(venv_python),
        hint="Run `python configure.py` or `uv sync --extra cu132`.",
    )

    uv_path = shutil.which("uv")
    _doctor_add(
        checks,
        "uv",
        uv_path is not None,
        uv_path or "not found",
        hint=f"{APP_NAME} setup uses uv to sync Python dependencies.",
    )

    # core imports only, Celune automatically sets up her backend environments with CEDTS
    required_imports = [
        ("yaml", "PyYAML", f"{APP_NAME} needs YAML support for config loading."),
        ("psutil", "psutil", f"{APP_NAME} uses psutil for process checks."),
        (
            "platformdirs",
            "platformdirs",
            f"{APP_NAME} stores runtime data in a user data directory.",
        ),
        ("textual", "textual", f"{APP_NAME}'s interactive UI depends on Textual."),
        ("rich", "rich", f"{APP_NAME}'s terminal rendering depends on Rich."),
        (
            "readchar",
            "readchar",
            f"{APP_NAME}'s selection menus depend on readchar.",
        ),
        (
            "lingua",
            "lingua-language-detector",
            f"{APP_NAME} uses Lingua to infer utterance language.",
        ),
        ("torch", "PyTorch", f"{APP_NAME}'s speech backends require PyTorch."),
        (
            "torchaudio",
            "torchaudio",
            f"{APP_NAME}'s audio pipeline requires torchaudio.",
        ),
        (
            "sounddevice",
            "sounddevice",
            f"{APP_NAME} DSP playback requires sounddevice.",
        ),
        ("soundfile", "soundfile", f"{APP_NAME}'s audio writer requires soundfile."),
    ]
    optional_imports = [
        ("torchvision", "torchvision", "Persona vision support uses torchvision."),
        ("openrgb", "openrgb-python", "Presence lighting needs openrgb-python."),
        ("matplotlib", "matplotlib", "Developer visualizations use matplotlib."),
        ("pedalboard", "pedalboard", "Reverb effects require pedalboard."),
        ("pyrubberband", "pyrubberband", "Voice speed controls require pyrubberband."),
    ]

    for module_name, package_name, hint in required_imports:
        available = _doctor_import(module_name)
        _doctor_add(
            checks,
            f"Python package: {package_name}",
            available,
            "installed" if available else "missing",
            hint=hint,
        )

    for module_name, package_name, hint in optional_imports:
        available = _doctor_import(module_name)
        _doctor_add(
            checks,
            f"Python package: {package_name}",
            available,
            "installed" if available else "missing",
            severity="warning",
            hint=hint,
        )

    required_binaries = [("sox", "SoX audio processing is required.")]
    if system_name == "Windows":
        required_binaries.extend(
            [
                ("rubberband", "Rubber Band CLI is required for time stretching."),
                ("openrgb", f"OpenRGB powers {APP_NAME}'s presence lighting features."),
            ]
        )
    elif distro_name in {"Ubuntu", "Debian"}:
        required_binaries.append(
            ("rubberband", "Rubber Band CLI is required for time stretching.")
        )
    elif distro_name == "Arch Linux":
        required_binaries.extend(
            [
                ("rubberband", "Rubber Band CLI is required for time stretching."),
                ("openrgb", f"OpenRGB powers {APP_NAME}'s presence lighting features."),
            ]
        )

    for binary_name, hint in required_binaries:
        binary_path = _doctor_binary_path(binary_name)
        _doctor_add(
            checks,
            f"Binary: {binary_name}",
            binary_path is not None,
            str(binary_path) if binary_path else "not found",
            hint=hint,
        )

    espeak_path = _doctor_binary_path("espeak-ng")
    _doctor_add(
        checks,
        string("cli.doctor_espeak_label"),
        espeak_path is not None,
        (
            str(espeak_path)
            if espeak_path is not None
            else string("cli.doctor_espeak_missing")
        ),
        severity="warning",
        hint=string("cli.doctor_espeak_hint"),
    )

    config_path = _doctor_config_path()
    if config_path is None:
        _doctor_add(
            checks,
            "Runtime config path",
            False,
            "platformdirs is not installed, so the runtime config location is unavailable.",
            hint="Install platformdirs to restore runtime path handling.",
        )
    else:
        parent_exists = config_path.parent.exists()
        _doctor_add(
            checks,
            "Runtime config path",
            True,
            str(config_path),
        )
        _doctor_add(
            checks,
            "Runtime config file",
            config_path.exists(),
            "present" if config_path.exists() else "not created yet",
            severity="warning",
            hint=(
                f"{APP_NAME} will create this file on first successful startup."
                if parent_exists
                else f"The runtime data directory has not been created yet. Run {APP_NAME} at least once to create it."
            ),
        )

    checks.extend(_doctor_torch_details())
    return checks


doctor_running_python = _doctor_running_python
doctor_torch_details = _doctor_torch_details
doctor_checks = _doctor_checks


def run_doctor(argv: list[str]) -> int:
    """Run `celune doctor` and optionally repair the environment.

    Args:
        argv: Arguments passed to `celune doctor`.

    Returns:
        int: The exit code for `celune doctor` to exit with.
    """
    doctor_args = argv[2:]
    fix = False
    if doctor_args:
        if doctor_args == ["--fix"]:
            fix = True
        else:
            print(string("cli.doctor_usage", program=argv[0]))
            print(string("cli.doctor_description", app_name=APP_NAME))
            print(string("cli.doctor_fix_help"))
            return EXIT_CODES.EXIT_UNKNOWN_ARGS.value

    print(string("cli.doctor_checking", app_name=APP_NAME))
    print()

    checks = _doctor_checks()
    failures = 0
    warnings_count = 0
    passes = 0

    for check in checks:
        status = _doctor_status(check)
        print(f"[{status}] {check.label}: {check.detail}")
        if check.hint and not check.ok:
            print(f"       {string('cli.doctor_hint', hint=check.hint)}")

        if check.ok:
            passes += 1
        elif check.severity == "warning":
            warnings_count += 1
        else:
            failures += 1

    print()
    print(
        string(
            "cli.doctor_summary",
            passes=passes,
            warnings_count=warnings_count,
            warning_suffix="" if warnings_count == 1 else "s",
            failures=failures,
        )
    )
    print()

    if failures == 0 and warnings_count == 0:
        print(string("cli.doctor_ready", app_name=APP_NAME))
    elif failures == 0 and warnings_count > 0:
        print(string("cli.doctor_performance_impacted", app_name=APP_NAME))
        print(string("cli.doctor_rerun_fix"))
        print(string("cli.doctor_fix_limits"))
    else:
        print(string("cli.doctor_will_not_work", app_name=APP_NAME))
        print(string("cli.doctor_rerun_fix"))
        print(string("cli.doctor_fix_limits"))

    if fix:
        print()
        print(string("cli.doctor_attempting_fix"))
        try:
            result = subprocess.run(
                [str(_doctor_subprocess_python()), str(CONFIGURE_PATH)],
                cwd=PROJECT_ROOT,
                check=False,
            )
        except OSError:
            print(string("cli.fix_failed"))
            return EXIT_CODES.EXIT_FAILURE.value
        return result.returncode

    return EXIT_CODES.EXIT_FAILURE.value if failures else 0


def handle_config(command_args: list[str], prog_name: str) -> None:
    """Handle `celune config` commands lazily.

    Args:
        command_args: Current command's arguments.
        prog_name: The name of the program.
    """
    runtime = _load_config_runtime()

    if len(command_args) == 1:
        if command_args[0] == "view":
            if not runtime.config_path().exists():
                print(string("cli.config_not_created", app_name=APP_NAME))
                print(string("cli.run_once_to_create_config", app_name=APP_NAME))
                sys.exit(EXIT_CODES.EXIT_FAILURE.value)

            print(string("cli.current_config", app_name=APP_NAME))
            print()

            try:
                with open(runtime.config_path(), encoding="utf-8") as cfg:
                    print(cfg.read().strip())
            except PermissionError:
                print(string("cli.config_could_not_be_read", app_name=APP_NAME))
                sys.exit(EXIT_CODES.EXIT_FAILURE.value)
        elif command_args[0] == "edit":
            if not runtime.config_path().exists():
                print(string("cli.config_not_created", app_name=APP_NAME))
                print(string("cli.run_once_to_create_config", app_name=APP_NAME))
                sys.exit(EXIT_CODES.EXIT_FAILURE.value)

            try:
                runtime.webbrowser.open(runtime.config_path())
            except PermissionError:
                print(string("cli.config_could_not_be_read", app_name=APP_NAME))
                sys.exit(EXIT_CODES.EXIT_FAILURE.value)
        else:
            print(string("cli.invalid_argument"))
            print()
            print(string("cli.config_usage", program=prog_name))
            print(string("cli.config_description", app_name=APP_NAME))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)
    elif len(command_args) > 1:
        print(string("cli.too_many_arguments"))
        print()
        print(string("cli.config_usage", program=prog_name))
        print(string("cli.config_description", app_name=APP_NAME))
        sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)
    else:
        print(string("cli.no_argument_given"))
        print()
        print(string("cli.config_usage", program=prog_name))
        print(string("cli.config_description", app_name=APP_NAME))
        sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)


def handle_test(command_args: list[str], prog_name: str) -> None:
    """Dispatch the explicit Celune test command hierarchy."""
    if not command_args:
        print(string("test.available_modes"))
        print(string("test.usage", program=prog_name))
        return

    allowed_args = {"--verbose", "-v", "--debug"}
    value_args = [arg for arg in command_args if arg.startswith("--log-level=")]
    mode_args = [
        arg
        for arg in command_args
        if arg not in allowed_args and not arg.startswith("--log-level=")
    ]
    if any(
        arg not in allowed_args
        and arg not in {"ui", "agent"}
        and not arg.startswith("--log-level=")
        for arg in command_args
    ):
        print(string("test.available_modes"))
        print(string("test.usage", program=prog_name))
        sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)

    requested_levels = [
        arg.partition("=")[2] for arg in value_args if arg.partition("=")[2]
    ]
    if len(requested_levels) > 1 or (
        requested_levels
        and normalize_log_level(requested_levels[0]) != requested_levels[0].lower()
    ):
        print(string("test.available_modes"))
        print(string("test.usage", program=prog_name))
        sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)

    if len(mode_args) != 1 or mode_args[0] not in {"ui", "agent"}:
        print(string("test.available_modes"))
        print(string("test.usage", program=prog_name))
        sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)

    requested_log_level = (
        requested_levels[0]
        if requested_levels
        else "debug"
        if "--debug" in command_args
        else "verbose"
        if any(arg in {"--verbose", "-v"} for arg in command_args)
        else None
    )
    if requested_log_level is None:
        start(testing=True, test_mode=mode_args[0])
    else:
        start(
            log_level=requested_log_level,
            testing=True,
            test_mode=mode_args[0],
        )


def _close_existing_celune_processes(runtime: SimpleNamespace) -> None:
    """Prompt before terminating other Celune processes found by the launcher."""
    current_pids = {os.getpid(), os.getppid()}
    launcher_pid = os.getenv("CELUNE_LAUNCHER_PID")
    appimage_path = os.getenv("APPIMAGE")
    if launcher_pid:
        with contextlib.suppress(ValueError):
            current_pids.add(int(launcher_pid))

    existing_processes = []
    for proc in runtime.psutil.process_iter():
        with contextlib.suppress(
            runtime.psutil.AccessDenied,
            runtime.psutil.NoSuchProcess,
            runtime.psutil.ZombieProcess,
        ):
            if proc.pid in current_pids:
                continue
            process_name = str(proc.name()).casefold()
            if process_name not in _CELUNE_PROCESS_NAMES:
                continue
            if process_name == "celune.appimage" and appimage_path:
                with contextlib.suppress(OSError):
                    if os.path.samefile(proc.exe(), appimage_path):
                        continue
            existing_processes.append(proc)

    if not existing_processes:
        return

    print(string("cli.already_running", app_name=APP_NAME))
    choice = runtime.SelectMenu(
        [string("cli.yes"), string("cli.no")],
        [True, False],
        string(
            "cli.already_running_close_existing",
            app_name=APP_NAME,
        ),
    ).start()

    if choice is not True:
        sys.exit(EXIT_CODES.EXIT_ALREADY_RUNNING.value)

    for proc in existing_processes:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except (
            runtime.psutil.NoSuchProcess,
            runtime.psutil.ZombieProcess,
        ):
            continue
        except (
            runtime.psutil.AccessDenied,
            runtime.psutil.TimeoutExpired,
        ):
            print(
                string(
                    "cli.already_running_failed_closing",
                    app_name=APP_NAME,
                )
            )
            sys.exit(EXIT_CODES.EXIT_ALREADY_RUNNING.value)


def start(
    log_level: Optional[str] = None,
    testing: bool = False,
    test_mode: Optional[str] = None,
    voice_pack: Optional[Path] = None,
    score_file: Optional[Path] = None,
) -> None:
    """Instantiate and start the app.

    Args:
        log_level: Optional startup log level override.
        testing: Whether the app should be started in UI test mode.
        test_mode: Explicit test mode selected by the test command hierarchy.
        voice_pack: Optional CEVOICE or CECHAR pack to activate after startup.
        score_file: Optional CESN score to submit after startup.

    Raises:
        Exception: Re-raised after printing a traceback in developer mode.
    """
    global _FORCE_STARTUP_DIAGNOSTICS
    global _STARTUP_DIAGNOSTIC_SINK

    if voice_pack is not None and score_file is not None:
        raise ValueError(
            "Error: a startup request cannot include both a voice pack and a score"
        )
    if score_file is not None and score_file.suffix.casefold() != ".cesn":
        raise ValueError("Error: score_file must point to a CESN file")

    from rich.console import Console

    from celune.watchdog import start_watchdog, launcher_loss_requested

    file_open_broker = None
    if LAUNCHED_VIA_LAUNCHER and sys.platform == "win32" and not testing:
        from celune.files.open import AssociatedFileBroker

        file_open_broker = AssociatedFileBroker.try_create(initial_path=score_file)
        if file_open_broker is None:
            requested_file = score_file or voice_pack
            if requested_file is not None and AssociatedFileBroker.forward(
                requested_file
            ):
                return
            print(string("cli.already_running", app_name=APP_NAME))
            sys.exit(ExitCodes.EXIT_ALREADY_RUNNING.value)
        import atexit

        atexit.register(file_open_broker.close)

    configured_color_system = os.environ.get("TEXTUAL_COLOR_SYSTEM", "auto")
    if sys.platform == "win32" and configured_color_system == "auto":
        configured_color_system = "truecolor"
        os.environ["TEXTUAL_COLOR_SYSTEM"] = configured_color_system

    csystem = (
        Console(stderr=True).color_system
        if configured_color_system == "auto"
        else configured_color_system
    )

    start_watchdog()
    _FORCE_STARTUP_DIAGNOSTICS = log_level not in {None, "info"}
    _STARTUP_DIAGNOSTICS.clear()
    _print_startup_diagnostic(string("ui.startup_checking_dependencies"))
    lightweight_ui_test = testing and test_mode in {None, "ui"}
    runtime = _load_ui_test_runtime() if lightweight_ui_test else _load_runtime()
    active_log_level = normalize_log_level(log_level or INITIAL_LOG_LEVEL)

    torch_ok, version = _check_torch()
    if not torch_ok and not lightweight_ui_test:
        # CPU or other non-CUDA build
        if version is None:
            print(string("celune.torch_not_cuda"))
        # nothing found
        elif version == (-1, -1):
            print(string("celune.no_torch"))
        # wrong CUDA version
        else:
            print(string("celune.torch_wrong_cuda"))
        print(string("celune.torch_hint"))
        sys.exit(runtime.ExitCodes.EXIT_MISSING_DEPENDENCIES.value)

    try:
        if testing:
            if test_mode not in {None, "ui", "agent"}:
                raise ValueError(f"unknown test mode: {test_mode}")
            from celune.ui import CeluneUI

            active_test_mode = test_mode or "ui"
            backend_mode = "ui_test" if active_test_mode == "ui" else "agent_test"
            if active_test_mode == "agent":
                migrate_legacy_app_data()
                runtime = _load_core_runtime()
                configured_test_config, configured_test_backend = (
                    _load_test_runtime_config(runtime)
                )
                test_config = configured_test_config
                test_backend = configured_test_backend
                active_log_level = normalize_log_level(
                    log_level
                    if log_level is not None
                    else config_log_level(configured_test_config)
                )
                from celune.compat import suppress_torchao_quantization_syntax_warning

                runtime_startup_context = suppress_torchao_quantization_syntax_warning()
            else:
                test_config = {}
                test_backend = None
                active_log_level = normalize_log_level(log_level or INITIAL_LOG_LEVEL)
                runtime_startup_context = contextlib.nullcontext()

            def finish_test(
                core: "Celune",
                success: bool,
                details: Optional[str],
            ) -> None:
                """Finish the selected explicit test through the core boundary."""
                if active_test_mode == "agent":
                    from celune.test import run_agent_test

                    run_agent_test(
                        core,
                        startup_success=success,
                        startup_detail=details,
                        request_user=getattr(
                            ui,
                            "request_agent_test_response",
                            None,
                        ),
                    )
                    return
                core.finish_test_mode(
                    active_test_mode,
                    success,
                    detail=details,
                )

            ui = CeluneUI(
                startup_messages=_STARTUP_DIAGNOSTICS,
                test_completion_callback=finish_test,
            )
            _STARTUP_DIAGNOSTIC_SINK = ui.receive_startup_diagnostic
            if active_test_mode == "ui":
                _print_startup_diagnostic(string("ui.startup_loading_core"))
                celune = runtime.Celune(
                    config=test_config,
                    backend_mode=backend_mode,
                    log_level=active_log_level,
                    startup_callback=_print_startup_diagnostic,
                )
            else:
                _print_startup_diagnostic(string("ui.startup_loading_core"))
                with runtime_startup_context:
                    celune = runtime.Celune(
                        config=test_config,
                        tts_backend=test_backend,
                        backend_mode=backend_mode,
                        log_level=active_log_level,
                        startup_callback=_print_startup_diagnostic,
                    )
            ui.celune = celune
            ui.prepare_theme()
            try:
                ui.run()
                if ui.return_code in {
                    runtime.ExitCodes.EXIT_MISSING_DEPENDENCIES.value,
                    runtime.ExitCodes.EXIT_PENDING_RESTART.value,
                }:
                    sys.exit(ui.return_code)
                if ui.return_code not in (None, 0):
                    sys.exit(runtime.ExitCodes.EXIT_FAILURE.value)
                if active_test_mode == "agent":
                    from celune.test import agent_test_succeeded

                    if not agent_test_succeeded(celune.test_result):
                        sys.exit(runtime.ExitCodes.EXIT_FAILURE.value)
            finally:
                _STARTUP_DIAGNOSTIC_SINK = None
            if test_mode is None:
                sys.exit(EXIT_CODES.EXIT_SUCCESS.value)
            return
        migrate_legacy_app_data()
        if runtime.supports_ansi():
            set_terminal_status(
                (
                    APP_NAME,
                    string("osc.state_initializing"),
                    string("osc.action_starting"),
                ),
                program_state="initializing",
                message=string("osc.action_starting"),
            )
        ide = runtime.detected_ide()
        if ide is not None:
            print(string("cli.running_from_ide", app_name=APP_NAME, ide=ide))
            print(string("cli.ide_terminals_differ"))
            print()
            time.sleep(5)

        bundled_default_config_path = runtime.default_config_path()
        active_config_path, created_config = runtime.ensure_config_path(
            active_path=runtime.config_path(create_parent=True),
            default_path=bundled_default_config_path,
        )
        if created_config:
            print(string("cli.config_created", app_name=APP_NAME))

        with open(active_config_path, encoding="utf-8") as cfg:
            config = runtime.yaml.safe_load(cfg)
        with open(bundled_default_config_path, encoding="utf-8") as cfg:
            default_config = runtime.yaml.safe_load(cfg)

        if not isinstance(default_config, dict):
            default_config = {}
        if not isinstance(config, dict):
            config = {}

        config, config_updated = runtime.merge_missing_defaults(config, default_config)
        if config_updated:
            with open(active_config_path, "w", encoding="utf-8") as cfg:
                runtime.yaml.safe_dump(config, cfg, sort_keys=False)
            print(string("cli.config_updated", app_name=APP_NAME))

        date = datetime.datetime.now(datetime.UTC)
        _warn_on_celine_day(runtime, date)

        active_log_level = normalize_log_level(
            log_level if log_level is not None else config_log_level(config)
        )
        headless = _resolve_headless_mode(runtime, config)
        configured_backend = INITIAL_BACKEND or runtime.config_value(config, "backend")
        backend = configured_backend if isinstance(configured_backend, str) else None
        backend = _select_initial_backend(
            runtime,
            config,
            active_config_path,
            backend,
            headless,
        )

        if not headless and runtime.supports_ansi():
            update = runtime.check_for_update()
            if update:
                latest_label = f"{APP_NAME} {update.latest_version}"
                if not update.latest_tag:
                    warnings.warn(
                        string("cli.update_info_incomplete"),
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    latest_label = APP_NAME

                choice = runtime.SelectMenu(
                    [string("cli.update_choice_yes"), string("cli.update_choice_no")],
                    [True, False],
                    "\n".join(
                        [
                            string("cli.update_found"),
                            string(
                                "cli.update_version_summary",
                                local_version=update.local_version,
                                local_revision=update.local_revision,
                                latest_label=latest_label,
                                latest_revision=update.latest_revision,
                            ),
                            string("cli.update_prompt"),
                        ]
                    ),
                ).start()

                if choice:
                    if running_compiled():
                        print(
                            string(
                                "cli.launcher_apply_artifact",
                                app_name=APP_NAME,
                            )
                        )
                        time.sleep(2)
                        sys.exit(runtime.ExitCodes.EXIT_PENDING_UPDATE.value)

                    print(string("cli.updating", app_name=APP_NAME))
                    try:
                        runtime.update_to_latest()
                    except runtime.UpdateError as exc:
                        detail = runtime.title_case(str(exc))
                        print(
                            string(
                                "cli.update_failed", app_name=APP_NAME, detail=detail
                            )
                        )
                        print(string("cli.continuing_current_version"))
                        time.sleep(5)
                    else:
                        print(string("cli.update_success_restart", app_name=APP_NAME))
                        time.sleep(5)
                        sys.exit(runtime.ExitCodes.EXIT_PENDING_RESTART.value)
        elif runtime.check_for_update() and not runtime.supports_ansi():
            print(string("cli.no_ansi"))
            if running_compiled():
                print(string("cli.request_refresh_binaries"))
                time.sleep(2)
                sys.exit(runtime.ExitCodes.EXIT_PENDING_UPDATE.value)

            print(string("cli.apply_update_noninteractive"))
            try:
                runtime.update_to_latest()
            except runtime.UpdateError as exc:
                detail = runtime.title_case(str(exc))
                print(string("cli.update_failed", app_name=APP_NAME))
                print(detail)
                print(string("cli.continuing_current_version"))
                time.sleep(5)
            else:
                print(string("cli.update_success_restart", app_name=APP_NAME))
                time.sleep(5)
                sys.exit(runtime.ExitCodes.EXIT_PENDING_RESTART.value)

        if not runtime.env_bool("CELUNE_LAUNCHER"):
            launcher_exe = "celune.exe" if os.name == "nt" else "celune.appimage"
            print(string("cli.not_via_launcher", app_name=APP_NAME))
            print()
            print(string("cli.suppress_message_run_with", app_name=APP_NAME))
            print(runtime.indent(f"{launcher_exe}", spaces=4))
            print()
            print(string("cli.or_set_env_var"))
            print(runtime.indent("CELUNE_LAUNCHER=1", spaces=4))
            time.sleep(5)
        else:
            _close_existing_celune_processes(runtime)

        if not headless and runtime.supports_ansi():
            from celune.ui import CeluneUI
            from celune.modes import resolve_workspace, resolve_audition_return_mode

            if csystem != "truecolor":
                print(
                    string("celune.no_truecolor", color_system=csystem),
                    file=sys.stderr,
                )
                print(string("celune.no_truecolor_consequence"), file=sys.stderr)

            def prepare_interactive_runtime():
                """Construct the engine inside the already-mounted UI worker."""
                core = _load_core_runtime(defer_missing_dependency=True)
                _print_startup_diagnostic(
                    string("ui.startup_loading_core"),
                )
                return core.Celune(
                    tts_backend=backend,
                    log_callback=ui.tts_log,
                    toast_callback=ui.show_toast,
                    status_callback=ui.safe_status,
                    error_callback=ui.error,
                    idle_callback=ui.tts_idle,
                    queue_avail_callback=ui.tts_queue_avail,
                    voice_changed_callback=ui.tts_voice_changed,
                    change_input_state_callback=ui.change_input_state,
                    change_voice_lock_state_callback=ui.change_voice_lock_state,
                    progress_callback=ui.safe_progress,
                    caption_progress_callback=ui.safe_caption_progress,
                    caption_callback=ui.tts_caption,
                    log_level=active_log_level,
                    config=config,
                    startup_callback=_report_startup_progress,
                )

            initial_workspace = resolve_workspace(config)
            audition_return_mode = (
                resolve_audition_return_mode(config)
                if initial_workspace == "audition"
                else None
            )
            ui = CeluneUI(
                startup_loader=prepare_interactive_runtime,
                startup_messages=_STARTUP_DIAGNOSTICS,
                startup_log_level=active_log_level,
                startup_dependency_help=_missing_dependency_startup_help(),
                initial_workspace=initial_workspace,
                audition_return_mode=audition_return_mode,
                startup_voice_pack=voice_pack,
                startup_score_file=(score_file if file_open_broker is None else None),
                associated_file_broker=file_open_broker,
            )
            _STARTUP_DIAGNOSTIC_SINK = ui.receive_startup_diagnostic
            try:
                ui.run()
                if ui.return_code in {
                    runtime.ExitCodes.EXIT_MISSING_DEPENDENCIES.value,
                    runtime.ExitCodes.EXIT_PENDING_RESTART.value,
                }:
                    sys.exit(ui.return_code)
                if ui.return_code not in (None, 0):
                    sys.exit(runtime.ExitCodes.EXIT_FAILURE.value)
            finally:
                _STARTUP_DIAGNOSTIC_SINK = None
        elif headless:
            from celune.logging import HeadlessLogging

            headless_logging = HeadlessLogging(active_log_level)
            try:
                runtime = _load_core_runtime()
                from celune.ui import CeluneHeadlessUI

                ui_headless = CeluneHeadlessUI()
                _print_startup_diagnostic(string("ui.startup_loading_core"))
                celune = runtime.Celune(
                    tts_backend=backend,
                    log_callback=headless_logging.log_callback,
                    error_callback=headless_logging.error_callback,
                    log_level=active_log_level,
                    config=config,
                    startup_callback=headless_logging.startup_callback,
                )
                ui_headless.celune = celune
                _flush_startup_diagnostics(headless_logging.startup_callback)

                if not celune.load():
                    _flush_startup_diagnostics(headless_logging.startup_callback)
                    print(string("cli.could_not_initialize", app_name=APP_NAME))
                    celune.close()
                    time.sleep(5)
                    sys.exit(runtime.ExitCodes.EXIT_FAILURE.value)

                if voice_pack is not None:
                    celune.set_cevoice_and_wait(voice_pack)
                from celune.files.open import handle_associated_file

                if file_open_broker is not None:
                    file_open_broker.set_handler(
                        lambda path: handle_associated_file(celune, path)
                    )
                elif score_file is not None:
                    handle_associated_file(celune, score_file)

                _flush_startup_diagnostics(headless_logging.startup_callback)

                headless_logging.startup_callback(
                    string("cli.running_headless", app_name=APP_NAME)
                )
                headless_logging.startup_callback(string("cli.headless_entrypoints"))
                ui_headless.run()
                if ui_headless.return_code is not None:
                    sys.exit(ui_headless.return_code)
            finally:
                headless_logging.close()
        else:
            _flush_startup_diagnostics()
            print(string("cli.no_ansi"))
            print(string("cli.cannot_start_normal_mode", app_name=APP_NAME))
            print(string("cli.hint"))
            print(runtime.indent(string("cli.try_another_terminal"), spaces=4))
            time.sleep(5)
            sys.exit(runtime.ExitCodes.EXIT_NO_ANSI.value)

        if launcher_loss_requested():
            sys.exit(runtime.ExitCodes.EXIT_LAUNCHER_LOST.value)
    except Exception as exc:
        if lightweight_ui_test:
            if active_log_level == "debug":
                with contextlib.suppress(ModuleNotFoundError):
                    from rich.traceback import install

                    install()

                raise
            print(string("cli.internal_error_running", app_name=APP_NAME))
            if active_log_level == "verbose" and str(exc):
                print(str(exc))
            sys.exit(runtime.ExitCodes.EXIT_FAILURE.value)

        stdout = getattr(sys.stdout, "underlying_stdout", sys.stdout)
        stderr = getattr(sys.stderr, "underlying_stderr", sys.stderr)
        sys.stdout = stdout
        sys.stderr = stderr

        if active_log_level == "debug":
            with contextlib.suppress(ModuleNotFoundError):
                from rich.traceback import install

                install()

            raise
        if active_log_level == "verbose":
            from celune.utils import format_error_message

            print(
                format_error_message(
                    string("cli.internal_error_running", app_name=APP_NAME),
                    exc,
                    active_log_level,
                )
            )
            sys.exit(runtime.ExitCodes.EXIT_FAILURE.value)
        print(string("cli.internal_error_running", app_name=APP_NAME))
        print(string("cli.full_traceback_title"))
        if os.name == "nt":
            print(string("cli.traceback_cmd_set_dev"))
            print(
                runtime.indent(
                    string("cli.traceback_cmd_python", script_name=SCRIPT_NAME).strip(),
                    spaces=4,
                )
            )
        else:
            print(
                runtime.indent(
                    string(
                        "cli.traceback_cmd_dev_python",
                        script_name=SCRIPT_NAME,
                    ).strip(),
                    spaces=4,
                )
            )
        print()
        print(string("cli.additional_debugging"))
        print(runtime.indent(string("cli.set_dev_true"), spaces=4))
        sys.exit(runtime.ExitCodes.EXIT_FAILURE.value)
    finally:
        _FORCE_STARTUP_DIAGNOSTICS = False


def handle_ls_command(arguments: list[str], program: str) -> int:
    """List a CEVOICE pack after validating all of its entries."""
    if len(arguments) != 1:
        return _syntax_error(program, "ls")
    return _list_pack(Path(arguments[0]))


def handle_tar_command(arguments: list[str], program: str) -> int:
    """Run one pack inspection, extraction, or mutation operation."""
    if arguments == ["--help"]:
        _print_help(program)
        return 0
    if not arguments:
        return _syntax_error(program, "tar")

    operation = arguments[0]
    insertion_position: Optional[int] = None
    if operation not in {"-tf", "-xf", "-rf", "-df"}:
        match = re.fullmatch(r"-af([0-9]+)", operation)
        if match is None:
            return _syntax_error(program, "tar")
        try:
            insertion_position = int(match[1])
        except ValueError:
            return _syntax_error(program, "tar")
        if insertion_position < 1:
            return _syntax_error(program, "tar")
        operation = "-af"

    values = arguments[1:]
    if operation == "-tf":
        if len(values) != 1:
            return _syntax_error(program, "tar")
        return _list_pack(Path(values[0]))
    if operation == "-xf":
        if not 1 <= len(values) <= 2:
            return _syntax_error(program, "tar")
        return _extract_pack(
            Path(values[0]), Path(values[1]) if len(values) == 2 else None
        )
    if operation == "-rf":
        if len(values) < 2:
            return _syntax_error(program, "tar")
        return _remove_pack_entries(Path(values[0]), values[1:], program, indexed=False)
    if operation == "-df":
        if len(values) < 2:
            return _syntax_error(program, "tar")
        return _remove_pack_entries(Path(values[0]), values[1:], program, indexed=True)
    if operation == "-af":
        if len(values) < 2:
            return _syntax_error(program, "tar")
        return _add_pack_entries(
            Path(values[0]),
            values[1:],
            program,
            insertion_position,
        )
    return _syntax_error(program, "tar")


def _list_pack(path: Path) -> int:
    """Validate and print the ordered entries in one pack."""
    from celune.cevoice import bundle_character_name
    from celune.exceptions import CEVoiceError

    try:
        bundle = _open_validated_pack(path)
        print(string("cli.pack_name", name=bundle.path.name))
        character_name = bundle_character_name(bundle)
        if character_name:
            print(string("cli.pack_character", name=character_name))
        for index, entry in enumerate(bundle.entries, start=1):
            print(
                string(
                    "cli.pack_entry",
                    index=index,
                    name=entry.name,
                    size=entry.size,
                )
            )
        return 0
    except CEVoiceDependencyUnavailableError as error:
        _print_pack_dependency_error(error)
    except CEVoiceError:
        print(string("cli.pack_invalid"))
    except OSError:
        print(string("cli.pack_io_error"))
    return 1


def _extract_pack(path: Path, destination: Optional[Path]) -> int:
    """Extract a validated pack without replacing any existing destination."""
    from celune.exceptions import CEVoiceError

    try:
        bundle = _open_validated_pack(path)
        root = (destination or Path.cwd()).resolve()
        targets: list[tuple[Path, str]] = []
        normalized_targets: set[str] = set()
        for entry in bundle.entries:
            windows_name = PureWindowsPath(entry.name)
            relative_name = PurePosixPath(entry.name)
            if (
                windows_name.drive
                or windows_name.is_absolute()
                or not relative_name.parts
                or any(part in {"", ".", ".."} for part in relative_name.parts)
            ):
                print(string("cli.pack_invalid"))
                return 1
            target = root.joinpath(*relative_name.parts)
            resolved_target = target.resolve(strict=False)
            if resolved_target != root and root not in resolved_target.parents:
                print(string("cli.pack_invalid"))
                return 1
            normalized = os.path.normcase(str(target))
            if normalized in normalized_targets:
                print(string("cli.pack_exists"))
                return 1
            normalized_targets.add(normalized)
            if target.exists() or target.is_symlink():
                print(string("cli.pack_exists"))
                return 1
            if any(
                parent.exists() and not parent.is_dir()
                for parent in target.parents
                if parent != root and root in parent.parents
            ):
                print(string("cli.pack_exists"))
                return 1
            targets.append((target, entry.name))

        for target, _ in targets:
            if any(
                os.path.normcase(str(parent)) in normalized_targets
                for parent in target.parents
                if parent != root and root in parent.parents
            ):
                print(string("cli.pack_exists"))
                return 1

        if root.exists() and not root.is_dir():
            print(string("cli.pack_io_error"))
            return 1
        root.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        try:
            for target, name in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as output:
                    written.append(target)
                    output.write(bundle.read_entry(name))
        except OSError:
            for target in written:
                target.unlink(missing_ok=True)
            raise
        return 0
    except CEVoiceDependencyUnavailableError as error:
        _print_pack_dependency_error(error)
    except CEVoiceError:
        print(string("cli.pack_invalid"))
    except OSError:
        print(string("cli.pack_io_error"))
    return 1


def _add_pack_entries(
    path: Path,
    source_names: list[str],
    program: str,
    insertion_position: Optional[int],
) -> int:
    """Append or insert source files into a validated pack."""
    from celune.cevoice import (
        SUPPORTED_PERSONA_FILENAMES,
        add_cevoice_entries,
    )
    from celune.exceptions import CEVoiceError

    try:
        bundle = _open_validated_pack(path)
    except CEVoiceDependencyUnavailableError as error:
        _print_pack_dependency_error(error)
        return 1
    except CEVoiceError:
        print(string("cli.pack_invalid"))
        return 1
    except OSError:
        print(string("cli.pack_io_error"))
        return 1

    if insertion_position is not None and insertion_position > len(bundle.entries) + 1:
        return _syntax_error(program, "tar")
    new_names: list[str] = []
    for source_name in source_names:
        source = Path(source_name)
        if not source.is_file():
            print(string("cli.pack_missing_file", path=source_name))
            return 1
        suffix = source.suffix.lower()
        if suffix not in {".wav", ".pt", ".md"} or (
            suffix == ".md" and source.name not in SUPPORTED_PERSONA_FILENAMES
        ):
            print(string("cli.pack_unsupported_file", name=source.name))
            return 1
        if suffix == ".pt" and bundle.is_indexed:
            from celune.cevoice import validate_v4_embedding

            try:
                validate_v4_embedding(source.name, source.read_bytes())
            except CEVoiceDependencyUnavailableError as error:
                _print_pack_dependency_error(error)
                return 1
            except CEVoiceError:
                print(string("cli.pack_update_failed"))
                return 1
            except OSError:
                print(string("cli.pack_io_error"))
                return 1
        new_names.append(_added_entry_name(source))
    existing_names = {entry.name.casefold() for entry in bundle.entries}
    seen_names: set[str] = set()
    for name in new_names:
        if name.casefold() in existing_names or name.casefold() in seen_names:
            print(string("cli.pack_duplicate", name=name))
            return 1
        seen_names.add(name.casefold())
    try:
        add_cevoice_entries(
            path,
            [Path(name) for name in source_names],
            insertion_position,
            validate_embeddings=False,
        )
        return 0
    except CEVoiceDependencyUnavailableError as error:
        _print_pack_dependency_error(error)
    except CEVoiceError:
        print(string("cli.pack_update_failed"))
    except OSError:
        print(string("cli.pack_io_error"))
    return 1


def _remove_pack_entries(
    path: Path,
    selectors: list[str],
    program: str,
    *,
    indexed: bool,
) -> int:
    """Resolve and remove exact names or 1-based selectors."""
    from celune.cevoice import remove_cevoice_entries
    from celune.exceptions import CEVoiceError

    try:
        bundle = _open_validated_pack(path)
    except CEVoiceDependencyUnavailableError as error:
        _print_pack_dependency_error(error)
        return 1
    except CEVoiceError:
        print(string("cli.pack_invalid"))
        return 1
    except OSError:
        print(string("cli.pack_io_error"))
        return 1

    entries = bundle.entries
    names: list[str] = []
    for selector in selectors:
        if indexed:
            exact = next(
                (entry.name for entry in entries if entry.name == selector),
                None,
            )
            if exact is not None:
                name = exact
            elif re.fullmatch(r"[0-9]+", selector):
                try:
                    index = int(selector)
                except ValueError:
                    return _selector_error(program, selector)
                if not 1 <= index <= len(entries):
                    return _selector_error(program, selector)
                name = entries[index - 1].name
            else:
                return _selector_error(program, selector)
        else:
            if selector not in {entry.name for entry in entries}:
                return _selector_error(program, selector)
            name = selector
        if name in names:
            return _selector_error(program, selector)
        names.append(name)
    try:
        remove_cevoice_entries(path, names, validate_embeddings=False)
        return 0
    except CEVoiceDependencyUnavailableError as error:
        _print_pack_dependency_error(error)
    except CEVoiceError:
        print(string("cli.pack_update_failed"))
    except OSError:
        print(string("cli.pack_io_error"))
    return 1


def _open_validated_pack(path: Path) -> "CEVoice":
    """Open a pack through CEVoice and validate every entry checksum."""
    from celune.cevoice import CEVoice

    bundle = CEVoice.open(path, validate_embeddings=False)
    for entry in bundle.entries:
        bundle.read_entry(entry.name)
    return bundle


def _print_pack_dependency_error(error: CEVoiceDependencyUnavailableError) -> None:
    """Report an unavailable optional dependency without rejecting the pack."""
    print(string("cli.pack_dependency_missing", dependency=error.dependency))


def _added_entry_name(path: Path) -> str:
    """Return the filename that a supported source will store in the pack."""
    suffix = path.suffix.lower()
    if suffix in {".wav", ".pt"}:
        return f"{path.stem}.{suffix[1:]}"
    return path.name


def _selector_error(program: str, selector: str) -> int:
    """Report a missing, repeated, or out-of-range removal selector."""
    print(string("cli.invalid_argument"))
    print(string("cli.pack_selector_missing", selector=selector))
    print(string("cli.tar_usage", program=program))
    return ExitCodes.EXIT_UNKNOWN_ARGS.value


def _syntax_error(program: str, command: str) -> int:
    """Report invalid CLI syntax using the shared unknown-argument code."""
    print(string("cli.invalid_argument"))
    print(
        string(
            "cli.ls_usage" if command == "ls" else "cli.tar_usage",
            program=program,
        )
    )
    return ExitCodes.EXIT_UNKNOWN_ARGS.value


def _print_help(program: str) -> None:
    """Print the focused `celune tar` operation reference."""
    print(string("cli.tar_help_title", program=program))
    for key in (
        "cli.tar_help_list",
        "cli.tar_help_extract",
        "cli.tar_help_remove",
        "cli.tar_help_delete",
        "cli.tar_help_append",
        "cli.tar_help_help",
    ):
        print(string(key, program=program))


def _handle_process_control(command: str, arguments: list[str], program: str) -> int:
    """Send a graceful lifecycle request to a Celune process."""
    if len(arguments) != 1:
        print(string("cli.control_usage", program=program))
        return EXIT_CODES.EXIT_UNKNOWN_ARGS.value

    try:
        pid = int(arguments[0])
        if pid <= 0:
            raise ValueError
    except ValueError:
        print(string("cli.control_usage", program=program))
        return EXIT_CODES.EXIT_UNKNOWN_ARGS.value

    try:
        from celune.process.control import send_process_control

        send_process_control(pid, cast(Literal["shutdown", "restart"], command))
    except (OSError, ValueError) as exc:
        print(
            f"{string('cli.control_failed', action=command, app_name=APP_NAME, pid=pid)}: {exc}"
        )
        return EXIT_CODES.EXIT_FAILURE.value

    print(string("cli.control_requested", action=command, app_name=APP_NAME, pid=pid))
    return EXIT_CODES.EXIT_SUCCESS.value


def main(argv: Optional[list[str]] = None) -> None:
    """Process arguments and perform an appropriate action.

    Args:
        argv: Arguments to be processed.
    """
    resolved_argv = normalize_argv0(argv)
    args = resolved_argv[1:]

    if args and args[0] == "__apply_update":
        if len(args) < 3:
            print(string("cli.apply_update_usage"))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)

        try:
            parent_pid = int(args[1])
        except ValueError:
            print(string("cli.invalid_launcher_pid"))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)

        launcher_path = Path(args[2]).resolve()
        try:
            from celune.updater import apply_update_and_restart

            sys.exit(apply_update_and_restart(parent_pid, launcher_path, args[3:]))
        except Exception as exc:
            from celune.utils import format_error_message

            print(
                format_error_message(
                    string("cli.apply_launcher_update_failed", app_name=APP_NAME),
                    exc,
                    INITIAL_LOG_LEVEL,
                )
            )
            sys.exit(EXIT_CODES.EXIT_FAILURE.value)

    if args and args[0] == "cedts":
        from celune.cedts.worker import main as cedts_worker_main

        sys.exit(cedts_worker_main(args[1:]))
    if args and args[0] in {"shutdown", "restart"}:
        sys.exit(_handle_process_control(args[0], args[1:], resolved_argv[0]))

    if LAUNCHED_VIA_LAUNCHER:
        from celune.association import register_pack_associations

        register_pack_associations()

    if not args:
        if _stdin_is_piped():
            piped_input = sys.stdin.read()
            if piped_input:
                from celune.cli import run_piped_speech

                sys.exit(run_piped_speech(piped_input))
        start()
    elif len(args) == 1 and Path(args[0]).suffix.casefold() in {".cechar", ".cevoice"}:
        start(voice_pack=Path(args[0]).expanduser().resolve())
    elif len(args) == 1 and Path(args[0]).suffix.casefold() == ".cesn":
        start(score_file=Path(args[0]).expanduser().resolve())
    elif args[0] in {"start", "run"}:
        allowed_args = {"--verbose", "-v", "--debug", "--test", "-t"}
        value_args = [arg for arg in args[1:] if arg.startswith("--log-level=")]
        if any(arg not in allowed_args for arg in args[1:] if arg not in value_args):
            print(string("cli.invalid_argument"))
            print()
            print(string("cli.start_usage", program=resolved_argv[0], command=args[0]))
            print(string("cli.start_description", app_name=APP_NAME))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)
        requested_levels = [
            arg.partition("=")[2] for arg in value_args if arg.partition("=")[2]
        ]
        if len(requested_levels) > 1:
            print(string("cli.invalid_argument"))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)
        if (
            requested_levels
            and normalize_log_level(requested_levels[0]) != requested_levels[0].lower()
        ):
            print(string("cli.invalid_argument"))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)
        requested_log_level = (
            requested_levels[0]
            if requested_levels
            else "debug"
            if "--debug" in args[1:]
            else "verbose"
            if any(arg in {"--verbose", "-v"} for arg in args[1:])
            else None
        )
        testing = any(arg in {"--test", "-t"} for arg in args[1:])
        start(log_level=requested_log_level, testing=testing)
    elif args[0] == "config":
        handle_config(args[1:], resolved_argv[0])
    elif args[0] == "test":
        handle_test(args[1:], resolved_argv[0])
    elif args[0] == "ls":
        sys.exit(handle_ls_command(args[1:], resolved_argv[0]))
    elif args[0] == "tar":
        sys.exit(handle_tar_command(args[1:], resolved_argv[0]))
    elif args[0] == "doctor":
        if len(args) > 1 and args[1] != "--fix":
            print(string("cli.invalid_argument"))
            print()
            print(string("cli.doctor_usage", program=resolved_argv[0]))
            print(string("cli.doctor_description", app_name=APP_NAME))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)
        sys.exit(run_doctor(resolved_argv))
    elif args[0] in {"help", "--help", "-h"}:
        if len(args) > 1:
            print(string("cli.too_many_arguments"))
            print()
            print(string("cli.help_usage", program=resolved_argv[0]))
            print(string("cli.help_description"))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)

        print(string("cli.help_main_usage", program=resolved_argv[0]))
        print()
        print(string("cli.help_available_commands"))
        command_help = (
            (
                string("cli.help_start_command"),
                string("cli.start_description", app_name=APP_NAME),
            ),
            (
                string("cli.help_shutdown_command"),
                string("cli.help_shutdown_description", app_name=APP_NAME),
            ),
            (
                string("cli.help_restart_command"),
                string("cli.help_restart_description", app_name=APP_NAME),
            ),
            (
                string("cli.help_test_command"),
                string("cli.help_test_description"),
            ),
            (
                string("cli.help_config_command"),
                string("cli.config_description", app_name=APP_NAME),
            ),
            (
                string("cli.help_ls_command"),
                string("cli.help_ls_description"),
            ),
            (
                string("cli.help_tar_command"),
                string("cli.help_tar_description"),
            ),
            (
                string("cli.help_doctor_command"),
                string("cli.help_doctor_description", app_name=APP_NAME),
            ),
            (
                string("cli.help_help_command"),
                string("cli.help_description"),
            ),
            (
                string("cli.help_version_command"),
                string("cli.version_description", app_name=APP_NAME),
            ),
        )
        command_column = max(len(command) for command, _ in command_help) + 2
        for command, description in command_help:
            print(f"{command:<{command_column}}{description}")
        print()
        print(string("cli.help_piped_input", program=resolved_argv[0]))
        print(string("cli.help_parameter_note", program=resolved_argv[0]))
        print(string("cli.help_subcommand_note", program=resolved_argv[0]))
        print()
        print(string("cli.help_default_start", app_name=APP_NAME))
    elif args[0] in {"version", "--version", "-v"}:
        if len(args) > 1:
            print(string("cli.too_many_arguments"))
            print()
            print(string("cli.version_usage", program=resolved_argv[0]))
            print(string("cli.version_description", app_name=APP_NAME))
            sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)

        version, revision = _display_version()
        if revision:
            print(
                f"{APP_NAME} {version.split('+', maxsplit=1)[0]} ({revision.rstrip('*')})"
            )
        else:
            print(f"{APP_NAME} {version}")
        print(__tagline__)

        if not running_compiled() and not is_git_checkout(PROJECT_ROOT):
            print()
            print(string("git.checkout_missing"))
            print(git_checkout_hint())

        if "dirty" in revision:
            print()
            print(string("cli.modified_version_note", app_name=APP_NAME))
    else:
        print(string("cli.unknown_command_or_argument"))
        print(string("cli.run_help_hint", program=resolved_argv[0]))
        sys.exit(EXIT_CODES.EXIT_UNKNOWN_ARGS.value)
