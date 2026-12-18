# SPDX-License-Identifier: Apache-2.0
"""Management of isolated dependency environments for Celune backends."""

import os
import sys
import json
import time
import shutil
import hashlib
import platform
import importlib
import contextlib
import subprocess
from pathlib import Path
from typing import Optional
from collections.abc import Callable, Generator
from dataclasses import asdict, dataclass


from ..i18n import string
from ..paths import backend_environments_dir, temp_directory_environment
from ..typing.aliases import LogCallback
from ..exceptions import BackendEnvironmentError as _BackendEnvironmentError

__all__ = [
    "BACKEND_MANIFESTS",
    "BackendEnvironment",
    "BackendEnvironmentManager",
    "BackendManifest",
    "backend_manifest",
    "exclusive_lock",
]

_WORKER_SHARED_REQUIREMENTS = (
    "GitPython>=3.1.59,<4.0",
    "lingua-language-detector>=2.2.0,<3.0.0",
    "librosa==0.11.0",
    "llvmlite==0.47.0",
    "numpy",
    "numba==0.65.1",
    "pillow",
    "platformdirs",
    "psutil",
    "sounddevice",
    "soundfile",
    "zstandard",
)
_WORKER_HUGGINGFACE_REQUIREMENTS = (
    "huggingface-hub>=0.36,<1.0.0",
    "hf-xet",
    "transformers>=4.56,<5.0.0",
    *_WORKER_SHARED_REQUIREMENTS,
)
_SOULX_WORKER_HUGGINGFACE_REQUIREMENTS = (
    "huggingface-hub>=0.36,<1.0.0",
    "hf-xet",
    "transformers==4.45.2",
    *_WORKER_SHARED_REQUIREMENTS,
)
_FIRERED_WORKER_HUGGINGFACE_REQUIREMENTS = (
    "huggingface-hub>=1.5.0,<2.0.0",
    "hf-xet",
    "transformers==5.6.2",
    *_WORKER_SHARED_REQUIREMENTS,
)
_MAIN_BRANCH_PYTORCH_REQUIREMENTS = (
    "torch==2.11.0+cu128",
    "torchaudio==2.11.0+cu128",
    "torchvision==0.26.0+cu128",
)
_TTS_PYTORCH_REQUIREMENTS = (
    *_MAIN_BRANCH_PYTORCH_REQUIREMENTS,
    "torchao==0.17.0",
)
_ZONOS3_PYTORCH_REQUIREMENTS = (
    "torch==2.9.1+cu128",
    "torchaudio==2.9.1+cu128",
)
_ZONOS3_ICU_REQUIREMENT = (
    "pyicu-wheels==2.15.2" if os.name == "nt" else "pyicu-wheels>=2.14,<2.15"
)
_ZONOS3_UV_OVERRIDES = ("pyicu-wheels==2.15.2",) if os.name == "nt" else ()
_PYTORCH_INDEX_URLS = (
    "https://pypi.org/simple",
    "https://download.pytorch.org/whl/cu128",
)
_UV_HTTP_TIMEOUT_SECONDS = 300
_UV_OPERATION_TIMEOUT_SECONDS = 900.0
_DEFAULT_BACKEND_PYTHON = "3.13"


@dataclass(frozen=True)
class BackendManifest:
    """Describe one backend's independently installable dependency set."""

    backend_id: str
    kind: str
    requirements: tuple[str, ...]
    backend_module: str
    backend_class: str
    python: Optional[str] = None
    runtime: Optional[str] = None
    index_urls: tuple[str, ...] = ()
    find_links: tuple[str, ...] = ()
    ignore_uv_sources: bool = False
    revision: int = 1
    supports_audio_cpp: bool = False
    requires_audio_cpp: bool = False
    uv_overrides: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate audio.cpp backend declarations."""
        if self.requires_audio_cpp and not self.supports_audio_cpp:
            raise ValueError(
                f"backend '{self.backend_id}' requires audio.cpp but does not support it"
            )

    def fingerprint(self) -> str:
        """Return the stable environment fingerprint for this manifest."""
        manifest_data = asdict(self)
        if not self.uv_overrides:
            manifest_data.pop("uv_overrides", None)
        if not self.ignore_uv_sources:
            manifest_data.pop("ignore_uv_sources", None)
        payload = {
            "manifest": manifest_data,
            "machine": platform.machine().lower(),
            "platform": sys.platform,
            "python": self.python or _DEFAULT_BACKEND_PYTHON,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class BackendEnvironment:
    """Describe an installed backend environment."""

    manifest: BackendManifest
    root: Path

    @property
    def virtualenv(self) -> Path:
        """Return the virtual environment directory."""
        return self.root / "venv"

    @property
    def python(self) -> Path:
        """Return the environment's Python executable."""
        if os.name == "nt":
            return self.virtualenv / "Scripts" / "python.exe"
        return self.virtualenv / "bin" / "python"

    @property
    def metadata_path(self) -> Path:
        """Return the environment manifest path."""
        return self.root / "manifest.json"

    @property
    def is_ready(self) -> bool:
        """Return whether the environment has a usable interpreter and manifest."""
        return self.python.is_file() and self.metadata_path.is_file()


BACKEND_MANIFESTS = {
    "mini": BackendManifest(
        backend_id="mini",
        kind="tts",
        requirements=(
            *_TTS_PYTORCH_REQUIREMENTS,
            *_WORKER_HUGGINGFACE_REQUIREMENTS,
            "pocket-tts>=3.2.0",
        ),
        backend_module="celune.backends.tts.mini",
        backend_class="Mini",
        index_urls=_PYTORCH_INDEX_URLS,
        supports_audio_cpp=True,
    ),
    "qwen3": BackendManifest(
        backend_id="qwen3",
        kind="tts",
        requirements=(
            *_TTS_PYTORCH_REQUIREMENTS,
            *_WORKER_HUGGINGFACE_REQUIREMENTS,
            "faster-qwen3-tts>=0.3.2,<0.4.0",
        ),
        backend_module="celune.backends.tts.qwen3",
        backend_class="Qwen3",
        index_urls=_PYTORCH_INDEX_URLS,
        supports_audio_cpp=True,
    ),
    "fireredtts3": BackendManifest(
        backend_id="fireredtts3",
        kind="tts",
        requirements=(
            *_TTS_PYTORCH_REQUIREMENTS,
            *_FIRERED_WORKER_HUGGINGFACE_REQUIREMENTS,
            "einops==0.8.2",
            "regex",
            "torchcodec==0.16.0",
        ),
        backend_module="celune.backends.tts.firered",
        backend_class="FireRedTTS3",
        index_urls=_PYTORCH_INDEX_URLS,
    ),
    "dotstts": BackendManifest(
        backend_id="dotstts",
        kind="tts",
        requirements=(
            *_TTS_PYTORCH_REQUIREMENTS,
            *_WORKER_HUGGINGFACE_REQUIREMENTS,
            "dots.tts @ git+https://github.com/celunah/dots.tts",
        ),
        backend_module="celune.backends.tts.dots.tts",
        backend_class="DotsTtsMF",
        python="3.13",
        index_urls=_PYTORCH_INDEX_URLS,
        supports_audio_cpp=True,
    ),
    "voxcpm2": BackendManifest(
        backend_id="voxcpm2",
        kind="tts",
        requirements=(
            *_TTS_PYTORCH_REQUIREMENTS,
            *_WORKER_HUGGINGFACE_REQUIREMENTS,
            "voxcpm @ git+https://github.com/celunah/VoxCPM.git@fix/latent-consistency",
        ),
        backend_module="celune.backends.tts.voxcpm2",
        backend_class="VoxCPM2",
        python="3.13",
        index_urls=_PYTORCH_INDEX_URLS,
        supports_audio_cpp=True,
    ),
    "ming3": BackendManifest(
        backend_id="ming3",
        kind="tts",
        requirements=(
            *_TTS_PYTORCH_REQUIREMENTS,
            *_WORKER_HUGGINGFACE_REQUIREMENTS,
        ),
        backend_module="celune.backends.tts.ming3",
        backend_class="Ming3",
        index_urls=_PYTORCH_INDEX_URLS,
        supports_audio_cpp=True,
        requires_audio_cpp=True,
    ),
    "zonos3": BackendManifest(
        backend_id="zonos3",
        kind="tts",
        requirements=(
            *_ZONOS3_PYTORCH_REQUIREMENTS,
            *_WORKER_SHARED_REQUIREMENTS,
            "descript-audio-codec==1.0.0",
            "fastapi",
            "huggingface-hub>=0.36,<1.0.0",
            "hf-xet",
            "kernels>=0.12.1",
            "lmdb>=1.4",
            "omegaconf",
            "pydantic>=2",
            _ZONOS3_ICU_REQUIREMENT,
            "pyyaml",
            "tokenizers",
            "transformers>=4.56.0,<=4.57.3",
            "zyphra-textnorm==0.2.0",
            (
                "zonos3 @ git+https://github.com/Zyphra/"
                "ZONOS3-Mini.git@a50e14117d99181ba7f28047b451ba03ba1a09a9#subdirectory=model"
            ),
        ),
        backend_module="celune.backends.tts.zonos3",
        backend_class="Zonos3",
        python="3.13",
        index_urls=_PYTORCH_INDEX_URLS,
        uv_overrides=_ZONOS3_UV_OVERRIDES,
    ),
    "soulxsinger": BackendManifest(
        backend_id="soulxsinger",
        kind="tts",
        requirements=(
            *_TTS_PYTORCH_REQUIREMENTS,
            *_SOULX_WORKER_HUGGINGFACE_REQUIREMENTS,
            "accelerate",
            "omegaconf==2.3.0",
            "scipy",
            "iso639-lang>=2.0.0,<3.0.0",
            "tqdm",
        ),
        backend_module="celune.backends.tts.soulx.singer",
        backend_class="SoulXSinger",
        python="3.13",
        index_urls=_PYTORCH_INDEX_URLS,
    ),
    "seed-vc": BackendManifest(
        backend_id="seed-vc",
        kind="vc",
        requirements=(
            *_MAIN_BRANCH_PYTORCH_REQUIREMENTS,
            *_WORKER_HUGGINGFACE_REQUIREMENTS,
            "seed-vc @ git+https://github.com/celunah/seed-vc.git",
        ),
        backend_module="celune.backends.vc.seedvc",
        backend_class="CeluneSeedVCBackend",
        index_urls=_PYTORCH_INDEX_URLS,
    ),
}


def backend_manifest(backend_id: str) -> BackendManifest:
    """Return the manifest registered for one backend ID.

    Args:
        backend_id: The backend identifier to resolve.

    Returns:
        BackendManifest: The backend's dependency manifest.

    Raises:
        KeyError: If no manifest is registered for ``backend_id``.
    """
    return BACKEND_MANIFESTS[backend_id.strip().lower()]


@contextlib.contextmanager
def exclusive_lock(path: Path, timeout: float) -> Generator[None, None, None]:
    """Acquire a process-released cross-process lock backed by one file."""
    started = time.monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        handle = path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt  # pylint: disable=E0401

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl = importlib.import_module("fcntl")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError):
            handle.close()
            if time.monotonic() - started >= timeout:
                raise _BackendEnvironmentError(
                    f"Timed out waiting for backend environment lock: {path}"
                ) from None
            time.sleep(0.1)
        else:
            break

    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            if os.name == "nt":
                import msvcrt  # pylint: disable=E0401

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl = importlib.import_module("fcntl")
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


class BackendEnvironmentManager:
    """Create and locate backend environments in Celune's AppData directory."""

    def __init__(
        self,
        root: Optional[Path] = None,
        uv_executable: Optional[str] = None,
        lock_timeout: float = 300.0,
        uv_timeout: float = _UV_OPERATION_TIMEOUT_SECONDS,
    ) -> None:
        self.root = root or backend_environments_dir(create=True)
        self.uv_executable = uv_executable or shutil.which("uv")
        self.lock_timeout = lock_timeout
        self.uv_timeout = uv_timeout

    def environment_for(self, manifest: BackendManifest) -> BackendEnvironment:
        """Return the deterministic environment location for a manifest."""
        return BackendEnvironment(
            manifest=manifest,
            root=self.root / manifest.backend_id / manifest.fingerprint(),
        )

    def ensure(
        self,
        manifest: BackendManifest,
        python_executable: Optional[str] = None,
        log_callback: Optional[LogCallback] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> BackendEnvironment:
        """Install a backend environment if it is not already ready.

        Args:
            manifest: The backend dependency manifest to install.
            python_executable: Optional Python interpreter used to create the venv.
            log_callback: Optional logger used for environment setup milestones.
            progress_callback: Optional immediate callback for startup progress.

        Returns:
            BackendEnvironment: The ready backend environment.

        Raises:
            BackendEnvironmentError: If uv is unavailable or installation fails.
        """
        environment = self.environment_for(manifest)
        lock_path = self.root / manifest.backend_id / ".install.lock"

        def report_progress(key: str) -> None:
            message = string(key, backend=manifest.backend_id)
            if progress_callback is not None:
                progress_callback(message)
            elif log_callback is not None:
                log_callback(message)

        if environment.is_ready:
            with exclusive_lock(lock_path, self.lock_timeout):
                self._remove_superseded_environments(environment)
            return environment

        report_progress("backend.environment_preparing")
        if self.uv_executable is None:
            raise _BackendEnvironmentError(
                "uv is required to install isolated backend environments"
            )

        with exclusive_lock(lock_path, self.lock_timeout):
            if environment.is_ready:
                report_progress("backend.environment_ready")
                self._remove_superseded_environments(environment)
                return environment

            environment.root.parent.mkdir(parents=True, exist_ok=True)
            temporary_root = environment.root.with_name(
                f"{environment.root.name}.install-{os.getpid()}"
            )
            shutil.rmtree(temporary_root, ignore_errors=True)
            try:
                temporary_root.mkdir(parents=True, exist_ok=True)
                virtualenv = temporary_root / "venv"
                report_progress("backend.environment_creating")
                self._run_uv(
                    "venv",
                    "--python",
                    python_executable or manifest.python or _DEFAULT_BACKEND_PYTHON,
                    str(virtualenv),
                )
                install_arguments = [
                    "pip",
                    "install",
                    "--no-config",
                    "--no-cache",
                    "--python",
                    str(self._python_path(virtualenv)),
                ]
                if manifest.ignore_uv_sources:
                    install_arguments.append("--no-sources")
                if manifest.index_urls:
                    install_arguments.extend(
                        [
                            "--index-strategy",
                            "unsafe-best-match",
                            "--index-url",
                            manifest.index_urls[0],
                        ]
                        + [
                            item
                            for index_url in manifest.index_urls[1:]
                            for item in ("--extra-index-url", index_url)
                        ]
                    )
                if manifest.find_links:
                    install_arguments.extend(
                        item
                        for find_link in manifest.find_links
                        for item in ("--find-links", find_link)
                    )
                if manifest.uv_overrides:
                    overrides_path = temporary_root / "uv-overrides.txt"
                    overrides_path.write_text(
                        "\n".join(manifest.uv_overrides) + "\n",
                        encoding="utf-8",
                    )
                    install_arguments.extend(("--overrides", str(overrides_path)))
                report_progress("backend.environment_installing")
                self._run_uv(*install_arguments, *manifest.requirements)
                metadata = {
                    "manifest": asdict(manifest),
                    "fingerprint": manifest.fingerprint(),
                }
                temporary_root.joinpath("manifest.json").write_text(
                    json.dumps(metadata, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                temporary_root.rename(environment.root)
            finally:
                shutil.rmtree(temporary_root, ignore_errors=True)

            if not environment.is_ready:
                raise _BackendEnvironmentError(
                    f"Backend environment was not created: {environment.root}"
                )
            self._remove_superseded_environments(environment)

        report_progress("backend.environment_ready")
        return environment

    @staticmethod
    def _remove_superseded_environments(environment: BackendEnvironment) -> None:
        """Remove prior fingerprinted environments for a ready backend."""
        try:
            candidates = tuple(environment.root.parent.iterdir())
        except OSError:
            return

        for candidate in candidates:
            if candidate == environment.root or not candidate.is_dir():
                continue
            if len(candidate.name) != 16 or any(
                character not in "0123456789abcdef" for character in candidate.name
            ):
                continue

            metadata_path = candidate / "manifest.json"
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            if not isinstance(metadata, dict):
                continue
            stored_manifest = metadata.get("manifest")
            if (
                not isinstance(stored_manifest, dict)
                or stored_manifest.get("backend_id") != environment.manifest.backend_id
                or stored_manifest.get("runtime") != environment.manifest.runtime
                or metadata.get("fingerprint") != candidate.name
            ):
                continue

            with contextlib.suppress(OSError):
                shutil.rmtree(candidate)

    @staticmethod
    def _python_path(virtualenv: Path) -> Path:
        """Return the interpreter path inside a virtual environment directory."""
        if os.name == "nt":
            return virtualenv / "Scripts" / "python.exe"
        return virtualenv / "bin" / "python"

    def _run_uv(self, *arguments: str) -> None:
        """Run one uv operation and convert failures into backend errors."""
        assert self.uv_executable is not None
        environment = os.environ.copy()
        environment.update(temp_directory_environment())

        for variable in tuple(environment):
            if variable.startswith(("PIP_", "UV_")):
                environment.pop(variable, None)
        environment["UV_HTTP_TIMEOUT"] = str(_UV_HTTP_TIMEOUT_SECONDS)
        for variable in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONUSERBASE",
            "PYTHONNOUSERSITE",
            "VIRTUAL_ENV",
        ):
            environment.pop(variable, None)
        try:
            subprocess.run(
                [self.uv_executable, *arguments],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.uv_timeout,
                env=environment,
            )
        except (
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as error:
            output = ""
            if isinstance(error, subprocess.CalledProcessError):
                output = (error.stderr or error.stdout or "").strip()
            elif isinstance(error, subprocess.TimeoutExpired):
                output = f"uv operation timed out after {self.uv_timeout:.1f} seconds"
            message = "Could not install backend dependencies."
            if output:
                message = f"{message}: {output}"
            raise _BackendEnvironmentError(message) from error
