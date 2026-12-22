# SPDX-License-Identifier: Apache-2.0
"""Celune backend initialization manager."""

from typing import Any, Optional, Union
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from dataclasses import replace

from .base import CeluneBackend
from ...utils import discard
from ..environment import BACKEND_MANIFESTS, BackendManifest, backend_manifest
from ...typing.aliases import LogLevel, LogCallback
from ...typing.backends import BackendModel

__all__ = [
    "BACKENDS",
    "BACKEND_MANIFESTS",
    "BackendManifest",
    "BackendModel",
    "CeluneBackend",
    "backend_manifest",
    "get_version",
    "resolve_backend",
]

BACKENDS = {
    "mini": ("celune.backends.tts.mini", "Mini"),
    "qwen3": ("celune.backends.tts.qwen3", "Qwen3"),
    "fireredtts3": ("celune.backends.tts.firered", "FireRedTTS3"),
    "dotstts": ("celune.backends.tts.dots.tts", "DotsTtsMF"),
    "voxcpm2": ("celune.backends.tts.voxcpm2", "VoxCPM2"),
    "ming3": ("celune.backends.tts.ming3", "Ming3"),
    "zonos3": ("celune.backends.tts.zonos3", "Zonos3"),
    "soulxsinger": ("celune.backends.tts.soulx.singer", "SoulXSinger"),
}


def _default_log(
    msg: str,
    severity: str = "info",
    *,
    loglevel: LogLevel = "info",
) -> None:
    """Default log signature for type checking."""
    discard(msg)
    discard(severity)
    discard(loglevel)


def get_version(package: str) -> str:
    """Get an installed package version.

    Args:
        package: The package name to resolve through import metadata.

    Returns:
        str: The installed package version, or ``"unknown"`` when the package cannot be found.
    """
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def resolve_backend(
    backend_name: Union[str, type[CeluneBackend], CeluneBackend],
    log: Optional[LogCallback] = None,
    fatal: Optional[Callable[[], None]] = None,
    startup_progress_callback: Optional[Callable[[str], None]] = None,
    **backend_kwargs: Any,
) -> CeluneBackend:
    """Resolve a backend specification into a backend instance.

    Args:
        backend_name: A backend name, backend class, or backend instance.
        log: Optional log callback to expose during backend construction.
        fatal: Optional fatal callback to expose during backend construction.
        startup_progress_callback: Optional immediate callback for isolated environment setup.
        **backend_kwargs: Backend-specific constructor options.

    Returns:
        CeluneBackend: The resolved backend instance.

    Raises:
        ValueError: The named backend is unknown.
        TypeError: The backend specification is not a supported type.
    """
    if log is None:
        log = _default_log

    if isinstance(backend_name, CeluneBackend):
        backend_name.bind_fatal(fatal)
        return backend_name

    if isinstance(backend_name, type) and issubclass(backend_name, CeluneBackend):
        return backend_name(log=log, fatal=fatal, **backend_kwargs)

    if isinstance(backend_name, str):
        key = backend_name.strip().lower()

        if key not in BACKENDS:
            raise ValueError(
                f"unknown backend: {backend_name} "
                f"(available: {', '.join(BACKENDS.keys())})"
            )

        if key not in BACKEND_MANIFESTS:
            raise ValueError(
                f"unknown backend: {backend_name} "
                f"(available: {', '.join(BACKENDS.keys())})"
            )

        from ...cedts.remote import RemoteBackendProxy

        effective_runtime = backend_kwargs.get("effective_inference_mode")
        manifest = BACKEND_MANIFESTS[key]
        if isinstance(effective_runtime, str):
            manifest = replace(manifest, runtime=effective_runtime)
        return RemoteBackendProxy(
            manifest,
            log=log,
            fatal=fatal,
            startup_progress_callback=startup_progress_callback,
            **backend_kwargs,
        )

    raise TypeError(
        "'backend_name' must be a backend instance, backend type, or backend name string"
    )
