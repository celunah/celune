# SPDX-License-Identifier: Apache-2.0
"""Synchronize pre-push dependencies before running the shared CI suite."""

from __future__ import annotations

import platform
import re
import subprocess
import sys
import tomllib
from collections.abc import Collection, Mapping
from importlib import metadata
from pathlib import Path
from typing import Optional, TypedDict, cast

import configure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CUDA_PACKAGES = ("torch", "torchaudio", "torchvision")


class _LockedDependency(TypedDict):
    name: str


_LockedProject = TypedDict(
    "_LockedProject",
    {
        "name": str,
        "optional-dependencies": dict[str, list[_LockedDependency]],
    },
    total=False,
)


class _Lock(TypedDict):
    package: list[_LockedProject]


def _normalize_name(name: str) -> str:
    """Normalize a distribution name using Python package-name rules."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed_versions() -> dict[str, str]:
    """Return installed distribution versions keyed by normalized name."""
    installed: dict[str, str] = {}
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            installed[_normalize_name(name)] = distribution.version
    return installed


def _pytorch_index(installed: Mapping[str, str]) -> Optional[str]:
    """Find one CUDA wheel tag among the installed PyTorch distributions."""
    tags = {
        tag
        for package in _CUDA_PACKAGES
        if package in installed
        for tag in re.findall(r"cu\d+", installed[package].partition("+")[2].lower())
    }
    if len(tags) > 1:
        joined_tags = ", ".join(sorted(tags))
        raise ValueError(f"conflicting PyTorch CUDA wheel tags: {joined_tags}")
    if not tags:
        return None

    tag = next(iter(tags))
    if tag not in configure.PYTORCH_INDEXES:
        raise ValueError(f"unsupported PyTorch CUDA wheel tag: {tag}")
    return tag


def _installed_extras(
    lock_path: Path,
    installed_names: Collection[str],
) -> tuple[str, ...]:
    """Return non-CUDA extras whose locked dependencies are all installed."""
    try:
        data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"could not read {lock_path}: {error}") from error

    lock = cast(_Lock, data)
    project = next(
        (package for package in lock["package"] if package.get("name") == "celune"),
        None,
    )
    if project is None:
        raise ValueError(f"Celune project entry is missing from {lock_path}")

    installed = {_normalize_name(name) for name in installed_names}
    extras = project.get("optional-dependencies", {})
    retained: list[str] = []
    for extra, dependencies in extras.items():
        if extra == "all" or extra in configure.PYTORCH_INDEXES:
            continue
        names = {_normalize_name(dependency["name"]) for dependency in dependencies}
        if names and names <= installed:
            retained.append(extra)
    return tuple(sorted(retained))


def _sync_command(
    system_name: str,
    uv: Path,
    cuda_index: Optional[str],
    installed_names: Collection[str],
    lock_path: Path,
) -> list[str]:
    """Build the locked uv synchronization command for the current environment."""
    selected_cuda_index = cuda_index or configure.DEFAULT_PYTORCH_INDEX
    command = configure.sync_arguments(system_name, uv, selected_cuda_index)
    selected_extras = {
        command[index + 1]
        for index, argument in enumerate(command[:-1])
        if argument == "--extra"
    }
    for extra in _installed_extras(lock_path, installed_names):
        if extra not in selected_extras:
            command.extend(("--extra", extra))
    command.extend(("--locked", "--exact"))
    return command


def _run(command: list[str]) -> int:
    """Run one pre-push command without consuming Git's ref stream."""
    print(f"+ {' '.join(command)}")
    try:
        return subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            check=False,
        ).returncode
    except OSError as error:
        print(f"Error: could not run {command[0]}: {error}", file=sys.stderr)
        return 1


def main() -> int:
    """Synchronize selected extras and then run the repository CI checks."""
    system_name = platform.system()
    if system_name not in {"Linux", "Windows"}:
        print(f"Error: pre-push checks are unsupported on {system_name}")
        return 1

    uv = configure.resolve_uv()
    if uv is None:
        print("Error: uv could not be found")
        return 1

    installed = _installed_versions()
    try:
        cuda_index = _pytorch_index(installed)
        command = _sync_command(
            system_name,
            uv,
            cuda_index,
            installed,
            PROJECT_ROOT / "uv.lock",
        )
    except (KeyError, ValueError) as error:
        print(f"Error: {error}")
        return 1

    sync_status = _run(command)
    if sync_status != 0:
        return sync_status

    return _run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_ci.py")])


if __name__ == "__main__":
    sys.exit(main())
