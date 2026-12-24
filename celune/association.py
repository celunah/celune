# SPDX-License-Identifier: Apache-2.0
"""Windows file associations for Celune character packs."""

import os
import sys
import ctypes
import importlib
from pathlib import Path
from collections.abc import Callable
from typing import Optional, Protocol, cast
from contextlib import AbstractContextManager

_CLASSES_ROOT = r"Software\Classes"
_CHARACTER_PACK_PROG_ID = "Celune.CharacterPack"
_CHARACTER_PACK_DESCRIPTION = "Celune character pack"
_CHARACTER_PACK_EXTENSIONS = (".cechar", ".cevoice")
_ASSOCIATION_CHANGED = 0x08000000
_NOTIFY_IDLIST = 0x0000


class _WindowsRegistry(Protocol):
    """Registry operations used by character-pack association setup."""

    HKEY_CURRENT_USER: object
    KEY_WRITE: int
    REG_SZ: int
    CreateKeyEx: Callable[[object, str, int, int], AbstractContextManager[object]]
    SetValueEx: Callable[[object, str, int, int, str], None]


def _windows_registry() -> Optional[_WindowsRegistry]:
    """Load the Windows registry surface when the runtime provides it."""
    try:
        registry = importlib.import_module("winreg")
    except ImportError:
        return None
    return cast(_WindowsRegistry, registry)


def register_pack_associations() -> bool:
    """Register CECHAR and CEVOICE files to open with the active Windows launcher.

    Returns:
        bool: Whether the current-user association was registered.
    """
    if sys.platform != "win32":
        return False

    launcher_value = os.environ.get("CELUNE_LAUNCHER_EXE", "")
    if not launcher_value:
        return False

    launcher = Path(launcher_value)
    try:
        launcher = launcher.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    if not launcher.is_file():
        return False

    return _register_pack_associations(launcher)


def _register_pack_associations(launcher: Path) -> bool:
    """Write character-pack associations when the registry is available."""
    windows_registry = _windows_registry()
    if windows_registry is None:
        return False

    registry = windows_registry
    create_key = registry.CreateKeyEx
    set_value = registry.SetValueEx
    current_user = registry.HKEY_CURRENT_USER
    key_write = registry.KEY_WRITE
    registry_string = registry.REG_SZ

    try:
        with create_key(
            current_user,
            rf"{_CLASSES_ROOT}\{_CHARACTER_PACK_PROG_ID}",
            0,
            key_write,
        ) as key:
            set_value(
                key,
                "",
                0,
                registry_string,
                _CHARACTER_PACK_DESCRIPTION,
            )

        with create_key(
            current_user,
            rf"{_CLASSES_ROOT}\{_CHARACTER_PACK_PROG_ID}\DefaultIcon",
            0,
            key_write,
        ) as key:
            set_value(
                key,
                "",
                0,
                registry_string,
                f'"{launcher}",0',
            )

        with create_key(
            current_user,
            rf"{_CLASSES_ROOT}\{_CHARACTER_PACK_PROG_ID}\shell\open\command",
            0,
            key_write,
        ) as key:
            set_value(
                key,
                "",
                0,
                registry_string,
                f'"{launcher}" "%1"',
            )

        for extension in _CHARACTER_PACK_EXTENSIONS:
            with create_key(
                current_user,
                rf"{_CLASSES_ROOT}\{extension}",
                0,
                key_write,
            ) as key:
                set_value(
                    key,
                    "",
                    0,
                    registry_string,
                    _CHARACTER_PACK_PROG_ID,
                )
    except OSError:
        return False

    _notify_shell()
    return True


def _notify_shell() -> None:
    """Tell Windows Explorer that the current-user associations changed."""
    windll = getattr(ctypes, "windll", None)
    shell32 = getattr(windll, "shell32", None)
    notify = getattr(shell32, "SHChangeNotify", None)
    if notify is None:
        return

    try:
        notify(_ASSOCIATION_CHANGED, _NOTIFY_IDLIST, None, None)
    except (AttributeError, OSError):
        return
