# SPDX-License-Identifier: Apache-2.0
"""Windows file associations for Celune character packs."""

import os
import sys
import ctypes
from pathlib import Path

_CLASSES_ROOT = r"Software\Classes"
_CHARACTER_PACK_PROG_ID = "Celune.CharacterPack"
_CHARACTER_PACK_DESCRIPTION = "Celune character pack"
_CHARACTER_PACK_EXTENSIONS = (".cechar", ".cevoice")
_ASSOCIATION_CHANGED = 0x08000000
_NOTIFY_IDLIST = 0x0000


def register_pack_associations() -> bool:
    """Register CECHAR and CEVOICE files to open with the active Windows launcher.

    Returns:
        bool: Whether the current-user association was registered.
    """
    if sys.platform != "win32":
        return False

    launcher_value = os.environ.get("CELUNE_LAUNCHER_EXE")
    if not launcher_value:
        return False

    try:
        launcher = Path(launcher_value).resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    if not launcher.is_file():
        return False

    import winreg

    try:
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            rf"{_CLASSES_ROOT}\{_CHARACTER_PACK_PROG_ID}",
            0,
            winreg.KEY_WRITE,
        ) as key:
            winreg.SetValueEx(
                key,
                "",
                0,
                winreg.REG_SZ,
                _CHARACTER_PACK_DESCRIPTION,
            )

        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            rf"{_CLASSES_ROOT}\{_CHARACTER_PACK_PROG_ID}\DefaultIcon",
            0,
            winreg.KEY_WRITE,
        ) as key:
            winreg.SetValueEx(
                key,
                "",
                0,
                winreg.REG_SZ,
                f'"{launcher}",0',
            )

        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            rf"{_CLASSES_ROOT}\{_CHARACTER_PACK_PROG_ID}\shell\open\command",
            0,
            winreg.KEY_WRITE,
        ) as key:
            winreg.SetValueEx(
                key,
                "",
                0,
                winreg.REG_SZ,
                f'"{launcher}" "%1"',
            )

        for extension in _CHARACTER_PACK_EXTENSIONS:
            with winreg.CreateKeyEx(
                winreg.HKEY_CURRENT_USER,
                rf"{_CLASSES_ROOT}\{extension}",
                0,
                winreg.KEY_WRITE,
            ) as key:
                winreg.SetValueEx(
                    key,
                    "",
                    0,
                    winreg.REG_SZ,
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
