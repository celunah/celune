# SPDX-License-Identifier: Apache-2.0
"""Tests for Windows pack and singing-score file associations."""

import sys
from types import ModuleType, TracebackType
from typing import Self, Optional
from pathlib import Path
from unittest import mock

from celune import entrypoint, association


def _fake_winreg(writes: list[tuple[str, str, int, str]]) -> ModuleType:
    """Build a registry stub that records values written by the association code."""
    registry = ModuleType("winreg")
    registry.__dict__.update(
        {
            "HKEY_CURRENT_USER": object(),
            "KEY_WRITE": 1,
            "REG_SZ": 1,
            "CreateKeyEx": lambda root, key, reserved, access: _RegistryKey(key),
            "SetValueEx": lambda handle, name, reserved, value_type, value: (
                writes.append((handle.path, name, value_type, value))
            ),
        }
    )
    return registry


class _RegistryKey:
    """Minimal context manager used by the registry mock."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: Optional[type[BaseException]],
        _exc_value: Optional[BaseException],
        _traceback: Optional[TracebackType],
    ) -> None:
        return None


def test_register_pack_associations_creates_supported_file_handlers(
    tmp_path: Path,
) -> None:
    """Register pack and score extensions with quoted launcher commands."""
    launcher = tmp_path / "Celune App" / "celune.exe"
    launcher.parent.mkdir()
    launcher.touch()
    writes: list[tuple[str, str, int, str]] = []
    registry = _fake_winreg(writes)

    with (
        mock.patch.object(association.sys, "platform", "win32"),
        mock.patch.dict(
            association.os.environ,
            {"CELUNE_LAUNCHER_EXE": str(launcher)},
            clear=False,
        ),
        mock.patch.dict(sys.modules, {"winreg": registry}),
        mock.patch.object(association, "_notify_shell") as notify_shell,
    ):
        assert association.register_pack_associations()

    prog_id = "Celune.CharacterPack"
    registry_root = r"Software\Classes"
    assert (
        registry_root + "\\" + prog_id,
        "",
        1,
        "Celune character pack",
    ) in writes
    assert (
        registry_root + "\\" + prog_id + "\\DefaultIcon",
        "",
        1,
        f'"{launcher.resolve()}",0',
    ) in writes
    assert (
        registry_root + "\\" + prog_id + "\\shell\\open\\command",
        "",
        1,
        f'"{launcher.resolve()}" "%1"',
    ) in writes
    for extension in (".cechar", ".cevoice"):
        assert (registry_root + "\\" + extension, "", 1, prog_id) in writes

    singing_prog_id = "Celune.SingingScore"
    assert (
        registry_root + "\\" + singing_prog_id,
        "",
        1,
        "Celune singing score",
    ) in writes
    assert (
        registry_root + "\\" + singing_prog_id + "\\shell\\open\\command",
        "",
        1,
        f'"{launcher.resolve()}" "%1"',
    ) in writes
    assert (registry_root + "\\.cesn", "", 1, singing_prog_id) in writes
    notify_shell.assert_called_once_with()


def test_register_pack_associations_skips_non_windows_and_missing_launcher() -> None:
    """Avoid touching the registry outside packaged Windows launches."""
    with mock.patch.object(association.sys, "platform", "linux"):
        assert not association.register_pack_associations()

    with (
        mock.patch.object(association.sys, "platform", "win32"),
        mock.patch.dict(association.os.environ, {}, clear=True),
    ):
        assert not association.register_pack_associations()


def test_register_pack_associations_skips_when_winreg_is_unavailable(
    tmp_path: Path,
) -> None:
    """Skip registration safely when a Windows registry module is unavailable."""
    launcher = tmp_path / "celune.exe"
    launcher.touch()

    with (
        mock.patch.object(association.sys, "platform", "win32"),
        mock.patch.dict(
            association.os.environ,
            {"CELUNE_LAUNCHER_EXE": str(launcher)},
            clear=False,
        ),
        mock.patch.dict(sys.modules, {"winreg": None}),
    ):
        assert not association.register_pack_associations()


def test_main_registers_associations_for_launcher_invocations() -> None:
    """Use the file-association hook only on launches owned by Celune."""
    with (
        mock.patch.object(entrypoint, "LAUNCHED_VIA_LAUNCHER", True),
        mock.patch.object(entrypoint, "_stdin_is_piped", return_value=False),
        mock.patch.object(entrypoint, "start") as start,
        mock.patch.object(association, "register_pack_associations") as register,
    ):
        entrypoint.main(["celune"])

    start.assert_called_once_with()
    register.assert_called_once_with()


def test_main_opens_singing_scores_with_the_app(tmp_path: Path) -> None:
    """Forward double-clicked CESN paths to application startup."""
    score = tmp_path / "scores" / "evening.cesn"
    with (
        mock.patch.object(entrypoint, "LAUNCHED_VIA_LAUNCHER", True),
        mock.patch.object(entrypoint, "start") as start,
        mock.patch.object(association, "register_pack_associations"),
    ):
        entrypoint.main(["celune", str(score)])

    start.assert_called_once_with(score_file=score.expanduser().resolve())


def test_main_opens_character_packs_with_the_app(tmp_path: Path) -> None:
    """Forward double-clicked CEVOICE paths to application startup."""
    pack = tmp_path / "voice packs" / "character.cevoice"
    with (
        mock.patch.object(entrypoint, "LAUNCHED_VIA_LAUNCHER", True),
        mock.patch.object(entrypoint, "start") as start,
        mock.patch.object(association, "register_pack_associations"),
    ):
        entrypoint.main(["celune", str(pack)])

    start.assert_called_once_with(voice_pack=pack.expanduser().resolve())
