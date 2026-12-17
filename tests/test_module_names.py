# SPDX-License-Identifier: Apache-2.0
"""Tests for Celune source module naming conventions."""

from pathlib import Path


def test_celune_module_stems_are_single_words() -> None:
    """Keep compound source names represented by subpackages, not underscores."""
    package = Path(__file__).resolve().parents[1] / "celune"
    special_modules = {"__init__", "__main__"}
    invalid_modules = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if path.stem not in special_modules and "_" in path.stem.lstrip("_")
    )

    assert not invalid_modules, (
        "Celune module names must be one word or use a one-word subpackage: "
        f"{', '.join(invalid_modules)}"
    )
