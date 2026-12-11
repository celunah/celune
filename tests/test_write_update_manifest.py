# SPDX-License-Identifier: Apache-2.0
"""Tests for compiled bundle update metadata generation."""

import json
from pathlib import Path

from scripts.write_update_manifest import sha256_file, write_manifest


def test_update_manifest_records_the_build_branch(tmp_path: Path) -> None:
    """Store the source branch for compiled runtime diagnostics."""
    executable = tmp_path / "celune-bin.exe"
    executable.write_bytes(b"compiled runtime")

    write_manifest(
        output_dir=tmp_path,
        version="5.3.0",
        revision="0123456789abcdef",
        artifact="Celune-test-x64",
        filenames=[executable.name],
        branch="5.4/unified-voice",
    )

    manifest = json.loads((tmp_path / "celune-update.json").read_text(encoding="utf-8"))
    assert manifest["branch"] == "5.4/unified-voice"
    assert manifest["revision"] == "0123456789abcdef"
    assert manifest["files"] == {"celune-bin.exe": sha256_file(executable)}
