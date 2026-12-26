# SPDX-License-Identifier: Apache-2.0
"""Tests for compiled bundle update metadata generation."""

import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from celune import signature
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


def test_manifest_signing_uses_an_external_release_catalog(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sign a manifest with a key recorded only in a build-local catalog."""
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    key_id = signature.signing_key_id(public_key)
    private_key_path = tmp_path / "release.pem"
    private_key_path.write_bytes(
        private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    catalog_path = tmp_path / "release_keyring.json"
    catalog_path.write_text(
        json.dumps({key_id: public_key.hex()}),
        encoding="utf-8",
    )
    executable = tmp_path / "celune-bin.exe"
    executable.write_bytes(b"signed runtime")
    monkeypatch.setattr(
        signature, "_runtime_release_keys", lambda: {key_id: public_key}
    )

    write_manifest(
        output_dir=tmp_path,
        version="5.3.0",
        revision="0123456789abcdef",
        artifact="Celune-test-x64",
        filenames=[executable.name],
        signing_key=private_key_path,
        key_catalog=catalog_path,
    )

    manifest = (tmp_path / "celune-update.json").read_bytes()
    signature_data = (tmp_path / "celune-update.sig").read_bytes()
    assert signature.verify_manifest_signature(manifest, signature_data)
