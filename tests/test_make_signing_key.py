# SPDX-License-Identifier: Apache-2.0
"""Tests for release signing-key creation."""

from __future__ import annotations

import os
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from celune import signature
from scripts import make_signing_key as signing_tool
from scripts.make_signing_key import (
    configure_signed_build,
    default_catalog_path,
    default_output_path,
    default_root_key_path,
    default_root_public_key_path,
    make_signing_key,
)


def _empty_project(root: Path) -> None:
    """Create a checkout with no release trust data."""
    (root / "celune" / "assets").mkdir(parents=True)
    (root / "launcher").mkdir()
    (root / "celune" / "constants.py").write_text(
        "# shared constants\n",
        encoding="utf-8",
    )
    (root / "launcher" / "release_keys.h").write_text(
        "#ifndef CELUNE_RELEASE_KEYS_H\n#define CELUNE_RELEASE_KEYS_H\n#endif\n",
        encoding="utf-8",
    )


def _private_key_bytes(private_key: Ed25519PrivateKey) -> bytes:
    """Serialize an Ed25519 key as an unencrypted PEM."""
    return private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _public_key_bytes(private_key: Ed25519PrivateKey) -> bytes:
    """Return raw Ed25519 public-key bytes."""
    return private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )


def test_generated_keys_and_catalog_stay_outside_the_checkout(
    tmp_path: Path,
) -> None:
    """Generate external trust data without modifying tracked source files."""
    project_root = tmp_path / "project"
    _empty_project(project_root)
    key_path = tmp_path / "home" / ".celune" / "release-signing-key.pem"
    root_path = tmp_path / "home" / ".celune" / "release-keyring-root.pem"
    catalog_path = tmp_path / "home" / ".celune" / "release_keyring.json"
    root_public_path = tmp_path / "home" / ".celune" / "release-keyring-root.pub"
    source_catalog = project_root / "celune" / "assets" / "release_keyring.json"
    source_python = project_root / "celune" / "constants.py"
    source_launcher = project_root / "launcher" / "release_keys.h"
    original_sources = {
        path: path.read_bytes() for path in (source_python, source_launcher)
    }

    key_id = make_signing_key(
        key_path,
        project_root,
        root_path,
        catalog_path,
        root_public_path,
    )

    private_key = serialization.load_pem_private_key(
        key_path.read_bytes(),
        password=None,
    )
    root_private_key = serialization.load_pem_private_key(
        root_path.read_bytes(),
        password=None,
    )
    assert isinstance(private_key, Ed25519PrivateKey)
    assert isinstance(root_private_key, Ed25519PrivateKey)
    public_key = _public_key_bytes(private_key)
    root_public_key = _public_key_bytes(root_private_key)
    expected_key_id = signature.signing_key_id(public_key)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    assert key_id == expected_key_id
    assert catalog[key_id] == public_key.hex()
    assert catalog[signature.signing_key_id(root_public_key)] == root_public_key.hex()
    assert len(catalog) == 2
    assert (
        bytes.fromhex(root_public_path.read_text(encoding="ascii").strip())
        == root_public_key
    )
    assert not source_catalog.exists()
    assert {path: path.read_bytes() for path in (source_python, source_launcher)} == (
        original_sources
    )
    verified_keyring = signature.decode_signed_keyring(
        signature.create_signed_keyring(root_path, catalog_path),
        root_public_key,
    )
    assert verified_keyring[key_id] == public_key
    if os.name != "nt":
        assert key_path.stat().st_mode & 0o777 == 0o600
        assert root_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name != "nt", reason="The Windows default uses LOCALAPPDATA.")
def test_default_key_paths_use_the_existing_celune_key_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Select external Celune key and trust-data paths on Windows."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    key_directory = tmp_path / "Celune" / "keys"

    assert default_output_path() == key_directory / "release-ed25519-private.pem"
    assert default_root_key_path() == key_directory / "release-keyring-root.pem"
    assert default_root_public_key_path() == key_directory / "release-keyring-root.pub"
    assert default_catalog_path() == key_directory / "release_keyring.json"


def test_release_signing_and_keyring_root_defaults_are_separate() -> None:
    """Keep the generated manifest key separate from the keyring root."""
    assert default_root_key_path() != default_output_path()


def test_existing_keys_are_reused_and_external_catalog_is_merged(
    tmp_path: Path,
) -> None:
    """Reuse private keys and preserve existing external catalog entries."""
    project_root = tmp_path / "project"
    _empty_project(project_root)
    key_path = tmp_path / "home" / "release-signing-key.pem"
    root_path = tmp_path / "home" / "release-keyring-root.pem"
    catalog_path = tmp_path / "home" / "release_keyring.json"
    root_public_path = tmp_path / "home" / "release-keyring-root.pub"
    release_private_key = Ed25519PrivateKey.generate()
    root_private_key = Ed25519PrivateKey.generate()
    existing_private_key = Ed25519PrivateKey.generate()
    existing_public_key = _public_key_bytes(existing_private_key)
    existing_key_id = signature.signing_key_id(existing_public_key)
    key_path.parent.mkdir(parents=True)
    key_path.write_bytes(_private_key_bytes(release_private_key))
    root_path.write_bytes(_private_key_bytes(root_private_key))
    catalog_path.write_text(
        json.dumps({existing_key_id: existing_public_key.hex()}),
        encoding="utf-8",
    )

    key_id = make_signing_key(
        key_path,
        project_root,
        root_path,
        catalog_path,
        root_public_path,
    )

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    public_key = _public_key_bytes(release_private_key)
    root_public_key = _public_key_bytes(root_private_key)
    assert key_path.read_bytes() == _private_key_bytes(release_private_key)
    assert root_path.read_bytes() == _private_key_bytes(root_private_key)
    assert key_id == signature.signing_key_id(public_key)
    assert catalog[key_id] == public_key.hex()
    assert catalog[signature.signing_key_id(root_public_key)] == root_public_key.hex()
    assert catalog[existing_key_id] == existing_public_key.hex()


def test_signed_build_configuration_receives_external_trust_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pass both private keys and both build-local trust paths to CMake."""
    calls: list[tuple[list[str], Path, bool]] = []
    monkeypatch.setattr(
        signing_tool.subprocess,
        "run",
        lambda command, cwd, check: calls.append((command, cwd, check)),
    )
    release_path = tmp_path / "release.pem"
    root_path = tmp_path / "root.pem"
    catalog_path = tmp_path / "catalog.json"
    root_public_path = tmp_path / "root.pub"

    configure_signed_build(
        tmp_path,
        release_path,
        root_path,
        catalog_path,
        root_public_path,
    )

    assert calls == [
        (
            [
                "cmake",
                "--preset",
                "signed",
                f"-DCELUNE_RELEASE_SIGNING_KEY_FILE={release_path.resolve()}",
                f"-DCELUNE_RELEASE_ROOT_KEY_FILE={root_path.resolve()}",
                f"-DCELUNE_RELEASE_KEY_CATALOG_FILE={catalog_path.resolve()}",
                f"-DCELUNE_RELEASE_ROOT_PUBLIC_KEY_FILE={root_public_path.resolve()}",
            ],
            tmp_path,
            True,
        )
    ]


def test_key_creation_rejects_destinations_inside_the_checkout(
    tmp_path: Path,
) -> None:
    """Reject generated private-key and trust-data paths inside the checkout."""
    project_root = tmp_path / "project"
    _empty_project(project_root)
    source_python = project_root / "celune" / "constants.py"
    source_launcher = project_root / "launcher" / "release_keys.h"
    original_sources = (source_python.read_bytes(), source_launcher.read_bytes())

    with pytest.raises(ValueError, match="outside the repository"):
        make_signing_key(project_root / "release-signing-key.pem", project_root)

    with pytest.raises(ValueError, match="outside the repository"):
        make_signing_key(
            tmp_path / "release-signing-key.pem",
            project_root,
            tmp_path / "root.pem",
            project_root / "release_keyring.json",
            tmp_path / "root.pub",
        )

    assert not (project_root / "release-signing-key.pem").exists()
    assert not (project_root / "release_keyring.json").exists()
    assert (
        source_python.read_bytes(),
        source_launcher.read_bytes(),
    ) == original_sources


@pytest.mark.skipif(
    os.name == "nt", reason="Creating Windows symlinks may require elevation."
)
def test_key_creation_rejects_a_symlink_destination(tmp_path: Path) -> None:
    """Do not follow a private-key destination symlink."""
    project_root = tmp_path / "project"
    _empty_project(project_root)
    destination = tmp_path / "release-signing-key.pem"
    external_target = tmp_path / "external-key.pem"
    destination.symlink_to(external_target)

    with pytest.raises(ValueError, match="symbolic link"):
        make_signing_key(destination, project_root)

    assert not external_target.exists()
