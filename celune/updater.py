# SPDX-License-Identifier: Apache-2.0
"""Celune automatic update helpers."""

from __future__ import annotations

import os
import re
import sys
import json
import stat
import time
import ctypes
import locale
import shutil
import hashlib
import zipfile
import tempfile
import subprocess
import urllib.request
from dataclasses import dataclass
from typing import Optional, Union
from pathlib import Path, PurePosixPath, PureWindowsPath

from .i18n import string
from . import __version__
from .exceptions import UpdateError
from .constants import APP_NAME, CELUNE_UA
from .typing.common import JSONSerializable
from .paths import project_root, running_compiled, temp_data_dir
from .signature import SIGNATURE_NAME, load_signature, verify_manifest_signature
from .vcs import (
    UPSTREAM_REPOSITORY_URL,
    UPDATE_MANIFEST_NAME,
    is_git_checkout,
    open_repository,
    git_checkout_hint,
)

REMOTE_URL = f"{UPSTREAM_REPOSITORY_URL}.git"
RELEASES_API_URL = "https://api.github.com/repos/celunah/celune/releases?per_page=100"
SHORT_HASH_LENGTH = 7
UPDATE_BRANCHES = {"main", "master"}
DOWNLOAD_TIMEOUT = 30
FORCE_DISABLE_UPDATES = False
_UPDATE_INVALID_RELEASE_MESSAGE = "the release ZIP has invalid update metadata"
_UPDATE_NO_PLATFORM_ZIP_MESSAGE = "the latest SemVer release has no platform ZIP"
_GIT_CHECKOUT_REQUIRED_MESSAGE = (
    "This action requires Git and a checkout with a commit. Install Git if needed."
)
SEMVER_PATTERN = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)


@dataclass(frozen=True)
class UpdateInfo:
    """Information about an available Celune update."""

    local_version: str
    local_revision: str
    local_tag: str
    latest_version: str
    latest_revision: str
    latest_tag: str


@dataclass(frozen=True)
class VersionKey:
    """Structured representation of a Git tag version."""

    numbers: tuple[int, ...]
    suffix: str = ""


@dataclass(frozen=True)
class BundleManifest:
    """Compiled bundle metadata distributed with launcher artifacts."""

    version: str
    revision: str
    artifact: str
    files: dict[str, str]
    signature_required: bool = False
    signature_verified: bool = False


@dataclass(frozen=True)
class ReleaseInfo:
    """Published release metadata used by the updater."""

    tag: str
    version: str
    revision: str
    asset_url: str


def _repo_root() -> Path:
    """Return where the Git repository root is located."""
    return project_root()


def _bundle_dir() -> Path:
    """Return the directory containing the active update manifest."""
    executable = Path(sys.argv[0]).resolve()
    bundle_dir = executable if executable.is_dir() else executable.parent
    if running_compiled() and not (bundle_dir / UPDATE_MANIFEST_NAME).is_file():
        return project_root()
    return bundle_dir


def _manifest_path(bundle_dir: Optional[Path] = None) -> Path:
    """Return the bundled update manifest path."""
    return (bundle_dir or _bundle_dir()) / UPDATE_MANIFEST_NAME


def _platform_artifact_name() -> str:
    """Return the CI artifact name for the current platform."""
    if os.name == "nt":
        return "Celune-win-x64"
    return "Celune-linux-x64"


def _parse_release(raw: JSONSerializable) -> Optional[ReleaseInfo]:
    """Parse one GitHub release when it is a published SemVer release."""
    if not isinstance(raw, dict):
        return None

    tag = raw.get("tag_name")
    if not isinstance(tag, str) or not _is_semver(tag):
        return None
    if raw.get("draft"):
        return None

    asset_url = ""
    assets = raw.get("assets")
    if isinstance(assets, list):
        expected_name = f"{_platform_artifact_name()}-{tag}-signed.zip"
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            if asset.get("name") != expected_name:
                continue
            browser_download_url = asset.get("browser_download_url")
            if isinstance(browser_download_url, str):
                asset_url = browser_download_url
                break

    target_commitish = raw.get("target_commitish")
    revision = (
        target_commitish
        if isinstance(target_commitish, str)
        and re.fullmatch(r"[0-9a-fA-F]{40}", target_commitish)
        else ""
    )
    return ReleaseInfo(
        tag=tag,
        version=_normalize_tag(tag),
        revision=revision,
        asset_url=asset_url,
    )


def _latest_release() -> Optional[ReleaseInfo]:
    """Return the newest published GitHub release with a SemVer tag."""
    request = urllib.request.Request(
        RELEASES_API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": CELUNE_UA,
        },
    )
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
        releases = json.loads(response.read().decode("utf-8"))

    if not isinstance(releases, list):
        return None

    latest: Optional[ReleaseInfo] = None
    for raw in releases:
        release = _parse_release(raw)
        if release is None:
            continue
        if latest is None or _is_newer_version_tag(release.tag, latest.tag):
            latest = release
    return latest


def _run_git(args: list[str], timeout: int = 15) -> str:
    """Run a timeout-bounded GitPython command, including on Windows."""
    from git import Git
    from git.exc import GitCommandNotFound

    git = Git(working_dir=str(_repo_root()))
    try:
        process = git.execute(
            ["git", *args],
            as_process=True,
        )
    except GitCommandNotFound as error:
        raise FileNotFoundError("git") from error

    try:
        stdout_bytes, stderr_bytes = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise

    encoding = locale.getpreferredencoding(False)
    stdout = stdout_bytes.decode(encoding) if stdout_bytes else ""
    stderr = stderr_bytes.decode(encoding) if stderr_bytes else ""
    return_code = process.returncode
    if return_code:
        raise subprocess.CalledProcessError(
            return_code,
            ["git", *args],
            output=stdout,
            stderr=stderr,
        )
    return (stdout or "").strip()


def _format_git_error(exc: subprocess.CalledProcessError) -> str:
    """Format an error from Git."""
    details = "\n".join(
        part.strip()
        for part in (exc.stderr, exc.stdout)
        if isinstance(part, str) and part.strip()
    )
    command = " ".join(str(part) for part in exc.cmd)
    if details:
        return f"{command} failed:\n{details}"

    return f"{command} failed with exit code {exc.returncode}."


def _short_revision(revision: str) -> str:
    """Return current commit revision."""
    return revision[:SHORT_HASH_LENGTH] if revision else "unknown"


def _base_version(version: str) -> str:
    """Return current Celune version info from local repository."""
    return version.split("+", 1)[0]


def _normalize_tag(tag: str) -> str:
    """Convert a tag identifier to a usable format."""
    return tag.removeprefix("refs/tags/").removeprefix("v")


def _version_key(tag: str) -> VersionKey:
    """Return a structured SemVer key for the given tag."""
    normalized = _normalize_tag(tag)
    rmatch = SEMVER_PATTERN.fullmatch(normalized)
    if not rmatch:
        return VersionKey((), normalized)

    numbers = tuple(int(part) for part in rmatch.group(1, 2, 3))
    suffix = rmatch.group(4) or ""
    return VersionKey(numbers, suffix)


def _is_semver(tag: str) -> bool:
    """Return whether a tag contains a valid SemVer version."""
    return bool(SEMVER_PATTERN.fullmatch(_normalize_tag(tag)))


def _compare_prerelease(candidate: str, current: str) -> int:
    """Compare two SemVer prerelease identifiers."""
    if not candidate and not current:
        return 0
    if not candidate:
        return 1
    if not current:
        return -1

    candidate_parts = candidate.split(".")
    current_parts = current.split(".")
    for candidate_part, current_part in zip(candidate_parts, current_parts):
        if candidate_part == current_part:
            continue
        candidate_numeric = candidate_part.isdigit()
        current_numeric = current_part.isdigit()
        if candidate_numeric and current_numeric:
            return (int(candidate_part) > int(current_part)) - (
                int(candidate_part) < int(current_part)
            )
        if candidate_numeric != current_numeric:
            return -1 if candidate_numeric else 1
        return (candidate_part > current_part) - (candidate_part < current_part)

    return (len(candidate_parts) > len(current_parts)) - (
        len(candidate_parts) < len(current_parts)
    )


def _is_newer_version_tag(candidate: str, current: str) -> bool:
    """Return whether one valid SemVer tag is newer than another."""
    if not _is_semver(candidate) or not _is_semver(current):
        return False

    candidate_key = _version_key(candidate)
    current_key = _version_key(current)
    if candidate_key.numbers != current_key.numbers:
        return candidate_key.numbers > current_key.numbers

    return _compare_prerelease(candidate_key.suffix, current_key.suffix) > 0


def _current_branch() -> str:
    """Get current branch."""
    with open_repository(_repo_root()) as repository:
        if repository.head.is_detached:
            return ""
        return repository.active_branch.name


def _local_tag() -> str:
    """Get current local tag."""
    from git.exc import GitError

    try:
        with open_repository(_repo_root()) as repository:
            tag = repository.git.describe(
                "HEAD",
                tags=True,
                exact_match=True,
            )
        return _normalize_tag(tag)
    except GitError:
        return ""


def _local_revision() -> str:
    """Get current local revision."""
    with open_repository(_repo_root()) as repository:
        return repository.head.commit.hexsha


def _has_local_changes() -> bool:
    """Does the local repository have any changes pending for commit?"""
    with open_repository(_repo_root()) as repository:
        return repository.is_dirty(untracked_files=True)


def _is_git_checkout() -> bool:
    """Return whether the active source root is a committed Git checkout."""
    return is_git_checkout(_repo_root())


def _update_is_fast_forward() -> bool:
    """Return whether FETCH_HEAD descends from the current local commit."""
    with open_repository(_repo_root()) as repository:
        return repository.is_ancestor(
            repository.head.commit,
            repository.commit("FETCH_HEAD"),
        )


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_checksums(
    bundle_dir: Path,
    filenames: Union[tuple[str, ...], list[str]],
) -> dict[str, str]:
    """Return checksums for bundle files present in one install directory."""
    checksums: dict[str, str] = {}
    for filename in filenames:
        path = bundle_dir / filename
        if path.is_file():
            checksums[filename] = _sha256_file(path)
    return checksums


def _parse_bundle_manifest(
    raw: JSONSerializable,
    *,
    signature_verified: bool = False,
) -> Optional[BundleManifest]:
    """Convert raw JSON-like data into bundle metadata."""
    if not isinstance(raw, dict):
        return None

    version = raw.get("version")
    revision = raw.get("revision")
    artifact = raw.get("artifact")
    files = raw.get("files")
    signature_required = raw.get("signature_required", False)
    if not (
        isinstance(version, str)
        and isinstance(revision, str)
        and isinstance(artifact, str)
        and isinstance(files, dict)
        and isinstance(signature_required, bool)
    ):
        return None

    normalized_files: dict[str, str] = {}
    for name, digest in files.items():
        if isinstance(name, str) and isinstance(digest, str):
            normalized_files[name] = digest

    if not normalized_files:
        return None

    return BundleManifest(
        version=version,
        revision=revision,
        artifact=artifact,
        files=normalized_files,
        signature_required=signature_required,
        signature_verified=signature_verified,
    )


def _parse_bundle_manifest_data(
    manifest_data: bytes,
    signature_data: Optional[bytes],
    *,
    require_signature: bool = False,
) -> Optional[BundleManifest]:
    """Parse manifest bytes after enforcing their declared signature policy."""
    try:
        raw_manifest = json.loads(manifest_data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw_manifest, dict):
        return None

    signature_required = raw_manifest.get("signature_required", False)
    if not isinstance(signature_required, bool):
        return None
    if require_signature and not signature_required:
        return None

    signature_verified = False
    if require_signature or signature_required or signature_data is not None:
        if signature_data is None or not verify_manifest_signature(
            manifest_data,
            signature_data,
        ):
            return None
        signature_verified = True

    return _parse_bundle_manifest(
        raw_manifest,
        signature_verified=signature_verified,
    )


def _load_local_bundle_manifest(
    bundle_dir: Optional[Path] = None,
) -> Optional[BundleManifest]:
    """Load the local compiled bundle manifest when available."""
    manifest_file = _manifest_path(bundle_dir)
    try:
        manifest_data = manifest_file.read_bytes()
    except OSError:
        return None
    return _parse_bundle_manifest_data(
        manifest_data,
        load_signature(manifest_file.with_name(SIGNATURE_NAME)),
    )


def _download_to_file(url: str, destination: Path) -> None:
    """Download one URL into the given destination path."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": CELUNE_UA},
    )
    with (
        urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response,
        destination.open("wb") as handle,
    ):
        shutil.copyfileobj(response, handle)


def _download_release_zip(release: ReleaseInfo, destination: Path) -> None:
    """Download the current-platform ZIP attached to one GitHub release."""
    if not release.asset_url:
        raise UpdateError(_UPDATE_NO_PLATFORM_ZIP_MESSAGE)
    _download_to_file(release.asset_url, destination)


def _manifest_from_zip(
    zip_path: Path,
    *,
    require_signature: bool = False,
) -> Optional[BundleManifest]:
    """Load bundled update metadata from an artifact ZIP file."""
    try:
        with zipfile.ZipFile(zip_path) as archive:
            manifest_data: Optional[bytes] = None
            signature_data: Optional[bytes] = None
            for name in archive.namelist():
                basename = Path(name).name
                if basename == UPDATE_MANIFEST_NAME:
                    with archive.open(name) as handle:
                        manifest_data = handle.read()
                elif basename == SIGNATURE_NAME:
                    with archive.open(name) as handle:
                        signature_data = handle.read()
            if manifest_data is None:
                return None
            return _parse_bundle_manifest_data(
                manifest_data,
                signature_data,
                require_signature=require_signature,
            )
    except (OSError, zipfile.BadZipFile, RuntimeError):
        return None


def _read_remote_bundle_manifest(release: ReleaseInfo) -> Optional[BundleManifest]:
    """Download a release ZIP and read its bundled update metadata."""
    artifact = _platform_artifact_name()
    with tempfile.TemporaryDirectory(
        prefix="celune-update-check-",
        dir=temp_data_dir(create=True),
    ) as temp_dir:
        zip_path = Path(temp_dir) / f"{artifact}.zip"
        try:
            _download_release_zip(release, zip_path)
        except (OSError, UpdateError):
            return None
        return _manifest_from_zip(zip_path, require_signature=True)


def _compiled_bundle_matches_manifest(
    bundle_dir: Path,
    manifest: BundleManifest,
) -> bool:
    """Return whether the installed bundle matches the supplied manifest."""
    local_files = _bundle_checksums(bundle_dir, list(manifest.files))
    return bool(local_files) and local_files == manifest.files


def verify_local_bundle(bundle_dir: Optional[Path] = None) -> None:
    """Verify a signed compiled install or warn when it has no signature.

    Args:
        bundle_dir: Optional directory containing the compiled Celune bundle.

    Raises:
        UpdateError: the local manifest signature or a required file is invalid
    """
    resolved_bundle = bundle_dir or _bundle_dir()
    manifest_path = _manifest_path(resolved_bundle)
    signature_path = manifest_path.with_name(SIGNATURE_NAME)
    if not signature_path.is_file():
        print(
            string("cli.unsigned_release_warning", app_name=APP_NAME),
            file=sys.stderr,
        )
        return

    try:
        manifest_data = manifest_path.read_bytes()
        signature_data = signature_path.read_bytes()
    except OSError as exc:
        raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE) from exc

    manifest = _parse_bundle_manifest_data(
        manifest_data,
        signature_data,
        require_signature=True,
    )
    if manifest is None or not _compiled_bundle_matches_manifest(
        resolved_bundle,
        manifest,
    ):
        raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)


def _release_manifest_matches(
    release: ReleaseInfo,
    manifest: BundleManifest,
) -> bool:
    """Return whether a bundle manifest belongs to the selected release."""
    return _is_semver(manifest.version) and _base_version(
        manifest.version
    ) == _base_version(release.version)


def _check_for_compiled_update() -> Optional[UpdateInfo]:
    """Check whether a newer SemVer release bundle is available."""
    local_manifest = _load_local_bundle_manifest()
    if local_manifest is None:
        return None

    try:
        release = _latest_release()
    except (OSError, ValueError):
        return None

    if (
        release is None
        or not release.asset_url
        or not _is_newer_version_tag(release.version, local_manifest.version)
    ):
        return None

    remote_manifest = _read_remote_bundle_manifest(release)
    if remote_manifest is None or not _release_manifest_matches(
        release, remote_manifest
    ):
        return None
    if not _is_newer_version_tag(remote_manifest.version, local_manifest.version):
        return None

    bundle_dir = _bundle_dir()
    if _compiled_bundle_matches_manifest(bundle_dir, remote_manifest):
        return None

    latest_revision = remote_manifest.revision or release.revision
    return UpdateInfo(
        local_version=local_manifest.version,
        local_revision=_short_revision(local_manifest.revision),
        local_tag="",
        latest_version=release.version,
        latest_revision=_short_revision(latest_revision),
        latest_tag=release.tag,
    )


def _get_latest_release() -> Optional[ReleaseInfo]:
    """Return the newest SemVer release, suppressing network and payload errors."""
    try:
        return _latest_release()
    except (
        OSError,
        ValueError,
    ):
        return None


def check_for_update() -> Optional[UpdateInfo]:
    """Check for a newer published SemVer release with a platform ZIP.

    Returns:
        Optional[UpdateInfo]: Metadata describing the available update, or ``None`` when no safe update path is
        currently available.
    """
    try:
        from git.exc import GitError
    except ModuleNotFoundError as module:
        print(
            f"{string('celune.cannot_check_updates')}: {module}",
            file=sys.stderr,
        )
        return None

    if FORCE_DISABLE_UPDATES:
        return None

    if os.getenv("CELUNE_SKIP_UPDATE") in {"1", "true", "on", "yes", "enabled"}:
        return None

    if running_compiled():
        return _check_for_compiled_update()

    if not _is_git_checkout():
        return None

    try:
        branch = _current_branch()
        if branch and branch not in UPDATE_BRANCHES:
            return None
        if _has_local_changes():
            return None
        local_revision = _local_revision()
        local_tag = _local_tag()
    except (
        GitError,
        ValueError,
    ):
        return None

    release = _get_latest_release()
    local_version = _base_version(__version__)
    if (
        release is None
        or not release.asset_url
        or not _is_newer_version_tag(release.version, local_version)
    ):
        return None

    return UpdateInfo(
        local_version=local_version,
        local_revision=_short_revision(local_revision),
        local_tag=local_tag,
        latest_version=release.version,
        latest_revision=_short_revision(release.revision),
        latest_tag=release.tag,
    )


def _extract_artifact_root(zip_path: Path, destination: Path) -> Path:
    """Extract one artifact ZIP and return the directory containing the manifest."""
    destination_root = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            _validate_zip_member(member, destination_root)
        archive.extractall(destination)
        _restore_zip_permissions(archive, destination, destination_root)

    for manifest in destination.rglob(UPDATE_MANIFEST_NAME):
        return manifest.parent

    raise UpdateError("downloaded artifact is missing update metadata")


def _restore_zip_permissions(
    archive: zipfile.ZipFile,
    destination: Path,
    destination_root: Path,
) -> None:
    """Restore safe POSIX permission bits that ``zipfile`` extraction drops."""
    if os.name != "posix":
        return

    for member in archive.infolist():
        mode = (member.external_attr >> 16) & 0o777
        if member.is_dir() or not mode:
            continue

        normalized_name = member.filename.replace("\\", "/")
        member_path = PurePosixPath(normalized_name)
        path = destination.joinpath(*member_path.parts)
        try:
            path.resolve().relative_to(destination_root)
        except ValueError as exc:
            raise UpdateError(
                f"ZIP member escapes extraction directory: {member.filename!r}"
            ) from exc
        if path.is_symlink():
            raise UpdateError(f"unsafe ZIP symbolic link: {member.filename!r}")
        if path.is_file():
            path.chmod(mode)


def _validate_extracted_update(
    extraction_root: Path,
    root: Path,
    manifest: BundleManifest,
) -> None:
    """Verify extracted files match the authenticated update manifest."""
    extraction_root = extraction_root.resolve()
    root = root.resolve()
    try:
        root.relative_to(extraction_root)
    except ValueError as exc:
        raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE) from exc

    manifest_path = root / UPDATE_MANIFEST_NAME
    signature_path = root / SIGNATURE_NAME
    if (
        manifest_path.is_symlink()
        or signature_path.is_symlink()
        or not manifest_path.is_file()
        or not signature_path.is_file()
    ):
        raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)

    extracted_manifest = _parse_bundle_manifest_data(
        manifest_path.read_bytes(),
        signature_path.read_bytes(),
        require_signature=True,
    )
    if extracted_manifest != manifest:
        raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)

    for path in extraction_root.rglob("*"):
        if path.is_symlink():
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)
        resolved_path = path.resolve()
        is_inside_root = resolved_path == root or root in resolved_path.parents
        is_root_parent = path.is_dir() and resolved_path in root.parents
        if not is_inside_root and not is_root_parent:
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)
        if not path.is_file() and not path.is_dir():
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)

    reserved_names = {UPDATE_MANIFEST_NAME, SIGNATURE_NAME}
    expected_names = set(manifest.files)
    for filename, digest in manifest.files.items():
        manifest_path = PurePosixPath(filename)
        windows_path = PureWindowsPath(filename)
        if (
            filename in {"", "."}
            or "\\" in filename
            or ":" in filename
            or "\x00" in filename
            or manifest_path.is_absolute()
            or windows_path.drive
            or windows_path.is_absolute()
            or manifest_path.as_posix() != filename
            or any(part in {".", ".."} for part in manifest_path.parts)
            or filename in reserved_names
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)

    actual_names: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)
        if path.is_file():
            actual_names.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)

    if actual_names != expected_names | reserved_names:
        raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)
    if any(
        _sha256_file(root / filename) != digest
        for filename, digest in manifest.files.items()
    ):
        raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)


def _validate_zip_member(member: zipfile.ZipInfo, destination: Path) -> None:
    """Reject ZIP members that could escape the extraction destination."""
    member_name = member.filename
    normalized_name = member_name.replace("\\", "/")
    member_path = PurePosixPath(normalized_name)
    windows_path = PureWindowsPath(member_name)

    if (
        not member_name
        or "\x00" in member_name
        or member_path.is_absolute()
        or windows_path.drive
        or any(part == ".." for part in member_path.parts)
    ):
        raise UpdateError(f"unsafe ZIP member path: {member_name!r}")

    if stat.S_ISLNK(member.external_attr >> 16):
        raise UpdateError(f"unsafe ZIP symbolic link: {member_name!r}")

    candidate = (destination / Path(*member_path.parts)).resolve()
    try:
        candidate.relative_to(destination)
    except ValueError as exc:
        raise UpdateError(
            f"ZIP member escapes extraction directory: {member_name!r}"
        ) from exc


def _replace_path(source: Path, destination: Path) -> None:
    """Replace one file or directory in the installation directory."""
    if destination.exists():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()

    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _apply_compiled_update(install_dir: Optional[Path] = None) -> None:
    """Download and replace the current-platform ZIP from a SemVer release."""
    bundle_dir = (install_dir or _bundle_dir()).resolve()
    artifact = _platform_artifact_name()
    release = _get_latest_release()
    if release is None or not release.asset_url:
        raise UpdateError(_UPDATE_NO_PLATFORM_ZIP_MESSAGE)

    with tempfile.TemporaryDirectory(
        prefix="celune-update-",
        dir=temp_data_dir(create=True),
    ) as temp_dir:
        temp_root = Path(temp_dir)
        zip_path = temp_root / f"{artifact}.zip"
        try:
            _download_release_zip(release, zip_path)
        except OSError as exc:
            raise UpdateError("Could not download the release ZIP.") from exc

        release_manifest = _manifest_from_zip(zip_path, require_signature=True)
        if release_manifest is None or not _release_manifest_matches(
            release, release_manifest
        ):
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE)

        try:
            extracted_root = _extract_artifact_root(zip_path, temp_root / "artifact")
        except (OSError, zipfile.BadZipFile, UpdateError) as exc:
            raise UpdateError("Could not unpack the release ZIP.") from exc

        try:
            _validate_extracted_update(
                temp_root / "artifact",
                extracted_root,
                release_manifest,
            )
        except (OSError, UpdateError) as exc:
            raise UpdateError(_UPDATE_INVALID_RELEASE_MESSAGE) from exc

        for source in extracted_root.iterdir():
            _replace_path(source, bundle_dir / source.name)


def update_to_latest(install_dir: Optional[Path] = None) -> None:
    """Update Celune from a published SemVer release.

    Args:
        install_dir: Optional compiled-install directory to replace in place.

    Raises:
        UpdateError: if the repository or packaged install cannot be updated safely
    """
    from git.exc import GitError

    if running_compiled() or install_dir is not None:
        _apply_compiled_update(install_dir=install_dir)
        return

    if not _is_git_checkout():
        raise UpdateError(f"{_GIT_CHECKOUT_REQUIRED_MESSAGE}\n{git_checkout_hint()}")

    if _has_local_changes():
        raise UpdateError("repository not committed")

    try:
        branch = _current_branch()
    except GitError as exc:
        raise UpdateError(str(exc)) from exc

    if branch and branch not in UPDATE_BRANCHES:
        raise UpdateError(f"automatic updates are disabled on branch '{branch}'")

    release = _get_latest_release()
    if (
        release is None
        or not release.asset_url
        or not _is_newer_version_tag(release.version, _base_version(__version__))
    ):
        raise UpdateError("no newer SemVer release ZIP is available")

    fetch_ref = f"refs/tags/{release.tag}"

    try:
        _run_git(["fetch", "--prune", REMOTE_URL, fetch_ref], timeout=120)
    except subprocess.CalledProcessError as exc:
        raise UpdateError(_format_git_error(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise UpdateError(
            f"timed out fetching the repository after {exc.timeout} seconds"
        ) from exc
    except FileNotFoundError as exc:
        raise UpdateError(
            f"{_GIT_CHECKOUT_REQUIRED_MESSAGE}\n{git_checkout_hint()}"
        ) from exc

    try:
        can_fast_forward = _update_is_fast_forward()
    except GitError as exc:
        raise UpdateError(str(exc)) from exc

    if not can_fast_forward:
        raise UpdateError("repository is not able to be fast-forwarded")

    try:
        _run_git(["merge", "--ff-only", "FETCH_HEAD"], timeout=120)
    except subprocess.CalledProcessError as exc:
        raise UpdateError(_format_git_error(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise UpdateError(f"timed out merging after {exc.timeout} seconds") from exc
    except FileNotFoundError as exc:
        raise UpdateError(
            f"{_GIT_CHECKOUT_REQUIRED_MESSAGE}\n{git_checkout_hint()}"
        ) from exc


def _wait_for_pid_exit(pid: int, timeout: float = 120.0) -> None:
    """Wait until the launcher process fully exits before replacing it."""
    if pid <= 0:
        return

    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        synchronize = 0x00100000
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return
        try:
            wait_ms = max(0, int(timeout * 1000))
            result = kernel32.WaitForSingleObject(handle, wait_ms)
            if result == 0x00000102:
                raise UpdateError("timed out waiting for the launcher to exit")
        finally:
            kernel32.CloseHandle(handle)
        return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        time.sleep(0.1)

    raise UpdateError("timed out waiting for the launcher to exit")


short_revision = _short_revision
normalize_tag = _normalize_tag
is_newer_version_tag = _is_newer_version_tag
sha256_file = _sha256_file


def apply_update_and_restart(
    parent_pid: int,
    launcher_path: Path,
    launcher_args: list[str],
) -> int:
    """Wait for the launcher, apply the update, then restart it.

    Args:
        parent_pid: Process ID of the launcher that must fully exit first.
        launcher_path: Path to the outer ``celune`` launcher binary to restart.
        launcher_args: Original launcher arguments to pass back into the restart.

    Returns:
        int: Process exit code to return from the updater helper.
    """
    _wait_for_pid_exit(parent_pid)
    update_to_latest(install_dir=launcher_path.resolve().parent)
    subprocess.Popen([str(launcher_path), *launcher_args], cwd=_repo_root())  # pylint: disable=R1732
    return 0
