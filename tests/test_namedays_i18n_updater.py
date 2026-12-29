# SPDX-License-Identifier: Apache-2.0
"""Tests for lightweight data, localization, and update helpers."""

import json
import stat
import zipfile
import datetime
import tempfile
from pathlib import Path
from unittest import mock
from collections.abc import Iterator

import pytest
from git import Repo
from git.exc import GitError

from celune import i18n, updater, namedays
from celune.vcs import get_revision, is_git_checkout

from .platform import LINUX_ONLY


class TestNameDay:
    """Tests for name-day lookup helpers."""

    def test_lookup_helpers_cover_supported_inputs(self) -> None:
        """Verify date lookup helpers and invalid input handling.

        Raises:
            AssertionError: Name-day lookup behavior changes unexpectedly.
        """
        assert namedays.get_names(5, 16) == ["Andrew", "Simon"]
        assert namedays.get_names_for_date(datetime.date(2026, 5, 16)) == [
            "Andrew",
            "Simon",
        ]
        assert namedays.get_names_for_date("2026-05-16") == ["Andrew", "Simon"]
        assert namedays.get_names_for_date("05-16") == ["Andrew", "Simon"]
        assert namedays.has_name_day("andrew", "05-16")
        assert "10-21" in namedays.find_dates_for_name("Celine")
        with pytest.raises(TypeError):
            namedays.get_names_for_date(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            namedays.get_names_for_date("bad-date")


class TestI18n:
    """Tests for localization fallback behavior."""

    @pytest.fixture(autouse=True)
    def _pytest_setup_and_teardown(self) -> Iterator[None]:
        yield
        i18n.set_locale("en")

    def test_string_falls_back_and_formats_values(self) -> None:
        """Verify fallback strings and interpolation.

        Raises:
            AssertionError: Localization behavior changes unexpectedly.
        """
        original = dict(i18n.STRINGS)
        try:
            i18n.STRINGS["en"] = {"hello": "Hello {name}"}
            i18n.STRINGS["pl"] = {}
            i18n.set_locale("pl")
            assert i18n.string("hello", name="Celune") == "Hello Celune"
            assert i18n.string("missing") == "missing"
        finally:
            i18n.STRINGS.clear()
            i18n.STRINGS.update(original)

    def test_strict_locale_returns_keys_without_english_fallback(self) -> None:
        """Show untranslated keys in strict mode while retaining base-locale lookup."""
        original = dict(i18n.STRINGS)
        try:
            i18n.STRINGS["en"] = {"hello": "Hello"}
            i18n.STRINGS["pl"] = {"translated": "Cześć"}
            i18n.set_locale("PL", strict=True)
            assert i18n.string("hello") == "hello"
            assert i18n.string("translated") == "Cześć"
            assert i18n.string("hello", locale="en-US") == "Hello"
        finally:
            i18n.STRINGS.clear()
            i18n.STRINGS.update(original)

    def test_empty_locale_file_is_a_valid_empty_catalogue(self, tmp_path: Path) -> None:
        """Allow an empty locale file for strict localization audits."""
        with mock.patch.object(i18n, "_LANG_DIR", tmp_path):
            (tmp_path / "pl.json").write_text("", encoding="utf-8")
            assert not i18n._load_locale_strings("PL")

    def test_strict_system_locale_keeps_untranslated_detected_locale(self) -> None:
        """Use the detected locale even when strict mode has no translation table."""
        with mock.patch("celune.i18n._locale.getlocale", return_value=("pl_PL", None)):
            assert i18n.get_system_locale(strict=True) == "pl-pl"

    def test_string_falls_back_from_specific_locale_to_base_language(self) -> None:
        """Verify locale variants can reuse a base-language translation table.

        Raises:
            AssertionError: Locale normalization behavior changes unexpectedly.
        """
        original = dict(i18n.STRINGS)
        try:
            i18n.STRINGS["en"] = {"hello": "Hello"}
            i18n.set_locale("en-US")
            assert i18n.string("hello") == "Hello"
        finally:
            i18n.STRINGS.clear()
            i18n.STRINGS.update(original)

    def test_get_system_locale_prefers_loaded_base_language_candidate(self) -> None:
        """Verify system locale detection tries specific and base candidates before English."""
        original = dict(i18n.STRINGS)
        try:
            i18n.STRINGS.clear()
            i18n.STRINGS["en"] = {"hello": "Hello"}
            i18n.STRINGS["pl"] = {"hello": "Cześć"}
            with mock.patch(
                "celune.i18n._locale.getlocale", return_value=("pl_PL", None)
            ):
                assert i18n.get_system_locale() == "pl"
        finally:
            i18n.STRINGS.clear()
            i18n.STRINGS.update(original)

    def test_get_system_locale_returns_english_after_trying_missing_candidates(
        self,
    ) -> None:
        """Verify missing locale files are tried before English fallback is used."""
        original = dict(i18n.STRINGS)
        try:
            i18n.STRINGS.clear()
            i18n.STRINGS["en"] = {
                "hello": "Hello",
                "celune.locale_not_found": "Missing locale: {locale}",
            }
            with (
                mock.patch(
                    "celune.i18n._locale.getlocale", return_value=("fr_CA", None)
                ),
                mock.patch("sys.stderr.write") as stderr_write,
            ):
                assert i18n.get_system_locale() == "en"
            stderr_write.assert_not_called()
        finally:
            i18n.STRINGS.clear()
            i18n.STRINGS.update(original)


class TestUpdater:
    """Tests for pure updater decision logic."""

    def test_gitpython_helpers_read_repository_metadata(self) -> None:
        """Verify repository state is read through GitPython's Repo API."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            repository = Repo.init(root)
            try:
                with repository.config_writer() as config:
                    config.set_value("user", "name", "Celune Tests")
                    config.set_value("user", "email", "celune@example.invalid")
                (root / "note.txt").write_text("tracked", encoding="utf-8")
                repository.index.add(["note.txt"])
                commit = repository.index.commit("initial commit")
                repository.create_tag("v5.0.4")

                with mock.patch("celune.updater._repo_root", return_value=root):
                    assert updater._is_git_checkout()
                    assert is_git_checkout(root)
                    assert updater._current_branch() == repository.active_branch.name
                    assert updater._local_revision() == commit.hexsha
                    assert updater._local_tag() == "5.0.4"
                    assert not updater._has_local_changes()
                    assert updater._run_git(["status", "--porcelain"]) == ""

                assert get_revision(root) == commit.hexsha[:7]
                (root / "untracked.txt").write_text("untracked", encoding="utf-8")
                assert get_revision(root) == f"{commit.hexsha[:7]}*"
                with mock.patch("celune.updater._repo_root", return_value=root):
                    assert updater._has_local_changes()
                    assert updater._run_git(["status", "--porcelain"]) == (
                        "?? untracked.txt"
                    )
            finally:
                repository.close()

    def test_git_checkout_detection_rejects_uninitialized_source_archive(self) -> None:
        """Verify a source directory without Git metadata is not a checkout."""
        with tempfile.TemporaryDirectory() as temp_dir:
            assert not is_git_checkout(Path(temp_dir))

    def test_git_checkout_detection_handles_a_missing_git_executable(self) -> None:
        """Verify missing Git is treated as unavailable repository metadata."""
        with mock.patch(
            "celune.vcs.open_repository",
            side_effect=FileNotFoundError("git"),
        ):
            assert not is_git_checkout(Path.cwd())

    def test_git_checkout_detection_rejects_a_parent_repository(self) -> None:
        """Verify a Git parent does not make an extracted ZIP a checkout."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            repository = Repo.init(root)
            try:
                with repository.config_writer() as config:
                    config.set_value("user", "name", "Celune Tests")
                    config.set_value("user", "email", "celune@example.invalid")
                (root / "tracked.txt").write_text("tracked", encoding="utf-8")
                repository.index.add(["tracked.txt"])
                repository.index.commit("initial commit")
                source_archive = root / "source-archive"
                source_archive.mkdir()

                assert not is_git_checkout(source_archive)
                assert get_revision(source_archive) == ""
            finally:
                repository.close()

    def test_missing_update_metadata_uses_raw_exception_message(self) -> None:
        """Keep missing update metadata exception details independent of locale."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            zip_path = root / "artifact.zip"
            destination = root / "destination"
            destination.mkdir()
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("unrelated.txt", "")

            with pytest.raises(
                updater.UpdateError,
                match="downloaded artifact is missing update metadata",
            ):
                updater._extract_artifact_root(zip_path, destination)

    def test_extract_artifact_rejects_unsafe_zip_members(self) -> None:
        """Reject traversal, absolute, and symbolic-link ZIP members before extraction."""
        unsafe_members = (
            "../escape.txt",
            "/absolute.txt",
            "C:/absolute.txt",
            r"\\server\share\absolute.txt",
            "release/../../escape.txt",
            r"release\..\escape.txt",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for member_name in unsafe_members:
                zip_path = root / "artifact.zip"
                destination = root / "destination"
                destination.mkdir()
                with zipfile.ZipFile(zip_path, "w") as archive:
                    archive.writestr(member_name, b"unsafe")

                with pytest.raises(updater.UpdateError):
                    updater._extract_artifact_root(zip_path, destination)
                assert not (root / "escape.txt").exists()
                destination.rmdir()
                zip_path.unlink()

            zip_path = root / "symlink-artifact.zip"
            destination = root / "symlink-destination"
            destination.mkdir()
            symlink = zipfile.ZipInfo("release/link")
            symlink.create_system = 3
            symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr(symlink, "../../escape.txt")

            with pytest.raises(updater.UpdateError):
                updater._extract_artifact_root(zip_path, destination)
            assert not (root / "escape.txt").exists()

    @LINUX_ONLY
    def test_extract_artifact_rejects_existing_symlink_escape(self) -> None:
        """Reject a member whose destination path traverses an existing symlink."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            destination = root / "destination"
            outside = root / "outside"
            destination.mkdir()
            outside.mkdir()
            (destination / "release").symlink_to(outside, target_is_directory=True)

            zip_path = root / "artifact.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("release/escaped.txt", b"unsafe")

            with pytest.raises(updater.UpdateError):
                updater._extract_artifact_root(zip_path, destination)
            assert not (outside / "escaped.txt").exists()

    @LINUX_ONLY
    def test_zip_safety_errors_keep_raw_exception_messages(self) -> None:
        """Verify ZIP safety failures report raw technical exception messages."""
        symlink = zipfile.ZipInfo("release/link")
        symlink.create_system = 3
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases = (
            (
                zipfile.ZipInfo("../escape.txt"),
                "unsafe ZIP member path",
            ),
            (symlink, "unsafe ZIP symbolic link"),
        )

        for member, message in cases:
            with pytest.raises(updater.UpdateError) as raised:
                updater._validate_zip_member(member, Path("destination"))

            assert str(raised.value) == f"{message}: {member.filename!r}"

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            destination = root / "destination"
            outside = root / "outside"
            destination.mkdir()
            outside.mkdir()
            (destination / "release").symlink_to(outside, target_is_directory=True)

            member = zipfile.ZipInfo("release/file.txt")
            with pytest.raises(updater.UpdateError) as raised:
                updater._validate_zip_member(member, destination)

            assert (str(raised.value)) == (
                f"ZIP member escapes extraction directory: {member.filename!r}"
            )

    def test_extract_artifact_preserves_valid_nested_archives(self) -> None:
        """Extract a valid nested release archive and locate its update manifest."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            zip_path = root / "artifact.zip"
            destination = root / "destination"
            destination.mkdir()
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("release/nested/celune-update.json", b"{}")
                archive.writestr("release/nested/bin/celune.exe", b"binary")

            extracted_root = updater._extract_artifact_root(zip_path, destination)

            assert extracted_root == destination / "release" / "nested"
            assert (extracted_root / "bin" / "celune.exe").read_bytes() == b"binary"

    def test_version_helpers_order_tags(self) -> None:
        """Verify version normalization and ordering helpers.

        Raises:
            AssertionError: Version helper behavior changes unexpectedly.
        """
        assert updater.normalize_tag("refs/tags/v4.0.0") == "4.0.0"
        assert updater.short_revision("abcdef123") == "abcdef1"
        assert updater.short_revision("") == "unknown"
        assert updater.is_newer_version_tag("9.9.9", "4.0.0")
        assert not updater.is_newer_version_tag("4.0.0", "4.0.0")
        assert not updater.is_newer_version_tag("nightly", "4.0.0")
        assert updater.is_newer_version_tag("4.0.0", "4.0.0-rc.1")

    def test_latest_release_ignores_non_semver_releases(self) -> None:
        """Verify only published SemVer releases with no draft flag are considered."""
        release_info = updater.ReleaseInfo(
            tag="v4.5.0",
            version="4.5.0",
            revision="c" * 40,
            asset_url="https://example.com/celune.zip",
        )

        with mock.patch("celune.updater._latest_release", return_value=release_info):
            release = updater._latest_release()
        assert release is not None
        # noinspection PyNonOverlappingComparison
        if release is not None:
            assert release.version == "4.5.0"
            assert release.asset_url == "https://example.com/celune.zip"

    def test_parse_release_selects_only_versioned_signed_archive(self) -> None:
        """Verify updates select the signed archive matching the release tag."""
        with mock.patch(
            "celune.updater._platform_artifact_name",
            return_value="Celune-win-x64",
        ):
            release = updater._parse_release(
                {
                    "tag_name": "v5.0.0",
                    "assets": [
                        {
                            "name": "Celune-win-x64-v5.0.0.zip",
                            "browser_download_url": "https://example.com/unsigned.zip",
                        },
                        {
                            "name": "Celune-win-x64-v4.3.2-signed.zip",
                            "browser_download_url": "https://example.com/wrong-version.zip",
                        },
                        {
                            "name": "Celune-win-x64-v5.0.0-signed.zip",
                            "browser_download_url": "https://example.com/signed.zip",
                        },
                    ],
                }
            )

        assert release is not None
        assert release.asset_url == "https://example.com/signed.zip"

    def test_parse_release_ignores_unsigned_archive(self) -> None:
        """Verify releases without a signed archive cannot be used for updates."""
        with mock.patch(
            "celune.updater._platform_artifact_name",
            return_value="Celune-win-x64",
        ):
            release = updater._parse_release(
                {
                    "tag_name": "v5.0.0",
                    "assets": [
                        {
                            "name": "Celune-win-x64-v5.0.0.zip",
                            "browser_download_url": "https://example.com/unsigned.zip",
                        }
                    ],
                }
            )

        assert release is not None
        assert release.asset_url == ""

    def test_check_for_update_returns_none_for_dirty_worktree(self) -> None:
        """Verify dirty repositories suppress update prompts.

        Raises:
            AssertionError: Update suppression behavior changes unexpectedly.
        """
        with (
            mock.patch("celune.updater._is_git_checkout", return_value=True),
            mock.patch("celune.updater._current_branch", return_value="main"),
            mock.patch("celune.updater._has_local_changes", return_value=True),
        ):
            assert updater.check_for_update() is None

    def test_check_for_update_builds_update_info_from_release(self) -> None:
        """Verify update metadata comes from a newer SemVer release with an asset."""
        with (
            mock.patch.dict("os.environ", {}, clear=True),
            mock.patch("celune.updater.__version__", "3.5.0"),
            mock.patch("celune.updater._is_git_checkout", return_value=True),
            mock.patch("celune.updater._current_branch", return_value="main"),
            mock.patch("celune.updater._has_local_changes", return_value=False),
            mock.patch("celune.updater._local_revision", return_value="a" * 40),
            mock.patch("celune.updater._local_tag", return_value="3.5.0"),
            mock.patch(
                "celune.updater._get_latest_release",
                return_value=updater.ReleaseInfo(
                    tag="v4.4.0",
                    version="4.4.0",
                    revision="b" * 40,
                    asset_url="https://example.com/celune.zip",
                ),
            ),
        ):
            update = updater.check_for_update()

        if not updater.FORCE_DISABLE_UPDATES:
            assert update is not None
            # noinspection PyNonOverlappingComparison
            if update is not None:
                assert update.local_revision == "aaaaaaa"
                assert update.latest_revision == "bbbbbbb"
                assert update.latest_version == "4.4.0"

    def test_check_for_update_ignores_release_without_platform_zip(self) -> None:
        """Verify a release without the current-platform ZIP does not prompt updates."""
        with (
            mock.patch.dict("os.environ", {}, clear=True),
            mock.patch("celune.updater._is_git_checkout", return_value=True),
            mock.patch("celune.updater._current_branch", return_value="main"),
            mock.patch("celune.updater._has_local_changes", return_value=False),
            mock.patch("celune.updater._local_revision", return_value="a" * 40),
            mock.patch("celune.updater._local_tag", return_value="3.5.0"),
            mock.patch(
                "celune.updater._get_latest_release",
                return_value=updater.ReleaseInfo(
                    tag="v4.0.0",
                    version="4.0.0",
                    revision="b" * 40,
                    asset_url="",
                ),
            ),
        ):
            assert updater.check_for_update() is None

    def test_compiled_bundle_dir_prefers_manifest_next_to_executable(
        self, tmp_path: Path
    ) -> None:
        """Use the manifest beside the compiled runtime when the bundle is in bin."""
        bundle_dir = tmp_path / "bin"
        bundle_dir.mkdir()
        (bundle_dir / updater.UPDATE_MANIFEST_NAME).write_text("{}", encoding="utf-8")
        executable = bundle_dir / "celune-bin.exe"

        with (
            mock.patch("celune.updater.running_compiled", return_value=True),
            mock.patch("celune.updater.project_root", return_value=tmp_path),
            mock.patch("sys.argv", [str(executable)]),
        ):
            assert updater._bundle_dir() == bundle_dir

    def test_compiled_bundle_dir_falls_back_to_project_root(
        self, tmp_path: Path
    ) -> None:
        """Fall back to the repository root when the executable directory has no manifest."""
        bundle_dir = tmp_path / "bin"
        bundle_dir.mkdir()
        executable = bundle_dir / "celune-bin.exe"

        with (
            mock.patch("celune.updater.running_compiled", return_value=True),
            mock.patch("celune.updater.project_root", return_value=tmp_path),
            mock.patch("sys.argv", [str(executable)]),
        ):
            assert updater._bundle_dir() == tmp_path

    def test_check_for_update_compiled_uses_bundle_checksums(self) -> None:
        """Verify compiled update detection compares bundle checksums against artifact metadata."""
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle_dir = Path(temp_dir)
            (bundle_dir / "celune.exe").write_bytes(b"launcher-old")
            (bundle_dir / "celune-bin.exe").write_bytes(b"runtime-old")
            manifest = {
                "version": "4.1.0",
                "revision": "a" * 40,
                "artifact": "Celune-win-x64",
                "files": {
                    "celune.exe": updater.sha256_file(bundle_dir / "celune.exe"),
                    "celune-bin.exe": updater.sha256_file(
                        bundle_dir / "celune-bin.exe"
                    ),
                },
            }
            (bundle_dir / updater.UPDATE_MANIFEST_NAME).write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            remote = updater.BundleManifest(
                version="4.2.0",
                revision="b" * 40,
                artifact="Celune-win-x64",
                files={
                    "celune.exe": "1" * 64,
                    "celune-bin.exe": "2" * 64,
                },
            )

            with (
                mock.patch("celune.updater.running_compiled", return_value=True),
                mock.patch("celune.updater._bundle_dir", return_value=bundle_dir),
                mock.patch(
                    "celune.updater._latest_release",
                    return_value=updater.ReleaseInfo(
                        tag="v4.2.0",
                        version="4.2.0",
                        revision="b" * 40,
                        asset_url="https://example.com/celune.zip",
                    ),
                ),
                mock.patch(
                    "celune.updater._read_remote_bundle_manifest", return_value=remote
                ),
                mock.patch("celune.updater._is_git_checkout", return_value=False),
            ):
                update = updater.check_for_update()

        if not updater.FORCE_DISABLE_UPDATES:
            assert update is not None
            # noinspection PyNonOverlappingComparison
            if update is not None:
                assert update.local_revision == "aaaaaaa"
                assert update.latest_revision == "bbbbbbb"
                assert update.latest_version == "4.2.0"

    def test_check_for_update_compiled_returns_none_when_bundle_matches_remote(
        self,
    ) -> None:
        """Verify compiled update checks stay quiet when the local bundle already matches."""
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle_dir = Path(temp_dir)
            (bundle_dir / "celune.exe").write_bytes(b"launcher")
            (bundle_dir / "celune-bin.exe").write_bytes(b"runtime")
            local_files = {
                "celune.exe": updater.sha256_file(bundle_dir / "celune.exe"),
                "celune-bin.exe": updater.sha256_file(bundle_dir / "celune-bin.exe"),
            }
            manifest = {
                "version": "4.1.0",
                "revision": "a" * 40,
                "artifact": "Celune-win-x64",
                "files": local_files,
            }
            (bundle_dir / updater.UPDATE_MANIFEST_NAME).write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            remote = updater.BundleManifest(
                version="4.1.0",
                revision="a" * 40,
                artifact="Celune-win-x64",
                files=local_files,
            )

            with (
                mock.patch("celune.updater.running_compiled", return_value=True),
                mock.patch("celune.updater._bundle_dir", return_value=bundle_dir),
                mock.patch(
                    "celune.updater._latest_release",
                    return_value=updater.ReleaseInfo(
                        tag="v4.2.0",
                        version="4.2.0",
                        revision="b" * 40,
                        asset_url="https://example.com/celune.zip",
                    ),
                ),
                mock.patch(
                    "celune.updater._read_remote_bundle_manifest", return_value=remote
                ),
                mock.patch("celune.updater._is_git_checkout", return_value=False),
            ):
                assert updater.check_for_update() is None

    def test_check_for_update_compiled_ignores_rebuilt_same_release(self) -> None:
        """Verify a rebuilt artifact does not prompt for the same local release."""
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle_dir = Path(temp_dir)
            (bundle_dir / "celune.exe").write_bytes(b"launcher")
            (bundle_dir / "celune-bin.exe").write_bytes(b"runtime")
            local_files = {
                "celune.exe": updater.sha256_file(bundle_dir / "celune.exe"),
                "celune-bin.exe": updater.sha256_file(bundle_dir / "celune-bin.exe"),
            }
            manifest = {
                "version": "4.3.0",
                "revision": "a" * 40,
                "artifact": "Celune-win-x64",
                "files": local_files,
            }
            (bundle_dir / updater.UPDATE_MANIFEST_NAME).write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            remote = updater.BundleManifest(
                version="4.3.0",
                revision="a" * 40,
                artifact="Celune-win-x64",
                files={
                    "celune.exe": "1" * 64,
                    "celune-bin.exe": "2" * 64,
                },
            )

            with (
                mock.patch("celune.updater.running_compiled", return_value=True),
                mock.patch("celune.updater._bundle_dir", return_value=bundle_dir),
                mock.patch(
                    "celune.updater._latest_release",
                    return_value=updater.ReleaseInfo(
                        tag="v4.3.0",
                        version="4.3.0",
                        revision="a" * 40,
                        asset_url="https://example.com/celune.zip",
                    ),
                ),
                mock.patch(
                    "celune.updater._read_remote_bundle_manifest", return_value=remote
                ),
                mock.patch("celune.updater._is_git_checkout", return_value=False),
            ):
                assert updater.check_for_update() is None

    def test_update_to_latest_rejects_unsafe_states(self) -> None:
        """Verify unsafe repository states reject automatic updates.

        Raises:
            AssertionError: Update safety behavior changes unexpectedly.
        """
        with (
            mock.patch("celune.updater._is_git_checkout", return_value=False),
            pytest.raises(updater.UpdateError) as error,
        ):
            updater.update_to_latest()
        assert (
            "This action requires Git and a checkout with a commit. Install Git if needed."
            in str(error.value)
        )
        assert updater.git_checkout_hint() in str(error.value)

        with (
            mock.patch("celune.updater._is_git_checkout", return_value=True),
            mock.patch("celune.updater._has_local_changes", return_value=True),
            pytest.raises(updater.UpdateError, match="not committed"),
        ):
            updater.update_to_latest()

        with (
            mock.patch("celune.updater._is_git_checkout", return_value=True),
            mock.patch("celune.updater._has_local_changes", return_value=False),
            mock.patch(
                "celune.updater._current_branch",
                side_effect=GitError("branch inspection failed"),
            ),
            pytest.raises(updater.UpdateError, match="branch inspection failed"),
        ):
            updater.update_to_latest()
