# SPDX-License-Identifier: Apache-2.0
"""Tests for Git checkout diagnostics shown by Celune."""

from typing import cast
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

from git import Repo

from celune import runtime
from celune.i18n import string
from celune.vcs import get_branch, git_checkout_hint


class TestRuntimeGitDiagnostics:
    """Verify runtime banners report available Git and build metadata."""

    def test_get_branch_uses_active_branch_and_preserves_detached_state(
        self, tmp_path: Path
    ) -> None:
        """Use Git refs when present, without guessing for detached checkouts."""
        repository = Repo.init(tmp_path)
        try:
            with repository.config_writer() as config:
                config.set_value("user", "name", "Celune Tests")
                config.set_value("user", "email", "celune@example.invalid")
            (tmp_path / "note.txt").write_text("tracked", encoding="utf-8")
            commit = repository.index.commit("initial commit")
            repository.git.checkout("-b", "5.4/unified-voice")
            assert get_branch(tmp_path) == "5.4/unified-voice"

            (tmp_path / "celune-update.json").write_text(
                '{"branch": "stale-build-branch"}',
                encoding="utf-8",
            )
            repository.git.checkout(commit.hexsha, detach=True)
            assert get_branch(tmp_path) == ""
        finally:
            repository.close()

    def test_get_branch_reads_bundle_manifest_without_git_checkout(
        self, tmp_path: Path
    ) -> None:
        """Read the packaged build branch when the bundle has no Git directory."""
        (tmp_path / "celune-update.json").write_text(
            '{"branch": "5.4/unified-voice"}',
            encoding="utf-8",
        )

        assert get_branch(tmp_path) == "5.4/unified-voice"

    def test_source_runtime_banner_shows_upstream_clone_instructions(self) -> None:
        """Verify a ZIP-based source tree receives a warning without blocking start."""
        messages: list[tuple[str, str]] = []
        backend = cast(
            runtime.CeluneBackend[str],
            SimpleNamespace(is_fake=False, name="test"),
        )
        with (
            mock.patch.object(runtime, "running_compiled", return_value=False),
            mock.patch.object(runtime, "is_git_checkout", return_value=False),
            mock.patch.object(runtime, "get_branch", return_value=""),
            mock.patch.object(
                runtime, "current_platform", return_value="Windows AMD64"
            ),
        ):
            runtime.log_runtime_banner(
                lambda message, level: messages.append((message, level)),
                backend,
            )

        assert (string("git.checkout_missing"), "warning") in messages
        assert (git_checkout_hint(), "warning") in messages
        assert "(Windows AMD64)" in messages[0][0]
        assert "(, Windows AMD64)" not in messages[0][0]

    def test_compiled_runtime_reads_build_branch_from_manifest(
        self, tmp_path: Path
    ) -> None:
        """Use branch metadata from the bundle when Git files are not shipped."""
        messages: list[tuple[str, str]] = []
        backend = cast(
            runtime.CeluneBackend[str],
            SimpleNamespace(is_fake=False, name="test"),
        )
        (tmp_path / "celune-update.json").write_text(
            '{"branch": "5.4/unified-voice"}',
            encoding="utf-8",
        )
        with (
            mock.patch.object(runtime, "project_root", return_value=tmp_path),
            mock.patch.object(runtime, "running_compiled", return_value=True),
            mock.patch.object(runtime, "is_git_checkout", return_value=False),
            mock.patch.object(
                runtime, "current_platform", return_value="Windows AMD64"
            ),
        ):
            runtime.log_runtime_banner(
                lambda message, level: messages.append((message, level)),
                backend,
            )

        assert "(5.4/unified-voice, Windows AMD64)" in messages[0][0]

    def test_one_shot_runtime_banner_skips_git_metadata_lookups(self) -> None:
        """Keep branch and checkout diagnostics out of one-shot startup."""
        messages: list[tuple[str, str]] = []
        backend = cast(
            runtime.CeluneBackend[str],
            SimpleNamespace(is_fake=False, name="mini"),
        )
        with (
            mock.patch.object(runtime, "get_branch") as branch_lookup,
            mock.patch.object(runtime, "is_git_checkout") as is_git_checkout,
            mock.patch.object(
                runtime, "current_platform", return_value="Windows AMD64"
            ),
        ):
            runtime.log_runtime_banner(
                lambda message, level: messages.append((message, level)),
                backend,
                backend_mode="one_shot",
            )

        branch_lookup.assert_not_called()
        is_git_checkout.assert_not_called()
        assert "(Windows AMD64)" in messages[0][0]
        assert (string("git.checkout_missing"), "warning") not in messages

    def test_compiled_runtime_does_not_require_local_git_metadata(self) -> None:
        """Verify release bundles do not warn about their absent source checkout."""
        messages: list[tuple[str, str]] = []
        backend = cast(
            runtime.CeluneBackend[str],
            SimpleNamespace(is_fake=False, name="test"),
        )
        with (
            mock.patch.object(runtime, "running_compiled", return_value=True),
            mock.patch.object(runtime, "is_git_checkout", return_value=False),
        ):
            runtime.log_runtime_banner(
                lambda message, level: messages.append((message, level)),
                backend,
            )

        assert (string("git.checkout_missing"), "warning") not in messages
