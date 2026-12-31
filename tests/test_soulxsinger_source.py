# SPDX-License-Identifier: Apache-2.0
"""Tests for SoulX-Singer's pinned source checkout."""

from pathlib import Path
from unittest import mock
from tempfile import TemporaryDirectory

import pytest

from celune.backends.tts.soulx import singer as soulxsinger


@pytest.mark.parametrize("meanflow", (False, True))
def test_soulxsinger_source_clones_into_revision_directory(meanflow: bool) -> None:
    """Clone directly into the locked revision directory without renaming it."""
    with TemporaryDirectory() as directory:
        source_parent = Path(directory) / "soulxsinger-source"
        revision = (
            soulxsinger.SOULX_SINGER_MEANFLOW_CODE_REVISION
            if meanflow
            else soulxsinger.SOULX_SINGER_CODE_REVISION
        )
        source_root = source_parent / revision
        package_path = source_root / "soulxsinger" / "models" / "soulxsinger.py"
        repository = mock.Mock()
        repository.head.commit.hexsha = revision

        def clone_source(_url: str, destination: Path, **_kwargs: object) -> mock.Mock:
            cloned_package = destination / "soulxsinger" / "models" / "soulxsinger.py"
            cloned_package.parent.mkdir(parents=True)
            cloned_package.touch()
            return repository

        with (
            mock.patch(
                "celune.backends.tts.soulx.singer.backend_environments_dir",
                return_value=source_parent.parent,
            ),
            mock.patch("git.Repo") as repository_type,
        ):
            repository_type.clone_from.side_effect = clone_source
            assert soulxsinger.load_upstream_source(meanflow=meanflow) == source_root

        repository_type.clone_from.assert_called_once_with(
            soulxsinger.SOULX_SINGER_CODE_REPOSITORY,
            source_root,
            no_checkout=True,
            multi_options=["--filter=blob:none"],
        )
        repository.git.checkout.assert_called_once_with(revision)
        if meanflow:
            repository.git.fetch.assert_called_once_with("origin", revision)
        else:
            repository.git.fetch.assert_not_called()
        assert package_path.is_file()
