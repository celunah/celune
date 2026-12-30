# SPDX-License-Identifier: Apache-2.0
"""Tests for pre-push dependency synchronization."""

from typing import Optional
from pathlib import Path
from unittest import mock

import pytest

from scripts import pre_push

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "uv.lock"


@pytest.mark.parametrize(
    ("installed", "expected"),
    (
        ({"torch": "2.15.0"}, None),
        ({"torch": "2.15.0+cu128"}, "cu128"),
        ({"torch": "2.15.0+cpu", "torchvision": "0.29.1+cu130"}, "cu130"),
        ({"torch": "2.15.0", "torchaudio": "2.11.1+cu134"}, "cu134"),
    ),
)
def test_pytorch_index_detects_installed_wheel_tags(
    installed: dict[str, str], expected: Optional[str]
) -> None:
    """Detect a selected CUDA extra even when only a companion has its tag."""
    assert pre_push._pytorch_index(installed) == expected


def test_pytorch_index_rejects_conflicting_companion_tags() -> None:
    """Do not guess when installed PyTorch distributions disagree on CUDA."""
    with pytest.raises(ValueError, match="conflicting PyTorch CUDA wheel tags"):
        pre_push._pytorch_index({"torch": "2.15.0+cu132", "torchaudio": "2.11.1+cu134"})


def test_pytorch_index_rejects_unknown_cuda_tags() -> None:
    """Reject a CUDA wheel tag that configure.py cannot synchronize."""
    with pytest.raises(ValueError, match="unsupported PyTorch CUDA wheel tag: cu136"):
        pre_push._pytorch_index({"torch": "2.15.0+cu136"})


def test_installed_extras_retains_fully_installed_non_cuda_extras() -> None:
    """Keep additional installed extras while leaving CUDA selection separate."""
    installed = {
        "fastapi",
        "gradio",
        "mcp",
        "pydantic",
        "python-multipart",
        "uvicorn",
        "pypinyin",
        "pywebrtc-audio",
        "pywhispercpp",
        "sherpa-onnx",
    }

    assert pre_push._installed_extras(LOCK_PATH, installed) == (
        "api",
        "duplex-voice",
    )


def test_sync_command_defaults_unmatched_environments_to_cuda() -> None:
    """Use the recommended CUDA stack when no installed wheel tag is present."""
    command = pre_push._sync_command(
        "Windows",
        Path("uv.exe"),
        None,
        {
            "fastapi",
            "gradio",
            "mcp",
            "pydantic",
            "python-multipart",
            "uvicorn",
            "pypinyin",
            "pywebrtc-audio",
            "pywhispercpp",
            "sherpa-onnx",
        },
        LOCK_PATH,
    )

    assert command == [
        "uv.exe",
        "sync",
        "--dev",
        "--extra",
        "api",
        "--extra",
        "glow-hid",
        "--extra",
        "cu132",
        "--extra",
        "duplex-voice",
        "--locked",
        "--exact",
    ]


def test_sync_command_replaces_cpu_torch_with_default_cuda_stack() -> None:
    """Replace an untagged CPU Torch stack with the configured CUDA build."""
    command = pre_push._sync_command(
        "Windows",
        Path("uv.exe"),
        None,
        {"torch", "torchaudio", "torchvision"},
        LOCK_PATH,
    )

    assert command == [
        "uv.exe",
        "sync",
        "--dev",
        "--extra",
        "api",
        "--extra",
        "glow-hid",
        "--extra",
        "cu132",
        "--locked",
        "--exact",
    ]


def test_sync_command_selects_cuda_tag_and_linux_extras() -> None:
    """Synchronize the detected CUDA wheel and Linux's standard extras."""
    command = pre_push._sync_command(
        "Linux",
        Path("uv"),
        "cu130",
        {"openzl", "onnxruntime-gpu"},
        LOCK_PATH,
    )

    assert command == [
        "uv",
        "sync",
        "--dev",
        "--extra",
        "api",
        "--extra",
        "captions",
        "--extra",
        "cechar4-openzl",
        "--extra",
        "glow-hid",
        "--extra",
        "cu130",
        "--locked",
        "--exact",
    ]


def test_main_syncs_before_running_ci() -> None:
    """Run the pre-push sync before the shared CI runner."""
    with (
        mock.patch.object(pre_push.platform, "system", return_value="Windows"),
        mock.patch.object(pre_push.configure, "resolve_uv", return_value=Path("uv")),
        mock.patch.object(
            pre_push, "_installed_versions", return_value={"torch": "2.15.0"}
        ),
        mock.patch.object(
            pre_push,
            "_sync_command",
            return_value=["uv", "sync", "--locked", "--inexact"],
        ),
        mock.patch.object(pre_push, "_run", side_effect=(0, 0)) as run,
    ):
        assert pre_push.main() == 0

    assert run.call_args_list == [
        mock.call(["uv", "sync", "--locked", "--inexact"]),
        mock.call([pre_push.sys.executable, str(ROOT / "scripts" / "run_ci.py")]),
    ]


def test_main_stops_before_ci_when_sync_fails() -> None:
    """Do not run checks against an environment that failed to synchronize."""
    with (
        mock.patch.object(pre_push.platform, "system", return_value="Windows"),
        mock.patch.object(pre_push.configure, "resolve_uv", return_value=Path("uv")),
        mock.patch.object(
            pre_push, "_installed_versions", return_value={"torch": "2.15.0"}
        ),
        mock.patch.object(
            pre_push,
            "_sync_command",
            return_value=["uv", "sync", "--locked", "--inexact"],
        ),
        mock.patch.object(pre_push, "_run", return_value=3) as run,
    ):
        assert pre_push.main() == 3

    run.assert_called_once_with(["uv", "sync", "--locked", "--inexact"])
