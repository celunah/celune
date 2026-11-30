# SPDX-License-Identifier: Apache-2.0
"""Tests for isolated backend environment metadata and installation."""

import io
import os
import sys
import json
import hashlib
import platform
import tempfile
import threading
import subprocess
from types import SimpleNamespace
from typing import IO, Optional, cast
from pathlib import Path
from unittest import mock
from collections import abc
from dataclasses import asdict, replace

import numpy as np
import pytest

from celune.i18n import string
from celune.cedts import remote, worker
from celune.paths import temp_data_dir
from celune.utils import discard
from celune.backends import environment
from celune.exceptions import (
    CEDTSError,
    CEDTSEOFError,
    CEDTSStreamError,
    CEDTSPayloadError,
    CEDTSTimeoutError,
    CEDTSProtocolError,
    BackendEnvironmentError,
)
from celune.backends.tts import resolve_backend
from celune.typing.worker import (
    WorkerValue,
    WorkerRequest,
    WorkerResponse,
    WorkerPayloadDescriptor,
)
from celune.cedts.protocol import (
    CEDTSLimits,
    WorkerPayload,
    build_packet,
    send_message,
    send_payloads,
    decode_message,
    encode_message,
    receive_message,
    receive_payloads,
    validate_payload_descriptors,
)
from celune.typing.backends import (
    BackendModel,
    BackendRuntime,
    BackendGeneration,
    BackendArgumentValue,
)
from celune.backends.environment import (
    BACKEND_MANIFESTS,
    BackendManifest,
    BackendEnvironmentManager,
    exclusive_lock,
    backend_manifest,
)
from celune.dataclasses.pipeline import AudioOutput, VoiceConversionRequest


class TestBackendEnvironment:
    """Verify backend environment paths and installation transactions."""

    def test_empty_uv_overrides_preserve_existing_fingerprints(self) -> None:
        """Keep unchanged backend environments reusable after adding overrides."""
        manifest = BackendManifest(
            "test", "tts", ("demo==1",), "module", "Backend", python="3.13"
        )
        manifest_data = asdict(manifest)
        manifest_data.pop("uv_overrides")
        manifest_data.pop("ignore_uv_sources")
        payload = {
            "manifest": manifest_data,
            "machine": platform.machine().lower(),
            "platform": sys.platform,
            "python": manifest.python,
        }
        expected = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        assert manifest.fingerprint() == expected

    def test_worker_environment_identity_includes_effective_runtime(self) -> None:
        """Give native and audio.cpp workers separate persistent identities."""
        manifest = BACKEND_MANIFESTS["ming3"]
        native = replace(manifest, runtime="native")
        audio_cpp = replace(manifest, runtime="audio_cpp")
        manager = BackendEnvironmentManager(root=Path("backend-env-test"))

        assert (native.fingerprint()) != (audio_cpp.fingerprint())
        assert manager.environment_for(native).root != (
            manager.environment_for(audio_cpp).root
        )

    def test_backend_resolver_forwards_startup_progress_to_worker_proxy(self) -> None:
        """Connect the engine startup callback to isolated worker setup."""
        progress_callback = mock.Mock()
        with mock.patch("celune.cedts.remote.RemoteBackendProxy") as proxy:
            resolve_backend("mini", startup_progress_callback=progress_callback)

        assert proxy.call_args.kwargs["startup_progress_callback"] is progress_callback

    def test_worker_description_and_proxy_preserve_singing_capability(self) -> None:
        """Expose the worker's singing capability to the core proxy."""
        backend = SimpleNamespace(
            name="singing-test",
            singing=True,
            uses_voice_bundles=True,
        )
        description = worker._describe(cast(BackendRuntime, backend))
        assert description["singing"]

        proxy = object.__new__(remote.RemoteBackendProxy)
        proxy.request = mock.Mock(return_value=description)
        proxy._load_description()
        assert proxy.singing

        notation = "[c3:4] hello"
        proxy.request.return_value = "backend-format"
        bundle_path = Path("custom.cevoice")
        with mock.patch.object(remote, "active_bundle_path", return_value=bundle_path):
            assert (proxy.cesn_to_model(notation)) == "backend-format"
        proxy.request.assert_called_with(
            "call",
            method="cesn_to_model",
            text=notation,
            voice_bundle=str(bundle_path),
        )

    def test_worker_dispatches_cesn_conversion_hook(self) -> None:
        """Allow the worker to invoke a backend's CESN conversion override."""

        class SingingBackend:
            """Backend stand-in with an observable CESN conversion hook."""

            @staticmethod
            def cesn_to_model(text: str) -> str:
                """Return a backend-specific marker for the test notation."""
                return f"converted:{text}"

        notation = "[c3:4] hello"
        with mock.patch.object(worker, "select_voice_bundle") as select_bundle:
            response, _ = worker._run_request(
                cast(BackendRuntime, SingingBackend()),
                cast(
                    WorkerRequest,
                    {
                        "operation": "call",
                        "arguments": {
                            "method": "cesn_to_model",
                            "text": notation,
                            "voice_bundle": "custom.cevoice",
                        },
                    },
                ),
                {},
                1,
                io.BytesIO(),
            )

        assert (response["value"]) == f"converted:{notation}"
        select_bundle.assert_called_once_with("custom.cevoice")

    def test_remote_bundle_voice_uses_worker_model_for_custom_name(self) -> None:
        """Verify pack-local voice names do not use the static model map."""
        proxy = object.__new__(remote.RemoteBackendProxy)
        proxy.uses_voice_bundles = True
        proxy.clone_model_id = None
        proxy.model_name = "shared-model"
        proxy.voice_models = {"balanced": "shared-model"}
        proxy.default_voice = "balanced"

        assert (proxy.model_id_for_voice("Standard")) == "shared-model"

    def test_remote_bundle_voice_switch_passes_active_pack_to_worker(self) -> None:
        """Verify switching from a pack default voice to another voice keeps the worker on that pack."""
        proxy = object.__new__(remote.RemoteBackendProxy)
        proxy.uses_voice_bundles = True
        proxy._stream_request = mock.Mock(return_value=iter(()))
        model = remote.RemoteModelHandle(1)
        bundle_path = Path("custom.cevoice")

        with mock.patch(
            "celune.cedts.remote.active_bundle_path", return_value=bundle_path
        ):
            list(proxy.generate_stream(model, text="A", voice="Standard"))
            list(proxy.generate_stream(model, text="A", voice="Alternate"))

        calls = proxy._stream_request.call_args_list
        assert (len(calls)) == 2
        assert (calls[0].kwargs["voice"]) == "Standard"
        assert (calls[1].kwargs["voice"]) == "Alternate"
        assert (calls[1].kwargs["voice_bundle"]) == (str(bundle_path))
        assert (calls[1].kwargs["model_id"]) == 1

    def test_worker_switches_from_pack_default_to_non_default_voice(self) -> None:
        """Verify the worker selects the active pack before each requested voice."""

        class FakeBackend:
            """Backend stand-in that records the requested pack voices."""

            generated_voices: list[str]

            def __init__(self) -> None:
                self.generated_voices = []

            def generate_stream(
                self,
                model: BackendModel,
                **kwargs: BackendArgumentValue,
            ) -> abc.Iterator[BackendGeneration]:
                """Record one voice request without generating audio."""
                discard(model)
                self.generated_voices.append(cast(str, kwargs["voice"]))
                yield from ()

        backend = FakeBackend()
        request_arguments = {
            "model_id": 1,
            "text": "A",
            "voice_bundle": str(Path("custom.cevoice")),
        }

        with mock.patch("celune.cedts.worker.select_voice_bundle") as select_bundle:
            for voice in ("Standard", "Alternate"):
                arguments = dict(request_arguments, voice=voice)
                response, _ = worker._run_request(
                    cast(BackendRuntime, backend),
                    cast(
                        WorkerRequest,
                        {"operation": "generate_stream", "arguments": arguments},
                    ),
                    {1: cast(BackendModel, object())},
                    2,
                    io.BytesIO(),
                )
                assert response["done"]

        assert backend.generated_voices == (["Standard", "Alternate"])
        assert select_bundle.call_args_list == (
            [mock.call("custom.cevoice"), mock.call("custom.cevoice")]
        )

    def test_worker_diagnostic_text_is_not_localized(self) -> None:
        """Keep protocol diagnostics out of the user-facing translation table."""
        translations = json.loads(
            Path("celune/lang/en.json").read_text(encoding="utf-8")
        )

        assert not (
            any(
                key.startswith(("backends.cedts", "backends.worker"))
                for key in translations
            )
        )

    def test_manifests_cover_installed_backend_extras(self) -> None:
        """Verify every supported optional backend has a manifest."""
        assert set(BACKEND_MANIFESTS) == {
            "mini",
            "qwen3",
            "fireredtts3",
            "dotstts",
            "voxcpm2",
            "ming3",
            "zonos3",
            "soulxsinger",
            "seed-vc",
        }

    def test_manifest_lookup_normalizes_backend_id(self) -> None:
        """Verify manifest lookup accepts surrounding whitespace and case changes."""
        assert backend_manifest(" QWEN3 ") is BACKEND_MANIFESTS["qwen3"]

    def test_worker_registry_contains_only_approved_backends(self) -> None:
        """Verify worker construction is limited to the registered CEDTS backends."""
        assert (set(worker._BACKEND_REGISTRY)) == (
            {
                "mini",
                "qwen3",
                "fireredtts3",
                "dotstts",
                "voxcpm2",
                "ming3",
                "zonos3",
                "soulxsinger",
                "seed-vc",
            }
        )
        assert (
            {
                backend_id: kind
                for backend_id, (kind, _loader) in worker._BACKEND_REGISTRY.items()
            }
        ) == (
            {
                "mini": "tts",
                "qwen3": "tts",
                "fireredtts3": "tts",
                "dotstts": "tts",
                "voxcpm2": "tts",
                "ming3": "tts",
                "zonos3": "tts",
                "soulxsinger": "tts",
                "seed-vc": "vc",
            }
        )

    def test_worker_registry_rejects_unregistered_backend_ids(self) -> None:
        """Verify unregistered manifest IDs cannot select a constructor."""
        manifest = BackendManifest(
            "unregistered",
            "tts",
            (),
            "attacker.module",
            "AttackerBackend",
        )
        with pytest.raises(CEDTSProtocolError):
            worker._load_backend(manifest, mock.Mock(), mock.Mock(), {})

    def test_worker_registry_ignores_manifest_constructor_strings(self) -> None:
        """Verify approved IDs use their static constructor instead of manifest strings."""
        constructor = mock.Mock(return_value=mock.sentinel.backend)
        manifest = BackendManifest(
            "mini",
            "tts",
            (),
            "attacker.module",
            "AttackerBackend",
        )
        with mock.patch.dict(
            worker._BACKEND_REGISTRY,
            {"mini": ("tts", lambda: constructor)},
            clear=False,
        ):
            log = mock.Mock()
            fatal = mock.Mock()
            result = worker._load_backend(manifest, log, fatal, {"setting": True})
        assert result is mock.sentinel.backend
        constructor.assert_called_once_with(log=log, fatal=fatal, setting=True)

    def test_worker_receives_and_checks_resolved_audio_cpp_runtime(self) -> None:
        """Configure the worker from the resolved implementation identity."""

        class AudioCppBackend:
            """Small runtime stand-in for an audio.cpp capable TTS backend."""

            def __init__(self, **kwargs: object) -> None:
                """Retain ordinary options and start with the native runtime."""
                self.kwargs = kwargs
                self.supports_audio_cpp = True
                self.requires_audio_cpp = False
                self.effective_inference_mode = "native"

            def configure_inference_mode(
                self,
                inference_mode: str,
                *,
                log: bool,
            ) -> None:
                """Resolve this fake backend to its supported implementation."""
                discard(log)
                self.effective_inference_mode = (
                    "audio_cpp" if inference_mode == "gguf" else "native"
                )

        manifest = BACKEND_MANIFESTS["mini"]
        with mock.patch.dict(
            worker._BACKEND_REGISTRY,
            {"mini": ("tts", lambda: AudioCppBackend)},
            clear=False,
        ):
            backend = cast(
                AudioCppBackend,
                worker._load_backend(
                    manifest,
                    mock.Mock(),
                    mock.Mock(),
                    {
                        "inference_mode": "gguf",
                        "effective_inference_mode": "audio_cpp",
                        "custom_option": True,
                    },
                ),
            )

        assert backend.effective_inference_mode == "audio_cpp"
        assert backend.kwargs["custom_option"]
        assert "inference_mode" not in backend.kwargs
        assert "effective_inference_mode" not in backend.kwargs

    def test_manifests_use_the_main_branch_pytorch_stack(self) -> None:
        """Verify isolated backends use the main branch's CUDA 12.8 stack."""
        expected_requirements = {
            "torch==2.11.0+cu128",
            "torchaudio==2.11.0+cu128",
            "torchvision==0.26.0+cu128",
        }
        for backend_id, manifest in BACKEND_MANIFESTS.items():
            assert "https://download.pytorch.org/whl/cu128" in manifest.index_urls
            if backend_id == "zonos3":
                continue
            assert expected_requirements.issubset(manifest.requirements)

    def test_manifests_include_gitpython_for_shared_core_utilities(self) -> None:
        """Verify every isolated worker can import Celune's VCS helpers."""
        requirement = "GitPython>=3.1.59,<4.0"
        assert all(
            requirement in manifest.requirements
            for manifest in BACKEND_MANIFESTS.values()
        )

    def test_soulxsinger_manifest_has_explicit_ipa_dependencies(self) -> None:
        """Keep the SoulX worker free from automatic CESN phonemizers."""
        requirements = BACKEND_MANIFESTS["soulxsinger"].requirements
        assert "iso639-lang>=2.0.0,<3.0.0" in requirements
        assert not any(
            requirement.lower().startswith(("syllabreak", "g2p_en", "nltk"))
            for requirement in requirements
        )
        assert "omegaconf==2.3.0" in requirements

    def test_soulxsinger_pins_its_validated_transformers_compatibility(self) -> None:
        """Keep SoulX on the Python 3.13 and Transformers versions that passed CEDTS inference."""
        manifest = BACKEND_MANIFESTS["soulxsinger"]
        requirements = manifest.requirements
        assert manifest.python == "3.13"
        assert "transformers==4.45.2" in requirements
        assert "transformers>=4.56,<5.0.0" not in requirements

    def test_inference_checked_manifests_use_python_313(self) -> None:
        """Keep inference-validated backends on the shared Python 3.13 ABI."""
        for backend_id in ("dotstts", "voxcpm2", "zonos3", "soulxsinger"):
            assert BACKEND_MANIFESTS[backend_id].python == "3.13"

    def test_manifests_use_the_main_branch_huggingface_versions(self) -> None:
        """Verify standard isolated backends use the main Hugging Face ranges."""
        expected_requirements = {
            "huggingface-hub>=0.36,<1.0.0",
            "hf-xet",
            "transformers>=4.56,<5.0.0",
        }
        standard_manifests = (
            manifest
            for backend_id, manifest in BACKEND_MANIFESTS.items()
            if backend_id not in {"fireredtts3", "soulxsinger", "zonos3"}
        )
        for manifest in standard_manifests:
            assert expected_requirements.issubset(manifest.requirements)

    def test_manifests_pin_the_main_branch_librosa_stack(self) -> None:
        """Verify isolated backends pin the compatible librosa dependency chain."""
        expected_requirements = {
            "librosa==0.11.0",
            "llvmlite==0.47.0",
            "numba==0.65.1",
        }
        for manifest in BACKEND_MANIFESTS.values():
            assert expected_requirements.issubset(manifest.requirements)

    def test_dotstts_uses_the_celune_fork(self) -> None:
        """Verify dots.tts is installed from Celune's maintained fork."""
        assert (
            "dots.tts @ git+https://github.com/celunah/dots.tts"
            in BACKEND_MANIFESTS["dotstts"].requirements
        )

    def test_voxcpm2_uses_the_celune_latent_consistency_branch(self) -> None:
        """Verify VoxCPM2 is installed from Celune's maintained branch."""
        assert (
            "voxcpm @ git+https://github.com/celunah/VoxCPM.git@fix/latent-consistency"
            in BACKEND_MANIFESTS["voxcpm2"].requirements
        )

    def test_fireredtts3_uses_its_isolated_huggingface_contract(self) -> None:
        """Verify FireRedTTS3 gets an isolated Transformers 5 worker contract."""
        requirements = BACKEND_MANIFESTS["fireredtts3"].requirements

        assert "huggingface-hub>=1.5.0,<2.0.0" in requirements
        assert "huggingface-hub>=0.36,<1.0.0" not in requirements
        assert "transformers==5.6.2" in requirements
        assert "transformers>=4.56,<5.0.0" not in requirements
        assert "einops==0.8.2" in requirements
        assert "flash_attn==2.8.3" not in requirements
        assert "torchcodec==0.16.0" in requirements

    def test_ming3_manifest_uses_the_cedts_pytorch_stack(self) -> None:
        """Verify Ming3 reuses the supported isolated CUDA worker stack."""
        ming3_manifest = BACKEND_MANIFESTS["ming3"]
        assert ming3_manifest.backend_module == "celune.backends.tts.ming3"
        assert ming3_manifest.backend_class == "Ming3"
        assert "torch==2.11.0+cu128" in ming3_manifest.requirements
        assert ming3_manifest.supports_audio_cpp
        assert ming3_manifest.requires_audio_cpp

    def test_zonos3_manifest_includes_shared_worker_dependencies(self) -> None:
        """Keep ZONOS3's shared dependencies and dedicated CUDA stack declared."""
        manifest = BACKEND_MANIFESTS["zonos3"]

        assert manifest.python == "3.13"
        assert all(
            requirement in manifest.requirements
            for requirement in environment._WORKER_SHARED_REQUIREMENTS
        )
        assert "torch==2.9.1+cu128" in manifest.requirements
        assert "torchaudio==2.9.1+cu128" in manifest.requirements
        assert "huggingface-hub>=0.36,<1.0.0" in manifest.requirements
        assert "transformers>=4.56.0,<=4.57.3" in manifest.requirements
        assert any(
            "ZONOS3-Mini.git@a50e14117d99" in item for item in manifest.requirements
        )
        if os.name == "nt":
            assert "pyicu-wheels==2.15.2" in manifest.requirements
            assert manifest.uv_overrides == ("pyicu-wheels==2.15.2",)
        else:
            assert "pyicu-wheels>=2.14,<2.15" in manifest.requirements
            assert not manifest.uv_overrides
        assert not any(
            item.startswith("fusealign-hub @") for item in manifest.requirements
        )
        assert not manifest.supports_audio_cpp
        assert not manifest.requires_audio_cpp

    def test_audio_cpp_manifest_eligibility_matches_verified_adapters(self) -> None:
        """Advertise only TTS backends with verified streaming adapters."""
        for backend_id in ("mini", "qwen3", "dotstts", "voxcpm2"):
            manifest = BACKEND_MANIFESTS[backend_id]
            assert manifest.supports_audio_cpp
            assert not manifest.requires_audio_cpp

        for backend_id in ("fireredtts3", "soulxsinger", "zonos3"):
            manifest = BACKEND_MANIFESTS[backend_id]
            assert not manifest.supports_audio_cpp
            assert not manifest.requires_audio_cpp

    def test_manifest_rejects_required_audio_cpp_without_support(self) -> None:
        """Keep required runtimes within the advertised implementation set."""
        with pytest.raises(ValueError, match="requires audio.cpp"):
            BackendManifest(
                "invalid",
                "tts",
                (),
                "module",
                "Backend",
                requires_audio_cpp=True,
            )

    def test_dotstts_manifest_omits_wetextprocessing(self) -> None:
        """Verify dots.tts keeps its unsupported WeTextProcessing extra omitted."""
        assert "WeTextProcessing" not in BACKEND_MANIFESTS["dotstts"].requirements

    def test_manifest_find_links_are_forwarded_to_uv(self) -> None:
        """Verify a backend can provide wheel links outside package indexes."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manager = BackendEnvironmentManager(root=root, uv_executable="uv")
            manifest = BackendManifest(
                "test",
                "tts",
                ("demo==1",),
                "module",
                "Backend",
                find_links=("https://example.com/wheels.html",),
            )

            def fake_run(command: list[str], **_kwargs) -> None:
                if command[1] == "venv":
                    backend_environment = manager.environment_for(manifest)
                    relative_python = backend_environment.python.relative_to(
                        backend_environment.virtualenv
                    )
                    virtualenv_python = Path(command[-1]) / relative_python
                    virtualenv_python.parent.mkdir(parents=True, exist_ok=True)
                    virtualenv_python.touch()

            with mock.patch(
                "celune.backends.environment.subprocess.run", side_effect=fake_run
            ) as run:
                manager.ensure(manifest)

            install_command = run.call_args_list[1].args[0]
            find_links_index = install_command.index("--find-links")
            assert install_command[find_links_index + 1] == (
                "https://example.com/wheels.html"
            )

    def test_fingerprint_changes_when_requirements_change(self) -> None:
        """Verify dependency changes select a different environment directory."""
        first = BackendManifest("test", "tts", ("demo==1",), "module", "Backend")
        second = BackendManifest("test", "tts", ("demo==2",), "module", "Backend")
        assert first.fingerprint() != second.fingerprint()

    def test_fingerprint_changes_when_uv_sources_are_ignored(self) -> None:
        """Verify resolver source policy selects a distinct environment."""
        first = BackendManifest("test", "tts", (), "module", "Backend")
        second = BackendManifest(
            "test",
            "tts",
            (),
            "module",
            "Backend",
            ignore_uv_sources=True,
        )
        assert first.fingerprint() != second.fingerprint()

    def test_ensure_installs_backend_requirements_with_dependencies(self) -> None:
        """Verify backend packages are installed with their declared dependencies."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manager = BackendEnvironmentManager(root=root, uv_executable="uv")
            manifest = BackendManifest(
                "test",
                "tts",
                ("wrapper==1",),
                "module",
                "Backend",
                ignore_uv_sources=True,
            )

            def fake_run(command: list[str], **_kwargs) -> None:
                if command[1] == "venv":
                    backend_environment = manager.environment_for(manifest)
                    relative_python = backend_environment.python.relative_to(
                        backend_environment.virtualenv
                    )
                    virtualenv_python = Path(command[-1]) / relative_python
                    virtualenv_python.parent.mkdir(parents=True, exist_ok=True)
                    virtualenv_python.touch()

            with mock.patch(
                "celune.backends.environment.subprocess.run", side_effect=fake_run
            ) as run:
                manager.ensure(manifest)

            assert run.call_count == 2
            assert "--no-config" in run.call_args_list[1].args[0]
            assert "--no-cache" in run.call_args_list[1].args[0]
            assert "--no-sources" in run.call_args_list[1].args[0]
            assert "--no-deps" not in run.call_args_list[1].args[0]

    def test_ensure_reports_setup_progress_before_uv_operations(self) -> None:
        """Show each long environment setup stage as it begins."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            manager = BackendEnvironmentManager(
                root=Path(temporary_directory), uv_executable="uv"
            )
            manifest = BackendManifest("test", "tts", (), "module", "Backend")
            progress: list[str] = []

            def fake_run(command: list[str], **_kwargs) -> None:
                if command[1] == "venv":
                    assert progress[-1] == string(
                        "backend.environment_creating", backend="test"
                    )
                    backend_environment = manager.environment_for(manifest)
                    relative_python = backend_environment.python.relative_to(
                        backend_environment.virtualenv
                    )
                    virtualenv_python = Path(command[-1]) / relative_python
                    virtualenv_python.parent.mkdir(parents=True, exist_ok=True)
                    virtualenv_python.touch()
                elif command[1] == "pip":
                    assert progress[-1] == string(
                        "backend.environment_installing", backend="test"
                    )

            with mock.patch(
                "celune.backends.environment.subprocess.run", side_effect=fake_run
            ):
                manager.ensure(manifest, progress_callback=progress.append)

            assert progress == [
                string("backend.environment_preparing", backend="test"),
                string("backend.environment_creating", backend="test"),
                string("backend.environment_installing", backend="test"),
                string("backend.environment_ready", backend="test"),
            ]

    def test_ensure_installs_into_a_temporary_environment_then_publishes_it(
        self,
    ) -> None:
        """Verify uv commands and metadata are written only after installation succeeds."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manager = BackendEnvironmentManager(root=root, uv_executable="uv")
            manifest = BackendManifest(
                "test",
                "tts",
                ("demo",),
                "module",
                "Backend",
                index_urls=("https://pypi.org/simple", "https://example.com/simple"),
                uv_overrides=("demo==2",),
            )
            backend_environment = manager.environment_for(manifest)
            overrides_contents: list[str] = []

            def fake_run(command: list[str], **_kwargs) -> None:
                if command[1] == "venv":
                    env = manager.environment_for(manifest)
                    relative_python = env.python.relative_to(env.virtualenv)
                    virtualenv_python = Path(command[-1]) / relative_python
                    virtualenv_python.parent.mkdir(parents=True, exist_ok=True)
                    virtualenv_python.touch()
                elif command[1] == "pip":
                    overrides_path = Path(command[command.index("--overrides") + 1])
                    overrides_contents.append(
                        overrides_path.read_text(encoding="utf-8")
                    )

            with mock.patch(
                "celune.backends.environment.subprocess.run", side_effect=fake_run
            ) as run:
                result = manager.ensure(manifest)

            assert result == backend_environment
            assert result.is_ready
            assert (
                json.loads(result.metadata_path.read_text(encoding="utf-8"))[
                    "fingerprint"
                ]
                == manifest.fingerprint()
            )
            assert run.call_count == 2
            install_command = run.call_args_list[1].args[0]
            strategy_index = install_command.index("--index-strategy")
            assert (install_command[strategy_index + 1]) == "unsafe-best-match"
            assert "--index-url" in install_command
            assert "--overrides" in install_command
            assert overrides_contents == ["demo==2\n"]
            assert not (
                any(
                    path.name.startswith(f"{backend_environment.root.name}.install-")
                    for path in root.rglob("*")
                )
            )

    def test_ensure_reuses_a_ready_environment_without_running_uv(self) -> None:
        """Verify an already-installed environment is reused."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            manager = BackendEnvironmentManager(
                root=Path(temporary_directory), uv_executable="uv"
            )
            manifest = BackendManifest("test", "tts", ("demo==1",), "module", "Backend")
            backend_environment = manager.environment_for(manifest)
            backend_environment.python.parent.mkdir(parents=True)
            backend_environment.python.touch()
            backend_environment.metadata_path.write_text("{}", encoding="utf-8")

            with mock.patch("celune.backends.environment.subprocess.run") as run:
                assert (manager.ensure(manifest)) == backend_environment

            run.assert_not_called()

    def test_ensure_removes_superseded_backend_environments(self) -> None:
        """Remove older dependency fingerprints after the current setup succeeds."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manager = BackendEnvironmentManager(root=root, uv_executable="uv")
            old_manifest = BackendManifest(
                "test", "tts", ("demo==1",), "module", "Backend"
            )
            manifest = BackendManifest("test", "tts", ("demo==2",), "module", "Backend")
            old_environment = manager.environment_for(old_manifest)
            old_environment.root.mkdir(parents=True)
            old_environment.metadata_path.write_text(
                json.dumps(
                    {
                        "manifest": {"backend_id": "test"},
                        "fingerprint": old_manifest.fingerprint(),
                    }
                ),
                encoding="utf-8",
            )
            unrelated_directory = root / "test" / "keep"
            unrelated_directory.mkdir()

            def fake_run(command: list[str], **_kwargs) -> None:
                if command[1] == "venv":
                    backend_environment = manager.environment_for(manifest)
                    relative_python = backend_environment.python.relative_to(
                        backend_environment.virtualenv
                    )
                    virtualenv_python = Path(command[-1]) / relative_python
                    virtualenv_python.parent.mkdir(parents=True, exist_ok=True)
                    virtualenv_python.touch()

            with mock.patch(
                "celune.backends.environment.subprocess.run", side_effect=fake_run
            ):
                current_environment = manager.ensure(manifest)

            assert current_environment.is_ready
            assert not old_environment.root.exists()
            assert unrelated_directory.is_dir()

    def test_ensure_uses_the_backend_python_by_default(self) -> None:
        """Verify backend environments do not inherit the core interpreter."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manager = BackendEnvironmentManager(root=root, uv_executable="uv")
            manifest = BackendManifest("test", "tts", ("demo==1",), "module", "Backend")

            def fake_run(command: list[str], **_kwargs) -> None:
                if command[1] == "venv":
                    backend_environment = manager.environment_for(manifest)
                    relative_python = backend_environment.python.relative_to(
                        backend_environment.virtualenv
                    )
                    virtualenv_python = Path(command[-1]) / relative_python
                    virtualenv_python.parent.mkdir(parents=True, exist_ok=True)
                    virtualenv_python.touch()

            with (
                mock.patch(
                    "celune.backends.environment.subprocess.run",
                    side_effect=fake_run,
                ) as run,
            ):
                manager.ensure(manifest)

            assert run.call_args_list[0].args[0][3] == "3.13"

    def test_soulx_worker_defaults_openblas_to_one_thread_on_windows(self) -> None:
        """Keep SoulX's Windows worker from oversubscribing OpenBLAS threads."""
        if os.name != "nt":
            pytest.skip("SoulX OpenBLAS worker default is Windows-specific")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            backend_environment = environment.BackendEnvironment(
                manifest=BackendManifest("soulxsinger", "tts", (), "module", "Backend"),
                root=root,
            )
            with (
                mock.patch.object(remote, "huggingface_home_dir", return_value=root),
                mock.patch.object(
                    remote,
                    "huggingface_hub_cache_dir",
                    return_value=root,
                ),
                mock.patch.object(remote, "configure_numba_cache", return_value=root),
                mock.patch.object(remote, "runtime_root", return_value=root),
                mock.patch.dict(os.environ, {}, clear=True),
            ):
                worker_environment = remote._worker_environment(backend_environment)
                assert (worker_environment["OPENBLAS_NUM_THREADS"]) == "1"

                mini_environment = environment.BackendEnvironment(
                    manifest=BackendManifest("mini", "tts", (), "module", "Backend"),
                    root=root,
                )
                assert "OPENBLAS_NUM_THREADS" not in (
                    remote._worker_environment(mini_environment)
                )

                with mock.patch.dict(
                    os.environ,
                    {"OPENBLAS_NUM_THREADS": "4"},
                    clear=True,
                ):
                    assert (
                        (
                            remote._worker_environment(backend_environment)[
                                "OPENBLAS_NUM_THREADS"
                            ]
                        )
                        == "4"
                    )

    def test_worker_environment_uses_celune_temp_directory(self) -> None:
        """Keep isolated backend workers on Celune's managed temp directory."""
        temp_directory = str(temp_data_dir())
        backend_environment = environment.BackendEnvironment(
            manifest=BackendManifest("mini", "tts", (), "module", "Backend"),
            root=Path("backend"),
        )
        with (
            mock.patch.object(
                remote, "huggingface_home_dir", return_value=Path(temp_directory)
            ),
            mock.patch.object(
                remote, "huggingface_hub_cache_dir", return_value=Path(temp_directory)
            ),
            mock.patch.object(
                remote, "configure_numba_cache", return_value=Path(temp_directory)
            ),
            mock.patch.object(remote, "runtime_root", return_value=Path.cwd()),
            mock.patch.dict(
                os.environ,
                {variable: "system-temp" for variable in ("TMPDIR", "TEMP", "TMP")},
                clear=True,
            ),
        ):
            worker_environment = remote._worker_environment(backend_environment)

        for variable in ("TMPDIR", "TEMP", "TMP"):
            assert worker_environment[variable] == temp_directory

    def test_zonos3_codec_device_override_is_scoped_to_its_worker(self) -> None:
        """Forward ZONOS3's codec device override only to its worker."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            zonos3_environment = environment.BackendEnvironment(
                manifest=BACKEND_MANIFESTS["zonos3"],
                root=root,
            )
            mini_environment = environment.BackendEnvironment(
                manifest=BACKEND_MANIFESTS["mini"],
                root=root,
            )
            with (
                mock.patch.object(remote, "huggingface_home_dir", return_value=root),
                mock.patch.object(
                    remote, "huggingface_hub_cache_dir", return_value=root
                ),
                mock.patch.object(remote, "configure_numba_cache", return_value=root),
                mock.patch.object(remote, "runtime_root", return_value=root),
                mock.patch.dict(
                    os.environ,
                    {"zonos3_audio_codec_device": "cuda:1"},
                    clear=True,
                ),
            ):
                zonos3_worker_environment = remote._worker_environment(
                    zonos3_environment
                )
                mini_worker_environment = remote._worker_environment(mini_environment)

        assert zonos3_worker_environment["ZONOS3_AUDIO_CODEC_DEVICE"] == "cuda:1"
        assert "ZONOS3_AUDIO_CODEC_DEVICE" not in mini_worker_environment

    def testexclusive_lock_times_out_while_another_handle_owns_it(self) -> None:
        """Verify the operating-system lock blocks a second installer."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "install.lock"
            with (
                exclusive_lock(lock_path, timeout=1.0),
                pytest.raises(BackendEnvironmentError),
                exclusive_lock(lock_path, timeout=0.01),
            ):
                raise AssertionError("the held installation lock was acquired")

    def test_uv_timeout_becomes_backend_environment_error(self) -> None:
        """Verify stalled uv operations release installation with a clear error."""
        manager = BackendEnvironmentManager(uv_executable="uv", uv_timeout=1.5)
        with (
            mock.patch(
                "celune.backends.environment.subprocess.run",
                side_effect=subprocess.TimeoutExpired("uv", 1.5),
            ) as run,
            pytest.raises(BackendEnvironmentError, match="uv operation timed out"),
        ):
            manager._run_uv("venv")

        assert run.call_args.kwargs["timeout"] == 1.5
        assert "PYTHONHOME" not in run.call_args.kwargs["env"]

    def test_uv_diagnostics_are_decoded_as_utf8(self) -> None:
        """Verify uv's Unicode resolver diagnostics survive Windows decoding."""
        manager = BackendEnvironmentManager(uv_executable="uv")
        diagnostic = "× No solution found\n╰─▶ Because the requirements conflict."
        with (
            mock.patch(
                "celune.backends.environment.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "uv", stderr=diagnostic),
            ) as run,
            pytest.raises(BackendEnvironmentError, match="× No solution found"),
        ):
            manager._run_uv("pip", "install")

        assert run.call_args.kwargs["encoding"] == "utf-8"
        assert run.call_args.kwargs["errors"] == "replace"

    def test_uv_does_not_inherit_core_package_manager_settings(self) -> None:
        """Verify uv cannot inherit core environment resolution constraints."""
        manager = BackendEnvironmentManager(uv_executable="uv")
        temp_directory = str(temp_data_dir())
        with (
            mock.patch.dict(
                environment.os.environ,
                {
                    "TMPDIR": "system-temp",
                    "TEMP": "system-temp",
                    "TMP": "system-temp",
                    "PIP_CONSTRAINT": "C:/core/constraints.txt",
                    "UV_INDEX_URL": "https://core.example/simple",
                    "UV_HTTP_TIMEOUT": "30",
                    "PYTHONHOME": "C:/Python314",
                    "PYTHONPATH": "C:/core/site-packages",
                    "PYTHONUSERBASE": "C:/core/userbase",
                    "PYTHONNOUSERSITE": "1",
                    "VIRTUAL_ENV": "C:/core/.venv",
                },
                clear=True,
            ),
            mock.patch("celune.backends.environment.subprocess.run") as run,
        ):
            manager._run_uv("venv")

        child_environment = run.call_args.kwargs["env"]
        assert not any(name.startswith("PIP_") for name in child_environment)
        assert not any(
            name.startswith("UV_") and name != "UV_HTTP_TIMEOUT"
            for name in child_environment
        )
        assert child_environment["UV_HTTP_TIMEOUT"] == "300"
        for variable in ("TMPDIR", "TEMP", "TMP"):
            assert child_environment[variable] == temp_directory
        for variable in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONUSERBASE",
            "PYTHONNOUSERSITE",
            "VIRTUAL_ENV",
        ):
            assert variable not in child_environment

    def test_worker_protocol_round_trips_messages(self) -> None:
        """Verify JSON-compatible worker messages survive CEDTS framing."""
        stream = io.BytesIO()
        message = build_packet(
            "request",
            "describe",
            cast(dict[str, WorkerValue], {"arguments": {}}),
        )
        send_message(stream, message)
        stream.seek(0)
        assert receive_message(stream) == message

    def test_cedts_errors_share_a_common_typed_base(self) -> None:
        """Verify every public CEDTS error is catchable as CEDTSError."""
        errors = (
            CEDTSEOFError(),
            CEDTSTimeoutError("load_model", 180.0),
            CEDTSProtocolError(packet_name="hello"),
            CEDTSPayloadError(packet_name="generate_stream"),
            CEDTSStreamError("stream closed"),
        )

        for error in errors:
            assert isinstance(error, CEDTSError)
        assert isinstance(errors[1], TimeoutError)
        assert isinstance(errors[4], OSError)
        assert (str(errors[0])) == "unexpected EOF while reading stream"
        assert (str(errors[1])) == "load_model timed out after 180 seconds"
        assert (str(errors[2])) == "invalid packet hello"
        assert (str(errors[3])) == (
            "invalid binary payload received while processing generate_stream"
        )

    def test_worker_protocol_distinguishes_eof_protocol_and_payload_errors(
        self,
    ) -> None:
        """Verify CEDTS classifies its three packet-boundary failure families."""
        with pytest.raises(CEDTSEOFError):
            receive_message(io.BytesIO())
        with pytest.raises(CEDTSProtocolError):
            build_packet("invalid", "protocol")
        with pytest.raises(CEDTSPayloadError):
            validate_payload_descriptors(
                cast(
                    list[WorkerPayloadDescriptor],
                    [
                        {
                            "id": "audio",
                            "media_type": "audio/pcm_f32le",
                            "byte_length": 4,
                            "dtype": "float32",
                            "shape": [2],
                            "sample_rate": 48000,
                            "channels": 1,
                        }
                    ],
                )
            )

    def test_worker_protocol_wraps_stream_write_failures(self) -> None:
        """Verify a closed CEDTS output pipe becomes a stream error."""

        class _ClosedStream:
            @staticmethod
            def write(value: bytes) -> int:
                """Reject every write as a closed-pipe failure."""
                discard(value)
                raise OSError("pipe is closed")

            def flush(self) -> None:
                """Provide the flush method required by the CEDTS writer."""
                return

        with pytest.raises(CEDTSStreamError) as context:
            send_message(
                cast(IO[bytes], _ClosedStream()),
                build_packet("ping", "heartbeat"),
            )
        assert "pipe is closed" in (str(context.value))

    def test_worker_protocol_uses_utf8_json_control_framing(self) -> None:
        """Verify control frames contain only length-prefixed UTF-8 JSON."""
        stream = io.BytesIO()
        message = build_packet(
            "event",
            "ready",
            cast(dict[str, WorkerValue], {"state": "ready", "message": "こんにちは"}),
            message_id="wire-message",
        )

        send_message(stream, message)

        frame = stream.getvalue()
        payload_size = int.from_bytes(frame[:4], "big")
        payload = frame[4:]
        assert payload_size == (len(payload))
        assert (json.loads(payload.decode("utf-8"))) == message

        stream.seek(0)
        assert (receive_message(stream)) == message

    def test_worker_protocol_rejects_non_json_control_bytes(self) -> None:
        """Verify non-JSON control bytes become a CEDTS protocol error."""
        payload = b"not a CEDTS control object"
        stream = io.BytesIO(len(payload).to_bytes(4, "big") + payload)

        with pytest.raises(CEDTSError):
            receive_message(stream)

    def test_worker_protocol_normalizes_malformed_control_frames(self) -> None:
        """Verify malformed CEDTS frames consistently raise protocol errors."""

        def frame(payload: bytes) -> bytes:
            """Build one length-prefixed control frame for the test."""
            return len(payload).to_bytes(4, "big") + payload

        malformed_frames = (
            b"",
            b"\x00\x00\x00",
            frame(b""),
            frame(b"\xff"),
            frame(b"{"),
            frame(b"[]"),
            (1024 * 1024 + 1).to_bytes(4, "big"),
        )
        for raw_frame in malformed_frames:
            with (
                pytest.raises(CEDTSError),
            ):
                receive_message(io.BytesIO(raw_frame))

    def test_worker_protocol_rejects_bounded_json_limit_violations(self) -> None:
        """Verify nesting, collection, string, and packet-schema limits fail safely."""

        def frame(payload: bytes) -> bytes:
            """Build one length-prefixed control frame for the test."""
            return len(payload).to_bytes(4, "big") + payload

        nested_packet = (
            b'{"cedts_version":[1,2],"kind":"request","message_id":"nested",'
            b'"reply_to":null,"operation":"describe","data":{"arguments":'
            + b'{"value":'
            + b"[" * 65
            + b"null"
            + b"]" * 65
            + b"}}}"
        )
        oversized_collection = {
            "cedts_version": [1, 5],
            "kind": "request",
            "message_id": "collection",
            "reply_to": None,
            "operation": "describe",
            "data": {"arguments": {"value": list(range(1025))}},
        }
        unknown_packet_field = {
            "cedts_version": [1, 5],
            "kind": "request",
            "message_id": "unknown-field",
            "reply_to": None,
            "operation": "describe",
            "data": {"arguments": {}},
            "unexpected": True,
        }
        for value in (
            nested_packet,
            json.dumps(oversized_collection).encode(),
            json.dumps(unknown_packet_field).encode(),
        ):
            with (
                pytest.raises(CEDTSError),
            ):
                receive_message(io.BytesIO(frame(value)))

        oversized_string = json.dumps(
            {
                "cedts_version": [1, 5],
                "kind": "request",
                "message_id": "string",
                "reply_to": None,
                "operation": "describe",
                "data": {"arguments": {"value": "x" * (1024 * 1024 + 1)}},
            }
        ).encode()
        with pytest.raises(CEDTSError):
            receive_message(io.BytesIO(frame(oversized_string)))

    def test_worker_request_validation_rejects_unknown_operations_and_methods(
        self,
    ) -> None:
        """Verify worker dispatch accepts only known operations and callback methods."""

        class FakeBackend:
            """Backend stand-in for dispatch validation."""

            @staticmethod
            def describe_secret() -> str:
                """Represent a method that must never be remotely exposed."""
                return "secret"

        backend = cast(BackendRuntime, FakeBackend())
        with pytest.raises(CEDTSError):
            worker._run_request(
                backend,
                {"operation": "unknown", "arguments": {}},
                {},
                1,
                io.BytesIO(),
            )
        with pytest.raises(CEDTSError):
            worker._run_request(
                backend,
                {
                    "operation": "call",
                    "arguments": {"method": "describe_secret"},
                },
                {},
                1,
                io.BytesIO(),
            )

    def test_worker_accepts_vram_report_callback(self) -> None:
        """Verify worker dispatch accepts the VRAM diagnostics callback."""

        class FakeBackend:
            """Backend stand-in for VRAM callback dispatch."""

            @staticmethod
            def vram_report() -> dict[str, WorkerValue]:
                """Return a minimal JSON-compatible VRAM report."""
                return {"process_scope": "worker"}

        backend = cast(BackendRuntime, FakeBackend())
        response, next_model_id = worker._run_request(
            backend,
            {
                "operation": "call",
                "arguments": {"method": "vram_report"},
            },
            {},
            1,
            io.BytesIO(),
        )

        assert response["ok"]
        assert (response["value"]) == ({"process_scope": "worker"})
        assert next_model_id == 1

    def test_protocol_accepts_registered_backend_callbacks(self) -> None:
        """Verify registered callbacks pass the parent packet validator."""
        calls: tuple[dict[str, WorkerValue], ...] = (
            {"method": "runtime_quantization_active"},
            {"method": "disable_runtime_quantization"},
            {"method": "vram_report"},
            {
                "method": "cesn_to_model",
                "text": "[c3:4] hello",
                "voice_bundle": "custom.cevoice",
            },
            {
                "method": "cesn_to_model",
                "text": "[c3:4] hello",
                "voice_bundle": None,
            },
        )
        for arguments in calls:
            packet = build_packet(
                "request",
                "call",
                {"arguments": arguments},
            )
            send_message(io.BytesIO(), packet)

    def test_worker_request_validation_normalizes_malformed_arguments(self) -> None:
        """Verify non-object and invalid operation arguments become protocol errors."""
        backend = cast(BackendRuntime, object())
        malformed_requests = (
            {"operation": "describe", "arguments": []},
            {"operation": "model_is_available_locally", "arguments": {}},
            {
                "operation": "unload_model",
                "arguments": {"release_cuda_cache": "yes"},
            },
        )
        for request in malformed_requests:
            with (
                pytest.raises(CEDTSError),
            ):
                worker._run_request(
                    backend,
                    cast(WorkerRequest, request),
                    {},
                    1,
                    io.BytesIO(),
                )

    def test_worker_protocol_rejects_kind_specific_schema_mismatches(self) -> None:
        """Verify each CEDTS packet kind accepts only its declared data shape."""
        invalid_packets = (
            build_packet(
                "hello",
                "handshake",
                cast(
                    dict[str, WorkerValue],
                    {
                        "versions": [[1, 5]],
                        "capabilities": remote.CORE_CAPABILITIES,
                        "unexpected": True,
                    },
                ),
            ),
            build_packet("ready", "ready", {}),
            build_packet(
                "response",
                "describe",
                {"ok": True, "unexpected": True},
            ),
            build_packet("event", "fatal", {"fatal": "yes"}),
            build_packet("cancel", "cancel", {"target_message_id": 1}),
            build_packet("shutdown", "shutdown", {}),
            build_packet("ping", "protocol"),
            build_packet(
                "error",
                "protocol",
                {"ok": True, "error": "bad", "error_type": "ValueError"},
            ),
        )
        for packet in invalid_packets:
            with (
                pytest.raises(CEDTSError),
            ):
                send_message(io.BytesIO(), packet)

    def test_worker_operation_schemas_require_handles_and_bound_backend_kwargs(
        self,
    ) -> None:
        """Verify model operations require handles while preserving bounded JSON kwargs."""
        valid_wire_packet = build_packet(
            "request",
            "load_model",
            cast(
                dict[str, WorkerValue],
                {
                    "arguments": {
                        "model_id": "mini",
                        "settings": {"voice": "celune", "enabled": True},
                    }
                },
            ),
        )
        send_message(io.BytesIO(), valid_wire_packet)
        with pytest.raises(CEDTSError):
            send_message(
                io.BytesIO(),
                build_packet(
                    "request",
                    "load_model",
                    cast(
                        dict[str, WorkerValue],
                        {"arguments": {"settings": {"voice": "celune"}}},
                    ),
                ),
            )

        class FakeModel:
            """Opaque model stand-in for operation schema validation."""

        class FakeBackend:
            """Backend stand-in that records validated keyword arguments."""

            model: Optional[BackendModel] = None

            loaded: tuple[str, dict[str, BackendArgumentValue]]
            generated: tuple[BackendModel, dict[str, BackendArgumentValue]]

            def load_model(
                self, model_id: str, **kwargs: BackendArgumentValue
            ) -> FakeModel:
                """Record model-loading arguments and return an opaque model."""
                self.loaded = (model_id, kwargs)
                return FakeModel()

            def generate_stream(
                self, model: BackendModel, **kwargs: BackendArgumentValue
            ):
                """Record generation arguments without emitting audio frames."""
                self.generated = (model, kwargs)
                yield from ()

        backend = FakeBackend()
        models: dict[int, BackendModel] = {}
        loaded, next_model_id = worker._run_request(
            cast(BackendRuntime, backend),
            cast(
                WorkerRequest,
                {
                    "operation": "load_model",
                    "arguments": {
                        "model_id": "mini",
                        "temperature": 0.7,
                        "settings": {"voice": "celune", "enabled": True},
                    },
                },
            ),
            models,
            1,
            io.BytesIO(),
        )
        assert loaded["ok"]
        assert (backend.loaded[0]) == "mini"
        loaded_settings = cast(
            dict[str, BackendArgumentValue], backend.loaded[1]["settings"]
        )
        assert (loaded_settings["voice"]) == "celune"

        generated, _ = worker._run_request(
            cast(BackendRuntime, backend),
            cast(
                WorkerRequest,
                {
                    "operation": "generate_stream",
                    "arguments": {
                        "model_id": cast(int, loaded["value"]),
                        "temperature": 0.4,
                        "decoding": {"top_k": 20},
                    },
                },
            ),
            models,
            next_model_id,
            io.BytesIO(),
        )
        assert generated["done"]
        generated_decoding = cast(
            dict[str, BackendArgumentValue], backend.generated[1]["decoding"]
        )
        assert (generated_decoding["top_k"]) == 20

        malformed_arguments = (
            {"operation": "load_model", "arguments": {"temperature": 0.7}},
            {
                "operation": "generate_stream",
                "arguments": {"model_id": True},
            },
            {
                "operation": "load_model",
                "arguments": {"model_id": "mini", "bad": object()},
            },
        )
        for request in malformed_arguments:
            with (
                pytest.raises(CEDTSError),
            ):
                worker._run_request(
                    cast(BackendRuntime, backend),
                    cast(WorkerRequest, request),
                    models,
                    next_model_id,
                    io.BytesIO(),
                )

    def test_worker_stream_cancellation_during_blocked_next_is_terminal(self) -> None:
        """Verify cancellation during a blocked generator next is terminal."""
        started = threading.Event()
        release = threading.Event()
        cancellation = threading.Event()
        responses: list[WorkerResponse] = []

        class FakeBackend:
            """Backend stand-in whose stream blocks before exhausting."""

            @staticmethod
            def generate_stream(model: BackendModel):
                """Block the generator until cancellation has been requested."""
                discard(model)
                started.set()
                release.wait(timeout=2)
                yield {"audio": [0.0], "sample_rate": 48000}

        def run_stream() -> None:
            response, _ = worker._run_request(
                cast(BackendRuntime, FakeBackend()),
                {
                    "operation": "generate_stream",
                    "arguments": {"model_id": 1},
                },
                {1: cast(BackendModel, object())},
                2,
                io.BytesIO(),
                cancellation_event=cancellation,
            )
            responses.append(response)

        thread = threading.Thread(target=run_stream)
        thread.start()
        assert started.wait(timeout=1)
        cancellation.set()
        release.set()
        thread.join(timeout=2)

        assert not thread.is_alive()
        assert responses == ([{"ok": False, "cancelled": True, "done": True}])

    def test_worker_stream_cancellation_after_final_chunk_is_terminal(self) -> None:
        """Verify cancellation requested after the final chunk cannot complete normally."""
        cancellation = threading.Event()

        class FakeBackend:
            """Backend stand-in that requests cancellation while exhausting."""

            @staticmethod
            def generate_stream(model: BackendModel):
                """Yield one chunk, then request cancellation before exhaustion."""
                discard(model)
                yield {"audio": [0.0], "sample_rate": 48000}
                cancellation.set()

        response, _ = worker._run_request(
            cast(BackendRuntime, FakeBackend()),
            {
                "operation": "generate_stream",
                "arguments": {"model_id": 1},
            },
            {1: cast(BackendModel, object())},
            2,
            io.BytesIO(),
            cancellation_event=cancellation,
        )

        assert response == ({"ok": False, "cancelled": True, "done": True})

    def test_worker_protocol_round_trips_audio_on_the_binary_channel(self) -> None:
        """Verify audio metadata stays in JSON while samples use binary framing."""
        audio = np.array([0.0, 0.25, -0.5], dtype=np.float32)
        message = build_packet(
            "response",
            "convert",
            {"ok": True, "value": AudioOutput(audio, 48000)},
        )
        control, payloads = encode_message(message)
        control_stream = io.BytesIO()
        binary_stream = io.BytesIO()
        send_message(control_stream, control)
        send_payloads(binary_stream, payloads)

        assert (cast(list, control["payloads"])[0]["media_type"]) == "audio/pcm_f32le"
        assert (audio.tobytes()) not in (control_stream.getvalue())
        control_stream.seek(0)
        binary_stream.seek(0)
        received_control = receive_message(control_stream)
        received_payloads = receive_payloads(
            binary_stream,
            cast(list, received_control["payloads"]),
        )
        decoded = decode_message(received_control, received_payloads)
        output = cast(AudioOutput, cast(dict, decoded["data"])["value"])
        np.testing.assert_array_equal(output.audio, audio)
        assert output.sample_rate == 48000

    def test_worker_protocol_preflights_payload_limits_before_materializing_arrays(
        self,
    ) -> None:
        """Verify aggregate and descriptor limits reject before byte conversion."""
        limits = CEDTSLimits(max_aggregate_payload_size=8, max_payload_descriptors=2)
        array = np.zeros(3, dtype=np.float32)
        with (
            mock.patch.object(
                np, "ascontiguousarray", wraps=np.ascontiguousarray
            ) as contiguous,
            pytest.raises(CEDTSError),
        ):
            encode_message({"value": array}, limits=limits)
        contiguous.assert_not_called()

        limits = CEDTSLimits(max_aggregate_payload_size=8, max_payload_descriptors=1)
        first = np.zeros(1, dtype=np.float32)
        second = np.zeros(2, dtype=np.float32)
        with (
            mock.patch.object(
                np, "ascontiguousarray", wraps=np.ascontiguousarray
            ) as contiguous,
            pytest.raises(CEDTSError),
        ):
            encode_message(
                {"values": cast(list[WorkerValue], [first, second])}, limits=limits
            )
        assert contiguous.call_count == 1

        limits = CEDTSLimits(max_aggregate_payload_size=8, max_payload_descriptors=2)
        audio = AudioOutput(np.zeros(3, dtype=np.float32), 48000)
        with (
            mock.patch.object(
                np, "ascontiguousarray", wraps=np.ascontiguousarray
            ) as contiguous,
            pytest.raises(CEDTSError),
        ):
            encode_message({"value": audio}, limits=limits)
        contiguous.assert_not_called()

        limits = CEDTSLimits(max_binary_frame_size=22)
        with (
            mock.patch.object(
                np, "ascontiguousarray", wraps=np.ascontiguousarray
            ) as contiguous,
            pytest.raises(CEDTSError),
        ):
            encode_message({"value": np.zeros(1, dtype=np.float32)}, limits=limits)
        contiguous.assert_not_called()

    def test_worker_protocol_rejects_duplicate_typed_tensor_references(self) -> None:
        """Verify one tensor payload cannot be copied more than once."""
        array = np.zeros(2, dtype=np.float32)
        control, payloads = encode_message({"value": array})
        typed_array = cast(dict, control["value"])
        control["value"] = {
            "__cedts_type__": "tuple",
            "items": [typed_array, typed_array],
        }
        with pytest.raises(CEDTSError):
            decode_message(
                control,
                {payload.descriptor["id"]: payload for payload in payloads},
            )

    def test_worker_protocol_rejects_duplicate_typed_audio_references(self) -> None:
        """Verify one audio payload cannot be normalized into multiple copies."""
        audio = np.zeros(2, dtype=np.float32)
        control, payloads = encode_message({"value": AudioOutput(audio, 48000)})
        typed_audio = cast(dict, control["value"])
        control["value"] = {
            "__cedts_type__": "tuple",
            "items": [typed_audio, typed_audio],
        }
        with pytest.raises(CEDTSError):
            decode_message(
                control,
                {payload.descriptor["id"]: payload for payload in payloads},
            )

    def test_worker_protocol_rejects_extra_fields_in_typed_payload_references(
        self,
    ) -> None:
        """Verify every typed wrapper accepts only its payload ID reference."""
        audio = np.zeros(2, dtype=np.float32)
        cases = (
            ("numpy_array", {"value": audio}, "payload"),
            ("audio_output", {"value": AudioOutput(audio, 48000)}, "audio"),
            (
                "voice_conversion_request",
                {"value": VoiceConversionRequest(audio, 24000)},
                "source_audio",
            ),
            (
                "backend_generation",
                {"value": (audio, 48000, None)},
                "audio",
            ),
        )
        for _wrapper_name, message, reference_field in cases:
            control, payloads = encode_message(cast(dict[str, WorkerValue], message))
            wrapper = cast(dict, control["value"])
            reference = cast(dict, wrapper[reference_field])
            reference["unexpected"] = "rejected"
            with pytest.raises(CEDTSError):
                decode_message(
                    control,
                    {payload.descriptor["id"]: payload for payload in payloads},
                )

    def test_worker_protocol_rejects_duplicate_typed_mixed_wrapper_references(
        self,
    ) -> None:
        """Verify mixed typed wrappers cannot share one audio payload."""
        audio = np.zeros(2, dtype=np.float32)
        control, payloads = encode_message({"value": AudioOutput(audio, 48000)})
        typed_audio = cast(dict, control["value"])
        control["value"] = {
            "__cedts_type__": "tuple",
            "items": [
                typed_audio,
                {
                    "__cedts_type__": "voice_conversion_request",
                    "source_audio": typed_audio["audio"],
                    "sample_rate": 48000,
                    "target_voice": None,
                    "target_character": None,
                    "target_references": [],
                    "label": "audio input",
                    "f0_condition": None,
                },
            ],
        }
        with pytest.raises(CEDTSError):
            decode_message(
                control,
                {payload.descriptor["id"]: payload for payload in payloads},
            )

    def test_worker_protocol_enforces_decoded_payload_allocation_limit(self) -> None:
        """Verify decoded tensor and normalized audio bytes use one aggregate bound."""
        arrays = [np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32)]
        control, payloads = encode_message({"value": cast(list[WorkerValue], arrays)})
        payload_map = {payload.descriptor["id"]: payload for payload in payloads}
        decode_message(
            control,
            payload_map,
            limits=CEDTSLimits(max_aggregate_payload_size=8),
        )
        with pytest.raises(CEDTSError):
            decode_message(
                control,
                payload_map,
                limits=CEDTSLimits(max_aggregate_payload_size=7),
            )

        audio_control, audio_payloads = encode_message(
            {
                "value": AudioOutput(
                    cast(np.ndarray, np.zeros(2, dtype=np.int16)),
                    48000,
                )
            }
        )
        with pytest.raises(CEDTSError):
            decode_message(
                audio_control,
                {payload.descriptor["id"]: payload for payload in audio_payloads},
                limits=CEDTSLimits(max_aggregate_payload_size=4),
            )

    def test_worker_protocol_round_trips_voice_conversion_request_payload(self) -> None:
        """Verify conversion requests reconstruct audio without Python object JSON."""
        request = VoiceConversionRequest(
            source_audio=np.array([0.1, -0.2], dtype=np.float32),
            sample_rate=24000,
            target_voice="celune",
        )
        control, payloads = encode_message(
            build_packet(
                "request",
                "convert",
                cast(
                    dict[str, WorkerValue],
                    {"arguments": {"request": request}},
                ),
            )
        )
        control_stream = io.BytesIO()
        binary_stream = io.BytesIO()
        send_message(control_stream, control)
        send_payloads(binary_stream, payloads)
        control_stream.seek(0)
        binary_stream.seek(0)
        received_control = receive_message(control_stream)
        decoded = decode_message(
            received_control,
            receive_payloads(binary_stream, cast(list, received_control["payloads"])),
        )
        decoded_request = cast(
            VoiceConversionRequest,
            cast(dict, cast(dict, decoded["data"])["arguments"])["request"],
        )
        np.testing.assert_array_equal(
            decoded_request.source_audio, request.source_audio
        )
        assert decoded_request.sample_rate == request.sample_rate
        assert decoded_request.target_voice == request.target_voice

    def test_worker_protocol_rejects_binary_after_zero_payload_message(self) -> None:
        """Verify an undeclared binary frame cannot desynchronize later messages."""
        unexpected_frame = (10).to_bytes(4, "big") + (b"x" * 10)
        binary_stream = io.BytesIO(unexpected_frame + (0).to_bytes(4, "big"))

        with pytest.raises(CEDTSError):
            receive_payloads(binary_stream, [])

        assert not receive_payloads(binary_stream, [])

    def test_worker_protocol_round_trips_empty_and_multiple_payload_boundaries(
        self,
    ) -> None:
        """Verify empty and multi-payload messages keep their binary boundaries."""
        payloads = (
            WorkerPayload(
                {
                    "id": "first",
                    "media_type": "application/octet-stream",
                    "byte_length": 3,
                },
                b"one",
            ),
            WorkerPayload(
                {
                    "id": "second",
                    "media_type": "application/octet-stream",
                    "byte_length": 3,
                },
                b"two",
            ),
        )
        read_fd, write_fd = os.pipe()
        reader = os.fdopen(read_fd, "rb", buffering=0)
        writer = os.fdopen(write_fd, "wb", buffering=0)
        try:
            send_payloads(writer, ())
            send_payloads(writer, payloads)
            assert not receive_payloads(reader, [])
            received = receive_payloads(
                reader, [payload.descriptor for payload in payloads]
            )
        finally:
            reader.close()
            writer.close()

        assert (
            {payload_id: payload.data for payload_id, payload in received.items()}
        ) == ({"first": b"one", "second": b"two"})

    def test_worker_protocol_validates_audio_wrapper_metadata(self) -> None:
        """Verify audio wrappers agree with their binary payload descriptors."""
        audio = np.array([[0.1, -0.2], [0.3, -0.4]], dtype=np.float32)
        cases = (
            (
                AudioOutput(audio, 48000),
                "response",
                cast(
                    dict[str, WorkerValue],
                    {"value": AudioOutput(audio, 48000)},
                ),
            ),
            (
                VoiceConversionRequest(audio, 24000),
                "request",
                cast(
                    dict[str, WorkerValue],
                    {
                        "arguments": cast(
                            dict[str, WorkerValue],
                            {"request": VoiceConversionRequest(audio, 24000)},
                        )
                    },
                ),
            ),
        )
        for value, packet_kind, data in cases:
            control, payloads = encode_message(
                build_packet(packet_kind, "convert", data)
            )
            decoded = decode_message(
                control,
                {payload.descriptor["id"]: payload for payload in payloads},
            )
            decoded_data = cast(dict[str, WorkerValue], decoded["data"])
            if isinstance(value, AudioOutput):
                decoded_value = cast(AudioOutput, decoded_data["value"])
                assert decoded_value.sample_rate == 48000
                assert decoded_value.audio.shape == audio.shape
            else:
                decoded_arguments = cast(
                    dict[str, WorkerValue], decoded_data["arguments"]
                )
                decoded_value = cast(
                    VoiceConversionRequest,
                    decoded_arguments["request"],
                )
                assert decoded_value.sample_rate == 24000
                assert decoded_value.source_audio.shape == audio.shape

        generation_control, generation_payloads = encode_message(
            build_packet(
                "response",
                "generate_stream",
                {"value": (audio, 48000, None)},
            )
        )
        encoded_generation = cast(
            dict[str, WorkerValue],
            cast(dict[str, WorkerValue], generation_control["data"])["value"],
        )
        assert (encoded_generation["channels"]) == 2
        assert (encoded_generation["shape"]) == ([2, 2])
        decoded_generation_value = cast(
            tuple[np.ndarray, int, WorkerValue],
            cast(
                dict[str, WorkerValue],
                decode_message(
                    generation_control,
                    {
                        payload.descriptor["id"]: payload
                        for payload in generation_payloads
                    },
                )["data"],
            )["value"],
        )
        assert (decoded_generation_value[1]) == 48000
        assert decoded_generation_value[0].shape == audio.shape

        for field_name, invalid_value in (
            ("sample_rate", 44100),
            ("channels", 1),
            ("shape", [4]),
        ):
            invalid_control, invalid_payloads = encode_message(
                build_packet(
                    "response",
                    "generate_stream",
                    {"value": (audio, 48000, None)},
                )
            )
            invalid_value_wrapper = cast(
                dict[str, WorkerValue],
                cast(dict[str, WorkerValue], invalid_control["data"])["value"],
            )
            invalid_value_wrapper[field_name] = cast(WorkerValue, invalid_value)
            with pytest.raises(CEDTSError):
                decode_message(
                    invalid_control,
                    {payload.descriptor["id"]: payload for payload in invalid_payloads},
                )

        output_control, output_payloads = encode_message(
            build_packet(
                "response",
                "convert",
                {"value": AudioOutput(audio, 48000)},
            )
        )
        cast(dict, cast(dict, output_control["data"])["value"])["sample_rate"] = 44100
        with pytest.raises(CEDTSError):
            decode_message(
                output_control,
                {payload.descriptor["id"]: payload for payload in output_payloads},
            )

        request_control, request_payloads = encode_message(
            build_packet(
                "request",
                "convert",
                cast(
                    dict[str, WorkerValue],
                    {
                        "arguments": cast(
                            dict[str, WorkerValue],
                            {"request": VoiceConversionRequest(audio, 24000)},
                        )
                    },
                ),
            )
        )
        cast(
            dict,
            cast(dict, cast(dict, request_control["data"])["arguments"])["request"],
        )["sample_rate"] = 22050
        with pytest.raises(CEDTSError):
            decode_message(
                request_control,
                {payload.descriptor["id"]: payload for payload in request_payloads},
            )

    def test_worker_protocol_rejects_cross_media_typed_wrappers(self) -> None:
        """Verify typed wrappers accept only their declared media family."""
        audio = np.array([0.1, -0.2], dtype=np.float32)
        audio_cases = (
            (
                "response",
                {"value": AudioOutput(audio, 48000)},
            ),
            (
                "request",
                {
                    "arguments": {
                        "request": VoiceConversionRequest(audio, 24000),
                    }
                },
            ),
            (
                "response",
                {"value": (audio, 48000, None)},
            ),
        )
        for packet_kind, data in audio_cases:
            control, payloads = encode_message(
                build_packet(packet_kind, "convert", cast(dict, data))
            )
            payload = payloads[0]
            descriptor = dict(payload.descriptor)
            descriptor["media_type"] = "application/x-tensor"
            with pytest.raises(CEDTSError):
                decode_message(
                    control,
                    {
                        payload.descriptor["id"]: WorkerPayload(
                            cast(WorkerPayloadDescriptor, descriptor), payload.data
                        )
                    },
                )

        control, payloads = encode_message(
            build_packet("response", "convert", {"value": audio})
        )
        payload = payloads[0]
        descriptor = dict(payload.descriptor)
        descriptor.update(
            {
                "media_type": "audio/pcm_f32le",
                "sample_rate": 48000,
                "channels": 1,
            }
        )
        with pytest.raises(CEDTSError):
            decode_message(
                control,
                {
                    payload.descriptor["id"]: WorkerPayload(
                        cast(WorkerPayloadDescriptor, descriptor), payload.data
                    )
                },
            )

    def test_worker_protocol_normalizes_signed_pcm_audio_to_float32(self) -> None:
        """Verify signed PCM audio is normalized at the CEDTS decode boundary."""
        audio = np.array([-32768, 0, 32767], dtype=np.int16)
        control, payloads = encode_message(
            build_packet(
                "response",
                "convert",
                {"ok": True, "value": AudioOutput(cast(np.ndarray, audio), 48000)},
            )
        )
        control_stream = io.BytesIO()
        binary_stream = io.BytesIO()
        send_message(control_stream, control)
        send_payloads(binary_stream, payloads)
        control_stream.seek(0)
        binary_stream.seek(0)

        received_control = receive_message(control_stream)
        decoded = decode_message(
            received_control,
            receive_payloads(binary_stream, cast(list, received_control["payloads"])),
        )
        output = cast(AudioOutput, cast(dict, decoded["data"])["value"])

        assert output.audio.dtype == np.float32
        np.testing.assert_allclose(
            output.audio,
            np.array([-1.0, 0.0, 32767 / 32768], dtype=np.float32),
        )

    def test_worker_protocol_requires_matching_audio_media_type_and_dtype(
        self,
    ) -> None:
        """Verify each audio media type accepts only its matching dtype."""
        invalid_descriptors = (
            {
                "id": "float-audio",
                "media_type": "audio/pcm_f32le",
                "byte_length": 4,
                "dtype": "int16",
                "shape": [1],
                "sample_rate": 48000,
                "channels": 1,
            },
            {
                "id": "pcm-audio",
                "media_type": "audio/pcm_s16le",
                "byte_length": 4,
                "dtype": "float32",
                "shape": [1],
                "sample_rate": 48000,
                "channels": 1,
            },
        )
        for descriptor in invalid_descriptors:
            with (
                pytest.raises(CEDTSError),
            ):
                validate_payload_descriptors(cast(list, [descriptor]))

    def test_worker_protocol_rejects_invalid_float_audio_samples(self) -> None:
        """Verify decoded float audio is finite and within normalized bounds."""
        invalid_audio = (
            np.array([np.nan], dtype=np.float32),
            np.array([np.inf], dtype=np.float32),
            np.array([-np.inf], dtype=np.float32),
            np.array([1.000001], dtype=np.float32),
            np.array([-1.000001], dtype=np.float32),
        )
        for audio in invalid_audio:
            control, payloads = encode_message(
                build_packet(
                    "response",
                    "convert",
                    {
                        "ok": True,
                        "value": AudioOutput(np.zeros(1, dtype=np.float32), 48000),
                    },
                )
            )
            payload = payloads[0]
            invalid_payload = WorkerPayload(
                payload.descriptor,
                audio.tobytes(),
            )
            with pytest.raises(CEDTSError):
                decode_message(
                    control,
                    {invalid_payload.descriptor["id"]: invalid_payload},
                )

    def test_worker_protocol_normalizes_float_audio_before_transmission(self) -> None:
        """Verify worker-produced float audio cannot poison the response stream."""
        control, payloads = encode_message(
            {
                "value": AudioOutput(
                    np.array([np.nan, 2.0, -2.0], dtype=np.float32),
                    48000,
                )
            }
        )

        decoded = decode_message(
            control,
            {payload.descriptor["id"]: payload for payload in payloads},
        )
        audio = cast(AudioOutput, decoded["value"]).audio

        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) <= 0.95

    def test_worker_protocol_rejects_binary_length_mismatch(self) -> None:
        """Verify a binary frame cannot disagree with its declared payload length."""
        descriptor = {
            "id": "audio-1",
            "media_type": "audio/pcm_f32le",
            "byte_length": 8,
            "dtype": "float32",
            "shape": [2],
            "sample_rate": 48000,
            "channels": 1,
        }
        raw = bytearray()
        raw.extend((18).to_bytes(4, "big"))
        raw.extend((7).to_bytes(2, "big"))
        raw.extend((4).to_bytes(8, "big"))
        raw.extend(b"audio-1")
        raw.extend(b"\x00\x00\x00\x00")
        with pytest.raises(CEDTSError):
            receive_payloads(io.BytesIO(raw), [descriptor])

    def test_worker_protocol_rejects_unexpected_binary_payload_identity(self) -> None:
        """Verify binary frames must match one declared payload ID exactly once."""
        descriptor = {
            "id": "expected",
            "media_type": "application/octet-stream",
            "byte_length": 3,
        }
        payload_id = b"unexpected"
        payload = b"abc"
        binary_frame = (
            (10 + len(payload_id) + len(payload)).to_bytes(4, "big")
            + len(payload_id).to_bytes(2, "big")
            + len(payload).to_bytes(8, "big")
            + payload_id
            + payload
        )

        with pytest.raises(CEDTSError):
            receive_payloads(io.BytesIO(binary_frame), [descriptor])

    def test_worker_protocol_rejects_invalid_binary_metadata_and_limits(self) -> None:
        """Verify invalid dtype, shape, audio metadata, and aggregate sizes fail early."""
        invalid_descriptors = (
            {
                "id": "tensor",
                "media_type": "application/x-tensor",
                "byte_length": 3,
                "dtype": "float32",
                "shape": [1],
            },
            {
                "id": "audio",
                "media_type": "audio/pcm_f32le",
                "byte_length": 4,
                "dtype": "float32",
                "shape": [1],
                "channels": 1,
            },
            {
                "id": "unknown",
                "media_type": "application/x-unknown",
                "byte_length": 0,
            },
        )
        for descriptor in invalid_descriptors:
            with (
                pytest.raises(CEDTSError),
            ):
                validate_payload_descriptors(cast(list, [descriptor]))

        descriptors = [
            {
                "id": f"payload-{index}",
                "media_type": "application/octet-stream",
                "byte_length": 7 * 1024 * 1024,
            }
            for index in range(10)
        ]
        with pytest.raises(CEDTSError):
            validate_payload_descriptors(descriptors)

    def test_worker_protocol_rejects_payload_data_length_before_transmission(
        self,
    ) -> None:
        """Verify send-side descriptors cannot claim bytes that are not present."""
        payload = WorkerPayload(
            {
                "id": "payload-1",
                "media_type": "application/octet-stream",
                "byte_length": 4,
            },
            b"short",
        )
        with pytest.raises(CEDTSError):
            send_payloads(io.BytesIO(), [payload])

    def test_worker_stream_uses_protocol_stdout_during_backend_redirects(self) -> None:
        """Verify backend stdout redirection cannot discard streamed protocol frames."""

        class FakeBackend:
            """Backend whose stream represents one generated audio frame."""

            @staticmethod
            def generate_stream(model: object, **kwargs: object):
                """Yield one protocol-compatible fake audio frame."""
                discard(model)
                discard(kwargs)
                yield {"audio": [0.0], "sample_rate": 48000}

        protocol_stream = io.BytesIO()
        with (
            mock.patch("sys.stdout", io.StringIO()),
            mock.patch.object(worker, "_WORKER_STDERR", io.StringIO()),
        ):
            response, _ = worker._run_request(
                cast(BackendRuntime, FakeBackend()),
                {"operation": "generate_stream", "arguments": {"model_id": 1}},
                {1: object()},
                2,
                protocol_stream,
            )
            send_message(
                protocol_stream,
                build_packet(
                    "response",
                    "generate_stream",
                    cast(dict[str, WorkerValue], response),
                ),
            )

        assert response["done"]
        protocol_stream.seek(0)
        frame = receive_message(protocol_stream)
        assert cast(dict, frame["data"])["stream"]
        assert (cast(dict, frame["data"])["value"]) == (
            {"audio": [0.0], "sample_rate": 48000}
        )
        assert cast(dict, receive_message(protocol_stream)["data"])["done"]

    def test_worker_stream_stops_before_backend_next_chunk_when_cancelled(self) -> None:
        """Verify a request-scoped cancellation event terminates a worker stream."""

        class FakeBackend:
            """Backend stand-in for cancellation-aware streaming."""

            @staticmethod
            def generate_stream(model: object, **kwargs: object):
                """Yield a chunk only when the request was not already cancelled."""
                discard(model)
                discard(kwargs)
                yield {"audio": [0.0], "sample_rate": 48000}

        cancellation = threading.Event()
        cancellation.set()
        response, _ = worker._run_request(
            cast(BackendRuntime, FakeBackend()),
            {"operation": "generate_stream", "arguments": {"model_id": 1}},
            {1: object()},
            2,
            io.BytesIO(),
            cancellation_event=cancellation,
        )

        assert response["cancelled"]
        assert response["done"]

    def test_remote_cancellation_targets_active_request_without_protocol_lock(
        self,
    ) -> None:
        """Verify cancellation delivery bypasses the lock held by stream consumption."""
        proxy = object.__new__(remote.RemoteBackendProxy)
        proxy._process = cast(
            subprocess.Popen[bytes],
            SimpleNamespace(stdin=io.BytesIO(), poll=lambda: None),
        )
        proxy._active_request_lock = threading.Lock()
        proxy._active_request_id = "active-request"
        proxy._cancel_target = None
        proxy._cancel_packet_id = None
        proxy._cancel_ack_event = None
        proxy._cancel_ack_result = None
        proxy._cancel_sent = False
        proxy._protocol_lock = threading.Lock()
        proxy._send_packet = mock.Mock(return_value="cancel-packet")

        with proxy._protocol_lock:
            assert proxy.cancel_active_request(
                "active-request",
                wait_for_ack=False,
            )

        proxy._send_packet.assert_called_once_with(
            proxy._process.stdin,
            "cancel",
            "cancel",
            {"target_message_id": "active-request"},
            message_id=mock.ANY,
        )

    def test_remote_stale_cancellation_cannot_target_new_stream(self) -> None:
        """Verify an old request ID cannot cancel a newer active stream."""
        proxy = object.__new__(remote.RemoteBackendProxy)
        proxy._active_request_lock = threading.Lock()
        proxy._active_request_id = "new-request"
        proxy._cancel_target = None
        proxy._cancel_packet_id = None
        proxy._cancel_ack_event = None
        proxy._cancel_ack_result = None
        proxy._cancel_sent = False
        proxy._send_packet = mock.Mock()

        assert not proxy.cancel_active_request("old-request")
        proxy._send_packet.assert_not_called()
