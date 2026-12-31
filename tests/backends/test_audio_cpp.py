# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared audio.cpp runtime and verified TTS packages."""

import io
import json
import wave
import base64
import hashlib
import subprocess
from types import SimpleNamespace
from typing import Self, Optional, cast
from pathlib import Path
from unittest import mock
from dataclasses import replace
from collections.abc import Iterator

import numpy as np
import pytest

from celune.exceptions import ModelConsentRequired
from celune.registry.tts import (
    VOXCPM2_MODEL_ID,
    DOTS_TTS_MODEL_ID,
    POCKET_TTS_MODEL_ID,
    ZONOS3_TTS_MODEL_ID,
    FIREREDTTS3_MODEL_ID,
    SOULX_SINGER_MODEL_ID,
    QWEN3_TTS_0_6B_MODEL_ID,
    QWEN3_TTS_1_7B_MODEL_ID,
    QWEN3_VOICEDESIGN_MODEL_ID,
)
from celune.typing.common import JSON
from celune.typing.backends import BackendModel
from celune.typing.registry import ModelMetadata
from celune.backends.tts.base import CeluneBackend
from celune.registry.audio.cpp import (
    AUDIOCPP_GGUF_REVISION,
    AUDIOCPP_SOULX_GGUF_REPO,
    AUDIOCPP_SOULX_GGUF_REVISION,
    AUDIOCPP_ADDITIONAL_GGUF_REVISION,
    AudioCppModelPackage,
    AudioCppModelArtifact,
    audio_cpp_model_package,
    audio_cpp_model_artifact,
)

# noinspection PyProtectedMember
from celune.backends.tts.audio.cpp import (
    _AUDIOCPP_RELEASE,
    _AUDIOCPP_RELEASE_URL,
    AudioCppRuntime,
    runtime_assets,
    load_audio_cpp_tts_model,
    materialize_audio_cpp_gguf,
)


@pytest.mark.parametrize(
    ("backend_id", "model_id", "quantize", "language", "filename"),
    (
        (
            "mini",
            POCKET_TTS_MODEL_ID,
            True,
            "en",
            "PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf",
        ),
        (
            "mini",
            POCKET_TTS_MODEL_ID,
            False,
            "fr",
            "PocketTTS-GGUF/french/pocket-tts-french-bf16.gguf",
        ),
        (
            "qwen3",
            QWEN3_TTS_0_6B_MODEL_ID,
            True,
            None,
            "Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf",
        ),
        (
            "qwen3",
            QWEN3_TTS_1_7B_MODEL_ID,
            False,
            None,
            "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf",
        ),
        (
            "dotstts",
            DOTS_TTS_MODEL_ID,
            True,
            None,
            "DotTTS-MF-GGUF/dots-tts-mf-q8_0.gguf",
        ),
        (
            "voxcpm2",
            VOXCPM2_MODEL_ID,
            False,
            None,
            "VoxCPM2-GGUF/voxcpm2-bf16.gguf",
        ),
        (
            "qwen3",
            QWEN3_VOICEDESIGN_MODEL_ID,
            True,
            None,
            "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/"
            + "qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf",
        ),
        (
            "qwen3",
            QWEN3_VOICEDESIGN_MODEL_ID,
            False,
            None,
            "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/"
            + "qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf",
        ),
        (
            "fireredtts3",
            FIREREDTTS3_MODEL_ID,
            True,
            None,
            "FireRedTTS3-Base-GGUF/fireredtts3-base-q8_0.gguf",
        ),
        (
            "fireredtts3",
            FIREREDTTS3_MODEL_ID,
            False,
            None,
            "FireRedTTS3-Base-GGUF/fireredtts3-base-orig.gguf",
        ),
    ),
)
def test_audio_cpp_model_artifacts_are_pinned(
    backend_id: str,
    model_id: str,
    quantize: bool,
    language: Optional[str],
    filename: str,
) -> None:
    """Resolve only exact model and language packages with integrity metadata."""
    artifact = audio_cpp_model_artifact(
        backend_id,
        model_id,
        quantize=quantize,
        language=language,
    )

    assert artifact is not None
    assert artifact.filename == filename
    assert artifact.size > 0
    assert len(artifact.sha256) == 64
    assert artifact.model_id == model_id
    expected_revision = (
        AUDIOCPP_ADDITIONAL_GGUF_REVISION
        if backend_id == "fireredtts3" or model_id == QWEN3_VOICEDESIGN_MODEL_ID
        else AUDIOCPP_GGUF_REVISION
    )
    assert artifact.revision == expected_revision
    assert AUDIOCPP_GGUF_REVISION == "73ce4162f6cce370dd533c6782b772135c1b2a8e"


@pytest.mark.parametrize(
    ("quantize", "filename", "size", "sha256", "quantization"),
    (
        (
            True,
            "SoulX-Singer-GGUF/soulx-singer-q8_0.gguf",
            1_173_681_632,
            "c146c09427f88202db37a71869cdd498e6c0e92fa2cd08065bd5c2f735eb82fd",
            "Q8_0",
        ),
        (
            False,
            "SoulX-Singer-GGUF/soulx-singer-f16.gguf",
            1_536_394_464,
            "1b346c8b61b0bc2655dfb48ef8b52f58f4692d247c81230808f8addf057edc3b",
            "F16",
        ),
    ),
)
def test_audio_cpp_soulx_svs_artifacts_are_pinned(
    quantize: bool,
    filename: str,
    size: int,
    sha256: str,
    quantization: str,
) -> None:
    """Pin both supported offline SoulX-Singer SVS model formats."""
    artifact = audio_cpp_model_artifact(
        "soulxsinger",
        SOULX_SINGER_MODEL_ID,
        quantize=quantize,
    )

    assert artifact is not None
    assert artifact.filename == filename
    assert artifact.size == size
    assert artifact.sha256 == sha256
    assert artifact.quantization == quantization
    assert artifact.repo_id == AUDIOCPP_SOULX_GGUF_REPO
    assert artifact.revision == AUDIOCPP_SOULX_GGUF_REVISION
    assert artifact.family == "soulx_singer"
    assert artifact.task == "gen"
    assert artifact.mode == "offline"


@pytest.mark.parametrize(
    ("system", "expected_assets"),
    (
        (
            "win32",
            (
                (
                    "audio-v0.9.10-preview-bin-windows-x64-cuda13.3.zip",
                    "399ad229aee4892398a2350b27679760ee99c2300a8af399d4067f00fce35246",
                ),
            ),
        ),
        (
            "linux",
            (
                (
                    "audio-v0.9.10-preview-bin-ubuntu-x64-cuda13.0-colab.tar.gz",
                    "16c62af3be6266df81f77de6e57d9d696676a079831cf5a5a356f826d4d6dcc5",
                ),
            ),
        ),
    ),
)
def test_audio_cpp_runtime_assets_match_pinned_release(
    system: str,
    expected_assets: tuple[tuple[str, str], ...],
) -> None:
    """Select only the verified platform archives from the current release."""
    assert _AUDIOCPP_RELEASE == "v0.9.10-preview"
    assert _AUDIOCPP_RELEASE_URL == (
        "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.10-preview"
    )
    with (
        mock.patch("celune.backends.tts.audio.cpp.sys.platform", system),
        mock.patch(
            "celune.backends.tts.audio.cpp.platform.machine",
            return_value="x86_64",
        ),
    ):
        assert runtime_assets() == expected_assets


def test_audio_cpp_resolver_rejects_unverified_models_and_languages() -> None:
    """Leave unreviewed model variants and Pocket languages on native inference."""
    assert (
        audio_cpp_model_artifact(
            "qwen3",
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            quantize=True,
        )
        is None
    )
    assert (
        audio_cpp_model_artifact(
            "mini",
            POCKET_TTS_MODEL_ID,
            quantize=True,
            language="ja",
        )
        is None
    )
    assert (
        audio_cpp_model_artifact(
            "qwen3",
            QWEN3_VOICEDESIGN_MODEL_ID,
            quantize=True,
        )
        is not None
    )


def test_audio_cpp_zonos_package_pins_all_three_files() -> None:
    """Pin the ZONOS3 backbone, decoder, and speaker encoder together."""
    package = audio_cpp_model_package(
        "zonos3",
        ZONOS3_TTS_MODEL_ID,
        quantize=True,
    )

    assert isinstance(package, AudioCppModelPackage)
    assert [artifact.filename for artifact in package.artifacts] == [
        "gguf/backbone-ptq.gguf",
        "gguf/zac-keep2.gguf",
        "gguf/spk-encoder.gguf",
    ]
    assert all(
        artifact.repo_id == ZONOS3_TTS_MODEL_ID for artifact in package.artifacts
    )
    assert all(
        artifact.revision == "2921b8821772b0bd10a04456863d21abf9d2f283"
        for artifact in package.artifacts
    )
    assert package.primary.task == "clon"
    assert package.primary.mode == "streaming"


def test_audio_cpp_run_offline_task_uses_generic_route_and_decodes_wav(
    tmp_path: Path,
) -> None:
    """Decode complete WAV output from the generic offline task endpoint."""
    pcm = np.full(4_800, 16_384, dtype="<i2").tobytes()
    wav_payload = io.BytesIO()
    wav_file = wave.Wave_write(wav_payload)
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(24_000)
    wav_file.writeframes(pcm)
    wav_file.close()
    runtime = AudioCppRuntime(
        process=None,
        base_url="http://127.0.0.1:8080",
        log_path=tmp_path / "audio-cpp.log",
        model_path=tmp_path / "soulx.gguf",
        precision="Q8_0",
        server_model_id="soulx-model",
    )
    request_body: JSON = {
        "voice_ref": "reference.wav",
        "options": {"control": "score"},
    }
    response = {
        "audio": base64.b64encode(wav_payload.getvalue()).decode("ascii"),
        "sample_rate": 24_000,
        "channels": 1,
    }

    with mock.patch(
        "celune.backends.tts.audio.cpp.server_json",
        return_value=response,
    ) as server_request:
        audio, sample_rate = runtime.run_offline_task(
            request_body,
            maximum_audio_seconds=1.0,
        )

    assert sample_rate == 24_000
    assert audio.dtype == np.float32
    assert audio.shape == (4_800,)
    assert np.allclose(audio, 0.5)
    server_request.assert_called_once_with(
        runtime.base_url,
        "/v1/tasks/run",
        timeout=300.0,
        method="POST",
        payload={"model": "soulx-model", "request": request_body},
    )


def test_audio_cpp_fallback_preserves_policy_and_cancellation_errors() -> None:
    """Do not hide consent, permission, or cancellation behind native fallback."""
    metadata = ModelMetadata(
        model_id="example/model",
        display_name="Example",
        category="tts",
        revision="0123456789abcdef",
        license_id="apache-2.0",
        license_url="https://example.com/license",
        non_commercial=False,
        research_only=False,
        repository_url="https://example.com/model",
    )
    errors = (
        ModelConsentRequired(metadata),
        PermissionError("runtime access denied"),
        InterruptedError("runtime initialization cancelled"),
    )

    for error in errors:
        for requires_audio_cpp in (False, True):
            log_callback = mock.Mock()
            backend = cast(
                CeluneBackend[BackendModel],
                SimpleNamespace(
                    name="mini",
                    requires_audio_cpp=requires_audio_cpp,
                    effective_inference_mode="audio_cpp",
                    requested_inference_mode="gguf",
                    _audio_cpp_fallback_logged=False,
                    log=log_callback,
                ),
            )
            with pytest.raises(type(error)) as raised:
                CeluneBackend.fallback_audio_cpp_to_native(backend, error)

            assert raised.value is error
            assert backend.effective_inference_mode == "audio_cpp"
            log_callback.assert_not_called()


def test_required_audio_cpp_failure_keeps_the_startup_cause() -> None:
    """Include the required audio.cpp initialization failure in the startup error."""
    failure = RuntimeError("CUDA runtime binary is unavailable")
    backend = cast(
        CeluneBackend[BackendModel],
        SimpleNamespace(
            name="ming3",
            requires_audio_cpp=True,
            effective_inference_mode="audio_cpp",
            requested_inference_mode="native",
            _audio_cpp_fallback_logged=False,
            log=mock.Mock(),
        ),
    )

    with pytest.raises(
        RuntimeError, match="CUDA runtime binary is unavailable"
    ) as raised:
        CeluneBackend.fallback_audio_cpp_to_native(backend, failure)

    assert raised.value.__cause__ is failure
    assert "ming3" in str(raised.value)


def test_audio_cpp_loader_uses_artifact_filename_and_pinned_metadata(
    tmp_path: Path,
) -> None:
    """Download the exact GGUF file selected by the artifact resolver."""
    artifact = audio_cpp_model_artifact(
        "dotstts",
        DOTS_TTS_MODEL_ID,
        quantize=True,
    )
    assert artifact is not None
    server_path = tmp_path / "audiocpp_server.exe"
    cached_path = tmp_path / "blobs" / "verified-hash"
    model_path = tmp_path / "runtime" / artifact.filename
    runtime = cast(
        AudioCppRuntime,
        SimpleNamespace(server_model_id="celune-dotstts"),
    )
    with (
        mock.patch(
            "celune.backends.tts.audio.cpp.ensure_audio_cpp_server",
            return_value=server_path,
        ),
        mock.patch(
            "celune.backends.tts.audio.cpp.download_verified_gguf",
            return_value=cached_path,
        ) as download,
        mock.patch(
            "celune.backends.tts.audio.cpp.materialize_audio_cpp_gguf",
            return_value=model_path,
        ) as materialize,
        mock.patch(
            "celune.backends.tts.audio.cpp.start_audio_cpp_server",
            return_value=runtime,
        ) as start,
    ):
        loaded = load_audio_cpp_tts_model(
            artifact,
            backend_id="dotstts",
            sample_rate=48_000,
            torch_root=tmp_path,
            device=0,
            log=mock.Mock(),
            report_progress=mock.Mock(),
            default_request_options={"num_inference_steps": 4},
        )

    assert loaded is runtime
    download.assert_called_once_with(
        artifact.filename,
        size=artifact.size,
        sha256=artifact.sha256,
        report_progress=mock.ANY,
        repo_id=artifact.repo_id,
        revision=artifact.revision,
    )
    materialize.assert_called_once_with(cached_path, artifact, "dotstts")
    model_config = start.call_args.kwargs["model_config"]
    assert model_config["path"] == model_path.as_posix()
    assert model_config["family"] == "dots_tts"
    assert model_config["mode"] == "streaming"
    assert model_config["default_request_options"] == {"num_inference_steps": 4}


def test_audio_cpp_loader_materializes_all_zonos_package_files(
    tmp_path: Path,
) -> None:
    """Verify every ZONOS3 GGUF and load the backbone as the model path."""
    package = audio_cpp_model_package(
        "zonos3",
        ZONOS3_TTS_MODEL_ID,
        quantize=True,
    )
    assert package is not None
    server_path = tmp_path / "audiocpp_server.exe"
    runtime = cast(
        AudioCppRuntime,
        SimpleNamespace(server_model_id="celune-zonos3"),
    )

    def materialized_path(
        _cached_path: Path,
        artifact: AudioCppModelArtifact,
        _backend_id: str,
    ) -> Path:
        return tmp_path / "runtime" / artifact.filename

    with (
        mock.patch(
            "celune.backends.tts.audio.cpp.ensure_audio_cpp_server",
            return_value=server_path,
        ),
        mock.patch(
            "celune.backends.tts.audio.cpp.download_verified_gguf",
            return_value=tmp_path / "blobs" / "verified",
        ) as download,
        mock.patch(
            "celune.backends.tts.audio.cpp.materialize_audio_cpp_gguf",
            side_effect=materialized_path,
        ) as materialize,
        mock.patch(
            "celune.backends.tts.audio.cpp.start_audio_cpp_server",
            return_value=runtime,
        ) as start,
    ):
        loaded = load_audio_cpp_tts_model(
            package,
            backend_id="zonos3",
            sample_rate=44_100,
            torch_root=tmp_path,
            device=0,
            log=mock.Mock(),
            report_progress=mock.Mock(),
        )

    assert loaded is runtime
    assert download.call_count == 3
    assert materialize.call_count == 3
    model_config = start.call_args.kwargs["model_config"]
    assert model_config["path"].endswith("gguf/backbone-ptq.gguf")
    assert model_config["family"] == "zonos3"
    assert model_config["task"] == "clon"
    assert model_config["mode"] == "streaming"


def test_audio_cpp_materializes_hub_blob_with_gguf_extension(tmp_path: Path) -> None:
    """Keep the GGUF suffix after resolving Hugging Face's extensionless blob path."""
    artifact = audio_cpp_model_artifact(
        "mini",
        POCKET_TTS_MODEL_ID,
        quantize=True,
        language="en",
    )
    assert artifact is not None
    payload = b"verified GGUF test payload"
    blob_path = tmp_path / "blobs" / hashlib.sha256(payload).hexdigest()
    blob_path.parent.mkdir()
    blob_path.write_bytes(payload)
    test_artifact = replace(
        artifact,
        filename="PocketTTS-GGUF/english/test.gguf",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    cache_root = tmp_path / "appdata"

    with mock.patch(
        "celune.backends.tts.audio.cpp.app_data_dir",
        return_value=cache_root,
    ):
        path = materialize_audio_cpp_gguf(blob_path, test_artifact, "mini")

    assert path.name == "test.gguf"
    assert path.is_file()
    assert not path.is_symlink()
    assert path.read_bytes() == payload


class _SSEResponse:
    """Small iterable response for one audio.cpp SSE request."""

    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._lines)


def test_audio_cpp_stream_converts_sse_pcm_to_normalized_float32(
    tmp_path: Path,
) -> None:
    """Yield SSE PCM deltas as normalized float32 audio with the event rate."""
    pcm = np.tile(np.asarray([32767, -32768], dtype="<i2"), 1320).tobytes()
    event = {
        "type": "speech.audio.delta",
        "audio": base64.b64encode(pcm).decode("ascii"),
        "sample_rate": 24_000,
    }
    response = _SSEResponse(
        [
            f"data: {json.dumps(event)}\n".encode(),
            b"data: [DONE]\n",
        ]
    )
    runtime = AudioCppRuntime(
        process=cast(subprocess.Popen[bytes], SimpleNamespace(poll=lambda: None)),
        base_url="http://127.0.0.1:1234",
        log_path=tmp_path / "server.log",
        model_path=tmp_path / "model.gguf",
        precision="Q8_0",
    )
    with mock.patch(
        "celune.backends.tts.audio.cpp.urllib.request.urlopen",
        return_value=response,
    ):
        chunks = list(
            runtime.stream_speech(
                {"input": "A small streaming PCM check."},
            )
        )

    assert len(chunks) == 1
    audio, sample_rate, metadata = chunks[0]
    assert sample_rate == 24_000
    assert metadata is None
    assert audio.dtype == np.float32
    assert np.all(audio >= -1.0)
    assert np.all(audio <= 1.0)
    np.testing.assert_allclose(audio[:2], [32767 / 32768, -1.0])


class _WavResponse:
    """Small response for one offline audio.cpp WAV request."""

    def __init__(self, payload: bytes, status: int = 200) -> None:
        self._payload = payload
        self.status = status

    def read(self) -> bytes:
        """Return the complete test response payload."""
        return self._payload


def test_audio_cpp_offline_wav_decodes_to_normalized_float32(
    tmp_path: Path,
) -> None:
    """Decode an offline model's completed PCM WAV with its reported rate."""
    buffer = io.BytesIO()
    pcm = np.tile(np.asarray([16_384, -16_384], dtype="<i2"), 2400).tobytes()
    wav_file = wave.Wave_write(buffer)
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(24_000)
    wav_file.writeframes(pcm)
    wav_file.close()
    runtime = AudioCppRuntime(
        process=None,
        base_url="http://127.0.0.1:1234",
        log_path=tmp_path / "server.log",
        model_path=tmp_path / "model.gguf",
        precision="F16",
    )
    response = _WavResponse(buffer.getvalue())
    connection = mock.Mock()
    connection.getresponse.return_value = response
    with mock.patch(
        "celune.backends.tts.audio.cpp.http.client.HTTPConnection",
        return_value=connection,
    ) as http_connection:
        audio, sample_rate = runtime.generate_speech({"input": "Offline audio."})

    http_connection.assert_called_once_with("127.0.0.1", 1234, timeout=300.0)
    connection.request.assert_called_once_with(
        "POST",
        "/v1/audio/speech",
        body=b'{"input": "Offline audio."}',
        headers={"Content-Type": "application/json"},
    )
    connection.close.assert_called_once_with()
    assert sample_rate == 24_000
    assert audio.dtype == np.float32
    assert audio.size == 4_800
    np.testing.assert_allclose(audio[:2], [0.5, -0.5])


def test_audio_cpp_offline_wav_reports_http_errors(tmp_path: Path) -> None:
    """Report an offline model's HTTP rejection with its response details."""
    runtime = AudioCppRuntime(
        process=None,
        base_url="http://127.0.0.1:1234",
        log_path=tmp_path / "server.log",
        model_path=tmp_path / "model.gguf",
        precision="F16",
    )
    connection = mock.Mock()
    connection.getresponse.return_value = _WavResponse(b"bad request", status=500)
    with (
        mock.patch(
            "celune.backends.tts.audio.cpp.http.client.HTTPConnection",
            return_value=connection,
        ),
        pytest.raises(
            RuntimeError, match="audio.cpp rejected the request \\(500\\): bad request"
        ),
    ):
        runtime.generate_speech({"input": "Offline audio."})

    connection.close.assert_called_once_with()


def test_audio_cpp_offline_wav_rejects_remote_server(tmp_path: Path) -> None:
    """Reject non-loopback servers before sending an offline task request."""
    runtime = AudioCppRuntime(
        process=None,
        base_url="http://example.com:1234",
        log_path=tmp_path / "server.log",
        model_path=tmp_path / "model.gguf",
        precision="F16",
    )
    with pytest.raises(RuntimeError, match="loopback"):
        runtime.generate_speech({"input": "Offline audio."})
