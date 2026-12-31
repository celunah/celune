# SPDX-License-Identifier: Apache-2.0
"""Tests for the isolated Qwen3 VoiceDesign adapter path."""

from types import SimpleNamespace
from typing import Optional, cast
from pathlib import Path
from unittest import mock
from collections.abc import Iterator

import numpy as np
import pytest

from tests.support import mock_qwen3_backend
from celune.typing.common import JSON
from celune.typing.aliases import AudioChunk
from celune.typing.backends import BackendGeneration, BackendArgumentValue
from celune.backends.tts.audio.cpp import AudioCppRuntime


class FakeVoiceDesignStream:
    """One closable upstream-style VoiceDesign audio stream."""

    def __init__(self) -> None:
        self.closed = False

    def __iter__(self) -> Iterator[BackendGeneration]:
        audio = cast(
            AudioChunk,
            np.asarray([-1.5, 0.25], dtype=np.float64),
        )
        timing: JSON = {"step": 1}
        yield audio, 24_000, timing

    def close(self) -> None:
        """Record that Celune closes its upstream generation stream."""
        self.closed = True


class FakeVoiceDesignModel:
    """Expose the exact model type and streaming method used by the adapter."""

    def __init__(self, *, model_type: str = "voice_design") -> None:
        self.model = SimpleNamespace(model=SimpleNamespace(tts_model_type=model_type))
        self.stream = FakeVoiceDesignStream()
        self.arguments: Optional[dict[str, BackendArgumentValue]] = None

    def generate_voice_design_streaming(
        self, **kwargs: BackendArgumentValue
    ) -> FakeVoiceDesignStream:
        """Capture upstream arguments and return one fake audio stream."""
        self.arguments = kwargs
        return self.stream


def test_qwen_design_worker_seeds_and_closes_the_upstream_stream() -> None:
    """Pass design prompts through and restore shared backend seed state."""
    with mock_qwen3_backend() as qwen3_cls:
        backend = qwen3_cls(
            log=lambda _message, _severity="info": None,
            clone_model_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            voice_design_only=True,
            quantize=False,
            quantize_kv_cache=False,
        )
        backend.current_seed = 19
        backend.random_seed = True
        model = FakeVoiceDesignModel()
        seed_states: list[tuple[int, bool]] = []

        def apply_seed() -> None:
            seed_states.append((backend.current_seed, backend.random_seed))

        with mock.patch.object(backend, "_apply_seed", side_effect=apply_seed):
            chunks = list(
                backend.generate_stream(
                    model,
                    voice_design=True,
                    text="The same test script.",
                    instruct="A calm, clear voice.",
                    language="English",
                    seed=234,
                    max_new_tokens=256,
                    non_streaming_mode=True,
                )
            )

    assert seed_states == [(234, False)]
    assert backend.current_seed == 19
    assert backend.random_seed
    assert model.arguments == {
        "text": "The same test script.",
        "instruct": "A calm, clear voice.",
        "language": "English",
        "max_new_tokens": 256,
        "non_streaming_mode": True,
    }
    assert len(chunks) == 1
    assert chunks[0][0].dtype == np.float32
    assert chunks[0][0].tolist() == [-1.0, 0.25]
    assert chunks[0][1] == 24_000
    assert model.stream.closed


def test_qwen_design_worker_streams_audio_cpp_without_reference_audio(
    tmp_path: Path,
) -> None:
    """Send the design instruction and seed through the audio.cpp SSE path."""
    with mock_qwen3_backend() as qwen3_cls:
        backend = qwen3_cls(
            log=lambda _message, _severity="info": None,
            clone_model_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            voice_design_only=True,
            quantize=False,
            quantize_kv_cache=False,
        )
        runtime = AudioCppRuntime(
            process=None,
            base_url="http://127.0.0.1:1234",
            log_path=tmp_path / "server.log",
            model_path=tmp_path / "model.gguf",
            precision="BF16",
            server_model_id="celune-qwen3-design",
        )
        audio = np.asarray([0.25, -0.25], dtype=np.float32)
        with mock.patch.object(
            AudioCppRuntime,
            "stream_speech",
            return_value=iter([(audio, 24_000, None)]),
        ) as stream_speech:
            chunks = list(
                backend.generate_stream(
                    runtime,
                    voice_design=True,
                    text="The design path is ready.",
                    instruct="A warm, measured narrator.",
                    language="English",
                    seed=234,
                    temperature=0.7,
                )
            )

    request = stream_speech.call_args.args[0]
    assert request == {
        "model": "celune-qwen3-design",
        "input": "The design path is ready.",
        "language": "English",
        "instruct": "A warm, measured narrator.",
        "response_format": "pcm",
        "stream_format": "sse",
        "options": {
            "temperature": 0.7,
            "seed": 234,
        },
    }
    assert len(chunks) == 1
    assert chunks[0][0] is audio


def test_qwen_design_worker_refuses_a_voice_cloning_backend() -> None:
    """Do not let the Audition flag leak into the active speech backend."""
    with mock_qwen3_backend() as qwen3_cls:
        with mock.patch.object(qwen3_cls, "_validate_refs"):
            backend = qwen3_cls(log=lambda _message, _severity="info": None)
        with pytest.raises(ValueError, match="dedicated Qwen3 worker"):
            list(
                backend.generate_stream(
                    FakeVoiceDesignModel(),
                    voice_design=True,
                    text="hello",
                    instruct="brief",
                    language="English",
                    seed=4,
                )
            )


def test_qwen_design_only_worker_rejects_clone_model_and_generation() -> None:
    """Keep the worker tied to its pinned design checkpoint and API."""
    with mock_qwen3_backend() as qwen3_cls:
        with pytest.raises(ValueError, match="registered VoiceDesign model"):
            qwen3_cls(
                log=lambda _message, _severity="info": None,
                clone_model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                voice_design_only=True,
            )

        backend = qwen3_cls(
            log=lambda _message, _severity="info": None,
            voice_design_only=True,
            quantize=False,
        )
        with pytest.raises(ValueError, match="only supports voice design"):
            list(backend.generate_stream(FakeVoiceDesignModel(), text="hello"))


def test_qwen_design_worker_rejects_the_wrong_checkpoint_type() -> None:
    """Surface a clear failure if a Base model is loaded in the design worker."""
    with mock_qwen3_backend() as qwen3_cls:
        backend = qwen3_cls(
            log=lambda _message, _severity="info": None,
            voice_design_only=True,
            quantize=False,
        )
        with pytest.raises(ValueError, match="does not support voice design"):
            list(
                backend.generate_stream(
                    FakeVoiceDesignModel(model_type="base"),
                    voice_design=True,
                    text="hello",
                    instruct="brief",
                    language="English",
                    seed=4,
                )
            )


def test_qwen_worker_reports_missing_cuda_without_loading_models() -> None:
    """Expose the worker's device availability before model download begins."""
    with mock_qwen3_backend() as qwen3_cls:
        backend = qwen3_cls(
            log=lambda _message, _severity="info": None,
            voice_design_only=True,
            quantize=False,
        )
        with mock.patch(
            "celune.backends.tts.qwen3.torch.cuda.is_available", return_value=False
        ):
            assert backend.cuda_memory_info() == {
                "available": False,
                "free_bytes": 0,
                "total_bytes": 0,
            }
