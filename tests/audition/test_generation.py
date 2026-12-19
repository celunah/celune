# SPDX-License-Identifier: Apache-2.0
"""Tests for isolated Audition voice-design orchestration."""

from unittest import mock
from typing import Optional, cast
from collections.abc import Iterator

import numpy as np
import pytest

from celune.audition.types import (
    VoiceDesignProgress,
    VoiceDesignRequest,
    VoiceDesignSettings,
)
from celune.typing.aliases import LogLevel
from tests.support import FakeBackend, mock_qwen3_backend
from celune.typing.worker import WorkerValue
from celune.registry import get_model_metadata
from celune.cedts.remote import RemoteModelHandle
from celune.cedts.vpipe import VBackendPipe
from celune.typing.common import JSONSerializable
from celune.backends.environment import BACKEND_MANIFESTS
from celune.audition.generation import (
    VoiceDesignGenerator,
    _VoiceDesignWorker,
    _WorkerLease,
)
from celune.typing.backends import BackendArgumentValue, BackendGeneration


def _discard_log(
    msg: str,
    severity: str = "info",
    *,
    loglevel: LogLevel = "info",
) -> None:
    """Accept and discard messages from the generation service."""
    del msg, severity, loglevel


class FakeVoiceDesignWorker:
    """Record worker lifecycle and return deterministic synthetic audio."""

    def __init__(self, *, free_bytes: int = 8 * 1024**3) -> None:
        self.worker_running = True
        self.free_bytes = free_bytes
        self.calls: list[dict[str, BackendArgumentValue]] = []
        self.preloaded = False
        self.loaded_model_ids: list[str] = []
        self.unload_count = 0
        self.close_count = 0
        self.abort_count = 0
        self.cancel_count = 0

    def request(
        self,
        operation: str,
        *,
        response_timeout: Optional[float] = None,
        **arguments: WorkerValue,
    ) -> WorkerValue:
        """Return synthetic CUDA memory information to the service."""
        assert operation == "call"
        assert response_timeout is None
        assert arguments == {"method": "cuda_memory_info"}
        memory: dict[str, JSONSerializable] = {
            "available": True,
            "free_bytes": self.free_bytes,
            "total_bytes": 12 * 1024**3,
        }
        return memory

    def preload_models(self) -> None:
        """Record that the generator requested model preloading."""
        self.preloaded = True

    def load_model(self, model_id: str) -> RemoteModelHandle:
        """Record the pinned model and return a fake worker handle."""
        self.loaded_model_ids.append(model_id)
        return RemoteModelHandle(1)

    def generate_stream(
        self,
        model: RemoteModelHandle,
        **kwargs: BackendArgumentValue,
    ) -> Iterator[BackendGeneration]:
        """Yield one deterministic synthetic audio chunk."""
        assert model.identifier == 1
        self.calls.append(dict(kwargs))
        seed = kwargs.get("seed")
        assert isinstance(seed, int)
        audio = np.asarray([seed / 1000, 1.5], dtype=np.float32)
        yield audio, 24_000, None

    def cancel_active_request(
        self,
        request_id: Optional[str] = None,
        *,
        wait_for_ack: bool = True,
    ) -> bool:
        """Record a non-blocking cancellation request."""
        assert request_id is None
        assert not wait_for_ack
        self.cancel_count += 1
        return True

    def unload_model(self, release_cuda_cache: bool = True) -> None:
        """Record model release after generation finishes."""
        assert release_cuda_cache
        self.unload_count += 1

    def close(self) -> None:
        """Record graceful worker shutdown."""
        self.close_count += 1
        self.worker_running = False

    def abort(self) -> None:
        """Record forced worker termination."""
        self.abort_count += 1
        self.worker_running = False


def test_generation_creates_three_seeded_takes_and_releases_worker() -> None:
    """Use identical synthesis settings and only vary the recorded seed."""
    worker = FakeVoiceDesignWorker()
    request = VoiceDesignRequest(
        brief="  A clear, calm voice.  ",
        script="  The same spoken sample.  ",
        language="en",
        base_seed=400,
        settings=VoiceDesignSettings(max_new_tokens=256),
    )
    progress: list[VoiceDesignProgress] = []
    generator = VoiceDesignGenerator(
        {"vram": "high"},
        _discard_log,
        worker_factory=lambda: worker,
    )

    with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
        result = generator.generate(request, progress_callback=progress.append)

    assert [take.label for take in result.takes] == ["A", "B", "C"]
    assert [take.seed for take in result.takes] == [400, 401, 402]
    assert all(take.audio.dtype == np.float32 for take in result.takes)
    assert all(take.audio.tolist()[1] == 1.0 for take in result.takes)
    assert all(take.sample_rate == 24_000 for take in result.takes)
    assert result.request.brief == "A clear, calm voice."
    assert result.request.script == "The same spoken sample."
    assert result.request.language == "English"
    assert result.model_id == "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    assert result.model_revision == "5ecdb67327fd37bb2e042aab12ff7391903235d3"
    assert result.license_id == "apache-2.0"
    assert worker.preloaded
    assert worker.loaded_model_ids == [result.model_id]
    assert worker.unload_count == 1
    assert worker.close_count == 1
    assert worker.abort_count == 0
    assert len(progress) == 3
    assert [call["seed"] for call in worker.calls] == [400, 401, 402]
    assert all(call["voice_design"] is True for call in worker.calls)
    assert all(call["text"] == "The same spoken sample." for call in worker.calls)
    assert all(call["instruct"] == "A clear, calm voice." for call in worker.calls)
    assert all(call["language"] == "English" for call in worker.calls)
    assert all(call["max_new_tokens"] == 256 for call in worker.calls)


class FakeVoiceDesignProxy(FakeBackend):
    """Backend-shaped stand-in for Audition's design-only remote proxy."""

    voice_design_only = True

    def __init__(self) -> None:
        """Initialize a current-version fake worker connection."""
        super().__init__()
        self.worker_running = True
        self.close_count = 0
        self.abort_count = 0

    def close(self) -> None:
        """Record graceful worker shutdown."""
        self.close_count += 1
        self.worker_running = False

    def abort(self) -> None:
        """Record forced worker shutdown."""
        self.abort_count += 1
        self.worker_running = False


def test_voice_design_worker_lease_reserves_unrouted_middle_slot() -> None:
    """Track the proxy for its lease without routing it through ordinary say."""
    pipe = VBackendPipe()
    worker = FakeVoiceDesignProxy()
    lease = _WorkerLease(cast(_VoiceDesignWorker, worker), _discard_log, pipe)

    lease.register_middle_slot()

    middle_slot = pipe.middle
    assert middle_slot is not None
    assert middle_slot.backend is worker
    assert middle_slot.operations == ()
    assert not pipe.speech_available
    assert not pipe.safe
    assert pipe.resolve("say") is None

    lease.close()

    assert worker.close_count == 1
    assert worker.abort_count == 0
    assert pipe.middle is None
    assert pipe.resolve("say") is None


def test_low_vram_tier_fails_before_worker_creation() -> None:
    """Do not override Celune's low-tier component limits for the 1.7B model."""
    factory = mock.Mock()
    generator = VoiceDesignGenerator(
        {"vram": "low"},
        _discard_log,
        worker_factory=factory,
    )

    with (
        mock.patch("celune.vram.torch.cuda.is_available", return_value=False),
        pytest.raises(RuntimeError, match="medium VRAM tier or higher"),
    ):
        generator.generate(VoiceDesignRequest("brief", "script", "English"))

    factory.assert_not_called()


def test_low_free_vram_fails_before_download_or_load() -> None:
    """Preserve the model cache and active runtime when headroom is insufficient."""
    worker = FakeVoiceDesignWorker(free_bytes=7 * 1024**3)
    generator = VoiceDesignGenerator(
        {"vram": "high"},
        _discard_log,
        worker_factory=lambda: worker,
    )

    with (
        mock.patch("celune.vram.torch.cuda.is_available", return_value=False),
        pytest.raises(RuntimeError, match="at least 8 GiB"),
    ):
        generator.generate(VoiceDesignRequest("brief", "script", "English"))

    assert not worker.preloaded
    assert not worker.loaded_model_ids
    assert worker.close_count == 1
    assert worker.unload_count == 0


def test_cancel_stops_the_current_take_and_closes_the_worker() -> None:
    """Honor Escape cancellation without returning a partial A/B/C batch."""
    worker = FakeVoiceDesignWorker()
    generator = VoiceDesignGenerator(
        {"vram": "high"},
        _discard_log,
        worker_factory=lambda: worker,
    )

    def cancel_after_first_chunk(_progress: VoiceDesignProgress) -> None:
        generator.cancel()

    with (
        mock.patch("celune.vram.torch.cuda.is_available", return_value=False),
        pytest.raises(InterruptedError, match="was cancelled"),
    ):
        generator.generate(
            VoiceDesignRequest("brief", "script", "English"),
            progress_callback=cancel_after_first_chunk,
        )

    assert worker.cancel_count == 1
    assert worker.unload_count == 1
    assert worker.close_count == 1
    assert len(worker.calls) == 1


def test_voice_design_model_is_pinned_and_registered_for_its_license() -> None:
    """Keep the dedicated model's repository, SHA, and Apache terms explicit."""
    metadata = get_model_metadata("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")

    assert metadata is not None
    assert metadata.revision == "5ecdb67327fd37bb2e042aab12ff7391903235d3"
    assert metadata.license_id == "apache-2.0"
    assert metadata.commercial_use_allowed
    assert metadata.roles == ("voice-design",)
    assert "faster-qwen3-tts>=0.3.2,<0.4.0" in BACKEND_MANIFESTS["qwen3"].requirements


def test_voice_design_rejects_an_unsupported_language_and_seed() -> None:
    """Validate API values before constructing a GPU worker."""
    factory = mock.Mock()
    generator = VoiceDesignGenerator(
        {"vram": "high"},
        _discard_log,
        worker_factory=factory,
    )
    with pytest.raises(ValueError, match="unsupported Qwen3 VoiceDesign language"):
        generator.generate(VoiceDesignRequest("brief", "script", "Arabic"))
    with pytest.raises(ValueError, match="base seed"):
        generator.generate(
            VoiceDesignRequest("brief", "script", "English", base_seed=0xFFFFFFFE)
        )
    factory.assert_not_called()


def test_qwen_backend_version_exposes_voice_design_streaming() -> None:
    """Verify the worker-only generation path is backed by the pinned adapter."""
    with mock_qwen3_backend() as qwen3_cls:
        backend = qwen3_cls(
            log=lambda _message, _severity="info": None,
            clone_model_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            voice_design_only=True,
            quantize=False,
            quantize_kv_cache=False,
        )

    assert backend.voice_design_only
    assert not backend.uses_voice_bundles
    assert backend.all_model_ids == ["Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"]
