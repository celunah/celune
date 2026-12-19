# SPDX-License-Identifier: Apache-2.0
"""Isolated Qwen3 VoiceDesign generation for Audition."""

from __future__ import annotations

import math
import secrets
import threading
from contextlib import closing
from datetime import UTC, datetime
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Protocol, Optional, cast

import numpy as np

from .types import (
    VoiceDesignBatch,
    VoiceDesignLabel,
    VoiceDesignProgress,
    VoiceDesignRequest,
    VoiceDesignSettings,
    VoiceDesignTake,
)
from ..typing.aliases import LogCallback
from ..typing.common import JSONSerializable

if TYPE_CHECKING:
    from ..cedts.remote import RemoteModelHandle
    from ..cedts.vpipe import VBackendPipe
    from ..typing.backends import BackendArgumentValue, BackendGeneration
    from ..typing.worker import WorkerValue

__all__ = ["VoiceDesignGenerator"]

_LABELS: tuple[VoiceDesignLabel, VoiceDesignLabel, VoiceDesignLabel] = (
    "A",
    "B",
    "C",
)
_LANGUAGE_NAMES = {
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
}
_MINIMUM_FREE_VRAM_BYTES = 8 * 1024**3
_MAX_SEED = 0xFFFFFFFF
_MAX_BASE_SEED = _MAX_SEED - (len(_LABELS) - 1)


class _VoiceDesignWorker(Protocol):
    """The CEDTS operations Audition needs from one isolated Qwen3 worker."""

    worker_running: bool

    def request(
        self,
        operation: str,
        *,
        response_timeout: Optional[float] = None,
        **arguments: WorkerValue,
    ) -> WorkerValue:
        """Send one typed request to the CEDTS worker."""

    def preload_models(self) -> None:
        """Download the pinned model when it is not already cached."""

    def load_model(self, model_id: str) -> RemoteModelHandle:
        """Load the pinned VoiceDesign model and return its worker handle."""

    def generate_stream(
        self,
        model: RemoteModelHandle,
        **kwargs: BackendArgumentValue,
    ) -> Iterator[BackendGeneration]:
        """Yield one voice-design sample as audio chunks."""

    def cancel_active_request(
        self,
        request_id: Optional[str] = None,
        *,
        wait_for_ack: bool = True,
    ) -> bool:
        """Request cancellation of the active streamed generation."""

    def unload_model(self, release_cuda_cache: bool = True) -> None:
        """Unload model weights from the worker process."""

    def close(self) -> None:
        """Gracefully shut down the worker process."""

    def abort(self) -> None:
        """Terminate a worker that cannot finish an active operation."""


class _WorkerLease:
    """Close or abort one isolated worker without masking generation errors."""

    def __init__(
        self,
        worker: _VoiceDesignWorker,
        log: LogCallback,
        backend_pipe: Optional[VBackendPipe] = None,
    ) -> None:
        """Store the worker, optional pipe, and cleanup diagnostics callback."""
        self.worker = worker
        self._log = log
        self._backend_pipe = backend_pipe
        self._middle_slot_registered = False

    def register_middle_slot(self) -> None:
        """Reserve the middle slot without routing voice-design work as speech."""
        if self._backend_pipe is None:
            return

        from ..backends.tts.base import CeluneBackend

        if not isinstance(self.worker, CeluneBackend):
            return
        if self._backend_pipe.middle is not None:
            raise RuntimeError("Error: the V-pipe middle slot is already occupied")
        self._backend_pipe.assign(
            "middle",
            "tts",
            cast(CeluneBackend, self.worker),
        )
        self._middle_slot_registered = True

    def close(self) -> None:
        """Close the worker, escalating and logging if shutdown fails."""
        try:
            if self.worker.worker_running:
                self.worker.close()
            else:
                self.worker.abort()
        except Exception as error:
            self._log(f"Audition worker cleanup failed: {error}", "warning")
            try:
                self.worker.abort()
            except Exception as abort_error:
                self._log(f"Audition worker abort failed: {abort_error}", "warning")
        finally:
            self._release_middle_slot()

    def _release_middle_slot(self) -> None:
        """Clear the middle slot only while it still belongs to this worker."""
        backend_pipe = self._backend_pipe
        if not self._middle_slot_registered or backend_pipe is None:
            return
        middle_slot = backend_pipe.middle
        if middle_slot is not None and middle_slot.backend is self.worker:
            backend_pipe.clear("middle")
        self._middle_slot_registered = False


class VoiceDesignGenerator:
    """Generate isolated, reproducible A/B/C takes without changing active TTS."""

    def __init__(
        self,
        config: Mapping[str, JSONSerializable],
        log: LogCallback,
        *,
        startup_progress_callback: Optional[Callable[[str], None]] = None,
        worker_factory: Optional[Callable[[], _VoiceDesignWorker]] = None,
        backend_pipe: Optional[VBackendPipe] = None,
    ) -> None:
        """Prepare the generator without starting a worker or loading a model.

        Args:
            config: Celune's current configuration, used for the VRAM preset.
            log: Callback for worker diagnostics and cleanup failures.
            startup_progress_callback: Receives CEDTS environment setup progress.
            worker_factory: Optional test factory for a CEDTS-compatible worker.
            backend_pipe: Active V-pipe for the ephemeral worker's lifetime.
        """
        self._config = config
        self._log = log
        self._startup_progress_callback = startup_progress_callback
        self._worker_factory = worker_factory
        self._backend_pipe = backend_pipe
        self._generation_condition = threading.Condition()
        self._generation_active = False
        self._worker_lock = threading.Lock()
        self._cancelled = threading.Event()
        self._worker: Optional[_VoiceDesignWorker] = None

    def cancel(self) -> None:
        """Cancel the active sample, or abort non-streaming worker operations."""
        with self._generation_condition:
            self._cancelled.set()
        with self._worker_lock:
            worker = self._worker
        if worker is None:
            return

        try:
            if worker.cancel_active_request(wait_for_ack=False):
                return
        except Exception as error:
            self._log(f"Audition cancellation request failed: {error}", "warning")
        try:
            worker.abort()
        except Exception as error:
            self._log(f"Audition worker abort failed: {error}", "warning")

    def generate(
        self,
        request: VoiceDesignRequest,
        *,
        progress_callback: Optional[Callable[[VoiceDesignProgress], None]] = None,
    ) -> VoiceDesignBatch:
        """Generate three same-settings takes with sequential, recorded seeds.

        Args:
            request: Voice brief, shared script, language, and generation settings.
            progress_callback: Receives audio-chunk progress for the current take.

        Returns:
            VoiceDesignBatch: Three in-memory waveforms and their reproducibility metadata.

        Raises:
            InterruptedError: Generation was cancelled before all takes completed.
            RuntimeError: The VRAM preset, free memory, or worker cannot support design.
            TypeError: Request or settings values have invalid runtime types.
            ValueError: Request fields or generation settings are invalid.
        """
        with self._generation_condition:
            if self._generation_active:
                raise RuntimeError("Audition generation is already active")
            self._cancelled.clear()
            self._generation_active = True
        try:
            normalized_request = _validate_request(request)
            _require_vram_tier(self._config)
            self._raise_if_cancelled()

            from ..registry.tts import QWEN3_VOICEDESIGN_MODEL_ID
            from ..registry.consent import require_model_consent

            metadata = require_model_consent(QWEN3_VOICEDESIGN_MODEL_ID)
            worker_lease = _WorkerLease(
                self._create_worker(),
                self._log,
                self._backend_pipe,
            )
            with closing(worker_lease):
                worker_lease.register_middle_slot()
                worker = worker_lease.worker
                with self._worker_lock:
                    self._worker = worker
                model: Optional[RemoteModelHandle] = None
                try:
                    self._raise_if_cancelled()
                    _require_vram_headroom(worker)
                    self._raise_if_cancelled()
                    worker.preload_models()
                    self._raise_if_cancelled()
                    model = worker.load_model(QWEN3_VOICEDESIGN_MODEL_ID)
                    self._raise_if_cancelled()

                    base_seed = normalized_request.base_seed
                    if base_seed is None:
                        base_seed = secrets.randbelow(_MAX_BASE_SEED + 1)
                    seeds = tuple(base_seed + index for index in range(len(_LABELS)))
                    takes = tuple(
                        self._generate_take(
                            worker,
                            model,
                            normalized_request,
                            label,
                            index,
                            seed,
                            progress_callback,
                        )
                        for index, (label, seed) in enumerate(
                            zip(_LABELS, seeds), start=1
                        )
                    )
                    self._raise_if_cancelled()
                    return VoiceDesignBatch(
                        request=normalized_request,
                        model_id=metadata.model_id,
                        model_revision=metadata.revision,
                        license_id=metadata.license_id,
                        generated_at=datetime.now(UTC).isoformat(),
                        takes=cast(
                            tuple[
                                VoiceDesignTake,
                                VoiceDesignTake,
                                VoiceDesignTake,
                            ],
                            takes,
                        ),
                    )
                finally:
                    self._cleanup_worker(worker, model)
        finally:
            with self._generation_condition:
                self._generation_active = False

    def _create_worker(self) -> _VoiceDesignWorker:
        """Create the model-private qwen3 CEDTS worker."""
        if self._worker_factory is not None:
            return self._worker_factory()

        from ..cedts.remote import RemoteBackendProxy
        from ..registry.tts import QWEN3_VOICEDESIGN_MODEL_ID
        from ..backends.environment import backend_manifest

        return cast(
            _VoiceDesignWorker,
            RemoteBackendProxy(
                backend_manifest("qwen3"),
                log=self._log,
                startup_progress_callback=self._startup_progress_callback,
                inference_mode="native",
                clone_model_id=QWEN3_VOICEDESIGN_MODEL_ID,
                voice_design_only=True,
                quantize=False,
                quantize_kv_cache=False,
            ),
        )

    def _generate_take(
        self,
        worker: _VoiceDesignWorker,
        model: RemoteModelHandle,
        request: VoiceDesignRequest,
        label: VoiceDesignLabel,
        take_index: int,
        seed: int,
        progress_callback: Optional[Callable[[VoiceDesignProgress], None]],
    ) -> VoiceDesignTake:
        """Collect one seeded stream and report its progress to the caller."""
        self._raise_if_cancelled()
        settings = request.settings
        arguments: dict[str, JSONSerializable] = {
            "voice_design": True,
            "text": request.script,
            "instruct": request.brief,
            "language": request.language,
            "seed": seed,
            "max_new_tokens": settings.max_new_tokens,
            "min_new_tokens": 2,
            "temperature": settings.temperature,
            "top_k": settings.top_k,
            "top_p": settings.top_p,
            "do_sample": True,
            "repetition_penalty": settings.repetition_penalty,
            "chunk_size": settings.chunk_size,
            "non_streaming_mode": True,
        }
        chunks: list[np.ndarray] = []
        sample_rate: Optional[int] = None
        generated_samples = 0
        for audio, chunk_rate, _timing in worker.generate_stream(model, **arguments):
            self._raise_if_cancelled()
            if (
                not isinstance(chunk_rate, int)
                or isinstance(chunk_rate, bool)
                or chunk_rate < 1
            ):
                raise RuntimeError("Qwen3 VoiceDesign returned an invalid sample rate")
            if sample_rate is not None and sample_rate != chunk_rate:
                raise RuntimeError("Qwen3 VoiceDesign changed sample rate mid-stream")
            sample_rate = chunk_rate
            audio_array = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio_array.size == 0:
                continue
            if not np.isfinite(audio_array).all():
                raise RuntimeError("Qwen3 VoiceDesign returned non-finite audio")
            audio_array = np.ascontiguousarray(
                np.clip(audio_array, np.float32(-1.0), np.float32(1.0))
            )
            chunks.append(audio_array)
            generated_samples += audio_array.size
            if progress_callback is not None:
                progress_callback(
                    VoiceDesignProgress(
                        label=label,
                        take_index=take_index,
                        take_count=len(_LABELS),
                        generated_samples=generated_samples,
                        sample_rate=chunk_rate,
                    )
                )

        self._raise_if_cancelled()
        if not chunks or sample_rate is None:
            raise RuntimeError(f"Qwen3 VoiceDesign returned no audio for take {label}")
        return VoiceDesignTake(
            label=label,
            seed=seed,
            audio=np.concatenate(chunks).astype(np.float32, copy=False),
            sample_rate=sample_rate,
        )

    def _raise_if_cancelled(self) -> None:
        """Stop between takes or audio chunks after a cancellation request."""
        if self._cancelled.is_set():
            raise InterruptedError("Audition generation was cancelled")

    def _cleanup_worker(
        self,
        worker: _VoiceDesignWorker,
        model: Optional[RemoteModelHandle],
    ) -> None:
        """Unload model memory and release the cancellation handle."""
        try:
            if worker.worker_running and model is not None:
                worker.unload_model(release_cuda_cache=True)
        except Exception as error:
            self._log(f"Audition model cleanup failed: {error}", "warning")
        finally:
            with self._worker_lock:
                if self._worker is worker:
                    self._worker = None


def _validate_request(request: VoiceDesignRequest) -> VoiceDesignRequest:
    """Validate text, language, seed range, and bounded generation settings."""
    if not isinstance(request, VoiceDesignRequest):
        raise TypeError("request must be VoiceDesignRequest")
    if not isinstance(request.brief, str):
        raise TypeError("voice-design brief must be a string")
    if not isinstance(request.script, str):
        raise TypeError("voice-design script must be a string")
    if not isinstance(request.language, str):
        raise TypeError("voice-design language must be a string")
    brief = request.brief.strip()
    script = request.script.strip()
    if not brief or len(brief) > 2000:
        raise ValueError("voice-design brief must contain 1 to 2000 characters")
    if not script or len(script) > 5000:
        raise ValueError("voice-design script must contain 1 to 5000 characters")
    language_key = request.language.strip().casefold()
    language = _LANGUAGE_NAMES.get(language_key)
    if language is None:
        raise ValueError(f"unsupported Qwen3 VoiceDesign language: {request.language}")

    base_seed = request.base_seed
    if base_seed is not None and (
        not isinstance(base_seed, int)
        or isinstance(base_seed, bool)
        or not 0 <= base_seed <= _MAX_BASE_SEED
    ):
        raise ValueError(
            f"voice-design base seed must be between 0 and {_MAX_BASE_SEED}"
        )

    settings = request.settings
    if not isinstance(settings, VoiceDesignSettings):
        raise TypeError("voice-design settings must be VoiceDesignSettings")
    if (
        not isinstance(settings.max_new_tokens, int)
        or isinstance(settings.max_new_tokens, bool)
        or not 2 <= settings.max_new_tokens <= 4096
    ):
        raise ValueError("max_new_tokens must be between 2 and 4096")
    if (
        not isinstance(settings.top_k, int)
        or isinstance(settings.top_k, bool)
        or not 1 <= settings.top_k <= 100
    ):
        raise ValueError("top_k must be between 1 and 100")
    if (
        isinstance(settings.temperature, bool)
        or not isinstance(settings.temperature, (int, float))
        or not math.isfinite(settings.temperature)
        or not 0 < settings.temperature <= 2
    ):
        raise ValueError("temperature must be greater than 0 and at most 2")
    if (
        isinstance(settings.top_p, bool)
        or not isinstance(settings.top_p, (int, float))
        or not math.isfinite(settings.top_p)
        or not 0 < settings.top_p <= 1
    ):
        raise ValueError("top_p must be greater than 0 and at most 1")
    if (
        isinstance(settings.repetition_penalty, bool)
        or not isinstance(settings.repetition_penalty, (int, float))
        or not math.isfinite(settings.repetition_penalty)
        or settings.repetition_penalty <= 0
    ):
        raise ValueError("repetition_penalty must be greater than 0")
    if (
        not isinstance(settings.chunk_size, int)
        or isinstance(settings.chunk_size, bool)
        or not 1 <= settings.chunk_size <= 24
    ):
        raise ValueError("chunk_size must be between 1 and 24")

    return VoiceDesignRequest(
        brief=brief,
        script=script,
        language=language,
        base_seed=base_seed,
        settings=settings,
    )


def _require_vram_tier(config: Mapping[str, JSONSerializable]) -> None:
    """Honor Celune's low-tier runtime limit for the 1.7B design model."""
    from ..vram import resolve_vram_preset

    if resolve_vram_preset(config).tier == "low":
        raise RuntimeError("Qwen3 VoiceDesign requires the medium VRAM tier or higher")


def _require_vram_headroom(worker: _VoiceDesignWorker) -> None:
    """Refuse to load the model unless 8 GiB of dedicated VRAM is free."""
    memory = worker.request("call", method="cuda_memory_info")
    if not isinstance(memory, dict) or memory.get("available") is not True:
        raise RuntimeError("Qwen3 VoiceDesign requires an available CUDA device")
    free_bytes = memory.get("free_bytes")
    if (
        not isinstance(free_bytes, int)
        or isinstance(free_bytes, bool)
        or free_bytes < _MINIMUM_FREE_VRAM_BYTES
    ):
        raise RuntimeError(
            "Qwen3 VoiceDesign requires at least 8 GiB of free dedicated VRAM"
        )
