# SPDX-License-Identifier: Apache-2.0
"""Unified backend abstractions for Celune."""

import gc
import os
import glob
import random
import hashlib
import secrets
import threading
import contextlib
import unittest.mock
from abc import ABC, abstractmethod
from typing import Union, Optional, cast
from pathlib import Path
from collections.abc import Mapping, Callable, Iterator, Generator

import numpy as np
import torch
import soundfile as sf
from huggingface_hub import snapshot_download

from ...i18n import string
from ...vram import backend_vram_report, is_cuda_out_of_memory, release_cuda_after_oom
from ...paths import temp_data_dir, huggingface_progress, huggingface_hub_cache_dir
from ...utils import discard
from ...cevoice import CEVoiceLoader, default_loader
from ...constants import N_A_NUMERIC
from ...exceptions import BackendError, ModelConsentRequired
from .quantization import quantization_mode, quantize_component
from ...registry.tts import ModelContract
from ...registry.tts import model_contract as resolve_model_contract
from ...typing.common import JSON
from ...typing.aliases import LogLevel, AudioChunk, RuntimeValue
from ...typing.backends import (
    BackendArgumentValue,
    BackendGeneration,
    BackendModel,
    QuantizationMode,
)

__all__ = [
    "BackendModel",
    "CeluneBackend",
    "_pop_backend_boolean",
    "_pop_backend_float",
    "_pop_backend_integer",
    "_pop_backend_string",
    "cached_hf_snapshot_path",
    "local_hf_offline_mode",
    "to_numpy_audio",
]


_HF_HUB_OFFLINE_LOCK = threading.Lock()
_MAX_REFERENCE_SECONDS = 10.0
_RUNTIME_PRIMITIVE_TYPES = (str, bytes, bytearray, int, float, bool, type(None))


def _pop_backend_string(
    arguments: dict[str, BackendArgumentValue],
    name: str,
    default: Optional[str] = None,
) -> Optional[str]:
    """Pop one optional string after validating its backend argument type."""
    value = arguments.pop(name, default)
    if value is not None and not isinstance(value, str):
        raise TypeError(f"Error: {name} must be a string")
    return value


def _pop_backend_integer(
    arguments: dict[str, BackendArgumentValue], name: str, default: int
) -> int:
    """Pop one integer while preserving the previous numeric-string conversion."""
    value = arguments.pop(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"Error: {name} must be an integer")
    try:
        return int(value)
    except (OverflowError, ValueError) as error:
        raise TypeError(f"Error: {name} must be an integer") from error


def _pop_backend_float(
    arguments: dict[str, BackendArgumentValue], name: str, default: float
) -> float:
    """Pop one numeric backend argument as a float."""
    value = arguments.pop(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"Error: {name} must be a number")
    try:
        return float(value)
    except (OverflowError, ValueError) as error:
        raise TypeError(f"Error: {name} must be a number") from error


def _pop_backend_boolean(
    arguments: dict[str, BackendArgumentValue], name: str, default: bool
) -> bool:
    """Pop one boolean backend argument without truthiness coercion."""
    value = arguments.pop(name, default)
    if not isinstance(value, bool):
        raise TypeError(f"Error: {name} must be a boolean")
    return value


def to_numpy_audio(chunk: Union[torch.Tensor, np.ndarray]) -> AudioChunk:
    """Convert one streamed tensor or array to normalized one-dimensional audio."""
    if isinstance(chunk, torch.Tensor):
        audio = (
            chunk.detach().float().cpu().numpy()
            if chunk.is_floating_point()
            else chunk.detach().cpu().numpy()
        )
    else:
        audio = np.asarray(chunk)

    normalized: AudioChunk
    if np.issubdtype(audio.dtype, np.integer):
        limits = np.iinfo(audio.dtype)
        if np.issubdtype(audio.dtype, np.unsignedinteger):
            scale = (limits.max + 1) / 2
            normalized = np.asarray(
                (audio.astype(np.float32) - scale) / scale,
                dtype=np.float32,
            )
        else:
            scale = max(abs(limits.min), abs(limits.max))
            normalized = np.asarray(audio.astype(np.float32) / scale, dtype=np.float32)
    else:
        normalized = np.asarray(audio, dtype=np.float32)
    return np.ascontiguousarray(normalized.reshape(-1), dtype=np.float32)


def _call_runtime_hook_if_present(value: RuntimeValue, name: str) -> bool:
    """Call one release hook only when it already exists on the runtime object."""
    if hasattr(value, "__dict__"):
        with contextlib.suppress(TypeError):
            existing = cast(dict[str, RuntimeValue], value.__dict__).get(name)
            if callable(existing):
                with contextlib.suppress(Exception):
                    existing()
                return True

    if isinstance(value, unittest.mock.NonCallableMock):
        return False

    hook = getattr(value, name, None)
    if callable(hook):
        with contextlib.suppress(Exception):
            hook()
        return True
    return False


def cached_hf_snapshot_path(
    model: str,
    expected_files: list[str],
    revision: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Return whether a cached Hugging Face cache path for a model is available and usable.

    Args:
        model: The model ID to return a cache path for.
        expected_files: The files that are expected to already exist in the cache path, if found.
        revision: Exact commit to inspect. Built-in models accept only their
            canonical or explicitly reviewed additional registry revisions.

    Returns:
        tuple[bool, Optional[str]]: Whether there is a usable cache path for the model, and its location.
    """
    model_dir = os.path.join(
        str(huggingface_hub_cache_dir()),
        f"models--{model.replace('/', '--')}",
    )
    snapshot_dir = os.path.join(model_dir, "snapshots")
    from ...registry import get_model_metadata

    metadata = get_model_metadata(model)
    if metadata is not None:
        if revision is not None and revision not in metadata.pinned_revisions:
            raise ValueError(
                "built-in model cache lookup requires a reviewed registry revision"
            )
        commit = metadata.revision if revision is None else revision
    else:
        commit = revision
    if commit is None:
        refs_main = os.path.join(model_dir, "refs", "main")
        if not os.path.exists(refs_main):
            return False, None
        with open(refs_main, encoding="utf-8") as f:
            commit = f.read().strip()

    snapshot_path = os.path.join(snapshot_dir, commit)
    if not os.path.isdir(snapshot_path):
        return False, None

    if all(
        glob.glob(os.path.join(snapshot_path, pattern)) for pattern in expected_files
    ):
        return True, snapshot_path

    return False, None


@contextlib.contextmanager
def local_hf_offline_mode(enabled: bool = True) -> Generator[None, None, None]:
    """Temporarily set ``HF_HUB_OFFLINE`` while serializing process-global access.

    Args:
        enabled: Whether to enable Hugging Face offline mode for the guarded block.

    Returns:
        None: Control back to the guarded caller while the environment mutation is active.
    """
    if not enabled:
        yield
        return

    with _HF_HUB_OFFLINE_LOCK:
        previous_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            yield
        finally:
            if previous_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = previous_offline


def _release_runtime_container_members(value: RuntimeValue, seen: set[int]) -> None:
    """Recursively release nested runtime members held in common containers."""
    if isinstance(value, dict):
        for nested in list(value.values()):
            _release_runtime_references(nested, seen)
        with contextlib.suppress(Exception):
            value.clear()
        return

    if isinstance(value, list):
        for nested in list(value):
            _release_runtime_references(nested, seen)
        with contextlib.suppress(Exception):
            value.clear()
        return

    if isinstance(value, set):
        for nested in list(value):
            _release_runtime_references(nested, seen)
        with contextlib.suppress(Exception):
            value.clear()
        return

    if isinstance(value, tuple):
        for nested in value:
            _release_runtime_references(nested, seen)


def _release_runtime_object_members(value: RuntimeValue, seen: set[int]) -> None:
    """Recursively release nested runtime members held on one object instance."""
    if not hasattr(value, "__dict__"):
        return

    with contextlib.suppress(TypeError):
        members = list(cast(dict[str, RuntimeValue], value.__dict__).items())
        for attr_name, attr_value in members:
            if attr_value is value:
                continue
            _release_runtime_references(attr_value, seen)
            if attr_name in {"close", "unload"}:
                continue
            with contextlib.suppress(Exception):
                setattr(value, attr_name, None)


def _release_runtime_references(value: RuntimeValue, seen: set[int]) -> None:
    """Recursively release nested references on an about-to-be-discarded runtime object."""
    if isinstance(value, _RUNTIME_PRIMITIVE_TYPES):
        return

    value_id = id(value)
    if value_id in seen:
        return
    seen.add(value_id)

    if _call_runtime_hook_if_present(value, "close"):
        return
    if _call_runtime_hook_if_present(value, "unload"):
        return

    if isinstance(value, unittest.mock.NonCallableMock):
        return

    _release_runtime_container_members(value, seen)
    _release_runtime_object_members(value, seen)


class CeluneBackend[ModelT](ABC):
    """Base class for Celune speech backends."""

    name: str = "unknown"
    chunk_rate: float = N_A_NUMERIC
    supported_languages: tuple = ()
    voice_models: Optional[Mapping[str, str]] = None
    default_voice: Optional[str] = None
    uses_voice_bundles: bool = False
    max_new_tokens: int = 512
    is_fake: bool = False
    log_level: LogLevel = "info"
    supports_audio_cpp: bool = False
    requires_audio_cpp: bool = False
    requested_inference_mode: str = "native"
    effective_inference_mode: str = "native"

    def __init__(
        self,
        log: Callable[[str, str], None],
        model_name: Optional[str] = None,
        fatal: Optional[Callable[[], None]] = None,
        quantize: bool = True,
        quantize_kv_cache: bool = True,
        singing: bool = False,
        inference_mode: str = "native",
    ) -> None:
        self.model_name: Optional[str]
        if model_name is not None:
            self.model_name = model_name
        elif self.voice_models and self.default_voice is not None:
            self.model_name = self.voice_models[self.default_voice]
        else:
            self.model_name = None

        self.model: Optional[ModelT] = None
        self.log = log
        self._fatal_callback = fatal
        self.quantization_requested = quantize
        self.quantize_kv_cache = quantize_kv_cache
        self.singing = singing
        self.configure_inference_mode(inference_mode, log=False)
        self._audio_cpp_fallback_logged = False
        self.quantization_mode: Optional[QuantizationMode] = quantization_mode(quantize)
        self.quantization_active = False
        self.quantization_attempted = False
        self._progress_callback: Optional[
            Callable[[Optional[float], Optional[float]], None]
        ] = None
        self.current_seed: Optional[int] = None
        self.random_seed = True
        self._truncated_reference_paths: set[Path] = set()

    def configure_inference_mode(
        self, inference_mode: str, *, log: bool = True
    ) -> None:
        """Resolve the effective runtime for this backend."""
        if not isinstance(inference_mode, str) or inference_mode not in {
            "native",
            "gguf",
        }:
            raise ValueError("inference_mode must be either 'native' or 'gguf'")
        if self.requires_audio_cpp and not self.supports_audio_cpp:
            raise ValueError(
                f"backend '{self.name}' requires audio.cpp but does not support it"
            )
        self.requested_inference_mode = inference_mode
        self.effective_inference_mode = (
            "audio_cpp"
            if self.requires_audio_cpp
            or (inference_mode == "gguf" and self.supports_audio_cpp)
            else "native"
        )
        if not log:
            return
        if inference_mode == "gguf" and not self.supports_audio_cpp:
            self.log(
                string("inference.audio_cpp_unavailable", backend=self.name),
                "info",
            )
        self.log(
            string(
                "inference.backend_mode",
                backend=self.name,
                requested=inference_mode,
                effective=self.effective_inference_mode,
            ),
            "info",
        )

    def inference_metadata(self, model: ModelT) -> dict[str, str]:
        """Describe the loaded model runtime for the Celune core."""
        dtype = getattr(model, "dtype", None)
        precision = getattr(model, "precision", None)
        if isinstance(precision, str):
            normalized_precision = precision.casefold()
            if normalized_precision in {"bf16", "bfloat16"}:
                quantization = "full"
            elif normalized_precision in {"f16", "fp16", "float16"}:
                quantization = "float"
            else:
                quantization = precision.upper()
        else:
            quantization = (
                "float"
                if str(dtype).casefold() in {"torch.float16", "float16"}
                else "full"
            )
        return {
            "model": self.model_name or self.default_model_id,
            "type": "gguf"
            if self.effective_inference_mode == "audio_cpp"
            else "native",
            "quant": quantization,
        }

    def fallback_audio_cpp_to_native(self, reason: BaseException) -> None:
        """Remember the load-level fallback and log it once for this backend."""
        if isinstance(
            reason, (ModelConsentRequired, PermissionError, InterruptedError)
        ):
            raise reason
        if self.requires_audio_cpp:
            raise RuntimeError(
                f"backend '{self.name}' requires audio.cpp and cannot fall back: "
                f"{reason}"
            ) from reason
        if self.effective_inference_mode != "audio_cpp":
            return
        self.effective_inference_mode = "native"
        if self._audio_cpp_fallback_logged:
            return
        self._audio_cpp_fallback_logged = True
        reason_text = str(reason).strip()
        if len(reason_text) > 1000:
            reason_text = reason_text[:997] + "..."
        self.log(
            string(
                "inference.audio_cpp_fallback",
                backend=self.name,
                cause=reason_text,
            ),
            "warning",
        )
        self.log(
            string(
                "inference.backend_mode",
                backend=self.name,
                requested=self.requested_inference_mode,
                effective=self.effective_inference_mode,
            ),
            "info",
        )

    def __str__(self) -> str:
        """Return the backend name for callers using str(CeluneBackend(...))."""
        return self.name

    def cesn_to_model(self, text: str) -> str:
        """Convert Celune Singing Notation to this backend's input format.

        Celune validates the original CESN before invoking this hook so backend
        errors can retain the user's source locations. The base implementation
        preserves the notation for backends without a custom singing representation.

        Args:
            text: Complete CESN notation from the user's request, if any.

        Returns:
            str: Backend-ready text. The base implementation returns ``text`` unchanged.
        """
        return text

    def bind_fatal(self, fatal: Optional[Callable[[], None]]) -> None:
        """Bind the active Celune fatal callback to this backend instance.

        Args:
            fatal: Callback invoked when the backend must transition Celune into a fatal state.
        """
        self._fatal_callback = fatal

    def bind_progress(
        self,
        progress: Optional[Callable[[Optional[float], Optional[float]], None]],
    ) -> None:
        """Bind the active Celune progress callback to this backend instance.

        Args:
            progress: Callback receiving current progress and an optional total.
        """
        self._progress_callback = progress

    def report_progress(
        self, progress: Optional[float], total: Optional[float] = None
    ) -> None:
        """Forward backend-owned loading or download progress to Celune.

        Args:
            progress: Current progress, or ``None`` for an indeterminate update.
            total: Total progress, or ``None`` when the total is unavailable.
        """
        callback = getattr(self, "_progress_callback", None)
        if callback is not None:
            with contextlib.suppress(Exception):
                callback(progress, total)

    @staticmethod
    def _get_default_loader() -> Optional[CEVoiceLoader]:
        """Return the active CEVOICE/CECHAR loader for this backend module."""
        return default_loader()

    def _trigger_fatal_bundle_error(self) -> None:
        """Report one incompatible CEVOICE/CECHAR pack and enter fatal state."""
        message = string("celune.compatible_bundle_required", backend=self.name)
        self.log(message, "error")
        if self._fatal_callback is not None:
            self._fatal_callback()

    def _require_compatible_bundle(
        self,
    ) -> Optional[tuple[CEVoiceLoader, tuple[str, ...]]]:
        """Return the active CEVOICE/CECHAR loader and its usable voice names."""
        loader = self._get_default_loader()
        if loader is None:
            self._trigger_fatal_bundle_error()
            return None

        voice_names = tuple(
            voice
            for voice in loader.bundle.voice_order
            if (
                isinstance(voice, str)
                and voice.strip()
                and voice in loader.bundle.voices
                and isinstance(loader.bundle.voices[voice].get("reference_text"), str)
                and bool(str(loader.bundle.voices[voice]["reference_text"]).strip())
            )
        )
        if not voice_names:
            self._trigger_fatal_bundle_error()
            return None

        return loader, voice_names

    def _truncate_reference(self, reference_wav: Path) -> Path:
        """Return a reference WAV truncated to Celune's backend-safe duration."""
        info = sf.info(reference_wav)
        if info.duration <= _MAX_REFERENCE_SECONDS:
            return reference_wav

        sample_rate = info.samplerate
        frame_limit = int(sample_rate * _MAX_REFERENCE_SECONDS)
        temp_dir = temp_data_dir(create=True)
        source_stat = reference_wav.stat()
        cache_identity = (
            f"{reference_wav.resolve()}:{source_stat.st_mtime_ns}:{source_stat.st_size}"
        )
        digest = hashlib.sha1(cache_identity.encode("utf-8")).hexdigest()[:12]
        truncated_path = temp_dir / f"{reference_wav.stem}-{digest}-10s.wav"
        if truncated_path.is_file():
            self._truncated_reference_paths.add(truncated_path)
            return truncated_path

        audio, _ = sf.read(reference_wav, frames=frame_limit, dtype="float32")
        sf.write(truncated_path, audio, sample_rate)
        self._truncated_reference_paths.add(truncated_path)
        return truncated_path

    def _validate_refs(self) -> None:
        """Validate reference audio files found in the current CEVOICE/CECHAR pack."""
        loader = self._get_default_loader()
        if loader is None:
            return
        for name in loader.bundle.voice_order:
            loader.materialize(name, "wav")
            voice_entry = loader.bundle.voices.get(name, {})
            assets = (
                voice_entry.get("assets", {}) if isinstance(voice_entry, dict) else {}
            )
            if isinstance(assets, dict) and "pt" in assets:
                loader.materialize(name, "pt")

    truncate_reference = _truncate_reference

    def validate_refs(self) -> None:
        """Validate references through the active backend implementation."""
        self._validate_refs()

    def _apply_seed(self) -> None:
        """Seed all generation RNGs for the next backend operation."""
        if self.random_seed:
            self.current_seed = secrets.randbits(32)

        if self.current_seed is None:
            return

        random.seed(self.current_seed)
        np.random.seed(self.current_seed)
        torch.cuda.manual_seed_all(self.current_seed)
        torch.manual_seed(self.current_seed)

    @abstractmethod
    def model_is_available_locally(
        self, model: str, lang: Optional[str] = None
    ) -> tuple[bool, Optional[str]]:
        """Determine if the given model is available and return its path if found.

        Args:
            model: The model name to check availability of.
            lang: The language identifier for differentiating models by language.

        Returns:
            tuple[bool, Optional[str]]: Whether the given model is available and relevant path.
        """

    @property
    def default_model_id(self) -> str:
        """Return the default model identifier for this backend.

        Returns:
            str: The backend-specific model identifier used by default.

        Raises:
            ValueError: No default model can be resolved for this backend.
        """
        if self.voice_models and self.default_voice is not None:
            return self.voice_models[self.default_voice]

        if self.model_name is not None:
            return self.model_name

        raise ValueError(f"{self.name} does not define a default model")

    def model_contract(self, model_id: str, **kwargs: RuntimeValue) -> ModelContract:
        """Return the pinned upstream weight contract for one model.

        Args:
            model_id: The Hugging Face repository identifier to resolve.
            **kwargs: Reserved for backend-specific contract variants.

        Returns:
            ModelContract: The immutable artifact and tensor inventory contract.

        Raises:
            ModelContractError: No pinned contract exists for the model.
        """
        discard(kwargs)
        return resolve_model_contract(self.name, model_id)

    @staticmethod
    def quantization_components(
        model: ModelT, contract: ModelContract
    ) -> Mapping[str, torch.nn.Module]:
        """Return loaded module roots corresponding to contract components.

        Backends with wrapper objects override this hook. A single native
        ``torch.nn.Module`` can use the component itself as its root.
        """
        components: dict[str, torch.nn.Module] = {}
        for component in contract.components:
            candidates = (
                getattr(model, component.name, None),
                getattr(getattr(model, "model", None), component.name, None),
                model,
                getattr(model, "model", None),
            )
            for candidate in candidates:
                if isinstance(candidate, torch.nn.Module):
                    components[component.name] = candidate
                    break
        if (
            len(contract.components) == 1
            and not components
            and isinstance(model, torch.nn.Module)
        ):
            components[contract.components[0].name] = model
        return components

    def apply_runtime_quantization(
        self,
        model: ModelT,
        model_id: str,
        **contract_kwargs: RuntimeValue,
    ) -> ModelT:
        """Apply the contract-approved runtime quantization to one model.

        Args:
            model: Loaded BF16 model instance.
            model_id: Model identifier used to resolve its pinned contract.
            **contract_kwargs: Backend-specific contract variant selectors.

        Returns:
            ModelT: The same model after in-place quantization.

        Raises:
            BackendError: Quantization was requested but no safe conversion
                could be completed.
            InvalidCheckpoint: The model state violates its contract.
        """
        if not getattr(self, "quantization_requested", False):
            self.quantization_active = False
            return model

        selected_mode = quantization_mode(True)
        self.quantization_attempted = True
        if selected_mode is None:
            self.quantization_active = False
            self.quantization_mode = None
            return model

        contract = self.model_contract(model_id, **contract_kwargs)
        components = self.quantization_components(model, contract)
        converted = 0
        for component in contract.components:
            module = components.get(component.name)
            if module is None or component.quantization is None:
                continue
            converted += quantize_component(
                module,
                component,
                mode=selected_mode,
                backend=self.name,
            )

        if converted == 0:
            raise BackendError(
                f"{self.name} has no contract-approved layers for {selected_mode} quantization",
                error_code="tts_quantization_empty",
            )
        self.quantization_mode = selected_mode
        self.quantization_active = True
        return model

    def disable_runtime_quantization(self) -> None:
        """Disable quantization before a BF16 recovery load."""
        self.quantization_requested = False
        self.quantization_mode = None
        self.quantization_active = False

    def runtime_quantization_active(self) -> bool:
        """Return whether this backend currently owns a quantized model."""
        return self.quantization_active

    @property
    def all_model_ids(self) -> list[str]:
        """Return every known model identifier for this backend.

        Returns:
            list[str]: The unique model identifiers exposed by the backend.
        """
        if self.voice_models:
            return list(dict.fromkeys(self.voice_models.values()))

        if self.model_name is not None:
            return [self.model_name]

        return []

    @property
    def voices(self) -> list[str]:
        """Return the available voice names for this backend.

        Returns:
            list[str]: The selectable voice names supported by the backend.
        """
        if self.voice_models:
            return list(self.voice_models)

        return []

    def model_id_for_voice(self, voice: str) -> str:
        """Resolve a voice name to a backend-specific model identifier.

        Args:
            voice: The voice name to resolve.

        Returns:
            str: The model identifier associated with the requested voice.

        Raises:
            ValueError: The backend cannot resolve model IDs by voice.
            KeyError: The voice name is not defined by this backend.
        """
        if self.voice_models:
            return self.voice_models[voice]

        if self.model_name is not None:
            return self.model_name

        raise ValueError(f"{self.name} cannot resolve a model for voice '{voice}'")

    def resolve_generation_language(self, lang: Optional[str]) -> Optional[str]:
        """Normalize a requested generation language for this backend.

        Args:
            lang: The requested language identifier, if any.

        Returns:
            Optional[str]: The backend-specific normalized language identifier.
        """
        return lang

    def should_reload_for_language(self, lang: Optional[str]) -> bool:
        """Return whether generation should reload the backend model for ``lang``.

        Args:
            lang: The normalized language identifier for the upcoming generation.

        Returns:
            bool: ``True`` when the backend requires a model reload before generation.
        """
        discard(lang)
        return False

    def load_default_model(self) -> ModelT:
        """Load the configured default model for this backend.

        Returns:
            ModelT: The loaded backend model instance.

        Raises:
            ValueError: The backend does not have a configured model to load.
        """
        if self.model_name is None:
            raise ValueError(f"{self.name} does not have a configured model to load")

        from ...registry.consent import require_model_consent

        require_model_consent(self.model_name)

        try:
            self.model = self.load_model(self.model_name)
        except Exception as error:
            if is_cuda_out_of_memory(error):
                with contextlib.suppress(Exception):
                    self.unload_model()
                release_cuda_after_oom()
                raise
            if not getattr(self, "quantization_attempted", False) or not getattr(
                self, "quantization_requested", False
            ):
                raise
            self.disable_runtime_quantization()
            self.unload_model()
            self.model = self.load_model(self.model_name)
        return self.model

    def unload_model(self, release_cuda_cache: bool = True) -> None:
        """Release references held by the backend to its loaded model.

        Args:
            release_cuda_cache: Whether to synchronize CUDA and release cached accelerator blocks.
        """
        model = self.model
        self.model = None
        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
            else:
                unload = getattr(model, "unload", None)
                if callable(unload):
                    with contextlib.suppress(Exception):
                        unload()
            seen = {id(model)}
            _release_runtime_container_members(model, seen)
            _release_runtime_object_members(model, seen)

        gc.collect()
        if release_cuda_cache and torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.synchronize()
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

        for truncated_path in self._truncated_reference_paths:
            with contextlib.suppress(OSError):
                truncated_path.unlink(missing_ok=True)
        self._truncated_reference_paths.clear()

    def vram_report(self) -> JSON:
        """Return the backend model's memory footprint and process memory."""
        return backend_vram_report(self.name, self.model)

    def preload_models(self) -> None:
        """Ensure all required models are available locally."""
        from ...registry.consent import require_model_consent

        cache_dir = huggingface_hub_cache_dir(create=True)
        for model_id in self.all_model_ids:
            metadata = require_model_consent(model_id)
            available, _ = self.model_is_available_locally(model_id)
            if not available:
                self.log(string("tts.model_downloading", model_id=model_id), "info")
                with huggingface_progress(self.report_progress):
                    snapshot_download(
                        repo_id=model_id,
                        revision=metadata.revision,
                        cache_dir=str(cache_dir),
                    )
            else:
                self.log(string("tts.model_available", model_id=model_id), "info")

    @abstractmethod
    def load_model(self, model_id: str, **kwargs: BackendArgumentValue) -> ModelT:
        """Load a model by backend-specific identifier.

        Args:
            model_id: The backend-specific model identifier to load.
            **kwargs: Backend-specific load options (e.g., VoxCPM2's `load_denoiser` or `optimize`).

        Returns:
            ModelT: The loaded backend model instance.
        """

    @abstractmethod
    def generate_stream(
        self, model: ModelT, **kwargs: BackendArgumentValue
    ) -> Iterator[BackendGeneration]:
        """Yield audio chunks from a loaded backend model.

        Args:
            model: The backend model instance to use for generation.
            **kwargs: Backend-specific generation parameters.

        Returns:
            Iterator[BackendGeneration]: An iterator of audio chunks.
        """
