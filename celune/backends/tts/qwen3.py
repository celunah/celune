# SPDX-License-Identifier: Apache-2.0
"""Qwen3 backend implementation for Celune."""

import time
import inspect
import contextlib
from typing import Union, Optional, Protocol, cast
from pathlib import Path
from collections.abc import Callable, Iterator, Generator

import numpy as np
import torch
from huggingface_hub import snapshot_download
from faster_qwen3_tts import FasterQwen3TTS
from faster_qwen3_tts import __version__ as qwen3_ver

from .base import (
    CeluneBackend,
    _pop_backend_string,
    local_hf_offline_mode,
    cached_hf_snapshot_path,
)
from ...i18n import string
from ...paths import (
    huggingface_progress,
    configure_numba_cache,
    huggingface_hub_cache_dir,
)
from ...utils import discard, custom_assert
from ...cevoice import CEVoiceLoader, default_loader
from .audio.cpp import (
    AudioCppRuntime,
    ensure_audio_cpp_server,
    load_audio_cpp_tts_model,
)
from ...modeling import (
    QuantizedKVCache,
    GraphQuantizedKVCache,
    create_quantized_kv_cache,
    create_graph_quantized_kv_cache,
)
from ...registry.tts import (
    TTS_DEFAULT_VOICE,
    QWEN3_DEFAULT_MODEL_ID,
    QWEN3_VOICEDESIGN_MODEL_ID,
)
from ...typing.common import JSON
from ...typing.backends import BackendGeneration, BackendArgumentValue
from ...registry.consent import require_model_consent
from ...registry.audio.cpp import audio_cpp_model_artifact


class _Qwen3TalkerGraph(Protocol):
    """Runtime graph attributes patched by the installed Qwen3 implementation."""

    model: torch.nn.Module
    max_seq_len: int
    prefill_kv: Callable[..., object]
    static_cache: object


def _quantized_talker_cache(
    model: FasterQwen3TTS,
    enabled: bool,
) -> Optional[tuple[torch.nn.Module, QuantizedKVCache]]:
    """Prepare a cache and talker only when the installed Qwen path supports it."""
    try:
        if (
            "parity_mode"
            not in inspect.signature(model.generate_voice_clone_streaming).parameters
        ):
            return None
    except (TypeError, ValueError):
        return None

    current: Optional[object] = model
    for _ in range(4):
        if current is None:
            return None
        talker = getattr(current, "talker", None)
        if isinstance(talker, torch.nn.Module):
            config = getattr(getattr(current, "config", None), "talker_config", None)
            if config is None:
                config = getattr(talker, "config", None)
            try:
                device = next(talker.parameters()).device
            except StopIteration:
                return None
            if config is not None:
                try:
                    cache = create_quantized_kv_cache(
                        config=config,
                        device=device,
                        enabled=enabled,
                    )
                except (TypeError, ValueError):
                    return None
                if cache is not None:
                    return talker, cache
        current = getattr(current, "model", None)
    return None


def _install_graph_quantized_cache(
    model: FasterQwen3TTS,
    enabled: bool,
) -> bool:
    """Install fixed-capacity quantized storage into Qwen's talker graph."""
    talker_graph = cast(
        Optional[_Qwen3TalkerGraph],
        getattr(model, "talker_graph", None),
    )
    talker_model = getattr(talker_graph, "model", None)
    config = getattr(talker_model, "config", None)
    max_cache_len = getattr(talker_graph, "max_seq_len", None)
    prefill = getattr(talker_graph, "prefill_kv", None)
    if (
        not enabled
        or talker_graph is None
        or config is None
        or not isinstance(max_cache_len, int)
        or not callable(prefill)
    ):
        return False

    try:
        device = torch.device(model.device)
    except (AttributeError, TypeError, RuntimeError):
        return False
    cache = create_graph_quantized_kv_cache(
        config=config,
        device=device,
        max_cache_len=max_cache_len,
        enabled=enabled,
    )
    if cache is None:
        return False

    original_prefill = prefill
    talker_graph.static_cache = cache

    def copy_quantized_prefill(past_key_values):
        """Transfer Celune's quantized prompt into the graph cache directly."""
        if isinstance(past_key_values, QuantizedKVCache):
            return cache.copy_from(past_key_values)
        cache.reset()
        return original_prefill(past_key_values)

    talker_graph.prefill_kv = copy_quantized_prefill
    return True


class Qwen3(CeluneBackend[Union[FasterQwen3TTS, AudioCppRuntime]]):
    """Celune Qwen3-TTS backend."""

    name: str = "qwen3"
    supports_audio_cpp = True

    uses_voice_bundles: bool = True
    chunk_rate: float = 12.5
    max_new_tokens: int = 512

    # setting this parameter will lock in identity, but expression may be reduced
    x_vector_only: bool = True
    supported_languages: tuple[str, ...] = (
        "zh-cn",
        "en",
        "ja",
        "ko",
        "de",
        "fr",
        "ru",
        "pt",
        "es",
        "it",
    )

    # this may be reassigned to a different size model as needed
    # low VRAM presets use 0.6B model
    # medium and above VRAM presets use 1.7B model
    clone_model: str = QWEN3_DEFAULT_MODEL_ID
    default_voice: Optional[str] = TTS_DEFAULT_VOICE

    def __init__(
        self,
        log: Callable[[str, str], None],
        x_vector_only: bool = False,
        clone_model_id: Optional[str] = None,
        fatal: Optional[Callable[[], None]] = None,
        quantize: bool = True,
        quantize_kv_cache: bool = True,
        voice_design_only: bool = False,
    ) -> None:
        super().__init__(
            log=log,
            fatal=fatal,
            quantize=quantize,
            quantize_kv_cache=quantize_kv_cache,
        )
        self.x_vector_only = x_vector_only
        self.voice_design_only = voice_design_only
        selected_model_id = clone_model_id or (
            QWEN3_VOICEDESIGN_MODEL_ID if voice_design_only else self.clone_model
        )
        if voice_design_only and selected_model_id != QWEN3_VOICEDESIGN_MODEL_ID:
            raise ValueError(
                "Qwen3 VoiceDesign requires the registered VoiceDesign model"
            )
        self.model_name = selected_model_id
        self.uses_voice_bundles = not voice_design_only
        if not voice_design_only:
            self._validate_refs()
        self.clone_model_id = selected_model_id

    @staticmethod
    def _get_default_loader() -> Optional[CEVoiceLoader]:
        """Return the active CEVOICE/CECHAR loader for the Qwen3 backend module."""
        return default_loader()

    def _validate_refs(self) -> None:
        """Validate Qwen3 reference audio files from the active CEVOICE/CECHAR pack."""
        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            return
        loader, voice_names = compatible_bundle
        for name in voice_names:
            loader.materialize(name, "wav")

    @property
    def default_model_id(self) -> str:
        """Return the model loaded by default for Qwen3 cloning.

        Returns:
            str: The default Qwen3 model identifier.
        """
        return self.clone_model_id

    @property
    def all_model_ids(self) -> list[str]:
        """Return every model required by Qwen3 cloning.

        Returns:
            list[str]: The model identifiers needed by the backend.
        """
        return [self.clone_model_id]

    @property
    def voices(self) -> list[str]:
        """Return the voice names exposed by the active CEVOICE/CECHAR pack.

        Returns:
            list[str]: The list of available voices to use from current CEVOICE/CECHAR pack.
        """
        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            return []
        _, voice_names = compatible_bundle
        return list(voice_names)

    def model_id_for_voice(self, voice: str) -> str:
        """Resolve a voice from the active pack to the shared Qwen3 clone model.

        Args:
            voice: The voice name to resolve.

        Returns:
            str: A resolved model name for this voice.
        """
        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            return self.clone_model_id
        _, voice_names = compatible_bundle
        custom_assert(
            voice in voice_names,
            ValueError(f"{self.name} cannot resolve a model for voice '{voice}'"),
        )
        assert voice in voice_names

        return self.clone_model_id

    @staticmethod
    def prepare_model_loading() -> None:
        """Import Qwen's lazy model dependencies before request execution."""
        from qwen_tts import Qwen3TTSModel

        discard(Qwen3TTSModel)

    def preload_models(self) -> None:
        """Prepare audio.cpp when selected, or preload native Qwen weights."""
        if self.effective_inference_mode != "audio_cpp":
            super().preload_models()
            return

        for model_id in self.all_model_ids:
            require_model_consent(model_id)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("audio.cpp requires an available CUDA device")
            ensure_audio_cpp_server(
                report_progress=self.report_progress,
                log=self.log,
                backend_name=self.name,
            )
        except Exception as error:
            self.fallback_audio_cpp_to_native(error)
        if self.effective_inference_mode == "native":
            super().preload_models()

    @staticmethod
    def cuda_memory_info() -> dict[str, Union[bool, int]]:
        """Return dedicated CUDA memory available to a VoiceDesign worker."""
        if not torch.cuda.is_available():
            return {"available": False, "free_bytes": 0, "total_bytes": 0}

        free_bytes, total_bytes = torch.cuda.mem_get_info(torch.cuda.current_device())
        return {
            "available": True,
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
        }

    def model_is_available_locally(
        self, model: str, lang: Optional[str] = None
    ) -> tuple[bool, Optional[str]]:
        """Check if a model is already available in the Hugging Face cache.

        Args:
            model: The Hugging Face repository ID to inspect.
            lang: The language identifier for differentiating models by language.

        Returns:
            tuple[bool, Optional[str]]: A cache availability flag and the resolved snapshot path when present.
        """
        return cached_hf_snapshot_path(
            model,
            [
                "config.json",
                "generation_config.json",
                "model*.safetensors",
                "tokenizer_config.json",
            ],
        )

    def load_model(
        self, model_id: str, **kwargs: BackendArgumentValue
    ) -> Union[FasterQwen3TTS, AudioCppRuntime]:
        """Load the given voice model.

        Args:
            model_id: The Qwen3 model repository ID to load.
            **kwargs: Additional keyword arguments to use.

        Returns:
            Union[FasterQwen3TTS, AudioCppRuntime]: The loaded native or GGUF model.
        """
        metadata = require_model_consent(model_id)
        if self.effective_inference_mode == "audio_cpp":
            artifact = audio_cpp_model_artifact(
                self.name,
                model_id,
                quantize=self.quantization_requested,
            )
            bundle = self._require_compatible_bundle()
            transcript_missing = False
            if (
                model_id != QWEN3_VOICEDESIGN_MODEL_ID
                and bundle is not None
                and not self.x_vector_only
            ):
                loader, _ = bundle
                for voice_settings in loader.bundle.voices.values():
                    reference_text = voice_settings.get("reference_text")
                    if (
                        not isinstance(reference_text, str)
                        or not reference_text.strip()
                    ):
                        transcript_missing = True
                        break
            if artifact is None:
                self.fallback_audio_cpp_to_native(
                    RuntimeError(
                        f"audio.cpp has no verified Qwen3 TTS package for '{model_id}'"
                    )
                )
            elif transcript_missing:
                self.fallback_audio_cpp_to_native(
                    RuntimeError(
                        "audio.cpp Qwen3 Base requires transcripts for every configured voice"
                    )
                )
            else:
                try:
                    if not torch.cuda.is_available():
                        raise RuntimeError(
                            "audio.cpp requires an available CUDA device"
                        )
                    runtime = load_audio_cpp_tts_model(
                        artifact,
                        backend_id=self.name,
                        sample_rate=24_000,
                        torch_root=Path(torch.__file__).resolve().parent,
                        device=torch.cuda.current_device(),
                        log=self.log,
                        report_progress=self.report_progress,
                    )
                except Exception as error:
                    self.fallback_audio_cpp_to_native(error)
                else:
                    self.quantization_attempted = self.quantization_requested
                    self.quantization_active = artifact.quantization == "Q8_0"
                    self.model = runtime
                    return runtime

        available, path = self.model_is_available_locally(model_id)
        if not available or path is None:
            self.log(string("tts.model_download_start"), "info")
            with huggingface_progress(self.report_progress):
                path = snapshot_download(
                    repo_id=model_id,
                    revision=metadata.revision,
                    cache_dir=str(huggingface_hub_cache_dir(create=True)),
                )
        configure_numba_cache()

        with local_hf_offline_mode(), huggingface_progress(self.report_progress):
            self.model = FasterQwen3TTS.from_pretrained(path)
        _install_graph_quantized_cache(self.model, self.quantize_kv_cache)
        self.model = self.apply_runtime_quantization(self.model, model_id)
        return self.model

    def generate_stream(
        self,
        model: Union[FasterQwen3TTS, AudioCppRuntime],
        **kwargs: BackendArgumentValue,
    ) -> Generator[BackendGeneration, None, None]:
        """Generate Celune compatible audio chunks.

        Args:
            model: The loaded native or audio.cpp Qwen3 model.
            **kwargs: Streaming generation keyword arguments to use.

        Yields:
            BackendGeneration: One Qwen3 streaming audio chunk.

        Raises:
            NotImplementedError: The installed Qwen package lacks VoiceDesign streaming.
            TypeError: The VoiceDesign flag has an invalid runtime type.
            ValueError: The requested voice is unsupported, or input text is empty.
        """
        voice_design = kwargs.pop("voice_design", False)
        if not isinstance(voice_design, bool):
            raise TypeError("voice_design must be a boolean")
        if self.voice_design_only and not voice_design:
            raise ValueError("the Qwen3 VoiceDesign worker only supports voice design")
        if voice_design:
            if not self.voice_design_only:
                raise ValueError("voice design requires a dedicated Qwen3 worker")
            if isinstance(model, AudioCppRuntime):
                yield from self._generate_audio_cpp_voice_design_stream(model, kwargs)
            else:
                yield from self._generate_voice_design_stream(model, kwargs)
            return

        if not kwargs.get("text", None):
            raise ValueError("expected text to say")

        if isinstance(model, AudioCppRuntime):
            yield from self._generate_audio_cpp_stream(model, kwargs)
            return

        kwargs.setdefault("max_new_tokens", self.max_new_tokens)
        self._apply_seed()

        # if faster_qwen3_tts >= 0.2.5 use instructions, else remove this arg
        if tuple(int(num) for num in qwen3_ver.split(".")[:3]) < (0, 2, 5):
            kwargs.pop("instruct", None)

        voice = _pop_backend_string(kwargs, "voice", self.default_voice)
        if voice is None:
            raise ValueError("expected a voice")

        try:
            compatible_bundle = self._require_compatible_bundle()
            if compatible_bundle is None:
                return
            loader, _ = compatible_bundle
            ref_wav = self._truncate_reference(loader.materialize(voice, "wav"))
            configured_ref_text = loader.bundle.voices[voice].get("reference_text")
            ref_text = (
                configured_ref_text.strip()
                if isinstance(configured_ref_text, str)
                else ""
            )
        except KeyError as e:
            raise ValueError(
                f"unknown voice '{voice}' for backend '{self.name}'"
            ) from e

        stream = None
        first_chunk_time: Optional[float] = None
        cache_target = _quantized_talker_cache(model, self.quantize_kv_cache)
        original_talker_forward = None
        cache_injected = False
        try:
            stream_kwargs = {}
            if cache_target is not None:
                talker, cache = cache_target
                original_forward = talker.forward
                original_talker_forward = original_forward

                def forward_with_quantized_cache(*args, **call_kwargs):
                    """Supply a fresh compact cache to Qwen's dynamic decode path."""
                    nonlocal cache_injected
                    if call_kwargs.get("use_cache") and not cache_injected:
                        call_kwargs["past_key_values"] = cache
                        cache_injected = True
                    return original_forward(*args, **call_kwargs)

                talker.forward = forward_with_quantized_cache
                stream_kwargs["parity_mode"] = not isinstance(
                    getattr(getattr(model, "talker_graph", None), "static_cache", None),
                    GraphQuantizedKVCache,
                )
            stream_generator = cast(
                Callable[
                    ...,
                    Iterator[BackendGeneration],
                ],
                model.generate_voice_clone_streaming,
            )
            stream = stream_generator(
                ref_audio=ref_wav,
                ref_text=ref_text,
                non_streaming_mode=False,  # VERY IMPORTANT ON >=0.2.5
                xvec_only=self.x_vector_only,
                **stream_kwargs,
                **kwargs,
            )

            for chunk in stream:
                audio_chunk, sample_rate, timing = chunk
                if first_chunk_time is None:
                    first_chunk_time = time.monotonic()
                if timing is not None:
                    timing_metadata = dict(timing)
                    total_steps = timing_metadata.get("total_steps_so_far")
                    if timing_metadata.get("is_final") and isinstance(total_steps, int):
                        timing_metadata["missing_eos"] = (
                            total_steps >= self.max_new_tokens
                        )
                    timing_metadata["first_chunk_time"] = first_chunk_time
                else:
                    timing_metadata: JSON = {"first_chunk_time": first_chunk_time}
                yield audio_chunk, sample_rate, timing_metadata
        finally:
            close_stream = getattr(stream, "close", None)
            if callable(close_stream):
                with contextlib.suppress(Exception):
                    close_stream()
            if cache_target is not None and original_talker_forward is not None:
                cache_target[0].forward = original_talker_forward

    def _generate_voice_design_stream(
        self,
        model: FasterQwen3TTS,
        kwargs: dict[str, BackendArgumentValue],
    ) -> Iterator[BackendGeneration]:
        """Stream one seeded voice-design sample from the dedicated model."""
        text = kwargs.pop("text", None)
        instruction = kwargs.pop("instruct", None)
        language = kwargs.pop("language", None)
        seed = kwargs.pop("seed", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected text to say")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("expected a voice-design instruction")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("expected a language for voice design")
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or not 0 <= seed <= 0xFFFFFFFF
        ):
            raise ValueError("voice-design seed must be an unsigned 32-bit integer")

        base_model = getattr(getattr(model, "model", None), "model", None)
        if getattr(base_model, "tts_model_type", None) != "voice_design":
            raise ValueError("the loaded Qwen3 model does not support voice design")

        generator = getattr(model, "generate_voice_design_streaming", None)
        if not callable(generator):
            raise NotImplementedError(
                "faster-qwen3-tts does not provide VoiceDesign streaming"
            )
        stream_generator = cast(
            Callable[
                ...,
                Iterator[BackendGeneration],
            ],
            generator,
        )

        previous_seed = self.current_seed
        previous_random_seed = self.random_seed
        self.current_seed = seed
        self.random_seed = False
        stream = None
        try:
            self._apply_seed()
            stream = stream_generator(
                text=text,
                instruct=instruction,
                language=language,
                **kwargs,
            )
            for audio, sample_rate, timing in stream:
                audio_array = np.asarray(audio, dtype=np.float32).reshape(-1)
                if audio_array.size == 0:
                    continue
                if not np.isfinite(audio_array).all():
                    raise RuntimeError("Qwen3 VoiceDesign returned non-finite audio")
                if (
                    not isinstance(sample_rate, int)
                    or isinstance(sample_rate, bool)
                    or sample_rate < 1
                ):
                    raise RuntimeError(
                        "Qwen3 VoiceDesign returned an invalid sample rate"
                    )
                audio_array = np.ascontiguousarray(
                    np.clip(audio_array, np.float32(-1.0), np.float32(1.0))
                )
                yield audio_array, sample_rate, timing
        finally:
            close_stream = getattr(stream, "close", None)
            if callable(close_stream):
                with contextlib.suppress(Exception):
                    close_stream()
            self.current_seed = previous_seed
            self.random_seed = previous_random_seed

    def _generate_audio_cpp_voice_design_stream(
        self,
        model: AudioCppRuntime,
        kwargs: dict[str, BackendArgumentValue],
    ) -> Iterator[BackendGeneration]:
        """Stream Qwen3 VoiceDesign GGUF audio without a reference voice."""
        text = kwargs.pop("text", None)
        instruction = kwargs.pop("instruct", None)
        language = kwargs.pop("language", None)
        seed = kwargs.pop("seed", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected text to say")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("expected a voice-design instruction")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("expected a language for voice design")
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or not 0 <= seed <= 0xFFFFFFFF
        ):
            raise ValueError("voice-design seed must be an unsigned 32-bit integer")

        options: JSON = {}
        for source, target in (
            ("temperature", "temperature"),
            ("top_k", "top_k"),
            ("top_p", "top_p"),
            ("repetition_penalty", "repetition_penalty"),
            ("max_new_tokens", "max_tokens"),
        ):
            value = kwargs.pop(source, None)
            if value is not None:
                options[target] = value
        options["seed"] = seed
        request_body: JSON = {
            "model": model.server_model_id,
            "input": text,
            "language": language,
            "instruct": instruction,
            "response_format": "pcm",
            "stream_format": "sse",
            "options": options,
        }
        yield from model.stream_speech(request_body, default_sample_rate=24_000)

    def _generate_audio_cpp_stream(
        self,
        model: AudioCppRuntime,
        kwargs: dict[str, BackendArgumentValue],
    ) -> Iterator[BackendGeneration]:
        """Stream Qwen3 TTS GGUF audio using Celune's reference voice."""
        text = kwargs.pop("text", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected text to say")
        voice_value = kwargs.pop("voice", self.default_voice)
        voice = (
            voice_value
            if isinstance(voice_value, str)
            else self.default_voice or TTS_DEFAULT_VOICE
        )
        kwargs.pop("chunk_size", None)
        instruct = kwargs.pop("instruct", None)
        language = kwargs.pop("language", None)
        temperature = kwargs.pop("temperature", None)
        top_k = kwargs.pop("top_k", None)
        top_p = kwargs.pop("top_p", None)
        repetition_penalty = kwargs.pop("repetition_penalty", None)
        max_tokens = kwargs.pop("max_new_tokens", self.max_new_tokens)
        kwargs.pop("seed", None)

        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            return
        loader, _ = compatible_bundle
        try:
            ref_wav = self._truncate_reference(loader.materialize(voice, "wav"))
            configured_ref_text = loader.bundle.voices[voice].get("reference_text")
        except KeyError as error:
            raise ValueError(
                f"unknown voice '{voice}' for backend '{self.name}'"
            ) from error
        ref_text = (
            configured_ref_text.strip() if isinstance(configured_ref_text, str) else ""
        )
        if not ref_text and not self.x_vector_only:
            raise ValueError(
                "Qwen3 GGUF requires a reference transcript unless x-vector-only mode is enabled"
            )

        self._apply_seed()
        options: JSON = {
            "x_vector_only_mode": self.x_vector_only,
        }
        for key, value in (
            ("temperature", temperature),
            ("top_k", top_k),
            ("top_p", top_p),
            ("repetition_penalty", repetition_penalty),
            ("max_tokens", max_tokens),
        ):
            if value is not None:
                options[key] = value
        if self.current_seed is not None:
            options["seed"] = self.current_seed
        if instruct:
            options["instruct"] = instruct
        request_body: JSON = {
            "model": model.server_model_id,
            "input": text,
            "voice_ref": ref_wav.resolve().as_posix(),
            "reference_text": ref_text,
            "response_format": "pcm",
            "stream_format": "sse",
            "options": options,
        }
        if isinstance(language, str) and language:
            request_body["language"] = language
        yield from model.stream_speech(request_body, default_sample_rate=24_000)
