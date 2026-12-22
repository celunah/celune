# SPDX-License-Identifier: Apache-2.0
"""Pocket TTS backend implementation for Celune."""

import time
import inspect
import tempfile
import contextlib
from pathlib import Path
from typing import Union, Optional, cast
from collections.abc import Mapping, Callable, Iterator

import yaml
import torch
import numpy as np
import soundfile as sf
from pocket_tts import TTSModel
from huggingface_hub import snapshot_download

from ...i18n import string
from ...utils import custom_assert
from ...typing.registry import ModelMetadata
from ...cevoice import CEVoiceLoader, default_loader
from ...typing.aliases import AudioChunk, AudioChunks, RuntimeValue
from ...typing.common import JSON
from ...registry.consent import require_model_consent
from .base import (
    _pop_backend_integer,
    _pop_backend_string,
    CeluneBackend,
    cached_hf_snapshot_path,
)
from ...registry.audio.cpp import audio_cpp_model_artifact
from ...typing.backends import (
    BackendArgumentValue,
    BackendGeneration,
    MiniModel,
    MiniPromptState,
)
from ...paths import temp_data_dir, huggingface_progress, huggingface_hub_cache_dir


from .audio.cpp import (
    AudioCppRuntime,
    ensure_audio_cpp_server,
    load_audio_cpp_tts_model,
)
from ...registry.tts import (
    MINI_VOICE_MODELS,
    TTS_DEFAULT_VOICE,
    MINI_DEFAULT_LANGUAGE,
    MINI_LANGUAGE_ALIASES,
    MINI_SUPPORTED_LANGUAGES,
    MINI_LANGUAGE_MODEL_VARIANTS,
    ModelContract,
)
from ...registry.tts import (
    model_contract as resolve_model_contract,
)


class Mini(CeluneBackend[Union[TTSModel, AudioCppRuntime]]):
    """Celune Mini (Pocket TTS) backend."""

    name: str = "mini"
    supports_audio_cpp = True
    uses_voice_bundles: bool = True
    chunk_rate: float = 12.5
    supported_languages: tuple[str, ...] = MINI_SUPPORTED_LANGUAGES

    voice_models: Optional[Mapping[str, str]] = MINI_VOICE_MODELS
    default_voice: Optional[str] = TTS_DEFAULT_VOICE

    def __init__(
        self,
        log: Callable[[str, str], None],
        fatal: Optional[Callable[[], None]] = None,
        quantize: bool = True,
    ) -> None:
        super().__init__(log=log, fatal=fatal, quantize=quantize)
        self._validate_refs()
        self._voice_states: dict[str, MiniPromptState] = {}
        self._audio_cpp_reference_paths: dict[str, Path] = {}
        self._generated_config_path: Optional[Path] = None
        self._loaded_language: Optional[str] = None

    @staticmethod
    def _get_default_loader() -> Optional[CEVoiceLoader]:
        """Return the active CEVOICE/CECHAR loader for the Mini backend module."""
        return default_loader()

    def _validate_refs(self) -> None:
        """Validate Mini reference audio files from the active CEVOICE/CECHAR pack."""
        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            return
        loader, voice_names = compatible_bundle
        for name in voice_names:
            loader.materialize(name, "wav")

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
        """Resolve a voice from the active pack to the shared Mini model.

        Args:
            voice: The voice name to resolve.

        Returns:
            str: A resolved model name for this voice.
        """
        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            return self.default_model_id
        _, voice_names = compatible_bundle
        custom_assert(
            voice in voice_names,
            ValueError(f"{self.name} cannot resolve a model for voice '{voice}'"),
        )
        assert voice in voice_names
        return self.default_model_id

    def model_contract(self, model_id: str, **kwargs: RuntimeValue) -> ModelContract:
        """Return the Pocket TTS contract for the requested language variant."""
        language = cast(Optional[str], kwargs.get("lang", kwargs.get("language", "en")))
        return resolve_model_contract(
            self.name,
            model_id,
            variant=self._resolve_language_name(language),
        )

    def resolve_generation_language(self, lang: Optional[str]) -> str:
        """Normalize a requested language to one of Pocket TTS's supported variants.

        Args:
            lang: The language identifier for differentiating models by language.

        Returns:
            str: A language-specific model identifier, or ``"en"`` if no match was found.
        """
        alias_to_code = MINI_LANGUAGE_ALIASES
        fallback = MINI_DEFAULT_LANGUAGE

        if not lang:
            return fallback

        normalized = lang.strip().lower().replace("_", "-")
        if not normalized or normalized == "auto":
            return fallback

        if normalized in alias_to_code:
            return alias_to_code[normalized]

        if normalized in self.supported_languages:
            return normalized

        if "-" in normalized:
            base = normalized.split("-", 1)[0]
            if base in self.supported_languages:
                return base

        return fallback

    def _resolve_language_name(self, lang: Optional[str] = "en") -> str:
        """Return the Pocket TTS language variant expected for this backend."""
        return MINI_LANGUAGE_MODEL_VARIANTS[self.resolve_generation_language(lang)]

    def _resolve_snapshot_language_dir(
        self, snapshot_path: str, lang: str = "en"
    ) -> Path:
        """Return the model language directory from a local Pocket TTS snapshot."""
        language_name = self._resolve_language_name(lang)
        languages_dir = Path(snapshot_path) / "languages"
        candidates = [languages_dir / language_name]
        candidates.extend(sorted(languages_dir.glob(f"{language_name}_*")))
        for language_dir in candidates:
            if language_dir.is_dir():
                return language_dir

        if not languages_dir.is_dir():
            raise FileNotFoundError(
                "invalid Pocket TTS snapshot: languages directory not found"
            )
        available = ", ".join(sorted(path.name for path in languages_dir.iterdir()))
        raise FileNotFoundError(
            f"invalid Pocket TTS snapshot: languages/{language_name} not found"
            + (f" (available: {available})" if available else "")
        )

    def _resolve_template_config_path(
        self, lang: str = "en", language_variant: Optional[str] = None
    ) -> Path:
        """Return the best matching Pocket TTS template config for one language."""
        from pocket_tts.utils.config import CONFIGS_DIR

        language_code = self.resolve_generation_language(lang)
        language_name = self._resolve_language_name(lang)
        if language_variant is not None and language_variant != language_name:
            variant_path = CONFIGS_DIR / f"{language_variant}.yaml"
            if variant_path.is_file():
                return variant_path
            if language_variant.endswith("_24l"):
                raise FileNotFoundError(
                    f"invalid Pocket TTS snapshot: template config for {language_variant} not found"
                )

        candidates = (
            CONFIGS_DIR / f"{language_name}.yaml",
            CONFIGS_DIR / f"{language_code}.yaml",
        )
        for template_path in candidates:
            if template_path.is_file():
                return template_path

        prefixed_matches = sorted(CONFIGS_DIR.glob(f"{language_name}_*.yaml"))
        if prefixed_matches:
            return prefixed_matches[0]

        code_matches = sorted(CONFIGS_DIR.glob(f"{language_code}_*.yaml"))
        if code_matches:
            return code_matches[0]

        raise FileNotFoundError(
            f"invalid Pocket TTS snapshot: template config for {language_name} not found"
        )

    resolve_language_name = _resolve_language_name
    resolve_snapshot_language_dir = _resolve_snapshot_language_dir
    resolve_template_config_path = _resolve_template_config_path

    def _build_generated_config_path(
        self, snapshot_path: str, lang: str = "en"
    ) -> Path:
        """Create a temporary Pocket TTS YAML config targeting the snapshot files."""
        language_name = self._resolve_language_name(lang)
        language_dir = self._resolve_snapshot_language_dir(snapshot_path, lang)
        template_path = self._resolve_template_config_path(lang, language_dir.name)
        model_path = language_dir / "model.safetensors"
        tokenizer_json_path = language_dir / "tokenizer.json"
        tokenizer_model_path = language_dir / "tokenizer.model"
        if tokenizer_json_path.is_file():
            tokenizer_path = tokenizer_json_path
            tokenizer_kind = "tokenizers"
        else:
            tokenizer_path = tokenizer_model_path
            tokenizer_kind = "sentencepiece"

        if not model_path.exists():
            raise FileNotFoundError(
                f"invalid Pocket TTS snapshot: {model_path.relative_to(snapshot_path)} not found"
            )
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"invalid Pocket TTS snapshot: {tokenizer_path.relative_to(snapshot_path)} not found"
            )

        with open(template_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        config["weights_path"] = str(model_path)
        config["weights_path_without_voice_cloning"] = str(model_path)
        lookup_table = config["flow_lm"]["lookup_table"]
        lookup_table["tokenizer"] = tokenizer_kind
        lookup_table["tokenizer_path"] = str(tokenizer_path)

        temp_dir = Path(
            tempfile.mkdtemp(
                prefix="celune-pocket-tts-",
                dir=str(temp_data_dir(create=True)),
            )
        )
        generated_path = temp_dir / f"{language_name}-{Path(snapshot_path).name}.yaml"
        with open(generated_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        return generated_path

    def _reference_voice_path(self, voice: str) -> Path:
        """Return the active reference WAV path for a Celune voice."""
        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            raise ValueError(f"{self.name} requires a compatible CEVOICE/CECHAR pack")
        loader, _ = compatible_bundle
        return loader.materialize(voice, "wav")

    def _audio_cpp_reference_path(self, voice: str) -> Path:
        """Prepare a reference WAV with native Pocket TTS pause handling."""
        from pocket_tts.data.audio import audio_read
        from pocket_tts.data.audio_utils import end_on_pause, convert_audio

        cached_path = self._audio_cpp_reference_paths.get(voice)
        if cached_path is not None and cached_path.is_file():
            return cached_path

        reference_path = self._truncate_reference(self._reference_voice_path(voice))
        audio, source_sample_rate = audio_read(reference_path)
        conditioning_audio = convert_audio(audio, source_sample_rate, 24_000, 1)
        conditioning_audio = end_on_pause(conditioning_audio, 24_000)
        audio_array = np.asarray(
            conditioning_audio.squeeze(0).detach().cpu().numpy(), dtype=np.float32
        )

        with tempfile.NamedTemporaryFile(
            prefix="celune-pocket-reference-",
            suffix=".wav",
            dir=str(temp_data_dir(create=True)),
            delete=False,
        ) as temporary_file:
            prepared_path = Path(temporary_file.name)
        try:
            sf.write(prepared_path, audio_array, 24_000, subtype="FLOAT")
        except Exception:
            with contextlib.suppress(OSError):
                prepared_path.unlink(missing_ok=True)
            raise

        self._audio_cpp_reference_paths[voice] = prepared_path
        return prepared_path

    def _get_voice_state(self, model: MiniModel, voice: str) -> MiniPromptState:
        """Return a cached Pocket TTS voice state for the selected voice."""
        if voice in self._voice_states:
            return self._voice_states[voice]

        try:
            voice_path = self._reference_voice_path(voice)
        except KeyError as e:
            raise ValueError(
                f"unknown voice '{voice}' for backend '{self.name}'"
            ) from e

        voice_state = model.get_state_for_audio_prompt(
            str(self._truncate_reference(voice_path))
        )
        self._voice_states[voice] = voice_state
        return voice_state

    def model_is_available_locally(
        self, model: str, lang: Optional[str] = "en"
    ) -> tuple[bool, Optional[str]]:
        """Check if a Pocket TTS model snapshot is already available locally.

        Args:
            model: The model ID to validate.
            lang: The language identifier for differentiating models by language.

        Returns:
            tuple[bool, Optional[str]]: Whether a model by this ID is available, and any applicable path.
        """
        model_name = self._resolve_language_name(lang)

        for tokenizer_filename in ("tokenizer.json", "tokenizer.model"):
            available, snapshot_path = cached_hf_snapshot_path(
                model,
                [
                    f"languages/{model_name}*/model.safetensors",
                    f"languages/{model_name}*/{tokenizer_filename}",
                ],
            )
            if available:
                return available, snapshot_path
        return False, None

    def should_reload_for_language(self, lang: Optional[str]) -> bool:
        """Return whether the loaded Pocket TTS language differs from ``lang``.

        Args:
            lang: The language identifier for differentiating models by language.

        Returns:
            bool: Whether Celune should reload a new Pocket TTS language model.
        """
        return self.model is None or (
            self.resolve_generation_language(lang) != self._loaded_language
        )

    def preload_models(self) -> None:
        """Prepare audio.cpp, or fall back before downloading native weights."""
        if self.effective_inference_mode != "audio_cpp":
            super().preload_models()
            return
        from ...registry.consent import require_model_consent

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

    def load_model(
        self, model_id: str, **kwargs: BackendArgumentValue
    ) -> Union[TTSModel, AudioCppRuntime]:
        """Load the configured Pocket TTS model snapshot.

        Args:
            model_id: The Pocket TTS model ID to load.
            **kwargs: Additional keyword arguments to use while loading the model.

        Returns:
            Union[TTSModel, AudioCppRuntime]: A loaded native or GGUF model.
        """
        requested_language = self.resolve_generation_language(
            cast(Optional[str], kwargs.pop("lang", kwargs.pop("language", None)))
        )
        require_model_consent(model_id)
        if self.effective_inference_mode == "audio_cpp":
            artifact = audio_cpp_model_artifact(
                self.name,
                model_id,
                quantize=self.quantization_requested,
                language=requested_language,
            )
            if artifact is None:
                self.fallback_audio_cpp_to_native(
                    RuntimeError(
                        f"audio.cpp has no verified Pocket TTS package for language "
                        f"'{requested_language}'"
                    )
                )
            else:
                try:
                    runtime = load_audio_cpp_tts_model(
                        artifact,
                        backend_id=self.name,
                        sample_rate=24_000,
                        torch_root=Path(torch.__file__).resolve().parent,
                        device=torch.cuda.current_device(),
                        load_options={
                            "language": MINI_LANGUAGE_MODEL_VARIANTS[requested_language]
                        },
                        log=self.log,
                        report_progress=self.report_progress,
                    )
                except Exception as error:
                    self.fallback_audio_cpp_to_native(error)
                else:
                    self.quantization_attempted = self.quantization_requested
                    self.quantization_active = artifact.quantization == "Q8_0"
                    self._loaded_language = requested_language
                    self._voice_states.clear()
                    self.model = runtime
                    return runtime

        return self._load_native_model(model_id, requested_language)

    def _load_native_model(
        self,
        model_id: str,
        requested_language: str,
    ) -> TTSModel:
        """Load the verified native Pocket TTS snapshot for one language."""
        metadata: ModelMetadata = require_model_consent(model_id)
        available, snapshot_path = self.model_is_available_locally(
            model_id, requested_language
        )
        if not available or snapshot_path is None:
            self.log(string("tts.model_download_start"), "info")
            with huggingface_progress(self.report_progress):
                snapshot_path = snapshot_download(
                    repo_id=model_id,
                    revision=metadata.revision,
                    cache_dir=str(huggingface_hub_cache_dir(create=True)),
                )

        generated_config_path = self._build_generated_config_path(
            snapshot_path, requested_language
        )
        self._generated_config_path = generated_config_path
        try:
            load_model_parameters = inspect.signature(TTSModel.load_model).parameters
            if "sampler_decode_steps" in load_model_parameters:
                native_model = TTSModel.load_model(
                    config=generated_config_path, temp=0.15, sampler_decode_steps=2
                )
            else:
                native_model = TTSModel.load_model(
                    config=generated_config_path, temp=0.15, lsd_decode_steps=2
                )
            self.model = native_model
            native_model = cast(
                TTSModel,
                self.apply_runtime_quantization(
                    native_model,
                    model_id,
                    lang=requested_language,
                ),
            )
            self.model = native_model
        except Exception:
            self.unload_model(release_cuda_cache=False)
            raise
        self._loaded_language = requested_language
        self._voice_states.clear()
        return native_model

    def unload_model(self, release_cuda_cache: bool = True) -> None:
        """Release the loaded model and cached voice states.

        Args:
            release_cuda_cache: Whether to synchronize CUDA and release cached accelerator blocks.
        """
        generated_config_path = self._generated_config_path
        self._voice_states.clear()
        for reference_path in self._audio_cpp_reference_paths.values():
            with contextlib.suppress(OSError):
                reference_path.unlink(missing_ok=True)
        self._audio_cpp_reference_paths.clear()
        self._generated_config_path = None
        self._loaded_language = None
        if generated_config_path is not None:
            with contextlib.suppress(OSError):
                generated_config_path.unlink(missing_ok=True)
                generated_config_path.parent.rmdir()
        super().unload_model(release_cuda_cache=release_cuda_cache)

    def generate_stream(
        self, model: Union[TTSModel, AudioCppRuntime], **kwargs: BackendArgumentValue
    ) -> Iterator[BackendGeneration]:
        """Generate Celune-compatible audio chunks from Pocket TTS.

        Args:
            model: The model to perform inference with.
            **kwargs: Keyword arguments to use for generation.

        Raises:
            ValueError: Received an empty input to be generated.
        """
        if isinstance(model, AudioCppRuntime):
            yield from self._generate_audio_cpp_stream(model, kwargs)
            return

        text = _pop_backend_string(kwargs, "text")
        if text is None or not text.strip():
            raise ValueError("expected text to say")

        voice = _pop_backend_string(kwargs, "voice", self.default_voice)
        if voice is None:
            raise ValueError("expected a voice")
        kwargs.pop("instruct", None)
        kwargs.pop("language", None)
        chunk_size = _pop_backend_integer(kwargs, "chunk_size", 1)

        self._apply_seed()
        mini_model = cast(MiniModel, model)
        voice_state = self._get_voice_state(mini_model, voice)
        chunks_per_batch = max(1, round(chunk_size * self.chunk_rate))

        batch: AudioChunks = []
        pending_audio: Optional[AudioChunk] = None
        pending_steps = 0
        chunk_index = 0
        total_steps = 0
        first_chunk_time: Optional[float] = None

        for chunk in mini_model.generate_audio_stream(voice_state, text):
            chunk_array = chunk.detach().cpu().float().numpy()
            if pending_audio is not None:
                total_steps += pending_steps
                if first_chunk_time is None:
                    first_chunk_time = time.monotonic()
                yield (
                    pending_audio,
                    mini_model.sample_rate,
                    {
                        "backend": self.name,
                        "chunk_index": chunk_index,
                        "chunk_steps": pending_steps,
                        "total_steps_so_far": total_steps,
                        "first_chunk_time": first_chunk_time,
                        "is_final": False,
                    },
                )
                chunk_index += 1
                pending_audio = None
                pending_steps = 0

            batch.append(chunk_array)

            if len(batch) < chunks_per_batch:
                continue

            pending_audio = np.concatenate(batch)
            pending_steps = len(batch)
            batch.clear()

        if batch:
            if pending_audio is not None:
                total_steps += pending_steps
                if first_chunk_time is None:
                    first_chunk_time = time.monotonic()
                yield (
                    pending_audio,
                    mini_model.sample_rate,
                    {
                        "backend": self.name,
                        "chunk_index": chunk_index,
                        "chunk_steps": pending_steps,
                        "total_steps_so_far": total_steps,
                        "first_chunk_time": first_chunk_time,
                        "is_final": False,
                    },
                )
                chunk_index += 1

            total_steps += len(batch)
            if first_chunk_time is None:
                first_chunk_time = time.monotonic()
            yield (
                np.concatenate(batch),
                mini_model.sample_rate,
                {
                    "backend": self.name,
                    "chunk_index": chunk_index,
                    "chunk_steps": len(batch),
                    "total_steps_so_far": total_steps,
                    "first_chunk_time": first_chunk_time,
                    "is_final": True,
                },
            )

        elif pending_audio is not None:
            total_steps += pending_steps
            if first_chunk_time is None:
                first_chunk_time = time.monotonic()
            yield (
                pending_audio,
                mini_model.sample_rate,
                {
                    "backend": self.name,
                    "chunk_index": chunk_index,
                    "chunk_steps": pending_steps,
                    "total_steps_so_far": total_steps,
                    "first_chunk_time": first_chunk_time,
                    "is_final": True,
                },
            )

    def _generate_audio_cpp_stream(
        self,
        model: AudioCppRuntime,
        kwargs: dict[str, BackendArgumentValue],
    ) -> Iterator[BackendGeneration]:
        """Stream Pocket TTS GGUF audio using the active CEVOICE reference."""
        text = kwargs.pop("text", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected text to say")
        voice = kwargs.pop("voice", self.default_voice)
        if not isinstance(voice, str):
            voice = self.default_voice or TTS_DEFAULT_VOICE
        reference_path = self._audio_cpp_reference_path(voice)
        self._apply_seed()
        temperature_value = kwargs.pop("temperature", 0.15)
        if not isinstance(temperature_value, (int, float)) or isinstance(
            temperature_value, bool
        ):
            raise TypeError("temperature must be numeric")
        request_body: JSON = {
            "model": model.server_model_id,
            "input": text,
            "voice_ref": reference_path.resolve().as_posix(),
            "response_format": "pcm",
            "stream_format": "sse",
            "options": {
                "temperature": float(temperature_value),
                "seed": self.current_seed or 0,
            },
        }
        yield from model.stream_speech(request_body)
