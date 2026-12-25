# SPDX-License-Identifier: Apache-2.0
"""Shared Persona runtime helpers for Celune-managed generation."""

from __future__ import annotations

import contextlib
import copy
import gc
import logging
import os
import threading
from typing import TYPE_CHECKING, Union, Optional, cast
from collections.abc import Mapping, Callable, Sequence, Generator

import torch
from transformers.cache_utils import Cache
from transformers.configuration_utils import PreTrainedConfig
from transformers.tokenization_utils_base import BatchEncoding
from transformers import (
    AutoConfig,
    GenerationConfig,
    AutoTokenizer,
    AutoProcessor,
    AutoModelForCausalLM,
    StoppingCriteria,
    BitsAndBytesConfig,
    StoppingCriteriaList,
    Qwen3VLForConditionalGeneration,
)

from ..typing.common import JSONSerializable
from .capabilities import PersonaCapabilities
from .quantization import quantize_raon_per_layer_table
from ..exceptions import ModelConsentRequired
from ..utils import normalize_special_characters
from ..modeling import create_quantized_kv_cache
from ..registry.llm import PERSONA_DEFAULT_MODEL_ID
from ..registry.consent import (
    is_pinned_model_revision,
    require_model_consent,
)
from ..dataclasses.persona import ChatMessage, GenerateRequest, GenerateResponse
from ..vram import resolve_vram_preset, is_cuda_out_of_memory, release_cuda_after_oom
from ..constants import (
    N_A_STR,
    PERSONA_CONTEXT_SPACE,
)
from ..typing.persona import (
    Role,
    ContentItem,
    VisionInput,
    PersonaModel,
    VideoMetadata,
    MessageContent,
    TextContentItem,
    ImageContentItem,
    PersonaProcessor,
    PersonaTokenizer,
    VideoContentItem,
    ChatMessagePayload,
    ChatTemplateRenderer,
    VisionProcessorOutput,
    ModelGenerateKwargValue,
)

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .gguf import LlamaCppPersonaRuntime


def _quantize_kv_cache_enabled(
    config: Optional[Mapping[str, JSONSerializable]],
) -> bool:
    """Return whether Persona cache quantization is enabled by configuration."""
    if config is None:
        return True
    value = config.get("quantize_kv_cache")
    return value is not False


class _PersonaCancellationCriteria(StoppingCriteria):
    """Stop Hugging Face generation when Celune requests shutdown."""

    def __init__(self, cancellation_event: threading.Event) -> None:
        self._cancellation_event = cancellation_event

    def __call__(
        self,
        input_ids: torch.Tensor,
        scores: torch.Tensor,
        **kwargs: ModelGenerateKwargValue,
    ) -> torch.Tensor:
        """Return one stop flag per sequence in the current generation batch."""
        _ = (scores, kwargs)
        return torch.full(
            (input_ids.shape[0],),
            self._cancellation_event.is_set(),
            dtype=torch.bool,
            device=input_ids.device,
        )


def _render_chat_prompt(
    renderer: Union[ChatTemplateRenderer, PersonaTokenizer],
    messages: Sequence[ChatMessagePayload],
) -> str:
    """Render chat messages into one prompt string."""
    apply_chat_template = getattr(renderer, "apply_chat_template", None)
    if callable(apply_chat_template):
        rendered = cast(ChatTemplateRenderer, renderer).apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if isinstance(rendered, str):
            return rendered

    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip() or "user"
        content = message.get("content")
        if isinstance(content, list):
            rendered_items: list[str] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                raw_text = item.get("text")
                if item.get("type") == "text" and isinstance(raw_text, str):
                    text = raw_text.strip()
                    if text:
                        rendered_items.append(text)
            rendered_content = "\n".join(rendered_items)
        elif isinstance(content, str):
            rendered_content = content.strip()
        else:
            rendered_content = ""

        if rendered_content:
            parts.append(f"{role.title()}: {rendered_content}")

    parts.append("Assistant:")
    return "\n\n".join(parts)


def _payload_from_message(message: ChatMessage) -> ChatMessagePayload:
    """Convert one runtime chat message into the serialized payload shape."""
    return ChatMessagePayload(role=message.role, content=message.content)


def _model_supports_emotion_probes(model: PersonaModel) -> bool:
    """Return whether a loaded text model exposes a usable hidden-state shape."""
    model_config = getattr(model, "config", None)
    hidden_size = getattr(model_config, "hidden_size", None)
    if hidden_size is None:
        text_config = getattr(model_config, "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None)
    return isinstance(hidden_size, int) and hidden_size > 0


def _load_persona_model_safely(loader: Callable[[], PersonaModel]) -> PersonaModel:
    """Release temporary CUDA allocations when Persona loading runs out of memory."""
    try:
        return loader()
    except Exception as error:
        if is_cuda_out_of_memory(error):
            release_cuda_after_oom()
        raise


class PersonaBackend:
    """Character-agnostic backend for Persona generation."""

    def __init__(self) -> None:
        self.model_id = ""
        self.quantization = ""
        self.processor: Optional[PersonaProcessor] = None
        self.tokenizer: Optional[PersonaTokenizer] = None
        self.model: Optional[PersonaModel] = None
        self.supports_vision = False
        self.supports_emotion_probes = False
        self.model_type = ""
        self._generation_cancelled = threading.Event()

    @property
    def generation_cancelled(self) -> threading.Event:
        """Property for canceled generations."""
        return self._generation_cancelled

    def interrupt_generation(self) -> None:
        """Request cancellation of the current model generation."""
        self._generation_cancelled.set()

    def reset_generation_cancellation(self) -> None:
        """Allow a new generation after a previous cancellation request."""
        self._generation_cancelled.clear()

    def load(self, model_id: str, quantization: str) -> None:
        """Load the requested model, quantized by default.

        Args:
            model_id: The model ID to load.
            quantization: The requested quantization mode to use.

        Raises:
            TypeError: Raised when the loaded processor or model has an unsupported type.
            RuntimeError: Raised when the requested Persona model cannot be loaded.
            ValueError: Quantization was requested when CUDA wasn't available.
        """
        if (
            self.model is not None
            and self.model_id == model_id
            and self.quantization == quantization
        ):
            return

        metadata = require_model_consent(model_id)
        load_revision = metadata.revision
        trust_remote_code = is_pinned_model_revision(model_id, load_revision)
        self.unload()
        config = AutoConfig.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
            revision=load_revision,
        )
        model_type = getattr(config, "model_type", N_A_STR)
        if model_type not in {"qwen3_vl", "raon1_nano"}:
            raise TypeError(f"unsupported Persona model type: {model_type}")

        supports_vision = model_type == "qwen3_vl"
        model_class = (
            Qwen3VLForConditionalGeneration if supports_vision else AutoModelForCausalLM
        )
        load_model = cast(Callable[..., PersonaModel], model_class.from_pretrained)
        normalized = quantization.casefold()
        if normalized in {"4bit", "nf4", "bnb4", "bitsandbytes-4bit"}:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA support required to quantize Persona")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model = _load_persona_model_safely(
                lambda: load_model(
                    model_id,
                    trust_remote_code=trust_remote_code,
                    revision=load_revision,
                    device_map="auto",
                    quantization_config=quantization_config,
                )
            )
        elif normalized in {"8bit", "bnb8", "bitsandbytes-8bit"}:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA support required to quantize Persona")
            model = _load_persona_model_safely(
                lambda: load_model(
                    model_id,
                    trust_remote_code=trust_remote_code,
                    revision=load_revision,
                    device_map="auto",
                    quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                )
            )
        elif normalized in {"none", "false", "off", "disabled"}:
            model = _load_persona_model_safely(
                lambda: load_model(
                    model_id,
                    trust_remote_code=trust_remote_code,
                    revision=load_revision,
                    device_map="auto",
                    dtype=torch.bfloat16,
                )
            )
        else:
            raise ValueError(f"unsupported Persona quantization mode: {quantization}")

        if model_type == "raon1_nano":
            table_bits = (
                4
                if normalized in {"4bit", "nf4", "bnb4", "bitsandbytes-4bit"}
                else 8
                if normalized in {"8bit", "bnb8", "bitsandbytes-8bit"}
                else None
            )
            if table_bits is not None:
                try:
                    quantize_raon_per_layer_table(
                        cast(torch.nn.Module, model),
                        table_bits,
                    )
                except (RuntimeError, TypeError, ValueError) as error:
                    _LOGGER.warning(
                        "Could not quantize Raon PLE table, retaining native weights: %s",
                        error,
                    )

        processor: Optional[PersonaProcessor] = None
        if supports_vision:
            try:
                processor = cast(
                    PersonaProcessor,
                    AutoProcessor.from_pretrained(
                        model_id,
                        trust_remote_code=trust_remote_code,
                        revision=load_revision,
                    ),
                )
            except Exception as exc:
                raise ValueError(
                    f"Persona processor failed to load for model '{model_id}'"
                ) from exc

        tokenizer = processor.tokenizer if processor is not None else None
        if tokenizer is None:
            tokenizer = cast(
                PersonaTokenizer,
                AutoTokenizer.from_pretrained(
                    model_id,
                    trust_remote_code=trust_remote_code,
                    revision=load_revision,
                ),
            )

        model.eval()
        self.processor = processor
        self.tokenizer = tokenizer
        self.model = model
        self.model_id = model_id
        self.quantization = quantization
        self.supports_vision = supports_vision
        self.supports_emotion_probes = (
            model_type != "raon1_nano" and _model_supports_emotion_probes(model)
        )
        self.model_type = model_type

    def unload(self) -> None:
        """Unload the active Persona model and related processor state."""
        self.processor = None
        self.tokenizer = None
        self.model = None
        self.model_id = ""
        self.quantization = ""
        self.supports_vision = False
        self.supports_emotion_probes = False
        self.model_type = ""
        gc.collect()

    def emotion_backend(self) -> Optional[tuple[PersonaTokenizer, PersonaModel]]:
        """Return the loaded VLM components used for emotion probing."""
        if (
            self.tokenizer is None
            or self.model is None
            or not self.supports_emotion_probes
        ):
            return None
        return self.tokenizer, self.model

    def capabilities(self) -> PersonaCapabilities:
        """Return the capabilities of the loaded Persona architecture."""
        loaded = self.tokenizer is not None and self.model is not None
        multimodal = loaded and self.processor_supports_vision()
        return PersonaCapabilities(
            text=True,
            vision=multimodal,
            image_uploads=multimodal,
            emotion_probes=loaded and self.supports_emotion_probes,
        )

    def processor_supports_vision(self) -> bool:
        """Return whether the loaded processor can accept multimodal content."""
        processor = self.processor
        if processor is None:
            return False
        return self.supports_vision or _processor_supports_vision(processor)

    def generate(
        self,
        request: GenerateRequest,
        *,
        quantize_kv_cache: bool = True,
    ) -> GenerateResponse:
        """Generate a persona-formatted response.

        Args:
            request: The request to be processed by Persona.
            quantize_kv_cache: Whether to use the selected INT8 or FP8 cache on
                supported CUDA devices.

        Returns:
            GenerateResponse: A response generated from Persona.

        Raises:
            ValueError: Persona request has no message or Persona was not loaded while the caller wanted to use it.
        """
        messages = request.messages or _messages_from_legacy_fields(request)
        if not messages:
            raise ValueError("Persona request has no messages")
        model = self.model
        tokenizer = self.tokenizer
        if model is None or tokenizer is None:
            raise ValueError("Persona backend is not loaded")

        message_dicts = [_payload_from_message(message) for message in messages]
        generation_cache: Optional[Cache] = None
        generation_kwargs: dict[str, ModelGenerateKwargValue] = {}
        try:
            output_reserve = min(
                max(0, request.max_new_tokens),
                request.context_space - 1,
            )
            input_context_space = max(1, request.context_space - output_reserve)
            inputs = self._build_inputs(message_dicts, input_context_space)
            model_inputs = {
                key: cast(torch.Tensor, value) for key, value in dict(inputs).items()
            }
            input_ids = model_inputs.get("input_ids")
            if not isinstance(input_ids, torch.Tensor):
                raise TypeError("Persona input encoding did not produce input IDs")
            input_length = input_ids.shape[1]
            available_output_tokens = request.context_space - input_length
            max_new_tokens = min(request.max_new_tokens, available_output_tokens)
            if max_new_tokens <= 0:
                raise ValueError("Persona prompt leaves no room for a response")
            model_config = getattr(model, "config", None)
            if (
                self.model_type != "raon1_nano"
                and isinstance(input_ids, torch.Tensor)
                and isinstance(model_config, PreTrainedConfig)
            ):
                with contextlib.suppress(RuntimeError, TypeError, ValueError):
                    generation_cache = create_quantized_kv_cache(
                        config=model_config,
                        device=input_ids.device,
                        enabled=quantize_kv_cache,
                    )

            generation_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [_PersonaCancellationCriteria(self._generation_cancelled)]
            )
            if generation_cache is not None:
                generation_kwargs["past_key_values"] = generation_cache
            elif self.model_type != "raon1_nano":
                generation_kwargs["cache_implementation"] = "dynamic"
            if self.model_type == "raon1_nano":
                generation_kwargs["presence_penalty"] = 1.5

            generation_config = getattr(model, "generation_config", None)
            if isinstance(generation_config, GenerationConfig):
                generation_config = copy.deepcopy(generation_config)
                generation_config.max_new_tokens = max_new_tokens
                generation_config.do_sample = request.temperature > 0
                generation_config.temperature = request.temperature
                generation_config.top_p = request.top_p
                generation_config.repetition_penalty = request.repetition_penalty
                if tokenizer.eos_token_id is not None:
                    generation_config.pad_token_id = tokenizer.eos_token_id
                generation_kwargs["generation_config"] = generation_config
            else:
                generation_kwargs["max_new_tokens"] = max_new_tokens
                generation_kwargs["do_sample"] = request.temperature > 0
                generation_kwargs["temperature"] = request.temperature
                generation_kwargs["top_p"] = request.top_p
                generation_kwargs["repetition_penalty"] = request.repetition_penalty
                if tokenizer.eos_token_id is not None:
                    generation_kwargs["pad_token_id"] = tokenizer.eos_token_id

            with torch.inference_mode():
                try:
                    output_ids = model.generate(
                        **model_inputs,
                        **generation_kwargs,
                    )
                except Exception as error:
                    if is_cuda_out_of_memory(error):
                        raise
                    if generation_cache is None:
                        raise
                    _LOGGER.debug(
                        "Persona quantized KV cache failed, retrying dynamic cache",
                        exc_info=True,
                    )
                    # Release the failed quantized cache before allocating the fallback.
                    generation_cache = None
                    generation_kwargs.pop("past_key_values", None)
                    if self.model_type != "raon1_nano":
                        generation_kwargs["cache_implementation"] = "dynamic"
                    output_ids = model.generate(
                        **model_inputs,
                        **generation_kwargs,
                    )

            new_ids = output_ids[0, input_length : input_length + max_new_tokens]
            text = normalize_special_characters(
                tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            )
            return GenerateResponse(
                text=text,
                response=text,
                model=self.model_id,
                quantization=self.quantization,
                prompt_tokens=input_length,
                completion_tokens=new_ids.shape[0],
            )
        finally:
            # Drop tensor references before collection to release model memory.
            new_ids = None
            output_ids = None
            model_inputs = None
            inputs = None
            generation_cache = None
            generation_kwargs.clear()
            gc.collect()
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize()
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

    def _build_inputs(
        self,
        messages: Sequence[ChatMessagePayload],
        context_space: int = PERSONA_CONTEXT_SPACE,
    ) -> BatchEncoding:
        """Build bounded model inputs, including optional image and video content."""
        model = self.model
        if model is None:
            raise ValueError("Persona backend is not loaded")

        if _messages_have_vision(messages):
            if not self.capabilities().vision:
                raise ValueError(
                    "Persona's active architecture does not support vision input"
                )
            processor = self.processor
            if processor is None:
                raise ValueError(
                    "Persona backend for the current model does not support vision input"
                )
            try:
                from qwen_vl_utils import process_vision_info
            except ImportError as exc:
                if _processor_supports_native_vision(processor):
                    encoded = cast(
                        ChatTemplateRenderer,
                        processor,
                    ).apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                        truncation=True,
                        max_length=context_space,
                    )
                    return cast(BatchEncoding, encoded).to(model.device)
                raise ValueError(
                    "Persona vision requests require qwen-vl-utils or native "
                    "Qwen VL processor support in the Persona environment"
                ) from exc

            prompt = _render_chat_prompt(processor, messages)
            vision_messages = list(messages)
            vision_info = cast(
                VisionProcessorOutput,
                process_vision_info(
                    cast(
                        list[
                            dict[
                                str,
                                Union[
                                    TextContentItem, ImageContentItem, VideoContentItem
                                ],
                            ]
                        ],
                        vision_messages,
                    ),
                    return_video_kwargs=True,
                    return_video_metadata=True,
                ),
            )
            image_inputs, video_inputs, video_kwargs = vision_info
            processed_video_inputs: Optional[list[VisionInput]] = None
            video_metadata: Optional[list[VideoMetadata]] = None
            if video_inputs:
                raw_video_inputs, raw_video_metadata = zip(*video_inputs)
                processed_video_inputs = list(raw_video_inputs)
                video_metadata = list(raw_video_metadata)

            return processor(
                text=prompt,
                images=image_inputs,
                videos=processed_video_inputs,
                video_metadata=video_metadata,
                return_tensors="pt",
                truncation=True,
                max_length=context_space,
                **video_kwargs,
            ).to(model.device)

        tokenizer = self.tokenizer
        if tokenizer is None:
            raise ValueError("Persona backend is not loaded")
        renderer: Union[ChatTemplateRenderer, PersonaTokenizer] = (
            self.processor if self.processor is not None else tokenizer
        )
        prompt = _render_chat_prompt(renderer, messages)
        return tokenizer(
            text=prompt,
            return_tensors="pt",
            truncation=True,
            max_length=context_space,
        ).to(model.device)

    build_inputs = _build_inputs


class PersonaRuntime:
    """Lazy Persona model runtime owned by the Celune process."""

    def __init__(
        self,
        config: Optional[Mapping[str, JSONSerializable]] = None,
        log: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.backend = PersonaBackend()
        self.config = config
        self._log_callback = log
        self.lock = threading.Lock()
        self.requested_runtime = self._inference_mode()
        self.effective_runtime = "native"
        self._gguf_runtime: Optional[LlamaCppPersonaRuntime] = None
        self._loaded_identity: Optional[tuple[str, str, str]] = None
        self._failed_identity: Optional[tuple[str, str, str]] = None
        self._failed_message = ""

    @property
    def model_id(self) -> str:
        """Return the currently loaded model identifier.

        Returns:
            str: The currently loaded Persona model ID, Qwen/Qwen2.5-VL-3B-Instruct or a derivative.
        """
        if self.effective_runtime == "gguf" and self._gguf_runtime is not None:
            return self._gguf_runtime.model_id
        return self.backend.model_id

    @property
    def quantization(self) -> str:
        """Return the currently loaded quantization mode.

        Returns:
            str: The Persona quantization mode currently in use.
        """
        if self.effective_runtime == "gguf" and self._gguf_runtime is not None:
            return self._gguf_runtime.quantization
        return self.backend.quantization

    def load(self, model_id: str, quantization: str) -> None:
        """Explicitly load the Persona backend with the requested model.

        Args:
            model_id: The model ID to load.
            quantization: The quantization mode to use.
        """
        quantization = self._allowed_quantization(quantization)
        with self.lock:
            self._failed_identity = None
            self._failed_message = ""
            self._load_runtime(model_id, quantization)

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate a persona-formatted response.

        Args:
            request: The request to be processed by Persona.

        Returns:
            GenerateResponse: A generated Persona response.
        """
        model_id = (
            request.model or os.getenv("PERSONA_MODEL") or PERSONA_DEFAULT_MODEL_ID
        )
        quantization = (
            request.quantization
            or os.getenv("PERSONA_QUANTIZATION")
            or ("4bit" if request.quantized else "none")
        )
        quantization = self._allowed_quantization(quantization)
        with self.lock:
            self.backend.reset_generation_cancellation()
            self._load_runtime(model_id, quantization)
            if self.effective_runtime == "gguf" and self._gguf_runtime is not None:
                return self._gguf_runtime.generate(request)
            return self.backend.generate(
                request,
                quantize_kv_cache=_quantize_kv_cache_enabled(self.config),
            )

    def interrupt(self) -> None:
        """Request cancellation of an active Persona generation."""
        self.backend.interrupt_generation()
        runtime = self._gguf_runtime
        if runtime is not None:
            runtime.interrupt()

    def close(self) -> None:
        """Unload the active Persona backend state."""
        with self._close_lock() as acquired:
            self._close_gguf_runtime()
            if acquired:
                self.backend.unload()
            self.effective_runtime = "native"
            self._loaded_identity = None
            self._failed_identity = None
            self._failed_message = ""

    @contextlib.contextmanager
    def _close_lock(self) -> Generator[bool, None, None]:
        """Acquire the Persona lock briefly without delaying shutdown indefinitely."""
        acquired = self.lock.acquire(timeout=0.5)
        try:
            yield acquired
        finally:
            if acquired:
                self.lock.release()

    def emotion_backend(self) -> Optional[tuple[PersonaTokenizer, PersonaModel]]:
        """Return the loaded VLM components used for emotion probing."""
        with self.lock:
            if self.effective_runtime == "gguf":
                return None
            return self.backend.emotion_backend()

    def capabilities(self) -> PersonaCapabilities:
        """Return the capabilities of the loaded Persona architecture."""
        with self.lock:
            if self.effective_runtime == "gguf" and self._gguf_runtime is not None:
                return PersonaCapabilities(
                    text=True,
                    vision=True,
                    image_uploads=True,
                    emotion_probes=False,
                )
            return self.backend.capabilities()

    def inference_metadata(self) -> dict[str, str]:
        """Report the resolved Persona model runtime and quantization."""
        with self.lock:
            if self.effective_runtime == "gguf" and self._gguf_runtime is not None:
                return {
                    "model": self._gguf_runtime.model_id,
                    "type": "gguf",
                    "quant": self._gguf_runtime.quantization,
                }
            return {
                "model": self.backend.model_id,
                "type": "native",
                "quant": self._native_quantization_metadata(),
            }

    def _native_quantization_metadata(self) -> str:
        """Return the public quantization label for the loaded Transformers model."""
        quantization = self.backend.quantization.casefold()
        if quantization in {"4bit", "nf4", "bnb4", "bitsandbytes-4bit"}:
            return "bnb_4bit"
        if quantization in {"8bit", "bnb8", "bitsandbytes-8bit"}:
            return "bnb_8bit"
        return "full"

    def _inference_mode(self) -> str:
        """Resolve the shared configured inference mode for Persona."""
        from ..config import inference_mode

        return inference_mode(self.config)

    def _log(self, message: str, severity: str = "info") -> None:
        """Emit a runtime selection diagnostic when the client supplied a logger."""
        if self._log_callback is not None:
            self._log_callback(message, severity)

    def _configured_context_size(self) -> int:
        """Return the configured Persona context limit for llama-server."""
        if self.config is None:
            return PERSONA_CONTEXT_SPACE
        persona = self.config.get("persona")
        if isinstance(persona, Mapping):
            value = persona.get("context_size")
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return min(value, 8192)
        return PERSONA_CONTEXT_SPACE

    def _close_gguf_runtime(self) -> None:
        """Stop and release any active llama-server candidate."""
        runtime = self._gguf_runtime
        self._gguf_runtime = None
        if runtime is not None:
            runtime.close()

    def _load_runtime(self, model_id: str, quantization: str) -> None:
        """Select, initialize, and cache one Persona runtime for this model."""
        from .gguf import (
            LlamaCppPersonaRuntime,
            download_persona_gguf,
            ensure_llama_server,
            persona_gguf_variant,
        )
        from ..i18n import string

        requested_runtime = self._inference_mode()
        identity = (model_id, quantization, requested_runtime)
        if self._loaded_identity == identity:
            return
        if self._failed_identity == identity:
            raise RuntimeError(self._failed_message)

        self._close_gguf_runtime()
        self.backend.unload()
        self.effective_runtime = "native"
        self._loaded_identity = None
        self.requested_runtime = requested_runtime
        fallback_reason: Optional[str] = None
        if requested_runtime == "gguf":
            variant = persona_gguf_variant(model_id, quantization)
            if variant is None:
                fallback_reason = (
                    "no verified llama.cpp artifact for this model and quantization"
                )
            else:
                try:
                    # if the user declines consent or Celune is operating in commercial mode,
                    # do not violate the terms by reloading a native backend
                    require_model_consent(model_id)
                    server_path = ensure_llama_server()
                    model_path, projector_path = download_persona_gguf(variant)
                    self._gguf_runtime = LlamaCppPersonaRuntime(
                        model_id,
                        variant,
                        model_path,
                        projector_path,
                        self._configured_context_size(),
                        self.backend.generation_cancelled,
                        server_path,
                    )
                except (ModelConsentRequired, PermissionError, InterruptedError):
                    raise
                except Exception as error:
                    self._close_gguf_runtime()
                    fallback_reason = str(error)
                else:
                    self.effective_runtime = "gguf"
                    self._loaded_identity = identity
                    self._log(
                        string(
                            "inference.persona_mode",
                            requested="gguf",
                            effective="gguf",
                        )
                    )
                    self._log(
                        string(
                            "inference.loaded_model",
                            model=model_id,
                            type="gguf",
                            quant=variant.quantization,
                        )
                    )
                    return

        if fallback_reason is not None:
            self._log(
                string(
                    "inference.persona_fallback",
                    model=model_id,
                    cause=fallback_reason,
                ),
                "warning",
            )
        try:
            self.backend.load(model_id, quantization)
        except (ModelConsentRequired, PermissionError, InterruptedError):
            raise
        except Exception as error:
            self._failed_identity = identity
            self._failed_message = str(error)
            raise
        self.effective_runtime = "native"
        self._loaded_identity = identity
        self._log(
            string(
                "inference.persona_mode",
                requested=requested_runtime,
                effective="native",
            )
        )
        self._log(
            string(
                "inference.loaded_model",
                model=model_id,
                type="native",
                quant=self._native_quantization_metadata(),
            )
        )

    def _allowed_quantization(self, requested: str) -> str:
        """Clamp Persona quantization to what the VRAM preset allows."""
        if self.config is None:
            return requested

        preset = resolve_vram_preset(self.config)
        if not preset.persona_enabled:
            raise ValueError(f"Persona is not available for VRAM tier '{preset.tier}'")

        allowed = preset.persona_quantization
        if requested.casefold() == allowed.casefold():
            return requested
        return allowed


def request_from_json(payload: dict[str, JSONSerializable]) -> GenerateRequest:
    """Convert a JSON-like payload into a Persona generation request.

    Args:
        payload: The JSON-serializable payload to process as a Persona request.

    Returns:
        GenerateRequest: A generated Persona request from JSON data.
    """
    raw_messages = payload.get("messages")
    messages: list[ChatMessage] = []
    model = payload.get("model")
    quantization = payload.get("quantization")
    system = payload.get("system")
    user = payload.get("user")
    max_new_tokens = payload.get("max_new_tokens")
    temperature = payload.get("temperature")
    top_p = payload.get("top_p")
    repetition_penalty = payload.get("repetition_penalty")
    context_space = payload.get("context_space")
    if isinstance(raw_messages, list):
        for item in raw_messages:
            message = _message_from_json(item)
            if message is not None:
                messages.append(message)

    return GenerateRequest(
        model=model if isinstance(model, str) else None,
        quantization=quantization if isinstance(quantization, str) else None,
        quantized=bool(payload.get("quantized", True)),
        system=system if isinstance(system, str) else None,
        user=user if isinstance(user, str) else None,
        messages=messages,
        max_new_tokens=int(max_new_tokens)
        if isinstance(max_new_tokens, (int, float))
        else 220,
        context_space=(
            int(context_space)
            if isinstance(context_space, (int, float))
            else PERSONA_CONTEXT_SPACE
        ),
        temperature=float(temperature)
        if isinstance(temperature, (int, float))
        else 0.75,
        top_p=float(top_p) if isinstance(top_p, (int, float)) else 0.9,
        repetition_penalty=(
            float(repetition_penalty)
            if isinstance(repetition_penalty, (int, float))
            else 1.05
        ),
    )


def response_to_json(response: GenerateResponse) -> dict[str, JSONSerializable]:
    """Convert a Persona generation response to a JSON-like payload.

    Args:
        response: The response to convert to a JSON-serializable payload.

    Returns:
        dict[str, JSONSerializable]: A JSON-serializable representation of the Persona response.
    """
    return {
        "text": response.text,
        "response": response.response,
        "model": response.model,
        "quantization": response.quantization,
    }


def _messages_from_legacy_fields(request: GenerateRequest) -> list[ChatMessage]:
    """Build chat messages from the flat compatibility fields."""
    messages: list[ChatMessage] = []
    if request.system and request.system.strip():
        messages.append(ChatMessage(role="system", content=request.system.strip()))
    if request.user and request.user.strip():
        messages.append(ChatMessage(role="user", content=request.user.strip()))
    return messages


def _messages_have_vision(messages: Sequence[ChatMessagePayload]) -> bool:
    """Return whether any chat message contains image or video content."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue

        for item in content:
            if isinstance(item, dict) and item.get("type") in {"image", "video"}:
                return True

    return False


messages_have_vision = _messages_have_vision


def _processor_supports_native_vision(processor: PersonaProcessor) -> bool:
    """Return whether the processor exposes native multimodal chat rendering."""
    apply_chat_template = getattr(processor, "apply_chat_template", None)
    return callable(apply_chat_template)


def _processor_supports_vision(processor: PersonaProcessor) -> bool:
    """Return whether a processor advertises a compatible vision pathway."""
    return (
        _processor_supports_native_vision(processor)
        or getattr(
            processor,
            "image_processor",
            None,
        )
        is not None
    )


def _content_from_json(value: JSONSerializable) -> Optional[MessageContent]:
    """Normalize serialized Persona message content."""
    if isinstance(value, str):
        return value

    if not isinstance(value, list):
        return None

    items: list[ContentItem] = []
    for item in value:
        if not isinstance(item, dict):
            continue

        item_type = item.get("type")
        if item_type == "text":
            text = item.get("text")
            if isinstance(text, str):
                items.append(TextContentItem(type="text", text=text))
        elif item_type == "image":
            image = item.get("image")
            if isinstance(image, str):
                items.append(ImageContentItem(type="image", image=image))
        elif item_type == "video":
            video = item.get("video")
            if isinstance(video, str):
                items.append(VideoContentItem(type="video", video=video))

    return items


def _message_from_json(value: JSONSerializable) -> Optional[ChatMessage]:
    """Normalize one serialized Persona chat message."""
    if not isinstance(value, dict):
        return None

    role = value.get("role")
    normalized_role: Role
    if role == "system":
        normalized_role = "system"
    elif role == "user":
        normalized_role = "user"
    elif role == "assistant":
        normalized_role = "assistant"
    else:
        return None

    content = _content_from_json(value.get("content"))
    if content is None:
        return None

    return ChatMessage(role=normalized_role, content=content)
