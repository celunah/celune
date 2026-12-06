# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared Persona runtime helpers."""

import contextlib
from unittest import mock
from types import SimpleNamespace
from typing import Union, Optional, cast


import pytest

from celune.utils import discard
from celune.typing.common import JSON
from celune.persona import impl, runtime
from celune.registry import get_model_metadata
from celune.exceptions import ModelConsentRequired
from celune.typing.aliases import RecordedKwargValue
from celune.registry.revisions import remote_code_model_revision
from celune.registry.llm import LLM_MODELS, PERSONA_DEFAULT_MODEL_ID, persona_model_tier


class _FakeEncoded:
    """Minimal encoded-input object supporting ``.to()``."""

    def __init__(self) -> None:
        self.device = None

    def to(self, device: str) -> "_FakeEncoded":
        """Record the requested device and return ``self``.

        Args:
            device: The device to load to.

        Returns:
            _FakeEncoded: A fake encoded class object.
        """
        self.device = device
        return self


class _FakeTokenizer:
    """Minimal tokenizer fake for Persona backend tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.eos_token_id = 7

    def __call__(
        self,
        *,
        text: str,
        return_tensors: str,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> _FakeEncoded:
        """Record text-only encoding requests."""
        discard(truncation)
        discard(max_length)
        self.calls.append((text, return_tensors))
        return _FakeEncoded()

    @staticmethod
    def decode(token_ids, skip_special_tokens: bool) -> str:
        """Return a fixed decoded response string.

        Args:
            token_ids: The token IDs to decode.
            skip_special_tokens: Whether to skip special tokens while decoding.

        Returns:
            str: The fake decoded tokens.
        """
        discard(token_ids)
        discard(skip_special_tokens)
        return "decoded"


class _FakeModel:
    """Minimal model fake satisfying the Persona model protocol."""

    def __init__(self) -> None:
        self.device = "cpu"

    @staticmethod
    def generate(**kwargs):
        """Unused generate stub for protocol compatibility.

        Args:
            kwargs: Keyword arguments to use while generating.

        Raises:
            NotImplementedError: The fake generation method was called outside of Celune's test harness.
        """
        discard(kwargs)
        raise NotImplementedError("test fake does not generate")

    @staticmethod
    def eval() -> None:
        """Unused eval stub for protocol compatibility."""


class _FakeGenerativeModel:
    """Minimal model fake that returns one short generated sequence."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.generation_config: Optional[runtime.GenerationConfig] = None
        self.calls: list[dict[str, RecordedKwargValue]] = []

    def generate(self, **kwargs) -> runtime.torch.Tensor:
        """Record generation kwargs and return one synthetic completion.

        Args:
            kwargs: Keyword arguments to use while generating.

        Returns:
            runtime.torch.Tensor: A fake PyTorch tensor.
        """
        self.calls.append(dict(kwargs))
        return runtime.torch.tensor([[1, 2, 3]], dtype=runtime.torch.long)

    @staticmethod
    def eval() -> None:
        """Unused eval stub for protocol compatibility."""


class _FakeProcessor:
    """Minimal processor fake exposing a chat template hook."""

    def __init__(self, tokenizer: Optional[_FakeTokenizer] = None) -> None:
        self.tokenizer = tokenizer

    @staticmethod
    def apply_chat_template(*args, **kwargs) -> str:
        """Return a fixed prompt rendering for load-time support checks.

        Args:
            args: Arguments to use while generating.
            kwargs: Keyword arguments to use while generating.

        Returns:
            str: A fake formatted chat template.
        """
        discard(args)
        discard(kwargs)
        return "prompt"


class _FakeMultimodalProcessor:
    """Minimal multimodal processor fake without native chat rendering."""

    def __init__(self, tokenizer: Optional[_FakeTokenizer] = None) -> None:
        self.tokenizer = tokenizer
        self.image_processor = SimpleNamespace()
        self.calls: list[dict[str, RecordedKwargValue]] = []

    def __call__(self, **kwargs) -> _FakeEncoded:
        """Return one encoded batch for multimodal processor calls."""
        self.calls.append(dict(kwargs))
        return _FakeEncoded()


class _FakeQwenVlConfig:
    """Minimal config fake exposing the expected Qwen VL model type."""

    model_type = "qwen3_vl"


class TestPersonaApi:
    """Tests for shared Persona runtime behavior."""

    @staticmethod
    def _text_message(role: runtime.Role, text: str) -> runtime.ChatMessagePayload:
        """Build one typed text-only Persona message payload."""
        return runtime.ChatMessagePayload(role=role, content=text)

    @staticmethod
    def _content_message(
        role: runtime.Role,
        content: list[runtime.ContentItem],
    ) -> runtime.ChatMessagePayload:
        """Build one typed multimodal Persona message payload."""
        return runtime.ChatMessagePayload(role=role, content=content)

    @contextlib.contextmanager
    def _mock_qwen_vl_load(
        self,
        *,
        processor: Optional[Union[_FakeProcessor, _FakeMultimodalProcessor]],
        model: Union[_FakeModel, _FakeGenerativeModel, mock.Mock],
        tokenizer: Optional[_FakeTokenizer] = None,
        processor_side_effect: Optional[Exception] = None,
    ):
        """Patch the shared Qwen VL loader entrypoints for one test."""
        with contextlib.ExitStack() as stack:
            config_loader = stack.enter_context(
                mock.patch(
                    "celune.persona.runtime.AutoConfig.from_pretrained",
                    return_value=_FakeQwenVlConfig(),
                )
            )
            processor_loader = stack.enter_context(
                mock.patch(
                    "celune.persona.runtime.AutoProcessor.from_pretrained",
                    return_value=processor,
                    side_effect=processor_side_effect,
                )
            )
            model_loader = stack.enter_context(
                mock.patch(
                    "celune.persona.runtime.Qwen3VLForConditionalGeneration.from_pretrained",
                    return_value=model,
                )
            )
            tokenizer_loader = stack.enter_context(
                mock.patch(
                    "celune.persona.runtime.AutoTokenizer.from_pretrained",
                    return_value=tokenizer,
                )
            )
            yield {
                "config_loader": config_loader,
                "processor_loader": processor_loader,
                "model_loader": model_loader,
                "tokenizer_loader": tokenizer_loader,
            }

    def test_raon_loads_as_text_only_auto_model(self) -> None:
        """Load the pinned Raon architecture without a vision processor."""
        model = _FakeModel()
        tokenizer = _FakeTokenizer()
        backend = runtime.PersonaBackend()
        metadata = get_model_metadata("KRAFTON/Raon-1-nano")
        assert metadata is not None
        with (
            mock.patch(
                "celune.persona.runtime.require_model_consent",
                return_value=metadata,
            ),
            mock.patch(
                "celune.persona.runtime.AutoConfig.from_pretrained",
                return_value=SimpleNamespace(model_type="raon1_nano"),
            ),
            mock.patch(
                "celune.persona.runtime.AutoModelForCausalLM.from_pretrained",
                return_value=model,
            ) as model_loader,
            mock.patch(
                "celune.persona.runtime.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ) as tokenizer_loader,
            mock.patch(
                "celune.persona.runtime.AutoProcessor.from_pretrained"
            ) as processor_loader,
        ):
            backend.load("KRAFTON/Raon-1-nano", "none")

        assert backend.model is model
        assert backend.tokenizer is tokenizer
        assert backend.processor is None
        assert backend.model_type == "raon1_nano"
        assert not backend.supports_vision
        model_loader.assert_called_once_with(
            "KRAFTON/Raon-1-nano",
            trust_remote_code=True,
            revision=metadata.revision,
            device_map="auto",
            dtype=runtime.torch.bfloat16,
        )
        tokenizer_loader.assert_called_once_with(
            "KRAFTON/Raon-1-nano",
            trust_remote_code=True,
            revision=metadata.revision,
        )
        processor_loader.assert_not_called()

    def test_custom_persona_model_does_not_enable_remote_code(self) -> None:
        """Load custom model IDs without executing repository Python code."""
        metadata = SimpleNamespace(
            model_id="custom/model",
            revision="c" * 40,
        )
        backend = runtime.PersonaBackend()
        model = _FakeModel()
        processor = _FakeProcessor()
        with (
            mock.patch(
                "celune.persona.runtime.require_model_consent",
                return_value=metadata,
            ),
            self._mock_qwen_vl_load(
                processor=processor,
                model=model,
            ) as loaders,
        ):
            backend.load("custom/model", "none")

        assert loaders["config_loader"].call_args.kwargs["trust_remote_code"] is False
        assert loaders["model_loader"].call_args.kwargs["trust_remote_code"] is False
        assert (
            loaders["processor_loader"].call_args.kwargs["trust_remote_code"] is False
        )

    def test_raon_quantized_load_compresses_the_per_layer_table(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Apply the custom table quantizer silently alongside BitsAndBytes."""
        caplog.set_level("INFO", logger="celune.persona.runtime")
        metadata = get_model_metadata("KRAFTON/Raon-1-nano")
        assert metadata is not None
        model = _FakeModel()
        backend = runtime.PersonaBackend()
        with (
            mock.patch(
                "celune.persona.runtime.require_model_consent",
                return_value=metadata,
            ),
            mock.patch(
                "celune.persona.runtime.torch.cuda.is_available", return_value=True
            ),
            mock.patch(
                "celune.persona.runtime.AutoConfig.from_pretrained",
                return_value=SimpleNamespace(model_type="raon1_nano"),
            ),
            mock.patch(
                "celune.persona.runtime.AutoModelForCausalLM.from_pretrained",
                return_value=model,
            ),
            mock.patch(
                "celune.persona.runtime.AutoTokenizer.from_pretrained",
                return_value=_FakeTokenizer(),
            ),
            mock.patch(
                "celune.persona.runtime.quantize_raon_per_layer_table",
                return_value=1024,
            ) as quantize_table,
        ):
            backend.load("KRAFTON/Raon-1-nano", "4bit")

        quantize_table.assert_called_once_with(model, 4)
        assert backend.model is model
        assert backend.quantization == "4bit"
        assert "Quantized Raon PLE table" not in caplog.text

    def test_raon_generation_uses_its_stateful_cache_and_presence_penalty(
        self,
    ) -> None:
        """Preserve Raon's custom cache and recommended repetition penalty."""
        backend = runtime.PersonaBackend()
        backend.tokenizer = cast(runtime.PersonaTokenizer, _FakeTokenizer())
        model = _FakeGenerativeModel()
        backend.model = cast(runtime.PersonaModel, model)
        backend.model_id = "KRAFTON/Raon-1-nano"
        backend.model_type = "raon1_nano"
        with mock.patch.object(
            backend,
            "_build_inputs",
            return_value={"input_ids": runtime.torch.tensor([[1, 2]])},
        ):
            backend.generate(runtime.GenerateRequest(user="hello"))

        kwargs = model.calls[0]
        assert kwargs["presence_penalty"] == 1.5
        assert "cache_implementation" not in kwargs
        assert "past_key_values" not in kwargs

    def test_runtime_clamps_quantization_and_rejects_disabled_persona(self) -> None:
        """Verify VRAM presets constrain direct Persona runtime usage."""
        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            runtime_xhigh = runtime.PersonaRuntime(config={"vram": "xhigh"})
            runtime_low = runtime.PersonaRuntime(config={"vram": "low"})

            with mock.patch.object(runtime_xhigh.backend, "load") as load_backend:
                runtime_xhigh.load("fixture/model", "4bit")

            load_backend.assert_called_once_with("fixture/model", "8bit")

            with pytest.raises(ValueError, match="not available for VRAM tier 'low'"):
                runtime_low.load("fixture/model", "8bit")

    def test_messages_have_vision_only_for_explicit_media_items(self) -> None:
        """Verify visual mode is enabled only for explicit media attachments."""
        assert not runtime.messages_have_vision([self._text_message("user", "hello")])
        assert not runtime.messages_have_vision(
            [
                self._content_message(
                    "user",
                    [runtime.TextContentItem(type="text", text="hello")],
                )
            ]
        )
        assert runtime.messages_have_vision(
            [
                self._content_message(
                    "user",
                    [
                        runtime.ImageContentItem(
                            type="image",
                            image="file:///frame.png",
                        )
                    ],
                )
            ]
        )
        assert runtime.messages_have_vision(
            [
                self._content_message(
                    "user",
                    [
                        runtime.VideoContentItem(
                            type="video",
                            video="file:///clip.mp4",
                        )
                    ],
                )
            ]
        )

    def test_text_only_inputs_do_not_enter_vision_processing(self) -> None:
        """Verify no-attachment requests stay on the text-only backend path."""
        backend = runtime.PersonaBackend()
        backend.processor = None
        fake_tokenizer = _FakeTokenizer()
        backend.tokenizer = cast(runtime.PersonaTokenizer, fake_tokenizer)
        backend.model = cast(runtime.PersonaModel, _FakeModel())
        backend.supports_vision = True

        messages = [self._text_message("user", "hello")]
        with mock.patch(
            "celune.persona.runtime._render_chat_prompt",
            return_value="User: hello\n\nAssistant:",
        ) as render:
            encoded = backend.build_inputs(messages)

        assert isinstance(encoded, _FakeEncoded)
        assert encoded.device == "cpu"
        assert fake_tokenizer.calls == [("User: hello\n\nAssistant:", "pt")]
        render.assert_called_once_with(fake_tokenizer, messages)

    def test_load_uses_causal_lm_for_qwen_vl_backend(self) -> None:
        """Verify Persona loading uses the causal-LM entrypoint."""
        backend = runtime.PersonaBackend()
        fake_model = mock.Mock()
        fake_model.eval.return_value = None
        fake_tokenizer = _FakeTokenizer()
        fake_processor = _FakeProcessor(tokenizer=fake_tokenizer)
        revision = cast(str, remote_code_model_revision(PERSONA_DEFAULT_MODEL_ID))

        with self._mock_qwen_vl_load(
            processor=fake_processor,
            model=fake_model,
            tokenizer=fake_tokenizer,
        ) as loaders:
            backend.load("Qwen/Qwen3-VL-4B-Instruct", "none")

        loaders["config_loader"].assert_called_once_with(
            "Qwen/Qwen3-VL-4B-Instruct",
            trust_remote_code=True,
            revision=revision,
        )
        loaders["processor_loader"].assert_called_once_with(
            "Qwen/Qwen3-VL-4B-Instruct",
            trust_remote_code=True,
            revision=revision,
        )
        loaders["model_loader"].assert_called_once()
        assert loaders["model_loader"].call_args.args == (
            ("Qwen/Qwen3-VL-4B-Instruct",)
        )
        assert loaders["model_loader"].call_args.kwargs == (
            {
                "trust_remote_code": True,
                "revision": revision,
                "device_map": "auto",
                "dtype": runtime.torch.bfloat16,
            }
        )
        loaders["tokenizer_loader"].assert_not_called()
        fake_model.eval.assert_called_once_with()
        assert backend.processor is fake_processor
        assert backend.tokenizer is fake_tokenizer
        assert backend.supports_vision

    def test_trusted_model_revision_allows_abliterated_qwen_vl_model(self) -> None:
        """Verify the registry includes a pinned abliterated Qwen VL derivative."""
        model_id = "huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated"
        revision = cast(str, remote_code_model_revision(model_id))
        metadata = get_model_metadata(model_id)
        assert metadata is not None
        assert metadata.revision == revision
        assert metadata.tier == persona_model_tier(model_id)

    def test_persona_registry_derives_supported_variants_and_tiers(self) -> None:
        """Verify every Persona catalog entry has a pinned revision and tier."""
        assert len(LLM_MODELS) == 15

        for metadata in LLM_MODELS:
            assert (remote_code_model_revision(metadata.model_id)) == (
                metadata.revision
            )
            assert (persona_model_tier(metadata.model_id)) == (metadata.tier)
            expected_vision = metadata.model_id != "KRAFTON/Raon-1-nano"
            assert metadata.supports_vision is expected_vision

        raon = get_model_metadata("KRAFTON/Raon-1-nano")
        assert raon is not None
        assert raon.supports_vision is False
        assert raon.to_dict()["supports_vision"] is False

    def test_load_requires_consent_for_unknown_models_before_loading(self) -> None:
        """Verify unregistered Persona repositories stop before model loading."""
        backend = runtime.PersonaBackend()
        with (
            mock.patch("huggingface_hub.HfApi") as hub_api,
            mock.patch.object(runtime.AutoConfig, "from_pretrained") as config_loader,
            mock.patch("celune.registry.consent._STORE") as store,
            mock.patch("celune.registry.consent._PENDING_CONSENTS", {}),
            pytest.raises(ModelConsentRequired),
        ):
            hub_api.return_value.model_info.return_value.sha = "a" * 40
            store.has_acknowledged.return_value = False
            backend.load("untrusted/example", "none")

        config_loader.assert_not_called()

    def test_load_treats_multimodal_processor_as_vision_capable(self) -> None:
        """Verify multimodal processors are accepted even without chat templates."""
        backend = runtime.PersonaBackend()
        fake_model = mock.Mock()
        fake_model.eval.return_value = None
        fake_tokenizer = _FakeTokenizer()
        fake_processor = _FakeMultimodalProcessor(tokenizer=fake_tokenizer)

        with self._mock_qwen_vl_load(
            processor=fake_processor,
            model=fake_model,
            tokenizer=fake_tokenizer,
        ) as loaders:
            backend.load("Qwen/Qwen3-VL-4B-Instruct", "none")

        loaders["tokenizer_loader"].assert_not_called()
        assert backend.processor is fake_processor
        assert backend.supports_vision

    def test_load_raises_when_processor_fails_for_vlm_model(self) -> None:
        """Verify Persona does not silently downgrade a VLM to tokenizer-only mode."""
        backend = runtime.PersonaBackend()
        fake_model = mock.Mock()
        fake_model.eval.return_value = None

        with (
            self._mock_qwen_vl_load(
                processor=None,
                model=fake_model,
                tokenizer=None,
                processor_side_effect=RuntimeError("processor boom"),
            ),
            pytest.raises(
                ValueError,
                match="Persona processor failed to load for model 'Qwen/Qwen3-VL-4B-Instruct'",
            ) as exc_info,
        ):
            backend.load("Qwen/Qwen3-VL-4B-Instruct", "none")

        assert isinstance(exc_info.value.__cause__, RuntimeError)

    def test_vision_inputs_use_qwen_vl_utils_when_processor_is_loaded(self) -> None:
        """Verify image requests go through qwen-vl-utils without capability gating."""
        backend = runtime.PersonaBackend()
        fake_processor = _FakeMultimodalProcessor(tokenizer=_FakeTokenizer())
        backend.processor = cast(runtime.PersonaProcessor, fake_processor)
        backend.tokenizer = cast(runtime.PersonaTokenizer, fake_processor.tokenizer)
        backend.model = cast(runtime.PersonaModel, _FakeModel())
        backend.supports_vision = False
        messages = [
            self._content_message(
                "user",
                [runtime.ImageContentItem(type="image", image="file:///frame.png")],
            )
        ]

        captured_kwargs: dict[str, bool] = {}

        def _fake_process_vision_info(*_args, **kwargs):
            captured_kwargs.update(kwargs)
            return [b"image"], None, {}

        fake_qwen_vl_utils = SimpleNamespace(
            process_vision_info=_fake_process_vision_info
        )
        with (
            mock.patch.dict("sys.modules", {"qwen_vl_utils": fake_qwen_vl_utils}),
            mock.patch(
                "celune.persona.runtime._render_chat_prompt",
                return_value="User: [image]\n\nAssistant:",
            ),
        ):
            encoded = backend.build_inputs(messages)

        assert isinstance(encoded, _FakeEncoded)
        assert encoded.device == "cpu"
        assert len(fake_processor.calls) == 1
        assert fake_processor.calls[0]["text"] == "User: [image]\n\nAssistant:"
        assert fake_processor.calls[0]["images"] == [b"image"]
        assert captured_kwargs == {
            "return_video_kwargs": True,
            "return_video_metadata": True,
        }
        assert "do_resize" not in fake_processor.calls[0]

    def test_generate_releases_transient_vram_after_generation(self) -> None:
        """Verify generation drops temporary GPU allocations after each request."""
        backend = runtime.PersonaBackend()
        backend.processor = cast(runtime.PersonaProcessor, _FakeMultimodalProcessor())
        backend.tokenizer = cast(runtime.PersonaTokenizer, _FakeTokenizer())
        backend.model = cast(runtime.PersonaModel, _FakeGenerativeModel())
        backend.model_id = "fixture/model"
        backend.quantization = "4bit"
        backend.supports_vision = True
        request = runtime.GenerateRequest(
            messages=[
                runtime.ChatMessage(
                    "user",
                    [runtime.ImageContentItem(type="image", image="file:///frame.png")],
                )
            ]
        )

        with (
            mock.patch.object(
                backend,
                "_build_inputs",
                return_value={"input_ids": runtime.torch.tensor([[1, 2]])},
            ),
            mock.patch("celune.persona.runtime.gc.collect") as collect,
            mock.patch(
                "celune.persona.runtime.torch.cuda.is_available", return_value=True
            ),
            mock.patch("celune.persona.runtime.torch.cuda.synchronize") as sync,
            mock.patch("celune.persona.runtime.torch.cuda.empty_cache") as empty_cache,
        ):
            response = backend.generate(request)

        assert response.text == "decoded"
        collect.assert_called_once_with()
        sync.assert_called_once_with()
        empty_cache.assert_called_once_with()

    def test_generation_reserves_requested_completion_tokens(self) -> None:
        """Leave context space for the requested completion before encoding."""

        class _BudgetModel(_FakeGenerativeModel):
            """Return the encoded prompt followed by the requested completion."""

            def generate(self, **kwargs) -> runtime.torch.Tensor:
                self.calls.append(dict(kwargs))
                input_ids = kwargs["input_ids"]
                completion = runtime.torch.full(
                    (input_ids.shape[0], kwargs["max_new_tokens"]),
                    9,
                    dtype=input_ids.dtype,
                )
                return runtime.torch.cat(
                    (input_ids, completion),
                    dim=1,
                )

        backend = runtime.PersonaBackend()
        backend.processor = cast(runtime.PersonaProcessor, _FakeProcessor())
        backend.tokenizer = cast(runtime.PersonaTokenizer, _FakeTokenizer())
        model = _BudgetModel()
        backend.model = cast(runtime.PersonaModel, model)
        backend.model_id = "fixture/model"
        backend.quantization = "4bit"
        limits: list[int] = []

        def build_inputs(_messages, context_space):
            limits.append(context_space)
            input_ids = runtime.torch.ones(
                (1, context_space),
                dtype=runtime.torch.long,
            )
            return {"input_ids": input_ids}

        with mock.patch.object(backend, "_build_inputs", side_effect=build_inputs):
            response = backend.generate(
                runtime.GenerateRequest(
                    user="hello",
                    context_space=16,
                    max_new_tokens=4,
                )
            )

        assert limits == [12]
        assert model.calls[0]["max_new_tokens"] == 4
        assert response.prompt_tokens == 12
        assert response.completion_tokens == 4

    def test_generation_uses_a_copy_of_the_model_generation_config(self) -> None:
        """Pass request generation controls through a copied GenerationConfig."""
        backend = runtime.PersonaBackend()
        backend.processor = cast(runtime.PersonaProcessor, _FakeProcessor())
        backend.tokenizer = cast(runtime.PersonaTokenizer, _FakeTokenizer())
        model = _FakeGenerativeModel()
        original_config = runtime.GenerationConfig(
            max_new_tokens=11,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            repetition_penalty=1.1,
            pad_token_id=3,
        )
        model.generation_config = original_config
        backend.model = cast(runtime.PersonaModel, model)
        backend.model_id = "fixture/model"
        backend.quantization = "4bit"

        with mock.patch.object(
            backend,
            "_build_inputs",
            return_value={"input_ids": runtime.torch.tensor([[1, 2]])},
        ):
            backend.generate(
                runtime.GenerateRequest(
                    user="hello",
                    context_space=16,
                    max_new_tokens=4,
                    temperature=0.6,
                    top_p=0.7,
                    repetition_penalty=1.3,
                )
            )

        kwargs = model.calls[0]
        generation_config = kwargs["generation_config"]
        assert isinstance(generation_config, runtime.GenerationConfig)
        assert generation_config is not original_config
        assert generation_config.max_new_tokens == 4
        assert generation_config.do_sample is True
        assert generation_config.temperature == 0.6
        assert generation_config.top_p == 0.7
        assert generation_config.repetition_penalty == 1.3
        assert generation_config.pad_token_id == 7
        assert original_config.max_new_tokens == 11
        assert original_config.temperature == 0.8
        assert original_config.pad_token_id == 3
        assert not {
            "max_new_tokens",
            "do_sample",
            "temperature",
            "top_p",
            "repetition_penalty",
            "pad_token_id",
        }.intersection(kwargs)

    def test_persona_client_response_keeps_local_token_usage(self) -> None:
        """Keep exact generation usage available to Celune's local agent bridge."""
        client = impl.PersonaClient()
        generated = runtime.GenerateResponse(
            text="Done.",
            response="Done.",
            model="fixture/model",
            quantization="4bit",
            prompt_tokens=19,
            completion_tokens=2,
        )

        with mock.patch.object(client.runtime, "generate", return_value=generated):
            response = client.post({"user": "hello"})

        assert response.prompt_tokens == 19
        assert response.completion_tokens == 2

    def test_generation_stopping_criteria_observes_interrupt(self) -> None:
        """Verify Persona's model generation receives the shutdown cancellation hook."""
        backend = runtime.PersonaBackend()
        backend.processor = cast(runtime.PersonaProcessor, _FakeProcessor())
        backend.tokenizer = cast(runtime.PersonaTokenizer, _FakeTokenizer())
        model = _FakeGenerativeModel()
        backend.model = cast(runtime.PersonaModel, model)
        backend.model_id = "fixture/model"
        backend.quantization = "4bit"

        with mock.patch.object(
            backend,
            "_build_inputs",
            return_value={"input_ids": runtime.torch.tensor([[1, 2]])},
        ):
            backend.generate(runtime.GenerateRequest(user="hello"))

        criteria = cast(
            runtime.StoppingCriteriaList,
            model.calls[0]["stopping_criteria"],
        )
        assert model.calls[0]["cache_implementation"] == "dynamic"
        criterion = cast(runtime._PersonaCancellationCriteria, criteria[0])
        assert not (
            criterion(runtime.torch.tensor([[1]]), runtime.torch.tensor([])).item()
        )
        backend.interrupt_generation()
        assert criterion(runtime.torch.tensor([[1]]), runtime.torch.tensor([])).item()

    def test_generation_retries_with_dynamic_cache_after_quantized_cache_failure(
        self,
    ) -> None:
        """Fall back to a regular cache when compact cache execution fails."""

        class _FailOnceModel(_FakeGenerativeModel):
            """Fail once to exercise the cache recovery path."""

            def __init__(self) -> None:
                super().__init__()
                self.config = runtime.PreTrainedConfig()

            def generate(self, **kwargs) -> runtime.torch.Tensor:
                """Raise once, then return a short synthetic completion."""
                self.calls.append(dict(kwargs))
                if len(self.calls) == 1:
                    raise RuntimeError("test cache failure")
                return runtime.torch.tensor([[1, 2, 3]], dtype=runtime.torch.long)

        backend = runtime.PersonaBackend()
        backend.processor = cast(runtime.PersonaProcessor, _FakeProcessor())
        backend.tokenizer = cast(runtime.PersonaTokenizer, _FakeTokenizer())
        model = _FailOnceModel()
        backend.model = cast(runtime.PersonaModel, model)
        backend.model_id = "fixture/model"

        with (
            mock.patch.object(
                backend,
                "_build_inputs",
                return_value={"input_ids": runtime.torch.tensor([[1, 2]])},
            ),
            mock.patch.object(
                runtime,
                "create_quantized_kv_cache",
                return_value=mock.Mock(),
            ),
        ):
            response = backend.generate(runtime.GenerateRequest(user="hello"))

        assert response.text == "decoded"
        assert "past_key_values" in model.calls[0]
        assert model.calls[1]["cache_implementation"] == "dynamic"
        assert "past_key_values" not in model.calls[1]

    def test_persona_client_routes_backend_output_to_verbose_logs(self) -> None:
        """Verify Persona backend stdout/stderr is captured into verbose logs."""
        logs: list[tuple[str, str]] = []
        client = impl.PersonaClient(
            log=lambda msg, severity="info", **kwargs: logs.append((msg, severity))
        )

        with mock.patch.object(
            client.runtime,
            "load",
            side_effect=lambda model_id, quantization: (
                print(f"loading {model_id}"),
                print(
                    "INFO Caption alignment ONNX Runtime providers: "
                    "['CUDAExecutionProvider', 'CPUExecutionProvider']",
                    file=__import__("sys").stderr,
                ),
                print(f"warn {quantization}", file=__import__("sys").stderr),
            ),
        ):
            client.load("fixture/model", "4bit")

        assert logs == [
            ("[PERSONA] warn 4bit", "warning"),
        ]

    def test_persona_client_summarizes_without_character_prompt(self) -> None:
        """Verify conversation summaries use a neutral VLM request contract."""
        client = impl.PersonaClient(config={"persona": {"model_id": "fixture/model"}})
        response = mock.Mock()
        response.json.return_value = {"response": "The user reported a TTS cutoff."}

        with mock.patch.object(client, "post", return_value=response) as post:
            summary = client.summarize_history(
                [{"role": "user", "content": "The TTS cut off."}],
                "The conversation concerns speech output.",
                300,
            )

        payload = cast(JSON, post.call_args.args[0])
        system = cast(str, payload["system"])
        user = cast(str, payload["user"])
        assert summary == "The user reported a TTS cutoff."
        assert "neutral conversation summarizer" in system
        assert "CEVOICE" not in system
        assert "active character" not in system
        assert "Existing summary:" in user
        assert "Conversation turns:" in user
