# SPDX-License-Identifier: Apache-2.0
"""Tests for Persona microphone speech input."""

from types import SimpleNamespace
from typing import cast
from pathlib import Path
from unittest import mock
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from textual import events

from celune.i18n import string
from celune.celune import Celune
from celune.core import listening as core_listening
from celune.config import (
    PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK,
    PERSONA_VOICE_INPUT_MODE_WAKE_SESSION,
    persona_voice_input_mode,
)
from celune.ui.app import CeluneUI, ButtonActions
from celune.persona.asr import WhisperTranscriber
from celune.persona.cpp import WhisperCppTranscriber
from celune.registry.asr import (
    DEFAULT_PERSONA_SPEECH_MODEL_ID,
    DEFAULT_PERSONA_SPEECH_MODEL_REVISION,
)
from celune.typing.persona import WhisperProcessor


class TestSpeechInput:
    """Verify Persona speech-input routing and transcription helpers."""

    @pytest.fixture(autouse=True)
    def _pytest_setup_and_teardown(self) -> Iterator[None]:
        yield
        CeluneUI._instance = None

    def test_whisper_transcriber_uses_configured_model_lazily(self) -> None:
        """Verify transcription loads the selected Hugging Face model on demand."""
        revision = "a" * 40
        fake_processor = mock.Mock()
        fake_features = mock.Mock()
        fake_features.to.return_value = fake_features
        fake_processor.return_value = SimpleNamespace(
            input_features=fake_features,
            attention_mask=None,
        )
        fake_processor.batch_decode.return_value = [" hello "]
        prompt_ids = mock.Mock()
        prompt_ids.to.return_value = prompt_ids
        fake_processor.get_prompt_ids.return_value = prompt_ids
        fake_model = mock.Mock()
        fake_parameter = mock.Mock()
        fake_parameter.device = "cuda:0"
        fake_model.parameters.side_effect = lambda: iter((fake_parameter,))
        fake_model.generate.return_value = [[1]]
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.persona.asr.require_model_consent",
                return_value=SimpleNamespace(revision=revision),
            ),
            mock.patch(
                "transformers.AutoModelForSpeechSeq2Seq.from_pretrained",
                return_value=fake_model,
            ) as model_factory,
            mock.patch(
                "transformers.AutoProcessor.from_pretrained",
                return_value=fake_processor,
            ) as processor_factory,
        ):
            transcriber = WhisperTranscriber("openai/whisper-small")

            assert (
                transcriber.transcribe(
                    np.ones((4800, 2), dtype=np.float32),
                    48000,
                    initial_prompt="The name is Mira.",
                )
                == "hello"
            )

        model_factory.assert_called_once_with(
            "openai/whisper-small",
            dtype=mock.ANY,
            quantization_config=mock.ANY,
            low_cpu_mem_usage=True,
            device_map="auto",
            revision=revision,
            use_kernels=False,
        )
        processor_factory.assert_called_once_with(
            "openai/whisper-small",
            revision=revision,
        )
        assert fake_processor.call_args.args[0].ndim == 1
        assert fake_processor.call_args.args[0].shape == (1600,)
        assert fake_processor.call_args.kwargs["sampling_rate"] == 16000
        assert fake_model.generate.call_args.kwargs["task"] == "transcribe"
        fake_processor.get_prompt_ids.assert_called_once_with(
            "The name is Mira.",
            return_tensors="pt",
        )
        assert fake_model.generate.call_args.kwargs["prompt_ids"] is prompt_ids
        fake_processor.batch_decode.assert_called_once_with(
            mock.ANY,
            skip_special_tokens=True,
            prompt_ids=prompt_ids,
        )

    def test_default_whisper_uses_cuda_cpp_when_available(self) -> None:
        """Prefer the native backend only after CUDA capability is confirmed."""
        native_model = mock.Mock(spec=WhisperCppTranscriber)
        native_model.transcribe.return_value = "native transcript"
        model_path = Path("native-whisper.bin")
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch(
                "celune.persona.asr.whisper_cpp_cuda_available",
                return_value=True,
            ),
            mock.patch(
                "celune.persona.asr.ensure_whisper_cpp_model",
                return_value=model_path,
            ),
            mock.patch(
                "celune.persona.asr.WhisperCppTranscriber",
                return_value=native_model,
            ) as native_factory,
            mock.patch("celune.persona.asr.require_model_consent") as hf_consent,
        ):
            transcriber = WhisperTranscriber(DEFAULT_PERSONA_SPEECH_MODEL_ID, "en")
            transcript = transcriber.transcribe(
                np.ones(1600, dtype=np.float32),
                16000,
            )

        assert transcript == "native transcript"
        native_factory.assert_called_once_with(model_path, "en", gpu_device=0)
        native_model.transcribe.assert_called_once_with(
            mock.ANY,
            return_segments=False,
            initial_prompt=None,
        )
        hf_consent.assert_not_called()
        assert transcriber.loaded_model is native_model

    def test_default_whisper_uses_hugging_face_without_native_cuda(self) -> None:
        """Keep the existing Transformers path when pywhispercpp lacks CUDA."""
        fake_model = mock.Mock()
        fake_model.parameters.return_value = iter((SimpleNamespace(device="cuda:0"),))
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.persona.asr.whisper_cpp_cuda_available",
                return_value=False,
            ),
            mock.patch(
                "celune.persona.asr.require_model_consent",
                return_value=SimpleNamespace(
                    revision=DEFAULT_PERSONA_SPEECH_MODEL_REVISION,
                ),
            ),
            mock.patch(
                "transformers.AutoModelForSpeechSeq2Seq.from_pretrained",
                return_value=fake_model,
            ) as model_factory,
            mock.patch(
                "transformers.AutoProcessor.from_pretrained",
                return_value=mock.Mock(),
            ),
        ):
            transcriber = WhisperTranscriber(DEFAULT_PERSONA_SPEECH_MODEL_ID)
            transcriber._load_model()

        model_factory.assert_called_once()
        assert model_factory.call_args.kwargs["use_kernels"] is False
        assert transcriber.loaded_model is fake_model

    def test_default_whisper_model_uses_its_measured_revision(self) -> None:
        """Keep the profiled Transformers weights pinned to their measured commit."""
        transcriber = WhisperTranscriber(DEFAULT_PERSONA_SPEECH_MODEL_ID)
        custom_model = WhisperTranscriber("openai/whisper-small")

        assert transcriber._revision == DEFAULT_PERSONA_SPEECH_MODEL_REVISION
        assert custom_model._revision is None

    def test_whisper_word_timestamps_are_grouped_from_token_timestamps(self) -> None:
        """Verify token timestamps are grouped into the words Whisper decoded."""
        processor = SimpleNamespace(
            tokenizer=SimpleNamespace(
                decode=lambda tokens, **_kwargs: {
                    1: "Hello",
                    2: ",",
                    3: " world",
                    4: " again",
                }[tokens[0]]
            )
        )
        raw_segment = {
            "tokens": np.asarray([1, 2, 3, 4]),
            "idxs": [0, 4],
            "result": {"token_timestamps": np.asarray([0.1, 0.3, 0.5, 0.8])},
        }

        words = WhisperTranscriber._decode_words(
            cast(WhisperProcessor, processor),
            raw_segment,
            0.0,
            1.0,
        )

        assert [(word.text, word.start, word.end) for word in words] == [
            ("Hello,", 0.1, 0.5),
            ("world", 0.5, 0.8),
            ("again", 0.8, 1.0),
        ]

    def test_whisper_segments_decode_one_dimensional_tokens_as_one_sequence(
        self,
    ) -> None:
        """Verify one segment's token tensor is decoded as a complete sequence."""
        observed_shapes: list[tuple[int, ...]] = []

        def batch_decode(tokens, **_kwargs) -> list[str]:
            observed_shapes.append(tuple(tokens.shape))
            return ["hello world"]

        processor = SimpleNamespace(batch_decode=batch_decode)
        generated = {
            "segments": [[{"start": 0.0, "end": 1.0, "tokens": np.asarray([1, 2])}]]
        }

        segments = WhisperTranscriber._decode_segments(
            cast(WhisperProcessor, processor),
            generated,
        )

        assert observed_shapes == [(1, 2)]
        assert [(segment.text, segment.start, segment.end) for segment in segments] == [
            ("hello world", 0.0, 1.0)
        ]

    @staticmethod
    def test_voice_input_mode_defaults_to_push_to_talk_and_rejects_unknown_values() -> (
        None
    ):
        """Keep push-to-talk as the fallback for missing or invalid settings."""
        assert persona_voice_input_mode({}) == PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK
        assert (
            persona_voice_input_mode({"persona": {"voice_input_mode": "wake_session"}})
            == PERSONA_VOICE_INPUT_MODE_WAKE_SESSION
        )
        assert (
            persona_voice_input_mode({"persona": {"voice_input_mode": "unknown"}})
            == PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK
        )

    def test_selected_wake_mode_routes_existing_toggle_to_voice_session(self) -> None:
        """Reuse the existing Persona toggle for starting and stopping wake mode."""
        ui = CeluneUI()
        callbacks: dict[str, Callable[..., None]] = {}

        def start_session(**kwargs) -> bool:
            callbacks.update(kwargs)
            return True

        engine = SimpleNamespace(
            config={"persona": {"voice_input_mode": "wake_session"}},
            cur_state="idle",
            input_mode="text_to_speech",
            log_level="info",
            persona_ready=True,
            current_character_persona=SimpleNamespace(
                identity=SimpleNamespace(name="Mira"),
            ),
            voice_session_active=False,
            voice_session_state="off",
            vc_backend=None,
            start_voice_session=mock.Mock(side_effect=start_session),
            stop_voice_session=mock.Mock(return_value=True),
            status_callback=mock.Mock(),
        )
        ui.celune = engine
        ui.safe_log = mock.Mock()

        with (
            mock.patch(
                "celune.ui.app.persona_talkback_enabled",
                return_value=True,
                create=True,
            ),
            mock.patch.object(ui, "_persona_loaded", return_value=True),
            mock.patch.object(
                ui,
                "_run_on_ui_thread",
                side_effect=lambda callback: callback(),
            ),
            mock.patch(
                "celune.persona.impl.pack_preferred_alias",
                return_value="Cel",
            ),
        ):
            assert ui.toggle_persona_recording()
            engine.start_voice_session.assert_called_once()
            assert set(callbacks) == {
                "on_partial",
                "on_complete",
                "on_error",
                "on_state",
            }
            callbacks["on_state"]("armed")
            engine.status_callback.assert_called_with(
                string("ui.voice_session_listening", wake_word="Cel"),
                "info",
            )

            engine.voice_session_active = True
            engine.voice_session_state = "armed"
            assert ui.toggle_persona_recording()

        engine.stop_voice_session.assert_called_once_with()

    def test_voice_session_display_name_prefers_alias_then_wake_word(self) -> None:
        """Use the pack alias when present and retain wake-word fallback."""
        engine = cast(Celune, SimpleNamespace())

        with mock.patch(
            "celune.persona.impl.pack_preferred_alias",
            return_value="Cel",
        ):
            assert core_listening.voice_session_display_name(engine) == "Cel"

        with (
            mock.patch(
                "celune.persona.impl.pack_preferred_alias",
                return_value="",
            ),
            mock.patch.object(
                core_listening,
                "voice_session_wake_word",
                return_value="Mira",
            ),
        ):
            assert core_listening.voice_session_display_name(engine) == "Mira"

    def test_voice_session_status_distinguishes_listening_and_transcribing(
        self,
    ) -> None:
        """Use existing terminal states for armed and active ASR work."""
        ui = CeluneUI()
        ui.celune = SimpleNamespace(
            voice_session_active=True,
            cur_state="idle",
            current_character_persona=SimpleNamespace(
                identity=SimpleNamespace(name="Mira"),
            ),
        )
        ui.persona_recording_active = mock.Mock(return_value=False)
        ui.vc_recording_active = mock.Mock(return_value=False)

        with mock.patch(
            "celune.persona.impl.pack_preferred_alias",
            return_value="Cel",
        ):
            assert ui._terminal_status_for(
                string("ui.voice_session_listening", wake_word="Cel"),
                "info",
            ) == ("listening", string("osc.action_listening_microphone"))
        assert ui._terminal_status_for(
            string("ui.persona_transcribing"),
            "info",
        ) == ("recording", string("osc.action_transcribing_speech"))

    @staticmethod
    def test_ctrl_r_routes_persona_and_vc_to_separate_recorders() -> None:
        """Verify Persona ^R does not alter the existing VC shortcut path."""
        ui = CeluneUI()
        ui.cur_state = "idle"
        ui.celune = SimpleNamespace(
            sleeping=False,
            cur_state="idle",
            vc_backend=None,
        )
        ui.toggle_persona_recording = mock.Mock(return_value=True)
        ui.toggle_vc_recording = mock.Mock(return_value=True)
        event = SimpleNamespace(
            key="ctrl+r",
            prevent_default=mock.Mock(),
            stop=mock.Mock(),
        )

        ui.on_key(cast(events.Key, event))

        ui.toggle_persona_recording.assert_called_once_with()
        ui.toggle_vc_recording.assert_not_called()
        event.prevent_default.assert_called_once_with()
        event.stop.assert_called_once_with()

        ui.celune.vc_backend = SimpleNamespace()
        ui.on_key(cast(events.Key, event))

        ui.toggle_vc_recording.assert_called_once_with()

    def test_ui_delegates_persona_recording_to_engine(self) -> None:
        """Keep microphone and transcription lifecycle outside the UI."""
        ui = CeluneUI()
        ui.cur_state = "idle"
        ui.input_box = SimpleNamespace(text="context", load_text=mock.Mock())
        ui.style_button = SimpleNamespace(actions=ButtonActions())
        ui.safe_log = mock.Mock()
        ui.safe_status = mock.Mock()
        ui.update_resources = mock.Mock()
        ui._submit_text = mock.Mock(return_value=True)
        callbacks: dict[str, Callable[..., None]] = {}

        def start_recording(**kwargs) -> bool:
            callbacks.update(kwargs)
            return True

        ui.celune = SimpleNamespace(
            config={"persona": {"talkback": True}},
            persona_ready=True,
            sleeping=False,
            cur_state="idle",
            input_mode="text_to_speech",
            vc_backend=None,
            log_level="info",
            start_persona_recording=mock.Mock(side_effect=start_recording),
        )

        with (
            mock.patch(
                "celune.ui.app.persona_talkback_enabled",
                return_value=True,
                create=True,
            ),
            mock.patch.object(
                ui,
                "call_from_thread",
                side_effect=lambda callback, *args: callback(*args),
            ),
        ):
            assert ui._start_persona_recording()
            ui.celune.start_persona_recording.assert_called_once()
            assert set(callbacks) == {
                "on_partial",
                "on_complete",
                "on_error",
                "on_stopping",
            }

            callbacks["on_partial"]("hello there")
            callbacks["on_stopping"]()
            callbacks["on_complete"]("hello there", None)

        assert ui.input_box.load_text.call_args.args == ("context hello there",)
        assert ui._submit_text.call_args.args == ("context hello there",)
        assert ui._submit_text.call_args.kwargs == {"process_commands": False}
        ui.safe_status.assert_any_call(string("ui.persona_transcribing"))

    @staticmethod
    def test_persona_transcription_error_is_reported_once() -> None:
        """Verify a final error does not duplicate an earlier partial warning."""
        ui = CeluneUI()
        ui.safe_log = mock.Mock()
        ui.safe_status = mock.Mock()
        ui.update_resources = mock.Mock()
        ui.style_button = SimpleNamespace(actions=ButtonActions())

        ui._complete_persona_transcription(
            "",
            "",
            RuntimeError("already reported"),
            error_already_reported=True,
        )

        ui.safe_log.assert_not_called()
        ui.safe_status.assert_called_once()
