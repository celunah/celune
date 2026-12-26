# SPDX-License-Identifier: Apache-2.0
"""Speech-to-text helpers for Persona microphone input."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Optional, TYPE_CHECKING, Union, cast

import torch
import numpy as np

from ..audio.dsp import resample_audio
from ..dataclasses.asr import (
    WhisperSegment as _WhisperSegment,
    WhisperWord as _WhisperWord,
)
from ..exceptions import ModelConsentDeclined, ModelConsentRequired
from ..paths import huggingface_progress
from ..registry import get_model_metadata
from ..registry.asr import DEFAULT_PERSONA_SPEECH_MODEL_ID
from ..registry.consent import require_model_consent
from ..typing.aliases import AudioChunk
from ..typing.persona import (
    WhisperGenerationPayload,
    WhisperLoadedModel,
    WhisperModel,
    WhisperProcessor,
    WhisperScalar,
    WhisperSegmentPayload,
)
from .cpp import (
    WhisperCppTranscriber,
    ensure_whisper_cpp_model,
    whisper_cpp_cuda_available,
)

if TYPE_CHECKING:
    # noinspection PyPep8Naming
    from torch import dtype as DType

    # noinspection PyPep8Naming
    from torch import device as Device


PERSONA_SPEECH_NO_INPUT_TIMEOUT_SECONDS = 5.0
PERSONA_SPEECH_END_DELAY_SECONDS = 1.5
WHISPER_SAMPLE_RATE = 16000
_TRANSFORMERS_GENERATION_LOGGER = "transformers.generation.utils"
_LOGGER = logging.getLogger(__name__)
_GENERATION_CONFIG_WARNING = (
    "Passing `generation_config` together with generation-related arguments="
)


class _GenerationConfigWarningFilter(logging.Filter):
    """Filter one known warning emitted inside Whisper's generation wrapper."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Hide only the upstream mixed-generation-arguments warning."""
        return not record.getMessage().startswith(_GENERATION_CONFIG_WARNING)


class WhisperTranscriber:
    """Lazily load and run a native or Transformers Whisper model."""

    def __init__(
        self,
        model_id: str,
        language: Optional[str] = None,
        progress_callback: Optional[
            Callable[[Optional[float], Optional[float]], None]
        ] = None,
        *,
        allow_cpu: bool = False,
    ) -> None:
        self.model_id = model_id.strip() or DEFAULT_PERSONA_SPEECH_MODEL_ID
        metadata = get_model_metadata(self.model_id)
        self._revision = metadata.revision if metadata is not None else None
        self.language = language.strip() if language and language.strip() else None
        self._processor: Optional[WhisperProcessor] = None
        self._model: Optional[WhisperModel] = None
        self._cpp_transcriber: Optional[WhisperCppTranscriber] = None
        self._device: Optional[Device] = None
        self._dtype: Optional[DType] = None
        self._is_multilingual = True
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._progress_callback = progress_callback
        self._allow_cpu = allow_cpu

    @property
    def loaded_model(self) -> Optional[WhisperLoadedModel]:
        """Return the loaded native or Transformers speech model."""
        return self._cpp_transcriber or self._model

    def preload(self) -> None:
        """Load the configured speech backend without decoding an audio snapshot."""
        self._load_model()

    def unload(self) -> None:
        """Release the Whisper model and its processor from this transcriber."""
        with self._inference_lock, self._load_lock:
            native_model = self._cpp_transcriber
            self._cpp_transcriber = None
            self._model = None
            self._processor = None
            self._device = None
            self._dtype = None
            if native_model is not None:
                native_model.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_model(self) -> None:
        """Load the configured Whisper processor and model once."""
        if self._cpp_transcriber is not None or (
            self._processor is not None and self._model is not None
        ):
            return

        with self._load_lock:
            if self._cpp_transcriber is not None or (
                self._processor is not None and self._model is not None
            ):
                return

            use_cuda = torch.cuda.is_available()
            if (
                self.model_id == DEFAULT_PERSONA_SPEECH_MODEL_ID
                and use_cuda
                and whisper_cpp_cuda_available()
            ):
                model_path = ensure_whisper_cpp_model(
                    progress_callback=self._progress_callback,
                )
                self._cpp_transcriber = WhisperCppTranscriber(
                    model_path,
                    self.language,
                    gpu_device=torch.cuda.current_device(),
                )
                _LOGGER.info("Using the CUDA-enabled whisper.cpp speech backend")
                return

            metadata = require_model_consent(self.model_id)
            self._revision = metadata.revision

            from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

            if not use_cuda and not self._allow_cpu:
                raise RuntimeError("can't load Whisper without a CUDA device")

            model_kwargs = {"revision": metadata.revision}
            # Keep Whisper's GELU in PyTorch rather than fetching a Hub kernel at preload.
            model_load_kwargs = {**model_kwargs, "use_kernels": False}
            with huggingface_progress(self._progress_callback):
                if use_cuda:
                    from transformers import BitsAndBytesConfig

                    model = cast(
                        WhisperModel,
                        AutoModelForSpeechSeq2Seq.from_pretrained(
                            self.model_id,
                            dtype=torch.bfloat16,
                            low_cpu_mem_usage=True,
                            quantization_config=BitsAndBytesConfig(
                                load_in_8bit=True,
                            ),
                            device_map="auto",
                            **model_load_kwargs,
                        ),
                    )
                    self._dtype = torch.bfloat16
                else:
                    model = cast(
                        WhisperModel,
                        AutoModelForSpeechSeq2Seq.from_pretrained(
                            self.model_id,
                            dtype=torch.float32,
                            low_cpu_mem_usage=True,
                            device_map="cpu",
                            **model_load_kwargs,
                        ),
                    )
                    self._dtype = torch.float32
                self._processor = cast(
                    WhisperProcessor,
                    AutoProcessor.from_pretrained(self.model_id, **model_kwargs),
                )
            model.eval()
            generation_config = getattr(model, "generation_config", None)
            self._is_multilingual = bool(
                getattr(generation_config, "is_multilingual", True)
            )
            self._model = model
            self._device = next(model.parameters()).device

    def _decode(
        self,
        audio: AudioChunk,
        sample_rate: int,
        return_segments: bool = False,
        initial_prompt: Optional[str] = None,
    ) -> Union[str, tuple[_WhisperSegment, ...]]:
        """Serialize one Whisper inference and decode its result."""
        with self._inference_lock:
            return self._decode_unlocked(
                audio,
                sample_rate,
                return_segments,
                initial_prompt,
            )

    def _decode_unlocked(
        self,
        audio: AudioChunk,
        sample_rate: int,
        return_segments: bool = False,
        initial_prompt: Optional[str] = None,
    ) -> Union[str, tuple[_WhisperSegment, ...]]:
        """Prepare audio, generate Whisper tokens, and decode the transcript."""
        self._load_model()
        cpp_transcriber = self._cpp_transcriber
        if cpp_transcriber is not None:
            return cpp_transcriber.transcribe(
                np.asarray(audio, dtype=np.float32),
                return_segments=return_segments,
                initial_prompt=initial_prompt,
            )

        processor = self._processor
        model = self._model
        device = self._device
        dtype = self._dtype
        if processor is None or model is None or device is None or dtype is None:
            raise RuntimeError("Whisper speech model did not initialize")

        processed = processor(
            np.asarray(audio, dtype=np.float32),
            sampling_rate=sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_features = processed.input_features

        model_inputs: dict[str, Union[torch.Tensor, str]] = {
            "input_features": input_features.to(device=device, dtype=dtype),
        }
        prompt_ids: Optional[torch.Tensor] = None
        if initial_prompt is not None and initial_prompt.strip():
            prompt_ids = processor.get_prompt_ids(
                initial_prompt.strip(),
                return_tensors="pt",
            ).to(device=device)
            model_inputs["prompt_ids"] = prompt_ids
        attention_mask = processed.attention_mask
        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask.to(device=device)
        if self._is_multilingual:
            model_inputs["task"] = "transcribe"
            if self.language is not None and self.language.lower() != "auto":
                model_inputs["language"] = self.language

        generation_logger = logging.getLogger(_TRANSFORMERS_GENERATION_LOGGER)
        warning_filter = _GenerationConfigWarningFilter()
        generation_logger.addFilter(warning_filter)
        try:
            with torch.inference_mode():
                if return_segments:
                    generated = model.generate(
                        **model_inputs,
                        return_timestamps=True,
                        return_segments=True,
                        return_token_timestamps=True,
                    )
                else:
                    generated = model.generate(**model_inputs)
        finally:
            generation_logger.removeFilter(warning_filter)

        if return_segments:
            return self._decode_segments(
                processor,
                cast(WhisperGenerationPayload, generated),
            )

        generated_ids = cast(torch.Tensor, generated)
        if prompt_ids is None:
            decoded = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
            )
        else:
            decoded = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                prompt_ids=prompt_ids,
            )
        return decoded[0].strip() if decoded else ""

    @staticmethod
    def _decode_segments(
        processor: WhisperProcessor,
        generated: WhisperGenerationPayload,
    ) -> tuple[_WhisperSegment, ...]:
        """Extract timestamped text segments from a Whisper generation result."""
        if not isinstance(generated, Mapping):
            return ()
        raw_segments = generated.get("segments")
        if not isinstance(raw_segments, Sequence) or not raw_segments:
            return ()
        if isinstance(raw_segments[0], Mapping):
            segment_items = raw_segments
        else:
            first_batch = raw_segments[0]
            if not isinstance(first_batch, Sequence):
                return ()
            segment_items = first_batch

        segments: list[_WhisperSegment] = []
        for raw_segment in segment_items:
            if not isinstance(raw_segment, Mapping):
                continue
            segment = raw_segment
            start = segment.get("start")
            end = segment.get("end")
            tokens = segment.get("tokens")
            start_value = WhisperTranscriber._timestamp_value(start)
            end_value = WhisperTranscriber._timestamp_value(end)
            if start_value is None or end_value is None:
                continue
            text = ""
            if tokens is not None:
                try:
                    token_tensor = torch.as_tensor(tokens)
                    if token_tensor.ndim == 1:
                        token_tensor = token_tensor.unsqueeze(0)
                    decoded = processor.batch_decode(
                        token_tensor,
                        skip_special_tokens=True,
                    )
                except (RuntimeError, TypeError, ValueError):
                    decoded = []
                if decoded:
                    text = decoded[0].strip()
            if text and end_value > start_value:
                words = WhisperTranscriber._decode_words(
                    processor,
                    segment,
                    start_value,
                    end_value,
                )
                segments.append(
                    _WhisperSegment(
                        text=text,
                        start=start_value,
                        end=end_value,
                        words=words,
                    )
                )
        return tuple(segments)

    @staticmethod
    def _decode_words(
        processor: WhisperProcessor,
        raw_segment: WhisperSegmentPayload,
        segment_start: float,
        segment_end: float,
    ) -> tuple[_WhisperWord, ...]:
        """Group Whisper token timestamps into word-level timing ranges."""
        tokens = raw_segment.get("tokens")
        indexes = raw_segment.get("idxs")
        result = raw_segment.get("result")
        if not isinstance(indexes, Sequence) or len(indexes) < 2:
            return ()
        if not isinstance(result, Mapping):
            return ()

        token_timestamps = result.get("token_timestamps")
        if token_timestamps is None or tokens is None:
            return ()

        try:
            start_index = int(indexes[0])
            end_index = int(indexes[1])
            timestamp_values = cast(
                Sequence[WhisperScalar], token_timestamps[start_index:end_index]
            )
            token_values = cast(Sequence[WhisperScalar], tokens)
            if len(token_values) != len(timestamp_values):
                return ()
        except (IndexError, TypeError, ValueError):
            return ()

        tokenizer = getattr(processor, "tokenizer", None)
        decode_token = getattr(tokenizer, "decode", None)
        if not callable(decode_token):
            return ()

        words: list[_WhisperWord] = []
        current_text = ""
        current_start: Optional[float] = None

        for token, timestamp in zip(token_values, timestamp_values):
            token_id = WhisperTranscriber._timestamp_value(token)
            timestamp_value = WhisperTranscriber._timestamp_value(timestamp)
            if token_id is None or timestamp_value is None:
                continue

            try:
                token_text = decode_token(
                    [int(token_id)],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            except (TypeError, ValueError):
                continue
            if not isinstance(token_text, str) or not token_text:
                continue

            timestamp_value = max(
                segment_start,
                min(segment_end, timestamp_value),
            )
            starts_word = bool(current_text) and token_text[:1].isspace()
            if starts_word:
                words.append(
                    _WhisperWord(
                        text=current_text.strip(),
                        start=max(segment_start, current_start or segment_start),
                        end=max(
                            segment_start,
                            current_start or segment_start,
                            timestamp_value,
                        ),
                    )
                )
                current_text = ""
                current_start = None

            if current_start is None:
                current_start = max(segment_start, timestamp_value)
            current_text += token_text

        if current_text.strip():
            words.append(
                _WhisperWord(
                    text=current_text.strip(),
                    start=max(segment_start, current_start or segment_start),
                    end=max(segment_start, current_start or segment_start, segment_end),
                )
            )

        return tuple(word for word in words if word.text and word.end >= word.start)

    @staticmethod
    def _timestamp_value(value: Optional[WhisperScalar]) -> Optional[float]:
        """Convert a Python or tensor scalar into a timestamp."""
        if isinstance(value, (int, float, np.number)):
            return float(value)
        if value is None or not isinstance(value, torch.Tensor):
            return None
        converted = value.item()
        return float(converted) if isinstance(converted, (int, float)) else None

    def transcribe(
        self,
        audio: AudioChunk,
        sample_rate: int,
        *,
        initial_prompt: Optional[str] = None,
    ) -> str:
        """Transcribe one captured microphone snapshot.

        Args:
            audio: Mono or multichannel microphone audio samples.
            sample_rate: Sample rate of the captured audio in hertz.
            initial_prompt: Optional short text hint for names or terms that may
                appear in this audio. It biases spelling but does not detect speech.

        Returns:
            str: The transcribed speech, or an empty string when no audio is available.

        Raises:
            ValueError: If the captured audio is not one- or two-dimensional.
        """
        if len(audio) <= 0:
            return ""

        mono_audio = np.asarray(audio, dtype=np.float32)
        if mono_audio.ndim == 2:
            mono_audio = np.asarray(
                np.mean(mono_audio, axis=1, dtype=np.float32),
                dtype=np.float32,
            )
        if mono_audio.ndim != 1:
            raise ValueError("Whisper speech input must be mono audio")
        if sample_rate != WHISPER_SAMPLE_RATE:
            resampled = resample_audio(
                mono_audio,
                sample_rate,
                WHISPER_SAMPLE_RATE,
            )
            mono_audio = np.asarray(
                np.mean(resampled, axis=1, dtype=np.float32),
                dtype=np.float32,
            )
        decoded = self._decode(
            mono_audio,
            WHISPER_SAMPLE_RATE,
            initial_prompt=initial_prompt,
        )
        return decoded if isinstance(decoded, str) else ""

    def transcribe_segments(
        self,
        audio: AudioChunk,
        sample_rate: int,
    ) -> tuple[_WhisperSegment, ...]:
        """Transcribe speech and return timestamped Whisper segments.

        Args:
            audio: Mono or multichannel audio samples.
            sample_rate: Sample rate of the audio in hertz.

        Returns:
            tuple[_WhisperSegment, ...]: Timestamped speech segments, or an empty
                tuple when Whisper does not provide segment timestamps.

        Raises:
            ValueError: If the audio is not one- or two-dimensional.
        """
        if len(audio) <= 0:
            return ()

        mono_audio = np.asarray(audio, dtype=np.float32)
        if mono_audio.ndim == 2:
            mono_audio = np.asarray(
                np.mean(mono_audio, axis=1, dtype=np.float32),
                dtype=np.float32,
            )
        if mono_audio.ndim != 1:
            raise ValueError("Whisper speech input must be mono audio")
        if sample_rate != WHISPER_SAMPLE_RATE:
            resampled = resample_audio(mono_audio, sample_rate, WHISPER_SAMPLE_RATE)
            mono_audio = np.asarray(
                np.mean(resampled, axis=1, dtype=np.float32)
                if np.asarray(resampled).ndim == 2
                else resampled,
                dtype=np.float32,
            )
        try:
            result = self._decode(
                mono_audio,
                WHISPER_SAMPLE_RATE,
                return_segments=True,
            )
        except (ModelConsentDeclined, ModelConsentRequired):
            raise
        except (RuntimeError, TypeError, ValueError):
            return ()
        return result if isinstance(result, tuple) else ()
