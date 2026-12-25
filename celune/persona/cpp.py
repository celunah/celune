# SPDX-License-Identifier: Apache-2.0
"""Pinned whisper.cpp model acquisition and native transcription adapter."""

from __future__ import annotations

import re
import hashlib
import logging
import importlib
from typing import Union, Optional, Protocol, cast
from pathlib import Path
from collections.abc import Callable, Sequence

import numpy as np

from ..paths import app_data_dir, huggingface_progress
from ..registry.asr import (
    WHISPER_CPP_MODEL_ID,
    WHISPER_CPP_MODEL_SIZE,
    WHISPER_CPP_MODEL_SHA256,
    WHISPER_CPP_MODEL_FILENAME,
    WHISPER_CPP_MODEL_REVISION,
)
from ..dataclasses.asr import WhisperWord, WhisperSegment
from ..registry.consent import require_model_consent

_LOGGER = logging.getLogger(__name__)
_MODEL_CACHE_NAME = "whisper-cpp"
_CUDA_ARCHITECTURES = re.compile(r"CUDA\s*:\s*ARCHS\s*=\s*([0-9, ]+)")


class WhisperCppTokenData(Protocol):
    """Timestamp fields exposed by whisper.cpp token metadata."""

    t0: int
    t1: int


class WhisperCppSegment(Protocol):
    """Segment fields exposed by the pywhispercpp binding."""

    t0: int
    t1: int
    text: str


class WhisperCppBindings(Protocol):
    """Native logging and token access used by the adapter."""

    def whisper_log_set(
        self,
        callback: Optional[Callable[[int, str], None]],
    ) -> None:
        """Set the process-wide native Whisper logging callback."""

    def whisper_full_n_tokens(self, context: object, segment_index: int) -> int:
        """Return the number of decoded tokens in one segment."""

    def whisper_full_get_token_text(
        self,
        context: object,
        segment_index: int,
        token_index: int,
    ) -> str:
        """Return one decoded token's visible text."""

    def whisper_full_get_token_data(
        self,
        context: object,
        segment_index: int,
        token_index: int,
    ) -> WhisperCppTokenData:
        """Return one decoded token's alignment timestamps."""


class WhisperCppModel(Protocol):
    """Native model operations used by the adapter."""

    _ctx: object

    def transcribe(
        self,
        media: np.ndarray,
        *,
        n_threads: int,
        language: str,
        no_context: bool,
        initial_prompt: str,
        no_timestamps: bool,
        token_timestamps: bool,
        print_progress: bool,
        print_realtime: bool,
        print_timestamps: bool,
    ) -> Sequence[WhisperCppSegment]:
        """Transcribe normalized mono audio and return timestamped segments."""

    @property
    def ctx(self) -> object:
        """Return the native whisper.cpp context handle."""
        return self._ctx


WhisperCppDownloader = Callable[
    [Path, bool, Optional[Callable[[Optional[float], Optional[float]], None]]],
    Path,
]


def whisper_cpp_cuda_available() -> bool:
    """Return whether the optional pywhispercpp build includes CUDA support."""
    try:
        module = importlib.import_module("pywhispercpp.model")
        model_factory = module.Model
        system_info = model_factory.system_info()
    except ModuleNotFoundError:
        return False
    except (AttributeError, ImportError, OSError, RuntimeError) as error:
        _LOGGER.warning("Can't inspect the whisper.cpp runtime: %s", error)
        return False

    if not isinstance(system_info, str):
        return False
    match = _CUDA_ARCHITECTURES.search(system_info)
    if match is None:
        return False
    return any(
        int(architecture)
        for architecture in match.group(1).split(",")
        if architecture.strip()
    )


def ensure_whisper_cpp_model(
    cache_root: Optional[Path] = None,
    *,
    downloader: Optional[WhisperCppDownloader] = None,
    progress_callback: Optional[
        Callable[[Optional[float], Optional[float]], None]
    ] = None,
) -> Path:
    """Return the pinned Q5_0 model after consent and SHA-256 verification.

    Args:
        cache_root: Optional cache root, primarily for isolated tests.
        downloader: Optional download seam accepting the target directory,
            force-download flag, and progress callback.
        progress_callback: Optional callback receiving download progress values.

    Returns:
        Path: The verified local model file.

    Raises:
        ModelConsentDeclined: If the user declines model use.
        ModelConsentRequired: If consent has not been recorded.
        RuntimeError: If the pinned artifact fails its size or SHA-256 check.
    """
    require_model_consent(WHISPER_CPP_MODEL_ID, WHISPER_CPP_MODEL_REVISION)

    root = cache_root or (app_data_dir(create=True) / "models" / "asr")
    model_dir = root / _MODEL_CACHE_NAME / WHISPER_CPP_MODEL_REVISION
    model_path = model_dir / WHISPER_CPP_MODEL_FILENAME
    if _verified_model(model_path):
        return model_path

    model_dir.mkdir(parents=True, exist_ok=True)
    download = downloader or _download_whisper_cpp_model
    downloaded_path = download(model_dir, False, progress_callback)
    if not _verified_model(downloaded_path):
        downloaded_path = download(model_dir, True, progress_callback)
    if not _verified_model(downloaded_path):
        raise RuntimeError("Whisper.cpp model failed its pinned integrity check")
    return downloaded_path


def _download_whisper_cpp_model(
    model_dir: Path,
    force_download: bool,
    progress_callback: Optional[Callable[[Optional[float], Optional[float]], None]],
) -> Path:
    """Fetch one model file from its pinned Hugging Face revision."""
    hub = importlib.import_module("huggingface_hub")
    download = cast(Callable[..., str], hub.hf_hub_download)

    with huggingface_progress(progress_callback):
        path = download(
            repo_id=WHISPER_CPP_MODEL_ID,
            filename=WHISPER_CPP_MODEL_FILENAME,
            revision=WHISPER_CPP_MODEL_REVISION,
            local_dir=str(model_dir),
            force_download=force_download,
        )
    return Path(path)


def _verified_model(path: Path) -> bool:
    """Return whether a cached file matches its pinned size and digest."""
    try:
        if path.stat().st_size != WHISPER_CPP_MODEL_SIZE:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == WHISPER_CPP_MODEL_SHA256
    except OSError:
        return False


def _discard_whisper_cpp_log(_level: int, _message: str) -> None:
    """Discard native Whisper logs before they reach Celune's stderr capture."""


class WhisperCppTranscriber:
    """Run pinned large-v3 Turbo Q5_0 inference through pywhispercpp."""

    backend_name = "whisper.cpp"
    device = "CUDA (native allocator)"

    def __init__(
        self,
        model_path: Path,
        language: Optional[str],
        *,
        model_factory: Optional[Callable[..., WhisperCppModel]] = None,
        bindings: Optional[WhisperCppBindings] = None,
        thread_count: int = 6,
        gpu_device: int = 0,
    ) -> None:
        if model_factory is None or bindings is None:
            module = importlib.import_module("pywhispercpp.model")
            if model_factory is None:
                model_factory = cast(
                    Callable[..., WhisperCppModel],
                    module.Model,
                )
            if bindings is None:
                bindings = cast(WhisperCppBindings, module.pw)

        self._bindings = bindings
        # whisper.cpp uses a process-wide native callback. Keep its output out of
        # Celune's stderr capture, where it would be misclassified as warnings.
        bindings.whisper_log_set(_discard_whisper_cpp_log)
        self._language = _normalize_language(language)
        self._thread_count = max(1, thread_count)
        self._model: Optional[WhisperCppModel] = model_factory(
            model=str(model_path),
            context_params={
                "use_gpu": True,
                "flash_attn": True,
                "gpu_device": gpu_device,
            },
            n_threads=self._thread_count,
            print_progress=False,
            print_realtime=False,
            print_timestamps=False,
            redirect_whispercpp_logs_to=None,
        )

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        return_segments: bool = False,
        initial_prompt: Optional[str] = None,
    ) -> Union[str, tuple[WhisperSegment, ...]]:
        """Transcribe one mono 16 kHz audio buffer.

        Args:
            audio: Normalized mono float32 audio at 16 kHz.
            return_segments: Whether to retain segment and word timestamps.
            initial_prompt: Optional text hint for proper names or vocabulary.

        Returns:
            Union[str, tuple[WhisperSegment, ...]]: Transcript text or timed
            segments with word-level timing.

        Raises:
            RuntimeError: If the native model was unloaded before inference.
        """
        model = self._model
        if model is None:
            raise RuntimeError("whisper.cpp model is not loaded")

        native_segments = model.transcribe(
            np.asarray(audio, dtype=np.float32),
            n_threads=self._thread_count,
            language=self._language,
            no_context=True,
            initial_prompt=(
                initial_prompt.strip()
                if initial_prompt is not None and initial_prompt.strip()
                else ""
            ),
            no_timestamps=not return_segments,
            token_timestamps=return_segments,
            print_progress=False,
            print_realtime=False,
            print_timestamps=False,
        )
        if not return_segments:
            return " ".join(segment.text.strip() for segment in native_segments).strip()

        context = model.ctx
        decoded: list[WhisperSegment] = []
        for segment_index, segment in enumerate(native_segments):
            start = max(0.0, segment.t0 / 100.0)
            end = max(start, segment.t1 / 100.0)
            text = segment.text.strip()
            if not text or end <= start:
                continue
            words = self._decode_words(context, segment_index, start, end)
            decoded.append(
                WhisperSegment(
                    text=text,
                    start=start,
                    end=end,
                    words=words,
                )
            )
        return tuple(decoded)

    def unload(self) -> None:
        """Release the native model and its CUDA allocations."""
        self._model = None

    def component_vram_report(self, name: str) -> dict[str, Union[bool, int, str]]:
        """Report native CUDA allocation as unmeasured by PyTorch."""
        return {
            "name": name,
            "loaded": self._model is not None,
            "available": False,
            "device": self.device,
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "peak_allocated_bytes": 0,
            "tensor_count": 0,
        }

    def _decode_words(
        self,
        context: object,
        segment_index: int,
        segment_start: float,
        segment_end: float,
    ) -> tuple[WhisperWord, ...]:
        """Group the aligned native token stream into word timing ranges."""
        word_records: list[WhisperWord] = []
        current_text = ""
        current_start: Optional[float] = None
        token_count = self._bindings.whisper_full_n_tokens(context, segment_index)

        for token_index in range(token_count):
            token_text = self._bindings.whisper_full_get_token_text(
                context,
                segment_index,
                token_index,
            )
            if not token_text or token_text.startswith("[_"):
                continue
            token_data = self._bindings.whisper_full_get_token_data(
                context,
                segment_index,
                token_index,
            )
            start = max(segment_start, min(segment_end, token_data.t0 / 100.0))
            starts_word = bool(current_text) and token_text[:1].isspace()
            if starts_word:
                self._append_word(
                    word_records,
                    current_text,
                    current_start,
                    start,
                    segment_start,
                    segment_end,
                )
                current_text = ""
                current_start = None

            if current_start is None:
                current_start = start
            current_text += token_text

        self._append_word(
            word_records,
            current_text,
            current_start,
            segment_end,
            segment_start,
            segment_end,
        )
        return tuple(word_records)

    @staticmethod
    def _append_word(
        words: list[WhisperWord],
        text: str,
        start: Optional[float],
        end: Optional[float],
        segment_start: float,
        segment_end: float,
    ) -> None:
        """Append one nonempty word with clamped segment-relative timing."""
        normalized = text.strip()
        if not normalized:
            return
        normalized_start = max(
            segment_start,
            start if start is not None else segment_start,
        )
        normalized_end = max(
            normalized_start,
            end if end is not None else segment_end,
        )
        words.append(
            WhisperWord(
                text=normalized,
                start=normalized_start,
                end=min(segment_end, normalized_end),
            )
        )


def _normalize_language(language: Optional[str]) -> str:
    """Convert automatic or blank language selections to whisper.cpp's default."""
    normalized = language.strip() if language else ""
    return "" if normalized.lower() == "auto" else normalized
