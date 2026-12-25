# SPDX-License-Identifier: Apache-2.0
"""Tests for the optional native Whisper backend."""

import hashlib
from types import SimpleNamespace
from typing import Union, Optional, cast
from pathlib import Path
from unittest import mock
from dataclasses import dataclass
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from celune.persona import cpp
from celune.persona.cpp import (
    WhisperCppModel,
    WhisperCppSegment,
    WhisperCppBindings,
    WhisperCppTokenData,
    WhisperCppTranscriber,
)
from celune.dataclasses.asr import WhisperWord, WhisperSegment


@dataclass(frozen=True)
class _FakeSegment:
    """One fixed native segment returned by the test model."""

    t0: int
    t1: int
    text: str


@dataclass(frozen=True)
class _FakeTokenData:
    """One fixed token interval returned by the test bindings."""

    t0: int
    t1: int


class TestWhisperCppModel:
    """Verify native model selection, integrity, and timestamp adaptation."""

    def test_cuda_detection_requires_a_nonzero_architecture(self) -> None:
        """Select native inference only for a CUDA-enabled extension."""
        with mock.patch(
            "celune.persona.cpp.importlib.import_module",
            return_value=SimpleNamespace(
                Model=SimpleNamespace(
                    system_info=lambda: "WHISPER : CUDA : ARCHS = 1200 | CPU : AVX2 = 1"
                )
            ),
        ):
            assert cpp.whisper_cpp_cuda_available()

        with mock.patch(
            "celune.persona.cpp.importlib.import_module",
            return_value=SimpleNamespace(
                Model=SimpleNamespace(
                    system_info=lambda: "WHISPER : CUDA : ARCHS = 0 | CPU : AVX2 = 1"
                )
            ),
        ):
            assert not cpp.whisper_cpp_cuda_available()

        with mock.patch(
            "celune.persona.cpp.importlib.import_module",
            side_effect=ModuleNotFoundError,
        ):
            assert not cpp.whisper_cpp_cuda_available()

    def test_model_download_is_consent_gated_and_hash_verified(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Retry one corrupted download and return only the pinned bytes."""
        content = b"verified whisper model"
        monkeypatch.setattr(cpp, "WHISPER_CPP_MODEL_SIZE", len(content))
        monkeypatch.setattr(
            cpp,
            "WHISPER_CPP_MODEL_SHA256",
            hashlib.sha256(content).hexdigest(),
        )
        downloads: list[bool] = []

        def download(
            model_dir: Path,
            force_download: bool,
            _progress: Optional[Callable[[Optional[float], Optional[float]], None]],
        ) -> Path:
            downloads.append(force_download)
            model_path = model_dir / cpp.WHISPER_CPP_MODEL_FILENAME
            model_path.write_bytes(content if force_download else b"corrupt")
            return model_path

        with mock.patch("celune.persona.cpp.require_model_consent") as consent:
            path = cpp.ensure_whisper_cpp_model(tmp_path, downloader=download)

        consent.assert_called_once_with(
            cpp.WHISPER_CPP_MODEL_ID,
            cpp.WHISPER_CPP_MODEL_REVISION,
        )
        assert downloads == [False, True]
        assert path.read_bytes() == content

    def test_missing_consent_prevents_cache_and_download_access(
        self,
        tmp_path: Path,
    ) -> None:
        """Check consent before inspecting or writing the local model cache."""
        downloader = mock.Mock()
        with (
            mock.patch(
                "celune.persona.cpp.require_model_consent",
                side_effect=RuntimeError("consent required"),
            ),
            pytest.raises(RuntimeError, match="consent required"),
        ):
            cpp.ensure_whisper_cpp_model(tmp_path, downloader=downloader)

        downloader.assert_not_called()
        assert not (tmp_path / "whisper-cpp").exists()

    def test_native_transcriber_preserves_segment_and_word_times(self) -> None:
        """Convert native centisecond timestamps into Celune's ASR records."""
        token_texts = ("[_BEG_]", " Hello", " world", ".")
        token_times = ((0, 0), (10, 42), (44, 80), (82, 90))
        model_calls: list[dict[str, Union[bool, int, str]]] = []

        class FakeModel:
            """Return one segment and capture native options."""

            _ctx = object()

            @property
            def ctx(self) -> object:
                """Return the fixed native context used by token decoding."""
                return self._ctx

            @staticmethod
            def transcribe(
                _media: np.ndarray,
                **kwargs: Union[bool, int, str],
            ) -> Sequence[WhisperCppSegment]:
                """Capture options and return the expected fixed segment."""
                model_calls.append(kwargs)
                return cast(
                    Sequence[WhisperCppSegment],
                    [_FakeSegment(t0=10, t1=100, text="Hello world.")],
                )

        log_callbacks: list[Callable[[int, str], None]] = []

        class FakeBindings:
            """Expose fixed tokens and capture the native log callback."""

            @staticmethod
            def whisper_log_set(
                callback: Optional[Callable[[int, str], None]],
            ) -> None:
                """Retain the process-wide callback configured by the adapter."""
                assert callback is not None
                log_callbacks.append(callback)

            @staticmethod
            def whisper_full_n_tokens(_context: object, _segment_index: int) -> int:
                """Return the number of fixed test tokens."""
                return len(token_texts)

            @staticmethod
            def whisper_full_get_token_text(
                _context: object,
                _segment_index: int,
                token_index: int,
            ) -> str:
                """Return the visible text for one fixed token."""
                return token_texts[token_index]

            @staticmethod
            def whisper_full_get_token_data(
                _context: object,
                _segment_index: int,
                token_index: int,
            ) -> WhisperCppTokenData:
                """Return centisecond timing for one fixed token."""
                start, end = token_times[token_index]
                return cast(WhisperCppTokenData, _FakeTokenData(t0=start, t1=end))

        factory_arguments: dict[
            str, Union[bool, int, str, dict[str, Union[bool, int]]]
        ] = {}

        def model_factory(
            **kwargs: Union[bool, int, str, dict[str, Union[bool, int]]],
        ) -> WhisperCppModel:
            assert len(log_callbacks) == 1
            factory_arguments.update(kwargs)
            return cast(WhisperCppModel, FakeModel())

        transcriber = WhisperCppTranscriber(
            Path("whisper-model.bin"),
            "auto",
            model_factory=model_factory,
            bindings=cast(WhisperCppBindings, FakeBindings()),
        )

        assert (
            transcriber.transcribe(
                np.ones(1600, dtype=np.float32),
                initial_prompt="Mira",
            )
            == "Hello world."
        )
        assert transcriber.transcribe(
            np.ones(1600, dtype=np.float32),
            return_segments=True,
        ) == (
            WhisperSegment(
                text="Hello world.",
                start=0.1,
                end=1.0,
                words=(
                    WhisperWord(text="Hello", start=0.1, end=0.44),
                    WhisperWord(text="world.", start=0.44, end=1.0),
                ),
            ),
        )
        assert len(log_callbacks) == 1
        assert log_callbacks[0](2, "whisper.cpp native output") is None
        assert factory_arguments["context_params"] == {
            "use_gpu": True,
            "flash_attn": True,
            "gpu_device": 0,
        }
        assert model_calls[0]["initial_prompt"] == "Mira"
        assert model_calls[1]["initial_prompt"] == ""
        assert model_calls[0]["no_timestamps"] is True
        assert model_calls[0]["token_timestamps"] is False
        assert model_calls[1]["no_timestamps"] is False
        assert model_calls[1]["token_timestamps"] is True

    def test_native_unload_is_reported_as_unmeasured_by_pytorch(self) -> None:
        """Release the model and keep native allocations out of fake zero totals."""

        class FakeModel:
            """Return no segments for unload status checks."""

            _ctx = object()

            @staticmethod
            def transcribe(
                _media: np.ndarray,
                **_kwargs: Union[bool, int, str],
            ) -> Sequence[WhisperCppSegment]:
                """Return an empty native result."""
                return []

        class FakeBindings:
            """Expose an empty token stream for unload status checks."""

            @staticmethod
            def whisper_log_set(
                _callback: Optional[Callable[[int, str], None]],
            ) -> None:
                """Ignore the process-wide log callback in unload checks."""

            @staticmethod
            def whisper_full_n_tokens(_context: object, _segment_index: int) -> int:
                """Return zero tokens."""
                return 0

            @staticmethod
            def whisper_full_get_token_text(
                _context: object,
                _segment_index: int,
                _token_index: int,
            ) -> str:
                """Return empty text for the absent token."""
                return ""

            @staticmethod
            def whisper_full_get_token_data(
                _context: object,
                _segment_index: int,
                _token_index: int,
            ) -> WhisperCppTokenData:
                """Return empty timing for the absent token."""
                return cast(WhisperCppTokenData, _FakeTokenData(t0=0, t1=0))

        def model_factory(**_kwargs: Union[bool, int, str]) -> WhisperCppModel:
            return cast(WhisperCppModel, FakeModel())

        transcriber = WhisperCppTranscriber(
            Path("whisper-model.bin"),
            None,
            model_factory=model_factory,
            bindings=cast(WhisperCppBindings, FakeBindings()),
        )

        report = transcriber.component_vram_report("speech/whisper")
        assert report["loaded"] is True
        assert report["available"] is False
        transcriber.unload()
        assert transcriber.component_vram_report("speech/whisper")["loaded"] is False
