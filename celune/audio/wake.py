# SPDX-License-Identifier: Apache-2.0
"""Consent-gated English wake-word assets and Sherpa-ONNX adapter."""

from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from collections.abc import Callable, Sequence
from typing import Protocol, cast

import httpx
import numpy as np

from .resampling import StreamingResampler
from ..paths import app_data_dir
from ..registry.asr import (
    KWS_WAKE_MODEL_ID,
    KWS_WAKE_MODEL_REVISION,
    KWS_WAKE_MODEL_URL,
)
from ..registry.consent import require_model_consent
from ..typing.aliases import AudioChunk

KWS_SAMPLE_RATE = 16000
DEFAULT_WAKE_WORD = "Cel"
DEFAULT_WAKE_PREFIXES = ("hey", "alright")
_MODEL_DIR_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_MODEL_FILE_BYTES = 32 * 1024 * 1024
_MODEL_FILES = (
    "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "tokens.txt",
    "bpe.model",
)


class _OnlineStream(Protocol):
    """Minimal streaming contract exposed by sherpa-onnx."""

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        """Append mono samples to this streaming recognizer."""
        raise NotImplementedError("protocol not defined")


class _KeywordSpotter(Protocol):
    """Minimal keyword-spotting operations used by this adapter."""

    def create_stream(self) -> _OnlineStream:
        """Create a stream with the configured wake phrases."""
        raise NotImplementedError("protocol not defined")

    def is_ready(self, stream: _OnlineStream) -> bool:
        """Return whether the stream has enough frames to decode."""
        raise NotImplementedError("protocol not defined")

    def decode_stream(self, stream: _OnlineStream) -> None:
        """Decode the next available frames."""
        raise NotImplementedError("protocol not defined")

    def get_result(self, stream: _OnlineStream) -> str:
        """Return one detected keyword, or an empty string."""
        raise NotImplementedError("protocol not defined")

    def reset_stream(self, stream: _OnlineStream) -> None:
        """Reset the stream after a detected keyword."""
        raise NotImplementedError("protocol not defined")


KeywordSpotterFactory = Callable[..., _KeywordSpotter]
KeywordTokenizer = Callable[..., object]
ArchiveDownloader = Callable[[str, Path], None]


def require_wake_runtime() -> object:
    """Load the optional Sherpa runtime before acquiring model assets."""
    try:
        return importlib.import_module("sherpa_onnx")
    except ImportError as error:
        raise RuntimeError(
            "Wake-word detection requires the optional 'duplex-voice' extra"
        ) from error


def wake_phrases(
    wake_word: str = DEFAULT_WAKE_WORD,
    prefixes: Sequence[str] = DEFAULT_WAKE_PREFIXES,
) -> tuple[str, ...]:
    """Return the bare wake word and each configured spoken prefix.

    Args:
        wake_word: The name spoken to activate Celune.
        prefixes: Optional words that may precede the name, such as ``hey``.

    Returns:
        tuple[str, ...]: Unique phrases in detection order.

    Raises:
        ValueError: If the wake word or a configured prefix is invalid.
    """
    word = _clean_phrase(wake_word, "wake word")
    result = [word]
    seen = {word.casefold()}
    for prefix in prefixes:
        clean_prefix = _clean_phrase(prefix, "wake prefix")
        phrase = f"{clean_prefix} {word}"
        key = phrase.casefold()
        if key not in seen:
            seen.add(key)
            result.append(phrase)
    return tuple(result)


def ensure_wake_model(
    cache_root: Path | None = None,
    *,
    downloader: ArchiveDownloader | None = None,
) -> Path:
    """Obtain the pinned KWS model after the standard consent flow succeeds.

    Consent is checked before even consulting the cache. A missing consent
    handler raises ``ModelConsentRequired`` and therefore cannot start a model
    download. The release archive is verified against its pinned SHA-256 before
    any model file is installed.

    Args:
        cache_root: Test seam or alternate root for the local model cache.
        downloader: Optional test seam for fetching the pinned release archive.

    Returns:
        Path: Directory containing the verified KWS model files.

    Raises:
        ModelConsentRequired: If the user has not acknowledged the model terms.
        ModelConsentDeclined: If the user declines the terms.
        RuntimeError: If the release archive is invalid or incomplete.
    """
    require_model_consent(KWS_WAKE_MODEL_ID, KWS_WAKE_MODEL_REVISION)

    root = cache_root or (app_data_dir(create=True) / "models" / "wake-word")
    model_dir = root / _MODEL_DIR_NAME / KWS_WAKE_MODEL_REVISION
    if _cached_model_is_valid(model_dir):
        return model_dir

    root.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix="celune-kws-", dir=root))
    archive_path = temporary_root / "model.tar.bz2"
    extracted_dir = temporary_root / "model"
    extracted_dir.mkdir()
    download = downloader or _download_archive
    try:
        download(KWS_WAKE_MODEL_URL, archive_path)
        actual_digest = _sha256_file(archive_path)
        if actual_digest != KWS_WAKE_MODEL_REVISION:
            raise RuntimeError(
                "Sherpa wake-word model archive failed its pinned SHA-256 check"
            )
        _extract_model_files(archive_path, extracted_dir)
        (extracted_dir / ".artifact-sha256").write_text(
            KWS_WAKE_MODEL_REVISION,
            encoding="ascii",
        )
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        if model_dir.exists():
            shutil.rmtree(model_dir)
        os.replace(extracted_dir, model_dir)
        return model_dir
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


def _cached_model_is_valid(model_dir: Path) -> bool:
    """Return whether all required files came from the pinned archive."""
    try:
        if (model_dir / ".artifact-sha256").read_text(encoding="ascii") != (
            KWS_WAKE_MODEL_REVISION
        ):
            return False
        return all((model_dir / name).is_file() for name in _MODEL_FILES)
    except OSError:
        return False


def _download_archive(url: str, destination: Path) -> None:
    """Stream one bounded release asset to a temporary file."""
    total = 0
    timeout = httpx.Timeout(120.0, connect=15.0)
    with httpx.stream(
        "GET",
        url,
        follow_redirects=True,
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            for block in response.iter_bytes(chunk_size=1024 * 1024):
                total += len(block)
                if total > _MAX_ARCHIVE_BYTES:
                    raise RuntimeError("wake-word model archive exceeds size limit")
                output.write(block)


def _sha256_file(path: Path) -> str:
    """Hash one downloaded file without retaining the archive in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_model_files(archive_path: Path, destination: Path) -> None:
    """Extract only expected regular files and reject unsafe archive members."""
    extracted: set[str] = set()
    try:
        with tarfile.open(archive_path, mode="r:bz2") as archive:
            for member in archive.getmembers():
                member_path = PurePosixPath(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise RuntimeError(
                        "wake-word model archive contains an unsafe path"
                    )
                filename = member_path.name
                if filename not in _MODEL_FILES:
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise RuntimeError(
                        "wake-word model archive contains an unsafe model file"
                    )
                if filename in extracted:
                    raise RuntimeError(
                        "wake-word model archive contains duplicate files"
                    )
                if member.size <= 0 or member.size > _MAX_MODEL_FILE_BYTES:
                    raise RuntimeError("wake-word model file has an invalid size")
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError("wake-word model file could not be read")
                with source, (destination / filename).open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                extracted.add(filename)
    except (OSError, tarfile.TarError) as error:
        raise RuntimeError(
            "wake-word model archive is not a valid bzip2 tar"
        ) from error

    missing = set(_MODEL_FILES) - extracted
    if missing:
        raise RuntimeError(
            "wake-word model archive is incomplete: " + ", ".join(sorted(missing))
        )


def _clean_phrase(value: object, label: str) -> str:
    """Normalize and validate one English keyword phrase."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be text")
    phrase = " ".join(value.strip().split())
    if not phrase or len(phrase) > 80 or any(char in phrase for char in "@:#"):
        raise ValueError(f"{label} is invalid")
    return phrase


class SherpaWakeWordSpotter:
    """Single-threaded streaming adapter for the optional sherpa-onnx KWS API."""

    def __init__(
        self,
        model_dir: Path,
        phrases: Sequence[str] | None = None,
        *,
        spotter_factory: KeywordSpotterFactory | None = None,
        tokenizer: KeywordTokenizer | None = None,
    ) -> None:
        """Load a CPU KWS stream for the supplied wake phrase alternatives.

        Args:
            model_dir: Directory returned by :func:`ensure_wake_model`.
            phrases: Phrases to recognize. Defaults to Cel, Hey Cel, and Alright Cel.
            spotter_factory: Optional injected provider constructor for tests.
            tokenizer: Optional injected token conversion function for tests.

        Raises:
            FileNotFoundError: If a required model file is missing.
            RuntimeError: If the optional sherpa-onnx runtime is unavailable.
        """
        self._model_dir = model_dir
        self._phrases = tuple(phrases or wake_phrases())
        self._phrase_lookup: dict[str, str] = {}
        for phrase in self._phrases:
            clean = _clean_phrase(phrase, "wake phrase")
            key = _keyword_label(clean).replace("_", " ").casefold()
            self._phrase_lookup[key] = clean

        paths = {name: model_dir / name for name in _MODEL_FILES}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "missing sherpa wake-word files: " + ", ".join(missing)
            )

        provider_module = (
            require_wake_runtime()
            if spotter_factory is None or tokenizer is None
            else None
        )
        if spotter_factory is None:
            factory = getattr(provider_module, "KeywordSpotter", None)
            if not callable(factory):
                raise RuntimeError("sherpa-onnx KeywordSpotter is unavailable")
            spotter_factory = cast(KeywordSpotterFactory, factory)
        if tokenizer is None:
            token_function = getattr(provider_module, "text2token", None)
            if not callable(token_function):
                raise RuntimeError("sherpa-onnx keyword tokenizer is unavailable")
            tokenizer = token_function

        uppercase_phrases = [phrase.upper() for phrase in self._phrases]
        tokenized = tokenizer(
            uppercase_phrases,
            tokens=str(paths["tokens.txt"]),
            tokens_type="bpe",
            bpe_model=str(paths["bpe.model"]),
        )
        if not isinstance(tokenized, Sequence) or len(tokenized) != len(self._phrases):
            raise RuntimeError("sherpa-onnx returned invalid wake keyword tokens")

        keyword_lines: list[str] = []
        for phrase, token_sequence in zip(self._phrases, tokenized, strict=True):
            if not isinstance(token_sequence, Sequence) or not token_sequence:
                raise RuntimeError("sherpa-onnx returned an empty wake keyword")
            tokens = [str(token) for token in token_sequence]
            keyword_lines.append(f"{' '.join(tokens)} @{_keyword_label(phrase)}")

        # The provider reads this file lazily, so keep its directory until close().
        temporary_dir = tempfile.TemporaryDirectory(  # pylint: disable=consider-using-with
            prefix="celune-keywords-"
        )
        self._temporary_dir = temporary_dir
        keywords_file = Path(temporary_dir.name) / "keywords.txt"
        keywords_file.write_text("\n".join(keyword_lines) + "\n", encoding="utf-8")
        try:
            self._spotter = spotter_factory(
                encoder=str(paths[_MODEL_FILES[0]]),
                decoder=str(paths[_MODEL_FILES[1]]),
                joiner=str(paths[_MODEL_FILES[2]]),
                tokens=str(paths["tokens.txt"]),
                keywords_file=str(keywords_file),
                num_threads=1,
                provider="cpu",
            )
            self._stream = self._spotter.create_stream()
            self._source_sample_rate: int | None = None
            self._resampler: StreamingResampler | None = None
        except Exception:
            temporary_dir.cleanup()
            raise

    @property
    def phrases(self) -> tuple[str, ...]:
        """Return the phrases recognized by this KWS instance."""
        return self._phrases

    def process(self, audio: AudioChunk, sample_rate: int) -> str | None:
        """Feed one microphone frame and return a detected phrase, if any.

        Args:
            audio: Mono or frame-major microphone samples.
            sample_rate: Sample rate of ``audio``.

        Returns:
            str | None: The canonical configured phrase after a detection.

        Raises:
            ValueError: If the sample rate or audio geometry is invalid.
        """
        if sample_rate <= 0:
            raise ValueError("wake-word sample rate must be positive")
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim == 2:
            if samples.shape[1] == 0:
                raise ValueError("wake-word audio must have at least one channel")
            samples = np.mean(samples, axis=1, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("wake-word audio must be mono or frame-major audio")
        if samples.size == 0:
            return None
        if sample_rate != KWS_SAMPLE_RATE:
            if self._source_sample_rate != sample_rate or self._resampler is None:
                self._source_sample_rate = sample_rate
                self._resampler = StreamingResampler(sample_rate, KWS_SAMPLE_RATE)
            samples = self._resampler.process(samples)
        else:
            self._source_sample_rate = sample_rate
            self._resampler = None
        if samples.size == 0:
            return None
        self._stream.accept_waveform(
            KWS_SAMPLE_RATE,
            np.ascontiguousarray(samples, dtype=np.float32),
        )

        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            result = self._spotter.get_result(self._stream).strip()
            if result:
                self.reset()
                return self._phrase_lookup.get(
                    result.replace("_", " ").casefold(),
                    result.replace("_", " "),
                )
        return None

    def reset(self) -> None:
        """Reset the recognizer and resampling state without unloading its model."""
        self._spotter.reset_stream(self._stream)
        if (
            self._source_sample_rate is not None
            and self._source_sample_rate != KWS_SAMPLE_RATE
        ):
            self._resampler = StreamingResampler(
                self._source_sample_rate,
                KWS_SAMPLE_RATE,
            )

    def close(self) -> None:
        """Release the provider and temporary keyword file state."""
        self._temporary_dir.cleanup()


def _keyword_label(phrase: str) -> str:
    """Return the stable Sherpa label for one phrase."""
    return "_".join(phrase.strip().upper().split())
