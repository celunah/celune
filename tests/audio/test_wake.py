# SPDX-License-Identifier: Apache-2.0
"""Tests for wake-word configuration, consent, extraction, and adapter behavior."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path
from unittest import mock
from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest

from celune.audio import wake
from celune.exceptions import ModelConsentRequired
from celune.registry import get_model_metadata


def _archive_bytes(*, unsafe_member: bool = False) -> bytes:
    """Build a small archive containing the model files used by extraction tests."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as archive:
        # noinspection PyProtectedMember
        names = list(wake._MODEL_FILES)
        if unsafe_member:
            names.append("../outside.txt")
        for name in names:
            payload = name.encode("utf-8")
            info = tarfile.TarInfo(f"model/{name}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def test_wake_phrases_include_bare_word_and_optional_prefixes() -> None:
    """Accept Cel alone and configured Hey/Alright prefixes without duplicates."""
    assert wake.wake_phrases() == ("Cel", "hey Cel", "alright Cel")
    assert wake.wake_phrases("Cel", ("hey", "HEY", "alright")) == (
        "Cel",
        "hey Cel",
        "alright Cel",
    )


def test_wake_phrases_reject_empty_or_unsafe_values() -> None:
    """Reject labels that cannot be safely converted to KWS keywords."""
    with pytest.raises(ValueError, match="wake word"):
        wake.wake_phrases(" ")
    with pytest.raises(ValueError, match="wake prefix"):
        wake.wake_phrases("Cel", ("hey @cel",))


def test_missing_wake_runtime_names_duplex_voice_extra() -> None:
    """Name the consolidated optional extra when Sherpa-ONNX is unavailable."""
    with (
        mock.patch.object(wake.importlib, "import_module", side_effect=ImportError),
        pytest.raises(RuntimeError, match="duplex-voice"),
    ):
        wake.require_wake_runtime()


def test_model_consent_is_required_before_any_download(tmp_path: Path) -> None:
    """Do not invoke the downloader when the user has not acknowledged terms."""
    metadata = get_model_metadata(wake.KWS_WAKE_MODEL_ID)
    assert metadata is not None
    download = mock.Mock()
    with (
        mock.patch.object(
            wake,
            "require_model_consent",
            side_effect=ModelConsentRequired(metadata),
        ) as consent,
        pytest.raises(ModelConsentRequired),
    ):
        wake.ensure_wake_model(tmp_path, downloader=download)

    consent.assert_called_once_with(
        wake.KWS_WAKE_MODEL_ID,
        wake.KWS_WAKE_MODEL_REVISION,
    )
    download.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_verified_model_archive_is_extracted_to_immutable_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SHA-256 before atomically installing only expected KWS files."""
    payload = _archive_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(wake, "KWS_WAKE_MODEL_REVISION", digest)
    downloaded: list[tuple[str, Path]] = []

    def download(url: str, destination: Path) -> None:
        """Return the synthetic archive only after consent was requested."""
        downloaded.append((url, destination))
        destination.write_bytes(payload)

    with mock.patch.object(wake, "require_model_consent") as consent:
        model_dir = wake.ensure_wake_model(tmp_path, downloader=download)
        consent.assert_called_once_with(wake.KWS_WAKE_MODEL_ID, digest)
        assert wake.ensure_wake_model(tmp_path, downloader=mock.Mock()) == model_dir
        assert consent.call_count == 2

    assert downloaded[0][0] == wake.KWS_WAKE_MODEL_URL
    assert (model_dir / ".artifact-sha256").read_text(encoding="ascii") == digest
    assert all(
        (model_dir / name).read_bytes() == name.encode() for name in wake._MODEL_FILES
    )


def test_model_archive_digest_mismatch_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a release archive before extracting any model payload."""
    monkeypatch.setattr(wake, "KWS_WAKE_MODEL_REVISION", "0" * 64)

    def download(_url: str, destination: Path) -> None:
        destination.write_bytes(_archive_bytes())

    with (
        mock.patch.object(wake, "require_model_consent"),
        pytest.raises(RuntimeError, match="pinned SHA-256"),
    ):
        wake.ensure_wake_model(tmp_path, downloader=download)

    assert not list(tmp_path.rglob("tokens.txt"))


def test_model_archive_rejects_unsafe_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject path traversal in an otherwise correctly hashed archive."""
    payload = _archive_bytes(unsafe_member=True)
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(wake, "KWS_WAKE_MODEL_REVISION", digest)

    def download(_url: str, destination: Path) -> None:
        destination.write_bytes(payload)

    with (
        mock.patch.object(wake, "require_model_consent"),
        pytest.raises(RuntimeError, match="unsafe path"),
    ):
        wake.ensure_wake_model(tmp_path, downloader=download)

    assert not (tmp_path.parent / "outside.txt").exists()


class _FakeStream:
    """Record waveform delivery from the adapter."""

    def __init__(self) -> None:
        self.sample_rate = 0
        self.samples = np.zeros(0, dtype=np.float32)

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        """Record one resampled audio block."""
        self.sample_rate = sample_rate
        self.samples = np.concatenate((self.samples, samples.copy()))


class _FakeSpotter:
    """Expose one queued keyword result from the KWS adapter."""

    def __init__(self, result: str) -> None:
        self.stream = _FakeStream()
        self.result = result
        self.ready = True
        self.reset_count = 0

    def create_stream(self) -> _FakeStream:
        """Return the one recorded fake stream."""
        return self.stream

    def is_ready(self, _stream: _FakeStream) -> bool:
        """Return whether the scripted result is waiting."""
        return self.ready

    def decode_stream(self, _stream: _FakeStream) -> None:
        """Accept decoding without further work."""

    def get_result(self, _stream: _FakeStream) -> str:
        """Return the scripted keyword and clear readiness."""
        self.ready = False
        return self.result

    def reset_stream(self, _stream: _FakeStream) -> None:
        """Record recognizer reset."""
        self.reset_count += 1


def test_spotter_tokenizes_phrases_and_resamples_stereo_audio(tmp_path: Path) -> None:
    """Build the three phrase alternatives and feed Sherpa mono 16 kHz audio."""
    for name in wake._MODEL_FILES:
        (tmp_path / name).touch()
    captured: dict[str, object] = {}
    fake_spotter = _FakeSpotter("HEY_CEL")

    def tokenizer(
        phrases: Sequence[str],
        *,
        tokens: str,
        tokens_type: str,
        bpe_model: str,
    ) -> list[list[str]]:
        captured["phrases"] = list(phrases)
        captured["tokens"] = tokens
        captured["tokens_type"] = tokens_type
        captured["bpe_model"] = bpe_model
        return [[ph] for ph in phrases]

    def factory(**kwargs: str | int) -> _FakeSpotter:
        captured["factory"] = kwargs
        return fake_spotter

    spotter = wake.SherpaWakeWordSpotter(
        tmp_path,
        spotter_factory=cast(wake.KeywordSpotterFactory, factory),
        tokenizer=cast(wake.KeywordTokenizer, tokenizer),
    )
    phrase = spotter.process(np.ones((4800, 2), dtype=np.float32), 48000)

    assert phrase == "hey Cel"
    assert captured["phrases"] == ["CEL", "HEY CEL", "ALRIGHT CEL"]
    assert captured["tokens_type"] == "bpe"
    factory_kwargs = cast(dict[str, object], captured["factory"])
    assert factory_kwargs["encoder"] == str(tmp_path / wake._MODEL_FILES[0])
    assert factory_kwargs["decoder"] == str(tmp_path / wake._MODEL_FILES[1])
    assert factory_kwargs["joiner"] == str(tmp_path / wake._MODEL_FILES[2])
    assert factory_kwargs["tokens"] == str(tmp_path / "tokens.txt")
    assert factory_kwargs["num_threads"] == 1
    assert factory_kwargs["provider"] == "cpu"
    keywords_file = Path(cast(str, factory_kwargs["keywords_file"]))
    assert "CEL @CEL" in keywords_file.read_text(encoding="utf-8")
    assert "HEY CEL @HEY_CEL" in keywords_file.read_text(encoding="utf-8")
    assert fake_spotter.stream.sample_rate == wake.KWS_SAMPLE_RATE
    assert 1500 <= fake_spotter.stream.samples.size <= 1600
    assert np.allclose(fake_spotter.stream.samples[50:-50], 1.0, atol=0.01)
    assert fake_spotter.reset_count == 1
    spotter.close()


def test_spotter_rejects_invalid_audio_geometry(tmp_path: Path) -> None:
    """Reject unexpected rank and zero-channel input before provider use."""
    for name in wake._MODEL_FILES:
        (tmp_path / name).touch()
    fake_spotter = _FakeSpotter("")
    spotter = wake.SherpaWakeWordSpotter(
        tmp_path,
        spotter_factory=cast(
            wake.KeywordSpotterFactory,
            lambda **_kwargs: fake_spotter,
        ),
        tokenizer=cast(
            wake.KeywordTokenizer,
            lambda phrases, **_kwargs: [[phrase] for phrase in phrases],
        ),
    )

    with pytest.raises(ValueError, match="mono or frame-major"):
        spotter.process(np.zeros((1, 1, 1), dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="at least one channel"):
        spotter.process(np.zeros((4, 0), dtype=np.float32), 16000)
    spotter.close()
