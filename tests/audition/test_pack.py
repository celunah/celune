# SPDX-License-Identifier: Apache-2.0
"""Tests for saving Audition takes as speech-only CECHAR v5 packs."""

import io
from pathlib import Path
from typing import Optional

import pytest
import numpy as np
import soundfile as sf

from celune.cevoice import CEVoice
from celune.audition.types import (
    VoiceDesignBatch,
    VoiceDesignRequest,
    VoiceDesignTake,
)
from celune.audition.pack import save_voice_design_pack


def _batch(
    sample_rate: int = 48_000,
    audio: Optional[np.ndarray] = None,
) -> VoiceDesignBatch:
    """Build three short generated takes for pack serialization tests."""
    waveform = (
        np.asarray(audio, dtype=np.float32)
        if audio is not None
        else np.linspace(-0.2, 0.2, sample_rate // 10, dtype=np.float32)
    )
    takes = (
        VoiceDesignTake("A", 701, waveform.copy(), sample_rate),
        VoiceDesignTake("B", 702, waveform.copy(), sample_rate),
        VoiceDesignTake("C", 703, waveform.copy(), sample_rate),
    )
    return VoiceDesignBatch(
        request=VoiceDesignRequest(
            brief="A clear voice with measured pacing.",
            script="This is the shared test line.",
            language="English",
        ),
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        model_revision="a" * 40,
        license_id="apache-2.0",
        generated_at="2026-12-19T12:00:00+00:00",
        takes=takes,
    )


def _voice_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the user voice-pack path into one isolated test directory."""
    root = tmp_path / "voices"

    def resolve_root(create: bool = False) -> Path:
        """Return the isolated root and honor the path helpers' create flag."""
        if create:
            root.mkdir(parents=True, exist_ok=True)
        return root

    monkeypatch.setattr("celune.audition.pack.voices_data_dir", resolve_root)
    return root


def test_save_voice_design_pack_writes_minimal_cechar_v5(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write the selected take as a validated, speech-only reference pack."""
    root = _voice_root(tmp_path, monkeypatch)
    batch = _batch()

    path = save_voice_design_pack(batch, 1, "  Rook / Bright Tenor  ")

    assert path.parent == root
    assert path.suffix == ".cechar"
    assert path.is_file()
    bundle = CEVoice.open(path)
    voice_name = "rook-bright-tenor"
    assert bundle.metadata["version"] == 5
    assert bundle.metadata["name"] == "Rook / Bright Tenor"
    assert bundle.metadata["default_voice"] == voice_name
    assert bundle.voice_order == (voice_name,)
    assert bundle.singing_voice is None
    assert set(bundle.metadata) == {
        "format",
        "version",
        "spec_version",
        "files",
        "voices",
        "name",
        "default_voice",
        "voice_order",
        "assets",
    }
    assert bundle.metadata["assets"] == {}
    voice = bundle.voices[voice_name]
    assert set(voice) == {"reference_text", "cesn", "assets"}
    assert voice["reference_text"] == batch.request.script
    assert voice["cesn"] is None
    assert {entry.name for entry in bundle.entries} == {f"{voice_name}.wav"}

    wav_bytes = bundle.read_asset(voice_name, "wav")
    info = sf.info(io.BytesIO(wav_bytes))
    assert info.format == "WAV"
    assert info.subtype == "PCM_16"
    assert info.channels == 1
    assert info.samplerate == 24_000
    assert info.frames == 2_400
    saved_audio, sample_rate = sf.read(
        io.BytesIO(wav_bytes),
        dtype="float32",
    )
    assert sample_rate == 24_000
    assert saved_audio.size == 2_400
    assert np.isfinite(saved_audio).all()
    assert bundle.read_asset(voice_name, "wav")


def test_voice_pack_saves_with_unique_filename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve earlier voice packs when saving the same name more than once."""
    root = _voice_root(tmp_path, monkeypatch)
    batch = _batch(24_000)

    first = save_voice_design_pack(batch, 0, "Rook")
    second = save_voice_design_pack(batch, 2, "Rook")

    assert first != second
    assert first.is_file()
    assert second.is_file()
    assert len(tuple(root.glob("*.cechar"))) == 2


def test_save_voice_design_pack_rejects_invalid_selection_and_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject invalid names, indices, and sample data before writing a pack."""
    root = _voice_root(tmp_path, monkeypatch)
    batch = _batch()

    with pytest.raises(TypeError, match="take index"):
        save_voice_design_pack(batch, True, "Rook")
    with pytest.raises(ValueError, match="take index"):
        save_voice_design_pack(batch, 3, "Rook")
    with pytest.raises(ValueError, match="pack name"):
        save_voice_design_pack(batch, 0, "  ")
    with pytest.raises(ValueError, match="pack name"):
        save_voice_design_pack(batch, 0, "x" * 81)
    with pytest.raises(ValueError, match="finite"):
        save_voice_design_pack(
            _batch(24_000, np.asarray([np.nan], dtype=np.float32)),
            0,
            "Rook",
        )

    assert not root.exists()
