# SPDX-License-Identifier: Apache-2.0
"""Tests for persistent Audition voice-design drafts."""

import json
from pathlib import Path
from typing import Optional, cast

import numpy as np
import pytest
import soundfile as sf

from celune.audition.drafts import save_voice_design_draft
from celune.audition.types import (
    VoiceDesignBatch,
    VoiceDesignRequest,
    VoiceDesignSettings,
    VoiceDesignTake,
)
from celune.typing.common import JSON


def _batch(audio: Optional[np.ndarray] = None) -> VoiceDesignBatch:
    """Build a short three-take batch for draft storage tests."""
    waveform = (
        np.asarray(audio, dtype=np.float32)
        if audio is not None
        else np.linspace(-0.2, 0.2, 240, dtype=np.float32)
    )
    takes = (
        VoiceDesignTake("A", 701, waveform.copy(), 24_000),
        VoiceDesignTake("B", 702, waveform.copy(), 24_000),
        VoiceDesignTake("C", 703, waveform.copy(), 24_000),
    )
    return VoiceDesignBatch(
        request=VoiceDesignRequest(
            brief="A clear voice with measured pacing.",
            script="This is the shared test line.",
            language="English",
            base_seed=701,
            settings=VoiceDesignSettings(max_new_tokens=192),
        ),
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        model_revision="a" * 40,
        license_id="apache-2.0",
        generated_at="2026-12-18T12:00:00+00:00",
        takes=takes,
    )


def _draft_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the platform data path into one isolated test directory."""
    root = tmp_path / "audition" / "drafts"

    def resolve_root(create: bool = False) -> Path:
        """Return the isolated root and honor the path helpers' create flag."""
        if create:
            root.mkdir(parents=True, exist_ok=True)
        return root

    monkeypatch.setattr("celune.audition.drafts.audition_drafts_dir", resolve_root)
    return root


def test_save_draft_writes_selected_take_as_portable_pcm24_flac(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist the chosen take and the complete request/model provenance."""
    root = _draft_root(tmp_path, monkeypatch)

    draft = save_voice_design_draft(_batch(), 1, "  Celeste / warm  ")

    assert draft.parent == root
    assert draft.name.startswith("celeste-warm-")
    assert (draft / "voice.flac").is_file()
    metadata = cast(JSON, json.loads((draft / "draft.json").read_text("utf-8")))
    assert metadata["format"] == "CELUNE_AUDITION_DRAFT"
    assert metadata["format_version"] == 1
    assert metadata["name"] == "Celeste / warm"
    assert metadata["generated_at"] == "2026-12-18T12:00:00+00:00"
    assert metadata["model"] == {
        "id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "revision": "a" * 40,
        "license": "apache-2.0",
    }
    assert metadata["request"] == {
        "brief": "A clear voice with measured pacing.",
        "script": "This is the shared test line.",
        "language": "English",
        "base_seed": 701,
        "settings": {
            "max_new_tokens": 192,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.05,
            "chunk_size": 12,
        },
    }
    assert metadata["take"] == {
        "label": "B",
        "seed": 702,
        "sample_rate": 24_000,
        "duration_seconds": pytest.approx(0.01),
    }
    assert metadata["audio"] == {
        "file": "voice.flac",
        "format": "FLAC",
        "subtype": "PCM_24",
        "sample_rate": 48_000,
        "channels": 2,
    }

    info = sf.info(draft / "voice.flac")
    audio, sample_rate = sf.read(draft / "voice.flac", dtype="float32", always_2d=True)
    assert info.format == "FLAC"
    assert info.subtype == "PCM_24"
    assert info.channels == 2
    assert info.frames == 480
    assert sample_rate == 48_000
    assert audio.shape == (480, 2)
    assert np.isfinite(audio).all()


def test_save_drafts_with_the_same_name_never_overwrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Give repeated saves unique directories rather than replacing earlier work."""
    root = _draft_root(tmp_path, monkeypatch)
    batch = _batch()

    first = save_voice_design_draft(batch, 0, "My voice")
    second = save_voice_design_draft(batch, 2, "My voice")

    assert first != second
    assert (first / "draft.json").is_file()
    assert (second / "draft.json").is_file()
    assert len(tuple(root.iterdir())) == 2


def test_save_draft_rejects_invalid_name_index_and_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unsafe selection and unusable input before creating a draft."""
    root = _draft_root(tmp_path, monkeypatch)
    batch = _batch()

    with pytest.raises(TypeError, match="take index"):
        save_voice_design_draft(batch, True, "Celeste")
    with pytest.raises(ValueError, match="take index"):
        save_voice_design_draft(batch, 3, "Celeste")
    with pytest.raises(ValueError, match="draft name"):
        save_voice_design_draft(batch, 0, "  ")
    with pytest.raises(ValueError, match="draft name"):
        save_voice_design_draft(batch, 0, "x" * 81)
    with pytest.raises(ValueError, match="finite"):
        save_voice_design_draft(
            _batch(np.asarray([np.nan], dtype=np.float32)),
            0,
            "Celeste",
        )

    assert not root.exists()


def test_save_draft_cleans_up_incomplete_directory_on_encoding_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not publish partial draft files when FLAC encoding fails."""
    root = _draft_root(tmp_path, monkeypatch)

    def fail_encoding(audio: np.ndarray, sample_rate: int) -> bytes:
        """Simulate a FLAC encoder failure after the temporary directory exists."""
        del audio
        del sample_rate
        raise RuntimeError("encoder")

    monkeypatch.setattr("celune.audition.drafts.flac_bytes", fail_encoding)

    with pytest.raises(RuntimeError, match="encoder"):
        save_voice_design_draft(_batch(), 0, "Celeste")

    assert root.is_dir()
    assert not tuple(root.iterdir())
