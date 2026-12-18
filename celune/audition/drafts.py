# SPDX-License-Identifier: Apache-2.0
"""Persist selected Audition takes as portable, metadata-rich draft folders."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..audio.dsp import resample_audio
from ..audio.encoding import flac_bytes
from ..constants import BASE_SR
from ..paths import audition_drafts_dir
from ..typing.common import JSON
from .types import VoiceDesignBatch

__all__ = ["save_voice_design_draft"]

_AUDIO_FILENAME = "voice.flac"
_METADATA_FILENAME = "draft.json"
_MAX_DRAFT_NAME_CHARS = 80


def save_voice_design_draft(
    batch: VoiceDesignBatch,
    take_index: int,
    name: str,
) -> Path:
    """Save one selected take and its reproducibility metadata.

    Args:
        batch: Completed A/B/C generation result.
        take_index: Zero-based index of the selected take in the batch.
        name: Human-readable draft name, from 1 through 80 characters.

    Returns:
        Path: The atomically published draft directory.

    Raises:
        TypeError: A batch, take index, or draft name has the wrong type.
        ValueError: The take index, draft name, sample rate, or audio is invalid.
        OSError: Celune could not create or publish the draft files.
        RuntimeError: The audio encoder could not write the FLAC file.

    Side effects:
        Writes one PCM24, 48 kHz stereo FLAC and a JSON manifest under
        Celune's application-data Audition draft directory. It does not create or
        install a CEVOICE pack, or alter the active voice.
    """
    if not isinstance(batch, VoiceDesignBatch):
        raise TypeError("batch must be VoiceDesignBatch")
    if not isinstance(take_index, int) or isinstance(take_index, bool):
        raise TypeError("take index must be an integer")
    if not isinstance(name, str):
        raise TypeError("draft name must be a string")
    if not 0 <= take_index < len(batch.takes):
        raise ValueError("take index must select a take in the batch")

    draft_name = name.strip()
    if not 1 <= len(draft_name) <= _MAX_DRAFT_NAME_CHARS:
        raise ValueError(
            f"draft name must contain 1 to {_MAX_DRAFT_NAME_CHARS} characters"
        )

    take = batch.takes[take_index]
    if (
        not isinstance(take.sample_rate, int)
        or isinstance(take.sample_rate, bool)
        or take.sample_rate <= 0
    ):
        raise ValueError("take sample rate must be a positive integer")
    audio = np.asarray(take.audio, dtype=np.float32).reshape(-1)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("take audio must be nonempty and finite")

    draft_id = uuid.uuid4().hex
    folder_name = f"{_name_slug(draft_name)}-{draft_id}"
    root = audition_drafts_dir(create=True)
    temporary_directory = root / f".{folder_name}.tmp"
    draft_directory = root / folder_name
    temporary_directory.mkdir()

    try:
        saved_at = datetime.now(UTC).isoformat()
        audio_48khz = resample_audio(audio, take.sample_rate, BASE_SR)
        (temporary_directory / _AUDIO_FILENAME).write_bytes(
            flac_bytes(audio_48khz, BASE_SR)
        )
        metadata = _draft_metadata(
            batch,
            take_index,
            draft_name,
            draft_id,
            saved_at,
        )
        (temporary_directory / _METADATA_FILENAME).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_directory.replace(draft_directory)
    except Exception:
        shutil.rmtree(temporary_directory, ignore_errors=True)
        raise

    return draft_directory


def _draft_metadata(
    batch: VoiceDesignBatch,
    take_index: int,
    name: str,
    draft_id: str,
    saved_at: str,
) -> JSON:
    """Build the versioned JSON record for one selected take."""
    take = batch.takes[take_index]
    request = batch.request
    settings = request.settings
    return {
        "format": "CELUNE_AUDITION_DRAFT",
        "format_version": 1,
        "draft_id": draft_id,
        "name": name,
        "saved_at": saved_at,
        "generated_at": batch.generated_at,
        "model": {
            "id": batch.model_id,
            "revision": batch.model_revision,
            "license": batch.license_id,
        },
        "request": {
            "brief": request.brief,
            "script": request.script,
            "language": request.language,
            "base_seed": request.base_seed,
            "settings": {
                "max_new_tokens": settings.max_new_tokens,
                "temperature": settings.temperature,
                "top_k": settings.top_k,
                "top_p": settings.top_p,
                "repetition_penalty": settings.repetition_penalty,
                "chunk_size": settings.chunk_size,
            },
        },
        "take": {
            "label": take.label,
            "seed": take.seed,
            "sample_rate": take.sample_rate,
            "duration_seconds": take.audio.size / take.sample_rate,
        },
        "audio": {
            "file": _AUDIO_FILENAME,
            "format": "FLAC",
            "subtype": "PCM_24",
            "sample_rate": BASE_SR,
            "channels": 2,
        },
    }


def _name_slug(name: str) -> str:
    """Return a short ASCII path component derived from a human-readable name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    return slug[:48].rstrip("-") or "voice-design"
