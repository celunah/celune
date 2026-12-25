# SPDX-License-Identifier: Apache-2.0
"""Save selected Audition takes as minimal CECHAR v5 voice packs."""

from __future__ import annotations

import io
import re
import uuid
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf

from ..paths import voices_data_dir
from .types import VoiceDesignBatch
from ..typing.cevoice import ManifestValue
from ..typing.common import JSONSerializable
from ..audio.resampling import resample_audio
from ..cevoice import CEVoice, write_cechar_v5

__all__ = ["save_voice_design_pack"]

_REFERENCE_SAMPLE_RATE = 24_000
_MAX_NAME_CHARS = 80


def save_voice_design_pack(
    batch: VoiceDesignBatch,
    take_index: int,
    name: str,
) -> Path:
    """Publish one selected take as a speech-only CECHAR v5 pack.

    Args:
        batch: Completed A/B/C generation result.
        take_index: Zero-based selected take index.
        name: Human-readable pack name, from 1 through 80 characters.

    Returns:
        Path: The CECHAR file in Celune's user-local voices directory.

    Raises:
        TypeError: A batch, take index, or pack name has the wrong type.
        ValueError: The selected take, pack name, sample rate, or audio is invalid.
        OSError: Celune could not publish the pack in its voice pack directory.
        CEVoiceError: The generated CECHAR v5 pack fails format validation.
        RuntimeError: The PCM16 WAV encoder could not write the reference audio.

    Side effects:
        Writes one `.cechar` pack containing the selected take as a 24 kHz mono
        PCM16 reference. It contains no singing role, Persona, or generation
        provenance, and it does not change Celune's active voice.
    """
    if not isinstance(batch, VoiceDesignBatch):
        raise TypeError("batch must be VoiceDesignBatch")
    if not isinstance(take_index, int) or isinstance(take_index, bool):
        raise TypeError("take index must be an integer")
    if not isinstance(name, str):
        raise TypeError("pack name must be a string")
    if not 0 <= take_index < len(batch.takes):
        raise ValueError("take index must select a take in the batch")

    pack_name = name.strip()
    if not 1 <= len(pack_name) <= _MAX_NAME_CHARS:
        raise ValueError(f"pack name must contain 1 to {_MAX_NAME_CHARS} characters")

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
    audio = np.clip(audio, -1.0, 1.0)
    reference_audio = resample_audio(
        audio,
        take.sample_rate,
        _REFERENCE_SAMPLE_RATE,
    )
    if reference_audio.size == 0 or not np.isfinite(reference_audio).all():
        raise ValueError("resampled take audio must be nonempty and finite")

    wav_buffer = io.BytesIO()
    sf.write(
        wav_buffer,
        reference_audio,
        _REFERENCE_SAMPLE_RATE,
        format="WAV",
        subtype="PCM_16",
    )
    wav_asset = wav_buffer.getvalue()

    voice_name = _name_slug(pack_name)
    metadata: dict[str, JSONSerializable] = {
        "name": pack_name,
        "default_voice": voice_name,
        "voice_order": [voice_name],
    }
    voice_metadata: dict[str, dict[str, ManifestValue]] = {
        voice_name: {"reference_text": batch.request.script}
    }
    voices: dict[str, dict[str, Union[bytes, str, Path]]] = {
        voice_name: {"wav": wav_asset}
    }

    pack_id = uuid.uuid4().hex
    temporary_path = voices_data_dir(create=True) / f".{voice_name}-{pack_id}.tmp"
    output_path = temporary_path.with_name(f"{voice_name}-{pack_id[:12]}.cechar")
    try:
        write_cechar_v5(
            temporary_path,
            voices,
            metadata,
            voice_metadata,
        )
        bundle = CEVoice.open(temporary_path)
        if bundle.singing_voice is not None:
            raise RuntimeError("speech-only CECHAR v5 pack contains a singing role")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return output_path


def _name_slug(name: str) -> str:
    """Return a short ASCII voice key derived from the human-readable pack name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    return slug[:48].rstrip("-") or "voice-design"
