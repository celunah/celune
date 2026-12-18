# SPDX-License-Identifier: Apache-2.0
"""Typed requests and in-memory results for Audition voice design."""

from __future__ import annotations

from typing import Literal, Optional
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

VoiceDesignLabel = Literal["A", "B", "C"]


@dataclass(frozen=True)
class VoiceDesignSettings:
    """Generation settings held constant across one A/B/C comparison."""

    max_new_tokens: int = 2048
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.05
    chunk_size: int = 12


@dataclass(frozen=True)
class VoiceDesignRequest:
    """One voice brief, shared script, language, and reproducible seed family."""

    brief: str
    script: str
    language: str
    base_seed: Optional[int] = None
    settings: VoiceDesignSettings = field(default_factory=VoiceDesignSettings)


@dataclass(frozen=True)
class VoiceDesignTake:
    """One generated A/B/C waveform and the seed used to create it."""

    label: VoiceDesignLabel
    seed: int
    audio: npt.NDArray[np.float32]
    sample_rate: int


@dataclass(frozen=True)
class VoiceDesignProgress:
    """Incremental progress for one streamed take."""

    label: VoiceDesignLabel
    take_index: int
    take_count: int
    generated_samples: int
    sample_rate: int


@dataclass(frozen=True)
class VoiceDesignBatch:
    """Three in-memory takes with the exact model and request metadata."""

    request: VoiceDesignRequest
    model_id: str
    model_revision: str
    license_id: Optional[str]
    generated_at: str
    takes: tuple[VoiceDesignTake, VoiceDesignTake, VoiceDesignTake]
