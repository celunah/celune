# SPDX-License-Identifier: Apache-2.0
"""Score- and F0-conditioned SoulX-Singer integration for CECHAR v5 packs."""

from __future__ import annotations

import re
import sys
import json
import math
import time
import shutil
import tempfile
import importlib
import unicodedata
from types import ModuleType
from typing import Union, NoReturn, Optional, Protocol, cast
from pathlib import Path
from fractions import Fraction
from dataclasses import field, replace, dataclass
from collections.abc import Mapping, Callable, Iterator

import numpy as np
import torch
import numpy.typing as npt
from huggingface_hub import snapshot_download

from ..audio.cpp import (
    AudioCppRuntime,
    ensure_audio_cpp_server,
    load_audio_cpp_tts_model,
)
from ..base import CeluneBackend, to_numpy_audio, cached_hf_snapshot_path
from ....cesn import (
    CESNSection,
    CESNVibrato,
    CESNNotePair,
    CESNRestEvent,
    CESNEventTiming,
    CESNTimeSignature,
    parse_cesn,
    resolve_active_singer,
    contains_cesn_note_event,
)
from ....paths import (
    temp_data_dir,
    huggingface_progress,
    backend_environments_dir,
    huggingface_hub_cache_dir,
)
from ....utils import discard
from ....cevoice import (
    V5_VERSION,
    SINGING_VOICE_NAME,
    CEVoice,
    CEVoiceLoader,
    default_loader,
    bundle_character_name,
)
from ....constants import DEFAULT_TARGET_CHUNK_LENGTH_SECONDS
from ....exceptions import (
    BackendError,
    CESNIPAError,
    CEVoiceError,
    CESNRangeError,
    CESNValidationError,
    InvalidCharacterError,
    CESNBackendFormatError,
    CESNUnsupportedFeatureError,
)
from ...environment import exclusive_lock
from ....registry.tts import (
    TTS_DEFAULT_VOICE,
    SOULX_SINGER_MODEL_ID,
    SOULX_SINGER_REVISION,
    SOULX_SINGER_CODE_REVISION,
    SOULX_SINGER_CODE_REPOSITORY,
    SOULX_SINGER_MEANFLOW_CODE_REVISION,
    SOULX_SINGER_MEANFLOW_REVISION,
)
from ....typing.common import JSON, JSONSerializable
from ....registry.audio.cpp import audio_cpp_model_artifact
from ....registry.other import SOULX_SINGER_RMVPE_MODEL_ID
from ....typing.backends import BackendArgumentValue, BackendGeneration
from ....registry.consent import require_model_consent

__all__ = [
    "SoulXSinger",
    "decode_score",
    "load_upstream_source",
    "pitch_to_midi",
]

_DEFAULT_TIME_SIGNATURE = CESNTimeSignature(4, 4)
_MODEL_FILES = ["config.yaml", "model.pt"]
_MEANFLOW_MODEL_FILES = ["config.yaml", "model-mf.pt"]
_MEANFLOW_INTERVAL_KEY = "cfm_decoder.model.diff_estimator.interval.weight"
_MODEL_LOAD_STEPS = 8
_MODEL_ONSET_PREROLL_SECONDS = 2.0
_SOULX_STREAMING_BOUNDARY_OVERLAP_SECONDS = 0.08
_SOULX_MAX_INTERIOR_F0_GAP_SECONDS = 0.06
_SOULX_MAX_VOWEL_F0_GAP_SECONDS = 0.8
_SOULX_MAX_OUTPUT_CHUNK_BYTES = 1_000_000
_SOULX_STREAMING_CHUNK_COUNT = 3
_SOULX_STREAMING_CHUNK_SECONDS = (
    DEFAULT_TARGET_CHUNK_LENGTH_SECONDS * _SOULX_STREAMING_CHUNK_COUNT
)
_ARPABET_VOWELS = frozenset(
    {
        "AA",
        "AE",
        "AH",
        "AO",
        "AW",
        "AY",
        "EH",
        "ER",
        "EY",
        "IH",
        "IY",
        "OW",
        "OY",
        "UH",
        "UW",
    }
)
_IPA_TO_ARPABET = {
    "t͡ʃ": "CH",
    "t͜ʃ": "CH",
    "d͡ʒ": "JH",
    "d͜ʒ": "JH",
    "eɪ": "EY",
    "aɪ": "AY",
    "aʊ": "AW",
    "ɔɪ": "OY",
    "oʊ": "OW",
    "əʊ": "OW",
    "tʃ": "CH",
    "dʒ": "JH",
    "p": "P",
    "b": "B",
    "t": "T",
    "d": "D",
    "k": "K",
    "g": "G",
    "ɡ": "G",
    "f": "F",
    "v": "V",
    "θ": "TH",
    "ð": "DH",
    "s": "S",
    "z": "Z",
    "ʃ": "SH",
    "ʒ": "ZH",
    "h": "HH",
    "m": "M",
    "n": "N",
    "ŋ": "NG",
    "l": "L",
    "ɫ": "L",
    "ɹ": "R",
    "ɻ": "R",
    "r": "R",
    "j": "Y",
    "w": "W",
    "ɾ": "T",
    "i": "IY",
    "ɪ": "IH",
    "ɛ": "EH",
    "æ": "AE",
    "ɑ": "AA",
    "ɒ": "AA",
    "ɔ": "AO",
    "ʊ": "UH",
    "u": "UW",
    "ʌ": "AH",
    "ə": "AH",
    "ɐ": "AH",
    "ɜ": "ER",
    "ɝ": "ER",
    "ɚ": "ER",
}
_IPA_TO_ARPABET_SYMBOLS = tuple(sorted(_IPA_TO_ARPABET, key=len, reverse=True))
_PITCH_PATTERN = re.compile(r"(?P<step>[a-g])(?P<accidental>[#b]?)(?P<octave>-?\d+)")
_PITCH_CLASSES = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_RMVPE_FILES = ["rmvpe/rmvpe.pt"]


class _SoulXInferenceModel(Protocol):
    """Inference surface exposed by the pinned upstream model."""

    def infer(
        self,
        metadata: dict[str, dict[str, Optional[torch.Tensor]]],
        *,
        auto_shift: bool,
        pitch_shift: int,
        n_steps: int,
        cfg: float,
        control: str,
        use_fp16: bool,
    ) -> torch.Tensor: ...


class _SoulXMeanFlowModel(Protocol):
    """MeanFlow switch exposed by the pinned contributor model."""

    meanflow: bool


class _SoulXDataProcessor(Protocol):
    """Metadata processor used by the pinned upstream model."""

    phone2idx: Mapping[str, int]
    hop_size: int

    def process(
        self,
        metadata: dict[str, str],
        wav_path: Optional[str] = None,
    ) -> dict[str, Optional[torch.Tensor]]: ...


class _SoulXDataProcessorModule(Protocol):
    """Module function replaced to decode reference audio through soundfile."""

    load_wav: Callable[[str, int], torch.Tensor]


class _OmegaConfLoader(Protocol):
    """Loader surface exposed by the optional OmegaConf package."""

    @staticmethod
    def load(path: str) -> object: ...


class _OmegaConfModule(Protocol):
    """Module surface used for SoulX checkpoint configuration."""

    OmegaConf: _OmegaConfLoader


class _SoulXF0Extractor(Protocol):
    """Framewise F0 extractor from the pinned SoulX preprocessing source."""

    def process(
        self,
        audio_path: str,
        *,
        verbose: Optional[bool] = None,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class _ScoreEvent:
    """One event converted from an aligned CESN note pair or rest."""

    pitch: Optional[str]
    duration_numerator: int
    duration_denominator: int
    rest: bool
    ipa: Optional[str] = None
    slur_from_previous: bool = False
    tie_from_previous: bool = False
    vibrato: Optional[CESNVibrato] = None
    time_signature: CESNTimeSignature = _DEFAULT_TIME_SIGNATURE
    start_beats: Optional[Fraction] = None
    measure_index: Optional[int] = None
    beat_offset: Optional[Fraction] = None
    note_source_start: Optional[int] = None
    note_source_end: Optional[int] = None
    ipa_source_start: Optional[int] = None
    ipa_source_end: Optional[int] = None


@dataclass(frozen=True)
class _ScoreSection:
    """One fixed singer, language, and tempo section of a CESN request."""

    bpm: int
    key: str
    scale: str
    language: str
    singer_path: str
    events: tuple[_ScoreEvent, ...]
    display_text: str = ""


@dataclass(frozen=True)
class _SoulXInferenceChunk:
    """One inference payload, score span, and optional trimmed context."""

    section: _ScoreSection
    section_final: bool
    target_start_beats: Fraction
    target_end_beats: Fraction
    context_event: Optional[_ScoreEvent] = None


@dataclass
class _SoulXRuntime:
    """Loaded model and the preprocessing helpers required for inference."""

    model: _SoulXInferenceModel
    processor: _SoulXDataProcessor
    sample_rate: int
    inference_steps: int
    cfg: float
    f0_extractor: Optional[_SoulXF0Extractor] = None
    prompt_cache: dict[str, dict[str, Optional[torch.Tensor]]] = field(
        default_factory=dict
    )


@dataclass
class _SoulXSourceModules:
    """Pinned source modules loaded before CEDTS request threads start."""

    root: Path
    model: ModuleType
    processor: ModuleType
    f0: Optional[ModuleType] = None


class _UnrepresentableIPASymbol(ValueError):
    """Identify one IPA symbol that cannot be encoded as an ARPAbet phone."""

    def __init__(self, character: str, offset: int) -> None:
        self.character = character
        self.offset = offset
        super().__init__("unsupported English IPA symbol")


def _ipa_to_arpabet(ipa: str) -> tuple[str, ...]:
    """Convert supported English IPA symbols into SoulX's ARPAbet phones."""
    return tuple(token for token, _start, _end in _ipa_to_arpabet_symbols(ipa))


def _ipa_to_arpabet_symbols(ipa: str) -> tuple[tuple[str, int, int], ...]:
    """Return ARPAbet phones with the IPA spans that produced each phone."""
    source = unicodedata.normalize("NFC", ipa)
    phones: list[tuple[str, int, int]] = []
    pending_stress: Optional[str] = None
    pending_stress_offset: Optional[int] = None
    has_vowel = False
    offset = 0

    while offset < len(source):
        character = source[offset]
        if character.isspace() or character in {"ː", "ˑ", "ʰ"}:
            offset += 1
            continue
        if character in {"ˈ", "ˌ"}:
            if pending_stress is not None:
                raise _UnrepresentableIPASymbol(character, offset)
            pending_stress = "1" if character == "ˈ" else "2"
            pending_stress_offset = offset
            offset += 1
            continue

        symbol = next(
            (
                candidate
                for candidate in _IPA_TO_ARPABET_SYMBOLS
                if source.startswith(candidate, offset)
            ),
            None,
        )
        if symbol is None:
            raise _UnrepresentableIPASymbol(character, offset)

        phone = _IPA_TO_ARPABET[symbol]
        if phone in _ARPABET_VOWELS:
            if symbol == "ɝ":
                stress = pending_stress or "1"
            elif symbol == "ɚ":
                stress = pending_stress or "0"
            else:
                stress = pending_stress or "0"
            phones.append((f"{phone}{stress}", offset, offset + len(symbol)))
            pending_stress = None
            pending_stress_offset = None
            has_vowel = True
        else:
            phones.append((phone, offset, offset + len(symbol)))
        offset += len(symbol)

    if pending_stress is not None:
        stress_offset = pending_stress_offset or 0
        raise _UnrepresentableIPASymbol(source[stress_offset], stress_offset)
    if not phones or not has_vowel:
        raise _UnrepresentableIPASymbol(source, 0)
    return tuple(phones)


def _raise_unrepresentable_ipa(
    event: _ScoreEvent,
    error: _UnrepresentableIPASymbol,
) -> NoReturn:
    """Raise a localized CESN error and attach the source IPA location."""
    error_character = error.character
    failure = CESNIPAError(error_character)
    if event.ipa_source_start is not None and event.ipa_source_end is not None:
        start = event.ipa_source_start + error.offset
        end = start + max(1, len(error_character))
        if end <= event.ipa_source_end:
            failure.source_start = start
            failure.source_end = end
        else:
            failure.source_start = event.ipa_source_start
            failure.source_end = event.ipa_source_end
    raise failure


def _is_vowel_continuation(
    previous_phone_tokens: Optional[tuple[str, ...]],
    phone_tokens: tuple[str, ...],
) -> bool:
    """Check whether a slurred vowel continues the preceding syllable nucleus."""
    if previous_phone_tokens is None or len(phone_tokens) != 1:
        return False
    current_vowel = phone_tokens[0].rstrip("012")
    if current_vowel not in _ARPABET_VOWELS or not previous_phone_tokens:
        return False
    previous_vowel = previous_phone_tokens[-1].rstrip("012")
    return previous_vowel == current_vowel


def _score_event(
    event: Union[CESNNotePair, CESNRestEvent],
    *,
    time_signature: CESNTimeSignature = _DEFAULT_TIME_SIGNATURE,
    timing: Optional[CESNEventTiming] = None,
    note_source_span: Optional[tuple[int, int]] = None,
    ipa_source_span: Optional[tuple[int, int]] = None,
) -> _ScoreEvent:
    """Convert one parsed CESN event into the backend's stable event shape."""
    if isinstance(event, CESNRestEvent):
        duration = event.duration_beats
        return _ScoreEvent(
            pitch=None,
            duration_numerator=duration.numerator,
            duration_denominator=duration.denominator,
            rest=True,
            time_signature=time_signature,
            start_beats=timing.start_beats if timing else None,
            measure_index=timing.measure_index if timing else None,
            beat_offset=timing.beat_offset if timing else None,
        )
    if isinstance(event, CESNNotePair):
        duration = event.event.duration_beats
        return _ScoreEvent(
            pitch=event.event.pitch,
            duration_numerator=duration.numerator,
            duration_denominator=duration.denominator,
            rest=False,
            time_signature=time_signature,
            start_beats=timing.start_beats if timing else None,
            measure_index=timing.measure_index if timing else None,
            beat_offset=timing.beat_offset if timing else None,
            ipa=event.ipa,
            slur_from_previous=event.slur_from_previous,
            tie_from_previous=event.event.tie_from_previous,
            vibrato=event.event.vibrato,
            note_source_start=(note_source_span[0] if note_source_span else None),
            note_source_end=(note_source_span[1] if note_source_span else None),
            ipa_source_start=(ipa_source_span[0] if ipa_source_span else None),
            ipa_source_end=(ipa_source_span[1] if ipa_source_span else None),
        )
    raise TypeError(type(event).__name__)


def _serialize_section(section: CESNSection) -> _ScoreSection:
    """Convert one CESN section while retaining its exact beat fractions."""
    singer = section.singer or resolve_active_singer()
    events_list: list[_ScoreEvent] = []
    event_timings = iter(section.event_timings)
    for block in section.blocks:
        for index, event in enumerate(block.events):
            note_spans = block.source_note_spans
            ipa_spans = block.source_ipa_spans
            note_span = note_spans[index] if index < len(note_spans) else None
            ipa_span = ipa_spans[index] if index < len(ipa_spans) else None
            score_event = _score_event(
                event,
                time_signature=block.time_signature,
                timing=next(event_timings),
                note_source_span=note_span,
                ipa_source_span=ipa_span,
            )
            if score_event.ipa is not None:
                try:
                    _ipa_to_arpabet_symbols(score_event.ipa)
                except _UnrepresentableIPASymbol as error:
                    _raise_unrepresentable_ipa(score_event, error)
                except ValueError:
                    _raise_unrepresentable_ipa(
                        score_event,
                        _UnrepresentableIPASymbol(score_event.ipa, 0),
                    )
            events_list.append(score_event)
    events = tuple(events_list)
    for event in events:
        if not event.rest:
            try:
                _pitch_to_midi_for_singer(
                    event.pitch or "",
                    singer.name,
                    singer.pitch_range,
                )
            except CESNRangeError as error:
                error.source_start = event.note_source_start
                error.source_end = event.note_source_end
                raise
    return _ScoreSection(
        bpm=section.bpm,
        key=section.key,
        scale=section.scale,
        language=section.language,
        singer_path=str(singer.bundle_path),
        events=events,
        display_text=" ".join(
            "".join(block.lyrics for block in section.blocks).split()
        ),
    )


def _score_to_dict(section: _ScoreSection) -> JSON:
    """Return a JSON-safe representation of one prepared score section."""
    return {
        "bpm": section.bpm,
        "key": section.key,
        "scale": section.scale,
        "language": section.language,
        "singer_path": section.singer_path,
        "display_text": section.display_text,
        "events": cast(
            JSONSerializable,
            [
                {
                    "pitch": event.pitch,
                    "duration": [
                        event.duration_numerator,
                        event.duration_denominator,
                    ],
                    "rest": event.rest,
                    "time_signature": [
                        event.time_signature.unit,
                        event.time_signature.measure,
                    ],
                    **(
                        {
                            "start_beats": [
                                event.start_beats.numerator,
                                event.start_beats.denominator,
                            ],
                            "measure_index": event.measure_index,
                            "beat_offset": [
                                event.beat_offset.numerator,
                                event.beat_offset.denominator,
                            ],
                        }
                        if event.start_beats is not None
                        and event.measure_index is not None
                        and event.beat_offset is not None
                        else {}
                    ),
                    **({"ipa": event.ipa} if event.ipa is not None else {}),
                    "slur_from_previous": event.slur_from_previous,
                    "tie_from_previous": event.tie_from_previous,
                    **(
                        {
                            "vibrato": {
                                "delay_note_type": event.vibrato.delay_note_type,
                                "speed_hz": event.vibrato.speed_hz,
                                "cents": event.vibrato.cents,
                            }
                        }
                        if event.vibrato is not None
                        else {}
                    ),
                    **(
                        {
                            "note_source_start": event.note_source_start,
                            "note_source_end": event.note_source_end,
                            "ipa_source_start": event.ipa_source_start,
                            "ipa_source_end": event.ipa_source_end,
                        }
                        if event.ipa_source_start is not None
                        and event.ipa_source_end is not None
                        else {}
                    ),
                }
                for event in section.events
            ],
        ),
    }


def _decode_fraction_pair(
    value: JSONSerializable, field_name: str
) -> Optional[Fraction]:
    """Decode a non-negative fraction from the internal score payload."""
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise CESNBackendFormatError(
            f"prepared CESN event has an invalid {field_name} fraction"
        )
    numerator, denominator = value
    if (
        not isinstance(numerator, int)
        or isinstance(numerator, bool)
        or numerator < 0
        or not isinstance(denominator, int)
        or isinstance(denominator, bool)
        or denominator < 1
    ):
        raise CESNBackendFormatError(
            f"prepared CESN event has an invalid {field_name} fraction"
        )
    return Fraction(numerator, denominator)


def _validate_score_timeline(events: tuple[_ScoreEvent, ...]) -> None:
    """Validate exact, contiguous event positions against the meter sequence."""
    if not events or all(event.start_beats is None for event in events):
        return

    cursor = Fraction(0)
    meter_start = Fraction(0)
    measure_base = 0
    active_signature: Optional[CESNTimeSignature] = None
    for event in events:
        if (
            event.start_beats is None
            or event.measure_index is None
            or event.beat_offset is None
        ):
            raise CESNBackendFormatError(
                "prepared CESN timeline is missing event positions"
            )
        if event.start_beats != cursor:
            raise CESNBackendFormatError(
                "prepared CESN timeline has a discontinuous event position"
            )
        signature = event.time_signature
        if active_signature != signature:
            if active_signature is not None:
                elapsed_units = active_signature.duration_units(cursor - meter_start)
                measure_base += math.ceil(elapsed_units / active_signature.measure)
            active_signature = signature
            meter_start = cursor
        elapsed_units = signature.duration_units(cursor - meter_start)
        expected_measure = measure_base + elapsed_units // signature.measure
        expected_beat = elapsed_units % signature.measure
        if (
            event.measure_index != expected_measure
            or event.beat_offset != expected_beat
        ):
            raise CESNBackendFormatError(
                "prepared CESN timeline does not match its time signature"
            )
        cursor += Fraction(event.duration_numerator, event.duration_denominator)


def decode_score(text: str) -> tuple[_ScoreSection, ...]:
    """Decode the backend payload produced by ``cesn_to_model``.

    Args:
        text: JSON payload produced by the CESN conversion pipeline.

    Returns:
        tuple[_ScoreSection, ...]: The validated score sections in playback order.

    Raises:
        CESNBackendFormatError: If the payload is invalid or violates its schema.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise CESNBackendFormatError(
            "SoulX-Singer expected a prepared CESN score payload"
        ) from error
    if (
        not isinstance(payload, dict)
        or payload.get("backend") != "soulxsinger"
        or payload.get("version") != 2
    ):
        raise CESNBackendFormatError("prepared CESN score has an invalid header")
    raw_sections = payload.get("sections")
    if not isinstance(raw_sections, list) or not raw_sections:
        raise CESNBackendFormatError(
            "prepared CESN score requires at least one section"
        )

    sections: list[_ScoreSection] = []
    for raw_section in raw_sections:
        if not isinstance(raw_section, dict):
            raise CESNBackendFormatError("prepared CESN section must be an object")
        bpm = raw_section.get("bpm")
        key = raw_section.get("key")
        scale = raw_section.get("scale")
        language = raw_section.get("language")
        singer_path = raw_section.get("singer_path")
        display_text = raw_section.get("display_text", "")
        raw_events = raw_section.get("events")
        if (
            not isinstance(bpm, int)
            or isinstance(bpm, bool)
            or bpm <= 0
            or not isinstance(key, str)
            or not key
            or not isinstance(scale, str)
            or not scale
            or not isinstance(language, str)
            or not language
            or not isinstance(singer_path, str)
            or not singer_path
            or not isinstance(display_text, str)
            or not isinstance(raw_events, list)
            or not raw_events
        ):
            raise CESNBackendFormatError(
                "prepared CESN section has invalid or missing fields"
            )

        events: list[_ScoreEvent] = []
        for raw_event in raw_events:
            if not isinstance(raw_event, dict):
                raise CESNBackendFormatError("prepared CESN event must be an object")
            duration = raw_event.get("duration")
            pitch = raw_event.get("pitch")
            rest = raw_event.get("rest")
            ipa = raw_event.get("ipa")
            slur_from_previous = raw_event.get("slur_from_previous", False)
            tie_from_previous = raw_event.get("tie_from_previous", False)
            raw_vibrato = raw_event.get("vibrato")
            raw_time_signature = raw_event.get("time_signature", [4, 4])
            if (
                not isinstance(raw_time_signature, list)
                or len(raw_time_signature) != 2
                or not all(
                    isinstance(value, int) and not isinstance(value, bool)
                    for value in raw_time_signature
                )
                or raw_time_signature[0] not in {1, 2, 4, 8, 16, 32}
                or raw_time_signature[1] < 1
            ):
                raise CESNBackendFormatError(
                    "prepared CESN event has an invalid time signature"
                )
            time_signature = CESNTimeSignature(
                raw_time_signature[0],
                raw_time_signature[1],
            )
            start_beats = _decode_fraction_pair(
                raw_event.get("start_beats"),
                "start beat",
            )
            beat_offset = _decode_fraction_pair(
                raw_event.get("beat_offset"),
                "meter beat offset",
            )
            measure_index = raw_event.get("measure_index")
            has_timing = (
                start_beats is not None
                or beat_offset is not None
                or measure_index is not None
            )
            if has_timing and (
                start_beats is None
                or beat_offset is None
                or not isinstance(measure_index, int)
                or isinstance(measure_index, bool)
                or measure_index < 0
                or beat_offset >= time_signature.measure
            ):
                raise CESNBackendFormatError(
                    "prepared CESN event has invalid or incomplete timeline data"
                )
            vibrato: Optional[CESNVibrato] = None
            if raw_vibrato is not None:
                if not isinstance(raw_vibrato, dict):
                    raise CESNBackendFormatError(
                        "prepared CESN event has invalid vibrato settings"
                    )
                delay_note_type = raw_vibrato.get("delay_note_type")
                speed_hz = raw_vibrato.get("speed_hz")
                cents = raw_vibrato.get("cents")
                if (
                    set(raw_vibrato) != {"delay_note_type", "speed_hz", "cents"}
                    or not isinstance(delay_note_type, int)
                    or isinstance(delay_note_type, bool)
                    or delay_note_type not in {0, 1, 2, 4, 8, 16, 32}
                    or not isinstance(speed_hz, (int, float))
                    or isinstance(speed_hz, bool)
                    or not math.isfinite(speed_hz)
                    or speed_hz <= 0
                    or not isinstance(cents, int)
                    or isinstance(cents, bool)
                    or cents not in {20, 40, 60, 80}
                ):
                    raise CESNBackendFormatError(
                        "prepared CESN event has invalid vibrato settings"
                    )
                vibrato = CESNVibrato(delay_note_type, float(speed_hz), cents)
            note_source_start = raw_event.get("note_source_start")
            note_source_end = raw_event.get("note_source_end")
            ipa_source_start = raw_event.get("ipa_source_start")
            ipa_source_end = raw_event.get("ipa_source_end")
            has_source_spans = all(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
                for value in (
                    note_source_start,
                    note_source_end,
                    ipa_source_start,
                    ipa_source_end,
                )
            )
            missing_source_spans = all(
                value is None
                for value in (
                    note_source_start,
                    note_source_end,
                    ipa_source_start,
                    ipa_source_end,
                )
            )
            if (
                not isinstance(duration, list)
                or len(duration) != 2
                or not all(
                    isinstance(part, int) and not isinstance(part, bool)
                    for part in duration
                )
                or duration[0] <= 0
                or duration[1] <= 0
                or not isinstance(rest, bool)
                or not isinstance(slur_from_previous, bool)
                or not isinstance(tie_from_previous, bool)
                or not (has_source_spans or missing_source_spans)
                or (
                    has_source_spans
                    and (
                        cast(int, note_source_end) < cast(int, note_source_start)
                        or cast(int, ipa_source_end) < cast(int, ipa_source_start)
                    )
                )
                or (
                    rest
                    and (
                        not missing_source_spans or pitch is not None or ipa is not None
                    )
                )
                or (ipa is not None and (not isinstance(ipa, str) or not ipa.strip()))
                or (
                    rest
                    and (
                        pitch is not None
                        or ipa is not None
                        or slur_from_previous
                        or tie_from_previous
                        or vibrato is not None
                    )
                )
                or (
                    not rest
                    and (
                        not isinstance(pitch, str)
                        or not isinstance(ipa, str)
                        or not ipa.strip()
                    )
                )
            ):
                raise CESNBackendFormatError(
                    "prepared CESN event has invalid or missing fields"
                )
            if tie_from_previous and (
                not events or events[-1].rest or events[-1].pitch != pitch
            ):
                raise CESNBackendFormatError(
                    "prepared CESN note has an invalid tie relation"
                )
            events.append(
                _ScoreEvent(
                    pitch=cast(Optional[str], pitch),
                    duration_numerator=duration[0],
                    duration_denominator=duration[1],
                    rest=rest,
                    time_signature=time_signature,
                    start_beats=start_beats,
                    measure_index=(cast(int, measure_index) if has_timing else None),
                    beat_offset=beat_offset,
                    ipa=ipa,
                    slur_from_previous=slur_from_previous,
                    tie_from_previous=tie_from_previous,
                    vibrato=vibrato,
                    note_source_start=(
                        cast(int, note_source_start) if has_source_spans else None
                    ),
                    note_source_end=(
                        cast(int, note_source_end) if has_source_spans else None
                    ),
                    ipa_source_start=(
                        cast(int, ipa_source_start) if has_source_spans else None
                    ),
                    ipa_source_end=(
                        cast(int, ipa_source_end) if has_source_spans else None
                    ),
                )
            )
        _validate_score_timeline(tuple(events))
        sections.append(
            _ScoreSection(
                bpm=bpm,
                key=key,
                scale=scale,
                language=language,
                singer_path=singer_path,
                events=tuple(events),
                display_text=display_text,
            )
        )
    return tuple(sections)


def _split_streaming_section(section: _ScoreSection) -> tuple[_ScoreSection, ...]:
    """Split a long score section at untied and unslurred event boundaries."""
    chunks: list[_ScoreSection] = []
    start = 0
    chunk_seconds = 0.0
    chunk_contains_note = False

    for index, event in enumerate(section.events):
        chunk_seconds += (
            event.duration_numerator / event.duration_denominator * 60.0 / section.bpm
        )
        chunk_contains_note = chunk_contains_note or not event.rest
        next_event = (
            section.events[index + 1] if index + 1 < len(section.events) else None
        )
        safe_boundary = next_event is None or not (
            next_event.tie_from_previous or next_event.slur_from_previous
        )
        if (
            chunk_seconds >= _SOULX_STREAMING_CHUNK_SECONDS
            and safe_boundary
            and chunk_contains_note
            and next_event is not None
        ):
            chunk_events = section.events[start : index + 1]
            chunks.append(replace(section, events=chunk_events))
            start = index + 1
            chunk_seconds = 0.0
            chunk_contains_note = False

    if start < len(section.events):
        trailing_events = section.events[start:]
        trailing_has_note = any(not event.rest for event in trailing_events)
        if chunks and not trailing_has_note:
            previous = chunks.pop()
            chunks.append(replace(section, events=previous.events + trailing_events))
        else:
            chunks.append(replace(section, events=trailing_events))

    return tuple(chunks) if chunks else (section,)


def _score_event_beat_span(
    events: tuple[_ScoreEvent, ...],
    fallback_start: Fraction,
) -> tuple[Fraction, Fraction]:
    """Return exact score beat boundaries for a section event sequence."""
    if not events:
        return fallback_start, fallback_start
    start_beats = events[0].start_beats
    if start_beats is None:
        start_beats = fallback_start
    duration_beats = sum(
        (
            Fraction(event.duration_numerator, event.duration_denominator)
            for event in events
        ),
        Fraction(0),
    )
    return start_beats, start_beats + duration_beats


def _score_beat_frame_index(
    beats: Fraction,
    bpm: int,
    sample_rate: int,
    hop_size: int,
) -> int:
    """Map an exact beat position to the cumulative model frame grid."""
    return (beats.numerator * 60 * sample_rate) // (beats.denominator * bpm * hop_size)


def _streaming_inference_chunks(
    section: _ScoreSection,
) -> tuple[_SoulXInferenceChunk, ...]:
    """Split a section and add one event of context across voiced boundaries."""
    chunks = _split_streaming_section(section)
    inference_chunks: list[_SoulXInferenceChunk] = []
    timeline_cursor = Fraction(0)
    for index, chunk in enumerate(chunks):
        target_start_beats, target_end_beats = _score_event_beat_span(
            chunk.events,
            timeline_cursor,
        )
        timeline_cursor = target_end_beats
        context_event: Optional[_ScoreEvent] = None
        if index > 0 and chunk.events and not chunk.events[0].rest:
            preceding_event = chunks[index - 1].events[-1]
            if not preceding_event.rest:
                context_event = replace(
                    preceding_event,
                    slur_from_previous=False,
                    tie_from_previous=False,
                )
        if context_event is not None:
            first_event = chunk.events[0]
            if context_event.ipa is not None and first_event.ipa is not None:
                try:
                    context_phones = tuple(
                        phone
                        for phone, _start, _end in _ipa_to_arpabet_symbols(
                            context_event.ipa
                        )
                    )
                    first_phones = tuple(
                        phone
                        for phone, _start, _end in _ipa_to_arpabet_symbols(
                            first_event.ipa
                        )
                    )
                except ValueError:
                    context_phones = ()
                    first_phones = ()
                if (
                    context_phones
                    and first_phones
                    and (
                        context_phones == first_phones
                        or _is_vowel_continuation(context_phones, first_phones)
                    )
                ):
                    first_event = replace(first_event, slur_from_previous=True)
            chunk = replace(
                chunk, events=(context_event, first_event, *chunk.events[1:])
            )
        inference_chunks.append(
            _SoulXInferenceChunk(
                section=chunk,
                section_final=index + 1 == len(chunks),
                target_start_beats=target_start_beats,
                target_end_beats=target_end_beats,
                context_event=context_event,
            )
        )
    return tuple(inference_chunks)


def pitch_to_midi(pitch: str) -> int:
    """Convert a validated CESN scientific pitch name to a MIDI note number."""
    match = _PITCH_PATTERN.fullmatch(pitch.casefold())
    if match is None:
        raise CESNBackendFormatError("prepared CESN score contains an invalid pitch")
    step = match.group("step")
    accidental = match.group("accidental")
    octave = int(match.group("octave"))
    semitone = _PITCH_CLASSES[step]
    if accidental == "#":
        semitone += 1
    elif accidental == "b":
        semitone -= 1
    midi_note = (octave + 1) * 12 + semitone
    return midi_note


def _pitch_to_midi_for_singer(
    pitch: str,
    character_name: str,
    pitch_range: tuple[int, int],
) -> int:
    """Convert a CESN pitch and enforce its CECHAR singing range."""
    midi_note = pitch_to_midi(pitch)
    minimum, maximum = pitch_range
    if not minimum <= midi_note <= maximum:
        raise CESNRangeError(
            pitch,
            midi_note,
            character_name,
            minimum,
            maximum,
        )
    return midi_note


def _interpolate_short_f0_gaps(
    f0: np.ndarray,
    max_gap_frames: int,
    fill_note_edges: bool = False,
) -> np.ndarray:
    """Fill bounded internal gaps and optionally extend vowel-only note edges."""
    contour = np.asarray(f0, dtype=np.float64).copy()
    unvoiced = contour <= 0
    boundaries = np.diff(np.pad(unvoiced.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(boundaries == 1)
    ends = np.flatnonzero(boundaries == -1)
    for start, end in zip(starts, ends):
        if end - start > max_gap_frames:
            continue
        if start == 0:
            if fill_note_edges and end < len(contour):
                contour[start:end] = contour[end]
            continue
        if end == len(contour):
            if fill_note_edges:
                contour[start:end] = contour[start - 1]
            continue
        left_frequency = contour[start - 1]
        right_frequency = contour[end]
        fractions = np.arange(1, end - start + 1, dtype=np.float64) / (end - start + 1)
        contour[start:end] = np.exp(
            np.log(left_frequency)
            + fractions * (np.log(right_frequency) - np.log(left_frequency))
        )
    return contour


def _is_single_vowel_event(event: _ScoreEvent) -> bool:
    """Whether one IPA vowel supplies the complete event pronunciation."""
    if event.ipa is None:
        return False
    try:
        phone_tokens = tuple(
            phone for phone, _start, _end in _ipa_to_arpabet_symbols(event.ipa)
        )
    except ValueError:
        return False
    return len(phone_tokens) == 1 and phone_tokens[0].rstrip("012") in _ARPABET_VOWELS


def _natural_f0_contour(
    events: tuple[_ScoreEvent, ...],
    durations: list[str],
    pitches: list[str],
    extracted_f0: np.ndarray,
    sample_rate: int,
    hop_size: int,
    bpm: int = 120,
) -> str:
    """Recenter a score-guided performance contour on each written note.

    Args:
        events: Ordered score notes and rests.
        durations: Event durations in seconds, formatted for SoulX metadata.
        pitches: Event pitches as MIDI values, with rests represented as zero.
        extracted_f0: Framewise F0 extracted from a score-conditioned teacher pass.
        sample_rate: Sample rate used by the model processor.
        hop_size: Number of samples between model frames.
        bpm: Tempo used to convert a vibrato delay note value to seconds.

    Returns:
        str: Space-separated F0 values in Hz, with zero for rests and unvoiced frames.
    """
    frame_rate = sample_rate / hop_size
    total_frames = int(sum(float(duration) for duration in durations) * frame_rate)
    source_f0 = np.asarray(extracted_f0, dtype=np.float64).reshape(-1)
    source_f0 = np.where(np.isfinite(source_f0) & (source_f0 > 0), source_f0, 0.0)
    if len(source_f0) < total_frames:
        source_f0 = np.pad(source_f0, (0, total_frames - len(source_f0)))
    else:
        source_f0 = source_f0[:total_frames]

    contour = np.zeros(total_frames, dtype=np.float64)
    elapsed = 0.0
    frame_cursor = 0
    frame_ranges: list[tuple[int, int]] = []

    for index, event in enumerate(events):
        frame_start = frame_cursor
        elapsed += float(durations[index])
        if index == len(events) - 1:
            frame_end = total_frames
        else:
            frame_end = min(total_frames, int(np.round(elapsed * frame_rate)))
        frame_end = max(frame_cursor, frame_end)

        if not event.rest and frame_end > frame_cursor:
            midi_pitch = int(pitches[index])
            target_frequency = 440.0 * 2.0 ** ((midi_pitch - 69) / 12.0)
            single_vowel_event = _is_single_vowel_event(event)
            max_gap_seconds = (
                _SOULX_MAX_VOWEL_F0_GAP_SECONDS
                if single_vowel_event
                else _SOULX_MAX_INTERIOR_F0_GAP_SECONDS
            )
            max_gap_frames = max(1, int(frame_rate * max_gap_seconds))
            event_f0 = _interpolate_short_f0_gaps(
                source_f0[frame_cursor:frame_end],
                max_gap_frames,
                fill_note_edges=single_vowel_event,
            )
            voiced = event_f0 > 0
            event_contour = contour[frame_cursor:frame_end]
            if np.any(voiced):
                cents = 1200.0 * np.log2(event_f0[voiced] / target_frequency)
                centered_cents = cents - np.median(cents)
                event_contour[voiced] = target_frequency * np.exp2(
                    centered_cents / 1200.0
                )
            else:
                event_contour[:] = target_frequency
        frame_ranges.append((frame_start, frame_end))
        frame_cursor = frame_end

    for index, event in enumerate(events):
        if event.rest or event.tie_from_previous:
            continue
        group_end = index + 1
        while group_end < len(events) and events[group_end].tie_from_previous:
            group_end += 1
        vibrato = next(
            (
                tied_event.vibrato
                for tied_event in events[index:group_end]
                if tied_event.vibrato is not None
            ),
            None,
        )
        if vibrato is None:
            continue

        start_frame = frame_ranges[index][0]
        end_frame = frame_ranges[group_end - 1][1]
        event_contour = contour[start_frame:end_frame]
        delay_seconds = float(vibrato.delay_beats) * 60.0 / bpm
        frame_times: npt.NDArray[np.float64] = (
            np.arange(len(event_contour), dtype=np.float64) / frame_rate
        )
        vibrato_mask = (frame_times >= delay_seconds) & (event_contour > 0)
        if np.any(vibrato_mask):
            vibrato_seconds = frame_times[vibrato_mask] - delay_seconds
            cents_offset = (
                np.rint(
                    np.sin(2.0 * np.pi * vibrato.speed_hz * vibrato_seconds)
                    * vibrato.cents
                    / 20.0
                )
                * 20.0
            )
            event_contour[vibrato_mask] *= np.exp2(cents_offset / 1200.0)

    return " ".join(f"{frequency:.10g}" for frequency in contour)


def _score_event_frame_count(
    event: _ScoreEvent,
    bpm: int,
    sample_rate: int,
    hop_size: int,
) -> int:
    """Return a score event's duration rounded to the model frame grid."""
    duration_seconds = (
        event.duration_numerator / event.duration_denominator * 60.0 / bpm
    )
    return round(duration_seconds * sample_rate / hop_size)


def _crossfade_streaming_audio(
    previous_audio: np.ndarray,
    context_audio: np.ndarray,
    max_overlap_samples: int,
) -> np.ndarray:
    """Blend two versions of a shared score tail with constant-amplitude fades."""
    overlap_samples = min(
        max_overlap_samples,
        previous_audio.size,
        context_audio.size,
    )
    if overlap_samples <= 0:
        return np.empty(0, dtype=np.float32)
    fade_in = np.linspace(0.0, 1.0, overlap_samples, dtype=np.float32)
    fade_out = 1.0 - fade_in
    blended = (
        previous_audio[-overlap_samples:] * fade_out
        + context_audio[-overlap_samples:] * fade_in
    )
    return np.ascontiguousarray(blended, dtype=np.float32)


def _fit_audio_to_score_samples(
    audio: np.ndarray,
    target_samples: int,
    trailing_rest: bool,
) -> np.ndarray:
    """Align one inference waveform to its cumulative score frame span."""
    if audio.size >= target_samples:
        return np.ascontiguousarray(audio[:target_samples], dtype=np.float32)
    missing_samples = target_samples - audio.size
    if trailing_rest:
        padded_audio = np.pad(audio, (0, missing_samples))
    else:
        padded_audio = np.pad(
            audio,
            (0, missing_samples),
            mode="reflect" if audio.size > 1 else "edge",
        )
    return np.ascontiguousarray(padded_audio, dtype=np.float32)


def _prepend_onset_rest(
    metadata: dict[str, str],
    duration_seconds: float,
) -> dict[str, str]:
    """Add silent model context before a target without changing its score."""
    return {
        **metadata,
        "duration": f"{duration_seconds:.10g} {metadata['duration']}",
        "phoneme": f"<SP> {metadata['phoneme']}",
        "note_pitch": f"0 {metadata['note_pitch']}",
        "note_type": f"1 {metadata['note_type']}",
    }


def _serialize_f0(values: np.ndarray) -> str:
    """Serialize finite positive F0 values, retaining zero-valued unvoiced frames."""
    frequencies = np.asarray(values, dtype=np.float64).reshape(-1)
    frequencies = np.where(
        np.isfinite(frequencies) & (frequencies > 0), frequencies, 0.0
    )
    return " ".join(f"{frequency:.10g}" for frequency in frequencies)


def load_upstream_source(meanflow: bool = False) -> Path:
    """Return the exact pinned SoulX source checkout, downloading it once if needed.

    The legacy code remains intact. The optional MeanFlow variant uses the
    reviewed immutable contributor commit from the upstream pull request.

    Args:
        meanflow: Select the MeanFlow-compatible source instead of legacy CFM.

    Returns:
        Path: Verified checkout directory.
    """
    from git import Repo

    source_parent = backend_environments_dir(create=True) / "soulxsinger-source"
    source_parent.mkdir(parents=True, exist_ok=True)
    revision = (
        SOULX_SINGER_MEANFLOW_CODE_REVISION if meanflow else SOULX_SINGER_CODE_REVISION
    )
    source_root = source_parent / revision
    package_path = source_root / "soulxsinger" / "models" / "soulxsinger.py"
    try:
        with exclusive_lock(source_parent / ".install.lock", timeout=300.0):
            if package_path.is_file():
                try:
                    repository = Repo(source_root)
                except Exception as error:
                    raise BackendError(
                        "Unable to prepare the pinned SoulX-Singer source",
                        error_code="soulx_source_revision_mismatch",
                    ) from error
                if repository.head.commit.hexsha != revision or repository.is_dirty():
                    raise BackendError(
                        "Unable to prepare the pinned SoulX-Singer source",
                        error_code="soulx_source_revision_mismatch",
                    )
                return source_root

            if source_root.exists():
                shutil.rmtree(source_root)
            try:
                repository = Repo.clone_from(
                    SOULX_SINGER_CODE_REPOSITORY,
                    source_root,
                    no_checkout=True,
                    multi_options=["--filter=blob:none"],
                )
                if meanflow:
                    repository.git.fetch("origin", revision)
                repository.git.checkout(revision)
                if repository.head.commit.hexsha != revision:
                    raise BackendError(
                        "Unable to prepare the pinned SoulX-Singer source",
                        error_code="soulx_source_revision_mismatch",
                    )
            except Exception as error:
                if source_root.exists():
                    shutil.rmtree(source_root, ignore_errors=True)
                if isinstance(error, BackendError):
                    raise
                raise BackendError(
                    "Unable to prepare the pinned SoulX-Singer source",
                    error_code="soulx_source_unavailable",
                ) from error
    except Exception as error:
        if isinstance(error, BackendError):
            raise
        raise BackendError(
            "Unable to prepare the pinned SoulX-Singer source",
            error_code="soulx_source_unavailable",
        ) from error
    return source_root


def _configure_meanflow_checkpoint(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    meanflow: bool,
) -> None:
    """Attach the interval projection only to the selected MeanFlow checkpoint.

    Args:
        model: Fresh SoulX model built from the reviewed config.
        state_dict: Checkpoint tensors obtained with the safe weights-only loader.
        meanflow: Whether the user selected MeanFlow.

    Raises:
        BackendError: If the selected checkpoint has the wrong architecture.
    """
    interval = state_dict.get(_MEANFLOW_INTERVAL_KEY)
    if (interval is not None) != meanflow:
        raise BackendError(
            "SoulX-Singer checkpoint does not match the selected variant",
            error_code="soulx_checkpoint_variant_mismatch",
        )
    if interval is None:
        return

    estimator = model.get_submodule("cfm_decoder.model.diff_estimator")
    embedding = estimator.get_submodule("diff_step_embedding")
    dim = getattr(embedding, "dim", None)
    if (
        not isinstance(dim, int)
        or dim <= 0
        or interval.shape != (dim, dim)
        or not interval.is_floating_point()
    ):
        raise BackendError(
            "SoulX-Singer MeanFlow interval projection has the wrong shape or dtype",
            error_code="soulx_checkpoint_variant_mismatch",
        )
    estimator.add_module("interval", torch.nn.Linear(dim, dim, bias=False))
    cast(_SoulXMeanFlowModel, model).meanflow = True


def _load_soulx_reference_wav(
    wav_path: str,
    sample_rate: int,
) -> torch.Tensor:
    """Decode a prompt WAV without requiring TorchCodec or FFmpeg."""
    import soundfile as sf
    import torchaudio

    audio, source_sample_rate = sf.read(
        wav_path,
        dtype="float32",
        always_2d=True,
    )
    waveform = torch.from_numpy(np.ascontiguousarray(audio.T))
    if source_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            source_sample_rate,
            sample_rate,
        )
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform


def _configuration_int(value: object, name: str) -> int:
    """Convert an integer field from the pinned SoulX configuration."""
    if isinstance(value, bool):
        raise TypeError(f"SoulX-Singer configuration field '{name}' must be numeric")
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"SoulX-Singer configuration field '{name}' must be numeric")


def _configuration_float(value: object, name: str) -> float:
    """Convert a numeric field from the pinned SoulX configuration."""
    if isinstance(value, bool):
        raise TypeError(f"SoulX-Singer configuration field '{name}' must be numeric")
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"SoulX-Singer configuration field '{name}' must be numeric")


class SoulXSinger(CeluneBackend[Union[_SoulXRuntime, AudioCppRuntime]]):
    """Score- or F0-controlled singing backend using a CECHAR v5 ``sing`` voice."""

    name = "soulxsinger"
    chunk_rate = 1.0
    singing = True
    supports_audio_cpp = True
    uses_voice_bundles = True
    supported_languages = ("en",)
    default_voice = TTS_DEFAULT_VOICE

    def __init__(
        self,
        log: Callable[[str, str], None],
        fatal: Optional[Callable[[], None]] = None,
        quantize: bool = True,
        quantize_kv_cache: bool = True,
        high_precision: bool = False,
        streaming: bool = False,
        meanflow: bool = False,
        meanflow_steps: int = 8,
    ) -> None:
        """Initialize SoulX-Singer with selected conditioning and streaming modes.

        Args:
            log: Backend logging callback.
            fatal: Optional callback for unrecoverable worker failures.
            quantize: Select Q8_0 instead of F16 for audio.cpp, otherwise ignored.
            quantize_kv_cache: Shared cache policy, ignored by this backend.
            high_precision: Use frame-aligned F0 conditioning instead of score
                conditioning.
            streaming: Split long score sections into shorter inference calls.
            meanflow: Opt into the distilled MeanFlow singing checkpoint.
            meanflow_steps: Positive integer number of MeanFlow sampling steps.

        Raises:
            TypeError: If a boolean option or the step count has the wrong type.
            ValueError: If the MeanFlow step count is not positive.
        """
        discard(quantize_kv_cache)
        if not isinstance(high_precision, bool):
            raise TypeError("high_precision must be a boolean")
        if not isinstance(streaming, bool):
            raise TypeError("streaming must be a boolean")
        if not isinstance(meanflow, bool):
            raise TypeError("meanflow must be a boolean")
        if isinstance(meanflow_steps, bool) or not isinstance(meanflow_steps, int):
            raise TypeError("meanflow_steps must be an integer")
        if meanflow_steps <= 0:
            raise ValueError("meanflow_steps must be positive")
        super().__init__(
            log=log,
            model_name=SOULX_SINGER_MODEL_ID,
            fatal=fatal,
            quantize=False,
            quantize_kv_cache=False,
            singing=True,
        )
        self.quantization_requested = quantize
        self.high_precision = high_precision
        self.streaming = streaming
        self.meanflow = meanflow
        self.meanflow_steps = meanflow_steps
        self._source_modules: Optional[_SoulXSourceModules] = None
        self._validate_refs()

    def _prepare_source_modules(self) -> _SoulXSourceModules:
        """Load the pinned model and enabled preprocessing modules once."""
        source_modules = getattr(self, "_source_modules", None)
        if isinstance(source_modules, _SoulXSourceModules):
            return source_modules

        source_root = (
            load_upstream_source(meanflow=True)
            if getattr(self, "meanflow", False)
            else load_upstream_source()
        )
        # An isolated worker owns one variant. Never reuse imported modules
        # from a different checkout after changing the checkpoint option.
        for package_name in ("soulxsinger", "preprocess.tools.f0_extraction"):
            loaded_package = sys.modules.get(package_name)
            package_file = getattr(loaded_package, "__file__", None)
            if isinstance(package_file, str) and not Path(
                package_file
            ).resolve().is_relative_to(source_root.resolve()):
                raise BackendError(
                    "Restart the SoulX-Singer worker before changing checkpoint variants",
                    error_code="soulx_source_revision_mismatch",
                )
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))

        model_module = importlib.import_module("soulxsinger.models.soulxsinger")
        processor_module = importlib.import_module("soulxsinger.utils.data_processor")
        cast(
            _SoulXDataProcessorModule, processor_module
        ).load_wav = _load_soulx_reference_wav
        f0_module = (
            importlib.import_module("preprocess.tools.f0_extraction")
            if getattr(self, "high_precision", False)
            else None
        )

        source_modules = _SoulXSourceModules(
            root=source_root,
            model=model_module,
            processor=processor_module,
            f0=f0_module,
        )
        self._source_modules = source_modules
        return source_modules

    def prepare_model_loading(self) -> None:
        """Prime native SoulX imports before CEDTS starts request threads."""
        if self.effective_inference_mode != "audio_cpp":
            self._prepare_source_modules()

    @staticmethod
    def _get_default_loader() -> Optional[CEVoiceLoader]:
        """Return the active CEVOICE loader for SoulX-Singer."""
        return default_loader()

    @staticmethod
    def _validate_singing_voice(loader: CEVoiceLoader) -> tuple[str, Path]:
        """Return the CECHAR v5 singing score and WAV path for one pack."""
        bundle = loader.bundle
        voice = bundle.voices.get(SINGING_VOICE_NAME)
        character = bundle_character_name(bundle) or bundle.path.stem
        if (
            bundle.metadata.get("version") != V5_VERSION
            or bundle.singing_voice != SINGING_VOICE_NAME
            or not isinstance(voice, Mapping)
            or not isinstance(voice.get("cesn"), str)
            or not str(voice.get("cesn", "")).strip()
        ):
            raise InvalidCharacterError(character)
        return voice["cesn"], loader.materialize(SINGING_VOICE_NAME, "wav")

    def _validate_refs(self) -> None:
        """Validate the active pack's hidden CECHAR v5 singing reference."""
        loader = self._get_default_loader()
        if loader is not None:
            self._validate_singing_voice(loader)

    @property
    def voices(self) -> list[str]:
        """Return visible TTS voices while keeping the hidden ``sing`` voice private."""
        compatible_bundle = self._require_compatible_bundle()
        if compatible_bundle is None:
            return []
        return list(compatible_bundle[1])

    def _model_files(self) -> list[str]:
        """Return the files required by the selected checkpoint."""
        return (
            _MEANFLOW_MODEL_FILES if getattr(self, "meanflow", False) else _MODEL_FILES
        )

    def _model_revision(self) -> str:
        """Keep the original cached model snapshot independent of MeanFlow."""
        return (
            SOULX_SINGER_MEANFLOW_REVISION
            if getattr(self, "meanflow", False)
            else SOULX_SINGER_REVISION
        )

    def model_is_available_locally(
        self,
        model: str,
        lang: Optional[str] = None,
    ) -> tuple[bool, Optional[str]]:
        """Check the pinned model snapshot without contacting Hugging Face."""
        discard(lang)
        if model != SOULX_SINGER_MODEL_ID:
            return False, None
        available, snapshot_path = cached_hf_snapshot_path(
            model,
            self._model_files(),
            self._model_revision(),
        )
        if available and getattr(self, "high_precision", False):
            f0_available, _ = cached_hf_snapshot_path(
                SOULX_SINGER_RMVPE_MODEL_ID,
                _RMVPE_FILES,
            )
            return f0_available, snapshot_path
        return available, snapshot_path

    def _ensure_f0_checkpoint(self) -> Path:
        """Return the reviewed RMVPE checkpoint, downloading it when required."""
        metadata = require_model_consent(SOULX_SINGER_RMVPE_MODEL_ID)
        available, snapshot_path = cached_hf_snapshot_path(
            SOULX_SINGER_RMVPE_MODEL_ID,
            _RMVPE_FILES,
            metadata.revision,
        )
        if not available or snapshot_path is None:
            with huggingface_progress(self.report_progress):
                snapshot_path = snapshot_download(
                    repo_id=SOULX_SINGER_RMVPE_MODEL_ID,
                    revision=metadata.revision,
                    allow_patterns=_RMVPE_FILES,
                    cache_dir=str(huggingface_hub_cache_dir(create=True)),
                )
        checkpoint = Path(snapshot_path) / _RMVPE_FILES[0]
        if not checkpoint.is_file():
            raise BackendError(
                "SoulX-Singer RMVPE checkpoint is unavailable",
                error_code="soulx_f0_checkpoint_unavailable",
            )
        return checkpoint

    def preload_models(self) -> None:
        """Prepare the selected audio.cpp package or native SoulX checkpoint."""
        if self.effective_inference_mode == "audio_cpp":
            unsupported_options = self.high_precision or self.streaming or self.meanflow
            if unsupported_options:
                self.fallback_audio_cpp_to_native(
                    RuntimeError(
                        "audio.cpp SoulX-Singer supports score-controlled offline "
                        "generation only"
                    )
                )
            else:
                require_model_consent(SOULX_SINGER_MODEL_ID, SOULX_SINGER_REVISION)
                try:
                    if not torch.cuda.is_available():
                        raise RuntimeError(
                            "audio.cpp requires an available CUDA device"
                        )
                    ensure_audio_cpp_server(
                        report_progress=self.report_progress,
                        log=self.log,
                        backend_name=self.name,
                    )
                except Exception as error:
                    self.fallback_audio_cpp_to_native(error)
                if self.effective_inference_mode == "audio_cpp":
                    return

        require_model_consent(SOULX_SINGER_MODEL_ID, self._model_revision())
        available, _ = self.model_is_available_locally(SOULX_SINGER_MODEL_ID)
        if not available:
            with huggingface_progress(self.report_progress):
                snapshot_download(
                    repo_id=SOULX_SINGER_MODEL_ID,
                    revision=self._model_revision(),
                    allow_patterns=self._model_files(),
                    cache_dir=str(huggingface_hub_cache_dir(create=True)),
                )
        if getattr(self, "high_precision", False):
            self._ensure_f0_checkpoint()
        if getattr(self, "meanflow", False):
            load_upstream_source(meanflow=True)
        else:
            load_upstream_source()

    def load_model(
        self, model_id: str, **kwargs: BackendArgumentValue
    ) -> Union[_SoulXRuntime, AudioCppRuntime]:
        """Load the verified audio.cpp SVS package or native SoulX checkpoint."""
        del kwargs
        if model_id != SOULX_SINGER_MODEL_ID:
            raise BackendError(
                f"SoulX-Singer does not support model {model_id!r}",
                error_code="soulx_unsupported_model",
            )
        require_model_consent(model_id, self._model_revision())
        if self.effective_inference_mode == "audio_cpp" and (
            self.high_precision or self.streaming or self.meanflow
        ):
            self.fallback_audio_cpp_to_native(
                RuntimeError(
                    "audio.cpp SoulX-Singer supports score-controlled offline "
                    "generation only"
                )
            )
        if self.effective_inference_mode == "audio_cpp":
            artifact = audio_cpp_model_artifact(
                self.name,
                model_id,
                quantize=self.quantization_requested,
            )
            if artifact is None:
                self.fallback_audio_cpp_to_native(
                    RuntimeError(
                        f"audio.cpp has no verified SoulX-Singer package for {model_id!r}"
                    )
                )
            else:
                try:
                    if not torch.cuda.is_available():
                        raise RuntimeError(
                            "audio.cpp requires an available CUDA device"
                        )
                    runtime = load_audio_cpp_tts_model(
                        artifact,
                        backend_id=self.name,
                        sample_rate=24_000,
                        torch_root=Path(torch.__file__).resolve().parent,
                        device=torch.cuda.current_device(),
                        log=self.log,
                        report_progress=self.report_progress,
                        task=artifact.task,
                        mode=artifact.mode,
                    )
                except Exception as error:
                    self.fallback_audio_cpp_to_native(error)
                else:
                    self.quantization_attempted = self.quantization_requested
                    self.quantization_active = artifact.quantization == "Q8_0"
                    self.model = runtime
                    return runtime

        if not torch.cuda.is_available():
            raise BackendError(
                "SoulX-Singer requires a CUDA-capable GPU",
                error_code="soulx_cuda_required",
            )

        def report_stage(step: int) -> None:
            """Report numeric progress for one model-loading stage."""
            self.report_progress(step, _MODEL_LOAD_STEPS)

        report_stage(0)
        source_modules = self._prepare_source_modules()
        source_root = source_modules.root
        module = source_modules.model
        processor_module = source_modules.processor
        try:
            omega_conf = cast(
                _OmegaConfModule,
                importlib.import_module("omegaconf"),
            )
        except ImportError as error:
            raise BackendError(
                "SoulX-Singer requires the OmegaConf package",
                error_code="soulx_dependencies_missing",
            ) from error

        available, snapshot_path = self.model_is_available_locally(model_id)
        if not available or snapshot_path is None:
            with huggingface_progress(self.report_progress):
                snapshot_path = snapshot_download(
                    repo_id=model_id,
                    revision=self._model_revision(),
                    allow_patterns=self._model_files(),
                    cache_dir=str(huggingface_hub_cache_dir(create=True)),
                )

        snapshot = Path(snapshot_path)
        report_stage(1)
        config = omega_conf.OmegaConf.load(str(snapshot / "config.yaml"))
        config_values = cast(Mapping[str, object], config)
        audio_config = cast(Mapping[str, object], config_values["audio"])
        inference_config = cast(Mapping[str, object], config_values["infer"])
        sample_rate = _configuration_int(audio_config["sample_rate"], "sample_rate")
        hop_size = _configuration_int(audio_config["hop_size"], "hop_size")
        inference_steps = _configuration_int(inference_config["n_steps"], "n_steps")
        cfg = _configuration_float(inference_config["cfg"], "cfg")
        meanflow = getattr(self, "meanflow", False)
        if meanflow:
            inference_steps = self.meanflow_steps
            cfg = 0.0
        device = torch.device("cuda")
        model_type = cast(Callable[..., torch.nn.Module], module.SoulXSinger)
        report_stage(2)
        model = model_type(config)
        report_stage(3)
        checkpoint = cast(
            Mapping[str, object],
            # who is still shipping .pt in 2026?
            # we don't want her to play russian roulette with pickled imports
            #
            # `weights_only=True` restricts unpickling to allowed globals,
            # reducing the risk of arbitrary code execution
            torch.load(  # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
                snapshot / ("model-mf.pt" if meanflow else "model.pt"),
                map_location="cpu",
                weights_only=True,
            ),
        )
        state_dict = cast(Mapping[str, torch.Tensor], checkpoint["state_dict"])
        report_stage(4)
        _configure_meanflow_checkpoint(model, state_dict, meanflow)
        model.load_state_dict(state_dict, strict=True)
        report_stage(5)
        if meanflow:
            # Keep diffusion time/interval layers, mel and vocoder in FP32.
            # The pinned MeanFlow inference path uses selective CUDA autocast.
            model.float()
        else:
            model.half()
            mel = getattr(model, "mel", None)
            if isinstance(mel, torch.nn.Module):
                mel.float()
        model.eval()
        model.to(device)

        processor_type = cast(
            Callable[..., _SoulXDataProcessor], processor_module.DataProcessor
        )
        report_stage(6)
        processor = processor_type(
            hop_size=hop_size,
            sample_rate=sample_rate,
            phoneset_path=str(
                source_root / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"
            ),
            device=str(device),
        )
        f0_extractor: Optional[_SoulXF0Extractor] = None
        if getattr(self, "high_precision", False):
            if source_modules.f0 is None:
                raise BackendError(
                    "SoulX-Singer F0 extraction source is unavailable",
                    error_code="soulx_f0_extractor_unavailable",
                )
            f0_type = cast(
                Callable[..., _SoulXF0Extractor], source_modules.f0.F0Extractor
            )
            f0_extractor = f0_type(
                str(self._ensure_f0_checkpoint()),
                device=str(device),
                is_half=True,
                target_sr=sample_rate,
                hop_size=hop_size,
                verbose=False,
            )
        report_stage(7)
        runtime = _SoulXRuntime(
            model=cast(_SoulXInferenceModel, model),
            processor=processor,
            sample_rate=sample_rate,
            inference_steps=inference_steps,
            cfg=cfg,
            f0_extractor=f0_extractor,
        )
        self.model = runtime
        self.report_progress(_MODEL_LOAD_STEPS, _MODEL_LOAD_STEPS)
        return runtime

    def cesn_to_model(self, text: str) -> str:
        """Convert validated CESN into the score payload consumed by SoulX-Singer."""
        if not contains_cesn_note_event(text):
            raise CESNValidationError("No CESN notation found")
        sections = parse_cesn(text, supported_languages=self.supported_languages)
        prepared = tuple(_serialize_section(section) for section in sections)
        return json.dumps(
            {
                "backend": self.name,
                "version": 2,
                "sections": [_score_to_dict(section) for section in prepared],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _singer_loader(
        singer_path: str,
        owned_loaders: dict[str, CEVoiceLoader],
    ) -> CEVoiceLoader:
        """Resolve a singer pack through the active loader or a request-local loader."""
        path = Path(singer_path).resolve()
        active_loader = default_loader()
        if active_loader is not None and active_loader.bundle.path.resolve() == path:
            SoulXSinger._validate_singing_voice(active_loader)
            return active_loader
        path_key = str(path)
        cached_loader = owned_loaders.get(path_key)
        if cached_loader is not None:
            return cached_loader
        try:
            loader = CEVoiceLoader(CEVoice.open(path))
        except (OSError, ValueError, CEVoiceError) as error:
            raise InvalidCharacterError(path.stem) from error
        try:
            SoulXSinger._validate_singing_voice(loader)
        except Exception:
            loader.close()
            raise
        owned_loaders[path_key] = loader
        return loader

    @staticmethod
    def _prompt_data(
        runtime: _SoulXRuntime,
        loader: CEVoiceLoader,
        score_text: str,
        reference_wav: Path,
        high_precision: bool = False,
    ) -> dict[str, Optional[torch.Tensor]]:
        """Build or retrieve prompt tensors for the selected conditioning mode."""
        stat = loader.bundle.path.stat()
        cache_key = f"{loader.bundle.path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"
        if high_precision:
            cache_key = f"{cache_key}:melody"
        prompt_data = runtime.prompt_cache.get(cache_key)
        if prompt_data is not None:
            return prompt_data
        sections = parse_cesn(
            score_text,
            supported_languages=SoulXSinger.supported_languages,
        )
        if any(
            section.language.split("-")[0].casefold() != "en" for section in sections
        ):
            raise CESNUnsupportedFeatureError(
                "SoulX-Singer reference scores must use English"
            )
        metadata_sections = tuple(
            SoulXSinger._metadata(
                tuple(
                    _score_event(event)
                    for block in section.blocks
                    for event in block.events
                ),
                section.bpm,
                runtime,
                character_name=(
                    bundle_character_name(loader.bundle) or loader.bundle.path.stem
                ),
                pitch_range=loader.bundle.singing_pitch_range or (0, 127),
            )
            for section in sections
        )
        prompt_metadata = {
            key: " ".join(section[key] for section in metadata_sections)
            for key in metadata_sections[0]
        }
        if high_precision:
            if runtime.f0_extractor is None:
                raise BackendError(
                    "SoulX-Singer F0 extraction is unavailable",
                    error_code="soulx_f0_extractor_unavailable",
                )
            prompt_metadata["f0"] = _serialize_f0(
                runtime.f0_extractor.process(str(reference_wav), verbose=False)
            )
        prompt_data = runtime.processor.process(prompt_metadata, str(reference_wav))
        runtime.prompt_cache[cache_key] = prompt_data
        return prompt_data

    @staticmethod
    def _metadata(
        events: tuple[_ScoreEvent, ...],
        bpm: int,
        runtime: Optional[_SoulXRuntime],
        character_name: Optional[str] = None,
        pitch_range: Optional[tuple[int, int]] = None,
    ) -> dict[str, str]:
        """Translate CESN events into score fields and optional framewise F0."""
        durations: list[str] = []
        phonemes: list[str] = []
        pitches: list[str] = []
        note_types: list[str] = []
        previous_phone_tokens: Optional[tuple[str, ...]] = None
        for event in events:
            beats = event.duration_numerator / event.duration_denominator
            durations.append(f"{beats * 60 / bpm:.10g}")
            if event.rest:
                phonemes.append("<SP>")
                pitches.append("0")
                note_types.append("1")
                previous_phone_tokens = None
                continue

            if event.ipa is None:
                raise CESNBackendFormatError(
                    "prepared CESN note is missing its IPA syllable"
                )
            try:
                phone_spans = list(_ipa_to_arpabet_symbols(event.ipa))
            except _UnrepresentableIPASymbol as error:
                _raise_unrepresentable_ipa(event, error)
            except ValueError:
                _raise_unrepresentable_ipa(
                    event,
                    _UnrepresentableIPASymbol(event.ipa, 0),
                )
            phone_tokens = [phone for phone, _start, _end in phone_spans]
            phone_symbols = [f"en_{token}" for token in phone_tokens]
            if not phone_symbols:
                _raise_unrepresentable_ipa(
                    event,
                    _UnrepresentableIPASymbol(event.ipa, 0),
                )
            for symbol, (_phone, start, end) in zip(phone_symbols, phone_spans):
                if runtime is not None and symbol not in runtime.processor.phone2idx:
                    _raise_unrepresentable_ipa(
                        event,
                        _UnrepresentableIPASymbol(event.ipa[start:end], start),
                    )
            phonemes.append("en_" + "-".join(phone_tokens))
            if character_name is not None and pitch_range is not None:
                try:
                    midi_pitch = _pitch_to_midi_for_singer(
                        event.pitch or "",
                        character_name,
                        pitch_range,
                    )
                except CESNRangeError as error:
                    error.source_start = event.note_source_start
                    error.source_end = event.note_source_end
                    raise
            else:
                midi_pitch = pitch_to_midi(event.pitch or "")
            pitches.append(str(midi_pitch))
            current_phone_tokens = tuple(phone_tokens)
            is_repeated_slur = event.slur_from_previous and (
                current_phone_tokens == previous_phone_tokens
                or _is_vowel_continuation(previous_phone_tokens, current_phone_tokens)
            )
            note_types.append(
                "3" if event.tie_from_previous or is_repeated_slur else "2"
            )
            previous_phone_tokens = current_phone_tokens

        metadata = {
            "duration": " ".join(durations),
            "phoneme": " ".join(phonemes),
            "note_pitch": " ".join(pitches),
            "note_type": " ".join(note_types),
        }
        return metadata

    @staticmethod
    def _audio_cpp_score_fields(
        events: tuple[_ScoreEvent, ...],
        bpm: int,
        character_name: str,
        pitch_range: tuple[int, int],
    ) -> tuple[dict[str, str], float]:
        """Build score strings accepted by audio.cpp and return their duration."""
        metadata = SoulXSinger._metadata(
            events,
            bpm,
            None,
            character_name=character_name,
            pitch_range=pitch_range,
        )
        duration = math.fsum(float(value) for value in metadata["duration"].split())
        if not math.isfinite(duration) or duration <= 0:
            raise CESNBackendFormatError("SoulX-Singer score duration must be positive")
        return metadata, duration

    @staticmethod
    def _extract_performance_f0(
        runtime: _SoulXRuntime,
        audio: np.ndarray,
    ) -> np.ndarray:
        """Extract a score-conditioned performance F0 track from temporary audio."""
        if runtime.f0_extractor is None:
            raise BackendError(
                "SoulX-Singer F0 extraction is unavailable",
                error_code="soulx_f0_extractor_unavailable",
            )
        import soundfile as sf

        with tempfile.TemporaryDirectory(
            prefix="celune-soulx-f0-",
            dir=temp_data_dir(create=True),
        ) as directory:
            audio_path = Path(directory) / "performance.wav"
            sf.write(audio_path, audio, runtime.sample_rate, subtype="FLOAT")
            return runtime.f0_extractor.process(str(audio_path), verbose=False)

    def _generate_audio_cpp_stream(
        self,
        model: AudioCppRuntime,
        **kwargs: BackendArgumentValue,
    ) -> Iterator[BackendGeneration]:
        """Run each CESN section as one complete audio.cpp SVS task."""
        if self.high_precision or self.streaming or self.meanflow:
            raise BackendError(
                "audio.cpp SoulX-Singer supports score-controlled offline generation only",
                error_code="soulx_audio_cpp_mode_unsupported",
            )
        text = kwargs.pop("text", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not text.lstrip().startswith("{"):
            if not contains_cesn_note_event(text):
                raise CESNValidationError("No CESN notation found")
            text = self.cesn_to_model(text)
        sections = decode_score(text)
        if not sections:
            raise CESNBackendFormatError("SoulX-Singer score has no sections")
        requested_seed = kwargs.pop("seed", None)
        if requested_seed is not None and (
            not isinstance(requested_seed, int) or isinstance(requested_seed, bool)
        ):
            raise TypeError("Error: seed must be an integer")
        self._apply_seed()
        base_seed = (
            requested_seed
            if isinstance(requested_seed, int)
            else self.current_seed
            if self.current_seed is not None
            else 2026
        )
        owned_loaders: dict[str, CEVoiceLoader] = {}
        first_chunk_time: Optional[float] = None
        try:
            for section_index, section in enumerate(sections):
                if section.language.split("-")[0].casefold() != "en":
                    raise CESNUnsupportedFeatureError(
                        "SoulX-Singer supports English CESN only"
                    )
                loader = self._singer_loader(section.singer_path, owned_loaders)
                reference_score, reference_wav = self._validate_singing_voice(loader)
                reference_sections = parse_cesn(
                    reference_score,
                    supported_languages=self.supported_languages,
                )
                if not reference_sections or any(
                    reference_section.language.split("-")[0].casefold() != "en"
                    for reference_section in reference_sections
                ):
                    raise CESNUnsupportedFeatureError(
                        "SoulX-Singer reference scores must use English"
                    )
                character_name = (
                    bundle_character_name(loader.bundle) or loader.bundle.path.stem
                )
                pitch_range = loader.bundle.singing_pitch_range or (0, 127)
                reference_parts = tuple(
                    self._audio_cpp_score_fields(
                        tuple(
                            _score_event(event)
                            for block in reference_section.blocks
                            for event in block.events
                        ),
                        reference_section.bpm,
                        character_name,
                        pitch_range,
                    )
                    for reference_section in reference_sections
                )
                reference_fields = {
                    key: " ".join(fields[key] for fields, _duration in reference_parts)
                    for key in reference_parts[0][0]
                }
                reference_duration = math.fsum(
                    duration for _fields, duration in reference_parts
                )
                target_fields, target_duration = self._audio_cpp_score_fields(
                    section.events,
                    section.bpm,
                    character_name,
                    pitch_range,
                )
                reference_segment: dict[str, JSONSerializable] = dict(reference_fields)
                reference_segment["time"] = [0.0, reference_duration * 1000.0]
                target_segment: dict[str, JSONSerializable] = dict(target_fields)
                target_segment["time"] = [0.0, target_duration * 1000.0]
                with tempfile.TemporaryDirectory(
                    prefix="celune-soulx-audio-cpp-",
                    dir=temp_data_dir(create=True),
                ) as directory:
                    reference_metadata_path = Path(directory) / "reference.json"
                    target_metadata_path = Path(directory) / "target.json"
                    reference_metadata_path.write_text(
                        json.dumps([reference_segment], ensure_ascii=False),
                        encoding="utf-8",
                    )
                    target_metadata_path.write_text(
                        json.dumps([target_segment], ensure_ascii=False),
                        encoding="utf-8",
                    )
                    request_body: JSON = {
                        "voice_ref": reference_wav.resolve().as_posix(),
                        "options": {
                            "reference_metadata_file": (
                                reference_metadata_path.resolve().as_posix()
                            ),
                            "target_metadata_file": (
                                target_metadata_path.resolve().as_posix()
                            ),
                            "control": "score",
                            "seed": (base_seed + section_index) & 0xFFFFFFFF,
                        },
                    }
                    audio, sample_rate = model.run_offline_task(
                        request_body,
                        maximum_audio_seconds=max(10.0, target_duration + 2.0),
                    )
                if not np.isfinite(audio).all():
                    raise RuntimeError(
                        "audio.cpp SoulX-Singer returned non-finite audio"
                    )
                audio = np.ascontiguousarray(
                    np.clip(audio, -1.0, 1.0),
                    dtype=np.float32,
                )
                if first_chunk_time is None:
                    first_chunk_time = time.monotonic()
                yield (
                    audio,
                    sample_rate,
                    {
                        "backend": self.name,
                        "chunk_index": section_index,
                        "chunk_steps": len(sections),
                        "total_steps_so_far": section_index + 1,
                        "section_caption": section.display_text,
                        "section_final": True,
                        "first_chunk_time": first_chunk_time,
                        "is_final": section_index + 1 == len(sections),
                    },
                )
        finally:
            for loader in owned_loaders.values():
                loader.close()

    def generate_stream(
        self,
        model: Union[_SoulXRuntime, AudioCppRuntime],
        **kwargs: BackendArgumentValue,
    ) -> Iterator[BackendGeneration]:
        """Generate with native score conditioning or audio.cpp offline SVS."""
        if isinstance(model, AudioCppRuntime):
            yield from self._generate_audio_cpp_stream(model, **kwargs)
            return

        high_precision = getattr(self, "high_precision", False) is True
        streaming = getattr(self, "streaming", False) is True
        text = kwargs.pop("text", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not text.lstrip().startswith("{"):
            if not contains_cesn_note_event(text):
                raise CESNValidationError("No CESN notation found")
            text = self.cesn_to_model(text)
        sections = decode_score(text)
        inference_sections: list[_SoulXInferenceChunk] = []
        for section in sections:
            if streaming:
                inference_sections.extend(_streaming_inference_chunks(section))
            else:
                target_start_beats, target_end_beats = _score_event_beat_span(
                    section.events,
                    Fraction(0),
                )
                inference_sections.append(
                    _SoulXInferenceChunk(
                        section=section,
                        section_final=True,
                        target_start_beats=target_start_beats,
                        target_end_beats=target_end_beats,
                    )
                )
        section_count = len(inference_sections)
        owned_loaders: dict[str, CEVoiceLoader] = {}
        first_chunk_time: Optional[float] = None
        pending_boundary_audio: Optional[np.ndarray] = None
        self._apply_seed()
        try:
            for section_index, inference_chunk in enumerate(inference_sections):
                section = inference_chunk.section
                section_final = inference_chunk.section_final
                if section.language.split("-")[0].casefold() != "en":
                    raise CESNUnsupportedFeatureError(
                        "SoulX-Singer supports English CESN only"
                    )
                loader = self._singer_loader(section.singer_path, owned_loaders)
                score_text, reference_wav = self._validate_singing_voice(loader)
                prompt_data = self._prompt_data(
                    model,
                    loader,
                    score_text,
                    reference_wav,
                    high_precision=high_precision,
                )
                character_name = (
                    bundle_character_name(loader.bundle) or loader.bundle.path.stem
                )
                target_metadata = self._metadata(
                    section.events,
                    section.bpm,
                    model,
                    character_name=character_name,
                    pitch_range=loader.bundle.singing_pitch_range or (0, 127),
                )
                target_events = (
                    section.events[1:]
                    if inference_chunk.context_event is not None
                    else section.events
                )
                target_start_frame = _score_beat_frame_index(
                    inference_chunk.target_start_beats,
                    section.bpm,
                    model.sample_rate,
                    model.processor.hop_size,
                )
                target_end_frame = _score_beat_frame_index(
                    inference_chunk.target_end_beats,
                    section.bpm,
                    model.sample_rate,
                    model.processor.hop_size,
                )
                target_samples = (
                    target_end_frame - target_start_frame
                ) * model.processor.hop_size
                onset_preroll_frames = round(
                    _MODEL_ONSET_PREROLL_SECONDS
                    * model.sample_rate
                    / model.processor.hop_size
                )
                onset_preroll_samples = onset_preroll_frames * model.processor.hop_size
                context_frames = (
                    _score_event_frame_count(
                        inference_chunk.context_event,
                        section.bpm,
                        model.sample_rate,
                        model.processor.hop_size,
                    )
                    if inference_chunk.context_event is not None
                    else 0
                )
                context_samples = context_frames * model.processor.hop_size
                onset_preroll_seconds = onset_preroll_samples / model.sample_rate
                model_metadata = _prepend_onset_rest(
                    target_metadata,
                    onset_preroll_seconds,
                )
                with torch.inference_mode():
                    if high_precision:
                        score_target_data = model.processor.process(
                            dict(model_metadata)
                        )
                        performance = model.model.infer(
                            {"prompt": prompt_data, "target": score_target_data},
                            auto_shift=False,
                            pitch_shift=0,
                            n_steps=model.inference_steps,
                            cfg=model.cfg,
                            control="score",
                            use_fp16=True,
                        )
                        performance_audio = np.ascontiguousarray(
                            np.clip(to_numpy_audio(performance), -1.0, 1.0),
                            dtype=np.float32,
                        )
                        performance_audio = _fit_audio_to_score_samples(
                            performance_audio,
                            onset_preroll_samples + context_samples + target_samples,
                            target_events[-1].rest,
                        )
                        extracted_f0 = self._extract_performance_f0(
                            model,
                            performance_audio,
                        )[onset_preroll_frames:]
                        target_f0 = _natural_f0_contour(
                            section.events,
                            target_metadata["duration"].split(),
                            target_metadata["note_pitch"].split(),
                            extracted_f0,
                            model.sample_rate,
                            model.processor.hop_size,
                            section.bpm,
                        )
                        model_metadata["f0"] = " ".join(
                            ["0"] * onset_preroll_frames + target_f0.split()
                        )
                        target_data = model.processor.process(dict(model_metadata))
                        audio = model.model.infer(
                            {"prompt": prompt_data, "target": target_data},
                            auto_shift=False,
                            pitch_shift=0,
                            n_steps=model.inference_steps,
                            cfg=model.cfg,
                            control="melody",
                            use_fp16=True,
                        )
                    else:
                        target_data = model.processor.process(dict(model_metadata))
                        audio = model.model.infer(
                            {"prompt": prompt_data, "target": target_data},
                            auto_shift=False,
                            pitch_shift=0,
                            n_steps=model.inference_steps,
                            cfg=model.cfg,
                            control="score",
                            use_fp16=True,
                        )
                generated_audio = np.ascontiguousarray(
                    np.clip(to_numpy_audio(audio), -1.0, 1.0),
                    dtype=np.float32,
                )
                target_start_sample = onset_preroll_samples + context_samples
                if generated_audio.size <= target_start_sample:
                    raise BackendError(
                        "SoulX-Singer generated no audio after onset conditioning",
                        error_code="soulx_empty_audio",
                    )
                context_audio = generated_audio[
                    onset_preroll_samples:target_start_sample
                ]
                section_audio = _fit_audio_to_score_samples(
                    generated_audio[target_start_sample:],
                    target_samples,
                    target_events[-1].rest,
                )
                if inference_chunk.context_event is not None:
                    overlap_frames = min(
                        context_frames,
                        max(
                            1,
                            round(
                                _SOULX_STREAMING_BOUNDARY_OVERLAP_SECONDS
                                * model.sample_rate
                                / model.processor.hop_size
                            ),
                        ),
                    )
                    overlap_samples = overlap_frames * model.processor.hop_size
                    if pending_boundary_audio is not None:
                        blended_audio = _crossfade_streaming_audio(
                            pending_boundary_audio,
                            context_audio,
                            overlap_samples,
                        )
                        section_audio = np.concatenate((blended_audio, section_audio))
                        pending_boundary_audio = None
                if not section_final:
                    next_context_event = inference_sections[
                        section_index + 1
                    ].context_event
                    if next_context_event is not None:
                        next_context_frames = _score_event_frame_count(
                            next_context_event,
                            section.bpm,
                            model.sample_rate,
                            model.processor.hop_size,
                        )
                        overlap_frames = min(
                            next_context_frames,
                            max(
                                1,
                                round(
                                    _SOULX_STREAMING_BOUNDARY_OVERLAP_SECONDS
                                    * model.sample_rate
                                    / model.processor.hop_size
                                ),
                            ),
                        )
                        overlap_samples = overlap_frames * model.processor.hop_size
                        if overlap_samples:
                            pending_boundary_audio = section_audio[-overlap_samples:]
                            section_audio = section_audio[:-overlap_samples]
                bytes_per_sample_frame = section_audio.dtype.itemsize * (
                    math.prod(section_audio.shape[1:]) if section_audio.ndim > 1 else 1
                )
                output_chunk_samples = max(
                    1,
                    _SOULX_MAX_OUTPUT_CHUNK_BYTES // bytes_per_sample_frame,
                )
                output_chunk_count = math.ceil(
                    section_audio.shape[0] / output_chunk_samples
                )
                if first_chunk_time is None:
                    first_chunk_time = time.monotonic()
                for output_chunk_index, start_sample in enumerate(
                    range(0, section_audio.shape[0], output_chunk_samples)
                ):
                    end_sample = min(
                        section_audio.shape[0],
                        start_sample + output_chunk_samples,
                    )
                    last_output_chunk = output_chunk_index + 1 == output_chunk_count
                    yield (
                        section_audio[start_sample:end_sample],
                        model.sample_rate,
                        {
                            "backend": self.name,
                            "chunk_index": section_index,
                            "chunk_steps": section_count,
                            "total_steps_so_far": section_index + 1,
                            "section_caption": section.display_text,
                            "section_final": section_final and last_output_chunk,
                            "first_chunk_time": first_chunk_time,
                            "is_final": (
                                section_index + 1 == section_count and last_output_chunk
                            ),
                        },
                    )
        finally:
            for loader in owned_loaders.values():
                loader.close()
