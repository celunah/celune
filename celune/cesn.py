# SPDX-License-Identifier: Apache-2.0
"""Parse and render section-based Celune Singing Notation."""

import re
import math
import warnings
import contextlib
import unicodedata
from pathlib import Path
from fractions import Fraction
from collections.abc import Callable
from dataclasses import field, dataclass
from typing import TYPE_CHECKING, Union, Optional, NamedTuple, cast

from iso639 import Lang, exceptions

from .i18n import string
from .exceptions import (
    CESNError,
    CEVoiceError,
    CESNMatchError,
    CESNAlignmentError,
    CESNNotationWarning,
    CESNValidationError,
    InvalidCharacterError,
    CESNUnsupportedFeatureError,
)

if TYPE_CHECKING:
    from .celune import Celune
    from .backends.tts.base import CeluneBackend


class CESNTuplet(NamedTuple):
    """A tuplet grouping actual events into a number of normal durations."""

    actual_count: int
    normal_count: int


class CESNTimeSignature(NamedTuple):
    """A time signature with denominator unit and units per measure."""

    unit: int
    measure: int

    @property
    def measure_duration_beats(self) -> Fraction:
        """Return the exact measure length in quarter-note beats."""
        return Fraction(self.measure * 4, self.unit)

    def duration_units(self, duration_beats: Fraction) -> Fraction:
        """Convert quarter-note beats to the signature's note-value units."""
        return duration_beats * self.unit / 4


_DEFAULT_TIME_SIGNATURE = CESNTimeSignature(4, 4)


class CESNVibrato(NamedTuple):
    """One note-local vibrato depth, speed, and note-value delay."""

    delay_note_type: int
    speed_hz: float
    cents: int

    @property
    def delay_beats(self) -> Fraction:
        """Return the vibrato delay as beats, with zero starting immediately."""
        if self.delay_note_type == 0:
            return Fraction(0)
        return Fraction(4, self.delay_note_type)


class CESNNoteEvent(NamedTuple):
    """A pitched note, duration, and optional tuplet timing."""

    pitch: str
    note_type: int
    dotted: bool
    tuplet: Optional[CESNTuplet] = None
    tuplet_start: bool = False
    vibrato: Optional[CESNVibrato] = None
    tie_from_previous: bool = False

    @property
    def duration_beats(self) -> Fraction:
        """Return this note's exact duration in quarter-note beats."""
        return _event_duration_beats(self.note_type, self.dotted, self.tuplet)


class CESNRestEvent(NamedTuple):
    """A timed rest that remains in notation without a lyric pair."""

    note_type: int
    dotted: bool
    tuplet: Optional[CESNTuplet] = None
    tuplet_start: bool = False

    @property
    def duration_beats(self) -> Fraction:
        """Return this rest's exact duration in quarter-note beats."""
        return _event_duration_beats(self.note_type, self.dotted, self.tuplet)


class CESNNotePair(NamedTuple):
    """One pitched note aligned with an explicit IPA syllable."""

    event: CESNNoteEvent
    ipa: str
    slur_from_previous: bool = False


class CESNEventTiming(NamedTuple):
    """Exact timeline position and meter-relative location of one event."""

    event: Union[CESNNotePair, CESNRestEvent]
    start_beats: Fraction
    duration_beats: Fraction
    time_signature: CESNTimeSignature
    measure_index: int
    beat_offset: Fraction


class CESNSinger(NamedTuple):
    """A resolved CECHAR v5 pack selected by its character name."""

    name: str
    bundle_path: Path
    pitch_range: tuple[int, int] = (0, 127)


@dataclass(frozen=True)
class CESNBlock:
    """One event-and-lyric pair inside a section."""

    lyrics: str
    events: tuple[Union[CESNNotePair, CESNRestEvent], ...]
    _source_note_spans: tuple[Optional[tuple[int, int]], ...] = field(
        default=(), compare=False, repr=False
    )
    _source_ipa_spans: tuple[Optional[tuple[int, int]], ...] = field(
        default=(), compare=False, repr=False
    )
    time_signature: CESNTimeSignature = field(default=_DEFAULT_TIME_SIGNATURE)

    @property
    def pairs(self) -> tuple[CESNNotePair, ...]:
        """Return pitched event/IPA pairs, excluding rests."""
        return tuple(event for event in self.events if isinstance(event, CESNNotePair))

    @property
    def duration_beats(self) -> Fraction:
        """Return this block's exact total duration in quarter-note beats."""
        return sum(
            (
                event.duration_beats
                if isinstance(event, CESNRestEvent)
                else event.event.duration_beats
                for event in self.events
            ),
            Fraction(0),
        )

    @property
    def duration_units(self) -> Fraction:
        """Return this block's duration in the active signature's note units."""
        return self.time_signature.duration_units(self.duration_beats)

    @property
    def duration_measures(self) -> Fraction:
        """Return this block's exact duration as a fraction of a measure."""
        return self.duration_units / self.time_signature.measure

    @property
    def source_note_spans(self) -> tuple[Optional[tuple[int, int]], ...]:
        """Return source spans for each event that came from a note list."""
        return self._source_note_spans

    @property
    def source_ipa_spans(self) -> tuple[Optional[tuple[int, int]], ...]:
        """Return source spans for each event's aligned pronunciation."""
        return self._source_ipa_spans


@dataclass(frozen=True)
class CESNSection:
    """A continuous inference section with fixed singer and musical settings."""

    bpm: int
    key: str
    scale: str
    language: str
    singer: Optional[CESNSinger]
    blocks: tuple[CESNBlock, ...]

    @property
    def event_timings(self) -> tuple[CESNEventTiming, ...]:
        """Return exact event offsets and measure positions within this section."""
        timings: list[CESNEventTiming] = []
        start_beats = Fraction(0)
        meter_start_beats = Fraction(0)
        measure_base = 0
        active_signature: Optional[CESNTimeSignature] = None

        for block in self.blocks:
            signature = block.time_signature
            if active_signature != signature:
                if active_signature is not None:
                    elapsed_units = active_signature.duration_units(
                        start_beats - meter_start_beats
                    )
                    measure_base += math.ceil(elapsed_units / active_signature.measure)
                active_signature = signature
                meter_start_beats = start_beats

            for event in block.events:
                duration_beats = (
                    event.duration_beats
                    if isinstance(event, CESNRestEvent)
                    else event.event.duration_beats
                )
                elapsed_units = signature.duration_units(
                    start_beats - meter_start_beats
                )
                measure_index = measure_base + elapsed_units // signature.measure
                timings.append(
                    CESNEventTiming(
                        event=event,
                        start_beats=start_beats,
                        duration_beats=duration_beats,
                        time_signature=signature,
                        measure_index=measure_index,
                        beat_offset=elapsed_units % signature.measure,
                    )
                )
                start_beats += duration_beats
        return tuple(timings)


class _CESNJoinMarker(NamedTuple):
    """An internal marker tying the next note to the previous one."""


_CESNEvent = Union[CESNNoteEvent, CESNRestEvent, _CESNJoinMarker]

NOTE_EVENT_PATTERN = re.compile(
    r"(?:(?P<pitch>[a-g][#b]?-?\d+)|(?P<rest>r))\s*:\s*"
    r"(?P<note_type>32|16|8|4|2|1)\s*(?P<dotted>d?)",
    re.IGNORECASE,
)
_LANGUAGE_PATTERN = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*\Z")
_KEY_PATTERN = re.compile(r"[a-g][#b]?\Z", re.IGNORECASE)
_TUPLET_PATTERN = re.compile(r"(?P<actual>\d+)\s*,\s*(?P<normal>\d+)\Z")
_SCALE_INTERVALS = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "natural-minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "harmonic-minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic-minor": (0, 2, 3, 5, 7, 9, 11),
}
_PITCH_CLASSES = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_DEFAULT_BPM = 120
_DEFAULT_KEY = "c"
_DEFAULT_SCALE = "major"


@dataclass(frozen=True)
class _CESNState:
    bpm: int = _DEFAULT_BPM
    key: str = _DEFAULT_KEY
    scale: str = _DEFAULT_SCALE
    language: Optional[str] = None
    singer: Optional[CESNSinger] = None


def _parse_cesn(
    text: str,
    *,
    supported_languages: Optional[tuple[str, ...]] = None,
    location: list[int],
) -> tuple[CESNSection, ...]:
    """Parse CESN directives, align pronunciation, and return fixed-state sections.

    Each section begins when its singer, language, BPM, key, or scale changes.
    Time-signature changes annotate following blocks without splitting sections.
    Every pitched note requires one dot-separated pronunciation syllable. Raw
    IPA is retained and marked X-SAMPA is converted to IPA. The original lyrics
    remain intact on each block. No spelling-based syllabification is performed.
    Rests remain in each block's event stream but consume no pronunciation.
    A lyric block ending in a period or comma gains an automatic half-note or
    quarter-note rest unless an explicit trailing rest already follows it. The
    slide shorthand creates a slurred note group with one onset and a repeated
    vowel nucleus.

    Args:
        text: Complete CESN notation containing directive and note tags.
        supported_languages: Optional language list from the selected TTS model.

    Returns:
        tuple[CESNSection, ...]: Ordered sections with parsed note blocks.

    Raises:
        CESNValidationError: Notation is malformed or violates a score invariant.
        CESNUnsupportedFeatureError: A feature or language is unavailable.
        CESNAlignmentError: The IPA syllable and pitched note counts differ.
        CESNMatchError: A pitched note has no corresponding IPA syllable.
    """
    if not isinstance(text, str):
        raise CESNValidationError("cesn input must be a string")

    state = _CESNState()
    pending_events: Optional[tuple[_CESNEvent, ...]] = None
    pending_event_spans: tuple[Optional[tuple[int, int]], ...] = ()
    pending_lyrics: list[str] = []
    pending_ipa: Optional[tuple[str, ...]] = None
    pending_ipa_spans: tuple[tuple[int, int], ...] = ()
    pending_slur: Optional[int] = None
    pending_note_span = (0, 1)
    pending_ipa_span: Optional[tuple[int, int]] = None
    pending_slur_span: Optional[tuple[int, int]] = None
    pending_vibrato: Optional[CESNVibrato] = None
    pending_vibrato_span: Optional[tuple[int, int]] = None
    active_tuplet_span: Optional[tuple[int, int]] = None
    pending_state: Optional[_CESNState] = None
    section_state: Optional[_CESNState] = None
    section_blocks: list[CESNBlock] = []
    sections: list[CESNSection] = []
    resolved_singers: dict[str, CESNSinger] = {}
    active_tuplet: Optional[CESNTuplet] = None
    tuplet_remaining = 0
    time_signature = _DEFAULT_TIME_SIGNATURE

    def close_section() -> None:
        nonlocal section_state, section_blocks
        if active_tuplet is not None:
            raise CESNValidationError(
                "CESN tuplet group cannot cross a section boundary"
            )
        if section_state is None or not section_blocks:
            section_state = None
            section_blocks = []
            return
        lang = section_state.language
        if lang is None:
            raise CESNValidationError("CESN language must be specified")
        sections.append(
            CESNSection(
                bpm=section_state.bpm,
                key=section_state.key,
                scale=section_state.scale,
                language=lang,
                singer=section_state.singer,
                blocks=tuple(section_blocks),
            )
        )
        section_state = None
        section_blocks = []

    def apply_tuplet(note_events: tuple[_CESNEvent, ...]) -> tuple[_CESNEvent, ...]:
        nonlocal active_tuplet, tuplet_remaining
        annotated: list[_CESNEvent] = []
        for event in note_events:
            if isinstance(event, _CESNJoinMarker):
                annotated.append(event)
                continue
            if active_tuplet is None:
                annotated.append(event)
                continue
            annotated.append(
                event._replace(
                    tuplet=active_tuplet,
                    tuplet_start=tuplet_remaining == active_tuplet.actual_count,
                )
            )
            tuplet_remaining -= 1
            if tuplet_remaining == 0:
                active_tuplet = None
        return tuple(annotated)

    def append_block(block: CESNBlock, block_state: _CESNState) -> None:
        nonlocal section_state, section_blocks
        if section_state is not None and section_state != block_state:
            close_section()
        if section_state is None:
            section_state = block_state
        section_blocks.append(block)

    def finish_pending(*, following_rest_only: bool = False) -> None:
        nonlocal pending_events, pending_lyrics, pending_ipa
        nonlocal pending_event_spans, pending_ipa_spans
        nonlocal pending_slur
        nonlocal pending_state
        nonlocal pending_note_span, pending_ipa_span
        nonlocal pending_slur_span
        if pending_events is None:
            return
        if pending_state is None:
            raise CESNValidationError("CESN note list has no musical state")

        note_events_with_joins, note_event_spans = _resolve_note_joins(
            pending_events,
            pending_event_spans,
            location,
        )

        lyrics = "".join(pending_lyrics).lstrip()
        note_events = tuple(
            event
            for event in note_events_with_joins
            if isinstance(event, CESNNoteEvent)
        )
        rests = tuple(
            event
            for event in note_events_with_joins
            if isinstance(event, CESNRestEvent)
        )

        if pending_state.language is None:
            raise CESNValidationError("CESN language must be specified before notes")
        if not lyrics and note_events:
            raise CESNMatchError(0, _format_note_event(note_events[0]), 0)
        if lyrics and not note_events:
            raise CESNValidationError("CESN lyrics require pitched note events")
        if note_events and pending_ipa is None:
            raise CESNValidationError(
                "CESN IPA syllables are required for pitched notes"
            )
        if pending_slur is not None:
            if len(note_events) != pending_slur:
                raise CESNValidationError(
                    "CESN slur count must match its pitched note count"
                )
            if any(
                isinstance(event, CESNRestEvent)
                for event in note_events_with_joins[:pending_slur]
            ):
                raise CESNValidationError("CESN slur cannot include a rest")
        if supported_languages is not None and not _model_supports_language(
            pending_state.language, supported_languages
        ):
            raise CESNUnsupportedFeatureError(
                f"language {pending_state.language!r} is not supported by the selected model"
            )

        if not lyrics and not rests:
            raise CESNValidationError("CESN note list cannot be empty")

        ipa_syllables = pending_ipa or ()
        note_group_count = sum(not event.tie_from_previous for event in note_events)
        if note_group_count > len(ipa_syllables):
            unmatched_note_index = 0
            unmatched_note_event = note_events[0]
            note_group_index = 0
            for note_index, event in enumerate(note_events):
                if event.tie_from_previous:
                    continue
                if note_group_index == len(ipa_syllables):
                    unmatched_note_index = note_index
                    unmatched_note_event = event
                    break
                note_group_index += 1
            raise CESNMatchError(
                unmatched_note_index,
                _format_note_event(unmatched_note_event),
                len(ipa_syllables),
            )
        if note_group_count < len(ipa_syllables):
            location[:] = pending_ipa_span or location
            raise CESNAlignmentError(note_group_count, len(ipa_syllables))

        event_items: list[Union[CESNNotePair, CESNRestEvent]] = []
        source_note_spans: list[Optional[tuple[int, int]]] = []
        source_ipa_spans: list[Optional[tuple[int, int]]] = []
        note_group_index = 0
        pitched_note_index = 0
        event_index = 0
        for event in note_events_with_joins:
            if isinstance(event, CESNRestEvent):
                event_items.append(event)
                source_note_spans.append(None)
                source_ipa_spans.append(None)
                event_index += 1
                continue
            if not event.tie_from_previous:
                ipa_index = note_group_index
                note_group_index += 1
            else:
                ipa_index = note_group_index - 1
            pair = CESNNotePair(
                event,
                ipa_syllables[ipa_index],
                slur_from_previous=(
                    pending_slur is not None and 0 < pitched_note_index < pending_slur
                ),
            )
            event_items.append(pair)
            source_note_spans.append(note_event_spans[event_index])
            source_ipa_spans.append(pending_ipa_spans[ipa_index])
            pitched_note_index += 1
            event_index += 1
            if not _note_is_in_scale(
                event.pitch,
                pending_state.key,
                pending_state.scale,
            ):
                warnings.warn(
                    CESNNotationWarning(
                        _format_note_event(event),
                        pending_state.key,
                        pending_state.scale,
                    ),
                    stacklevel=2,
                )

        append_block(
            CESNBlock(
                lyrics=lyrics,
                events=tuple(event_items),
                time_signature=time_signature,
                _source_note_spans=tuple(source_note_spans),
                _source_ipa_spans=tuple(source_ipa_spans),
            ),
            pending_state,
        )
        trailing_text = lyrics.rstrip()
        if (
            trailing_text
            and trailing_text[-1] in {".", ","}
            and not following_rest_only
            and not (event_items and isinstance(event_items[-1], CESNRestEvent))
        ):
            note_type = 2 if trailing_text.endswith(".") else 4
            rest = cast(
                CESNRestEvent,
                apply_tuplet((CESNRestEvent(note_type, False),))[0],
            )
            append_block(
                CESNBlock(
                    lyrics="",
                    events=(rest,),
                    time_signature=time_signature,
                ),
                pending_state,
            )
        pending_events = None
        pending_event_spans = ()
        pending_lyrics = []
        pending_ipa = None
        pending_ipa_spans = ()
        pending_slur = None
        pending_state = None
        pending_note_span = (0, 1)
        pending_ipa_span = None
        pending_slur_span = None

    def finish_pending_at(
        current_start: int,
        current_end: int,
        *,
        following_tag: Optional[str] = None,
    ) -> None:
        if pending_events is not None:
            location[:] = pending_note_span
        following_rest_only = False
        if following_tag is not None:
            with contextlib.suppress(CESNValidationError):
                following_events = _parse_note_events(following_tag)
                following_rest_only = bool(following_events) and all(
                    isinstance(event, CESNRestEvent) for event in following_events
                )
        finish_pending(following_rest_only=following_rest_only)
        location[:] = [current_start, current_end]

    for is_tag, value, start, end in _tokens_with_spans(text):
        location[:] = [start, end]
        if not is_tag:
            if pending_events is not None:
                pending_lyrics.append(value)
            elif value.strip():
                raise CESNValidationError("CESN lyrics must follow a note list")
            continue

        tag = value.strip()
        if tag.startswith("#"):
            continue

        tag_name, separator, tag_value = tag.partition(":")
        directive = tag_name.strip().casefold()
        argument = tag_value.strip()
        pending_has_no_lyrics = (
            pending_events is not None and not "".join(pending_lyrics).strip()
        )
        pending_event_items: tuple[_CESNEvent, ...] = ()
        if pending_events is not None:
            pending_event_items = pending_events
        pending_has_pitched_notes = any(
            isinstance(event, CESNNoteEvent) for event in pending_event_items
        )
        if (
            pending_has_no_lyrics
            and pending_has_pitched_notes
            and directive == "tuplet"
        ):
            raise CESNValidationError("CESN tuplet must precede the events it affects")
        if (
            pending_has_no_lyrics
            and pending_has_pitched_notes
            and directive in {"bpm", "lang", "singer", "slur", "u"}
        ):
            raise CESNValidationError(
                "CESN settings and feature tags must precede the note list"
            )
        is_raw_ipa_syllable_list = (
            pending_has_no_lyrics
            and pending_has_pitched_notes
            and not separator
            and directive not in {"slur", "tuplet", "v"}
        )
        is_xsampa_syllable_list = (
            pending_has_no_lyrics
            and pending_has_pitched_notes
            and separator
            and directive == "x-sampa"
        )
        is_pronunciation_syllable_list = (
            is_raw_ipa_syllable_list or is_xsampa_syllable_list
        )
        is_note_event_tag = False
        if separator and directive not in {
            "bpm",
            "lang",
            "singer",
            "slur",
            "tuplet",
            "slide",
            "v",
            "x-sampa",
        }:
            with contextlib.suppress(CESNValidationError):
                _parse_note_events(tag)
                is_note_event_tag = True
        continues_note_group = (
            is_note_event_tag
            and pending_events is not None
            and not "".join(pending_lyrics).strip()
            and pending_ipa is None
        )
        if (
            not is_pronunciation_syllable_list
            and directive != "v"
            and not continues_note_group
        ):
            finish_pending_at(start, end, following_tag=tag)

        if separator and directive == "bpm":
            changes = _parse_tempo_key_scale(tag)
            updated = _CESNState(
                bpm=changes[0],
                key=changes[1],
                scale=changes[2],
                language=state.language,
                singer=state.singer,
            )
            if updated != state:
                close_section()
                state = updated
                if pending_has_no_lyrics:
                    pending_state = updated
            continue

        if separator and directive == "lang":
            language = _parse_language(argument)
            updated = _CESNState(
                bpm=state.bpm,
                key=state.key,
                scale=state.scale,
                language=language,
                singer=state.singer,
            )
            if updated != state:
                close_section()
                state = updated
                if pending_has_no_lyrics:
                    pending_state = updated
            continue

        if separator and directive == "singer":
            name = _parse_singer_name(argument)
            identity = unicodedata.normalize("NFC", name).casefold()
            singer = resolved_singers.get(identity)
            if singer is None:
                try:
                    singer = resolve_singer(name)
                except InvalidCharacterError as error:
                    raise CESNUnsupportedFeatureError(
                        f"CESN singer {name!r} does not provide a singing voice"
                    ) from error
                resolved_singers[identity] = singer
            updated = _CESNState(
                bpm=state.bpm,
                key=state.key,
                scale=state.scale,
                language=state.language,
                singer=singer,
            )
            if updated != state:
                close_section()
                state = updated
                if pending_has_no_lyrics:
                    pending_state = updated
            continue

        tag_content_start = start + 1 + (len(value) - len(value.lstrip()))
        if is_pronunciation_syllable_list:
            if pending_ipa is not None:
                raise CESNValidationError(
                    "CESN pronunciation syllables may appear only once"
                )
            pronunciation = argument if is_xsampa_syllable_list else tag
            pronunciation_offset = tag_content_start + tag.find(pronunciation)
            pending_ipa = (
                _parse_xsampa(argument) if is_xsampa_syllable_list else _parse_ipa(tag)
            )
            pending_ipa_spans = _ipa_source_spans(
                pronunciation,
                pronunciation_offset,
            )
            pending_ipa_span = (start, end)
            continue

        if directive == "slur":
            if pending_slur is not None:
                raise CESNValidationError(
                    "CESN slur must be used only once per note group"
                )
            if not separator:
                raise CESNValidationError("CESN slur requires a syllable count")
            pending_slur = _parse_slur_count(argument)
            pending_slur_span = (start, end)
            continue

        if directive == "v":
            if not separator:
                raise CESNValidationError(
                    "CESN vibrato requires delay, speed, and cents"
                )
            if pending_vibrato is not None:
                raise CESNValidationError(
                    "CESN vibrato must target a different following note"
                )
            pending_vibrato = _parse_vibrato(argument)
            pending_vibrato_span = (start, end)
            continue

        if directive == "tuplet":
            if not separator:
                raise CESNValidationError("CESN tuplet requires an actual,normal ratio")
            if active_tuplet is not None:
                raise CESNValidationError("CESN tuplets cannot overlap")
            active_tuplet = _parse_tuplet(argument)
            tuplet_remaining = active_tuplet.actual_count
            active_tuplet_span = (start, end)
            continue

        if directive == "u":
            if not separator:
                raise CESNValidationError(
                    "CESN time signature requires unit and measure fields"
                )
            time_signature = _parse_time_signature(tag)
            continue

        if directive == "slide":
            if not separator:
                raise CESNValidationError(
                    "CESN slide requires an X-SAMPA syllable and note events"
                )
            if pending_slur is not None or pending_ipa is not None:
                raise CESNValidationError(
                    "CESN slide cannot be combined with separate slur or pronunciation tags"
                )
            pronunciation, note_separator, note_source = argument.partition(",")
            pronunciation = pronunciation.strip()
            note_source = note_source.strip()
            if not note_separator or not pronunciation or not note_source:
                raise CESNValidationError(
                    "CESN slide requires an X-SAMPA syllable followed by note events"
                )
            try:
                nucleus_offset = vowel_nucleus_start(pronunciation)
            except ValueError as error:
                raise CESNValidationError(
                    f"CESN slide pronunciation is invalid: {error}"
                ) from error

            slide_events = _parse_note_events(note_source)
            argument_start = tag_content_start + tag.find(argument)
            pronunciation_leading = len(argument.split(",", 1)[0]) - len(
                argument.split(",", 1)[0].lstrip()
            )
            pronunciation_start = argument_start + pronunciation_leading
            note_suffix = argument[argument.find(",") + 1 :]
            note_leading = len(note_suffix) - len(note_suffix.lstrip())
            note_source_start = argument_start + argument.find(",") + 1 + note_leading
            pronunciation_span = (
                pronunciation_start,
                pronunciation_start + len(pronunciation),
            )
            vowel_span = (
                pronunciation_start + nucleus_offset,
                pronunciation_start + len(pronunciation),
            )
            slide_events = apply_tuplet(slide_events)
            slide_spans = _note_event_source_spans(
                note_source,
                note_source_start,
            )
            slide_events, slide_spans = _resolve_note_joins(
                slide_events,
                slide_spans,
                location,
            )
            if len(slide_events) < 2 or any(
                isinstance(event, CESNRestEvent) for event in slide_events
            ):
                raise CESNValidationError(
                    "CESN slide requires at least two pitched notes and cannot include rests"
                )
            first_ipa = _parse_xsampa(pronunciation)
            vowel_ipa = _parse_xsampa(pronunciation[nucleus_offset:])
            if len(first_ipa) != 1 or len(vowel_ipa) != 1:
                raise CESNValidationError(
                    "CESN slide requires one X-SAMPA vowel nucleus"
                )
            first_slide_event = slide_events[0]
            if pending_vibrato is not None and isinstance(
                first_slide_event,
                CESNNoteEvent,
            ):
                slide_events = (
                    first_slide_event._replace(vibrato=pending_vibrato),
                    *slide_events[1:],
                )
                pending_vibrato = None
                pending_vibrato_span = None
            pending_events = slide_events
            pending_event_spans = slide_spans
            pending_ipa = (first_ipa[0],) + (vowel_ipa[0],) * (len(slide_events) - 1)
            pending_ipa_spans = (pronunciation_span,) + (vowel_span,) * (
                len(slide_events) - 1
            )
            pending_slur = len(slide_events)
            pending_note_span = (start, end)
            pending_ipa_span = (start, end)
            pending_slur_span = (start, end)
            pending_lyrics = []
            pending_state = state
            continue

        events = _parse_note_events(tag)
        if not events:
            raise CESNValidationError("CESN note list cannot be empty")
        events = apply_tuplet(events)
        event_spans = _note_event_source_spans(tag, tag_content_start)
        if pending_vibrato is not None:
            for vibrato_index, event in enumerate(events):
                if not isinstance(event, CESNNoteEvent):
                    continue
                event_list = list(events)
                event_list[vibrato_index] = event._replace(vibrato=pending_vibrato)
                events = tuple(event_list)
                pending_vibrato = None
                pending_vibrato_span = None
                break
        if pending_events is None:
            pending_events = events
            pending_event_spans = event_spans
            pending_lyrics = []
            pending_state = state
            pending_note_span = (start, end)
        else:
            pending_events = pending_events + events
            pending_event_spans = pending_event_spans + event_spans

    finish_pending_at(location[0], location[1])
    if pending_ipa is not None:
        location[:] = pending_ipa_span or location
        raise CESNValidationError("CESN IPA syllables require notes and lyrics")
    if pending_slur is not None:
        location[:] = pending_slur_span or location
        raise CESNValidationError("CESN slur requires pitched notes and IPA syllables")
    if active_tuplet is not None:
        location[:] = active_tuplet_span or location
        raise CESNValidationError(f"CESN tuplet is missing {tuplet_remaining} event(s)")
    if pending_vibrato is not None:
        location[:] = pending_vibrato_span or location
        raise CESNValidationError("CESN vibrato tag must precede a pitched note")
    close_section()
    if not sections:
        raise CESNValidationError("CESN notation must contain at least one note list")
    return tuple(sections)


def parse_cesn(
    text: str,
    *,
    supported_languages: Optional[tuple[str, ...]] = None,
) -> tuple[CESNSection, ...]:
    """Parse CESN, convert marked X-SAMPA, and locate notation errors.

    Args:
        text: Complete CESN notation containing directive and note tags.
        supported_languages: Optional language list from the selected TTS model.

    Returns:
        tuple[CESNSection, ...]: Ordered sections with parsed note blocks.

    Raises:
        CESNValidationError: If the notation is malformed or violates an invariant.
        CESNUnsupportedFeatureError: If a requested language or feature is unsupported.
        CESNAlignmentError: If IPA syllables outnumber pitched notes.
        CESNMatchError: If a pitched event has no corresponding IPA syllable.
    """
    location = [0, 1]
    try:
        return _parse_cesn(
            text,
            supported_languages=supported_languages,
            location=location,
        )
    except CESNError as error:
        if error.source_start is None:
            error.source_start, error.source_end = location
        raise


def render_cesn(sections: tuple[CESNSection, ...]) -> str:
    """Render parsed sections as one canonical, section-marked CESN string.

    Each block keeps its original lyric text, active time signature, and notes
    with explicitly segmented IPA syllables. Slurs, explicit rests, and
    automatic punctuation rests retain their event order.

    Args:
        sections: Parsed CESN sections in inference order.

    Returns:
        str: Canonical notation with repeated settings at every section boundary.
    """
    rendered: list[str] = []
    time_signature = _DEFAULT_TIME_SIGNATURE
    for section in sections:
        rendered.append(
            f"[bpm:{section.bpm},key:{section.key},scale:{section.scale}]"
            f"[lang:{section.language}]"
        )
        if section.singer is not None:
            rendered.append(f"[singer:{section.singer.name}]")
        for block in section.blocks:
            if block.time_signature != time_signature:
                rendered.append(
                    f"[u:{block.time_signature.unit},m:{block.time_signature.measure}]"
                )
                time_signature = block.time_signature
            items = block.events
            if not items:
                rendered.append(block.lyrics)
                continue
            note_events = tuple(
                item.event if isinstance(item, CESNNotePair) else item for item in items
            )
            if any(event.tuplet_start for event in note_events[1:]):
                raise CESNValidationError(
                    "CESN tuplet must begin at the start of a note list"
                )

            rendered.append(_format_tuplet_start(note_events[0]))
            pairs = tuple(item for item in items if isinstance(item, CESNNotePair))
            slurred_positions = tuple(
                index for index, pair in enumerate(pairs) if pair.slur_from_previous
            )
            if slurred_positions:
                if slurred_positions != tuple(range(1, len(pairs))):
                    raise CESNValidationError(
                        "CESN slur must cover every note in its group"
                    )
                pair_positions = tuple(
                    index
                    for index, item in enumerate(items)
                    if isinstance(item, CESNNotePair)
                )
                if any(
                    isinstance(item, CESNRestEvent)
                    for item in items[pair_positions[0] : pair_positions[-1] + 1]
                ):
                    raise CESNValidationError("CESN slur cannot include a rest")
                rendered.append(f"[slur:{len(pairs)}]")

            event_text = _format_event_list(note_events)
            vibrato_index = next(
                (
                    index
                    for index, event in enumerate(note_events)
                    if isinstance(event, CESNNoteEvent) and event.vibrato is not None
                ),
                None,
            )
            if vibrato_index is None:
                rendered.append(f"[{event_text}]")
            else:
                for index, event in enumerate(note_events):
                    if event.tuplet_start and index:
                        raise CESNValidationError(
                            "CESN tuplet must begin at the start of a note list"
                        )
                    if isinstance(event, CESNNoteEvent) and event.vibrato is not None:
                        rendered.append(_format_vibrato_tag(event.vibrato))
                    event_contents = _format_event_contents(event)
                    if isinstance(event, CESNNoteEvent) and event.tie_from_previous:
                        event_contents = f"j,{event_contents}"
                    rendered.append(f"[{event_contents}]")
            if pairs:
                if any(not pair.ipa for pair in pairs):
                    raise CESNValidationError(
                        "CESN pitched notes require explicit IPA syllables"
                    )
                rendered_ipa = ".".join(
                    pair.ipa for pair in pairs if not pair.event.tie_from_previous
                )
                rendered.append(f"[{rendered_ipa}]")
            rendered.append(block.lyrics)
    return "".join(rendered)


def tokens(text: str) -> tuple[tuple[bool, str], ...]:
    """Split notation into literal text and bracketed tags."""
    parts: list[tuple[bool, str]] = []
    for is_tag, value, _start, _end in _tokens_with_spans(text):
        parts.append((is_tag, value))
    return tuple(parts)


def _tokens_with_spans(text: str) -> tuple[tuple[bool, str, int, int], ...]:
    """Split notation into tokens while retaining their source offsets."""
    parts: list[tuple[bool, str, int, int]] = []
    cursor = 0
    while cursor < len(text):
        opening = text.find("[", cursor)
        if opening < 0:
            closing = text.find("]", cursor)
            if closing >= 0:
                error = CESNValidationError("CESN closing bracket has no opening tag")
                error.source_start = closing
                error.source_end = closing + 1
                raise error
            parts.append((False, text[cursor:], cursor, len(text)))
            break
        if opening > cursor:
            literal = text[cursor:opening]
            closing = literal.find("]")
            if closing >= 0:
                position = cursor + closing
                error = CESNValidationError("CESN closing bracket has no opening tag")
                error.source_start = position
                error.source_end = position + 1
                raise error
            parts.append((False, literal, cursor, opening))
        closing = text.find("]", opening + 1)
        if closing < 0 or "[" in text[opening + 1 : closing]:
            error = CESNValidationError("CESN tag is not closed")
            error.source_start = opening
            error.source_end = len(text) if closing < 0 else closing + 1
            raise error
        parts.append((True, text[opening + 1 : closing], opening, closing + 1))
        cursor = closing + 1
    return tuple(parts)


def _parse_tempo_key_scale(tag: str) -> tuple[int, str, str]:
    """Parse one complete BPM, key, and scale directive."""
    fields: dict[str, str] = {}
    for field_text in tag.split(","):
        name, separator, value = field_text.partition(":")
        field_name = name.strip().casefold()
        if not separator or field_name not in {"bpm", "key", "scale"}:
            raise CESNValidationError(
                "CESN settings require bpm, key, and scale fields"
            )
        if field_name in fields or not value.strip():
            raise CESNValidationError(
                "CESN settings contain a duplicate or empty field"
            )
        fields[field_name] = value.strip()
    if set(fields) != {"bpm", "key", "scale"}:
        raise CESNValidationError("CESN settings require bpm, key, and scale fields")

    try:
        bpm = int(fields["bpm"])
    except ValueError as error:
        raise CESNValidationError("CESN BPM must be a positive integer") from error
    if bpm <= 0:
        raise CESNValidationError("CESN BPM must be a positive integer")

    key = fields["key"].casefold()
    if _KEY_PATTERN.fullmatch(key) is None:
        raise CESNValidationError("CESN key must be a note name: A-G, # or b")

    scale = fields["scale"].casefold().replace("_", "-")
    if scale not in _SCALE_INTERVALS:
        raise CESNUnsupportedFeatureError(f"unsupported CESN scale {scale!r}")
    return bpm, key, scale


def _parse_language(value: str) -> str:
    """Validate and normalize an explicit CESN language identifier."""
    language = value.strip().casefold().replace("_", "-")
    if _LANGUAGE_PATTERN.fullmatch(language) is None:
        raise CESNValidationError("CESN language must be an ISO language code")
    return language


def _parse_tuplet(value: str) -> CESNTuplet:
    """Validate an actual-event count and normal-duration count."""
    match = _TUPLET_PATTERN.fullmatch(value)
    if match is None:
        raise CESNValidationError("CESN tuplet must contain two positive integers")
    actual_count, normal_count = (int(count) for count in match.groups())
    if actual_count < 2 or normal_count < 1:
        raise CESNValidationError(
            "CESN tuplet counts must be positive and actual must exceed one"
        )
    return CESNTuplet(actual_count, normal_count)


def _parse_time_signature(tag: str) -> CESNTimeSignature:
    """Validate a time signature tag containing ``u`` and ``m`` fields."""
    fields: dict[str, str] = {}
    for field_text in tag.strip().strip("[]").split(","):
        name, separator, value = field_text.partition(":")
        name = name.strip().casefold()
        value = value.strip()
        if not separator or name not in {"u", "m"} or name in fields:
            raise CESNValidationError(
                "CESN time signature must contain unique u and m fields"
            )
        fields[name] = value
    if set(fields) != {"u", "m"} or any(
        re.fullmatch(r"[0-9]+", value) is None for value in fields.values()
    ):
        raise CESNValidationError(
            "CESN time signature must contain positive integer unit and measure values"
        )
    unit = int(fields["u"])
    measure = int(fields["m"])
    if unit not in {1, 2, 4, 8, 16, 32}:
        raise CESNValidationError(
            "CESN time signature unit must be 1, 2, 4, 8, 16, or 32"
        )
    if measure < 1:
        raise CESNValidationError("CESN time signature measure must be positive")
    return CESNTimeSignature(unit, measure)


def _event_duration_beats(
    note_type: int,
    dotted: bool,
    tuplet: Optional[CESNTuplet],
) -> Fraction:
    """Calculate an exact event duration using quarter-note beats."""
    duration = Fraction(4, note_type)
    if dotted:
        duration *= Fraction(3, 2)
    if tuplet is not None:
        duration *= Fraction(tuplet.normal_count, tuplet.actual_count)
    return duration


def _model_supports_language(
    language: str,
    supported_languages: tuple[str, ...],
) -> bool:
    """Return whether the model accepts an explicit CESN language tag."""
    language_keys = _language_equivalents(language)
    model_keys: set[str] = set()
    for supported in supported_languages:
        model_keys.update(_language_equivalents(supported.casefold()))
    return bool(language_keys.intersection(model_keys))


def _language_equivalents(language: str) -> set[str]:
    """Return short and three-letter forms for a language tag."""
    normalized = language.strip().casefold().replace("_", "-")
    pieces = normalized.split("-")
    primary = pieces[0]
    equivalents = {normalized, primary}
    try:
        language_info = Lang(primary)
    except (exceptions.DeprecatedLanguageValue, exceptions.InvalidLanguageValue):
        return equivalents
    if language_info.pt1:
        equivalents.add(language_info.pt1.casefold())
    if language_info.pt3:
        equivalents.add(language_info.pt3.casefold())
        if len(pieces) > 1:
            script = next(
                (piece for piece in pieces[1:] if len(piece) == 4 and piece.isalpha()),
                None,
            )
            if script is not None:
                equivalents.add(f"{language_info.pt3.casefold()}-{script}")
    return equivalents


def _parse_singer_name(value: str) -> str:
    """Validate a character name from a singer directive."""
    name = value.strip()
    if not name or "[" in name or "]" in name:
        raise CESNValidationError("CESN singer name is empty or malformed")
    return name


def resolve_singer(name: str) -> CESNSinger:
    """Find a matching CECHAR v5 pack that contains the hidden singing voice."""
    from .cevoice import (
        V5_VERSION,
        SINGING_VOICE_NAME,
        CEVoice,
        active_bundle_path,
        bundled_voices_dir,
        bundle_character_name,
    )

    normalized_name = unicodedata.normalize("NFC", name).casefold()
    active_path = active_bundle_path().resolve()
    candidate_paths = (active_path, *sorted(bundled_voices_dir().glob("*.cevoice")))
    seen_paths: set[Path] = set()
    for path in candidate_paths:
        path = path.resolve()
        if path in seen_paths:
            continue
        seen_paths.add(path)
        try:
            bundle = CEVoice.open(path)
        except (OSError, CEVoiceError):
            continue
        bundle_name = bundle_character_name(bundle) or path.stem
        if unicodedata.normalize("NFC", bundle_name).casefold() != normalized_name:
            continue
        if (
            bundle.metadata.get("version") == V5_VERSION
            and bundle.singing_voice == SINGING_VOICE_NAME
        ):
            return CESNSinger(
                bundle_name,
                path.resolve(),
                bundle.singing_pitch_range or (0, 127),
            )

    raise InvalidCharacterError(name)


def resolve_active_singer() -> CESNSinger:
    """Return the active pack when it provides a CECHAR v5 singing voice."""
    from .cevoice import (
        V5_VERSION,
        SINGING_VOICE_NAME,
        CEVoice,
        active_bundle_path,
        bundle_character_name,
    )

    path = active_bundle_path()
    try:
        bundle = CEVoice.open(path)
    except (OSError, CEVoiceError) as error:
        raise InvalidCharacterError(path.stem) from error
    if (
        bundle.metadata.get("version") != V5_VERSION
        or bundle.singing_voice != SINGING_VOICE_NAME
    ):
        raise InvalidCharacterError(bundle_character_name(bundle) or path.stem)
    return CESNSinger(
        bundle_character_name(bundle) or path.stem,
        path.resolve(),
        bundle.singing_pitch_range or (0, 127),
    )


def _parse_ipa(value: str) -> tuple[str, ...]:
    """Parse dot-separated IPA syllables without a tag prefix or slashes."""
    source = unicodedata.normalize("NFC", value.strip())
    if not source or "/" in source or ":" in source:
        raise CESNValidationError(
            "CESN IPA syllables must be written without labels or slash delimiters"
        )
    syllables = tuple(part.strip() for part in source.split("."))
    if any(not syllable for syllable in syllables):
        raise CESNValidationError("CESN IPA syllables cannot be empty")
    return syllables


def _parse_xsampa(value: str) -> tuple[str, ...]:
    """Convert explicit X-SAMPA syllables to the parser's canonical IPA."""
    if "/" in value:
        raise CESNValidationError(
            "CESN X-SAMPA syllables must be written without slash delimiters"
        )
    try:
        ipa = xsampa_to_ipa(value)
    except ValueError as error:
        raise CESNValidationError(str(error)) from error
    return _parse_ipa(ipa)


def _parse_slur_count(value: str) -> int:
    """Parse the number of notes in a slurred score group."""
    if not value.isdecimal():
        raise CESNValidationError("CESN slur count must be an integer of at least two")
    count = int(value)
    if count < 2:
        raise CESNValidationError("CESN slur count must be an integer of at least two")
    return count


def _parse_vibrato(value: str) -> CESNVibrato:
    """Validate a vibrato's delay note value, frequency, and depth."""
    parts = tuple(part.strip() for part in value.split(","))
    if len(parts) != 3:
        raise CESNValidationError("CESN vibrato requires delay, speed, and cents")
    delay_text, speed_text, cents_text = parts
    if delay_text not in {"0", "1", "2", "4", "8", "16", "32"}:
        raise CESNValidationError("CESN vibrato delay must be a supported note value")
    try:
        speed_hz = float(speed_text)
    except ValueError as error:
        raise CESNValidationError(
            "CESN vibrato speed must be a positive frequency"
        ) from error
    if not math.isfinite(speed_hz) or speed_hz <= 0:
        raise CESNValidationError("CESN vibrato speed must be a positive frequency")
    if not cents_text.isdecimal() or int(cents_text) not in {20, 40, 60, 80}:
        raise CESNValidationError("CESN vibrato depth must be 20, 40, 60, or 80 cents")
    return CESNVibrato(int(delay_text), speed_hz, int(cents_text))


def _parse_note_events(source: str) -> tuple[_CESNEvent, ...]:
    """Validate and parse a comma-separated list of notes and rests."""
    if not source.strip():
        raise CESNValidationError("CESN note list cannot be empty")

    events: list[_CESNEvent] = []
    offset = 0
    for raw_event in source.split(","):
        candidate = raw_event.strip()
        if candidate.casefold() == "j":
            events.append(_CESNJoinMarker())
            offset += len(raw_event) + 1
            continue
        match = NOTE_EVENT_PATTERN.fullmatch(candidate)
        if match is None:
            raise CESNValidationError(f"malformed CESN note event at offset {offset}")
        pitch, rest, note_type, dotted = match.groups()
        if rest is not None:
            events.append(CESNRestEvent(int(note_type), bool(dotted)))
        else:
            events.append(
                CESNNoteEvent(
                    pitch=pitch.casefold(),
                    note_type=int(note_type),
                    dotted=bool(dotted),
                )
            )
        offset += len(raw_event) + 1
    return tuple(events)


def _resolve_note_joins(
    events: tuple[_CESNEvent, ...],
    spans: tuple[Optional[tuple[int, int]], ...],
    location: list[int],
) -> tuple[
    tuple[Union[CESNNoteEvent, CESNRestEvent], ...],
    tuple[Optional[tuple[int, int]], ...],
]:
    """Convert each valid join marker into a same-pitch continuation flag."""
    resolved_events: list[Union[CESNNoteEvent, CESNRestEvent]] = []
    resolved_spans: list[Optional[tuple[int, int]]] = []
    join_span: Optional[tuple[int, int]] = None

    for event, span in zip(events, spans, strict=True):
        if isinstance(event, _CESNJoinMarker):
            if join_span is not None or not resolved_events:
                if span is not None:
                    location[:] = span
                raise CESNValidationError("can't join different pitches together")
            join_span = span
            continue

        if join_span is not None:
            previous = resolved_events[-1]
            if isinstance(previous, CESNRestEvent) or isinstance(event, CESNRestEvent):
                location[:] = join_span
                raise CESNValidationError("can't join notes to rests")
            if (
                not isinstance(previous, CESNNoteEvent)
                or not isinstance(event, CESNNoteEvent)
                or previous.pitch != event.pitch
            ):
                location[:] = join_span or location
                raise CESNValidationError("can't join different pitches together")
            event = event._replace(tie_from_previous=True)
            join_span = None

        resolved_events.append(event)
        resolved_spans.append(span)

    if join_span is not None:
        location[:] = join_span
        raise CESNValidationError("can't join different pitches together")
    return tuple(resolved_events), tuple(resolved_spans)


def _note_event_source_spans(
    source: str,
    source_start: int,
) -> tuple[Optional[tuple[int, int]], ...]:
    """Locate each pitched event's pitch text inside its original note tag."""
    spans: list[Optional[tuple[int, int]]] = []
    offset = 0
    for raw_event in source.split(","):
        candidate = raw_event.strip()
        candidate_start = (
            source_start + offset + len(raw_event) - len(raw_event.lstrip())
        )
        if candidate.casefold() == "j":
            spans.append((candidate_start, candidate_start + len(candidate)))
            offset += len(raw_event) + 1
            continue
        match = NOTE_EVENT_PATTERN.fullmatch(candidate)
        if match is None:
            raise CESNValidationError(f"malformed CESN note event at offset {offset}")
        pitch = match.group("pitch")
        if pitch is None:
            spans.append(None)
        else:
            start = candidate_start + match.start("pitch")
            spans.append((start, start + len(pitch)))
        offset += len(raw_event) + 1
    return tuple(spans)


def _ipa_source_spans(value: str, source_start: int) -> tuple[tuple[int, int], ...]:
    """Locate each dot-separated IPA or X-SAMPA syllable in its source tag."""
    spans: list[tuple[int, int]] = []
    offset = 0
    for syllable in value.split("."):
        stripped = syllable.strip()
        start = source_start + offset + len(syllable) - len(syllable.lstrip())
        spans.append((start, start + len(stripped)))
        offset += len(syllable) + 1
    return tuple(spans)


def _format_note_event(event: CESNNoteEvent) -> str:
    """Return the canonical textual representation of one pitched event."""
    dotted = "d" if event.dotted else ""
    return f"{event.pitch}:{event.note_type}{dotted}"


def _format_vibrato_tag(vibrato: CESNVibrato) -> str:
    """Render one canonical note-local vibrato directive."""
    speed = repr(vibrato.speed_hz).removesuffix(".0")
    return f"[v:{vibrato.delay_note_type},{speed},{vibrato.cents}]"


def _format_rest_event(event: CESNRestEvent) -> str:
    """Return the canonical textual representation of one rest."""
    dotted = "d" if event.dotted else ""
    return f"r:{event.note_type}{dotted}"


def _format_event_contents(event: _CESNEvent) -> str:
    """Return one note-list event without its surrounding brackets."""
    if isinstance(event, _CESNJoinMarker):
        return "j"
    if isinstance(event, CESNRestEvent):
        return _format_rest_event(event)
    return _format_note_event(event)


def _format_event_list(events: tuple[_CESNEvent, ...]) -> str:
    """Render note events with explicit join markers between tied pitches."""
    contents: list[str] = []
    for event in events:
        if isinstance(event, CESNNoteEvent) and event.tie_from_previous:
            contents.append("j")
        contents.append(_format_event_contents(event))
    return ",".join(contents)


def _format_tuplet_start(event: Union[CESNNoteEvent, CESNRestEvent]) -> str:
    """Render a tuplet directive immediately before its first event."""
    if not event.tuplet_start:
        return ""
    if event.tuplet is None:
        raise CESNValidationError("CESN tuplet start has no ratio")
    return f"[tuplet:{event.tuplet.actual_count},{event.tuplet.normal_count}]"


def _note_is_in_scale(pitch: str, key: str, scale: str) -> bool:
    """Return whether one pitch class belongs to the selected scale."""
    note = re.fullmatch(r"([a-g])([#b])?-?\d+", pitch)
    root = re.fullmatch(r"([a-g])([#b])?", key)
    if note is None or root is None:
        return False
    note_value = _pitch_class(note.group(1), note.group(2))
    root_value = _pitch_class(root.group(1), root.group(2))
    return (note_value - root_value) % 12 in _SCALE_INTERVALS[scale]


def _pitch_class(letter: str, accidental: Optional[str]) -> int:
    """Return a pitch-class integer for one note spelling."""
    value = _PITCH_CLASSES[letter]
    if accidental == "#":
        value += 1
    elif accidental == "b":
        value -= 1
    return value % 12


_XSAMPA_SYMBOLS = {
    '"': "ˈ",
    "%": "ˌ",
    "!": "ꜜ",
    "^": "ꜛ",
    "&": "ɶ",
    "1": "ɨ",
    "2": "ø",
    "3": "ɜ",
    "3\\": "ɞ",
    "4": "ɾ",
    "5": "ɫ",
    "6": "ɐ",
    "7": "ɤ",
    "8": "ɵ",
    "9": "œ",
    "@": "ə",
    "@\\": "ɘ",
    "A": "ɑ",
    "B": "β",
    "B\\": "ʙ",
    "C": "ç",
    "D": "ð",
    "E": "ɛ",
    "F": "ɱ",
    "G": "ɣ",
    "G\\": "ɢ",
    "H": "ɥ",
    "I": "ɪ",
    "J": "ɲ",
    "J\\": "ɟ",
    "K": "ɬ",
    "K\\": "ɮ",
    "L": "ʎ",
    "L\\": "ʟ",
    "M": "ɯ",
    "M\\": "ɰ",
    "N": "ŋ",
    "N\\": "ɴ",
    "O": "ɔ",
    "O\\": "ʘ",
    "P": "ʋ",
    "Q": "ɒ",
    "R": "ʁ",
    "R\\": "ʀ",
    "S": "ʃ",
    "T": "θ",
    "U": "ʊ",
    "V": "ʌ",
    "W": "ʍ",
    "X": "χ",
    "X\\": "ħ",
    "Y": "ʏ",
    "Z": "ʒ",
    "?": "ʔ",
    "?\\": "ʕ",
    "||\\": "ǁ",
    "!\\": "ǃ",
    "=\\": "ǂ",
    "|\\": "ǀ",
    "<\\": "ʢ",
    "H\\": "ʜ",
    ">\\": "ʡ",
    "{": "æ",
    "|": "|",
    "||": "‖",
    "}": "ʉ",
    "~": "̃",
    ":": "ː",
    ":\\": "ˑ",
    "::": "ːː",
    ".": ".",
    "-": " ",
    "_": "͡",
    "_+": "̟",
    "_-": "̠",
    '_"': "̈",
    "_0": "̥",
    "_A": "̘",
    "_B": "˩",
    "_F": "˥˩",
    "_G": "ˠ",
    "_H": "˦",
    "_L": "˨",
    "_M": "˧",
    "_O": "̹",
    "_R": "˩˥",
    "_T": "˥",
    "_a": "̺",
    "_c": "̜",
    "_d": "̪",
    "_e": "ˠ",
    "_h": "ʰ",
    "_j": "ʲ",
    "_k": "̰",
    "_l": "ˡ",
    "_m": "̻",
    "_n": "ⁿ",
    "_o": "̞",
    "_q": "̙",
    "_r": "̝",
    "_t": "̤",
    "_v": "̬",
    "_w": "ʷ",
    "_^": "̯",
    "_~": "̃",
    "_}": "̚",
    "_>": "ʼ",
    "_`": "˞",
    "_\\": "ˤ",
    "_X": "̆",
    "_=": "̩",
    "_?\\": "ˤ",
    "_R_F": "˧˦˧",
    "-\\": "‿",
    "<R>": "↗",
    "<F>": "↘",
    "a": "a",
    "b": "b",
    "c": "c",
    "d": "d",
    "e": "e",
    "f": "f",
    "g": "ɡ",
    "h": "h",
    "i": "i",
    "j": "j",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "o": "o",
    "p": "p",
    "q": "q",
    "r": "r",
    "s": "s",
    "t": "t",
    "u": "u",
    "v": "v",
    "w": "w",
    "x": "x",
    "y": "y",
    "z": "z",
    "'": "ʲ",
    "aI": "aɪ",
    "aU": "aʊ",
    "eI": "eɪ",
    "oU": "oʊ",
    "OI": "ɔɪ",
    "@U": "əʊ",
    "tS": "tʃ",
    "dZ": "dʒ",
    "n`": "ɳ",
    "t`": "ʈ",
    "d`": "ɖ",
    "r`": "ɽ",
    "s`": "ʂ",
    "z`": "ʐ",
    "l`": "ɭ",
    "r\\`": "ɻ",
    "r\\": "ɹ",
    "s\\": "ɕ",
    "z\\": "ʑ",
    "j\\": "ʝ",
    "p\\": "ɸ",
    "h\\": "ɦ",
    "v\\": "ʋ",
    "l\\": "ɺ",
    "d_<": "ɗ",
    "b_<": "ɓ",
    "J\\_<": "ʄ",
    "G\\_<": "ʛ",
    "g_<": "ɠ",
}

_XSAMPA_SYMBOLS_BY_LENGTH = tuple(sorted(_XSAMPA_SYMBOLS, key=len, reverse=True))
_XSAMPA_IPA_VOWELS = frozenset(
    [
        "i",
        "y",
        "ɨ",
        "ʉ",
        "ɯ",
        "u",
        "ɪ",
        "ʏ",
        "ʊ",
        "e",
        "ø",
        "ɘ",
        "ɵ",
        "ɤ",
        "o",
        "ə",
        "ɛ",
        "œ",
        "ɜ",
        "ɞ",
        "ʌ",
        "ɔ",
        "æ",
        "ɐ",
        "a",
        "ɶ",
        "ɑ",
        "ɒ",
    ]
)
_XSAMPA_VOWEL_SYMBOLS = frozenset(
    symbol
    for symbol, ipa in _XSAMPA_SYMBOLS.items()
    if ipa and ipa[0] in _XSAMPA_IPA_VOWELS
)
_XSAMPA_NUCLEUS_MODIFIERS = frozenset(
    symbol
    for symbol in _XSAMPA_SYMBOLS
    if symbol.startswith("_") or symbol in {"~", ":", ":\\", "::"}
)


def _symbol_at(value: str, offset: int) -> Optional[str]:
    return next(
        (
            candidate
            for candidate in _XSAMPA_SYMBOLS_BY_LENGTH
            if value.startswith(candidate, offset)
        ),
        None,
    )


def xsampa_to_ipa(value: str) -> str:
    """Convert standard X-SAMPA symbols to Unicode IPA.

    Args:
        value: ASCII X-SAMPA transcription.

    Returns:
        str: IPA transcription with syllable separators preserved.

    Raises:
        ValueError: If the input is not ASCII or contains an unknown symbol.
    """
    if not value.isascii():
        raise ValueError("X-SAMPA transcription must contain ASCII characters only")

    converted: list[str] = []
    offset = 0
    while offset < len(value):
        if value[offset].isspace():
            converted.append(value[offset])
            offset += 1
            continue
        symbol = _symbol_at(value, offset)
        if symbol is None:
            raise ValueError(
                f"unsupported X-SAMPA symbol at character {offset + 1}: "
                f"{value[offset]!r}"
            )
        converted.append(_XSAMPA_SYMBOLS[symbol])
        offset += len(symbol)

    return "".join(converted)


def vowel_nucleus_start(value: str) -> int:
    """Return the X-SAMPA offset of one final vowel nucleus.

    Args:
        value: One X-SAMPA syllable with an optional consonant onset.

    Returns:
        int: Character offset where the vowel nucleus begins.

    Raises:
        ValueError: If the syllable has multiple nuclei, a coda, or invalid text.
    """
    if (
        not value
        or not value.isascii()
        or "." in value
        or any(ch.isspace() for ch in value)
    ):
        raise ValueError("slide pronunciation must be one ASCII X-SAMPA syllable")

    symbols: list[tuple[str, int]] = []
    offset = 0
    while offset < len(value):
        symbol = _symbol_at(value, offset)
        if symbol is None:
            raise ValueError(
                f"unsupported X-SAMPA symbol at character {offset + 1}: "
                f"{value[offset]!r}"
            )
        symbols.append((symbol, offset))
        offset += len(symbol)

    vowel_indices = tuple(
        index
        for index, (symbol, _start) in enumerate(symbols)
        if symbol in _XSAMPA_VOWEL_SYMBOLS
    )
    if len(vowel_indices) != 1:
        raise ValueError("slide pronunciation must contain one vowel nucleus")

    vowel_index = vowel_indices[0]
    if any(
        symbol not in _XSAMPA_NUCLEUS_MODIFIERS
        for symbol, _start in symbols[vowel_index + 1 :]
    ):
        raise ValueError("slide pronunciation must end with its vowel nucleus")
    return symbols[vowel_index][1]


def contains_cesn_note_event(text: str) -> bool:
    """Return whether CESN tags contain at least one valid note or rest event."""
    for is_tag, value in tokens(text):
        if not is_tag or value.strip().startswith("#"):
            continue
        if any(
            NOTE_EVENT_PATTERN.fullmatch(event.strip()) for event in value.split(",")
        ):
            return True
    return False


def format_cesn_error(text: str, error: CESNError) -> str:
    """Format a CESN failure with its source line and one-based location."""
    offset = error.source_start
    if offset is None:
        return str(error)
    offset = min(max(offset, 0), len(text))
    line_start = text.rfind("\n", 0, offset) + 1
    line_end = text.find("\n", offset)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end].removesuffix("\r")
    line_number = text.count("\n", 0, line_start) + 1
    column_number = offset - line_start + 1
    caret_prefix = " " * len(text[line_start:offset].expandtabs())
    span_end = error.source_end if error.source_end is not None else offset + 1
    span_end = min(max(span_end, offset + 1), line_start + len(line))
    marker_width = max(
        1,
        len(text[line_start:span_end].expandtabs()) - len(caret_prefix),
    )
    header = string(
        "cesn.parse_error_location",
        line=line_number,
        column=column_number,
    )
    marker = f"{caret_prefix}^{'~' * (marker_width - 1)}"
    return f"{header}\n\n{line}\n{marker} {error}"


def validate_singing_notation(
    engine: "Celune",
    text: str,
    backend: Optional["CeluneBackend"] = None,
) -> Optional[str]:
    """Return a user-readable error when input is not valid CESN notation."""
    if not contains_cesn_note_event(text):
        return string("cesn.no_notation_found")

    if backend is None:
        backend = engine.backend
    if backend is None or not getattr(backend, "singing", False):
        return string("cesn.singing_backend_unavailable")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CESNNotationWarning)
            parse_cesn(
                text,
                supported_languages=tuple(backend.supported_languages),
            )
    except CESNError as error:
        return format_cesn_error(text, error)
    return None


def _prepare_synthesis_text(
    engine: "Celune",
    text: str,
    backend: Optional["CeluneBackend"] = None,
) -> str:
    """Convert CESN before Celune splits long requests into chunks."""
    if backend is None:
        backend = engine.backend
    if backend is None or not getattr(backend, "singing", False):
        return text
    if "[" in text:
        with warnings.catch_warnings(record=True) as notation_warnings:
            warnings.simplefilter("always", CESNNotationWarning)
            parse_cesn(
                text,
                supported_languages=tuple(backend.supported_languages),
            )
        for notation_warning in notation_warnings:
            engine.log(str(notation_warning.message), "warning")
    return backend.cesn_to_model(text)


def prepare_synthesis_chunks(
    engine: "Celune",
    text: str,
    splitter: Callable[["Celune", str], list[str]],
    backend: Optional["CeluneBackend"] = None,
) -> list[str]:
    """Convert CESN once and preserve complete scores as a single request."""
    if backend is None:
        backend = engine.backend
    prepared_text = _prepare_synthesis_text(engine, text, backend)
    if backend is not None and getattr(backend, "singing", False):
        return [prepared_text]
    return splitter(engine, prepared_text)
