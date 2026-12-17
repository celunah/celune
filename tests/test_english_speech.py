# SPDX-License-Identifier: Apache-2.0
"""Contextual regression tests for English TTS text preparation."""

import pytest

from celune.utils import normalize_special_characters
from celune.english.speech import prepare_english_speech_text


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Decimal 6.6.", "Decimal six point six."),
        ("The value is 1.1.", "The value is one point one."),
        (
            "The count is 1,869.",
            "The count is one thousand eight hundred sixty nine.",
        ),
        (
            "Only 1.6 speed with that one.",
            "Only one point six speed with that one.",
        ),
        (
            (
                "This is me speaking with 4 refinement steps, and a reduced temperature "
                "of 0.15."
            ),
            (
                "This is me speaking with 4 refinement steps, and a reduced temperature "
                "of zero point one five."
            ),
        ),
        (
            "Finally. This is a real version 4.1 thing.",
            "Finally. This is a real version four point one thing.",
        ),
        ("The speed is 0.80×.", "The speed is zero point eight zero times."),
        ("The temperature is 0.15.", "The temperature is zero point one five."),
        (
            "The model has 1.7 billion parameters.",
            "The model has one point seven billion parameters.",
        ),
        ("The version is 4.3.0.", "The version is four point three point zero."),
        ("The clock says 6:06.", "The clock says six oh six."),
        ("Use 48 kHz audio.", "Use forty eight kilohertz audio."),
        ("It lasted 4.12 s.", "It lasted four point one two seconds."),
        ("It lasted 824 ms.", "It lasted eight hundred twenty four milliseconds."),
    ],
)
def test_numbers_keep_context_and_precision(source: str, expected: str) -> None:
    """Speak decimal digits, units, versions, and clock fields explicitly."""
    assert prepare_english_speech_text(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("A score uses 6/6.", "A score uses six out of six."),
        ("The fraction is 6/6.", "The fraction is six sixths."),
        ("The fraction is 3/2.", "The fraction is three halves."),
        ("The date is June 6.", "The date is June sixth."),
        ("The date is 6/6.", "The date is June sixth."),
        ("The date is 3/7.", "The date is three slash seven."),
        (
            "The date is 3/7/2026.",
            "The date is three slash seven slash two thousand twenty six.",
        ),
        ("The literal identifier is 6/6.", "The literal identifier is six slash six."),
        ("Write 6 / 6 = 1.", "Write six divided by six = 1."),
        (
            "An unqualified 6/6 stays a slash expression.",
            "An unqualified six slash six stays a slash expression.",
        ),
    ],
)
def test_numeric_slash_uses_local_context(source: str, expected: str) -> None:
    """Distinguish score, fraction, date, identifier, and division readings."""
    assert prepare_english_speech_text(source) == expected


def test_music_notation_and_celestial_chords_need_musical_context() -> None:
    """Read pitches and chord symbols without changing prose occurrences."""
    assert prepare_english_speech_text(
        "In this musical score, use C♯5, C/E, Cc, and Fmaj7c."
    ) == (
        "In this musical score, use C sharp five, C over E, C celestial, "
        "and F major seven celestial."
    )
    assert prepare_english_speech_text("Cc appears at the end of this sentence.") == (
        "Cc appears at the end of this sentence."
    )


def test_loom_display_markers_are_explained_only_in_spoken_text() -> None:
    """Name marker punctuation and keep the ordinary ellipsis as a pause."""
    source = (
        "I updated the local Loom. It shows [N] when there's no harmony, "
        "[U] for an unrecognized chord, and [?] when it's waiting for a choice. "
        "[C?] means C is a possible root, and [Cc] means it recognizes C Celestial."
    )
    spoken = prepare_english_speech_text(source)
    assert spoken == (
        "I updated the local Loom. It shows [N] when there's no harmony, "
        "[U] for an unrecognized chord, and question mark when it's waiting for a "
        "choice. C question mark means C is a possible root, and [C celestial] "
        "means it recognizes C Celestial."
    )
    assert normalize_special_characters(spoken, for_tts=True) == (
        "I updated the local Loom. It shows N when there's no harmony, "
        "U for an unrecognized chord, and question mark when it's waiting for a "
        "choice. C question mark means C is a possible root, and C celestial "
        "means it recognizes C Celestial."
    )
    assert "[?]" in source and "[C?]" in source and "[Cc]" in source
    literal_markers = "The input literal [?] and [C?] are reserved."
    assert prepare_english_speech_text(literal_markers) == literal_markers


def test_technical_dictionary_preserves_initialisms_and_known_word_readings() -> None:
    """Use explicit technical readings while leaving API and TTS as initials."""
    source = "CUDA, JSON, ROCm, SAPI5, POC-2, ASGI-P, GGUF, FFmpeg, API, and TTS."
    prepared = prepare_english_speech_text(source)
    assert prepared == (
        "koo duh, jay sun, rock em, sappy five, P O C two, A S G I P, "
        "GGUF, eff eff em peg, API, and TTS."
    )
    assert normalize_special_characters(prepared, for_tts=True) == (
        "koo duh, jay sun, rock em, sappy five, P O C two, A S G I P, "
        "G G U F, eff eff em peg, A P I, and T T S."
    )


def test_uppercase_identifiers_are_segmented_into_words() -> None:
    """Speak common words inside uppercase constants and technical names."""
    source = (
        "Read the README. Set PYTHONDONTWRITEBYTECODE, PYTHONPATH, SAVEFILE, "
        "XDG_CACHE_HOME, HTTPSTATUS, CEVOICE, and CECHAR."
    )
    prepared = prepare_english_speech_text(source)
    assert prepared == (
        "Read the read me. Set Python don't write byte code, Python path, "
        "save file, XDG cache home, HTTP status, C E voice, and C E char."
    )
    assert normalize_special_characters(prepared, for_tts=True) == (
        "Read the read me. Set Python don't write byte code, Python path, "
        "save file, X D G cache home, H T T P status, C E voice, and C E char."
    )


def test_initialism_plurals_keep_the_letters_and_plural_sound() -> None:
    """Spell pluralized initialisms instead of blending them into words."""
    source = "POCs and APIs, plus POC and POC-2."
    prepared = prepare_english_speech_text(source)
    assert prepared == "P O C's and A P I's, plus POC and P O C two."
    assert normalize_special_characters(prepared, for_tts=True) == (
        "P O C's and A P I's, plus P O C and P O C two."
    )


def test_commit_hashes_are_spelled_character_by_character() -> None:
    """Spell hexadecimal commit identifiers like abbreviations."""
    source = "Commit c33ce073 is ready."
    prepared = prepare_english_speech_text(source)
    expected = "Commit C three three C E zero seven three is ready."
    assert prepared == expected
    assert normalize_special_characters(prepared, for_tts=True) == expected


def test_zip_is_pronounced_as_a_word() -> None:
    """Speak ZIP as a word rather than spelling its uppercase letters."""
    source = "The ZIP archive is ready."
    spoken = prepare_english_speech_text(source)
    assert spoken == "The zip archive is ready."
    assert normalize_special_characters(spoken, for_tts=True) == (
        "The zip archive is ready."
    )


def test_homographs_and_plain_prose_are_not_globally_replaced() -> None:
    """Keep bass, lead, read, and Celune canon text for the model's context."""
    source = (
        "The bass is low, the bass fish is freshwater; lead the melody, "
        "then check the lead pipe. I read every day, and I read yesterday. "
        "Celune's Celestial voice waits..."
    )
    assert prepare_english_speech_text(source) == source
    assert normalize_special_characters(source, for_tts=True) == source
    assert normalize_special_characters("Wait… and listen.", for_tts=True) == (
        "Wait... and listen."
    )
