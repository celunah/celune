# SPDX-License-Identifier: Apache-2.0
"""Deterministic English-only preparation for text sent to speech backends."""

from __future__ import annotations

import re
from typing import Optional

from .numbers import _integer_words, prepare_english_numbers

_MUSICAL_CONTEXT = re.compile(
    r"\b(?:music(?:al)?|chord|harmonic|harmony|voicing|score|meter|measure|"
    r"melody|note|pitch|octave|key signature|tuning|instrument|root)\b",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY = re.compile(r"[.!?;\n]")
_DISPLAY_CONTEXT = re.compile(
    r"\b(?:display|Loom|marker|symbol|shows|means|recognizes)\b",
    re.IGNORECASE,
)
_DISPLAY_SYMBOL = re.compile(r"\[(C\?|\?)\]")
_MUSICAL_NOTE = re.compile(r"(?<!\w)([A-G])([#♯b♭]?)(\d{1,2})(?!\w)")
_MUSICAL_SLASH = re.compile(r"(?<!\w)([A-G][#♯b♭]?)/([A-G][#♯b♭]?)(?!\w)")
_CELESTIAL_CHORD = re.compile(
    r"(?<!\w)([A-G])([#♯b♭]?)("
    r"(?:maj|min|dim|aug|sus(?:2|4)?|add\d+|m|69|13|11|9|7|6)*?)c(?!\w)"
)
_ENGLISH_SPEECH_DICTIONARY = {
    "asgi-p": "A S G I P",
    "cechar": "C E char",
    "cevoice": "C E voice",
    "cuda": "koo duh",
    "ffmpeg": "eff eff em peg",
    "json": "jay sun",
    "poc-2": "P O C two",
    "rocm": "rock em",
    "sapi5": "sappy five",
    "zip": "zip",
}
_WORD_PRONUNCIATION = re.compile(
    r"(?<!\w)(CECHAR|CEVOICE|CUDA|JSON|ROCm|SAPI5|POC-2|ASGI-P|FFmpeg|ZIP)(?!\w)",
    re.IGNORECASE,
)
_UPPERCASE_IDENTIFIER = re.compile(
    r"(?<![A-Za-z0-9])([A-Z]+(?:_[A-Z]+)*)(?![A-Za-z0-9])"
)
_INITIALISM_PLURAL = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,})s(?![A-Za-z0-9])")
_IDENTIFIER_COMPOUND_PRONUNCIATIONS = {"readme": "read me"}
_IDENTIFIER_WORD_PRONUNCIATIONS = {"dont": "don't", "python": "Python"}
_IDENTIFIER_WORDS = frozenset(
    (
        "about",
        "after",
        "again",
        "all",
        "allow",
        "always",
        "also",
        "and",
        "any",
        "app",
        "are",
        "as",
        "at",
        "audio",
        "auto",
        "back",
        "base",
        "be",
        "before",
        "begin",
        "block",
        "build",
        "byte",
        "by",
        "call",
        "cache",
        "can",
        "case",
        "catch",
        "char",
        "check",
        "class",
        "clear",
        "code",
        "color",
        "command",
        "config",
        "content",
        "control",
        "copy",
        "count",
        "create",
        "current",
        "data",
        "date",
        "debug",
        "default",
        "delete",
        "detect",
        "device",
        "devices",
        "disable",
        "display",
        "do",
        "doc",
        "dont",
        "down",
        "drive",
        "each",
        "early",
        "end",
        "env",
        "error",
        "every",
        "file",
        "filter",
        "find",
        "first",
        "flag",
        "force",
        "format",
        "from",
        "full",
        "get",
        "global",
        "good",
        "group",
        "has",
        "have",
        "help",
        "home",
        "hour",
        "id",
        "if",
        "in",
        "index",
        "input",
        "install",
        "into",
        "is",
        "it",
        "key",
        "kind",
        "language",
        "last",
        "left",
        "length",
        "level",
        "lib",
        "like",
        "line",
        "list",
        "load",
        "local",
        "lock",
        "log",
        "long",
        "make",
        "map",
        "max",
        "me",
        "memory",
        "message",
        "min",
        "missing",
        "mode",
        "model",
        "more",
        "move",
        "name",
        "new",
        "no",
        "not",
        "now",
        "number",
        "of",
        "off",
        "old",
        "on",
        "once",
        "one",
        "only",
        "open",
        "or",
        "order",
        "other",
        "out",
        "output",
        "over",
        "pack",
        "path",
        "people",
        "place",
        "play",
        "point",
        "port",
        "process",
        "project",
        "prompt",
        "python",
        "read",
        "real",
        "ref",
        "release",
        "remove",
        "request",
        "reset",
        "resource",
        "result",
        "right",
        "root",
        "run",
        "safe",
        "save",
        "scale",
        "scan",
        "script",
        "search",
        "section",
        "send",
        "set",
        "show",
        "size",
        "some",
        "status",
        "source",
        "space",
        "start",
        "state",
        "step",
        "stop",
        "store",
        "string",
        "support",
        "system",
        "table",
        "temp",
        "temporary",
        "test",
        "text",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "thing",
        "this",
        "time",
        "to",
        "token",
        "tool",
        "top",
        "trace",
        "tree",
        "true",
        "turn",
        "type",
        "up",
        "url",
        "use",
        "user",
        "value",
        "version",
        "visible",
        "voice",
        "wait",
        "when",
        "where",
        "while",
        "with",
        "word",
        "work",
        "write",
        "yes",
        "you",
        "your",
        "zero",
    )
)
_IDENTIFIER_INITIALISMS = frozenset(
    {
        "api",
        "asgi",
        "asr",
        "cechar",
        "cedts",
        "cevoice",
        "cli",
        "cpu",
        "dsp",
        "gpu",
        "gguf",
        "http",
        "https",
        "ipa",
        "kv",
        "llm",
        "mcp",
        "onnx",
        "poc",
        "rms",
        "tts",
        "tui",
        "ui",
        "url",
        "uuid",
        "vad",
        "vc",
        "vram",
        "xdg",
        "yaml",
    }
)


def prepare_english_speech_text(text: str) -> str:
    """Prepare spoken English while leaving display and caption text untouched.

    Args:
        text: Source text for an English TTS request.

    Returns:
        str: English speech text with context-specific numeric, musical, and
            technical readings made explicit.
    """
    prepared = _DISPLAY_SYMBOL.sub(
        lambda match: _replace_display_symbol(text, match), text
    )
    prepared = _replace_musical_symbols(prepared)
    prepared = _WORD_PRONUNCIATION.sub(_replace_word_pronunciation, prepared)
    prepared = prepare_english_numbers(prepared)
    prepared = _UPPERCASE_IDENTIFIER.sub(_replace_uppercase_identifier, prepared)
    prepared = _INITIALISM_PLURAL.sub(_replace_initialism_plural, prepared)
    return _WORD_PRONUNCIATION.sub(_replace_word_pronunciation, prepared)


def _replace_musical_symbols(text: str) -> str:
    """Explain note, chord, and celestial-chord notation in musical context."""
    prepared = text
    prepared = _MUSICAL_SLASH.sub(
        lambda match: _replace_musical_slash(prepared, match), prepared
    )
    prepared = _MUSICAL_NOTE.sub(
        lambda match: _replace_musical_note(prepared, match), prepared
    )
    return _CELESTIAL_CHORD.sub(
        lambda match: _replace_celestial_chord(prepared, match), prepared
    )


def _replace_musical_slash(text: str, match: re.Match[str]) -> str:
    """Say a slash chord as a chord over its bass note."""
    if not _has_musical_context(text, match.start(), match.end()):
        return match.group(0)

    upper_note = _say_note_name(match.group(1))
    bass_note = _say_note_name(match.group(2))
    return f"{upper_note} over {bass_note}"


def _replace_musical_note(text: str, match: re.Match[str]) -> str:
    """Say a pitch name and octave instead of its notation characters."""
    if not _has_musical_context(text, match.start(), match.end()):
        return match.group(0)

    return " ".join(
        part
        for part in (
            match.group(1),
            _accidental_name(match.group(2)),
            _integer_words(int(match.group(3))),
        )
        if part
    )


def _replace_celestial_chord(text: str, match: re.Match[str]) -> str:
    """Expand a lower-case celestial suffix only on a musical chord name."""
    if not _has_musical_context(text, match.start(), match.end()):
        return match.group(0)

    root, accidental, quality = match.groups()
    parts = [root, _accidental_name(accidental)]
    parts.extend(_chord_quality_words(quality))
    parts.append("celestial")
    return " ".join(part for part in parts if part)


def _has_musical_context(text: str, start: int, end: int) -> bool:
    """Return whether notation is inside a sentence about music."""
    boundaries_before = [
        match.end() for match in _SENTENCE_BOUNDARY.finditer(text, 0, start)
    ]
    next_boundary = _SENTENCE_BOUNDARY.search(text, end)
    sentence_start = boundaries_before[-1] if boundaries_before else 0
    sentence_end = next_boundary.start() if next_boundary is not None else len(text)
    return bool(_MUSICAL_CONTEXT.search(text[sentence_start:sentence_end]))


def _say_note_name(note: str) -> str:
    """Return a note name with an accidental spelled as a word."""
    return " ".join(part for part in (note[0], _accidental_name(note[1:])) if part)


def _accidental_name(accidental: str) -> str:
    """Return a music accidental as spoken English."""
    if accidental in {"#", "♯"}:
        return "sharp"
    if accidental in {"b", "♭"}:
        return "flat"
    return ""


def _chord_quality_words(quality: str) -> list[str]:
    """Return common chord-quality abbreviations as spoken words."""
    words: list[str] = []
    quality_tokens = re.findall(
        r"maj|min|dim|aug|sus(?:2|4)?|add\d+|69|13|11|9|7|6|m", quality
    )
    for token in quality_tokens:
        if token == "maj":
            words.append("major")
        elif token in {"min", "m"}:
            words.append("minor")
        elif token == "dim":
            words.append("diminished")
        elif token == "aug":
            words.append("augmented")
        elif token.startswith("sus"):
            words.extend(("suspended", _integer_words(int(token[3:] or "4"))))
        elif token.startswith("add"):
            words.extend(("add", _integer_words(int(token[3:]))))
        elif token == "69":
            words.extend(("six", "nine"))
        else:
            words.append(_integer_words(int(token)))
    return words


def _replace_display_symbol(text: str, match: re.Match[str]) -> str:
    """Speak punctuation markers explicitly only in display explanations."""
    context = _sentence_context(text, match.start(), match.end())
    if not _DISPLAY_CONTEXT.search(context):
        return match.group(0)
    if match.group(1) == "?":
        return "question mark"
    return "C question mark"


def _replace_word_pronunciation(match: re.Match[str]) -> str:
    """Return only explicitly approved technical-word readings."""
    return _ENGLISH_SPEECH_DICTIONARY[match.group(0).casefold()]


def _replace_uppercase_identifier(match: re.Match[str]) -> str:
    """Speak recognized words inside uppercase identifiers as separate words."""
    identifier = match.group(1)
    components = identifier.split("_")
    if len(components) == 1 and len(identifier) < 4:
        return identifier

    changed = len(components) > 1
    spoken_components: list[str] = []
    for component in components:
        component_folded = component.casefold()
        if component_folded in _ENGLISH_SPEECH_DICTIONARY:
            spoken_components.append(component)
            continue
        words = _identifier_component_words(component_folded)
        if words is None:
            spoken_components.append(component)
            continue
        for word in words:
            if word in _IDENTIFIER_COMPOUND_PRONUNCIATIONS:
                spoken_word = _IDENTIFIER_COMPOUND_PRONUNCIATIONS[word]
            elif word in _IDENTIFIER_WORD_PRONUNCIATIONS:
                spoken_word = _IDENTIFIER_WORD_PRONUNCIATIONS[word]
            elif word in _IDENTIFIER_INITIALISMS and word not in _IDENTIFIER_WORDS:
                spoken_word = word.upper()
            else:
                spoken_word = word
            spoken_components.append(spoken_word)
        changed = changed or " ".join(spoken_components) != identifier

    return " ".join(spoken_components) if changed else identifier


def _identifier_component_words(component: str) -> Optional[tuple[str, ...]]:
    """Return the best complete word or initialism segmentation for a token."""
    if component in _IDENTIFIER_COMPOUND_PRONUNCIATIONS:
        return tuple(_IDENTIFIER_COMPOUND_PRONUNCIATIONS[component].split())
    if component in _IDENTIFIER_WORDS or component in _IDENTIFIER_INITIALISMS:
        return (component,)
    if len(component) > 96:
        return None

    best: list[Optional[tuple[str, ...]]] = [None] * (len(component) + 1)
    best[0] = ()
    for start in range(len(component)):
        prefix = best[start]
        if prefix is None:
            continue
        for end in range(start + 2, len(component) + 1):
            word = component[start:end]
            if word not in _IDENTIFIER_WORDS and word not in _IDENTIFIER_INITIALISMS:
                continue
            candidate = prefix + (word,)
            previous = best[end]
            if previous is None or (
                len(candidate),
                tuple(-len(part) for part in candidate),
            ) < (len(previous), tuple(-len(part) for part in previous)):
                best[end] = candidate

    result = best[-1]
    return result if result is not None and len(result) > 1 else None


def _replace_initialism_plural(match: re.Match[str]) -> str:
    """Spell a recognized acronym and retain its spoken plural suffix."""
    initialism = match.group(1)
    if initialism.casefold() not in _IDENTIFIER_INITIALISMS:
        return match.group(0)
    return f"{' '.join(initialism)}'s"


def _sentence_context(text: str, start: int, end: int) -> str:
    """Return the sentence containing one numeric expression."""
    boundaries_before = [
        match.end() for match in _SENTENCE_BOUNDARY.finditer(text, 0, start)
    ]
    next_boundary = _SENTENCE_BOUNDARY.search(text, end)
    sentence_start = boundaries_before[-1] if boundaries_before else 0
    sentence_end = next_boundary.start() if next_boundary is not None else len(text)
    return text[sentence_start:sentence_end]
