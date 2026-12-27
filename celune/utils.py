# SPDX-License-Identifier: Apache-2.0
"""Celune common utility functions."""

import os
import re
import sys
import math
import time
import queue
import random
import inspect
import datetime
import platform
import traceback
import contextlib
import threading
import importlib.util
import multiprocessing
from pathlib import Path
from collections.abc import Callable, Iterator, Container
from typing import Any, Union, TextIO, Literal, Optional, overload, TYPE_CHECKING

import psutil

from .paths import traceback_path
from .i18n import string as localized_string
from .typing.aliases import LogLevel
from .constants import REFERENCE_NEW_MOON
from .typing.utils import CallerInfo, LanguageResult
from .vcs import get_revision as _get_repository_revision
from .terminal import supports_ansi as terminal_supports_ansi

if TYPE_CHECKING:
    from lingua import Language, LanguageDetector

_LANGUAGE_DETECTOR: Optional["LanguageDetector"] = None
_LANGUAGE_DETECTOR_INITIALIZED = False
_LANGUAGE_DETECTOR_IMPORT_ERROR: Optional[str] = None
_LANGUAGE_DETECTOR_WARNING_EMITTED = False
_LANGUAGE_DETECTOR_LOCK = threading.Lock()


def clear_queue(q: queue.Queue) -> None:
    """Drain all pending items from a queue.

    Args:
        q: The queue to empty.
    """
    with contextlib.suppress(queue.Empty):
        while True:
            q.get_nowait()


def get_revision() -> str:
    """Get the current Git repository revision.

    Returns:
        str: The short commit hash, suffixed with ``*`` when the worktree is dirty, or an empty string when Git metadata
        is unavailable.
    """
    return _get_repository_revision()


def format_number(num: float, precision: int = 0, fallback: str = "N/A") -> str:
    """Format a number without trailing zeroes.

    Args:
        num: The numeric value to format.
        precision: The number of decimal places to preserve before trimming.
        fallback: The fallback value to return if the number is not representable.

    Returns:
        str: The formatted numeric string.

    Raises:
        ValueError: ``precision`` is negative.
    """
    if precision < 0:
        raise ValueError("precision must be >= 0")

    if not math.isfinite(num):
        return fallback

    digits = precision if precision > 0 else 12
    text = f"{num:.{digits}f}".rstrip("0").rstrip(".")
    return text or "0"


def to_rgb(color: str) -> tuple[int, int, int]:
    """Convert a hexadecimal color code to an RGB tuple.

    Args:
        color: A 3-digit or 6-digit hexadecimal color string, optionally prefixed with ``#`` or ``0x``.

    Returns:
        tuple[int, int, int]: The parsed ``(red, green, blue)`` color components.

    Raises:
        ValueError: ``color`` is not a valid 3- or 6-character hex code.
    """
    color = color.strip()

    if color.startswith("#"):
        color = color[1:]
    elif color.lower().startswith("0x"):
        color = color[2:]

    if len(color) == 3:
        color = "".join(ch * 2 for ch in color)
    if len(color) != 6 or any(c.lower() not in "0123456789abcdef" for c in color):
        raise ValueError(f"expected a 3 or 6-character hex code, found {color}")

    return (
        int(color[0:2], 16),
        int(color[2:4], 16),
        int(color[4:6], 16),
    )


def lunar_info(dt: datetime.datetime) -> tuple[float, float, float]:
    """Get lunar state from the given date and time.

    Args:
        dt: The date and time to use.

    Returns:
        tuple[float, float, float]: The lunar phase, illumination level and days until a full moon.
    """
    frac_dt = dt.astimezone(datetime.UTC)
    since_ref = (frac_dt - REFERENCE_NEW_MOON).total_seconds() / 86400
    cycle_days = 29.530588
    phase = (since_ref / cycle_days) % 1.0
    illumination = 0.5 * (1 - math.cos(2 * math.pi * phase))
    days_until_full = ((0.5 - phase) % 1.0) * cycle_days

    return phase, illumination, days_until_full


def lunar_phase(phase: float) -> str:
    """Convert a phase float to a phase name.

    Args:
        phase: The floating point phase.

    Returns:
        str: The corresponding phase name.
    """
    if phase < 0.03 or phase >= 0.97:
        return "new moon"
    if phase < 0.22:
        return "waxing crescent"
    if phase < 0.28:
        return "first quarter"
    if phase < 0.47:
        return "waxing gibbous"
    if phase < 0.53:
        return "full moon"
    if phase < 0.72:
        return "waning gibbous"
    if phase < 0.78:
        return "last quarter"

    return "waning crescent"


def celune_day_status(now: datetime.datetime) -> str:
    """Return a formatted Celune Day status message.

    Args:
        now: The current date and time.

    Returns:
        str: The formatted Celune Day status message.
    """
    celune_day_this_year = datetime.datetime(now.year, 6, 2, tzinfo=datetime.UTC)

    if now.date() == celune_day_this_year.date():
        return localized_string("ui.footer_celune_day_today", year=now.year)

    if now > celune_day_this_year:
        next_celune_day = datetime.datetime(now.year + 1, 6, 2, tzinfo=datetime.UTC)
    else:
        next_celune_day = celune_day_this_year

    days_until = (next_celune_day.date() - now.date()).days
    if days_until == 1:
        return localized_string(
            "ui.footer_celune_day_one",
            days=days_until,
            year=next_celune_day.year,
        )
    return localized_string(
        "ui.footer_celune_day_other",
        days=days_until,
        year=next_celune_day.year,
    )


def range_interpolated(value: float, lo: float, hi: float, power: float = 3.0) -> float:
    """Get interpolated number within a specified range.

    Args:
        value: The number (0-1) to convert to interpolated value.
        lo: The lower bound of the interpolated range.
        hi: The upper bound of the interpolated range.
        power: How strongly to interpolate the number.

    Returns:
        float: The interpolated number.
    """
    clamped = max(0.0, min(1.0, value))
    value = clamped**power
    return lo + value * (hi - lo)


def cuda_architecture(capability: tuple[int, int]) -> str:
    """Convert a CUDA capability tuple to an architecture name.

    Args:
        capability: CUDA capability formatted as tuple.

    Returns:
        str: The architecture name.

    Raises:
        NotImplementedError: The CUDA capability is below Celune's supported minimum.
        ValueError: The CUDA capability is not recognized.
    """

    architectures = {
        (12, 1): ("Blackwell", True),  # N1X, HEAT.
        (12, 0): ("Blackwell", True),
        (11, 0): ("Blackwell", True),
        (10, 7): ("Rubin", True),
        (10, 3): ("Blackwell", True),  # Celine(TM) Blackwell Edition
        (10, 0): ("Blackwell", True),
        (9, 0): ("Hopper", True),
        (8, 9): ("Ada Lovelace", True),
        (8, 7): ("Ampere", True),
        (8, 6): ("Ampere", True),
        (8, 0): ("Ampere", True),
        # only cards above are supported
        # cards below are not supported by Celune
        (7, 5): ("Turing", False),
        (7, 2): ("Xavier", False),
        (7, 0): ("Volta", False),
        (6, 2): ("Pascal", False),
        (6, 1): ("Pascal", False),
        (6, 0): ("Pascal", False),
        (5, 3): ("Maxwell", False),
        (5, 2): ("Maxwell", False),
        (5, 0): ("Maxwell", False),
        (3, 7): ("Kepler", False),
        (3, 5): ("Kepler", False),
        (3, 2): ("Kepler", False),
        (3, 0): ("Kepler", False),
        (2, 1): ("Fermi", False),
        (2, 0): ("Fermi", False),
        (1, 3): ("Tesla", False),
        (1, 2): ("Tesla", False),
        (1, 1): ("Tesla", False),
        (1, 0): ("Tesla", False),
    }

    architecture, supported = architectures.get(capability, (None, False))
    if architecture is None:
        raise ValueError(
            "invalid capability"
        )  # non-CUDA GPU reported a capability not known to Celune
    if supported:
        return architecture

    raise NotImplementedError(
        "capability not supported"
    )  # the GPU supports CUDA, but is too old


def run_async(
    func: Callable[..., Any], *args: Any, daemon: bool = True, **kwargs: Any
) -> multiprocessing.Process:
    """Run a function asynchronously. The function must not return a value or affect Celune directly, because it will
    run detached from Celune.

    Args:
        func: The function to call.
        *args: Positional arguments to pass to the function.
        daemon: Whether to use a daemon process. Defaults to ``True``.
        **kwargs: Keyword arguments to pass to the function.

    Returns:
        multiprocessing.Process: The process object.
    """
    proc = multiprocessing.Process(
        target=func,
        args=args,
        kwargs=kwargs,
        daemon=daemon,
    )
    proc.start()
    return proc


def supports_ansi(stream: Optional[TextIO] = None) -> bool:
    """Does the terminal support ANSI color codes?

    Args:
        stream: The stream to check ANSI capabilities of.

    Returns:
        bool: Whether the current terminal or specified stream supports ANSI color codes.
    """
    return terminal_supports_ansi(stream)


def format_error(e: BaseException, log_level: Union[LogLevel, bool]) -> str:
    """Format exception detail according to the active log level.

    Args:
        e: The exception to format.
        log_level: The active log level, or the legacy developer flag.

    Returns:
        str: An empty string at ``info``, the exception message at ``verbose``,
            or the full traceback at ``debug``.
    """
    if log_level is True or log_level == "debug":
        trace = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        with open(traceback_path(create_parent=True), "w", encoding="utf-8") as f:
            f.write(trace)
        return trace

    if log_level != "verbose":
        return ""

    details = str(e) or "no error description"
    return details


def format_error_message(
    message: str,
    error: BaseException,
    log_level: Union[LogLevel, bool],
) -> str:
    """Append level-appropriate exception detail to a user-facing message.

    Args:
        message: The concise message to display at every log level.
        error: The exception that caused the failure.
        log_level: The active log level, or the legacy developer flag.

    Returns:
        str: ``message`` at ``info``, ``message`` plus the exception message at
            ``verbose``, or ``message`` plus a full traceback at ``debug``.
    """
    details = format_error(error, log_level)
    if not details:
        return message
    separator = "\n" if log_level is True or log_level == "debug" else ": "
    return f"{message}{separator}{details}"


def indent(text: str, spaces: int, direction: Literal["left", "right"] = "left") -> str:
    """Indent a string from left or the right.

    Args:
        text: The text to indent.
        spaces: How many spaces to indent with.
        direction: The direction to indent from, must be horizontal.

    Returns:
        str: The indented string.

    Raises:
        ValueError: Invalid indenting direction.
    """
    if direction == "left":
        return " " * spaces + text
    if direction == "right":
        return text + " " * spaces

    raise ValueError("can't indent from this direction")


def get_caller() -> Optional[CallerInfo]:
    """Get information on the caller importing a package.

    Returns:
        Optional[CallerInfo]: The caller's information, or ``None`` if it cannot be identified.
    """
    for frame in inspect.stack():
        filename = frame.filename
        current = Path(__file__).resolve().parts[-2]

        if "importlib" in filename or filename.startswith("<frozen"):
            continue

        if current in filename:
            continue

        # need to explicitly annotate this else PyCharm does not recognize the type of the return value
        info: CallerInfo = {
            "function": frame.function,
            "filename": frame.filename,
            "line": frame.lineno,
        }

        return info

    return None


def caller_is_repl() -> bool:
    """Is the caller importing Celune the Python REPL?

    Returns:
        bool: If the caller is the Python REPL.
    """
    caller = get_caller()

    if caller is not None:
        return caller["filename"].startswith("<python-input-")

    return False


def detected_ide() -> Optional[str]:
    """Return a known IDE name from common environment markers.

    Returns:
        Optional[str]: The recognized IDE name, or ``None`` when no supported marker is present.
    """
    if os.environ.get("PYCHARM_HOSTED"):
        return "PyCharm"
    if os.environ.get("TERM_PROGRAM", "").casefold() == "vscode":
        return "VS Code"
    return None


def title_case(text: str) -> str:
    """Return a title-cased version of the input string.

    Args:
        text: The text to title-case.

    Returns:
        str: The title-cased string.
    """

    return text[0].upper() + text[1:]


def ipa_to_english(ipa: str) -> tuple[str, int]:
    """Return an English approximation of the input IPA. The output may be inaccurate with non-English IPA inputs.

    Args:
        ipa: The IPA to approximate.

    Returns:
        tuple[str, int]: The English approximation of the input IPA, and the amount of unmatched IPA characters.
    """

    ipa_map = {
        # consonants
        "p": "p",
        "b": "b",
        "t": "t",
        "d": "d",
        "k": "k",
        "g": "g",
        "m": "m",
        "n": "n",
        "ŋ": "ng",
        "tʃ": "ch",
        "dʒ": "j",
        "f": "f",
        "v": "v",
        "θ": "th",
        "ð": "dh",
        "s": "s",
        "z": "z",
        "ʃ": "sh",
        "ʒ": "zh",
        "h": "h",
        "w": "w",
        "j": "y",
        "r": "r",
        "l": "l",
        "ɾ": "d",
        "ɲ": "ny",
        "ç": "hy",
        "ʎ": "ly",
        "ʁ": "r",
        "χ": "h",
        # vowels
        "i": "ee",
        "ɪ": "ih",
        "e": "eh",
        "eɪ": "ay",
        "ɛ": "eh",
        "æ": "a",
        "ʌ": "uh",
        "ə": "uh",  # schwa is ambiguous, not guaranteed to be correct in all cases
        "u": "oo",
        "ʊ": "u",
        "oʊ": "oh",
        "ɔ": "aw",
        "ɑ": "ah",
        "aɪ": "ai",
        "aʊ": "ow",
        "ɔɪ": "oi",
        "y": "ee",
        # uncommon
        "x": "h",
        "ʔ": "-",
        "ɚ": "er",
        "ɝ": "er",
        "ɹ": "r",
        # marks
        "ˈ": "",
        "ˌ": "",
        "ː": "",
        ".": "",
    }

    ipa = ipa.strip("/[]")
    result = []
    i = 0
    unmatched = 0

    keys = sorted(ipa_map, key=len, reverse=True)
    while i < len(ipa):
        for key in keys:
            if ipa.startswith(key, i):
                result.append(ipa_map[key])
                i += len(key)
                break
        else:
            ch = ipa[i]
            if ch == " ":
                result.append("-")
            else:
                result.append(ch)
                unmatched += 1

            i += 1

    return "".join(result), unmatched


def replace_ipa(text: str, strict: bool = True) -> tuple[str, int]:
    """Return an English approximation of the input IPA.

    Args:
        text: The IPA to approximate.
        strict: Whether the input text must be delimited by IPA brackets (slashes or square brackets) to be treated as
            IPA or not.

    Returns:
        tuple[str, int]: The English approximation of the input IPA, and the amount of unmatched IPA characters.
    """
    total_unmatched = 0

    def repl(rmatch: re.Match[str]) -> str:
        nonlocal total_unmatched

        ipa = rmatch.group(1) or rmatch.group(2) or ""

        # PyCharm loves its "TYPO" warnings, but this is an IPA dictionary, not a word!
        ipa_markers = set("ŋʃʒθðɾɲçʎʁχɪɛæʌəʊɔɑɚʔɝɹˈˌː.")

        if strict and not ipa_markers.intersection(ipa):
            return rmatch.group(0)

        converted, unmatched = ipa_to_english(rmatch.group(0))
        total_unmatched += unmatched

        return converted

    result = re.sub(r"/([^/\[\]]+)/|\[([^/\[\]]+)]", repl, text)
    return result, total_unmatched


def custom_assert(condition: bool, exception: Optional[Exception]) -> None:
    """Assert a condition and raise a given exception if not met.

    Args:
        condition: The condition to assert against.
        exception: The exception to raise if the condition was not met.

    Raises:
        exception: An exception object was raised directly.
        AssertionError: An exception class was not specified, while assertion failed.
        TypeError: An object was specified to be raised that was not an instance of Exception.
        Exception: A specified exception class was raised because assertion failed.
    """
    if not condition:
        if isinstance(exception, Exception):
            raise exception
        if isinstance(exception, type) and issubclass(exception, BaseException):
            raise exception()
        if exception is None:
            raise AssertionError
        raise TypeError(
            f"expected an instance of Exception or None, got {type(exception).__name__}"
        )


def typing_delay(char: str) -> float:
    """Return the typing animation delay for one character.

    Args:
        char: The character that should influence the delay.

    Returns:
        float: Delay in seconds before the character appears.
    """
    if char in ".!?":
        rand_delay = random.uniform(0.25, 0.45)
    elif char in ",;:":
        rand_delay = random.uniform(0.12, 0.22)
    elif char == " ":
        rand_delay = random.uniform(0.02, 0.05)
    else:
        rand_delay = 0.06 + random.uniform(0.0, 0.1)

    return 0.08 + rand_delay


def typing_animation(text: str) -> Iterator[str]:
    """Iterate over an input string in a typing-like way.

    Args:
        text: The text to iterate over.

    Yields:
        str: The next character after its typing delay.
    """

    for char in text:
        time.sleep(typing_delay(char))
        yield char


def _load_language_detector() -> None:
    """Load Lingua only when language detection is requested."""
    global _LANGUAGE_DETECTOR
    global _LANGUAGE_DETECTOR_INITIALIZED
    global _LANGUAGE_DETECTOR_IMPORT_ERROR

    if _LANGUAGE_DETECTOR_INITIALIZED:
        return

    with _LANGUAGE_DETECTOR_LOCK:
        if _LANGUAGE_DETECTOR_INITIALIZED:
            return
        try:
            from lingua import LanguageDetectorBuilder  # pylint: disable=E0611

            _LANGUAGE_DETECTOR = (
                LanguageDetectorBuilder.from_all_spoken_languages().build()
            )
        except ModuleNotFoundError as error:
            _LANGUAGE_DETECTOR_IMPORT_ERROR = str(error)
        _LANGUAGE_DETECTOR_INITIALIZED = True


def initialize_language_detector() -> None:
    """Initialize language detection and warn if it is unavailable at core startup."""
    global _LANGUAGE_DETECTOR_WARNING_EMITTED

    _load_language_detector()
    with _LANGUAGE_DETECTOR_LOCK:
        if (
            _LANGUAGE_DETECTOR_WARNING_EMITTED
            or _LANGUAGE_DETECTOR_IMPORT_ERROR is None
        ):
            return
        _LANGUAGE_DETECTOR_WARNING_EMITTED = True
        import_error = _LANGUAGE_DETECTOR_IMPORT_ERROR

    from .i18n import string

    print(
        f"{string('celune.no_language_detector')}: {import_error}",
        file=sys.stderr,
    )


def detect_language(text: str, supported: list[str]) -> LanguageResult:
    """Detect possible languages in input text and report if it is in the supported language list.

    Args:
        text: The text to detect language of.
        supported: A list of supported languages to check against.

    Returns:
        LanguageResult: The language detection result metadata object.
    """

    _load_language_detector()
    if not _LANGUAGE_DETECTOR:
        fallback = _backend_language_code("en", supported)
        return {
            "language": fallback,
            "languages": [fallback],
            "supported": fallback in supported,
            "probabilities": {fallback: 1.0},
        }

    detected_language = _LANGUAGE_DETECTOR.detect_language_of(text)
    if detected_language is None:
        fallback = _backend_language_code("en", supported)
        return {
            "language": fallback,
            "languages": [fallback],
            "supported": fallback in supported,
            "probabilities": {fallback: 1.0},
        }

    probabilities = {
        _language_code(confidence.language): confidence.value
        for confidence in _LANGUAGE_DETECTOR.compute_language_confidence_values(text)
    }
    main_lang = _language_code(detected_language)
    main_lang = _backend_language_code(main_lang, supported)
    return {
        "language": main_lang,
        "languages": list(probabilities.keys()),
        "supported": main_lang in supported,
        "probabilities": probabilities,
    }


def _language_code(language: "Language") -> str:
    """Return the ISO 639-1 code for a Lingua language."""
    return language.iso_code_639_1.name.lower()


def _backend_language_code(language: str, supported: list[str]) -> str:
    """Return the backend's regional code when it represents the detected language."""
    normalized_language = language.lower()
    for supported_language in supported:
        if supported_language.lower() == normalized_language:
            return supported_language

    base_language = normalized_language.split("-", 1)[0]
    for supported_language in supported:
        supported_base = supported_language.lower().split("-", 1)[0]
        if supported_base == base_language:
            return supported_language

    return language


def is_april_fools() -> bool:
    """Is today April Fools?

    Returns:
        bool: Whether today is April Fools.
    """
    now = datetime.datetime.now(datetime.UTC)
    return now.month == 4 and now.day == 1


def is_celune_day() -> bool:
    """Is today Celune Day? (June 2nd).

    Returns:
        bool: Whether today is Celune Day.
    """
    now = datetime.datetime.now(datetime.UTC)
    return now.month == 6 and now.day == 2


def rng_replace(
    text: str, targets: list[str], replacements: list[str], rate: float = 0.5
) -> str:
    """Replace text with given replacements according to a set probability.

    Args:
        text: The input string.
        targets: A list of words/phrases to search for.
        replacements: A list of potential replacement strings.
        rate: The random probability (0.0 to 1.0) at which text will be replaced.

    Returns:
        str: The string with randomized, case-preserved replacements.
    """
    if not targets or not replacements:
        return text

    pattern_str = r"\b(" + "|".join(re.escape(t) for t in targets) + r")\b"
    pattern = re.compile(pattern_str, re.IGNORECASE)

    def repl(rmatch: re.Match) -> str:
        source = rmatch.group(0)

        if random.random() >= rate:
            if isinstance(source, bytes):
                return source.decode("utf-8")
            return source

        target = random.choice(replacements)

        if source.isupper():
            return target.upper()

        if source[:1].isupper():
            return title_case(target)

        return target.lower()

    return pattern.sub(repl, text)


# the below functions are the only functions in Celune that use the 'Any' type
# 'Any' is okay for the type annotation of celune.utils.discard()


@overload
def discard(val: Any) -> None:
    """Overload #1 for the implementation of celune.utils.discard().

    Args:
        val: A discardable value.
    """


@overload
def discard(val: Any, attr: str) -> None:
    """Overload #2 for the implementation of celune.utils.discard().

    Args:
        val: A discardable value.
        attr: A discardable attribute on an object.
    """


def discard(val: Any, attr: Optional[str] = None) -> None:
    """Discard a value or clear an explicitly named attribute.

    Args:
        val: Value to discard, or the attribute owner.
        attr: Optional attribute name to clear on ``val``.
    """
    if attr is not None:
        setattr(val, attr, None)
        return

    _ = val
    del _


def is_port_usable(port: int) -> bool:
    """Check if a port can be bound.

    Args:
        port: The port to check.

    Returns:
        bool: Whether the port can be bound.
    """
    try:
        for conn in psutil.net_connections():
            laddr = conn.laddr

            if not isinstance(laddr, tuple) and laddr.port == port:
                return False

        return True
    except (psutil.Error, OSError):
        return False


def raise_test() -> None:
    """Raise a testing exception. This is used only in development.

    Raises:
        RuntimeError: A testing exception.
    """

    raise RuntimeError("testing exception")


_REASONING_MARKER_RE = re.compile(
    r"<\s*(?P<closing>/)?\s*(?P<tag>think|analysis|reasoning)\s*>",
    re.IGNORECASE,
)


def strip_reasoning_traces(text: str) -> str:
    """Remove tagged reasoning sections, including incomplete and nested traces.

    Args:
        text: Generated text that may contain tagged internal reasoning.

    Returns:
        str: Text with tagged reasoning sections removed.
    """
    cleaned: list[str] = []
    active_tags: list[str] = []
    cursor = 0

    for marker in _REASONING_MARKER_RE.finditer(text):
        tag = marker.group("tag").casefold()
        if marker.group("closing") is None:
            if not active_tags:
                cleaned.append(text[cursor : marker.start()])
            active_tags.append(tag)
            continue

        if active_tags:
            if tag in active_tags:
                matching_tag = len(active_tags) - 1 - active_tags[::-1].index(tag)
                del active_tags[matching_tag:]
                if not active_tags:
                    cursor = marker.end()
        else:
            cursor = marker.end()

    if not active_tags:
        cleaned.append(text[cursor:])
    return "".join(cleaned)


def normalize_special_characters(text: str, *, for_tts: bool = False) -> str:
    """Normalize special characters while optionally preparing text for TTS.

    Args:
        text: The text to normalize.
        for_tts: Whether to apply speech-specific technical formatting.

    Returns:
        str: The normalized text.
    """

    if for_tts:
        text = strip_reasoning_traces(text)

    special_char_mappings = str.maketrans(
        {
            "\u201c": '"',  # left double quote
            "\u201d": '"',  # right double quote
            "\u201e": '"',  # double low quote
            "\u2018": "'",  # left single quote
            "\u2019": "'",  # right single quote
            "\u2013": "\x00",  # en dash
            "\u2014": "\x00",  # em dash
            "\u2026": "...",  # ellipsis
            "*": "",  # emphasis asterisks
        }
    )

    normalized = text.translate(special_char_mappings).replace("\x00", ": ")
    normalized = re.sub(r"\s{2,}", " ", normalized)
    normalized = re.sub(r"\s+:", ":", normalized)
    if not for_tts:
        return normalized

    normalized = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", normalized)
    normalized = re.sub(r"(?m)^[ \t]*>[ \t]?", "", normalized)
    normalized = re.sub(r"(?<!\w)[*_~`]+|[*_~`]+(?!\w)", "", normalized)
    normalized = re.sub(r'[{}\[\]()"]', " ", normalized)
    normalized = re.sub(
        r"(?<![A-Za-z0-9])([A-Za-z]):(?=\\)",
        lambda match: f"{match.group(1)} drive, ",
        normalized,
    )
    normalized = re.sub(r"\S+", _normalize_tts_token, normalized)
    normalized = normalized.replace("\\", ", ")
    normalized = normalized.replace("/", ", ")
    normalized = normalized.replace(":", ", ")
    normalized = normalized.replace("-", ", ")
    normalized = re.sub(r"\s*,\s*", ", ", normalized)
    normalized = re.sub(r"(?:,\s*){2,}", ", ", normalized)
    return re.sub(r"\s{2,}", " ", normalized).strip()


_TTS_SPELLED_COMMANDS = frozenset(
    {
        "cp",
        "df",
        "du",
        "fd",
        "ffmpeg",
        "fzf",
        "gh",
        "ip",
        "jq",
        "ln",
        "ls",
        "mv",
        "nc",
        "npm",
        "npx",
        "ps",
        "rg",
        "rm",
        "scp",
        "sftp",
        "sox",
        "ssh",
        "uv",
        "yt-dlp",
    }
)
_TTS_SPELLED_FILE_EXTENSIONS = frozenset(
    {
        "bat",
        "cfg",
        "cjs",
        "cmd",
        "csv",
        "css",
        "dll",
        "docx",
        "env",
        "exe",
        "flac",
        "gguf",
        "gz",
        "html",
        "ini",
        "ipynb",
        "jar",
        "js",
        "json",
        "jsonl",
        "jsx",
        "lock",
        "log",
        "md",
        "mdx",
        "mjs",
        "mp3",
        "mp4",
        "onnx",
        "pdf",
        "ps1",
        "pt",
        "pth",
        "py",
        "pyc",
        "sh",
        "so",
        "sql",
        "svg",
        "tar",
        "toml",
        "ts",
        "tsx",
        "txt",
        "vtt",
        "wav",
        "wasm",
        "webp",
        "xml",
        "yaml",
        "yml",
        "zip",
    }
)


def _normalize_tts_token(match: re.Match[str]) -> str:
    """Render technical names as letter sequences and expand punctuation."""
    token = match.group(0)
    token_without_trailing = token.rstrip(",.;:!?)]}")
    trailing_punctuation = token[len(token_without_trailing) :]
    normalized_token = token_without_trailing

    if normalized_token.isalpha() and normalized_token.isupper():
        return " ".join(normalized_token) + trailing_punctuation
    if normalized_token.casefold() in _TTS_SPELLED_COMMANDS:
        return (
            " ".join(
                character
                for character in normalized_token.upper()
                if character.isalnum()
            )
            + trailing_punctuation
        )

    filename, separator, extension = normalized_token.rpartition(".")
    if separator and extension.casefold() in _TTS_SPELLED_FILE_EXTENSIONS:
        normalized_token = f"{filename}.{' '.join(extension.upper())}"

    normalized_token = re.sub(r"(?<=\w)-(?=\w)", "", normalized_token)
    is_technical = any(
        mark in normalized_token for mark in ("_", "\\", "/", ":")
    ) or bool(re.search(r"\.[A-Za-z0-9]{1,8}$", token_without_trailing))
    if not is_technical:
        return normalized_token + trailing_punctuation
    normalized_token = normalized_token.replace("_", " underscore ")
    normalized_token = re.sub(r"(?<=\d)\.(?=\d)", " point ", normalized_token)
    normalized_token = normalized_token.replace(".", " dot ")
    return normalized_token + trailing_punctuation


def available(
    name: str,
    obj: Optional[object] = None,
    scope: Optional[Container[str]] = None,
) -> bool:
    """Check whether a name, object attribute, or module is available.

    Args:
        name: The variable or module name to check, or the attribute name when ``obj`` is provided.
        obj: An object whose attribute named ``name`` should be checked. Attribute access follows ``hasattr()``
            semantics and may evaluate descriptors.
        scope: An explicit namespace to search for ``name``. When omitted, the caller's local, global, and builtin
            namespaces are searched before checking for a module import specification.

    Returns:
        bool: Whether the requested name, attribute, or module import specification exists.

    Raises:
        TypeError: Both ``obj`` and ``scope`` are provided.
    """
    if obj is not None and scope is not None:
        raise TypeError("obj cannot be combined with scope")

    if obj is not None:
        return hasattr(obj, name)

    if scope is not None:
        return name in scope

    frame = inspect.currentframe()
    try:
        if frame is None or frame.f_back is None:
            return False

        caller = frame.f_back
        if (
            name in caller.f_locals
            or name in caller.f_globals
            or name in caller.f_builtins
        ):
            return True

        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False
    finally:
        del frame


def current_platform() -> str:
    """Return the platform name and architecture.

    Returns:
        str: The platform name and architecture.
    """
    operating_system = platform.system()
    architecture = platform.machine()

    return f"{operating_system} {architecture}"


def cesn_to_text(cesn: str) -> str:
    """Extract plain text from CESN notation.

    Args:
        cesn: The CESN notation to extract plain text from.

    Returns:
        str: The extracted text.
    """
    cesn = re.sub(r"\[(.*?)]", "", cesn)
    cesn = re.sub(r"\s+", " ", cesn)

    return cesn.strip()
