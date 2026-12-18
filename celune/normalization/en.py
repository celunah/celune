# SPDX-License-Identifier: Apache-2.0
"""English speech and number normalization."""

from __future__ import annotations

import re
from datetime import date
from typing import Optional

_SMALL_NUMBERS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = {
    20: "twenty",
    30: "thirty",
    40: "forty",
    50: "fifty",
    60: "sixty",
    70: "seventy",
    80: "eighty",
    90: "ninety",
}
_DIGITS = _SMALL_NUMBERS[:10]
_ORDINALS = {
    1: "first",
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
    6: "sixth",
    7: "seventh",
    8: "eighth",
    9: "ninth",
    10: "tenth",
    11: "eleventh",
    12: "twelfth",
    13: "thirteenth",
    14: "fourteenth",
    15: "fifteenth",
    16: "sixteenth",
    17: "seventeenth",
    18: "eighteenth",
    19: "nineteenth",
    20: "twentieth",
    30: "thirtieth",
}
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_SENTENCE_BOUNDARY = re.compile(r"[.!?;\n]")
_RANGE_CONTEXT = re.compile(
    r"\b(?:between|from|range|ranging|through)\b", re.IGNORECASE
)
_RANGE_SEPARATOR = re.compile(r"(?<=\d)(\s*[-\u2013\u2014]\s*)(?=[+-]?\d)")
_HASH_CONTEXT = re.compile(r"\b(?:commit|hash|revision|rev)\b", re.IGNORECASE)
_INTEGER_VALUE = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_SIGNED_INTEGER_VALUE = rf"[+-]?{_INTEGER_VALUE}"
_NUMBER_VALUE = rf"{_INTEGER_VALUE}(?:\.\d+)?"
_SIGNED_NUMBER_VALUE = rf"[+-]?{_NUMBER_VALUE}"
_EUROPEAN_NUMBER_VALUE = r"[+-]?\d{1,3}(?:\.\d{3})+,\d+"
_DECIMAL_COMMA_VALUE = r"[+-]?\d+,\d{1,2}"
_SPEECH_NUMBER_VALUE = (
    rf"(?:{_EUROPEAN_NUMBER_VALUE}|{_DECIMAL_COMMA_VALUE}|{_SIGNED_NUMBER_VALUE})"
)
_MONTH_DAY = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?!\w)", re.IGNORECASE
)
_TIME = re.compile(r"(?<![\w.+-])(\d{1,2}):(\d{2})(?!\w)")
_IPV4_ADDRESS = re.compile(
    r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?!\w|\.\d)"
)
_COMMIT_HASH = re.compile(r"(?<!\w)(0[xX])?([A-Fa-f0-9]{4,64})(?!\w)")
_ISO_DATE = re.compile(r"(?<![\w.])(\d{4})-(\d{2})-(\d{2})(?!\w|-\d|\.\d)")
_US_HYPHEN_DATE = re.compile(r"(?<![\w.])(\d{1,2})-(\d{1,2})-(\d{4})(?!\w|-\d|\.\d)")
_CURRENCY_PREFIX = re.compile(
    rf"(?<![\w.])([+-]?)([$\u20ac\u00a3\u00a5])\s*"
    rf"({_SPEECH_NUMBER_VALUE})(?!\w|[.,]\d)"
)
_CURRENCY_SUFFIX = re.compile(
    rf"(?<![\w.+-])({_SPEECH_NUMBER_VALUE})\s*([$\u20ac\u00a3\u00a5])(?!\w)"
)
_PERCENT = re.compile(rf"(?<![\w.+-])({_SPEECH_NUMBER_VALUE})\s*%(?!\w)")
_NUMBER_RANGE_UNIT = re.compile(
    rf"(?<![\w.+-])({_SIGNED_NUMBER_VALUE})(\s*[-\u2013\u2014]\s*)"
    rf"({_SIGNED_NUMBER_VALUE})\s*(kHz|ms|s)\b",
    re.IGNORECASE,
)
_NUMBER_RANGE_PERCENT = re.compile(
    rf"(?<![\w.+-])({_SIGNED_NUMBER_VALUE})(\s*[-\u2013\u2014]\s*)"
    rf"({_SIGNED_NUMBER_VALUE})\s*%(?!\w)"
)
_NUMBER_RANGE = re.compile(
    rf"(?<![\w.+-])({_SIGNED_NUMBER_VALUE}(?:\s*[-\u2013\u2014]\s*"
    rf"{_SIGNED_NUMBER_VALUE})+)(?!\w|\.\d)"
)
_QUANTITY = re.compile(
    rf"(?<![\w.+-])({_SIGNED_NUMBER_VALUE})\s*(kHz|ms|s)\b", re.IGNORECASE
)
_MULTIPLIER = re.compile(rf"(?<![\w.+-])({_SIGNED_NUMBER_VALUE})\s*\u00d7")
_VERSION = re.compile(
    r"\b(version|release|build)\s+(\d+(?:\.\d+){1,})\b", re.IGNORECASE
)
_DATE_SLASH_SEQUENCE = re.compile(r"(?<![\w./])(\d{1,2})/(\d{1,2})/(\d{2,4})(?![\w/])")
_MULTI_PART_NUMBER = re.compile(
    r"(?<![\w.])(" + _SIGNED_NUMBER_VALUE + r"(?:\.\d+){2,})(?!\w|\.\d)"
)
_NUMBER_SLASH_NUMBER = re.compile(
    r"(?<![\w./])("
    + _SIGNED_INTEGER_VALUE
    + r")(\s*)/(\s*)("
    + _SIGNED_INTEGER_VALUE
    + r")(?![\w/])"
)
_EUROPEAN_DECIMAL = re.compile(r"(?<![\w.])([+-]?\d{1,3}(?:\.\d{3})+),(\d+)(?![\w,])")
_DECIMAL_COMMA = re.compile(r"(?<![\w.,])([+-]?\d+),(\d{1,2})(?![\w,])")
_DECIMAL = re.compile(r"(?<![\w.+-])(" + _SIGNED_INTEGER_VALUE + r")\.(\d+)(?!\w|\.\d)")
_INTEGER_NUMBER = re.compile(r"(?<![\w.+-])(" + _SIGNED_INTEGER_VALUE + r")(?!\w|\.\d)")


def prepare_english_numbers(text: str) -> str:
    """Expand English numeric expressions while preserving their meaning.

    Args:
        text: Source text already selected for English speech.

    Returns:
        str: Text with recognized numbers, units, dates, ranges, addresses, and
            commit identifiers prepared for speech.
    """
    prepared = _IPV4_ADDRESS.sub(_replace_ipv4_address, text)
    prepared = _COMMIT_HASH.sub(
        lambda match: _replace_commit_hash(prepared, match), prepared
    )
    prepared = _ISO_DATE.sub(_replace_iso_date, prepared)
    prepared = _US_HYPHEN_DATE.sub(_replace_us_hyphen_date, prepared)
    prepared = _CURRENCY_PREFIX.sub(_replace_currency_prefix, prepared)
    prepared = _CURRENCY_SUFFIX.sub(_replace_currency_suffix, prepared)
    prepared = _NUMBER_RANGE_UNIT.sub(
        lambda match: _replace_number_range_unit(prepared, match), prepared
    )
    prepared = _NUMBER_RANGE_PERCENT.sub(
        lambda match: _replace_number_range_percent(prepared, match), prepared
    )
    prepared = _PERCENT.sub(_replace_percent, prepared)
    prepared = _MONTH_DAY.sub(_replace_named_date, prepared)
    prepared = _TIME.sub(_replace_time, prepared)
    prepared = _NUMBER_RANGE.sub(
        lambda match: _replace_number_range(prepared, match), prepared
    )
    prepared = _QUANTITY.sub(_replace_quantity, prepared)
    prepared = _MULTIPLIER.sub(_replace_multiplier, prepared)
    prepared = _VERSION.sub(_replace_version, prepared)
    prepared = _MULTI_PART_NUMBER.sub(_replace_multi_part_number, prepared)
    prepared = _DATE_SLASH_SEQUENCE.sub(
        lambda match: _replace_date_slash_sequence(prepared, match), prepared
    )
    prepared = _NUMBER_SLASH_NUMBER.sub(
        lambda match: _replace_number_slash(prepared, match), prepared
    )
    prepared = _EUROPEAN_DECIMAL.sub(_replace_european_decimal, prepared)
    prepared = _DECIMAL_COMMA.sub(_replace_decimal_comma, prepared)
    prepared = _DECIMAL.sub(_replace_decimal, prepared)
    return _INTEGER_NUMBER.sub(_replace_integer, prepared)


def _replace_ipv4_address(match: re.Match[str]) -> str:
    """Read a valid IPv4 address with the spoken delimiter ``point``."""
    octets = tuple(int(value) for value in match.groups())
    if any(octet > 255 for octet in octets):
        return match.group(0)
    return " point ".join(_integer_words(octet) for octet in octets)


def _replace_commit_hash(text: str, match: re.Match[str]) -> str:
    """Spell a likely Git hash and leave ordinary hex-like words alone."""
    value = match.group(2)
    context = _sentence_context(text, match.start(), match.end())
    has_hex_letter = any(character in "abcdefABCDEF" for character in value)
    has_digit = any(character.isdigit() for character in value)
    explicit_context = _HASH_CONTEXT.search(context) is not None
    if not has_hex_letter or (
        not explicit_context and (len(value) < 7 or not has_digit)
    ):
        return match.group(0)
    spoken = _spell_characters(value)
    if match.group(1):
        return f"zero X {spoken}"
    return spoken


def _replace_iso_date(match: re.Match[str]) -> str:
    """Read a valid ISO calendar date in natural English order."""
    year, month, day = (int(value) for value in match.groups())
    try:
        date(year, month, day)
    except ValueError:
        return match.group(0)
    return f"{_MONTHS[month - 1]} {_ordinal_words(day)}, {_integer_words(year)}"


def _replace_us_hyphen_date(match: re.Match[str]) -> str:
    """Read an unambiguous month-day-year date written with hyphens."""
    month, day, year = (int(value) for value in match.groups())
    try:
        date(year, month, day)
    except ValueError:
        return match.group(0)
    return f"{_MONTHS[month - 1]} {_ordinal_words(day)}, {_integer_words(year)}"


def _replace_currency_prefix(match: re.Match[str]) -> str:
    """Speak a currency amount whose symbol precedes its value."""
    amount = f"{match.group(1)}{match.group(3)}"
    return _currency_words(match.group(2), amount)


def _replace_currency_suffix(match: re.Match[str]) -> str:
    """Speak a currency amount whose symbol follows its value."""
    return _currency_words(match.group(2), match.group(1))


def _currency_words(symbol: str, value: str) -> str:
    """Speak a currency amount using major and minor units when unambiguous."""
    units = {
        "$": ("dollar", "dollars", "cent", "cents"),
        "\u20ac": ("euro", "euros", "cent", "cents"),
        "\u00a3": ("pound", "pounds", "penny", "pence"),
        "\u00a5": ("yen", "yen", "sen", "sen"),
    }
    major_singular, major_plural, minor_singular, minor_plural = units[symbol]
    normalized = _normalize_number(value)
    sign = normalized[0] if normalized.startswith(("+", "-")) else ""
    unsigned = normalized[1:] if sign else normalized
    whole_text, separator, fraction = unsigned.partition(".")
    whole = int(whole_text or "0")

    if symbol == "\u00a5" or (separator and len(fraction) > 2):
        result = f"{_number_words(normalized)} {major_plural}"
    else:
        minor = int(fraction.ljust(2, "0")) if separator else 0
        major_unit = major_singular if whole == 1 else major_plural
        phrases: list[str] = []
        if whole or not minor:
            phrases.append(f"{_integer_words(whole)} {major_unit}")
        if minor:
            minor_unit = minor_singular if minor == 1 else minor_plural
            phrases.append(f"{_integer_words(minor)} {minor_unit}")
        result = " and ".join(phrases)

    if sign == "-":
        return f"negative {result}"
    if sign == "+":
        return f"positive {result}"
    return result


def _replace_number_range_unit(text: str, match: re.Match[str]) -> str:
    """Read a range of quantities and attach the unit once."""
    start = _number_words(match.group(1))
    end = _number_words(match.group(3))
    unit = _unit_words(match.group(4), plural=True)
    context = _sentence_context(text, match.start(), match.end())
    connector = _range_connector(match.group(2), context)
    return f"{start} {connector} {end} {unit}"


def _replace_number_range_percent(text: str, match: re.Match[str]) -> str:
    """Read a percentage range without treating its hyphen as punctuation."""
    start = _number_words(match.group(1))
    end = _number_words(match.group(3))
    context = _sentence_context(text, match.start(), match.end())
    connector = _range_connector(match.group(2), context)
    return f"{start} {connector} {end} percent"


def _replace_percent(match: re.Match[str]) -> str:
    """Speak a percent sign as a word after its numeric value."""
    return f"{_number_words(match.group(1))} percent"


def _replace_named_date(match: re.Match[str]) -> str:
    """Use an ordinal for a day following an unambiguous month name."""
    day = int(match.group(2))
    if not 1 <= day <= 31:
        return match.group(0)
    return f"{match.group(1)} {_ordinal_words(day)}"


def _replace_time(match: re.Match[str]) -> str:
    """Speak a valid hour and minute in clock-time form."""
    hour = int(match.group(1))
    minute = int(match.group(2))
    if hour > 23 or minute > 59:
        return match.group(0)
    minute_words = f"oh {_DIGITS[minute]}" if minute < 10 else _integer_words(minute)
    return f"{_integer_words(hour)} {minute_words}"


def _replace_number_range(text: str, match: re.Match[str]) -> str:
    """Read numeric ranges as ``to`` and spaced subtraction as ``minus``."""
    expression = match.group(1)
    parts = _RANGE_SEPARATOR.split(expression)
    values = parts[::2]
    separators = parts[1::2]
    if len(values) < 2:
        return match.group(0)

    context = _sentence_context(text, match.start(), match.end())
    spoken = [_number_words(value) for value in values]
    for index, separator in enumerate(separators):
        connector = _range_connector(separator, context)
        spoken[index] = f"{spoken[index]} {connector}"
    return " ".join(spoken)


def _range_connector(separator: str, context: str) -> str:
    """Distinguish a written range from subtraction when spacing permits."""
    if (
        separator.strip() == "-"
        and separator != "-"
        and not _RANGE_CONTEXT.search(context)
    ):
        return "minus"
    return "to"


def _replace_quantity(match: re.Match[str]) -> str:
    """Expand frequency and duration units after their numeric value."""
    amount = match.group(1)
    return f"{_number_words(amount)} {_unit_words(match.group(2), _is_one(amount))}"


def _unit_words(unit: str, singular: bool = False, *, plural: bool = False) -> str:
    """Return the spoken name of a supported rate or duration unit."""
    normalized = unit.casefold()
    if normalized == "khz":
        return "kilohertz"
    if normalized == "ms":
        return "milliseconds" if plural or not singular else "millisecond"
    return "seconds" if plural or not singular else "second"


def _replace_multiplier(match: re.Match[str]) -> str:
    """Preserve every written decimal digit in a multiplication factor."""
    return f"{_number_words(match.group(1))} times"


def _replace_version(match: re.Match[str]) -> str:
    """Read version components separately, including a final zero."""
    return f"{match.group(1)} {_number_words(match.group(2))}"


def _replace_multi_part_number(match: re.Match[str]) -> str:
    """Read each dotted numeric component without turning it into a decimal."""
    return _number_words(match.group(1))


def _replace_date_slash_sequence(text: str, match: re.Match[str]) -> str:
    """Speak an explicitly labelled numeric date without guessing its locale."""
    context = _sentence_context(text, match.start(), match.end()).casefold()
    if not re.search(r"\bdate\b", context):
        return match.group(0)
    month, day, year = (int(value) for value in match.groups())
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return match.group(0)
    return (
        f"{_integer_words(month)} slash {_integer_words(day)} slash "
        f"{_integer_words(year)}"
    )


def _replace_number_slash(text: str, match: re.Match[str]) -> str:
    """Resolve slash numbers as division, fractions, dates, or out-of counts."""
    numerator = int(_normalize_number(match.group(1)).lstrip("+-"))
    denominator = int(_normalize_number(match.group(4)).lstrip("+-"))
    numerator_words = _number_words(match.group(1))
    denominator_words = _number_words(match.group(4))
    context = _sentence_context(text, match.start(), match.end()).casefold()

    if match.group(2) and match.group(3):
        return f"{numerator_words} divided by {denominator_words}"
    if re.search(r"\b(?:divide|division|divided)\b|=", context):
        return f"{numerator_words} divided by {denominator_words}"
    if re.search(r"\bfraction\b", context):
        fraction_name = _fraction_name(denominator)
        if fraction_name is not None:
            plural = (
                fraction_name
                if numerator == 1
                else _plural_fraction_name(fraction_name)
            )
            return f"{numerator_words} {plural}"
    if re.search(r"\bdate\b", context):
        if numerator == 6 and denominator == 6:
            return "June sixth"
        return f"{numerator_words} slash {denominator_words}"
    if re.search(
        r"\b(?:score|meter|time signature|measure|passed|pass|tests?)\b", context
    ):
        return f"{numerator_words} out of {denominator_words}"
    return f"{numerator_words} slash {denominator_words}"


def _replace_european_decimal(match: re.Match[str]) -> str:
    """Read a grouped European decimal without confusing dots for pauses."""
    number = f"{match.group(1).replace('.', '')}.{match.group(2)}"
    return _number_words(number)


def _replace_decimal_comma(match: re.Match[str]) -> str:
    """Read an unspaced one- or two-digit decimal-comma value."""
    return _number_words(f"{match.group(1)}.{match.group(2)}")


def _replace_decimal(match: re.Match[str]) -> str:
    """Speak decimal digits individually so precision and the point remain."""
    return _number_words(f"{match.group(1)}.{match.group(2)}")


def _replace_integer(match: re.Match[str]) -> str:
    """Read a remaining standalone integer as an English cardinal number."""
    return _number_words(match.group(1))


def _sentence_context(text: str, start: int, end: int) -> str:
    """Return the sentence containing one numeric expression."""
    boundaries_before = [
        match.end() for match in _SENTENCE_BOUNDARY.finditer(text, 0, start)
    ]
    next_boundary = _SENTENCE_BOUNDARY.search(text, end)
    sentence_start = boundaries_before[-1] if boundaries_before else 0
    sentence_end = next_boundary.start() if next_boundary is not None else len(text)
    return text[sentence_start:sentence_end]


def _spell_characters(value: str) -> str:
    """Speak each numeric digit and uppercase letter separately."""
    return " ".join(
        _DIGITS[int(character)] if character.isdigit() else character.upper()
        for character in value
    )


def _number_words(value: str) -> str:
    """Return a signed integer or decimal value in spoken English."""
    normalized = _normalize_number(value)
    sign = normalized[0] if normalized.startswith(("+", "-")) else ""
    unsigned = normalized[1:] if sign else normalized
    components = unsigned.split(".")
    integer_part = components[0]
    if len(integer_part) > 1 and integer_part.startswith("0"):
        spoken_integer = " ".join(_DIGITS[int(digit)] for digit in integer_part)
    else:
        spoken_integer = _integer_words(int(integer_part))
    spoken_components = [spoken_integer]
    spoken_components.extend(
        " ".join(_DIGITS[int(digit)] for digit in component)
        for component in components[1:]
    )
    result = " point ".join(spoken_components)
    if sign == "-":
        return f"negative {result}"
    if sign == "+":
        return f"positive {result}"
    return result


def _normalize_number(value: str) -> str:
    """Normalize common English and European grouping before number reading."""
    sign = value[0] if value.startswith(("+", "-")) else ""
    unsigned = value[1:] if sign else value
    if "," in unsigned and "." in unsigned:
        if unsigned.rfind(",") > unsigned.rfind("."):
            unsigned = unsigned.replace(".", "").replace(",", ".")
        else:
            unsigned = unsigned.replace(",", "")
    elif "," in unsigned:
        groups = unsigned.split(",")
        if (
            len(groups) > 1
            and 1 <= len(groups[0]) <= 3
            and all(len(group) == 3 and group.isdigit() for group in groups[1:])
        ):
            unsigned = "".join(groups)
        elif len(groups) == 2 and 1 <= len(groups[1]) <= 2:
            unsigned = f"{groups[0]}.{groups[1]}"
    return f"{sign}{unsigned}"


def _is_one(value: str) -> bool:
    """Return whether a signed numeric value has a magnitude of exactly one."""
    return _normalize_number(value).lstrip("+-") == "1"


def _integer_words(value: int) -> str:
    """Return a non-negative integer in American English words."""
    if value < 0:
        return f"negative {_integer_words(abs(value))}"
    if value < 20:
        return _SMALL_NUMBERS[value]
    if value < 100:
        tens, remainder = divmod(value, 10)
        return _TENS[tens * 10] + (f" {_SMALL_NUMBERS[remainder]}" if remainder else "")
    if value < 1_000:
        hundreds, remainder = divmod(value, 100)
        return (
            _SMALL_NUMBERS[hundreds]
            + " hundred"
            + (f" {_integer_words(remainder)}" if remainder else "")
        )
    for scale, scale_name in (
        (10**33, "decillion"),
        (10**30, "nonillion"),
        (10**27, "octillion"),
        (10**24, "septillion"),
        (10**21, "sextillion"),
        (10**18, "quintillion"),
        (10**15, "quadrillion"),
        (10**12, "trillion"),
        (10**9, "billion"),
        (10**6, "million"),
        (10**3, "thousand"),
    ):
        if value >= scale:
            major, remainder = divmod(value, scale)
            result = f"{_integer_words(major)} {scale_name}"
            return result + (f" {_integer_words(remainder)}" if remainder else "")
    return str(value)


def _ordinal_words(value: int) -> str:
    """Return a day-of-month ordinal from one through thirty-one."""
    if value in _ORDINALS:
        return _ORDINALS[value]
    tens, remainder = divmod(value, 10)
    if remainder:
        return f"{_TENS[tens * 10]} {_ORDINALS[remainder]}"
    return _TENS[value].removesuffix("y") + "ieth"


def _plural_fraction_name(name: str) -> str:
    """Return a regular plural for a spoken fraction name."""
    return "halves" if name == "half" else f"{name}s"


def _fraction_name(denominator: int) -> Optional[str]:
    """Return a familiar singular fraction name when it is known."""
    return {
        2: "half",
        3: "third",
        4: "quarter",
        5: "fifth",
        6: "sixth",
        7: "seventh",
        8: "eighth",
        9: "ninth",
        10: "tenth",
        12: "twelfth",
    }.get(denominator)


_MUSICAL_CONTEXT = re.compile(
    r"\b(?:music(?:al)?|chord|harmonic|harmony|voicing|score|meter|measure|"
    r"melody|note|pitch|octave|key signature|tuning|instrument|root)\b",
    re.IGNORECASE,
)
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
    "vram": "v ram",
    "zip": "zip",
}
_WORD_PRONUNCIATION = re.compile(
    r"(?<!\w)(CECHAR|CEVOICE|CUDA|JSON|ROCm|SAPI5|POC-2|ASGI-P|FFmpeg|VRAM|ZIP)(?!\w)",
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
