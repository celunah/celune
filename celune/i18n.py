# SPDX-License-Identifier: Apache-2.0
"""Celune internationalization helpers backed by JSON language files."""

import os
import sys
import json
import ctypes
import contextlib
import locale as _locale  # else it gets shadowed
from pathlib import Path
from typing import Any, Optional
from types import SimpleNamespace

DEFAULT_LOCALE = "en"
_LANG_DIR = Path(__file__).resolve().parent / "lang"

STRINGS: dict[str, dict[str, str]] = {}
_strict_locale_mode = False


def _normalize_locale_name(locale_name: Optional[str]) -> str:
    """Normalize a locale label into a lookup-friendly language code."""
    if not locale_name:
        return DEFAULT_LOCALE

    return locale_name.replace("_", "-").split(".", maxsplit=1)[0].lower()


def _locale_candidates(locale_name: Optional[str]) -> list[str]:
    """Return locale lookup candidates from most to least specific."""
    normalized = _normalize_locale_name(locale_name)
    candidates = [normalized]

    if "-" in normalized:
        candidates.append(normalized.split("-", maxsplit=1)[0])

    if DEFAULT_LOCALE not in candidates:
        candidates.append(DEFAULT_LOCALE)

    return candidates


def _lang_file(locale_name: str) -> Path:
    """Return the JSON file path for one normalized language code."""
    return _LANG_DIR / f"{locale_name}.json"


def _load_locale_strings(locale_name: str) -> dict[str, str]:
    """Load a locale file, returning empty when absent and exiting on invalid JSON."""
    normalized = _normalize_locale_name(locale_name)
    path = _lang_file(normalized)

    try:
        contents = path.read_text(encoding="utf-8")
        payload = json.loads(contents) if contents.strip() else {}
    except (FileNotFoundError, OSError):
        return {}
    except json.JSONDecodeError:
        # hardcoded because localization is not possible if the database is malformed
        print(f"error: malformed localization database {path}")
        # equivalent to EXIT_CODES.EXIT_FAILURE.value from `celune.constants`
        # we cannot use this object here due to Celune's import chain causing a circular import if used
        sys.exit(1)

    if not isinstance(payload, dict):
        return {}

    resolved: dict[str, str] = {}
    for key, value in payload.items():
        if isinstance(key, str) and isinstance(value, str):
            resolved[key] = value
    return resolved


def _ensure_locale_loaded(locale_name: Optional[str]) -> None:
    """Load one locale table into the in-memory cache when needed."""
    normalized = _normalize_locale_name(locale_name)
    if normalized in STRINGS:
        return

    STRINGS[normalized] = _load_locale_strings(normalized)


def _locale_has_strings(locale_name: Optional[str]) -> bool:
    """Return whether one locale candidate resolves to a non-empty string table."""
    normalized = _normalize_locale_name(locale_name)
    _ensure_locale_loaded(normalized)
    return bool(STRINGS.get(normalized))


def _resolve_loaded_locale(locale_name: Optional[str]) -> Optional[str]:
    """Return the best loaded locale candidate for one requested locale label."""
    normalized = _normalize_locale_name(locale_name)
    for candidate in _locale_candidates(normalized):
        if _locale_has_strings(candidate):
            return candidate

    if locale_name:
        return normalized
    return None


def _detect_system_locale_name() -> Optional[str]:
    """Return the raw system locale label without validating available files."""
    lang, _ = _locale.getlocale()
    if lang:
        return lang

    if os.name == "nt":
        with contextlib.suppress(Exception):
            windll = getattr(ctypes, "windll", SimpleNamespace()).kernel32
            lang_code = windll.GetUserDefaultUILanguage()
            resolved = _locale.windows_locale.get(lang_code)
            if resolved:
                return resolved

    return os.environ.get("LANG")


def get_system_locale(strict: bool = False) -> str:
    """Get the current system locale, trying localized candidates before English.

    Args:
        strict: Preserve the detected locale even when no translation file exists.

    Returns:
        str: The best matching locale code, or ``"en"`` when no locale can be found.
    """
    detected_locale = _detect_system_locale_name()
    if strict and detected_locale:
        return _normalize_locale_name(detected_locale)

    resolved_locale = _resolve_loaded_locale(detected_locale)
    if resolved_locale is not None:
        if (
            detected_locale
            and resolved_locale == _normalize_locale_name(detected_locale)
            and not _locale_has_strings(resolved_locale)
        ):
            sys.stderr.write(string("celune.locale_not_found", locale=resolved_locale))
        return resolved_locale

    return DEFAULT_LOCALE


_ensure_locale_loaded(DEFAULT_LOCALE)


def set_locale(locale: str, strict: bool = False) -> None:
    """Set Celune's active locale and missing-translation behavior.

    Args:
        locale: The locale code to store as the current language selection.
        strict: Return raw keys instead of English fallback for missing strings.
    """
    global _current_locale, _strict_locale_mode
    _current_locale = locale
    _strict_locale_mode = strict


def get_locale() -> str:
    """Get Celune's current locale setting.

    Returns:
        str: The currently configured locale code.
    """
    return _current_locale


def string(key: str, locale: Optional[str] = None, **kwargs: Any) -> str:
    """Get an internationalized string for the selected language.

    Args:
        key: The translation key to look up.
        locale: An optional locale override. When omitted, the current locale is used.
        **kwargs: Optional format values interpolated into the resolved string.

    Returns:
        str: The translated string, or the key itself when no translation exists.
    """
    text = None
    requested_locale = locale or _current_locale
    candidates = _locale_candidates(requested_locale)
    normalized_locale = _normalize_locale_name(requested_locale)
    if (
        _strict_locale_mode
        and normalized_locale != DEFAULT_LOCALE
        and not normalized_locale.startswith(f"{DEFAULT_LOCALE}-")
    ):
        candidates = [lang for lang in candidates if lang != DEFAULT_LOCALE]

    for lang in candidates:
        _ensure_locale_loaded(lang)
        text = STRINGS.get(lang, {}).get(key)
        if text is not None:
            break

    if text is None:
        text = key

    if kwargs:
        return text.format(**kwargs)

    return text


_current_locale = get_system_locale() or DEFAULT_LOCALE


def tagged_string(
    key: str,
    tag: str,
    locale: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Return a localized message with an engine-owned diagnostic tag.

    Args:
        key: The translation key to look up.
        tag: The stable diagnostic tag to prepend to the translated message.
        locale: An optional locale override.
        **kwargs: Optional format values interpolated into the translation.

    Returns:
        str: The tagged translated message.
    """
    return f"[{tag}] {string(key, locale=locale, **kwargs)}"
