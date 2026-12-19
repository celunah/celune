# SPDX-License-Identifier: Apache-2.0
"""One-shot CLI speech requests supplied through standard input."""

from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from .config import config_log_level, merge_missing_defaults
from .constants import APP_NAME, ExitCodes
from .i18n import string
from .typing.common import Config

if TYPE_CHECKING:
    from .celune import Celune


@dataclass(frozen=True)
class PipedSpeech:
    """Text and optional voice selection parsed from one standard-input payload."""

    text: str
    pack: Optional[str] = None
    voice: Optional[str] = None


def parse_piped_speech(payload: str) -> PipedSpeech:
    """Parse plain text or the supported JSON object from a pipe."""
    content = payload.strip()
    if not content:
        raise ValueError(string("cli.pipe_empty"))

    if not content.startswith("{"):
        return PipedSpeech(text=content)

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(string("cli.pipe_invalid_json")) from error

    if not isinstance(parsed, dict):
        raise TypeError(string("cli.pipe_invalid_payload"))

    unexpected_fields = set(parsed) - {"text", "pack", "voice"}
    if unexpected_fields:
        raise ValueError(string("cli.pipe_unknown_field", field=min(unexpected_fields)))

    text = parsed.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(string("cli.pipe_text_required"))

    options: dict[str, Optional[str]] = {}
    for field in ("pack", "voice"):
        value = parsed.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(string("cli.pipe_invalid_field", field=field))
        options[field] = value.strip() if isinstance(value, str) else None

    return PipedSpeech(text=text, pack=options["pack"], voice=options["voice"])


def _load_config() -> Config:
    """Load the active configuration and synchronize missing defaults."""
    import yaml

    from .paths import config_path, default_config_path, ensure_config_path

    active_path, created_config = ensure_config_path(
        active_path=config_path(create_parent=True),
        default_path=default_config_path(),
    )
    if created_config:
        print(string("cli.config_created", app_name=APP_NAME), file=sys.stderr)

    with open(active_path, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    with open(default_config_path(), encoding="utf-8") as config_file:
        defaults = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        config = {}
    if not isinstance(defaults, dict):
        defaults = {}

    merged, changed = merge_missing_defaults(config, defaults)
    if changed:
        with open(active_path, "w", encoding="utf-8") as config_file:
            yaml.safe_dump(merged, config_file, sort_keys=False)
        print(string("cli.config_updated", app_name=APP_NAME), file=sys.stderr)
    return merged


def _load_engine_class() -> type[Celune]:
    """Import the engine after the CLI has loaded only its lightweight config."""
    from .paths import configure_huggingface_runtime

    configure_huggingface_runtime()
    from .compat import torchao_compatibility

    with torchao_compatibility():
        from .celune import Celune

    return Celune


def run_piped_speech(payload: str) -> int:
    """Initialize only the speech runtime needed to speak one piped request."""
    try:
        request = parse_piped_speech(payload)
    except (TypeError, ValueError) as error:
        print(error, file=sys.stderr)
        return ExitCodes.EXIT_UNKNOWN_ARGS.value

    engine = None
    headless_logging = None
    log_level = config_log_level(None)
    result = ExitCodes.EXIT_SUCCESS.value
    try:
        config = _load_config()
        config["captions"] = False
        config["use_normalizer"] = False
        if request.pack is not None:
            config["voice_bundle"] = request.pack
        if request.voice is not None:
            config["_one_shot_voice"] = request.voice

        log_level = config_log_level(config)
        from .logging import HeadlessLogging

        headless_logging = HeadlessLogging(log_level)
        speech_error = threading.Event()

        def report_speech_error(message: str) -> None:
            """Record runtime speech errors while preserving headless logging."""
            speech_error.set()
            headless_logging.error_callback(message)

        engine_class = _load_engine_class()
        configured_backend = os.getenv("CELUNE_BACKEND") or config.get("backend")
        if isinstance(configured_backend, str):
            configured_backend = configured_backend.strip() or None
        else:
            configured_backend = None

        engine = engine_class(
            config=config,
            input_mode="text_to_speech",
            tts_backend=configured_backend,
            log_callback=headless_logging.log_callback,
            error_callback=report_speech_error,
            log_level=log_level,
            backend_mode="one_shot",
            startup_callback=headless_logging.startup_callback,
        )
        if not engine.load(raise_on_error=True):
            raise RuntimeError(string("cli.pipe_load_failed", app_name=APP_NAME))
        if not engine.say(request.text, save=False):
            raise RuntimeError(string("cli.pipe_speech_rejected", app_name=APP_NAME))

        while True:
            speech_finished = engine.speech_sequencer.wait_until_empty(timeout=0.1)
            if (
                speech_error.is_set()
                or engine.audio_unavailable
                or not engine.loaded
                or engine.exit_requested
                or engine.cur_state == "error"
            ):
                raise RuntimeError(string("cli.pipe_speech_failed", app_name=APP_NAME))
            if speech_finished:
                break

    except ModuleNotFoundError as error:
        if error.name is not None:
            print(
                string("cli.dependency_missing", package_name=error.name),
                file=sys.stderr,
            )
            print(string("cli.dependency_required", app_name=APP_NAME), file=sys.stderr)
        result = ExitCodes.EXIT_MISSING_DEPENDENCIES.value
    except Exception as error:
        print(string("cli.pipe_speech_failed", app_name=APP_NAME), file=sys.stderr)
        if log_level != "info" and str(error):
            print(str(error), file=sys.stderr)
        result = ExitCodes.EXIT_FAILURE.value
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception as error:
                print(
                    string("cli.pipe_close_failed", app_name=APP_NAME), file=sys.stderr
                )
                if log_level != "info" and str(error):
                    print(str(error), file=sys.stderr)
                result = ExitCodes.EXIT_FAILURE.value
        if headless_logging is not None:
            try:
                headless_logging.close()
            except Exception as error:
                print(
                    string("cli.pipe_close_failed", app_name=APP_NAME), file=sys.stderr
                )
                if log_level != "info" and str(error):
                    print(str(error), file=sys.stderr)
                result = ExitCodes.EXIT_FAILURE.value

    return result
