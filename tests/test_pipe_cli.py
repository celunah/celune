# SPDX-License-Identifier: Apache-2.0
"""Tests for one-shot speech requests supplied through standard input."""

import io
from typing import Optional, Union
from unittest import mock
from collections.abc import Callable

import pytest

import main as app_main
from celune.cli import PipedSpeech, parse_piped_speech, run_piped_speech
from celune.constants import ExitCodes

entrypoint = app_main.load_entrypoint_module()


def test_parse_plain_text_piped_speech() -> None:
    """Trim pipe terminators while preserving the text itself."""
    assert parse_piped_speech("  Text goes here.\n") == PipedSpeech("Text goes here.")


def test_parse_json_piped_speech_with_optional_voice_selection() -> None:
    """Accept the supported text, pack, and voice fields."""
    assert parse_piped_speech(
        '{"pack":"poc2","voice":"balanced","text":"Text goes here."}'
    ) == PipedSpeech("Text goes here.", pack="poc2", voice="balanced")


def test_parse_json_piped_speech_without_optional_fields() -> None:
    """Leave pack and voice unset when a JSON request omits them."""
    assert parse_piped_speech('{"text":"Text goes here."}') == PipedSpeech(
        "Text goes here."
    )


@pytest.mark.parametrize(
    "payload",
    (
        "",
        "   ",
        "{broken",
        "{}",
        '{"text":"  "}',
        '{"text":"Hello","voice":4}',
        '{"text":"Hello","unexpected":true}',
    ),
)
def test_parse_rejects_invalid_piped_speech(payload: str) -> None:
    """Reject empty, malformed, and unsupported pipe payloads."""
    with pytest.raises((TypeError, ValueError)):
        parse_piped_speech(payload)


def test_unqualified_cli_reads_piped_input_and_exits_after_one_request() -> None:
    """Dispatch a non-terminal stdin payload without starting interactive mode."""
    piped_input = io.StringIO("Text goes here.\n")
    with (
        mock.patch.object(entrypoint.sys, "stdin", piped_input),
        mock.patch.object(entrypoint, "start") as start,
        mock.patch("celune.cli.run_piped_speech", return_value=0) as run_piped,
        pytest.raises(SystemExit) as exit_info,
    ):
        entrypoint.main(["celune"])

    assert exit_info.value.code == ExitCodes.EXIT_SUCCESS.value
    run_piped.assert_called_once_with("Text goes here.\n")
    start.assert_not_called()


def test_empty_non_tty_input_preserves_normal_startup() -> None:
    """Keep normal startup for a closed or empty non-terminal stdin."""
    with (
        mock.patch.object(entrypoint.sys, "stdin", io.StringIO("")),
        mock.patch.object(entrypoint, "start") as start,
    ):
        entrypoint.main(["celune"])

    start.assert_called_once_with()


def test_tty_cli_without_arguments_starts_interactive_mode() -> None:
    """Retain interactive startup when stdin is a terminal."""
    terminal_input = io.StringIO()
    with (
        mock.patch.object(terminal_input, "isatty", return_value=True),
        mock.patch.object(entrypoint.sys, "stdin", terminal_input),
        mock.patch.object(entrypoint, "start") as start,
    ):
        entrypoint.main(["celune"])

    start.assert_called_once_with()


def test_run_piped_speech_loads_speaks_and_closes_one_shot_engine() -> None:
    """Use the one-shot runtime and wait for playback before closing it."""

    class FakeEngine:
        """Capture the one-shot engine contract without loading a model."""

        loaded = True
        exit_requested = False
        cur_state = "idle"

        def __init__(
            self,
            *,
            config: dict[str, Union[str, bool]],
            input_mode: str,
            tts_backend: Optional[str],
            log_callback: Callable[..., None],
            error_callback: Callable[[str], None],
            log_level: str,
            backend_mode: str,
            startup_callback: Callable[[str], None],
        ) -> None:
            self.config = config
            self.input_mode = input_mode
            self.tts_backend = tts_backend
            self.log_level = log_level
            self.backend_mode = backend_mode
            self.startup_callback = startup_callback
            self.log_callback = log_callback
            self.error_callback = error_callback
            self.say = mock.Mock(return_value=True)
            self.load = mock.Mock(return_value=True)
            self.wait_until_idle = mock.Mock(return_value=True)
            self.speech_sequencer = mock.Mock()
            self.speech_sequencer.wait_until_empty.side_effect = [False, True]
            self.audio_unavailable = False
            self.close = mock.Mock()
            engines.append(self)

    class FakeLogging:
        """Stand in for the standard error logger used by headless startup."""

        def __init__(self, _log_level: str) -> None:
            self.log_callback = mock.Mock()
            self.error_callback = mock.Mock()
            self.startup_callback = mock.Mock()
            self.close = mock.Mock()
            loggers.append(self)

    engines: list[FakeEngine] = []
    loggers: list[FakeLogging] = []
    loaded_config: dict[str, Union[str, bool]] = {
        "backend": "mini",
        "voice_bundle": "default",
    }
    with (
        mock.patch("celune.cli._load_config", return_value=loaded_config),
        mock.patch("celune.cli._load_engine_class", return_value=FakeEngine),
        mock.patch("celune.logging.HeadlessLogging", FakeLogging),
        mock.patch("celune.cli.os.getenv", return_value=None),
    ):
        result = run_piped_speech(
            '{"pack":"poc2","voice":"balanced","text":"Speak this."}'
        )

    assert result == ExitCodes.EXIT_SUCCESS.value
    assert loaded_config["voice_bundle"] == "poc2"
    assert loaded_config["_one_shot_voice"] == "balanced"
    assert loaded_config["captions"] is False
    assert loaded_config["use_normalizer"] is False
    assert len(engines) == 1
    engine = engines[0]
    assert engine.backend_mode == "one_shot"
    assert engine.input_mode == "text_to_speech"
    assert engine.tts_backend == "mini"
    engine.load.assert_called_once_with(raise_on_error=True)
    engine.say.assert_called_once_with("Speak this.", save=False)
    assert engine.speech_sequencer.wait_until_empty.call_count == 2
    engine.wait_until_idle.assert_not_called()
    engine.close.assert_called_once_with()
    assert len(loggers) == 1
