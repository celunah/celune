# SPDX-License-Identifier: Apache-2.0
"""Slash command handling for the Textual UI."""

from __future__ import annotations

import os
import asyncio
import threading
from typing import TYPE_CHECKING, Optional, cast
from pathlib import Path
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urlparse

import soundfile as sf
from rich.cells import cell_len
from rich.style import Style
from rich.text import Text

from ..i18n import string, tagged_string
from ..theme.colors import DEFAULT_ACCENT, FADED_ACCENT
from ..vram import format_vram_bytes, runtime_vram_report
from ..typing.common import JSONSerializable
from ..utils import (
    replace_ipa,
    format_number,
    format_error_message,
)
from .savings import format_savings_report
from ..constants import APP_NAME
from ..exceptions import InvalidExtensionError
from ..audio.server import restart_audio_server
from ..typing.modes import OperationState
from ..typing.ui import CommandAvailability, CommandHandler
from ..core.concurrency import run_in_daemon_thread
from ..pipeline.playback import close_stream
from ..persona.capabilities import PersonaCapabilities

if TYPE_CHECKING:
    from .app import CeluneUI
    from ..celune import Celune

IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".webm"}
_TUTORIAL_SPEECH_TIMEOUT = 180.0


@dataclass(frozen=True)
class _Command:
    """Describe one registered UI command and when it appears in help."""

    name: str
    handler: CommandHandler
    help_key: str
    availability: CommandAvailability
    help_values: tuple[tuple[str, str], ...]
    warning_keys: tuple[str, ...]


_COMMANDS: dict[str, _Command] = {}


def _always_available(_ui: CeluneUI) -> bool:
    """Return whether an unconditionally available command can be shown."""
    return True


def _register_command(
    name: str,
    help_key: str,
    *,
    availability: Optional[CommandAvailability] = None,
    warning_keys: tuple[str, ...] = (),
    **help_values: str,
) -> Callable[[CommandHandler], CommandHandler]:
    """Register a handler and its localized help metadata."""

    def register(handler: CommandHandler) -> CommandHandler:
        """Add one command to the registry and return its handler unchanged."""
        if name in _COMMANDS:
            raise ValueError(f"Command {name!r} is already registered")
        _COMMANDS[name] = _Command(
            name=name,
            handler=handler,
            help_key=help_key,
            availability=availability or _always_available,
            help_values=tuple(help_values.items()),
            warning_keys=warning_keys,
        )
        return handler

    return register


def _available_commands(ui: CeluneUI) -> tuple[_Command, ...]:
    """Return registered commands available to the current runtime."""
    return tuple(
        command
        for command in sorted(_COMMANDS.values(), key=lambda item: item.name)
        if command.availability(ui)
    )


def _voice_conversion_available(ui: CeluneUI) -> bool:
    """Return whether the active engine is in voice-conversion mode."""
    return getattr(ui.celune, "input_mode", "text_to_speech") == "voice_conversion"


def _vision_available(ui: CeluneUI) -> bool:
    """Return whether the active engine exposes Persona vision input."""
    return getattr(ui.celune, "vision", None) is not None


def _voice_prompt_available(ui: CeluneUI) -> bool:
    """Return whether the current TTS backend supports voice prompts."""
    return getattr(ui.celune.backend, "name", None) != "mini"


def _run_runtime_async(
    target: Celune,
    async_name: str,
    sync_name: str,
    *method_args: str,
) -> bool:
    """Run one Celune runtime action, preferring the async implementation."""
    async_method = getattr(target, async_name, None)
    if callable(async_method):
        method = cast(Callable[..., Awaitable[bool]], async_method)

        async def run_method() -> bool:
            return await method(*method_args)

        return asyncio.run(run_method())
    return bool(getattr(target, sync_name)(*method_args))


async def _run_runtime_async_on_loop(
    target: Celune,
    async_name: str,
    sync_name: str,
    *method_args: str,
) -> bool:
    """Run one runtime action on the caller's existing event loop."""
    async_method = getattr(target, async_name, None)
    if callable(async_method):
        method = cast(Callable[..., Awaitable[bool]], async_method)
        return await method(*method_args)
    return bool(await run_in_daemon_thread(getattr(target, sync_name), *method_args))


def _vram_component_label(name: str) -> str:
    """Return the localized display label for one runtime component."""
    category, separator, backend = name.partition("/")
    if category == "tts" and separator:
        return string("commands.vram_text_to_speech", backend=backend)
    if category == "vc" and separator:
        return string("commands.vram_voice_conversion", backend=backend)
    if category == "singing" and separator:
        return string("commands.vram_singing", backend=backend)
    if category == "speech" and separator:
        return string("commands.vram_speech_input", backend=backend)
    if name == "persona":
        return string("commands.vram_language_model")
    if name == "normalizer":
        return string("commands.vram_normalizer")
    if name == "agent":
        return string("commands.vram_agent")
    return name


def _vram_report_text(
    report: Mapping[str, JSONSerializable],
    width: int,
) -> Text:
    """Render one compact report using Rich spans, never inline markup."""
    text = Text()
    text.append(string("commands.vram_header"), style=Style(bold=True))
    text.append("\n")

    total_value = _vram_optional_int(report.get("device_total_bytes"))
    used_value = _vram_optional_int(report.get("device_used_bytes"))
    free_value = _vram_optional_int(report.get("device_free_bytes"))
    source = _vram_fit_label(
        str(report.get("device_source", "unavailable")),
        max(8, width // 3),
    )
    device_template = string("commands.vram_device", index=0, name="", source=source)
    device_name = _vram_fit_label(
        str(report.get("device_name", "unavailable")),
        max(1, width - cell_len(device_template)),
    )
    text.append(
        string(
            "commands.vram_device",
            index=0,
            name=device_name,
            source=source,
        ),
        style=Style(bold=True),
    )
    text.append("\n")

    if (
        report.get("available") is not True
        or total_value is None
        or used_value is None
        or free_value is None
    ):
        text.append(string("commands.vram_unavailable"), style=Style(dim=True))
    else:
        total = total_value
        used = used_value
        free = free_value
        bar_width = max(8, min(36, width - 2))
        engine_value = _vram_optional_int(report.get("engine_used_bytes"))
        engine = min(used, engine_value or 0)
        used_cells = min(bar_width, round(used / total * bar_width)) if total else 0
        engine_cells = (
            min(used_cells, round(engine / total * bar_width)) if total else 0
        )
        other_cells = max(0, used_cells - engine_cells)
        free_cells = max(0, bar_width - used_cells)
        text.append("[")
        text.append(
            "█" * engine_cells,
            style=Style(color="#ffffff", bgcolor=DEFAULT_ACCENT, bold=True),
        )
        text.append(
            "▓" * other_cells,
            style=Style(color="#ffffff", bgcolor=FADED_ACCENT, bold=True),
        )
        text.append(
            "░" * free_cells,
            style=Style(color=FADED_ACCENT, bgcolor="#282333"),
        )
        text.append("]\n")
        text.append(
            string(
                "commands.vram_occupied",
                used=format_vram_bytes(used),
                total=format_vram_bytes(total),
            )
        )
        text.append("\n")
        text.append(string("commands.vram_free", free=format_vram_bytes(free)))
        text.append("\n")

        if engine_value is None:
            engine_process_value = _vram_optional_int(
                report.get("engine_process_used_bytes")
            )
            if engine_process_value is None:
                text.append(
                    string("commands.vram_engine_unmeasured"), style=Style(dim=True)
                )
            else:
                process_source = report.get("process_accounting_source")
                text.append(
                    string(
                        (
                            "commands.vram_engine_processes"
                            if report.get("process_accounting_complete") is True
                            else "commands.vram_engine_processes_partial"
                        ),
                        used=format_vram_bytes(engine_process_value),
                        source=(
                            process_source
                            if isinstance(process_source, str)
                            else string("commands.vram_device_unknown")
                        ),
                    ),
                    style=Style(dim=True),
                )
        else:
            text.append(
                string(
                    "commands.vram_engine",
                    engine=format_vram_bytes(engine_value),
                    other=format_vram_bytes(
                        _vram_int(report.get("other_or_unattributed_bytes"))
                    ),
                )
            )
        text.append("\n")
        shared_headroom = _vram_int(report.get("shared_headroom_bytes"))
        text.append(
            string(
                "commands.vram_policy",
                reserve=format_vram_bytes(
                    _vram_int(report.get("protected_reserve_bytes"))
                ),
                allocatable=(
                    format_vram_bytes(allocatable_value)
                    if (
                        allocatable_value := _vram_optional_int(
                            report.get("allocatable_bytes")
                        )
                    )
                    is not None
                    else string("commands.vram_unavailable")
                ),
                shared=(
                    string(
                        "commands.vram_shared_headroom",
                        shared=format_vram_bytes(shared_headroom),
                    )
                    if shared_headroom
                    else ""
                ),
            )
        )

    process_rows = report.get("processes")
    if isinstance(process_rows, list) and process_rows:
        source_value = report.get("process_accounting_source")
        process_source = (
            source_value
            if isinstance(source_value, str)
            else string("commands.vram_unavailable")
        )
        text.append("\n")
        heading_key = (
            "commands.vram_process_heading"
            if report.get("process_accounting_complete") is True
            else "commands.vram_process_heading_partial"
        )
        text.append(
            string(heading_key, source=process_source),
            style=Style(bold=True),
        )
        text.append("\n")
        names = [
            str(row.get("name", "")) for row in process_rows if isinstance(row, dict)
        ]
        label_width = min(
            max((cell_len(name) for name in names), default=0),
            max(1, width - 24),
        )
        for row in process_rows:
            if not isinstance(row, dict):
                continue
            name = _vram_fit_label(str(row.get("name", "")), label_width)
            pid = _vram_optional_int(row.get("pid"))
            amount = _vram_optional_int(row.get("used_bytes"))
            if pid is None or amount is None:
                continue
            text.append(
                string(
                    "commands.vram_process",
                    name=_vram_pad_label(name, label_width),
                    used=format_vram_bytes(amount),
                    pid=pid,
                )
            )
            text.append("\n")
    elif report.get("available") is True:
        text.append("\n")
        process_key = (
            "commands.vram_no_processes"
            if report.get("process_accounting_available") is True
            else "commands.vram_process_unavailable"
        )
        text.append(string(process_key), style=Style(dim=True))

    components = report.get("components")
    if isinstance(components, list):
        visible = [
            component
            for component in components
            if isinstance(component, dict) and component.get("loaded") is True
        ]
        if visible:
            text.append("\n")
            text.append(
                string("commands.vram_components_heading"), style=Style(bold=True)
            )
            for component in visible:
                text.append("\n")
                raw_name = component.get("name")
                name = _vram_component_label(
                    raw_name
                    if isinstance(raw_name, str)
                    else string("commands.vram_device_unknown")
                )
                device = component.get("device")
                device_name_value = (
                    device
                    if isinstance(device, str)
                    else string("commands.vram_device_unknown")
                )
                if not component.get("available"):
                    text.append(
                        string(
                            "commands.vram_component_unmeasured",
                            name=name,
                            device=device_name_value,
                        ),
                        style=Style(dim=True),
                    )
                else:
                    text.append(
                        string(
                            "commands.vram_component_measured",
                            name=name,
                            allocated=format_vram_bytes(
                                _vram_int(component.get("allocated_bytes"))
                            ),
                            device=device_name_value,
                        )
                    )

    if report.get("allocator_available") is True:
        allocator_values = tuple(
            _vram_optional_int(report.get(key))
            for key in ("allocated_bytes", "reserved_bytes", "peak_allocated_bytes")
        )
        text.append("\n\n")
        if any(value is None for value in allocator_values):
            text.append(
                string("commands.vram_allocator_unavailable"),
                style=Style(dim=True),
            )
        else:
            allocated, reserved, peak = allocator_values
            allocator_key = (
                "commands.vram_allocator"
                if report.get("allocator_complete") is True
                else "commands.vram_allocator_partial"
            )
            text.append(
                string(
                    allocator_key,
                    allocated=format_vram_bytes(cast(int, allocated)),
                    reserved=format_vram_bytes(cast(int, reserved)),
                    peak=format_vram_bytes(cast(int, peak)),
                ),
                style=Style(dim=True),
            )
    text.append("\n")
    text.append(string("commands.vram_legend"), style=Style(dim=True))
    return text


def _vram_int(value: JSONSerializable) -> int:
    """Return one known nonnegative report value, or zero for layout math."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _vram_optional_int(value: JSONSerializable) -> Optional[int]:
    """Return one nonnegative integer report field without inventing a value."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _vram_fit_label(value: str, width: int) -> str:
    """Clip process labels to keep aligned rows inside the terminal width."""
    if cell_len(value) <= width:
        return value
    clipped = ""
    for character in value:
        if cell_len(clipped + character + "…") > width:
            break
        clipped += character
    return f"{clipped}…"


def _vram_pad_label(value: str, width: int) -> str:
    """Pad a label to a Rich cell width for aligned process rows."""
    return value + " " * max(0, width - cell_len(value))


def _vram_output_width(ui: CeluneUI) -> int:
    """Return the visible log width with a safe fallback for unmounted UIs."""
    logs = getattr(ui, "logs", None)
    size = getattr(logs, "size", None)
    width = getattr(size, "width", 0)
    if not isinstance(width, int) or width <= 0:
        size = getattr(ui, "size", None)
        width = getattr(size, "width", 80)
    return max(24, width - 2) if isinstance(width, int) else 78


def _attachment_source(path: Path) -> str:
    """Return a Persona-friendly attachment source string for one local file."""
    resolved = path.resolve()
    if os.name == "nt":
        return resolved.as_posix()
    return resolved.as_uri()


def attachment_source(path: Path) -> str:
    """Public interface for _attachment_source().

    Args:
        path: The path of the attachment.

    Returns:
        str: The return value of _attachment_source(), containing a Persona-friendly attachment source string.
    """

    return _attachment_source(path)


def _remote_attachment_kind(source: str) -> Optional[str]:
    """Return the attachment kind for one supported remote URL."""
    parsed = urlparse(source)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    suffix = Path(parsed.path).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def _run_tutorial_sequence(
    ui: CeluneUI,
    token: int,
    steps: tuple[
        tuple[str, Optional[Callable[[], None]], Optional[str]],
        ...,
    ],
) -> None:
    """Speak tutorial sections in sequence and synchronize their UI actions.

    Args:
        ui: UI that owns the tutorial state and actions.
        token: Cancellation token captured when this tutorial began.
        steps: Spoken utterances, actions, and optional caption text overrides.
    """

    def is_active() -> bool:
        return token == ui.tutorial_token() and ui.tutorial_active()

    try:
        from ..pipeline.submission import (
            play_tutorial_sections,
            prepare_tutorial_sections,
        )

        sections = tuple(text for text, _action, _display_text in steps)
        display_sections = tuple(
            text if display_text is None else display_text
            for text, _action, display_text in steps
        )
        audio_sections = prepare_tutorial_sections(
            ui.celune,
            sections,
            is_active,
            _TUTORIAL_SPEECH_TIMEOUT * max(1, len(sections)),
            display_sections,
        )
        if not is_active():
            return
        if audio_sections is None:
            raise TimeoutError("tutorial speech preparation did not finish")

        def start_section(index: int) -> None:
            action = steps[index][1]
            if action is not None:
                ui.call_from_thread(action)

        if not play_tutorial_sections(
            ui.celune,
            sections,
            audio_sections,
            is_active,
            start_section,
            _TUTORIAL_SPEECH_TIMEOUT,
            display_sections=display_sections,
        ):
            if not is_active():
                return
            raise TimeoutError("tutorial speech did not finish")
        if ui.celune.cur_state == "error":
            raise RuntimeError("tutorial speech playback failed")
        if is_active():
            ui.call_from_thread(ui.finish_tutorial)
    except Exception as exc:
        if not is_active():
            return
        ui.safe_log(
            format_error_message(
                string("commands.tutorial_failed"),
                exc,
                getattr(ui.celune, "log_level", "info"),
            ),
            "warning",
        )
        ui.call_from_thread(ui.cancel_tutorial, True)


def tutorial(ui: CeluneUI) -> None:
    """Speak the localized tutorial through the active voice.

    Args:
        ui: The instance of CeluneUI that the tutorial will interact with.
    """

    def send_help() -> None:
        """Submit the tutorial help command after its typing animation."""
        ui.type_and_send("/help", process_commands=True)

    steps = (
        (string("commands.tutorial_intro"), None, None),
        (string("commands.tutorial_input"), lambda: ui.pulse_border("#input"), None),
        (string("commands.tutorial_voice"), lambda: ui.pulse_border("#style"), None),
        (string("commands.tutorial_help"), send_help, None),
        (string("commands.tutorial_help_simple"), None, None),
        (string("commands.tutorial_help_vibe"), None, None),
        (string("commands.tutorial_extensions"), None, None),
        (string("commands.tutorial_extension_example"), None, None),
        (string("commands.tutorial_extension_code"), None, None),
        (string("commands.tutorial_local_api"), None, None),
        (string("commands.tutorial_local_api_usage"), None, None),
        (string("commands.tutorial_voice_self", app_name=APP_NAME), None, None),
        (string("commands.tutorial_voice_default", app_name=APP_NAME), None, None),
        (
            string("commands.tutorial_voice_pack"),
            None,
            string("commands.tutorial_voice_pack_display"),
        ),
        (string("commands.tutorial_voice_pack_continued"), None, None),
        (string("commands.tutorial_persona"), None, None),
        (string("commands.tutorial_persona_chat"), None, None),
        (string("commands.tutorial_persona_speech"), None, None),
        (string("commands.tutorial_persona_invitation"), None, None),
        (string("commands.tutorial_agent"), None, None),
        (string("commands.tutorial_agent_abilities"), None, None),
        (string("commands.tutorial_agent_actions"), None, None),
        (string("commands.tutorial_can_do_more"), None, None),
        (string("commands.tutorial_variety", app_name=APP_NAME), None, None),
        (string("commands.tutorial_variety_many"), None, None),
        (string("commands.tutorial_supported"), None, None),
        (string("commands.tutorial_wrap_up"), None, None),
        (string("commands.tutorial_wait"), None, None),
    )

    ui.begin_tutorial()
    threading.Thread(
        target=_run_tutorial_sequence,
        args=(ui, ui.tutorial_token(), steps),
        daemon=True,
    ).start()


@_register_command("help", "commands.help_help")
def _handle_help(ui: CeluneUI, _args: list[str]) -> None:
    """Show localized help for commands available in the active runtime."""
    ui.safe_log(string("commands.help_header", app_name=APP_NAME))
    ui.safe_log(string("commands.help_available"))
    ui.safe_log(string("commands.help_arguments"))
    for definition in _available_commands(ui):
        help_text = string(definition.help_key, **dict(definition.help_values))
        ui.safe_log(f"  {help_text}")
        for warning_key in definition.warning_keys:
            ui.safe_log(string(warning_key), "warning")

    if getattr(
        getattr(ui.celune, "right_backend", None) or ui.celune.backend,
        "singing",
        False,
    ):
        ui.safe_log(string("commands.help_cesn_header"))
        ui.safe_log(string("commands.help_cesn_order"))
        ui.safe_log(string("commands.help_cesn_language"))
        ui.safe_log(string("commands.help_cesn_music"))
        ui.safe_log(string("commands.help_cesn_time"))
        ui.safe_log(string("commands.help_cesn_notes"))
        ui.safe_log(string("commands.help_cesn_rest"))
        ui.safe_log(string("commands.help_cesn_ipa"))
        ui.safe_log(string("commands.help_cesn_slide"))
        ui.safe_log(string("commands.help_cesn_slur"))
        ui.safe_log(string("commands.help_cesn_tuplet"))
        ui.safe_log(string("commands.help_cesn_singer"))
        ui.safe_log(string("commands.help_cesn_tutorial"))


@_register_command("savings", "commands.help_savings")
def _handle_savings(ui: CeluneUI, _args: list[str]) -> None:
    """Show estimated API speech costs for this session and all time."""
    ui.safe_log(format_savings_report(ui.celune))


@_register_command("vram", "commands.help_vram")
def _handle_vram(ui: CeluneUI, _args: list[str]) -> None:
    """Handle the /vram command."""
    from ..core.listening import persona_speech_model, voice_session_speech_model

    speech_model = None
    if ui.celune is not None:
        speech_model = persona_speech_model(ui.celune)
        if speech_model is None:
            speech_model = voice_session_speech_model(ui.celune)
    report = runtime_vram_report(
        ui.celune,
        {"speech/whisper": speech_model},
    )
    ui.safe_log_rich(_vram_report_text(report, _vram_output_width(ui)))


@_register_command("settings", "commands.help_settings")
def _handle_settings(ui: CeluneUI, _args: list[str]) -> None:
    """Handle the /settings command."""
    open_settings = getattr(ui, "open_settings_menu", None)
    if callable(open_settings):
        open_settings()
    else:
        ui.safe_log(string("commands.settings_unavailable"), "warning")


@_register_command("restartaudio", "commands.help_restart_audio")
def _handle_restartaudio(ui: CeluneUI, _args: list[str]) -> None:
    """Handle the /restartaudio command."""

    def restart_audio() -> None:
        try:
            restart_audio_server()
        except RuntimeError:
            ui.safe_log(string("commands.audio_restart_failed"), "error")
            return

        celune = getattr(ui, "celune", None)
        audio_test_succeeded = False
        if celune is not None:
            close_stream(celune, abort=True)
            # noinspection PyBroadException
            try:
                test_audio = getattr(celune, "test_audio", None)
                audio_test_succeeded = callable(test_audio) and bool(test_audio())
            except Exception:
                audio_test_succeeded = False
            finally:
                close_stream(celune, abort=True)

        try_play_signal = getattr(celune, "try_play_signal", None)
        if not audio_test_succeeded:
            ui.safe_log(string("commands.audio_restart_test_failed"), "warning")

        signal_succeeded = callable(try_play_signal) and try_play_signal("readiness")
        if not signal_succeeded:
            ui.safe_log(string("commands.audio_restart_signal_failed"), "warning")
            return
        if not audio_test_succeeded:
            return

        ui.safe_log(string("commands.audio_restart_success"))

    threading.Thread(
        target=restart_audio,
        name="celune-audio-restart",
        daemon=True,
    ).start()


@_register_command(
    "consumebuffer",
    "commands.help_consumebuffer",
    warning_keys=("commands.help_consumebuffer_caution",),
    app_name=APP_NAME,
)
def _handle_consumebuffer(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /consumebuffer command."""
    if not args:
        ui.safe_log(string("commands.usage_consumebuffer"), "warning")
        return

    if args[0].lower() in ["true", "false"]:
        boolean = args[0].lower() == "true"
        ui.consume_on_boundary = boolean

        if boolean:
            ui.safe_log(string("commands.consuming_live_input"))
        else:
            ui.safe_log(string("commands.not_consuming_live_input"))
        return
    ui.safe_log(
        string("commands.invalid_true_false_argument", command="consumebuffer"),
        "warning",
    )
    return


@_register_command("invoke", "commands.help_invoke", app_name=APP_NAME)
def _handle_invoke(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /invoke command."""
    if not args:
        args = ["list"]

    if not ui.celune.extension_manager:
        ui.safe_log(string("commands.extension_system_not_initialized"), "warning")
        return

    name = args[0]
    invoke_args = args[1:]
    if name.lower() == "list" and not invoke_args:
        names = ui.celune.extension_manager.list_extensions()
        if not names:
            ui.safe_log(string("commands.no_extensions_loaded"), "warning")
        else:
            ui.safe_log(string("commands.extensions_list", names=", ".join(names)))
        return

    try:
        ui.celune.extension_manager.invoke(name, *invoke_args)
    except InvalidExtensionError:
        ui.safe_log(string("commands.extension_not_found", name=name), "warning")
    except Exception as error:
        ui.safe_log(
            format_error_message(
                tagged_string("commands.extension_error", "EXT ERROR"),
                error,
                getattr(ui.celune, "log_level", "info"),
            ),
            "error",
        )

    return


@_register_command(
    "voiceprompt",
    "commands.help_voiceprompt",
    availability=_voice_prompt_available,
    warning_keys=("commands.help_voiceprompt_caution",),
    app_name=APP_NAME,
)
def _handle_voiceprompt(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /voiceprompt command."""
    voice_prompt_supported = getattr(ui.celune, "voice_prompt_supported", None)
    if callable(voice_prompt_supported) and not voice_prompt_supported():
        ui.celune.voice_prompt = None
        ui.safe_log(
            string("commands.voice_prompts_unavailable"),
            "warning",
        )
        return

    if not args:
        ui.safe_log(string("commands.usage_voiceprompt"), "warning")
        return

    new_prompt = " ".join(args).strip()
    ui.celune.voice_prompt = new_prompt

    if not new_prompt or new_prompt.lower() == "clear":
        ui.celune.voice_prompt = None
        ui.safe_log(string("commands.voice_prompt_cleared"))
        return

    ui.safe_log(string("commands.voice_prompt_set", prompt=new_prompt))
    return


@_register_command("speed", "commands.help_speed")
def _handle_speed(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /speed command."""
    if not ui.celune.can_use_rubberband:
        ui.safe_log(
            string("commands.rubber_band_unavailable", app_name=APP_NAME),
            "warning",
        )
        return

    if not args:
        ui.safe_log(string("commands.usage_speed"), "warning")
        return

    try:
        if args[0].endswith("%"):
            args[0] = args[0].rstrip("%")

        speed = float(args[0])
        float_speed = speed / 100.0
        if not 0.8 <= float_speed <= 1.2:
            ui.safe_log(string("commands.value_out_of_range_speed"), "warning")
            return
        ui.celune.speed = float_speed
    except ValueError:
        ui.safe_log(string("commands.invalid_argument", value=args[0]), "warning")
    else:
        ui.safe_log(string("commands.speed_set", value=args[0]))
    return


@_register_command("reverb", "commands.help_reverb")
def _handle_reverb(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /reverb command."""
    if not args:
        ui.safe_log(string("commands.usage_reverb"), "warning")
        return

    try:
        if args[0].endswith("%"):
            args[0] = args[0].rstrip("%")

        strength = float(args[0])
        float_strength = strength / 100.0
        if not 0.0 <= float_strength <= 1.0:
            ui.safe_log(string("commands.value_out_of_range_reverb"), "warning")
            return
        ui.celune.reverb.strength = float_strength
    except ValueError:
        ui.safe_log(string("commands.invalid_argument", value=args[0]), "warning")
    else:
        ui.safe_log(string("commands.reverb_set", value=args[0]))
    return


@_register_command("backend", "commands.help_backend")
def _handle_backend(ui: CeluneUI, args: list[str]) -> None:
    """Load or unload a backend in an explicit V-pipe slot."""
    if len(args) != 2 or args[0].lower() not in {"left", "right"}:
        ui.safe_log(string("commands.usage_backend"), "warning")
        return

    slot = args[0].lower()
    backend_name = args[1].strip().lower()

    async def backend_worker() -> None:
        try:
            changed = await _run_runtime_async_on_loop(
                ui.celune,
                "set_backend_slot_async",
                "set_backend_slot",
                slot,
                backend_name,
            )
            if not changed:
                ui.safe_log(string("commands.backend_not_switched"), "warning")
            elif backend_name == "none":
                ui.safe_log(string("commands.backend_slot_unloaded", slot=slot))
            else:
                ui.celune.try_play_signal("readiness")
                ui.safe_log(
                    string(
                        "commands.backend_slot_loaded",
                        backend_name=backend_name,
                        slot=slot,
                    )
                )
        except Exception as exc:
            ui.safe_log(
                format_error_message(
                    string("commands.backend_switch_failed"),
                    exc,
                    getattr(ui.celune, "log_level", "info"),
                ),
                "error",
            )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        threading.Thread(
            target=lambda: asyncio.run(backend_worker()),
            daemon=True,
        ).start()
    else:
        asyncio.create_task(backend_worker())


@_register_command("vc", "commands.help_vc", availability=_voice_conversion_available)
def _handle_vc(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /vc command."""
    if getattr(ui.celune, "input_mode", "text_to_speech") != "voice_conversion":
        ui.safe_log(string("commands.voice_conversion_only"), "warning")
        return

    if not args:
        ui.safe_log(string("commands.usage_vc"), "warning")
        return

    source_path = Path(args[0]).expanduser()
    if not source_path.exists() or not source_path.is_file():
        ui.safe_log(
            string("commands.vc_file_not_found", path=args[0]),
            "warning",
        )
        return

    def vc_worker() -> None:
        try:
            audio, sample_rate = sf.read(
                str(source_path),
                dtype="float32",
                always_2d=False,
            )
        except Exception as exc:
            ui.safe_log(
                format_error_message(
                    string("commands.vc_decode_failed"),
                    exc,
                    getattr(ui.celune, "log_level", "info"),
                ),
                "error",
            )
            return

        if ui.celune.submit_audio(
            audio,
            sample_rate,
            label=source_path.name,
        ):
            ui.safe_log(
                string("commands.vc_submitted", path=str(source_path)),
            )
            return

        ui.safe_log(
            string("commands.vc_submission_failed", path=str(source_path)),
            "warning",
        )

    threading.Thread(target=vc_worker, daemon=True).start()
    return


@_register_command("play", "commands.help_play")
def _handle_play(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /play command."""
    if not args:
        ui.safe_log(string("commands.usage_play"), "warning")
        return

    try:
        volume = 1.0
        if len(args) >= 2:
            try:
                volume = float(args[1])
            except ValueError:
                ui.safe_log(
                    string("commands.invalid_volume", command="play"),
                    "warning",
                )
                return

        def worker() -> None:
            try:
                is_youtube = args[0].startswith("https://")

                def report_playback_started() -> None:
                    if is_youtube:
                        ui.safe_log(
                            string(
                                "commands.playing_youtube_audio",
                                volume=format_number(volume * 100),
                            )
                        )

                if is_youtube:
                    if not ui.celune.play(
                        args[0],
                        volume=volume,
                        on_started=report_playback_started,
                    ):
                        return
                elif not ui.celune.play(args[0], volume=volume):
                    return
                if not is_youtube:
                    ui.safe_log(
                        string(
                            "commands.playing_audio",
                            path=args[0],
                            volume=format_number(volume * 100),
                        )
                    )
            except Exception as exc:
                ui.safe_log(
                    format_error_message(
                        string("commands.cannot_play_audio"),
                        exc,
                        getattr(ui.celune, "log_level", "info"),
                    ),
                    "error",
                )

        threading.Thread(target=worker, daemon=True).start()
    except Exception as e:
        ui.safe_log(
            format_error_message(
                string("commands.cannot_play_file"),
                e,
                getattr(ui.celune, "log_level", "info"),
            ),
            "error",
        )
        return
    return


@_register_command("attach", "commands.help_attach", availability=_vision_available)
def _handle_attach(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /attach command."""
    if not args:
        ui.safe_log(string("commands.usage_attach"), "warning")
        return

    if len(args) == 1 and args[0].lower() in {"clear", "reset", "none"}:
        ui.celune.persona_attachments.clear()
        ui.safe_log(string("commands.attachments_cleared"))
        return

    vision = getattr(ui.celune, "vision", "available")
    if vision is None:
        ui.safe_log(
            string("commands.attachments_speech_only_mode", app_name=APP_NAME),
            "warning",
        )
        return
    get_capabilities = getattr(vision, "capabilities", None)
    if callable(get_capabilities):
        capabilities = get_capabilities()
        if (
            isinstance(capabilities, PersonaCapabilities)
            and not capabilities.image_uploads
        ):
            ui.safe_log(
                string(
                    "commands.attachments_speech_only_mode",
                    app_name=APP_NAME,
                ),
                "warning",
            )
            return

    added: list[str] = []
    for raw_path in args:
        remote_kind = _remote_attachment_kind(raw_path)
        if remote_kind is not None:
            parsed = urlparse(raw_path)
            name = Path(parsed.path).name or raw_path
            ui.celune.persona_attachments.append(
                {"type": remote_kind, "path": raw_path, "name": name}
            )
            added.append(name)
            continue

        path = Path(raw_path).expanduser()
        if not path.exists() or not path.is_file():
            ui.safe_log(
                string("commands.attachment_not_found", path=raw_path), "warning"
            )
            continue

        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            kind = "image"
        elif suffix in VIDEO_EXTENSIONS:
            kind = "video"
        else:
            ui.safe_log(
                string("commands.unsupported_attachment_type", path=raw_path),
                "warning",
            )
            continue

        resolved = path.resolve()
        ui.celune.persona_attachments.append(
            {
                "type": kind,
                "path": _attachment_source(resolved),
                "name": resolved.name,
            }
        )
        added.append(resolved.name)

    if not added:
        return

    count = len(ui.celune.persona_attachments)
    ui.safe_log(
        string(
            "commands.attachments_added",
            names=", ".join(added),
            count=count,
        )
    )
    return


@_register_command("say", "commands.help_say", availability=_vision_available)
def _handle_say(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /say command."""
    if not args:
        ui.safe_log(string("commands.usage_say"), "warning")
        return

    raw_text = " ".join(args).strip()
    if not raw_text:
        ui.safe_log(string("commands.usage_say"), "warning")
        return

    if not ui.celune.vision:
        ui.safe_log(string("commands.say_redundant"))
        ui.safe_log(string("commands.say_submit_normally"))
        return

    if ui.celune.config.get("ipa") is False:
        ipa_decoded, unmatched = replace_ipa(raw_text, strict=True)
        if unmatched > 0:
            ui.safe_log(
                string("commands.unmatched_ipa", count=unmatched),
                "warning",
                loglevel="verbose",
            )

        ui.celune.say(ipa_decoded, display_text=raw_text)
    else:
        ui.celune.say(raw_text)

    return


@_register_command("seed", "commands.help_seed")
def _handle_seed(ui: CeluneUI, args: list[str]) -> None:
    """Handle the /seed command."""
    backend = ui.celune.backend or getattr(ui.celune, "right_backend", None)
    if backend is None:
        ui.safe_log(string("pipeline.speech_unavailable"), "warning")
        return
    if not args:
        backend.current_seed = None
        backend.random_seed = True
        ui.safe_log(string("commands.custom_seed_removed"))
        return

    if args[0].lower() in ["random", "unset", "none", "off"]:
        backend.current_seed = None
        backend.random_seed = True
        ui.safe_log(string("commands.custom_seed_removed"))
        return

    try:
        value = int(args[0])
    except ValueError:
        ui.safe_log(string("commands.invalid_argument", value=args[0]), "warning")
        return

    if not 0 <= value < 2**32:
        ui.safe_log(string("commands.seed_range", max_value=2**32 - 1), "warning")
        return

    backend.current_seed = value
    backend.random_seed = False
    ui.safe_log(string("commands.seed_set", value=value))
    return


@_register_command("tutorial", "commands.help_tutorial", app_name=APP_NAME)
def _handle_tutorial(ui: CeluneUI, _args: list[str]) -> None:
    """Handle the /tutorial command."""
    singing = getattr(
        getattr(ui.celune, "right_backend", None) or ui.celune.backend,
        "singing",
        False,
    )
    if singing:
        ui.safe_log(string("commands.tutorial_unavailable_singing"))
        return

    ui.safe_log(string("commands.tutorial_activated", app_name=APP_NAME))
    tutorial(ui)
    return


@_register_command("stop", "commands.help_stop")
def _handle_stop(ui: CeluneUI, _args: list[str]) -> None:
    """Handle the /stop command."""

    def stop_worker() -> None:
        try:
            if not _run_runtime_async(
                ui.celune,
                "force_stop_speech_async",
                "force_stop_speech",
            ):
                ui.safe_log(string("commands.nothing_to_stop"))
        except Exception as exc:
            ui.safe_log(
                format_error_message(
                    string("commands.stop_failed"),
                    exc,
                    getattr(ui.celune, "log_level", "info"),
                ),
                "error",
            )

    async def stop_worker_async() -> None:
        try:
            if not await _run_runtime_async_on_loop(
                ui.celune,
                "force_stop_speech_async",
                "force_stop_speech",
            ):
                ui.safe_log(string("commands.nothing_to_stop"))
        except Exception as exc:
            ui.safe_log(
                format_error_message(
                    string("commands.stop_failed"),
                    exc,
                    getattr(ui.celune, "log_level", "info"),
                ),
                "error",
            )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        threading.Thread(target=stop_worker, daemon=True).start()
    else:
        asyncio.create_task(stop_worker_async())


@_register_command("exit", "commands.help_exit", app_name=APP_NAME)
def _handle_exit(ui: CeluneUI, _args: list[str]) -> None:
    """Handle the /exit command."""
    ui.graceful_exit()


def process_command(ui: CeluneUI, command: str, args: list[str]) -> None:
    """Dispatch a slash command registered for Celune's active UI.

    Args:
        ui: The instance of CeluneUI that owns the command context.
        command: The slash-command name without its leading slash.
        args: The parsed command arguments.
    """
    ui.input_box.load_text("")
    operation_state = getattr(ui.celune, "operation_state", OperationState.NORMAL)
    if operation_state is OperationState.SEMI_FATAL and command != "settings":
        ui.safe_log(string("operation_state.recovery_settings_only"), "warning")
        return
    if operation_state is OperationState.DEGRADED and command != "backend":
        ui.safe_log(string("operation_state.degraded_backend_only"), "warning")
        return
    if operation_state in {OperationState.FATAL, OperationState.STOPPED}:
        ui.safe_log(string("operation_state.unavailable"), "warning")
        return

    definition = _COMMANDS.get(command)
    if definition is None:
        ui.safe_log(string("commands.unknown_command", command=command), "warning")
        return
    definition.handler(ui, args)
