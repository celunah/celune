# SPDX-License-Identifier: Apache-2.0
"""Extracted CeluneUI methods group 1."""

from __future__ import annotations

import os
import sys
import math
import time
import signal
import asyncio
import inspect
import logging
import datetime
import itertools
import threading
import contextlib
from io import TextIOWrapper
from typing import Any, Optional, Union, cast
from collections.abc import Callable, Generator

from rich.cells import cell_len
from rich.style import Style

from . import app as _app
from .toast import CeluneToast

__all__ = (
    "_agent_status_text",
    "_agent_task_for_display",
    "_apply_test_finished_state",
    "_apply_theme",
    "_bind_agent_events",
    "_bind_runtime_callbacks",
    "_cancel_sleep_timer",
    "_caption_words_for_progress",
    "_chain_runtime_callback",
    "_check_launcher_loss",
    "_clear_border_pulses",
    "_dismiss_loading_screen",
    "_emit_startup_diagnostic",
    "_enable_loading_ui_reveal",
    "_ensure_startup_error_themes_registered",
    "_ensure_themes_registered",
    "_enter_sleep_mode",
    "_finish_test_startup",
    "_forward_low_level_stderr",
    "_handle_deferred_runtime_error",
    "_has_celune",
    "_install_low_level_stderr_capture",
    "_is_agent_test_mode",
    "_is_textual_terminal_frame",
    "_is_ui_test_mode",
    "_load_deferred_runtime",
    "_on_agent_approval_requested",
    "_on_agent_choice_requested",
    "_on_agent_task_finished",
    "_on_agent_task_state_changed",
    "_on_character_bundle_changed",
    "_persist_log_entry",
    "_prepare_loading_theme",
    "_prepare_terminal_output_stream",
    "_publish_webui_timed_update",
    "_redirect_dunder_stdio",
    "_refresh_agent_status",
    "_refresh_logs",
    "_refresh_pack_state",
    "_refresh_status",
    "_refresh_theme_text",
    "_remove_low_level_stderr_capture",
    "_remove_runtime_log_redirects",
    "_render_status_text",
    "_restore_dunder_stdio",
    "_restore_progress_bar",
    "_reveal_main_ui",
    "_run_on_ui_thread",
    "_runtime_theme_name",
    "_schedule_sleep_timer",
    "_set_progress_row_display",
    "_set_terminal_status",
    "_severity_color",
    "_show_loading_error",
    "_show_loading_screen",
    "_start_deferred_runtime",
    "_startup_terminal_status_for",
    "_status_view_width",
    "_terminal_status_for",
    "_unbind_agent_events",
    "_update_loading_log",
    "_update_status_label",
    "_write_terminal_escape",
    "_write_terminal_title",
    "action_toggle_log_source",
    "advance_resources",
    "attach_celune",
    "compose",
    "on_mount",
    "on_resize",
    "prepare_theme",
    "receive_startup_diagnostic",
    "run",
    "safe_progress",
    "start_background_init",
    "update_resources",
)


def _run_on_ui_thread(self: _app.CeluneUI, callback: Callable[[], None]) -> None:
    if threading.current_thread() is threading.main_thread():
        callback()
    else:
        with contextlib.suppress(RuntimeError):
            self.call_from_thread(callback)


def _severity_color(self: _app.CeluneUI, severity: str = "info") -> str:
    """Return the current theme color for a log severity."""
    return _app.severity_color(self.active_theme_name, severity)


def _runtime_theme_name(self: _app.CeluneUI) -> str:
    """Return the active theme including runtime degraded and error overrides."""
    if self._fatal_error_active:
        if self.active_theme_name == "celune_light":
            return "celune_light_error"
        return "celune_error"
    if (
        self.celune is not None
        and getattr(self.celune, "operation_state", None)
        is _app.OperationState.DEGRADED
    ):
        if self.active_theme_name == "celune_light":
            return "celune_light_degraded"
        return "celune_degraded"
    return self.active_theme_name


def _ensure_themes_registered(self: _app.CeluneUI) -> None:
    """Register Celune's built-in themes when the app is not fully mounted yet."""
    if self._is_ui_test_mode():
        for theme in (
            *_app.default_theme_family(),
            *_app.default_error_theme_family(),
            *_app.default_degraded_theme_family(),
        ):
            if theme.name not in self.available_themes:
                self.register_theme(theme)
        return

    self.register_theme(_app.colors.THEME)
    self.register_theme(_app.colors.THEME_LIGHT)
    self.register_theme(_app.colors.THEME_APRIL_FOOLS)
    for theme in _app.default_degraded_theme_family():
        if theme.name not in self.available_themes:
            self.register_theme(theme)
    self._register_runtime_error_themes()


def _ensure_startup_error_themes_registered(self: _app.CeluneUI) -> None:
    """Register error themes without importing full runtime dependencies."""
    for theme in _app.default_error_theme_family():
        if theme.name not in self.available_themes:
            self.register_theme(theme)


def _prepare_loading_theme(self: _app.CeluneUI) -> None:
    """Apply Celune's palette before the first loading frame is rendered."""
    dark_theme, light_theme = _app.default_theme_family()
    self.register_theme(dark_theme)
    self.register_theme(light_theme)
    self.theme = self.active_theme_name
    self.refresh_css(animate=False)


def _apply_theme(self: _app.CeluneUI, theme_name: str) -> None:
    """Apply theme and repaint theme-sensitive widgets."""
    self._clear_border_pulses()
    self.active_theme_name = theme_name
    self.theme = self._runtime_theme_name()
    self.refresh_css(animate=False)
    self._refresh_status()
    self._refresh_theme_text()
    self._refresh_logs(recolor=True)


def _has_celune(self: _app.CeluneUI) -> bool:
    """Is the app attached to this UI instance?"""
    return self.celune is not None


def _configure_active_pack_theme(self: _app.CeluneUI) -> None:
    """Apply the selected pack's TUI colors and RGB glow color."""
    if self._is_ui_test_mode():
        self._ensure_themes_registered()
        return

    _app.colors.configure_theme()
    glow_color = _app.colors.DEFAULT_ACCENT

    if self._has_celune():
        loader_factory = _app.default_loader
        if loader_factory is None:
            _app.ensure_ui_runtime_dependencies()
            loader_factory = _app.default_loader
        loader = loader_factory() if loader_factory is not None else None
        if loader is not None:
            theme = loader.bundle.metadata.get("theme")
            if isinstance(theme, dict):
                background = theme.get("background")
                accent = theme.get("accent")
                faded_accent = theme.get("faded_accent")
                if faded_accent is None:
                    faded_accent = theme.get("sleeping_color")
                if isinstance(accent, str):
                    glow_color = accent
                configured_glow = theme.get("glow_color")
                if isinstance(configured_glow, str):
                    glow_color = configured_glow
                if (
                    isinstance(background, str)
                    and isinstance(accent, str)
                    and (faded_accent is None or isinstance(faded_accent, str))
                ):
                    _app.colors.configure_theme(
                        background,
                        accent,
                        faded_accent,
                    )

        glow = getattr(self.celune, "glow", None)
        set_glow_color = getattr(glow, "_set_color", None)
        if callable(set_glow_color):
            set_glow_color(glow_color)

    self._ensure_themes_registered()


def prepare_theme(self: _app.CeluneUI) -> None:
    """Prepare the selected Celune theme before the first rendered frame."""
    ui_test_mode = self._is_ui_test_mode()
    if not ui_test_mode:
        _app.ensure_ui_runtime_dependencies()
    _configure_active_pack_theme(self)

    if (
        not ui_test_mode
        and _app.is_april_fools()
        and os.getenv("CELUNE_DISABLE_APRIL_FOOLS")
        not in {"1", "true", "on", "yes", "enabled"}
    ):
        self.active_theme_name = "celune_april_fools"
    else:
        theme = os.getenv("CELUNE_THEME") or (
            self.celune.config.get("theme", "dark")
            if self.celune is not None
            else "dark"
        )

        if theme == "dark":
            self.active_theme_name = "celune"
        elif theme == "light":
            self.active_theme_name = "celune_light"
        else:
            self.active_theme_name = "celune"

    self.theme = self.active_theme_name
    self.refresh_css(animate=False)


def _clear_border_pulses(self: _app.CeluneUI) -> None:
    """Remove temporary border pulse overrides so CSS can theme them."""
    for widget_key, widget in list(self._border_pulse_widgets.items()):
        self._border_pulse_tokens[widget_key] = (
            self._border_pulse_tokens.get(widget_key, 0) + 1
        )
        widget.styles.border = None
        widget.refresh(layout=False)

    self._border_pulse_widgets.clear()
    self._border_pulse_tokens.clear()


def _refresh_theme_text(self: _app.CeluneUI) -> None:
    """Refresh widgets after a runtime theme change."""

    def repaint(widget: _app.Widget) -> None:
        refresh = getattr(widget, "refresh", None)
        if refresh is None:
            return
        try:
            refresh(layout=False)
        except TypeError:
            refresh()

    runtime_theme_name = self._runtime_theme_name()
    self._ensure_themes_registered()
    if self.theme != runtime_theme_name:
        self.theme = runtime_theme_name
    try:
        screen = self.screen
    except _app.ScreenStackError:
        screen = None
    if screen is not None and hasattr(screen, "styles"):
        screen.styles.background = None
        repaint(screen)
    if self.logs is not None:
        self.logs.styles.color = None
        self.logs.styles.border = None
        self.logs.styles.background = None
        self.logs.styles.scrollbar_color = None
        self.logs.styles.scrollbar_color_hover = None
        self.logs.styles.scrollbar_color_active = None
        self.logs.styles.scrollbar_background = None
        self.logs.styles.scrollbar_background_hover = None
        self.logs.styles.scrollbar_background_active = None
        repaint(self.logs)
    if self.input_box is not None:
        self.input_box.styles.color = None
        self.input_box.styles.border = None
        self.input_box.styles.background = None
        self.input_box.styles.scrollbar_color = None
        self.input_box.styles.scrollbar_color_hover = None
        self.input_box.styles.scrollbar_color_active = None
        self.input_box.styles.scrollbar_background = None
        self.input_box.styles.scrollbar_background_hover = None
        self.input_box.styles.scrollbar_background_active = None
        repaint(self.input_box)
    if self.style_button is not None:
        self.style_button.styles.color = None
        self.style_button.styles.border = None
        self.style_button.styles.background = None
        repaint(self.style_button)
    if self.resources is not None:
        self.resources.styles.color = None
        repaint(self.resources)
    if self.header is not None:
        self.header.styles.color = None
        repaint(self.header)
    for line in self.header_lines:
        line.styles.border_top = None
        repaint(line)
    if self.progress_bar is not None and hasattr(self.progress_bar, "styles"):
        self.progress_bar.styles.color = None
        self.progress_bar.styles.background = None
        repaint(self.progress_bar)
    if self.caption is not None and hasattr(self.caption, "styles"):
        self.caption.styles.color = None
        self.caption.styles.background = None
        repaint(self.caption)


def _bind_runtime_callbacks(self: _app.CeluneUI) -> None:
    """Bind one attached Celune instance back into this UI."""
    if self.celune is None:
        return

    callbacks: tuple[tuple[str, Callable[..., None]], ...] = (
        ("log_callback", self.tts_log),
        ("toast_callback", self.show_toast),
        ("status_callback", self.safe_status),
        ("error_callback", self.error),
        ("idle_callback", self.tts_idle),
        ("queue_avail_callback", self.tts_queue_avail),
        ("voice_changed_callback", self.tts_voice_changed),
        ("change_input_state_callback", self.change_input_state),
        ("change_voice_lock_state_callback", self.change_voice_lock_state),
        ("progress_callback", self.safe_progress),
        ("caption_progress_callback", self.safe_caption_progress),
        ("caption_callback", self.tts_caption),
    )
    for attribute, callback in callbacks:
        self._chain_runtime_callback(attribute, callback)


def _chain_runtime_callback(
    self: _app.CeluneUI,
    attribute: str,
    callback: Callable[..., None],
) -> None:
    """Add one UI callback without overwriting another frontend callback."""
    if self.celune is None:
        return

    current_value = getattr(self.celune, attribute, None)
    if not callable(current_value):
        setattr(self.celune, attribute, callback)
        return
    current = cast(Callable[..., None], current_value)
    if attribute == "log_callback" and callback == getattr(
        self.celune, "_startup_log_sink", None
    ):
        return
    same_callback = current == callback
    chained_callbacks = getattr(current, "_celune_callback_chain", ())
    if callback in chained_callbacks:
        return

    def invoke(
        target: Callable[..., None],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            target(*args, **kwargs)
            return
        try:
            signature.bind(*args, **kwargs)
        except TypeError:
            positional_parameters = tuple(
                parameter
                for parameter in signature.parameters.values()
                if parameter.kind
                in {
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                }
            )
            accepts_extra_arguments = any(
                parameter.kind == inspect.Parameter.VAR_POSITIONAL
                for parameter in signature.parameters.values()
            )
            if (
                attribute == "caption_progress_callback"
                and not accepts_extra_arguments
                and len(args) > len(positional_parameters)
            ):
                compatible_args = args[: len(positional_parameters)]
                compatible_kwargs = dict(kwargs)
                visible_words = signature.parameters.get("visible_words")
                if (
                    visible_words is not None
                    and visible_words.kind == inspect.Parameter.KEYWORD_ONLY
                    and len(args) == len(positional_parameters) + 1
                ):
                    compatible_kwargs["visible_words"] = args[-1]
                try:
                    signature.bind(*compatible_args, **compatible_kwargs)
                except TypeError:
                    target(*args)
                else:
                    target(*compatible_args, **compatible_kwargs)
            else:
                target(*args)
        else:
            target(*args, **kwargs)

    def chained(*args: object, **kwargs: object) -> None:
        debug_trace = getattr(self, "_debug_call_trace", None)
        record_invocation = getattr(
            debug_trace,
            "record_callback_invocation",
            None,
        )
        if callable(record_invocation):
            record_invocation(chained)
        invoke(callback, args, kwargs)
        if not same_callback:
            invoke(current, args, kwargs)

    chained._celune_callback_chain = (  # type: ignore[attr-defined]
        *chained_callbacks,
        callback,
    )
    setattr(self.celune, attribute, chained)


def _publish_webui_timed_update(self: _app.CeluneUI) -> None:
    """Publish the current TUI timing state through the CEDTS UI channel."""
    if self.celune is None:
        return

    try:
        from ..cedts.ui import ui_timed_update_channel
        from ..dataclasses.ui import UiTimedUpdate
    except ImportError:
        return

    sequence = getattr(self, "_webui_timed_update_sequence", 0) + 1
    self._webui_timed_update_sequence = sequence
    ui_timed_update_channel.publish(
        UiTimedUpdate(
            runtime_id=str(id(self.celune)),
            sequence=sequence,
            emitted_at=time.monotonic(),
            resource_page=self._resource_page,
            theme_name=self.active_theme_name,
            status_text=self._status_text,
            status_severity=self.status_severity,
            status_marquee_offset=self._status_marquee_offset,
        )
    )


def _bind_agent_events(self: _app.CeluneUI) -> None:
    """Subscribe the UI to typed agent and character lifecycle events."""
    self._unbind_agent_events()
    if self.celune is None:
        return
    dispatcher = getattr(self.celune, "_event_dispatcher", None)
    if dispatcher is None:
        return

    dispatcher.subscribe(
        "agent_task_state_changed",
        self._on_agent_task_state_changed,
        "CeluneUI",
    )
    dispatcher.subscribe(
        "agent_approval_requested",
        self._on_agent_approval_requested,
        "CeluneUI",
    )
    dispatcher.subscribe(
        "agent_choice_requested",
        self._on_agent_choice_requested,
        "CeluneUI",
    )
    dispatcher.subscribe(
        "agent_task_finished",
        self._on_agent_task_finished,
        "CeluneUI",
    )
    dispatcher.subscribe(
        "character_changed",
        self._on_character_bundle_changed,
        "CeluneUI",
    )
    dispatcher.subscribe(
        "character_loaded",
        self._on_character_bundle_changed,
        "CeluneUI",
    )
    dispatcher.subscribe(
        "character_unloaded",
        self._on_character_bundle_changed,
        "CeluneUI",
    )
    self._agent_event_dispatcher = dispatcher


def _unbind_agent_events(self: _app.CeluneUI) -> None:
    """Unsubscribe UI lifecycle callbacks before replacing or closing Celune."""
    dispatcher = self._agent_event_dispatcher
    if dispatcher is None:
        return

    dispatcher.unsubscribe(
        "agent_task_state_changed", self._on_agent_task_state_changed
    )
    dispatcher.unsubscribe(
        "agent_approval_requested", self._on_agent_approval_requested
    )
    dispatcher.unsubscribe("agent_choice_requested", self._on_agent_choice_requested)
    dispatcher.unsubscribe("agent_task_finished", self._on_agent_task_finished)
    dispatcher.unsubscribe("character_changed", self._on_character_bundle_changed)
    dispatcher.unsubscribe("character_loaded", self._on_character_bundle_changed)
    dispatcher.unsubscribe("character_unloaded", self._on_character_bundle_changed)
    self._agent_event_dispatcher = None


def _on_character_bundle_changed(
    self: _app.CeluneUI,
    _event: Union[
        _app.CharacterChangedEvent,
        _app.CharacterLoadedEvent,
        _app.CharacterUnloadedEvent,
    ],
) -> None:
    """Refresh the active pack's UI state after a voice-pack transition."""
    self._run_on_ui_thread(self._refresh_pack_state)


def _refresh_pack_state(self: _app.CeluneUI) -> None:
    """Apply the active pack palette and synchronize its voice-cycle state."""
    _configure_active_pack_theme(self)
    self._apply_theme(self.active_theme_name)

    celune = self.celune
    if celune is None:
        return

    voices = tuple(celune.voices)
    self.celune_styles = voices
    self.celune_voices = itertools.cycle(voices)
    current_voice = getattr(celune, "current_voice", None)
    if isinstance(current_voice, str) and current_voice in voices:
        self.style_index = voices.index(current_voice)
        if self.celune_ready:
            self.tts_voice_changed(current_voice)
    else:
        self.style_index = 0

    if self.celune_ready:
        self.change_voice_lock_state(
            locked=len(voices) < 2,
            can_open_menu=True,
        )


def _on_agent_task_state_changed(
    self: _app.CeluneUI,
    event: _app.AgentTaskStateChangedEvent,
) -> None:
    """Refresh the UI after a typed agent task transition."""
    self._agent_task_id = event.task_id
    self._run_on_ui_thread(self._refresh_agent_status)


def _on_agent_approval_requested(
    self: _app.CeluneUI,
    event: _app.AgentApprovalRequestedEvent,
) -> None:
    """Refresh the UI when a task pauses for approval."""
    self._agent_task_id = event.task_id
    self._run_on_ui_thread(self._refresh_agent_status)


def _on_agent_choice_requested(
    self: _app.CeluneUI,
    event: _app.AgentChoiceRequestedEvent,
) -> None:
    """Refresh the UI when a task pauses for a user choice."""
    self._agent_task_id = event.task_id
    self._run_on_ui_thread(self._refresh_agent_status)


def _on_agent_task_finished(
    self: _app.CeluneUI, event: _app.AgentTaskFinishedEvent
) -> None:
    """Refresh the UI once a task reaches its terminal lifecycle state."""
    celune = self.celune
    runtime = getattr(celune, "agent_runtime", None)
    active_task = runtime.get_active_task("default") if runtime is not None else None
    playback_done = getattr(celune, "playback_done", None)
    playback_done_check = getattr(playback_done, "is_set", None)
    if active_task is None and callable(playback_done_check) and playback_done_check():
        self._agent_task_id = None
        self._run_on_ui_thread(lambda: self.safe_status(_app.string("status.idle")))
        return
    self._agent_task_id = event.task_id
    self._run_on_ui_thread(self._refresh_agent_status)


def _agent_task_for_display(self: _app.CeluneUI) -> Optional[_app.AgentTask]:
    """Return the active or most recently evented task for status rendering."""
    celune = self.celune
    if celune is None:
        return None
    runtime = getattr(celune, "agent_runtime", None)
    if runtime is None:
        return None

    active_task = runtime.get_active_task("default")
    if active_task is not None:
        self._agent_task_id = active_task.task_id
        return active_task
    if self._agent_task_id is None:
        return None
    with contextlib.suppress(ValueError):
        return runtime.get_task(self._agent_task_id)
    return None


def _agent_status_text(
    task: Optional[_app.AgentTask],
    busy_components: tuple[_app.ComponentLockName, ...],
) -> Optional[str]:
    """Resolve one localized status message from typed task and lock state."""
    if busy_components:
        labels = ", ".join(
            _app.string(f"agent.component_{component.value}")
            for component in busy_components
        )
        return _app.string("agent.status.busy_components", components=labels)
    if task is None:
        return None
    if task.needs_context_compaction and task.state in {
        _app.AgentTaskState.PLANNING,
        _app.AgentTaskState.WORKING,
    }:
        return _app.string("agent.status.compacting")
    if task.state in {
        _app.AgentTaskState.WORKING,
        _app.AgentTaskState.PLANNING,
        _app.AgentTaskState.EXECUTING_TOOL,
        _app.AgentTaskState.RESPONDING,
    }:
        return _app.string(
            "agent.status.working",
            iteration=task.iterations,
            maximum=task.config.max_loops,
        )
    status_keys = {
        _app.AgentTaskState.QUEUED: "agent.status.queued",
        _app.AgentTaskState.IDLE: "agent.status.idle",
        _app.AgentTaskState.CLASSIFYING: "agent.status.classifying",
        _app.AgentTaskState.AWAITING_APPROVAL: "agent.status.awaiting_approval",
        _app.AgentTaskState.AWAITING_CHOICE: "agent.status.awaiting_choice",
        _app.AgentTaskState.PAUSED: "agent.status.paused",
        _app.AgentTaskState.INTERRUPTED: "agent.status.interrupted",
        _app.AgentTaskState.CANCELLING: "agent.status.cancelling",
        _app.AgentTaskState.COMPLETED: "agent.status.completed",
        _app.AgentTaskState.FAILED: "agent.status.failed",
        _app.AgentTaskState.CANCELLED: "agent.status.cancelled",
        _app.AgentTaskState.ABORTED: "agent.status.aborted",
    }
    key = status_keys.get(task.state)
    return _app.string(key) if key is not None else None


def _refresh_agent_status(self: _app.CeluneUI) -> None:
    """Project typed agent progress and component contention into the UI status."""
    celune = self.celune
    if celune is None or getattr(celune, "test_finished", False):
        return
    if getattr(celune, "cur_state", None) == "stopped":
        return

    task = self._agent_task_for_display()
    busy = getattr(celune, "last_component_busy", None)
    busy_components = tuple(getattr(busy, "components", ()))
    message = self._agent_status_text(task, busy_components)
    if message is None:
        return

    task_id = task.task_id if task is not None else ""
    task_state = task.state if task is not None else None
    iterations = task.iterations if task is not None else 0
    maximum = task.config.max_loops if task is not None else 0
    signature = (
        task_id,
        task_state.value if task_state is not None else "",
        str(iterations),
        str(maximum),
        *(component.value for component in busy_components),
        message,
    )
    self._agent_task_state = task_state
    self._agent_iterations = iterations
    self._agent_max_loops = maximum
    self._agent_busy_components = busy_components
    if self._agent_status_signature == signature:
        return
    self._agent_status_signature = signature
    self.safe_status(message, "warning" if busy_components else "info")


def _is_ui_test_mode(self: _app.CeluneUI) -> bool:
    """Return whether the attached runtime is the interactive fake-backend UI test mode."""
    if self.celune is None:
        return False

    backend_mode = getattr(self.celune, "backend_mode", None)
    if isinstance(backend_mode, str):
        return backend_mode == "ui_test"
    backend = getattr(self.celune, "backend", None)
    return bool(getattr(backend, "is_fake", False)) and "pytest" not in sys.modules


def _is_agent_test_mode(self: _app.CeluneUI) -> bool:
    """Return whether the attached runtime is the restricted agent test mode."""
    return bool(
        self.celune is not None
        and getattr(self.celune, "backend_mode", None) == "agent_test"
    )


def _finish_test_startup(
    self: _app.CeluneUI,
    success: bool,
    detail: Optional[str] = None,
) -> None:
    """Report explicit test-mode startup completion once to the runner."""
    callback = self._test_completion_callback
    if callback is None or self.celune is None:
        return
    try:
        callback(self.celune, success, detail)
    except Exception as error:
        self.safe_log(
            _app.format_error_message(
                _app.string("test.callback_failed"),
                error,
                _app.resolve_log_level(
                    getattr(self.celune, "log_level", None),
                    self._startup_log_level,
                ),
            ),
            "error",
        )
    self._run_on_ui_thread(self._apply_test_finished_state)


def _apply_test_finished_state(self: _app.CeluneUI) -> None:
    """Reconcile the visible UI with a completed explicit test."""
    celune = self.celune
    if celune is None or not getattr(celune, "test_finished", False):
        return

    self._hide_caption_widgets()
    self.change_input_state(locked=True)
    self.change_voice_lock_state(locked=True)

    voice = getattr(celune, "current_voice", None)
    if not isinstance(voice, str) or not voice:
        voices = getattr(celune, "voices", ())
        voice = voices[0] if voices else None
    if isinstance(voice, str) and voice:
        self.tts_voice_changed(voice)

    if self.input_box is not None:
        self.input_box.placeholder = _app.string("ui.stopped_placeholder")
    self.safe_status(_app.string("status.stopped"), "sleeping")
    self._refresh_logs()


def _refresh_status(self: _app.CeluneUI) -> None:
    """Refresh the status color for the active theme."""
    if self.status is None:
        return
    self.status.styles.color = self._severity_color(self.status_severity)


def _status_view_width(self: _app.CeluneUI) -> int:
    """Estimate how many status characters can fit without clipping."""
    if self.status is None:
        return 32

    size = getattr(self.status, "size", None)
    width = getattr(size, "width", 0) if size is not None else 0
    if isinstance(width, int) and width > 6:
        return max(8, width - 2)
    return 32


def _render_status_text(self: _app.CeluneUI) -> str:
    """Return the current status text, marqueeing when it exceeds the label width."""
    width = self._status_view_width()
    if len(self._status_text) <= width:
        self._status_marquee_offset = 0
        return _app.indent(self._status_text, spaces=2)

    loop = f"{self._status_text}{self._status_marquee_gap}"
    offset = self._status_marquee_offset % len(loop)
    window = (loop * 2)[offset : offset + width]
    return _app.indent(window, spaces=2)


def _update_status_label(self: _app.CeluneUI) -> None:
    """Push the current status text into the label."""
    if self.status is None:
        return
    self.status.update(self._render_status_text())
    self._refresh_status()


def on_resize(self: _app.CeluneUI, _event: _app.events.Resize) -> None:
    """Re-render width-sensitive widgets after the window size changes.

    Args:
        _event: Textual resize event that triggered the redraw.
    """
    if self.status is not None:
        self._update_status_label()
    if self.caption is not None and self._caption_active:

        def refresh_caption() -> None:
            if not self._caption_active or self.caption is None:
                return
            visible_words, _ = self._caption_words_for_progress(
                self._caption_progress,
                self._caption_visible_words,
            )
            rendered_text = " ".join(visible_words)
            if rendered_text != self._caption_rendered_text:
                self._caption_rendered_text = rendered_text
                self.caption.update(rendered_text)

        self.call_after_refresh(refresh_caption)


def _refresh_logs(self: _app.CeluneUI, *, recolor: bool = False) -> None:
    """Reconcile visible log entries with the retained UI log history.

    Args:
        recolor: Whether existing entries should be rebuilt with the active
            theme colors.
    """
    if self.logs is None:
        return

    if self.log_source == "CEDTS":
        with self._cedts_log_history_lock:
            history = tuple(self.cedts_log_history)
    else:
        with self._log_history_lock:
            history = tuple(self.log_history)

    if not recolor:
        if self._rendered_log_count > len(history):
            self.logs.clear()
            self._rendered_log_count = 0
        elif self._rendered_log_count == len(history):
            if not history or not getattr(self.logs, "_size_known", True):
                return
            if self.logs.lines:
                if self.logs.auto_scroll:
                    self.logs.scroll_end(
                        animate=False,
                        immediate=True,
                        force=True,
                    )
                return
            self.logs.clear()
            self._rendered_log_count = 0

        for message, severity in history[self._rendered_log_count :]:
            entry = (
                message.copy() if isinstance(message, _app.Text) else _app.Text(message)
            )
            self.logs.write_rich(
                entry,
                base_style=Style.parse(self._severity_color(severity)),
            )
            self._rendered_log_count += 1
        return

    scroll_offset = self.logs.scroll_offset
    auto_scroll = self.logs.auto_scroll
    self.logs.auto_scroll = False
    self.logs.clear()

    for message, severity in history:
        entry = message.copy() if isinstance(message, _app.Text) else _app.Text(message)
        self.logs.write_rich(
            entry,
            base_style=Style.parse(self._severity_color(severity)),
            scroll_end=False,
        )

    self.logs.auto_scroll = auto_scroll
    self.logs.scroll_to(
        scroll_offset.x,
        scroll_offset.y,
        animate=False,
        immediate=True,
        force=True,
    )
    self._rendered_log_count = len(history)


def action_toggle_log_source(self: _app.CeluneUI) -> None:
    """Switch the live log widget between Celune and CEDTS worker traffic."""
    self.log_source = "CEDTS" if self.log_source == "Celune" else "Celune"
    self._rendered_log_count = 0
    if self.logs is not None:
        self.logs.clear()
    self._refresh_logs()
    self.update_resources()


def _persist_log_entry(self: _app.CeluneUI, msg: str, severity: str) -> None:
    """Append one UI log entry to the persisted main-window log file."""
    with contextlib.suppress(OSError):
        if not self._log_file_initialized:
            self._log_file_path.write_text("", encoding="utf-8")
            self._log_file_initialized = True

        timestamp = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        with self._log_file_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{timestamp}] [{severity.upper()}] {msg}\n")


def _duplicate_terminal_fd(fileno: Callable[[], int]) -> Optional[int]:
    """Duplicate a terminal stream's file descriptor when it is available."""
    try:
        return os.dup(fileno())
    except (OSError, TypeError, ValueError):
        return None


def _prepare_terminal_output_stream(self: _app.CeluneUI) -> Optional[TextIOWrapper]:
    """Give Textual an independent terminal stream before stderr capture starts."""
    if os.name == "nt" or self._terminal_output_stream is not None:
        return self._terminal_output_stream

    original_stderr = sys.__stderr__
    if original_stderr is None:
        return None

    fileno = getattr(original_stderr, "fileno", None)
    if not callable(fileno):
        return None

    duplicated_fd = _duplicate_terminal_fd(cast(Callable[[], int], fileno))
    if duplicated_fd is None:
        return None
    output_fd = cast(int, duplicated_fd)  # type: ignore[redundant-cast]

    from ..utils import discard

    output_stream: Optional[TextIOWrapper] = None
    discard(output_stream)
    try:
        output_stream = os.fdopen(
            output_fd,
            "w",
            encoding=getattr(original_stderr, "encoding", None) or "utf-8",
            errors=getattr(original_stderr, "errors", None) or "replace",
            buffering=1,
        )
    except (OSError, TypeError, ValueError):
        with contextlib.suppress(OSError):
            os.close(output_fd)
        return None
    if output_stream is None:
        return None

    self._terminal_output_stream = output_stream
    sys.__stderr__ = output_stream
    return output_stream


def run(
    self: _app.CeluneUI,
    *,
    headless: bool = False,
    inline: bool = False,
    inline_no_clear: bool = False,
    mouse: bool = True,
    size: Optional[tuple[int, int]] = None,
    auto_pilot: Optional[_app.AutopilotCallbackType] = None,
    loop: Optional[asyncio.AbstractEventLoop] = None,
) -> Optional[_app.ReturnType]:
    """Run Textual with an output stream independent of low-level stderr capture.

    Args:
        headless: Whether to run without interactive terminal input.
        inline: Whether to use Textual's inline terminal mode.
        inline_no_clear: Whether inline mode should preserve existing terminal output.
        mouse: Whether mouse input should be enabled.
        size: Optional terminal size override.
        auto_pilot: Optional callback used to drive automated interaction.
        loop: Optional event loop used by the Textual application.

    Returns:
        Optional[_app.ReturnType]: The value produced by the Textual application, if any.
    """
    original_stderr = sys.__stderr__
    output_stream = self._prepare_terminal_output_stream()
    self._process_control_enabled = True

    try:
        return _app.App.run(
            self,
            headless=headless,
            inline=inline,
            inline_no_clear=inline_no_clear,
            mouse=mouse,
            size=size,
            auto_pilot=auto_pilot,
            loop=loop,
        )
    finally:
        self._process_control_enabled = False
        if output_stream is not None:
            sys.__stderr__ = original_stderr
            self._terminal_output_stream = None
            with contextlib.suppress(OSError, ValueError):
                output_stream.close()


def compose() -> Generator[_app.Widget, None, None]:
    """Define the UI.

    Yields:
        _app.Widget: A root widget in the interface.
    """
    with _app.Vertical(id="container"):
        with _app.Horizontal(id="header-container"):
            yield _app.Label("", classes="line")
            yield _app.Label("  ".join(_app.APP_NAME.upper()), id="header")
            yield _app.Label("", classes="line")
        logs = _app.RichLog(id="logs", wrap=True, markup=False)
        logs.tooltip = _app.string("ui.logs_tooltip")
        yield logs
        yield _app.Label("", id="caption", markup=False)
        with _app.Horizontal(id="progress-container"):
            progress = _app.ProgressBar(
                id="progress", show_percentage=False, show_eta=False, total=1
            )
            progress.tooltip = _app.string("ui.progress_tooltip")
            yield progress
            yield _app.ProgressLabel(widget_id="progress-label")
        with _app.Horizontal(id="controls"):
            yield _app.TextArea(
                id="input",
                placeholder=_app.string("ui.wait_placeholder"),
                tooltip=_app.string(
                    "ui.input_tooltip",
                    action="think about",
                ),
            )
            yield _app.VoiceButton(
                _app.string("ui.no_voice_set"),
                id="style",
                actions=_app.ButtonActions(press=False, hold=False),
                tooltip=_app.string("ui.voice_selector_tooltip"),
            )
            yield _app.Button(
                _app.string("ui.vc_mode_talk"),
                id="vc-mode",
                actions=_app.ButtonActions(press=False),
                tooltip=_app.string("ui.vc_mode_tooltip"),
            )
            yield _app.Button(
                _app.string("audition.enter"),
                id="audition-button",
                tooltip=_app.string("audition.enter_tooltip"),
            )
        with _app.Horizontal(id="bottom"):
            yield _app.Label("", id="status")
            resources = _app.Label("", id="resources")
            resources.tooltip = _app.string("ui.resources_tooltip")
            yield resources
    yield _app.CeluneLoadingScreen(widget_id="loading-overlay")
    yield CeluneToast()


def on_mount(self: _app.CeluneUI) -> None:
    """Prepare the UI and start deferred runtime initialization."""
    if os.name == "nt":
        self._install_windows_signal_handler()
        if self._process_control_enabled:

            def queue_control_request(action: _app.LifecycleAction) -> None:
                self.post_message(_app.LifecycleControlMessage(action))

            listener = _app.WindowsControlEventListener(queue_control_request)
            listener.start()
            self._control_event_listener = listener
    else:
        if _app.SIGTSTP is not None:
            signal.signal(_app.SIGTSTP, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        for signal_name in ("SIGUSR1", "SIGUSR2"):
            signum = getattr(signal, signal_name, None)
            if signum is not None:
                signal.signal(signum, self._signal_handler)

    self.set_interval(0.1, self._check_launcher_loss)
    self._debug_call_trace.sync_enabled()
    self.set_interval(1.0, self._debug_call_trace.sync_enabled)

    self._loading_screen = self.query_one("#loading-overlay", _app.CeluneLoadingScreen)
    self._loading_screen.set_startup_messages(self._startup_messages)
    self.logs = self.query_one("#logs", _app.RichLog)
    self.input_box = self.query_one("#input", _app.TextArea)
    self.input_box.tooltip = self._normal_input_tooltip()
    self.status = self.query_one("#status", _app.Label)
    self.resources = self.query_one("#resources", _app.Label)
    self.caption = self.query_one("#caption", _app.Label)
    self.style_button = self.query_one("#style", _app.VoiceButton)
    self.vc_mode_button = self.query_one("#vc-mode", _app.Button)
    self.progress_bar = self.query_one("#progress", _app.ProgressBar)
    self.progress_label = self.query_one("#progress-label", _app.ProgressLabel)
    self.header = self.query_one("#header", _app.Label)
    self.header_lines = tuple(
        cast(_app.Label, widget) for widget in self.query(".line")
    )
    self._refresh_logs()

    self.set_focus(None)
    self._prepare_loading_theme()
    self._show_loading_screen()
    if self._loading_screen is not None:
        self._loading_screen.set_status_message(_app.string("status.initializing"))
    self._status_text = _app.string("status.initializing")
    if self._startup_messages:
        terminal_status = self._startup_terminal_status_for(self._startup_messages[-1])
        if terminal_status is not None:
            self._pending_terminal_status_message = self._startup_messages[-1]
            self._set_terminal_status(*terminal_status)
        else:
            self._set_terminal_status(
                "initializing", _app.string("osc.action_starting")
            )
    else:
        self._set_terminal_status("initializing", _app.string("osc.action_starting"))
    if self._startup_loader is not None or self.celune is not None:
        if self._startup_loader is not None:
            self.call_after_refresh(self._start_deferred_runtime)
        else:
            self.attach_celune(self.celune)


def _start_deferred_runtime(self: _app.CeluneUI) -> None:
    """Start constructing Celune after the initial loading frame renders."""
    threading.Thread(
        target=self._load_deferred_runtime,
        name="celune-ui-runtime-startup",
        daemon=True,
    ).start()


def _startup_terminal_status_for(
    message: str,
) -> Optional[tuple[str, str]]:
    """Resolve a loading-screen diagnostic to its terminal title transition."""
    startup_actions = {
        _app.string("ui.startup_checking_dependencies"): (
            "initializing",
            _app.string("osc.action_checking_dependencies"),
        ),
        _app.string("ui.startup_loading_core"): (
            "initializing",
            _app.string("osc.action_loading_core"),
        ),
        _app.string("ui.startup_initializing_core"): (
            "initializing",
            _app.string("osc.action_initializing_core"),
        ),
    }
    return startup_actions.get(message)


def receive_startup_diagnostic(self: _app.CeluneUI, message: str) -> None:
    """Display one early startup diagnostic on the loading screen.

    Args:
        message: Diagnostic emitted while the runtime is being prepared.
    """
    self._startup_messages.append(message)
    terminal_status = self._startup_terminal_status_for(message)
    if terminal_status is not None:
        self._pending_terminal_status_message = message
        self._set_terminal_status(*terminal_status)

    def update() -> None:
        if self._loading_screen is not None:
            self._loading_screen.append_startup_message(message)

    self._run_on_ui_thread(update)


def _emit_startup_diagnostic(self: _app.CeluneUI, message: str) -> None:
    """Display a verbose diagnostic for a stage of deferred startup.

    Args:
        message: Diagnostic text describing the current startup stage.
    """
    terminal_status = self._startup_terminal_status_for(message)
    if terminal_status is not None:
        self._pending_terminal_status_message = message
        self._set_terminal_status(*terminal_status)
    if self._startup_log_level != "info":
        self.receive_startup_diagnostic(message)


def _load_deferred_runtime(self: _app.CeluneUI) -> None:
    """Construct the engine and load optional UI integrations off the UI thread."""
    if self._startup_loader is None and self.celune is None:
        return
    try:
        celune = self.celune
        if self._startup_loader is not None:
            celune = self._startup_loader()
        _app.ensure_ui_runtime_dependencies()
    except BaseException as exc:
        with contextlib.suppress(RuntimeError):
            self.call_from_thread(self._handle_deferred_runtime_error, exc)
        return
    if celune is not None:
        try:
            self.call_from_thread(self.attach_celune, celune)
        except RuntimeError:
            with contextlib.suppress(Exception):
                celune.close()


def _handle_deferred_runtime_error(self: _app.CeluneUI, error: BaseException) -> None:
    """Show a deferred startup failure without tearing down the UI.

    Args:
        error: Exception raised while constructing the deferred runtime.
    """
    missing_dependency = isinstance(error, ModuleNotFoundError) or (
        isinstance(error, SystemExit)
        and error.code == _app.ExitCodes.EXIT_MISSING_DEPENDENCIES.value
    )
    self.cur_state = "error"
    self._startup_error_exit_code = (
        _app.ExitCodes.EXIT_MISSING_DEPENDENCIES.value
        if missing_dependency
        else _app.ExitCodes.EXIT_FAILURE.value
    )
    self._fatal_error_active = True
    self._ensure_startup_error_themes_registered()
    self.theme = self._runtime_theme_name()
    self.refresh_css(animate=False)
    if isinstance(error, ModuleNotFoundError) and error.name is not None:
        failure_status = _app.string("status.missing_dependency")
        terminal_action = _app.string("osc.action_missing_dependency")
    else:
        failure_status = _app.string("status.early_initialization_failed")
        terminal_action = _app.string("osc.action_early_initialization_failed")
    self._terminal_status = (
        _app.APP_NAME,
        _app.string("osc.state_error"),
        terminal_action,
    )
    self._terminal_status_message = failure_status
    self._terminal_program_state = "error"
    self._write_terminal_title(self._terminal_status)
    message = _app.format_error_message(
        _app.tagged_string("ui.init_error", "INIT ERROR"),
        error,
        self._startup_log_level,
    )
    self._show_loading_error(
        message,
        status_message=_app.string("status.early_initialization_failed"),
        footer_message=failure_status,
        help_message=(self._startup_dependency_help if missing_dependency else None),
    )


def attach_celune(self: _app.CeluneUI, celune: _app.Celune) -> None:
    """Attach the constructed engine and begin its normal initialization."""
    if threading.current_thread() is not threading.main_thread():
        self.call_from_thread(self.attach_celune, celune)
        return
    if self.cur_state == "exiting":
        celune.close()
        return

    ui_test_mode = getattr(celune, "backend_mode", None) == "ui_test"
    if not ui_test_mode and (_app.default_loader is None or _app.ui_resources is None):
        _app.ensure_ui_runtime_dependencies()
    if not ui_test_mode:
        self._log_file_path = _app.main_window_log_path(create_parent=True)
    self._unbind_agent_events()
    self.celune = celune
    self._bind_runtime_callbacks()
    self._bind_agent_events()
    self.prepare_theme()
    self._wrap_runtime_fatal_glow()
    configured_theme = os.getenv("CELUNE_THEME") or self.celune.config.get(
        "theme", "dark"
    )
    if self.active_theme_name == "celune" and configured_theme not in {
        "dark",
        "light",
    }:
        self.safe_log(_app.string("ui.invalid_theme_defaulting_dark"), "warning")
    self._refresh_theme_text()
    self.refresh_vc_controls()
    if not getattr(self.celune.backend, "is_fake", False) or "pytest" in sys.modules:
        self._enable_runtime_log_capture()
    if ui_test_mode:
        self._enable_loading_ui_reveal()
        self.call_after_refresh(self.start_background_init)
        return

    resources = _app.ui_resources
    if resources is None:
        return
    resources.prime_usage()
    resources.start_gpu_usage_worker()
    if not self._runtime_intervals_started:
        self.set_interval(_app.FOOTER_ROTATE_SECONDS, self.advance_resources)
        self._status_marquee_timer = self.set_interval(
            0.18, self._advance_status_marquee
        )
        self._runtime_intervals_started = True
    self.update_resources()
    self._enable_loading_ui_reveal()
    self.call_after_refresh(self.start_background_init)


def _check_launcher_loss(self: _app.CeluneUI) -> None:
    """Run the normal UI shutdown path after the launcher disconnects."""
    if _app.launcher_loss_requested() and self.cur_state != "exiting":
        self._graceful_exit()


def update_resources(self: _app.CeluneUI) -> None:
    """Refresh the currently selected resource footer page."""
    if self.cur_state == "exiting" or self.resources is None or self.celune is None:
        return
    resources = _app.ui_resources
    if resources is None:
        return

    def update() -> None:
        pages = resources.resource_pages(self.celune, self.active_theme_name)
        if self._resource_page < len(pages):
            text = pages[self._resource_page]
        else:
            source = "CEDTS" if self.log_source == "Celune" else "Celune"
            text = _app.string("ui.log_source_hint", source=source)

        self.resources.update(_app.indent(text, spaces=2, direction="right"))

    self._run_on_ui_thread(update)


def _write_terminal_escape(self: _app.CeluneUI, escape: str) -> None:
    """Write one ANSI escape sequence to the real terminal when available."""
    if self._log_stdout is not None:
        self._log_stdout.ansi(escape)
        return

    if self._old_stdout is not None:
        self._old_stdout.write(escape)
        self._old_stdout.flush()


def _write_terminal_title(
    self: _app.CeluneUI,
    status: tuple[str, str, str],
    *,
    program_state: Optional[str] = None,
    message: Optional[str] = None,
) -> None:
    """Write the title and structured program status to the real terminal."""
    if message is None:
        message = (
            self._terminal_status_message
            if status == getattr(self, "_terminal_status", None)
            else status[2]
        )
    if program_state is None and status == getattr(self, "_terminal_status", None):
        program_state = self._terminal_program_state
    escape = _app.terminal_status_escape(
        status,
        program_state=program_state,
        message=message,
    )
    if self._log_stdout is not None:
        self._log_stdout.ansi(escape)
        return

    if self._old_stdout is not None:
        self._old_stdout.write(escape)
        self._old_stdout.flush()


def _set_terminal_status(self: _app.CeluneUI, state: str, action: str) -> None:
    """Publish a stable state, action, and current status to the terminal."""
    status = (_app.APP_NAME, _app.string(f"osc.state_{state}"), action)
    message = getattr(self, "_pending_terminal_status_message", None)
    self._pending_terminal_status_message = None
    if message is None:
        message = action
    if (
        getattr(self, "_terminal_status", None) == status
        and getattr(self, "_terminal_status_message", None) == message
        and getattr(self, "_terminal_program_state", None) == state
    ):
        return

    self._terminal_status = status
    self._terminal_status_message = message
    self._terminal_program_state = state

    def update() -> None:
        if _app.supports_ansi(self._old_stdout):
            self._write_terminal_title(
                status,
                program_state=state,
                message=message,
            )

    self._run_on_ui_thread(update)


def _terminal_status_for(
    self: _app.CeluneUI, msg: str, severity: str
) -> tuple[str, str]:
    """Resolve the terminal glossary state and action for one UI status."""
    from ..core.listening import voice_session_display_name

    listening_status = _app.string(
        "ui.voice_session_listening",
        wake_word=(
            voice_session_display_name(self.celune)
            if self.celune is not None
            else "Cel"
        ),
    )
    status_actions = {
        _app.string("status.api_starting"): (
            "initializing",
            _app.string("osc.action_starting"),
        ),
        _app.string("status.could_not_continue"): (
            "error",
            _app.string("osc.action_failed"),
        ),
        _app.string("status.could_not_reload"): (
            "error",
            _app.string("osc.action_failed"),
        ),
        _app.string("status.could_not_start"): (
            "error",
            _app.string("osc.action_failed"),
        ),
        _app.string("status.could_not_wake"): (
            "error",
            _app.string("osc.action_failed"),
        ),
        _app.string("status.downloading_audio"): (
            "speaking",
            _app.string("osc.action_downloading"),
        ),
        _app.string("status.early_initialization_failed"): (
            "error",
            _app.string("osc.action_early_initialization_failed"),
        ),
        _app.string("status.failed_to_start"): (
            "error",
            _app.string("osc.action_failed"),
        ),
        _app.string("status.generating"): (
            "speaking",
            _app.string("osc.action_generating_audio"),
        ),
        _app.string("status.idle"): ("ready", _app.string("osc.action_idle")),
        _app.string("ui.idle_status"): ("ready", _app.string("osc.action_idle")),
        _app.string("status.initializing"): (
            "initializing",
            _app.string("osc.action_starting"),
        ),
        _app.string("status.missing_dependency"): (
            "error",
            _app.string("osc.action_missing_dependency"),
        ),
        _app.string("status.normalizing"): (
            "thinking",
            _app.string("osc.action_normalizing"),
        ),
        _app.string("status.reloading"): (
            "reloading",
            _app.string("osc.action_reloading"),
        ),
        _app.string("status.reloading_backend"): (
            "reloading",
            _app.string("osc.action_loading_backend"),
        ),
        _app.string("status.reloading_character"): (
            "reloading",
            _app.string("osc.action_loading_voice"),
        ),
        _app.string("status.restoring_backend"): (
            "reloading",
            _app.string("osc.action_restoring"),
        ),
        _app.string("status.sleeping"): ("sleeping", _app.string("osc.action_idle")),
        _app.string("ui.sleeping_status"): ("sleeping", _app.string("osc.action_idle")),
        listening_status: (
            "listening",
            _app.string("osc.action_listening_microphone"),
        ),
        _app.string("ui.voice_session_starting"): (
            "initializing",
            _app.string("osc.action_starting"),
        ),
        _app.string("ui.voice_session_stopping"): (
            "initializing",
            _app.string("osc.action_stopped"),
        ),
        _app.string("status.speaking"): (
            "speaking",
            _app.string("osc.action_playing_audio"),
        ),
        _app.string("status.stopped"): ("stopped", _app.string("osc.action_stopped")),
        _app.string("status.thinking"): (
            "thinking",
            _app.string("osc.action_thinking"),
        ),
        _app.string("status.waiting_for_model"): (
            "initializing",
            _app.string("osc.action_waiting_for_model"),
        ),
        _app.string("status.waking_up"): (
            "initializing",
            _app.string("osc.action_waking_up"),
        ),
        _app.string("status.warming_up"): (
            "initializing",
            _app.string("osc.action_warming_up"),
        ),
    }
    if severity == "error":
        if msg in status_actions:
            return status_actions[msg]
        return "error", _app.string("osc.action_error")
    if severity == "warning":
        return "warning", _app.string("osc.action_warning")

    persona_recording_active = self.persona_recording_active()
    if persona_recording_active or self.vc_recording_active():
        if (
            persona_recording_active
            and self.celune is not None
            and self.celune.persona_recording_stopping
        ):
            return "recording", _app.string("osc.action_transcribing_speech")
        return "recording", _app.string("osc.action_listening_microphone")

    if (
        self.celune is not None
        and getattr(self.celune, "voice_session_active", False)
        and getattr(self.celune, "cur_state", "idle") == "idle"
        and msg == _app.string("ui.persona_transcribing")
    ):
        return "recording", _app.string("osc.action_transcribing_speech")

    runtime_state = getattr(self.celune, "cur_state", "idle")
    if runtime_state == "stopped":
        return "stopped", _app.string("osc.action_stopped")
    if msg in status_actions:
        return status_actions[msg]
    if msg.startswith(_app.string("pipeline.playing_label", label="")):
        return "speaking", _app.string("osc.action_playing_audio")
    if msg.startswith(_app.string("pipeline.revoicing_label", label="")):
        return "speaking", _app.string("osc.action_playing_audio")
    if not self.celune_ready:
        return "initializing", _app.string("osc.action_loading_voice_pack")

    if self._agent_task_state in _app.AGENT_AWAITING_STATES:
        return "awaiting", msg
    if self._agent_task_state in _app.AGENT_PAUSED_STATES:
        return "paused", msg
    if self._agent_task_state in _app.AGENT_ACTIVE_STATES:
        return "thinking", msg
    state_actions = {
        "idle": ("ready", _app.string("osc.action_idle")),
        "thinking": ("thinking", _app.string("osc.action_thinking")),
        "generating": ("speaking", _app.string("osc.action_generating_audio")),
        "speaking": ("speaking", _app.string("osc.action_playing_audio")),
        "sleeping": ("sleeping", _app.string("osc.action_idle")),
        "stopped": ("stopped", _app.string("osc.action_stopped")),
        "waking": ("initializing", _app.string("osc.action_waking_up")),
        "reloading": ("reloading", _app.string("osc.action_reloading")),
        "error": ("error", _app.string("osc.action_error")),
        "restarting": ("restarting", _app.string("osc.action_restarting")),
    }
    return state_actions.get(
        runtime_state,
        ("ready", _app.string("osc.action_idle")),
    )


def _redirect_dunder_stdio(self: _app.CeluneUI) -> None:
    """Redirect ``sys.__stdout__`` and ``sys.__stderr__`` when possible."""
    if self._original_dunder_stdout is None:
        self._original_dunder_stdout = sys.__stdout__
    if self._original_dunder_stderr is None:
        self._original_dunder_stderr = sys.__stderr__

    if self._log_stdout is not None:
        sys.__stdout__ = self._log_stdout
    if self._log_stderr is not None:
        sys.__stderr__ = self._log_stderr


def _restore_dunder_stdio(self: _app.CeluneUI) -> None:
    """Restore ``sys.__stdout__`` and ``sys.__stderr__`` after capture ends."""
    if self._original_dunder_stdout is not None:
        sys.__stdout__ = self._original_dunder_stdout
    if self._original_dunder_stderr is not None:
        sys.__stderr__ = self._original_dunder_stderr

    self._original_dunder_stdout = None
    self._original_dunder_stderr = None


def _install_low_level_stderr_capture(self: _app.CeluneUI) -> None:
    """Capture writes that bypass Python and go straight to stderr."""
    from ..utils import available

    if self._stderr_forward_thread is not None:
        return

    stderr_stream = self._old_stderr
    if stderr_stream is None or not available("fileno", obj=stderr_stream):
        return

    original_fd_dup: Optional[int] = None
    pipe_read_fd: Optional[int] = None
    pipe_write_fd: Optional[int] = None

    try:
        stderr_fd = stderr_stream.fileno()
        if not isinstance(stderr_fd, int):
            return
        original_fd_dup = os.dup(stderr_fd)
        pipe_read_fd, pipe_write_fd = os.pipe()
        os.dup2(pipe_write_fd, stderr_fd)
    except (AttributeError, OSError, TypeError, ValueError):
        with contextlib.suppress(OSError):
            if original_fd_dup is not None:
                os.close(original_fd_dup)
        with contextlib.suppress(OSError):
            if pipe_read_fd is not None:
                os.close(pipe_read_fd)
        with contextlib.suppress(OSError):
            if pipe_write_fd is not None:
                os.close(pipe_write_fd)
        return

    self._stderr_original_fd_dup = original_fd_dup
    self._stderr_pipe_read_fd = pipe_read_fd
    self._stderr_pipe_write_fd = pipe_write_fd

    forward_thread = threading.Thread(
        target=self._forward_low_level_stderr,
        name="celune-stderr-capture",
        daemon=True,
    )
    self._stderr_forward_thread = forward_thread
    forward_thread.start()


def _is_textual_terminal_frame(payload: bytes) -> bool:
    """Return whether bytes contain a Textual synchronized terminal frame."""
    return b"\x1b[?2026h" in payload or b"\x1b[?2026l" in payload


def _forward_low_level_stderr(self: _app.CeluneUI) -> None:
    """Forward low-level stderr bytes back to the terminal and UI log."""
    read_fd = self._stderr_pipe_read_fd
    original_fd_dup = self._stderr_original_fd_dup
    redirect = self._log_stderr

    if read_fd is None or original_fd_dup is None or redirect is None:
        return

    encoding = getattr(self._old_stderr, "encoding", None) or "utf-8"
    errors = getattr(self._old_stderr, "errors", None) or "replace"

    while True:
        try:
            payload = os.read(read_fd, 4096)
        except OSError:
            break

        if not payload:
            break

        if self._is_textual_terminal_frame(payload):
            try:
                os.write(original_fd_dup, payload)
            except OSError:
                break
            continue

        redirect.write(payload.decode(encoding, errors=errors))

    redirect.flush()


def _remove_low_level_stderr_capture(self: _app.CeluneUI) -> None:
    """Restore stderr after low-level capture was installed."""
    from ..utils import available

    stderr_stream = self._old_stderr
    original_fd_dup = self._stderr_original_fd_dup
    pipe_write_fd = self._stderr_pipe_write_fd
    pipe_read_fd = self._stderr_pipe_read_fd

    if (
        stderr_stream is not None
        and available("fileno", obj=stderr_stream)
        and original_fd_dup is not None
    ):
        with contextlib.suppress(OSError, ValueError):
            stderr_stream.flush()
        with contextlib.suppress(OSError, ValueError):
            os.dup2(original_fd_dup, stderr_stream.fileno())

    if pipe_write_fd is not None:
        with contextlib.suppress(OSError):
            os.close(pipe_write_fd)
    if pipe_read_fd is not None:
        with contextlib.suppress(OSError):
            os.close(pipe_read_fd)
    if original_fd_dup is not None:
        with contextlib.suppress(OSError):
            os.close(original_fd_dup)

    self._stderr_pipe_read_fd = None
    self._stderr_pipe_write_fd = None
    self._stderr_original_fd_dup = None
    self._stderr_forward_thread = None


def _remove_runtime_log_redirects(self: _app.CeluneUI) -> None:
    """Restore Python logging dispatch after UI shutdown."""
    capture_state = self._log_capture_state
    handler = capture_state.runtime_redirect_handler
    original_call_handlers = capture_state.runtime_redirect_original_call_handlers
    if handler is not None and original_call_handlers is not None:
        # The saved function is a class method descriptor that typeshed models narrowly.
        logging.Logger.callHandlers = cast(Any, original_call_handlers)
        logging.lastResort = capture_state.runtime_redirect_original_last_resort
        if capture_state.runtime_redirect_original_raise_exceptions is not None:
            logging.raiseExceptions = (
                capture_state.runtime_redirect_original_raise_exceptions
            )
        handler.close()

    if self._warnings_capture_enabled:
        logging.captureWarnings(False)
        self._warnings_capture_enabled = False

    capture_state.runtime_redirect_handler = None
    capture_state.runtime_redirect_original_call_handlers = None
    capture_state.runtime_redirect_original_last_resort = None
    capture_state.runtime_redirect_original_raise_exceptions = None


def advance_resources(self: _app.CeluneUI) -> None:
    """Advance the resource footer to the next page and refresh it."""
    if self.cur_state == "exiting" or self.resources is None:
        return
    resources = _app.ui_resources
    if resources is None or self.celune is None:
        return

    self._resource_page = (self._resource_page + 1) % (
        len(resources.resource_pages(self.celune, self.active_theme_name)) + 1
    )
    self.update_resources()
    self._publish_webui_timed_update()


def _cancel_sleep_timer(self: _app.CeluneUI) -> None:
    """Cancel a pending automatic sleep transition."""
    if threading.current_thread() is not threading.main_thread():
        self._run_on_ui_thread(self._cancel_sleep_timer)
        return

    if self._sleep_timer is not None:
        self._sleep_timer.stop()
        self._sleep_timer = None


def _schedule_sleep_timer(self: _app.CeluneUI) -> None:
    """Schedule automatic sleep after the configured idle timeout."""
    from ..utils import available

    if threading.current_thread() is not threading.main_thread():
        self._run_on_ui_thread(self._schedule_sleep_timer)
        return

    self._cancel_sleep_timer()
    if (
        self.cur_state == "exiting"
        or not self.celune_ready
        or not available("sleep_enabled", obj=self.celune)
        or not self.celune.sleep_enabled()
        or self.celune.sleeping
        or self.celune.is_in_tutorial
    ):
        return

    self._sleep_timer = self.set_timer(
        self.celune.sleep_timeout_seconds(),
        self._enter_sleep_mode,
    )


def _enter_sleep_mode(self: _app.CeluneUI) -> None:
    """Put the app to sleep from the UI idle timer."""
    self._sleep_timer = None
    if self.cur_state == "exiting" or self.celune is None:
        return

    self.enter_sleep_mode()


def start_background_init(self: _app.CeluneUI) -> None:
    """Run the initialization function."""
    self._show_loading_screen()
    self.load_tts()


def _show_loading_screen(self: _app.CeluneUI) -> None:
    """Reveal the startup overlay already mounted above the main UI."""
    if self._loading_screen is None:
        return
    try:
        main_container = self.query_one("#container", _app.Vertical)
    except (_app.NoMatches, _app.ScreenStackError):
        main_container = None
    if main_container is not None:
        main_container.styles.opacity = 0.0
        main_container.display = False
    self._loading_screen.styles.opacity = 1.0
    self._loading_screen.display = True


def _enable_loading_ui_reveal(self: _app.CeluneUI) -> None:
    """Enable early UI reveal after the core and runtime reporting are attached."""
    if self._loading_screen is None:
        return
    self._loading_ui_reveal_available = True
    self._loading_screen.set_reveal_available(True)


def _update_loading_log(self: _app.CeluneUI, message: str) -> None:
    """Forward one useful startup log line to the loading screen.

    Args:
        message: Non-verbose, non-debug log message to display.
    """
    if self._loading_screen is not None:
        self._loading_screen.set_latest_log_message(message)


def _show_loading_error(
    self: _app.CeluneUI,
    message: str,
    *,
    status_message: Optional[str] = None,
    footer_message: Optional[str] = None,
    help_message: Optional[str] = None,
) -> None:
    """Keep the loading screen visible while showing an initialization error.

    Args:
        message: Initialization error to display.
        status_message: Optional replacement for the failure heading.
        footer_message: Optional status to show in the lower-left footer.
        help_message: Optional recovery steps to show below the failure message.
    """

    def update() -> None:
        if self._loading_screen is not None:
            if self._loading_ui_revealed:
                if self._latest_startup_error != message:
                    self.safe_log(message, "error")
                return
            self._loading_screen.show_error(
                _app.concise_error_message(message),
                status_message=status_message,
                footer_message=footer_message,
                help_message=help_message,
            )

    self._run_on_ui_thread(update)


def _reveal_main_ui(
    self: _app.CeluneUI,
    on_complete: Optional[Callable[[], None]] = None,
) -> None:
    """Hide the loading overlay early and reveal the initialized interface.

    Args:
        on_complete: Optional callback after the main interface is visible.
    """
    if not self._loading_ui_reveal_available or self._loading_ui_revealed:
        if on_complete is not None:
            self.call_after_refresh(on_complete)
        return
    if not self.celune_ready:
        self.change_input_state(locked=True)
        self.change_voice_lock_state(locked=True)
    self._dismiss_loading_screen(early=True, on_complete=on_complete)


def _dismiss_loading_screen(
    self: _app.CeluneUI,
    *,
    early: bool = False,
    on_complete: Optional[Callable[[], None]] = None,
) -> None:
    """Fade out and remove the startup overlay.

    Args:
        early: Whether the user requested the reveal before startup completed.
        on_complete: Optional callback after the loading overlay is dismissed.
    """
    if self._loading_ui_revealed and not early:
        return
    if early:
        self._loading_ui_revealed = True
    self._loading_ui_reveal_available = False
    if self._loading_screen is not None:
        self._loading_screen.set_reveal_available(False)

    def dismiss() -> None:
        overlay = self._loading_screen
        if overlay is None:
            if on_complete is not None:
                on_complete()
            return
        main_container: Optional[_app.Vertical] = None

        def reveal_main_ui() -> None:
            nonlocal main_container
            if self._loading_screen is not overlay:
                return
            try:
                main_container = self.query_one("#container", _app.Vertical)
            except (_app.NoMatches, _app.ScreenStackError):
                self.call_after_refresh(fade_overlay)
                return
            main_container.styles.opacity = 0.0
            main_container.display = True
            main_container.refresh(layout=True, repaint=True)
            self.refresh(layout=True, repaint=True)
            self.call_after_refresh(fade_overlay)

        def show_main_ui() -> None:
            if self._loading_screen is not overlay:
                return
            overlay.display = False
            if main_container is not None:
                if on_complete is None:
                    self._animate_opacity(
                        main_container,
                        1.0,
                        duration=_app.MAIN_UI_FADE_SECONDS,
                    )
                else:
                    self._animate_opacity(
                        main_container,
                        1.0,
                        on_complete=on_complete,
                        duration=_app.MAIN_UI_FADE_SECONDS,
                    )
            elif on_complete is not None:
                on_complete()
            self.call_after_refresh(self._refresh_logs)

        def fade_overlay() -> None:
            if self._loading_screen is not overlay:
                return
            overlay.animate(
                "opacity",
                0.0,
                duration=_app.LOADING_FADE_SECONDS,
                easing="out_cubic",
                on_complete=show_main_ui,
            )

        self.call_after_refresh(reveal_main_ui)

    self._run_on_ui_thread(dismiss)


def _caption_words_for_progress(
    self: _app.CeluneUI,
    fraction: float,
    visible_words: Optional[int] = None,
) -> tuple[tuple[str, ...], int]:
    """Return the visible caption window and total revealed word count."""
    if visible_words is not None:
        revealed_words = min(
            len(self._caption_words),
            max(self._caption_visible_words, visible_words),
        )
    else:
        revealed_words = min(
            len(self._caption_words),
            math.ceil(fraction * len(self._caption_words)),
        )
        revealed_words = max(self._caption_visible_words, revealed_words)

    caption_width = 0
    if self.caption is not None:
        widget_size = getattr(self.caption, "size", None)
        caption_width = int(getattr(widget_size, "width", 0))

    visible_caption = _fit_caption_words(
        self._caption_words[:revealed_words],
        caption_width,
    )
    return visible_caption, revealed_words


def _fit_caption_words(words: tuple[str, ...], width: int) -> tuple[str, ...]:
    """Keep the longest newest word sequence that fits the caption line."""
    if width <= 0:
        return words

    visible_reversed: list[str] = []
    used_width = 0
    for word in reversed(words):
        word_width = cell_len(word)
        separator_width = 1 if visible_reversed else 0
        if used_width + separator_width + word_width > width:
            break
        visible_reversed.append(word)
        used_width += separator_width + word_width

    if visible_reversed:
        return tuple(reversed(visible_reversed))
    if not words:
        return ()

    newest_word = words[-1]
    suffix = ""
    for character in reversed(newest_word):
        candidate = character + suffix
        if cell_len(candidate) > width:
            break
        suffix = candidate
    return (suffix or newest_word,)


def safe_progress(
    self: _app.CeluneUI, progress: Optional[float], total: Optional[float] = None
) -> None:
    """Update current progress.

    Args:
        progress: Current progress, or ``None`` for an indeterminate bar.
        total: Total progress, or ``None`` for an indeterminate bar.
    """
    if self.cur_state == "exiting":
        return

    if self.progress_bar is None:
        return

    def update() -> None:
        celune = self.celune
        idle_after_startup = (
            progress is None
            and total is None
            and self.celune_ready
            and self.cur_state not in {"error", "exiting"}
            and celune is not None
            and getattr(celune, "cur_state", None) == "idle"
            and not getattr(celune, "persona_loading", False)
        )
        resolved_progress = 1 if idle_after_startup else progress
        resolved_total = 1 if idle_after_startup else total
        self.progress_bar.update(
            total=resolved_total,
            progress=0 if resolved_progress is None else resolved_progress,
        )
        if self.progress_label is not None:
            audio_playing = (
                celune is not None and getattr(celune, "cur_state", None) == "speaking"
            )
            self.progress_label.set_progress(
                resolved_progress,
                resolved_total,
                audio_playing=audio_playing,
                sample_rate=_app.BASE_SR,
            )
            if self._caption_active:
                self.progress_label.display = False
        if not self._caption_active and not self._caption_transitioning:
            self._restore_progress_bar()

    self._run_on_ui_thread(update)


def _set_progress_row_display(self: _app.CeluneUI, visible: bool) -> None:
    """Show or hide the progress row that contains the bar and readout."""
    if self.progress_bar is None:
        return
    progress_row = getattr(self.progress_bar, "parent", None)
    if progress_row is not None:
        progress_row.display = visible


def _restore_progress_bar(self: _app.CeluneUI, *, force: bool = False) -> None:
    """Restore the progress row and bar after a transient caption state."""
    if (
        self.progress_bar is None
        or self._caption_active
        or (self._caption_transitioning and not force)
    ):
        return
    self._set_progress_row_display(True)
    self.progress_bar.display = True
    self.progress_bar.styles.opacity = 1.0


class RuntimeHooks:
    """Expose explicit Textual hooks for the owning UI subsystem."""

    @staticmethod
    def _agent_status_text(
        task: Optional[_app.AgentTask],
        busy_components: tuple[_app.ComponentLockName, ...],
    ) -> Optional[str]:
        """Delegate to the runtime implementation."""
        return _agent_status_text(task, busy_components)

    def _agent_task_for_display(self) -> Optional[_app.AgentTask]:
        """Delegate to the runtime implementation."""
        return _agent_task_for_display(cast(_app.CeluneUI, self))

    def _apply_test_finished_state(self) -> None:
        """Delegate to the runtime implementation."""
        return _apply_test_finished_state(cast(_app.CeluneUI, self))

    def _apply_theme(self, theme_name: str) -> None:
        """Delegate to the runtime implementation."""
        return _apply_theme(cast(_app.CeluneUI, self), theme_name)

    def _bind_agent_events(self) -> None:
        """Delegate to the runtime implementation."""
        return _bind_agent_events(cast(_app.CeluneUI, self))

    def _bind_runtime_callbacks(self) -> None:
        """Delegate to the runtime implementation."""
        return _bind_runtime_callbacks(cast(_app.CeluneUI, self))

    def _cancel_sleep_timer(self) -> None:
        """Delegate to the runtime implementation."""
        return _cancel_sleep_timer(cast(_app.CeluneUI, self))

    def _caption_words_for_progress(
        self, fraction: float, visible_words: Optional[int] = None
    ) -> tuple[tuple[str, ...], int]:
        """Delegate to the runtime implementation."""
        return _caption_words_for_progress(
            cast(_app.CeluneUI, self), fraction, visible_words
        )

    def _chain_runtime_callback(
        self, attribute: str, callback: Callable[..., None]
    ) -> None:
        """Delegate to the runtime implementation."""
        return _chain_runtime_callback(cast(_app.CeluneUI, self), attribute, callback)

    def _check_launcher_loss(self) -> None:
        """Delegate to the runtime implementation."""
        return _check_launcher_loss(cast(_app.CeluneUI, self))

    def _clear_border_pulses(self) -> None:
        """Delegate to the runtime implementation."""
        return _clear_border_pulses(cast(_app.CeluneUI, self))

    def _dismiss_loading_screen(
        self,
        *,
        early: bool = False,
        on_complete: Optional[Callable[[], None]] = None,
    ) -> None:
        """Delegate to the runtime implementation."""
        return _dismiss_loading_screen(
            cast(_app.CeluneUI, self), early=early, on_complete=on_complete
        )

    def _emit_startup_diagnostic(self, message: str) -> None:
        """Delegate to the runtime implementation."""
        return _emit_startup_diagnostic(cast(_app.CeluneUI, self), message)

    def _enable_loading_ui_reveal(self) -> None:
        """Delegate to the runtime implementation."""
        return _enable_loading_ui_reveal(cast(_app.CeluneUI, self))

    def _ensure_startup_error_themes_registered(self) -> None:
        """Delegate to the runtime implementation."""
        return _ensure_startup_error_themes_registered(cast(_app.CeluneUI, self))

    def _ensure_themes_registered(self) -> None:
        """Delegate to the runtime implementation."""
        return _ensure_themes_registered(cast(_app.CeluneUI, self))

    def _enter_sleep_mode(self) -> None:
        """Delegate to the runtime implementation."""
        return _enter_sleep_mode(cast(_app.CeluneUI, self))

    def _finish_test_startup(self, success: bool, detail: Optional[str] = None) -> None:
        """Delegate to the runtime implementation."""
        return _finish_test_startup(cast(_app.CeluneUI, self), success, detail)

    def _forward_low_level_stderr(self) -> None:
        """Delegate to the runtime implementation."""
        return _forward_low_level_stderr(cast(_app.CeluneUI, self))

    def _handle_deferred_runtime_error(self, error: BaseException) -> None:
        """Delegate to the runtime implementation."""
        return _handle_deferred_runtime_error(cast(_app.CeluneUI, self), error)

    def _has_celune(self) -> bool:
        """Delegate to the runtime implementation."""
        return _has_celune(cast(_app.CeluneUI, self))

    def _install_low_level_stderr_capture(self) -> None:
        """Delegate to the runtime implementation."""
        return _install_low_level_stderr_capture(cast(_app.CeluneUI, self))

    def _is_agent_test_mode(self) -> bool:
        """Delegate to the runtime implementation."""
        return _is_agent_test_mode(cast(_app.CeluneUI, self))

    @staticmethod
    def _is_textual_terminal_frame(payload: bytes) -> bool:
        """Delegate to the runtime implementation."""
        return _is_textual_terminal_frame(payload)

    def _is_ui_test_mode(self) -> bool:
        """Delegate to the runtime implementation."""
        return _is_ui_test_mode(cast(_app.CeluneUI, self))

    def _load_deferred_runtime(self) -> None:
        """Delegate to the runtime implementation."""
        return _load_deferred_runtime(cast(_app.CeluneUI, self))

    def _on_character_bundle_changed(
        self,
        event: Union[
            _app.CharacterChangedEvent,
            _app.CharacterLoadedEvent,
            _app.CharacterUnloadedEvent,
        ],
    ) -> None:
        """Delegate to the runtime implementation."""
        return _on_character_bundle_changed(cast(_app.CeluneUI, self), event)

    def _on_agent_approval_requested(
        self, event: _app.AgentApprovalRequestedEvent
    ) -> None:
        """Delegate to the runtime implementation."""
        return _on_agent_approval_requested(cast(_app.CeluneUI, self), event)

    def _on_agent_choice_requested(self, event: _app.AgentChoiceRequestedEvent) -> None:
        """Delegate to the runtime implementation."""
        return _on_agent_choice_requested(cast(_app.CeluneUI, self), event)

    def _on_agent_task_finished(self, event: _app.AgentTaskFinishedEvent) -> None:
        """Delegate to the runtime implementation."""
        return _on_agent_task_finished(cast(_app.CeluneUI, self), event)

    def _on_agent_task_state_changed(
        self, event: _app.AgentTaskStateChangedEvent
    ) -> None:
        """Delegate to the runtime implementation."""
        return _on_agent_task_state_changed(cast(_app.CeluneUI, self), event)

    def action_toggle_log_source(self) -> None:
        """Delegate to the runtime implementation."""
        return action_toggle_log_source(cast(_app.CeluneUI, self))

    def _persist_log_entry(self, msg: str, severity: str) -> None:
        """Delegate to the runtime implementation."""
        return _persist_log_entry(cast(_app.CeluneUI, self), msg, severity)

    def _prepare_loading_theme(self) -> None:
        """Delegate to the runtime implementation."""
        return _prepare_loading_theme(cast(_app.CeluneUI, self))

    def _prepare_terminal_output_stream(self) -> Optional[TextIOWrapper]:
        """Delegate to the runtime implementation."""
        return _prepare_terminal_output_stream(cast(_app.CeluneUI, self))

    def _publish_webui_timed_update(self) -> None:
        """Delegate to the runtime implementation."""
        return _publish_webui_timed_update(cast(_app.CeluneUI, self))

    def _redirect_dunder_stdio(self) -> None:
        """Delegate to the runtime implementation."""
        return _redirect_dunder_stdio(cast(_app.CeluneUI, self))

    def _refresh_agent_status(self) -> None:
        """Delegate to the runtime implementation."""
        return _refresh_agent_status(cast(_app.CeluneUI, self))

    def _refresh_logs(self, *, recolor: bool = False) -> None:
        """Delegate to the runtime implementation."""
        return _refresh_logs(cast(_app.CeluneUI, self), recolor=recolor)

    def _refresh_pack_state(self) -> None:
        """Delegate to the runtime implementation."""
        return _refresh_pack_state(cast(_app.CeluneUI, self))

    def _refresh_status(self) -> None:
        """Delegate to the runtime implementation."""
        return _refresh_status(cast(_app.CeluneUI, self))

    def _refresh_theme_text(self) -> None:
        """Delegate to the runtime implementation."""
        return _refresh_theme_text(cast(_app.CeluneUI, self))

    def _remove_low_level_stderr_capture(self) -> None:
        """Delegate to the runtime implementation."""
        return _remove_low_level_stderr_capture(cast(_app.CeluneUI, self))

    def _remove_runtime_log_redirects(self) -> None:
        """Delegate to the runtime implementation."""
        return _remove_runtime_log_redirects(cast(_app.CeluneUI, self))

    def _render_status_text(self) -> str:
        """Delegate to the runtime implementation."""
        return _render_status_text(cast(_app.CeluneUI, self))

    def _restore_dunder_stdio(self) -> None:
        """Delegate to the runtime implementation."""
        return _restore_dunder_stdio(cast(_app.CeluneUI, self))

    def _restore_progress_bar(self, *, force: bool = False) -> None:
        """Delegate to the runtime implementation."""
        return _restore_progress_bar(cast(_app.CeluneUI, self), force=force)

    def _reveal_main_ui(
        self,
        on_complete: Optional[Callable[[], None]] = None,
    ) -> None:
        """Delegate to the runtime implementation."""
        return _reveal_main_ui(cast(_app.CeluneUI, self), on_complete=on_complete)

    def _run_on_ui_thread(self, callback: Callable[[], None]) -> None:
        """Delegate to the runtime implementation."""
        return _run_on_ui_thread(cast(_app.CeluneUI, self), callback)

    def _runtime_theme_name(self) -> str:
        """Delegate to the runtime implementation."""
        return _runtime_theme_name(cast(_app.CeluneUI, self))

    def _schedule_sleep_timer(self) -> None:
        """Delegate to the runtime implementation."""
        return _schedule_sleep_timer(cast(_app.CeluneUI, self))

    def _set_progress_row_display(self, visible: bool) -> None:
        """Delegate to the runtime implementation."""
        return _set_progress_row_display(cast(_app.CeluneUI, self), visible)

    def _set_terminal_status(self, state: str, action: str) -> None:
        """Delegate to the runtime implementation."""
        return _set_terminal_status(cast(_app.CeluneUI, self), state, action)

    def _severity_color(self, severity: str = "info") -> str:
        """Delegate to the runtime implementation."""
        return _severity_color(cast(_app.CeluneUI, self), severity)

    def _show_loading_error(
        self,
        message: str,
        *,
        status_message: Optional[str] = None,
        footer_message: Optional[str] = None,
        help_message: Optional[str] = None,
    ) -> None:
        """Delegate to the runtime implementation."""
        return _show_loading_error(
            cast(_app.CeluneUI, self),
            message,
            status_message=status_message,
            footer_message=footer_message,
            help_message=help_message,
        )

    def _show_loading_screen(self) -> None:
        """Delegate to the runtime implementation."""
        return _show_loading_screen(cast(_app.CeluneUI, self))

    def _start_deferred_runtime(self) -> None:
        """Delegate to the runtime implementation."""
        return _start_deferred_runtime(cast(_app.CeluneUI, self))

    @staticmethod
    def _startup_terminal_status_for(message: str) -> Optional[tuple[str, str]]:
        """Delegate to the runtime implementation."""
        return _startup_terminal_status_for(message)

    def _status_view_width(self) -> int:
        """Delegate to the runtime implementation."""
        return _status_view_width(cast(_app.CeluneUI, self))

    def _terminal_status_for(self, msg: str, severity: str) -> tuple[str, str]:
        """Delegate to the runtime implementation."""
        return _terminal_status_for(cast(_app.CeluneUI, self), msg, severity)

    def _unbind_agent_events(self) -> None:
        """Delegate to the runtime implementation."""
        return _unbind_agent_events(cast(_app.CeluneUI, self))

    def _update_loading_log(self, message: str) -> None:
        """Delegate to the runtime implementation."""
        return _update_loading_log(cast(_app.CeluneUI, self), message)

    def _update_status_label(self) -> None:
        """Delegate to the runtime implementation."""
        return _update_status_label(cast(_app.CeluneUI, self))

    def _write_terminal_escape(self, escape: str) -> None:
        """Delegate to the runtime implementation."""
        return _write_terminal_escape(cast(_app.CeluneUI, self), escape)

    def _write_terminal_title(
        self,
        status: tuple[str, str, str],
        *,
        program_state: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        """Delegate to the runtime implementation."""
        return _write_terminal_title(
            cast(_app.CeluneUI, self),
            status,
            program_state=program_state,
            message=message,
        )

    def advance_resources(self) -> None:
        """Delegate to the runtime implementation."""
        return advance_resources(cast(_app.CeluneUI, self))

    def attach_celune(self, celune: _app.Celune) -> None:
        """Delegate to the runtime implementation."""
        return attach_celune(cast(_app.CeluneUI, self), celune)

    @staticmethod
    def compose() -> _app.ComposeResult:
        """Delegate to the runtime implementation."""
        return compose()

    def on_mount(self) -> None:
        """Delegate to the runtime implementation."""
        return on_mount(cast(_app.CeluneUI, self))

    def on_resize(self, _event: _app.events.Resize) -> None:
        """Delegate to the runtime implementation."""
        return on_resize(cast(_app.CeluneUI, self), _event)

    def prepare_theme(self) -> None:
        """Delegate to the runtime implementation."""
        return prepare_theme(cast(_app.CeluneUI, self))

    def receive_startup_diagnostic(self, message: str) -> None:
        """Delegate to the runtime implementation."""
        return receive_startup_diagnostic(cast(_app.CeluneUI, self), message)

    def run(
        self,
        *,
        headless: bool = False,
        inline: bool = False,
        inline_no_clear: bool = False,
        mouse: bool = True,
        size: Optional[tuple[int, int]] = None,
        auto_pilot: Optional[_app.AutopilotCallbackType] = None,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> Optional[_app.ReturnType]:
        """Delegate to the runtime implementation."""
        return run(
            cast(_app.CeluneUI, self),
            headless=headless,
            inline=inline,
            inline_no_clear=inline_no_clear,
            mouse=mouse,
            size=size,
            auto_pilot=auto_pilot,
            loop=loop,
        )

    def safe_progress(
        self, progress: Optional[float], total: Optional[float] = None
    ) -> None:
        """Delegate to the runtime implementation."""
        return safe_progress(cast(_app.CeluneUI, self), progress, total)

    def start_background_init(self) -> None:
        """Delegate to the runtime implementation."""
        return start_background_init(cast(_app.CeluneUI, self))

    def update_resources(self) -> None:
        """Delegate to the runtime implementation."""
        return update_resources(cast(_app.CeluneUI, self))
