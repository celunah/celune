# SPDX-License-Identifier: Apache-2.0
"""Extracted CeluneUI interaction methods."""

from __future__ import annotations

import os
import re
import sys
import shlex
import types
import ctypes
import signal
import asyncio
import threading
import contextlib
from uuid import uuid4
from pathlib import Path
from copy import deepcopy
import queue as queue_module
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Optional, cast

from . import app as _app
from .toast import CeluneToast
from ..constants import SIGTSTP, APP_NAME
from ..typing.agent import AgentTaskState
from ..cesn import contains_cesn_note_event
from ..config import (
    PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK,
    PERSONA_VOICE_INPUT_MODE_WAKE_SESSION,
)
from ..typing.modes import OPERATION_MODES, OperationState

_FATAL_TEXT_EDITOR_BLOCKED_KEYS = frozenset(
    {
        "ctrl+b",
        "ctrl+enter",
        "ctrl+j",
        "ctrl+q",
        "ctrl+r",
        "ctrl+t",
        "escape",
    }
)
_SETTINGS_FREE_TEXT_PATHS = frozenset(
    {
        ("api", "token"),
        ("audio_api",),
        ("input_device",),
        ("locale",),
        ("output_device",),
        ("persona", "memory", "storage_dir"),
        ("persona", "speech_language"),
        ("youtube", "cookies_file"),
        ("youtube", "cookies_from_browser"),
        ("youtube", "js_runtimes"),
        ("youtube", "player_client"),
        ("youtube", "po_token"),
        ("youtube", "remote_components"),
    }
)
_SETTINGS_NULLABLE_INTEGER_PATHS = frozenset(
    {
        ("agent", "max_tokens"),
        ("persona", "max_turns"),
    }
)

if TYPE_CHECKING:
    from ..vc import VCDebugSaveResult

__all__ = (
    "_close_menu",
    "_config_autocomplete",
    "_config_explanation",
    "_graceful_exit",
    "_hide_scrollbars_for_exit",
    "_install_windows_signal_handler",
    "_menu_footer",
    "_report_shutdown_error",
    "_request_restart",
    "_run_shutdown_step",
    "_save_settings",
    "_set_config_value",
    "_show_menu",
    "_shutdown_from_windows_signal",
    "_shutdown_live_vc_recording",
    "_shutdown_runtime",
    "_signal_handler",
    "_signal_handler_windows",
    "_split_command_input",
    "_start_vc_recording",
    "_submit_text",
    "action_help_quit",
    "action_quit",
    "action_toggle_audition_workspace",
    "action_toggle_debug_inspector",
    "begin_tutorial",
    "cancel_tutorial",
    "config_label",
    "consume_buffer",
    "enter_audition_workspace",
    "error",
    "exit_audition_workspace",
    "finish_tutorial",
    "graceful_exit",
    "iter_config_values",
    "on_button_pressed",
    "on_key",
    "on_lifecycle_control_message",
    "on_select_menu_widget_cancelled",
    "on_select_menu_widget_confirmed",
    "on_text_area_changed",
    "on_unmount",
    "on_voice_button_held",
    "open_audition_workspace",
    "open_settings_menu",
    "open_voice_menu",
    "process_command",
    "request_agent_test_response",
    "set_audition_cleanup",
    "show_toast",
    "split_command_input",
    "stop_vc_debug_capture",
    "toggle_vc_recording",
    "tts_idle",
    "tts_log",
    "tts_queue_avail",
    "tts_voice_changed",
    "tutorial_active",
    "tutorial_after",
    "tutorial_token",
)


def _start_vc_recording(self: _app.CeluneUI) -> bool:
    """Start recording from the active system input device for VC."""
    _app.ensure_ui_runtime_dependencies()
    if self.celune is None or not self.is_voice_conversion_mode():
        return False
    if (
        getattr(self.celune, "sleeping", False)
        or getattr(
            self.celune,
            "cur_state",
            "",
        )
        == "waking"
    ):
        return False

    if self.vc_recording_active():
        return True

    input_config = getattr(self.celune, "config", None)
    input_device_key = (
        "input_recording_device"
        if isinstance(input_config, dict) and "input_recording_device" in input_config
        else "input_device"
    )
    try:
        input_device, direct_device_info = _app.resolve_audio_device_with_info(
            input_config,
            input_device_key,
            "input",
        )
    except ValueError as exc:
        self.safe_log(str(exc), "warning")
        return False

    try:
        device_info = (
            dict(direct_device_info)
            if direct_device_info is not None
            else cast(
                dict[str, _app.AudioDeviceInfoValue],
                _app.sd.query_devices(device=input_device, kind="input"),
            )
        )
    except Exception as e:
        self.safe_log(
            _app.format_error_message(
                _app.string("ui.recording_open_input_failed"),
                e,
                getattr(self.celune, "log_level", "info"),
            ),
            "error",
        )
        return False

    channels = _app.device_scalar_int(device_info.get("max_input_channels"), 0)
    if channels <= 0:
        self.safe_log(_app.string("pipeline.no_audio_device"), "warning")
        return False

    sample_rate = _app.device_scalar_int(
        device_info.get("default_samplerate"),
        48000,
    )
    label = _app.format_audio_device_name(device_info) or str(
        device_info.get("name", _app.string("ui.audio_input_label"))
    )
    channel_count = 2 if channels >= 2 else 1
    vad_hangover_frames = self._vc_vad_hangover_frames(sample_rate)
    vad_preroll_frames = self._vc_vad_preroll_frames(sample_rate)
    live_chunk_frames = self._vc_live_chunk_frames(sample_rate)
    ai_vad = _app.create_live_voice_activity_detector()
    submission_queue: queue_module.Queue[
        Optional[tuple[_app.AudioChunk, int, str, bool]]
    ] = queue_module.Queue(maxsize=_app.VC_LIVE_SUBMISSION_QUEUE_SIZE)

    def submit_live_audio() -> None:
        live_source_id: Optional[int] = None
        live_playback_generation: Optional[int] = None

        def queue_playback_segment(
            audio_chunk: _app.AudioChunk,
            sr: int,
            audio_label: str,
        ) -> None:
            nonlocal live_playback_generation, live_source_id
            if len(audio_chunk) <= 0 or self.celune is None:
                return

            try:
                if live_source_id is None:
                    live_playback_generation = getattr(
                        self.celune,
                        "_playback_generation",
                        0,
                    )
                live_source_id = _app.queue_streaming_sfx_audio(
                    self.celune,
                    _app.np.asarray(audio_chunk, dtype=_app.np.float32),
                    sr,
                    audio_label,
                    source_id=live_source_id,
                    generation=live_playback_generation,
                    volume=_app.VC_PLAYBACK_GAIN,
                    status_label_key="pipeline.revoicing_label",
                    low_latency=True,
                    reset_ready_announcement=live_source_id is None,
                )
                if live_source_id is None:
                    live_playback_generation = None
            except Exception as _exception:
                self.safe_log(
                    _app.format_error_message(
                        _app.string("ui.recording_stream_submit_failed"),
                        _exception,
                        _app.resolve_log_level(
                            getattr(self.celune, "log_level", None),
                            self._startup_log_level,
                        ),
                    ),
                    "warning",
                )
                return

        def finish_playback_segment() -> None:
            nonlocal live_playback_generation, live_source_id
            if self.celune is None:
                return
            _app.finish_streaming_sfx_audio(self.celune, live_source_id)
            live_source_id = None
            live_playback_generation = None

        while True:
            item = submission_queue.get()
            if self.celune is None or getattr(self.celune, "exit_requested", False):
                return
            if item is None:
                finish_playback_segment()
                return

            audio, queued_sample_rate, queued_label, is_final_chunk = item
            debug_capture = getattr(self, "_vc_debug_capture", None)
            debug_token = (
                debug_capture.begin_conversion() if debug_capture is not None else None
            )
            try:
                if self.celune is None:
                    continue
                converter = getattr(self.celune, "convert_live_audio", None)
                if not callable(converter):
                    converter = self.celune.convert_audio
                converted = cast(
                    Callable[..., Optional[_app.AudioOutput]],
                    converter,
                )(
                    audio,
                    queued_sample_rate,
                    label=queued_label,
                )
                if converted is None:
                    if debug_capture is not None:
                        debug_capture.record_conversion(debug_token)
                    self.safe_log(
                        _app.string("ui.recording_stream_submit_failed"),
                        "warning",
                    )
                    continue

                converted_audio = _app.np.asarray(
                    converted.audio, dtype=_app.np.float32
                )
                playback_sample_rate = converted.sample_rate
                playback_label = converted.label
                if debug_capture is not None:
                    debug_capture.record_conversion(
                        debug_token,
                        converted_audio,
                        playback_sample_rate,
                    )
                if len(converted_audio) > 0:
                    queue_playback_segment(
                        converted_audio,
                        playback_sample_rate,
                        playback_label,
                    )

                if is_final_chunk:
                    finish_playback_segment()
            except Exception as exception:
                if debug_capture is not None:
                    debug_capture.record_conversion(debug_token)
                if self.celune is None:
                    continue
                self.safe_log(
                    _app.format_error_message(
                        _app.string(
                            "ui.recording_stream_chunk_failed",
                            label=queued_label,
                        ),
                        exception,
                        getattr(self.celune, "log_level", "info"),
                    ),
                    "warning",
                )
                if isinstance(exception, _app.CEDTSError):
                    self._cancel_vc_recording(announce=False)

    worker = threading.Thread(target=submit_live_audio, daemon=True)

    def callback(
        indata: _app.npt.NDArray[_app.np.float32],
        frames: int,
        time_info: Optional[tuple[float, float, float]],
        status: Optional[_app.sd.CallbackFlags],
    ) -> None:
        from ..utils import discard

        discard(frames)
        discard(time_info)
        discard(status)

        callback_audio = _app.np.asarray(indata, dtype=_app.np.float32).copy()
        debug_capture = getattr(self, "_vc_debug_capture", None)
        if debug_capture is not None:
            debug_capture.record_microphone(callback_audio, sample_rate)
        current_rms = self._vc_input_rms(callback_audio)
        should_stop_for_feedback = False
        feedback_min_capture_frames = self._vc_feedback_min_capture_frames(sample_rate)
        if ai_vad is not None:
            try:
                voice_detected = ai_vad.has_voice(
                    callback_audio,
                    sample_rate,
                ) or self._vc_input_has_voice(callback_audio)
            except (RuntimeError, AssertionError, ValueError):
                ai_vad.reset()
                voice_detected = self._vc_input_has_voice(callback_audio)
        else:
            voice_detected = self._vc_input_has_voice(callback_audio)

        with self._vc_recording_lock:
            if self._vc_recording_stream is None:
                return
            if self._vc_recording_feedback_detected:
                return

            previous_rms = self._vc_recording_previous_rms
            self._vc_recording_previous_rms = current_rms
            self._vc_recording_captured_frames += len(callback_audio)

            suspicious_feedback = (
                self._vc_recording_captured_frames >= feedback_min_capture_frames
                and self._vc_feedback_rise_detected(previous_rms, current_rms)
            )
            if suspicious_feedback:
                self._vc_recording_feedback_spike_count += 1
            else:
                self._vc_recording_feedback_spike_count = 0

            if (
                self._vc_recording_feedback_spike_count
                >= _app.VC_FEEDBACK_REQUIRED_CONSECUTIVE_SPIKES
            ):
                self._vc_recording_feedback_detected = True
                should_stop_for_feedback = True

            if should_stop_for_feedback:
                self._request_vc_recording_feedback_stop()
                return

            live_audio: Optional[_app.AudioChunk] = None
            discard(live_audio)
            if voice_detected:
                if not self._vc_recording_speech_started:
                    self._prepend_vc_preroll_locked()
                    self._vc_recording_chunks.append(callback_audio)
                    self._vc_recording_buffered_frames += len(callback_audio)
                    live_audio = self._flush_vc_recording_buffer_locked()
                else:
                    live_audio = callback_audio
                self._vc_recording_speech_started = True
                self._vc_recording_silence_frames = 0
            elif self._vc_recording_speech_started:
                self._vc_recording_silence_frames += len(callback_audio)
                live_audio = callback_audio
                if self._vc_recording_silence_frames > vad_hangover_frames:
                    self._vc_recording_speech_started = False
                    self._vc_recording_silence_frames = 0
                    if ai_vad is not None:
                        ai_vad.reset()
                    self._append_vc_preroll_audio_locked(
                        callback_audio,
                        vad_preroll_frames,
                    )
            else:
                live_audio = _app.np.zeros_like(callback_audio)
                self._append_vc_preroll_audio_locked(
                    callback_audio,
                    vad_preroll_frames,
                )

            if (
                live_audio is not None
                and self._vc_recording_submission_queue is not None
            ):
                self._enqueue_vc_submission_chunk(
                    self._vc_recording_submission_queue,
                    (live_audio, sample_rate, label, False),
                )

    stream: Optional[_app.sd.InputStream] = None
    acquired, component_lease = self._acquire_recording_component_lease(
        f"vc-recording:{uuid4()}",
        (_app.ComponentLockName.MICROPHONE,),
    )
    if not acquired:
        return False
    try:
        stream = _app.sd.InputStream(
            samplerate=sample_rate,
            channels=channel_count,
            dtype="float32",
            latency="low",
            callback=callback,
            device=input_device,
            blocksize=live_chunk_frames,
        )

        with self._vc_recording_lock:
            self._vc_recording_stream = stream
            self._vc_recording_chunks = []
            self._vc_recording_buffered_frames = 0
            self._vc_recording_captured_frames = 0
            self._vc_recording_feedback_detected = False
            self._vc_recording_sample_rate = sample_rate
            self._vc_recording_label = label
            self._vc_recording_preroll_chunks = []
            self._vc_recording_preroll_frames = 0
            self._vc_recording_previous_rms = 0.0
            self._vc_recording_silence_frames = 0
            self._vc_recording_speech_started = False
            self._vc_recording_submission_queue = submission_queue
            self._vc_recording_stop_thread = None
            self._vc_recording_worker = worker
            self._vc_recording_vad = ai_vad
            self._vc_recording_component_lease = component_lease

        stream.start()
        if (
            getattr(self.celune, "log_level", self._startup_log_level) == "debug"
            and getattr(self, "_vc_debug_capture", None) is None
        ):
            try:
                from ..vc import VCDebugCapture

                self._vc_debug_capture = VCDebugCapture()
            except Exception as exc:
                self.safe_log(
                    _app.format_error_message(
                        _app.string("ui.vc_debug_start_failed"),
                        exc,
                        getattr(self.celune, "log_level", "info"),
                    ),
                    "warning",
                )
    except Exception as e:
        with self._vc_recording_lock:
            if self._vc_recording_stream is stream:
                self._clear_vc_recording_state()
        self._finish_vc_submission_queue(submission_queue)
        self._shutdown_vc_stream(stream)
        if component_lease is not None:
            component_lease.release()
        self.safe_log(
            _app.format_error_message(
                _app.string("ui.recording_start_failed", label=label),
                e,
                getattr(self.celune, "log_level", "info"),
            ),
            "error",
        )
        return False

    worker.start()
    self.safe_log(_app.string("ui.recording_started", label=label), "info")
    self._set_terminal_status(
        "recording",
        _app.string("osc.action_listening_microphone"),
    )
    self.update_resources()
    return True


def toggle_vc_recording(self: _app.CeluneUI) -> bool:
    """Toggle live VC recording for the current input device.

    Returns:
        bool: ``True`` when recording started or stopped successfully.
    """
    if self.vc_recording_active():
        with self._vc_recording_lock:
            (
                stream,
                buffered_audio,
                sample_rate,
                label,
                submission_queue,
                captured_frames,
                stop_thread,
                worker,
            ) = self._stop_vc_recording_stream()
            self._finish_vc_submission_queue(
                submission_queue,
                (
                    _app.np.asarray(buffered_audio, dtype=_app.np.float32),
                    sample_rate,
                    label,
                    True,
                )
                if buffered_audio is not None
                else None,
            )
        self._shutdown_vc_stream(stream)
        self._stop_live_vc_backend()
        self._join_vc_recording_threads(stop_thread, worker)
        self.stop_vc_debug_capture(announce=True)

        self.safe_log(_app.string("ui.recording_stopped", label=label), "info")
        self._set_terminal_status("ready", _app.string("osc.action_idle"))
        self.update_resources()
        if captured_frames <= 0:
            self.safe_log(_app.string("ui.recording_empty"), "warning")
            return False
        return True

    return self._start_vc_recording()


def _shutdown_live_vc_recording(self: _app.CeluneUI) -> None:
    """Stop live VC recording immediately for application shutdown."""
    self._shutdown_persona_recording()
    if self.celune is not None:
        self.celune._exit_requested = True

    if not self.vc_recording_active():
        self.stop_vc_debug_capture(announce=False, discard_pending=True)
        return

    with self._vc_recording_lock:
        (
            stream,
            _buffered_audio,
            _sample_rate,
            _label,
            submission_queue,
            _captured_frames,
            stop_thread,
            worker,
        ) = self._stop_vc_recording_stream()
        self._finish_vc_submission_queue(submission_queue)
    self._shutdown_vc_stream(stream)
    self._stop_live_vc_backend()
    self._join_vc_recording_threads(stop_thread, worker)
    self.stop_vc_debug_capture(announce=False, discard_pending=True)


def stop_vc_debug_capture(
    self: _app.CeluneUI,
    announce: bool = True,
    discard_pending: bool = False,
) -> bool:
    """Stop and export the active diagnostic capture asynchronously."""
    capture = getattr(self, "_vc_debug_capture", None)
    if capture is None:
        return False

    def report(result: VCDebugSaveResult) -> None:
        def clear_capture() -> None:
            if getattr(self, "_vc_debug_capture", None) is capture:
                self._vc_debug_capture = None

        self._run_on_ui_thread(clear_capture)
        files = tuple(
            path.name
            for path in (result.microphone_path, result.converted_path)
            if path is not None
        )
        if files and announce:
            self.safe_log(
                _app.string(
                    "ui.vc_debug_saved",
                    files=", ".join(files),
                    path=str(result.directory),
                )
            )
        elif not files and not result.errors and announce:
            self.safe_log(_app.string("ui.vc_debug_empty"), "warning")

        if result.errors and announce:
            message = ", ".join(result.errors)
            self.safe_log(
                _app.format_error_message(
                    _app.string("ui.vc_debug_save_failed"),
                    RuntimeError(message),
                    getattr(self.celune, "log_level", "info"),
                ),
                "warning",
            )

    capture.stop(report, discard_pending=discard_pending)
    return True


# noinspection PyIncorrectDocstring
def tts_voice_changed(self: _app.CeluneUI, name: str) -> None:
    """Set UI state after changing Celune's voice.

    Args:
        name: The newly active voice name.
    """
    if self.cur_state == "exiting":
        return

    if name in self.celune_styles:
        self.style_index = self.celune_styles.index(name)

    label = name.capitalize()
    from ..cevoice import default_loader

    loader = default_loader()
    if loader is not None and name in loader.bundle.voices:
        label = loader.bundle.voice_display_name(name)

    if threading.current_thread() is threading.main_thread():
        self.style_button.label = label
        self.refresh_vc_controls()
        self.update_resources()
    else:

        def update() -> None:
            self.style_button.label = label
            self.refresh_vc_controls()
            self.update_resources()

        self.call_from_thread(update)


# noinspection PyIncorrectDocstring
def tts_log(
    self: _app.CeluneUI,
    msg: str,
    severity: str = "info",
    *,
    loglevel: _app.LogLevel = "info",
) -> None:
    """Handle log messages coming from Celune.

    Args:
        msg: The log message emitted by Celune.
        severity: The log severity level.
        loglevel: The minimum configured log level required to display the message.
    """
    if self.cur_state == "exiting":
        return

    self.safe_log(msg, severity, loglevel=loglevel)


# noinspection PyIncorrectDocstring
def process_command(self: _app.CeluneUI, command: str, args: list[str]) -> None:
    """Process Celune control commands.

    Args:
        command: The control command to run.
        args: The command arguments to use.
    """
    _app.process_ui_command(self, command, args)


def open_settings_menu(self: _app.CeluneUI, *, preview: bool = False) -> None:
    """Open the configuration manager or a no-op preview of it."""
    if self.celune is None or (self._active_menu is not None and not preview):
        return

    options: list[_app.SelectMenuOption] = []
    paths: list[tuple[str, ...]] = []
    for path, value in self.iter_config_values(self.celune.config):
        label = self.config_label(path)
        options.append(
            _app.SelectMenuOption(
                label=label,
                value=value,
                autocomplete_values=self._config_autocomplete(path, value),
                allow_free_text=(
                    path in _SETTINGS_FREE_TEXT_PATHS
                    or (value is None and path not in _SETTINGS_NULLABLE_INTEGER_PATHS)
                ),
                explanation=self._config_explanation(path),
            )
        )
        paths.append(path)

    if not options:
        if not preview:
            self.safe_log(_app.string("ui.settings_empty"), "warning")
        return

    if not preview:
        self._settings_paths = tuple(paths)
    self._show_menu(
        _app.SelectMenuWidget(
            _app.string("ui.settings_title"),
            options,
            value_display="all",
            return_value=False,
            footer_builder=lambda option: self._menu_footer(
                option,
                option_count=len(options),
                confirm_hint=_app.string("ui.settings_confirm_hint"),
                include_search=False,
            ),
        ),
        "settings",
        preview=preview,
    )


def iter_config_values(
    config: dict[str, _app.JSONSerializable],
    prefix: tuple[str, ...] = (),
) -> Iterator[tuple[tuple[str, ...], _app.JSONSerializable]]:
    """Yield editable leaf values from the nested configuration mapping."""
    for key, value in config.items():
        path = (*prefix, key)
        if isinstance(value, dict) and value:
            yield from iter_config_values(value, path)
        else:
            yield path, value


def _config_autocomplete(
    path: tuple[str, ...], value: _app.JSONSerializable
) -> Optional[tuple[_app.JSONSerializable, ...]]:
    """Return useful autocomplete candidates for one configuration value."""
    if isinstance(value, bool):
        return True, False

    candidates: dict[tuple[str, ...], tuple[_app.JSONSerializable, ...]] = {
        ("api", "access"): ("same_machine", "same_network", "everyone"),
        ("backend",): (
            None,
            "mini",
            "qwen3",
            "ming3",
            "zonos3",
            "dots.tts",
            "voxcpm2",
            "seed-vc",
        ),
        ("log_level",): ("info", "verbose", "debug"),
        ("inference_mode",): ("native", "gguf"),
        ("mode",): (*OPERATION_MODES, "audition"),
        ("audition", "return_mode"): OPERATION_MODES,
        ("theme",): ("dark", "light"),
        ("vram",): ("low", "medium", "high", "xhigh"),
        ("audio_api",): (None, "wasapi", "directsound"),
        ("persona", "speech_language"): ("auto",),
        ("persona", "voice_input_mode"): (
            PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK,
            PERSONA_VOICE_INPUT_MODE_WAKE_SESSION,
        ),
    }
    if path in candidates:
        values = candidates[path]
        if value is None and None not in values:
            return None, *values
        return values
    if value is None:
        return (None,)
    return None


def config_label(path: tuple[str, ...]) -> str:
    """Convert a dotted configuration path into a readable setting label."""
    label = " ".join(path).replace("_", " ")
    for source, replacement in (("t2s", "T2S"),):
        label = re.sub(
            rf"\b{re.escape(source)}\b",
            replacement,
            label,
            flags=re.IGNORECASE,
        )

    protected_names = {
        "api": "API",
        "asr": "ASR",
        "celune": "Celune",
        "cpu": "CPU",
        "gpu": "GPU",
        "ming3": "Ming3",
        "zonos3": "ZONOS3",
        "ipa": "IPA",
        "persona": "Persona",
        "qwen3": "Qwen3",
        "t2s": "T2S",
        "tts": "TTS",
        "vc": "VC",
        "vram": "VRAM",
    }
    words = label.split()
    formatted = [
        protected_names.get(word.casefold(), word.casefold()) for word in words
    ]
    if formatted and words[0].casefold() not in protected_names:
        formatted[0] = formatted[0].capitalize()
    return " ".join(formatted)


def _config_explanation(path: tuple[str, ...]) -> str:
    """Return a localized explanation for one configuration value."""
    aliases: dict[tuple[str, ...], str] = {
        ("inference_mode",): "celune.inference_mode",
        ("backend_options", "soulxsinger", "high_precision"): "soulxsinger.precision",
        ("backend_options", "soulxsinger", "streaming"): "soulxsinger.streaming",
        ("backend_options", "soulxsinger", "meanflow"): "soulxsinger.meanflow",
        (
            "backend_options",
            "soulxsinger",
            "meanflow_steps",
        ): "soulxsinger.meanflow_steps",
        ("youtube", "cookies_from_browser"): "youtube.browser_cookies",
        (
            "backend_options",
            "qwen3",
            "x_vector_only",
        ): "qwen3_x_vector_only",
        ("persona", "speech_end_delay_seconds"): "persona.speech_delay",
        (
            "persona",
            "memory",
            "max_short_term_messages",
        ): "persona.memory.short_term",
        ("persona", "memory", "auto_classifier"): "persona.memory.auto",
        (
            "persona",
            "memory",
            "automatic_max_age_days",
        ): "mem.automatic_age",
        ("persona", "memory", "auto_classifier_min_confidence"): "mem.auto_conf",
        (
            "persona",
            "memory",
            "auto_classifier_max_candidates",
        ): "mem.auto_candidates",
        (
            "persona",
            "memory",
            "context_compaction_enabled",
        ): "persona.memory.compaction",
        (
            "persona",
            "memory",
            "context_compaction_keep_recent_messages",
        ): "mem.compact_recent",
        ("persona", "memory", "context_summary_max_characters"): "mem.summary_len",
        ("persona", "memory", "semantic_similarity_threshold"): "mem.similarity",
        (
            "persona",
            "memory",
            "fallback_token_overlap_threshold",
        ): "mem.token_overlap",
        ("persona", "memory", "semantic_embedding_model"): "mem.embedding",
    }
    explanation_path = aliases.get(path, ".".join(path))
    explanation_key = "ui.settings_explanation." + explanation_path
    explanation = _app.string(explanation_key, app_name=APP_NAME)
    if explanation != explanation_key:
        return explanation
    return _app.string(
        "ui.settings_explanation_generic",
        setting=config_label(path),
        app_name=APP_NAME,
    )


def _menu_footer(
    option: _app.SelectMenuOption,
    *,
    option_count: int,
    confirm_hint: str,
    include_search: bool,
) -> str:
    """Build localized hints for the selected menu row."""
    hints: list[str] = []
    if option_count > 1:
        hints.append(_app.string("ui.menu_hint_select"))
    if (
        option.editable
        and option.autocomplete_values is not None
        and len(option.autocomplete_values) > 1
    ):
        hints.append(_app.string("ui.menu_hint_choose"))
        if include_search:
            hints.append(_app.string("ui.menu_hint_search"))
    hints.extend((confirm_hint, _app.string("ui.menu_hint_cancel")))
    return _app.string("ui.menu_hint_separator").join(hints)


def open_voice_menu(self: _app.CeluneUI, *, preview: bool = False) -> None:
    """Open voice selection or a no-op preview of it."""
    if self.celune is None or (self._active_menu is not None and not preview):
        return
    singing_backend = getattr(getattr(self.celune, "backend", None), "singing", False)

    from ..cevoice import (
        CEVoice,
        CEVoiceError,
        active_bundle_path,
        bundled_voices_dir,
        bundle_display_name,
    )

    options: list[_app.SelectMenuOption] = []
    voice_menu_paths: dict[str, Path] = {}
    active_bundle = active_bundle_path()
    active_voice = getattr(self.celune, "current_voice", None)
    voice_directory = bundled_voices_dir()
    try:
        pack_paths = sorted(
            path
            for path in voice_directory.iterdir()
            if path.is_file() and path.suffix.casefold() in {".cevoice", ".cechar"}
        )
    except OSError:
        pack_paths = []
    for path in pack_paths:
        try:
            bundle = CEVoice.open(path)
        except (OSError, CEVoiceError):
            continue

        pack_name = bundle_display_name(bundle)
        if pack_name in voice_menu_paths:
            pack_name = _app.string(
                "cevoice.official_bundle_label",
                character=pack_name,
                variant=path.stem,
            )
        if singing_backend:
            singing_voice = bundle.singing_voice
            if singing_voice is None:
                continue
            voice_menu_paths[pack_name] = path
            options.append(
                _app.SelectMenuOption(
                    label=pack_name,
                    value=singing_voice,
                    editable=False,
                    confirm_value=singing_voice,
                )
            )
            continue

        voices = bundle.voice_order
        if not voices:
            continue
        voice_menu_paths[pack_name] = path
        selected_voice = voices[0]
        if (
            path == active_bundle
            and isinstance(active_voice, str)
            and active_voice in voices
        ):
            selected_voice = active_voice
        options.append(
            _app.SelectMenuOption(
                label=pack_name,
                value=selected_voice,
                editable=len(voices) > 1,
                autocomplete_values=voices if len(voices) > 1 else None,
                autocomplete_labels=(
                    tuple(bundle.voice_display_name(voice) for voice in voices)
                    if len(voices) > 1
                    else None
                ),
                confirm_value=voices[0] if len(voices) == 1 else None,
            )
        )

    if not options:
        if not preview:
            self._voice_menu_paths = {}
            self.safe_log(_app.string("ui.no_voices_loaded"), "warning")
        return

    for index, option in enumerate(options):
        if voice_menu_paths.get(option.label) == active_bundle and (
            singing_backend or option.value == active_voice
        ):
            options.insert(0, options.pop(index))
            break

    if not preview:
        self._voice_menu_paths = voice_menu_paths
    self._show_menu(
        _app.SelectMenuWidget(
            _app.string("ui.voice_menu_title"),
            options,
            value_display="all",
            footer_builder=lambda _option: self._menu_footer(
                _option,
                option_count=len(options),
                confirm_hint=_app.string("ui.voice_confirm_hint"),
                include_search=not singing_backend,
            ),
        ),
        "voice",
        preview=preview,
    )


def _discard_menu_preview_result(result: None) -> None:
    """Consume a preview overlay result without applying a selection."""
    from ..utils import discard

    discard(result)


def _show_menu(
    self: _app.CeluneUI,
    menu: _app.SelectMenuWidget,
    menu_kind: str,
    *,
    preview: bool = False,
) -> None:
    """Mount a menu overlay, optionally discarding its result as a preview."""
    overlay = _app.SelectMenuOverlay(menu, discard_result=preview)
    if preview:
        self.push_screen(overlay, _discard_menu_preview_result)
        return
    self._active_menu = menu
    self._active_menu_overlay = overlay
    self._active_menu_kind = menu_kind
    self.push_screen(overlay)


def on_voice_button_held(self: _app.CeluneUI, event: _app.VoiceButton.Held) -> None:
    """Open voice selection after the held voice button is released."""
    if event.button is self.style_button:
        self.open_voice_menu()


def on_select_menu_widget_confirmed(
    self: _app.CeluneUI, event: _app.SelectMenuWidget.Confirmed
) -> None:
    """Apply a menu confirmation and close the active menu."""
    if event.menu is not self._active_menu:
        return

    menu = event.menu
    menu_kind = self._active_menu_kind
    self._close_menu()
    if menu_kind == "settings":
        self._save_settings(menu)
    elif menu_kind == "voice" and isinstance(event.value, str):
        self._apply_voice_selection({"pack": event.option.label, "entry": event.value})


def on_select_menu_widget_cancelled(
    self: _app.CeluneUI, event: _app.SelectMenuWidget.Cancelled
) -> None:
    """Close a menu without applying its changes."""
    if event.menu is not self._active_menu:
        return
    self._close_menu()


def _close_menu(self: _app.CeluneUI) -> None:
    """Remove a menu overlay after restoring focus to the input box."""
    self._active_menu = None
    overlay = self._active_menu_overlay
    self._active_menu_overlay = None
    self._active_menu_kind = None
    if overlay is not None and self.screen is overlay:
        overlay.dismiss()
    self.set_focus(self.input_box)


def _save_settings(self: _app.CeluneUI, menu: _app.SelectMenuWidget) -> None:
    """Persist the edited configuration and request a launcher restart."""
    if self.celune is None or len(self._settings_paths) != len(menu.options):
        return

    updated = deepcopy(self.celune.config)
    for path, option in zip(self._settings_paths, menu.options):
        self._set_config_value(updated, path, option.value)

    try:
        self.celune.config = updated
        with _app.config_path(create_parent=True).open("w", encoding="utf-8") as file:
            _app.yaml.safe_dump(updated, file, sort_keys=False)
    except OSError as exc:
        self.safe_log(
            _app.format_error_message(
                _app.string("ui.settings_save_failed"),
                exc,
                _app.resolve_log_level(
                    getattr(self.celune, "log_level", None),
                    self._startup_log_level,
                ),
            ),
            "error",
        )
        return

    self._request_restart()


def _request_restart(self: _app.CeluneUI) -> None:
    """Request the existing launcher-managed graceful restart path."""
    interaction_state = self._interaction_state
    if interaction_state.graceful_exit_started:
        return
    if interaction_state.lifecycle_action not in {None, "restart"}:
        return

    interaction_state.lifecycle_action = "restart"
    self.cur_state = "restarting"
    self._run_shutdown_step(
        lambda: self._set_terminal_status(
            "restarting",
            _app.string("osc.action_restarting"),
        )
    )
    self._graceful_exit(return_code=_app.ExitCodes.EXIT_PENDING_RESTART.value)


def on_lifecycle_control_message(
    self: _app.CeluneUI, event: _app.LifecycleControlMessage
) -> None:
    """Apply one queued external lifecycle request on the UI thread."""
    interaction_state = self._interaction_state
    if (
        interaction_state.graceful_exit_started
        or interaction_state.lifecycle_action is not None
    ):
        return

    interaction_state.lifecycle_action = event.action
    if event.action == "restart":
        self._request_restart()
    else:
        self._graceful_exit(return_code=self._startup_error_exit_code)


def _set_config_value(
    config: dict[str, _app.JSONSerializable],
    path: tuple[str, ...],
    value: _app.JSONSerializable,
) -> None:
    """Replace one flattened configuration value in its nested mapping."""
    target = config
    for key in path[:-1]:
        child = target.get(key)
        if not isinstance(child, dict):
            return
        target = child
    target[path[-1]] = value


# noinspection PyIncorrectDocstring
def consume_buffer(self: _app.CeluneUI, text_len: int) -> None:
    """Consume a sentence from live input and say it.

    Args:
        text_len: The number of characters to consume from the input buffer.
    """
    to_say = self.input_box.text[:text_len].strip()

    self._suppress_input_change = True
    try:
        self.input_box.load_text(self.input_box.text[text_len:])
    # yes, no except:
    # that is valid python
    finally:
        self._suppress_input_change = False

    if not to_say:
        return

    if all(char in ".!?;:, " for char in to_say):
        return

    if self.celune.config.get("ipa") is False:
        from ..utils import replace_ipa

        ipa_decoded, unmatched = replace_ipa(to_say, strict=True)
        if unmatched > 0:
            self.safe_log(
                _app.string("commands.unmatched_ipa", count=unmatched),
                "warning",
                loglevel="verbose",
            )

        self.celune.say(ipa_decoded, display_text=to_say)
    else:
        self.celune.say(to_say)


def _submit_text(self: _app.CeluneUI, text: str, process_commands: bool = True) -> bool:
    """Submit text through the same path as the input box."""
    text = text.strip()

    if not text:
        return False

    celune = self.celune
    if celune is None:
        return False

    if getattr(celune, "test_finished", False):
        self._suppress_input_change = True
        try:
            self.input_box.load_text("")
        finally:
            self._suppress_input_change = False
        return True

    if self._is_ui_test_mode():
        self._suppress_input_change = True
        try:
            self.input_box.load_text("")
        finally:
            self._suppress_input_change = False
        self.safe_status(_app.string("ui.test_mode_active"))
        return True

    if self._is_agent_test_mode():
        response_queue = self._agent_test_response_queue
        self._suppress_input_change = True
        try:
            self.input_box.load_text("")
        finally:
            self._suppress_input_change = False
        if response_queue is not None:
            try:
                response_queue.put_nowait(text)
            except queue_module.Full:
                return True
            self._agent_test_response_queue = None
            self.change_input_state(locked=True)
            self.safe_status(_app.string("ui.agent_test_answer_received"))
            return True
        self.safe_status(_app.string("ui.agent_test_mode_active"))
        return True

    operation_state = getattr(
        celune,
        "operation_state",
        OperationState.NORMAL,
    )
    if (
        operation_state in {OperationState.FATAL, OperationState.STOPPED}
        or (
            operation_state is OperationState.SEMI_FATAL
            and (not process_commands or not text.startswith("/"))
        )
        or (
            operation_state is OperationState.DEGRADED
            and (not process_commands or not text.startswith("/"))
        )
    ):
        if operation_state is OperationState.DEGRADED:
            message_key = "operation_state.degraded_backend_only"
        elif operation_state is OperationState.SEMI_FATAL:
            message_key = "operation_state.recovery_settings_only"
        else:
            message_key = "operation_state.unavailable"
        self._suppress_input_change = True
        try:
            self.input_box.load_text("")
        finally:
            self._suppress_input_change = False
        self.safe_log(_app.string(message_key), "warning")
        return True

    if celune.cur_state == "waking":
        self._cancel_sleep_timer()
        self.safe_status(_app.string("status.waking_up"))
        self.change_input_state(locked=True)
        return True

    if celune.sleeping:
        self._cancel_sleep_timer()
        self.safe_status(_app.string("status.waking_up"))
        self._suppress_input_change = True
        try:
            self.input_box.load_text("")
        finally:
            self._suppress_input_change = False
        self.change_input_state(locked=True)
        self.wake_from_sleep()
        return True

    if process_commands and text.startswith("/"):
        try:
            parts = self.split_command_input(text[1:])
        except ValueError:
            self.safe_log(
                _app.string("ui.command_parsing_error"),
                "error",
            )
            return False

        if not parts:
            return False

        command = parts[0].lower()
        command_args = parts[1:]
        self.process_command(command, command_args)
        return True

    if contains_cesn_note_event(text):
        handled = celune.sing(text)
    elif _app.persona_talkback_enabled(celune.config):
        handled = celune.think(text)
    else:
        if celune.config.get("ipa") is False:
            from ..utils import replace_ipa

            ipa_decoded, unmatched = replace_ipa(text, strict=True)
            if unmatched > 0:
                self.safe_log(
                    f"Found {unmatched} unmatched IPA characters, output may be inaccurate.",
                    "warning",
                    loglevel="verbose",
                )
            handled = celune.say(ipa_decoded, display_text=text)
        else:
            handled = celune.say(text)

    if not handled:
        return False

    self._cancel_sleep_timer()
    self.style_button.actions = _app.ButtonActions(press=False, hold=False)
    self.input_box.placeholder = _app.string("ui.wait_placeholder")
    self.input_box.load_text("")
    self.update_resources()
    return True


# noinspection PyIncorrectDocstring
def request_agent_test_response(
    self: _app.CeluneUI,
    prompt: str,
    timeout_seconds: float = 120.0,
) -> Optional[str]:
    """Display an agent diagnostic prompt and wait for one typed answer.

    Args:
        prompt: The spoken question or approval request to display.
        timeout_seconds: Maximum time to wait for the user's response.

    Returns:
        Optional[str]: The submitted answer, or ``None`` after timeout or exit.

    Raises:
        RuntimeError: If the UI is not running the agent test mode.
        ValueError: If the response timeout is not positive.
    """
    if not self._is_agent_test_mode():
        raise RuntimeError("agent test prompts require agent test mode")
    if timeout_seconds <= 0:
        raise ValueError("agent test prompt timeout must be positive")
    response_queue: queue_module.Queue[Optional[str]] = queue_module.Queue(maxsize=1)
    self._agent_test_response_queue = response_queue
    self.safe_log(prompt)
    self.safe_status(_app.string("ui.agent_test_prompt_ready"))
    self.input_box.placeholder = _app.string("ui.agent_test_answer_placeholder")
    self.change_input_state(locked=False)
    try:
        try:
            return response_queue.get(timeout=timeout_seconds)
        except queue_module.Empty:
            return None
    finally:
        if self._agent_test_response_queue is response_queue:
            self._agent_test_response_queue = None
        self.change_input_state(locked=True)


# noinspection PyIncorrectDocstring
def tutorial_after(
    self: _app.CeluneUI, delay: float, callback: Callable[[], None]
) -> None:
    """Schedule a cancellable tutorial callback.

    Args:
        delay: Delay in seconds before running the callback.
        callback: Callback to run if the tutorial has not been canceled.
    """
    token = self._tutorial_token

    def run() -> None:
        if token != self._tutorial_token:
            return
        callback()

    if delay <= 0:
        self.call_later(run)
        return

    timer = self.set_timer(delay, run)
    self._tutorial_timers.append(timer)


def begin_tutorial(self: _app.CeluneUI) -> None:
    """Start a new cancellable tutorial action sequence."""
    self.cancel_tutorial(stop_audio=True)
    self._tutorial_active = True
    self.change_input_state(locked=True)
    self.input_box.placeholder = "Currently in tutorial mode"
    self.celune.is_in_tutorial = True
    self.change_voice_lock_state(locked=True)


def finish_tutorial(self: _app.CeluneUI) -> None:
    """Mark the current tutorial sequence as complete."""
    self._tutorial_active = False
    self._tutorial_timers.clear()
    self.celune.is_in_tutorial = False
    self.change_input_state(locked=False)
    self.change_voice_lock_state(
        locked=len(self.celune.voices) < 2,
        can_open_menu=True,
    )


# noinspection PyIncorrectDocstring
def cancel_tutorial(self: _app.CeluneUI, stop_audio: bool = True) -> bool:
    """Cancel pending tutorial actions and any active tutorial typing.

    Args:
        stop_audio: Whether active tutorial playback should be interrupted.

    Returns:
        bool: ``True`` when tutorial work was canceled.
    """
    was_active = self._tutorial_active or bool(self._tutorial_timers)
    if not was_active:
        return False

    self._tutorial_token += 1
    self._tutorial_active = False
    self.celune.is_in_tutorial = False

    for timer in self._tutorial_timers:
        timer.stop()
    self._tutorial_timers.clear()

    if stop_audio and was_active and self.celune is not None:

        def stop_tutorial_audio() -> None:
            try:
                asyncio.run(self.celune.force_stop_speech_async())
            except Exception as exc:
                self.safe_log(
                    _app.format_error_message(
                        _app.string("ui.tutorial_stop_failed"),
                        exc,
                        getattr(self.celune, "log_level", "info"),
                    ),
                    "error",
                )

        threading.Thread(
            target=stop_tutorial_audio,
            daemon=True,
        ).start()

    self._suppress_input_change = True
    try:
        self.input_box.load_text("")
    finally:
        self._suppress_input_change = False
    self.change_input_state(locked=False)
    self.change_voice_lock_state(
        locked=len(self.celune.voices) < 2,
        can_open_menu=True,
    )

    return True


async def action_quit(self: _app.CeluneUI) -> None:
    """Exit through the startup-aware graceful shutdown path."""
    self._graceful_exit(return_code=self._startup_error_exit_code)


def action_help_quit(self: _app.CeluneUI) -> None:
    """Show the Celune-specific hint for the conventional ^C key."""
    self.show_toast(_app.string("ui.ctrl_c_toast"))


# noinspection PyIncorrectDocstring
def show_toast(
    self: _app.CeluneUI,
    msg: str,
    duration: Optional[float] = None,
    *,
    severity: str = "info",
) -> None:
    """Schedule a transient message in the bottom toast widget.

    Args:
        msg: The single-line message to display.
        severity: The theme severity color to apply.
        duration: Seconds to keep the message visible before fading it out.
    """
    self.call_later(_display_toast, self, msg, severity, duration)


def _display_toast(
    self: _app.CeluneUI,
    msg: str,
    severity: str,
    duration: Optional[float],
) -> None:
    """Display a scheduled toast on the Textual application thread."""
    if severity not in {"info", "warning", "error"}:
        severity = "info"
    display_duration = CeluneToast.DEFAULT_DURATION if duration is None else duration
    try:
        toast = self.screen.query_one(CeluneToast)
    except _app.NoMatches:
        toast = CeluneToast()
        self.screen.mount(toast)
        self.screen.call_later(
            toast.show,
            msg,
            display_duration,
            severity=severity,
        )
    else:
        toast.show(msg, display_duration, severity=severity)


def action_toggle_debug_inspector(self: _app.CeluneUI) -> None:
    """Open the inspector only while Celune's active log level is debug."""
    if self.cur_state == "exiting":
        return
    log_level = getattr(self.celune, "log_level", self._startup_log_level)
    if _app.resolve_log_level(log_level, self._startup_log_level) != "debug":
        return
    if isinstance(self.screen, _app.DebugInspectorScreen):
        self.pop_screen()
    else:
        self.push_screen(_app.DebugInspectorScreen(self, self._debug_call_trace))


def open_audition_workspace(self: _app.CeluneUI) -> None:
    """Push the Audition screen after the engine is ready for interaction."""
    from .audition import AuditionScreen

    if self.celune is None or not self.celune_ready:
        self.safe_status(_app.string("audition.runtime_not_ready"), "warning")
        return
    if self.active_workspace != "audition":
        self.enter_audition_workspace()
    if isinstance(self.screen, AuditionScreen):
        return
    self.push_screen(AuditionScreen(self))


def action_toggle_audition_workspace(self: _app.CeluneUI) -> None:
    """Open Audition or return to speech while preserving engine state."""
    from .audition import AuditionScreen

    if self.active_workspace == "audition":
        self.exit_audition_workspace()
        if isinstance(self.screen, AuditionScreen):
            self.pop_screen()
        return
    self.open_audition_workspace()


def enter_audition_workspace(self: _app.CeluneUI) -> None:
    """Enter Audition while preserving the active engine mode and voice.

    Raises:
        RuntimeError: Celune's engine has not been initialized.
    """
    if self.active_workspace == "audition":
        return
    if self.celune is None:
        raise RuntimeError("Audition requires an initialized Celune engine")

    self.audition_return_mode = self.celune.mode
    self._audition_stop_preview = None
    self._audition_cancel_generation = None
    self.active_workspace = "audition"


# noinspection PyIncorrectDocstring
def set_audition_cleanup(
    self: _app.CeluneUI,
    *,
    stop_preview: Optional[Callable[[], None]] = None,
    cancel_generation: Optional[Callable[[], None]] = None,
) -> None:
    """Register the active Audition preview and generation cleanup actions.

    Args:
        stop_preview: Action called first when leaving Audition.
        cancel_generation: Nonblocking action that cancels active generation.

    Raises:
        RuntimeError: No Audition workspace is active.
    """
    if self.active_workspace != "audition":
        raise RuntimeError("Audition cleanup requires the Audition workspace")
    self._audition_stop_preview = stop_preview
    self._audition_cancel_generation = cancel_generation


def exit_audition_workspace(self: _app.CeluneUI) -> bool:
    """Stop Audition work and return to speech without changing the engine.

    Returns:
        bool: Whether an active Audition workspace was exited.
    """
    if self.active_workspace != "audition":
        return False

    cleanups = (self._audition_stop_preview, self._audition_cancel_generation)
    self._audition_stop_preview = None
    self._audition_cancel_generation = None
    for cleanup in cleanups:
        if cleanup is None:
            continue
        try:
            cleanup()
        except Exception as cleanup_error:
            self.safe_log(
                f"Audition cleanup failed: {cleanup_error}",
                "warning",
            )

    self.active_workspace = "speech"
    self.audition_return_mode = None
    return True


# noinspection PyIncorrectDocstring
def on_key(self: _app.CeluneUI, event: _app.events.Key) -> None:
    """Accept input and send text to Celune.

    Args:
        event: The key event received from Textual.
    """
    with contextlib.suppress(EOFError):
        if self.cur_state == "exiting":
            return

        if event.key == "escape" and self._loading_ui_reveal_available:
            event.prevent_default()
            event.stop()
            self._reveal_main_ui()
            return

        if event.key == "escape" and self.active_workspace == "audition":
            event.prevent_default()
            event.stop()
            self.exit_audition_workspace()
            return

        if event.key == "ctrl+q":
            event.prevent_default()
            event.stop()
            self._graceful_exit(return_code=self._startup_error_exit_code)
            return

        if (
            getattr(self.celune, "test_finished", False)
            or getattr(self.celune, "cur_state", None) == "stopped"
        ):
            event.prevent_default()
            event.stop()
            return

        operation_state = getattr(
            self.celune,
            "operation_state",
            OperationState.NORMAL,
        )
        if operation_state is OperationState.DEGRADED:
            if event.key in {"ctrl+j", "ctrl+enter"}:
                event.prevent_default()
                event.stop()
                self._submit_text(self.input_box.text)
                return
            focused = self.focused
            if isinstance(focused, _app.Input) and event.key == "enter":
                event.prevent_default()
                event.stop()
                self._submit_text(self.input_box.text)
                return
            if (
                isinstance(focused, (_app.Input, _app.TextArea))
                and event.key not in _FATAL_TEXT_EDITOR_BLOCKED_KEYS
            ):
                return
            event.prevent_default()
            event.stop()
            return
        if operation_state in {OperationState.FATAL, OperationState.STOPPED}:
            focused = self.focused
            if (
                isinstance(focused, (_app.Input, _app.TextArea))
                and event.key not in _FATAL_TEXT_EDITOR_BLOCKED_KEYS
                and not (event.key == "enter" and isinstance(focused, _app.Input))
            ):
                return
            event.prevent_default()
            event.stop()
            return
        if operation_state is OperationState.SEMI_FATAL:
            if self._active_menu is not None:
                return
            if event.key in {"ctrl+j", "ctrl+enter"}:
                event.prevent_default()
                event.stop()
                self._submit_text(self.input_box.text)
                return
            if event.key.startswith("ctrl+"):
                event.prevent_default()
                event.stop()
            return

        if event.key in {"ctrl+j", "ctrl+enter"} and self.cancel_tutorial():
            event.prevent_default()
            event.stop()
            return

        if event.key == "ctrl+t":
            if self.active_theme_name == "celune_april_fools":
                event.prevent_default()
                return

            next_theme = (
                self.themes[1]
                if self.active_theme_name == self.themes[0]
                else self.themes[0]
            )
            self._apply_theme(next_theme)
            self.celune.config["theme"] = (
                "dark" if self.theme == self.themes[0] else "light"
            )
            with open(_app.config_path(create_parent=True), "w", encoding="utf-8") as f:
                _app.yaml.safe_dump(self.celune.config, f, sort_keys=False)
            self.update_resources()

            event.prevent_default()
            return

        if event.key == "ctrl+r":
            if self._is_agent_test_mode():
                event.prevent_default()
                event.stop()
                return
            if getattr(self.celune, "sleeping", False):
                self._cancel_sleep_timer()
                self.safe_status(_app.string("status.waking_up"))
                self.change_input_state(locked=True)
                self.wake_from_sleep()
                event.prevent_default()
                event.stop()
                return
            if getattr(self.celune, "cur_state", "") == "waking":
                event.prevent_default()
                event.stop()
                return
            if self.is_voice_conversion_mode():
                recording_toggled = self.toggle_vc_recording()
            else:
                recording_toggled = self.toggle_persona_recording()
            if recording_toggled:
                event.prevent_default()
                event.stop()
            return

        if event.key == "ctrl+j" and self._submit_text(self.input_box.text):
            event.prevent_default()
            event.stop()


# noinspection PyIncorrectDocstring
def on_button_pressed(self: _app.CeluneUI, event: _app.Button.Pressed) -> None:
    """Change Celune's tone or open the Audition workspace.

    Args:
        event: The button press event emitted by Textual.
    """
    if self.cur_state == "exiting":
        return
    if event.button.id == "audition-button":
        event.stop()
        self.action_toggle_audition_workspace()
        return

    celune = self.celune
    if celune is None or getattr(celune, "test_finished", False):
        return

    operation_state = getattr(
        celune,
        "operation_state",
        OperationState.NORMAL,
    )
    if operation_state is not OperationState.NORMAL and not (
        operation_state is OperationState.SEMI_FATAL and self._active_menu is not None
    ):
        return

    if self._is_agent_test_mode():
        return

    if celune.is_in_tutorial:
        return

    if event.button == self.vc_mode_button:
        if self.is_voice_conversion_mode():
            self.set_vc_f0_condition(
                not bool(getattr(celune, "vc_f0_condition", False))
            )
        return

    if event.button != self.style_button:
        return

    if len(celune.voices) == 0 or not self.celune_styles:
        self.safe_log(_app.string("ui.no_voices_loaded"), "warning")
        self.change_voice_lock_state(locked=True)
        return

    if not self.celune_ready and not getattr(celune.backend, "is_fake", False):
        self.safe_log(_app.string("ui.core_engine_not_loaded"), "warning")
        self.change_voice_lock_state(locked=True)
        return

    self.style_index = (self.style_index + 1) % len(self.celune_styles)
    next_voice = self.celune_styles[self.style_index]
    threading.Thread(
        target=celune.set_voice,
        args=(next_voice,),
        daemon=True,
    ).start()


async def on_unmount(self: _app.CeluneUI) -> None:
    """Unload Celune."""
    restarting = self.cur_state == "restarting"
    if not restarting:
        self.cur_state = "exiting"
    self._interaction_state.graceful_exit_started = True
    listener = self._control_event_listener
    self._control_event_listener = None
    if listener is not None:
        self._run_shutdown_step(listener.stop)
    if not self._is_ui_test_mode():
        from ..registry.consent import set_model_consent_handler

        self._run_shutdown_step(lambda: set_model_consent_handler(None))

    response_queue = self._agent_test_response_queue
    if response_queue is not None:
        self._agent_test_response_queue = None
        with contextlib.suppress(queue_module.Full):
            response_queue.put_nowait(None)
    self._run_shutdown_step(self._cancel_sleep_timer)
    self._run_shutdown_step(self._clear_caption_timers)
    self._run_shutdown_step(
        lambda: self._set_terminal_status(
            "restarting" if restarting else "exiting",
            _app.string(
                "osc.action_restarting" if restarting else "osc.action_exiting"
            ),
        )
    )
    if _app.ui_resources is not None and not self._is_ui_test_mode():
        try:
            await _app.ui_resources.stop_gpu_usage_worker()
        except Exception as exc:
            self._report_shutdown_error(exc)
    self._run_shutdown_step(self._shutdown_runtime)

    if self._runtime_log_capture_enabled:
        self._run_shutdown_step(self._disable_runtime_log_capture)

    self._run_shutdown_step(lambda: self._debug_call_trace.set_enabled(False))
    self.release_instance()


def tts_idle(self: _app.CeluneUI) -> None:
    """Reset UI state after Celune stops talking."""
    self._hide_caption_widgets()
    celune = self.celune
    if celune is None:
        return
    if getattr(celune, "test_finished", False):
        self.change_input_state(locked=True)
        self.change_voice_lock_state(locked=True)
        if self.input_box is not None:
            self.input_box.placeholder = _app.string("ui.stopped_placeholder")
        self.safe_status(_app.string("status.stopped"), "sleeping")
        return
    if self._is_agent_test_mode():
        self.change_input_state(locked=self._agent_test_response_queue is None)
        self.change_voice_lock_state(locked=True)
        return
    if self.cur_state in {"exiting", "error"} or not self.celune_ready:
        if self.input_box is not None:
            self.input_box.placeholder = _app.string("ui.wait_placeholder")
        self.change_voice_lock_state(locked=True)
        return
    if celune.cur_state in {"reloading", "waking"}:
        self.change_input_state(locked=True)
        self.change_voice_lock_state(locked=True)
        if celune.cur_state == "waking":
            self.safe_status(_app.string("status.waking_up"))
        return
    celune.locked = False
    if celune.sleeping:
        self.safe_status(_app.string("status.sleeping"), "sleeping")
        return
    runtime = getattr(celune, "agent_runtime", None)
    active_task = runtime.get_active_task("default") if runtime is not None else None
    display_task = active_task
    if runtime is not None and active_task is None and self._agent_task_id is not None:
        with contextlib.suppress(ValueError):
            previous_task = runtime.get_task(self._agent_task_id)
            if previous_task.is_terminal:
                self._agent_task_id = None
                self._agent_status_signature = None
            else:
                display_task = previous_task
    if getattr(celune, "_maintain_status_after_playback", False):
        celune._maintain_status_after_playback = False
        if display_task is not None and not display_task.is_terminal:
            self._agent_status_signature = None
            self._refresh_agent_status()
            return
    celune.cur_state = "idle"
    self.safe_progress(None, None)
    if celune.is_in_tutorial:
        self.input_box.placeholder = _app.string("ui.tutorial_placeholder")
        self.change_voice_lock_state(locked=True)
    else:
        self.change_input_state(locked=False)
        self.change_voice_lock_state(
            locked=len(celune.voices) < 2,
            can_open_menu=True,
        )
    self.safe_status(_app.string("status.idle"))
    self._schedule_sleep_timer()


def tts_queue_avail(self: _app.CeluneUI) -> None:
    """Keep controls locked while Celune plays generated speech."""
    celune = self.celune
    if (
        celune is None
        or getattr(celune, "test_finished", False)
        or self._is_agent_test_mode()
    ):
        return
    if self.cur_state in {"exiting", "error"} or not self.celune_ready:
        return
    celune.locked = False
    self._cancel_sleep_timer()
    runtime = getattr(celune, "agent_runtime", None)
    active_task = runtime.get_active_task("default") if runtime is not None else None
    waiting_task = active_task
    if waiting_task is None and runtime is not None and self._agent_task_id is not None:
        with contextlib.suppress(ValueError):
            previous_task = runtime.get_task(self._agent_task_id)
            if previous_task.state in {
                AgentTaskState.AWAITING_APPROVAL,
                AgentTaskState.AWAITING_CHOICE,
            }:
                waiting_task = previous_task
    if waiting_task is not None and waiting_task.state in {
        AgentTaskState.AWAITING_APPROVAL,
        AgentTaskState.AWAITING_CHOICE,
    }:
        self._agent_task_id = waiting_task.task_id
        self._agent_status_signature = None
        self._refresh_agent_status()
    elif active_task is not None:
        self._agent_task_id = active_task.task_id
        self._refresh_agent_status()
    else:
        self.safe_status(_app.string("status.speaking"))
    self.change_input_state(locked=True)
    self.change_voice_lock_state(locked=True)
    if celune.is_in_tutorial:
        self.input_box.placeholder = _app.string("ui.tutorial_placeholder")


# noinspection PyIncorrectDocstring
def error(self: _app.CeluneUI, message: str) -> None:
    """Show an error status and retain full startup failure details.

    Args:
        message: The error text to display.
    """
    if self.cur_state == "exiting":
        return
    if not self.celune_ready:
        self._latest_startup_error = message
        message = message.partition("\n")[0]
    self._hide_caption_widgets()
    self.safe_status(message, "error")
    celune = self.celune
    if celune is not None and celune.cur_state == "idle" and not celune.locked:
        self.change_input_state(locked=False)


# noinspection PyIncorrectDocstring
def on_text_area_changed(self: _app.CeluneUI, event: _app.TextArea.Changed) -> None:
    """Monitor text area changes and perform actions.

    Args:
        event: The Textual text-area change event.
    """
    if self.cur_state == "exiting":
        return

    if self._suppress_input_change:
        return

    if event.text_area.id != "input":
        return

    text = event.text_area.text
    if self.celune.sleeping and text.strip():
        self._submit_text(text, process_commands=False)
        return

    line_count = text.count("\n") + 1
    min_lines = 1
    max_lines = 8

    visible_lines = max(min_lines, min(line_count, max_lines))
    event.text_area.styles.height = visible_lines + 2

    if self.consume_on_boundary and text and text[-1] in ".!?":
        if text in ".!?":
            return
        self.consume_buffer(len(text))


def _signal_handler(
    self: _app.CeluneUI, sig: int, frame: Optional[types.FrameType]
) -> None:
    """Handle incoming signals."""
    from ..utils import discard

    discard(frame)

    if SIGTSTP is not None and sig == SIGTSTP:
        return

    action = "restart" if sig == getattr(signal, "SIGUSR2", None) else "shutdown"
    self.post_message(_app.LifecycleControlMessage(action))


def _install_windows_signal_handler(self: _app.CeluneUI) -> None:
    """Install Windows console shutdown handler."""
    winfunctype = getattr(ctypes, "WINFUNCTYPE", None)
    windll = getattr(ctypes, "windll", None)

    if winfunctype is None or windll is None:
        return

    handler_type = winfunctype(ctypes.c_bool, ctypes.c_uint)
    self._windows_signal_handler = handler_type(self._signal_handler_windows)

    windll.kernel32.SetConsoleCtrlHandler(
        self._windows_signal_handler,
        True,
    )


def _signal_handler_windows(self: _app.CeluneUI, sig: int) -> bool:
    """Handle incoming Windows signals."""
    if sig in (2, 5, 6):
        self._shutdown_from_windows_signal()
        return True
    return False


def _shutdown_from_windows_signal(self: _app.CeluneUI) -> None:
    """Queue graceful shutdown from a Windows console callback thread."""
    if not self.post_message(_app.LifecycleControlMessage("shutdown")):
        self._run_shutdown_step(self._shutdown_runtime)


def _hide_scrollbars_for_exit(self: _app.CeluneUI) -> None:
    """Hide mounted scrollbars before painting the final transparent frame."""
    # noinspection PyBroadException
    try:
        screen = self.screen
        widgets = (screen, *screen.query(_app.Widget))
    except Exception:
        return

    for widget in widgets:
        with contextlib.suppress(Exception):
            widget.styles.scrollbar_size_vertical = 0
            widget.styles.scrollbar_size_horizontal = 0
            widget.show_vertical_scrollbar = False
            widget.show_horizontal_scrollbar = False
            for scrollbar_name in (
                "_vertical_scrollbar",
                "_horizontal_scrollbar",
                "_scrollbar_corner",
            ):
                scrollbar = getattr(widget, scrollbar_name, None)
                if scrollbar is not None:
                    scrollbar.display = False
            widget.refresh(layout=True, repaint=True)


def _graceful_exit(self: _app.CeluneUI, return_code: Optional[int] = None) -> None:
    """Exit from Celune gracefully.

    Args:
        return_code: Optional value for Textual to return after shutdown.
    """
    interaction_state = self._interaction_state
    if interaction_state.graceful_exit_started:
        return
    interaction_state.graceful_exit_started = True
    if interaction_state.lifecycle_action is None:
        interaction_state.lifecycle_action = (
            "restart" if self.cur_state == "restarting" else "shutdown"
        )
    if self.cur_state != "restarting":
        self.cur_state = "exiting"

    def finish_exit() -> None:
        """Finish shutdown after the visible UI has faded away."""
        self._run_shutdown_step(self._shutdown_runtime)
        if return_code is None:
            self.exit()
        else:
            self.exit(return_code=return_code)

    def fade_out() -> None:
        """Fade the mounted Textual screen before requesting unmount."""

        def finish_fade() -> None:
            """Paint one final fully transparent frame before unmounting."""
            # noinspection PyBroadException
            try:
                self._hide_scrollbars_for_exit()
                self.screen.styles.opacity = 0.0
                self.screen.refresh(repaint=True)
                self.call_after_refresh(finish_exit)
            except Exception:
                finish_exit()

        # noinspection PyBroadException
        try:
            self._animate_opacity(
                self.screen,
                0.0,
                on_complete=finish_fade,
                duration=_app.EXIT_FADE_SECONDS,
            )
        except Exception:
            finish_exit()

    if threading.current_thread() is threading.main_thread():
        fade_out()
        return

    try:
        self.call_from_thread(fade_out)
    except RuntimeError:
        finish_exit()


def _run_shutdown_step(self: _app.CeluneUI, callback: Callable[[], None]) -> None:
    """Run one shutdown action without allowing cleanup to crash the UI."""
    try:
        callback()
    except Exception as exc:
        self._report_shutdown_error(exc)


def _report_shutdown_error(self: _app.CeluneUI, exc: Exception) -> None:
    """Write a shutdown error to both the log and original terminal stream."""
    log_level = getattr(
        self.celune,
        "log_level",
        self._startup_log_level,
    )
    message = _app.format_error_message(
        _app.string("celune.internal_error"),
        exc,
        _app.resolve_log_level(log_level, self._startup_log_level),
    )
    with contextlib.suppress(Exception):
        self._persist_log_entry(message, "error")

    stream = self._old_stderr or sys.__stderr__
    if stream is None:
        return
    with contextlib.suppress(OSError, ValueError):
        stream.write(f"{message}\n")
        stream.flush()


def _shutdown_runtime(self: _app.CeluneUI) -> None:
    """Stop live input and close the core at most once."""
    with self._interaction_state.runtime_shutdown_lock:
        if self._interaction_state.runtime_shutdown_complete:
            return
        try:
            if not self._is_ui_test_mode():
                try:
                    self._shutdown_live_vc_recording()
                except Exception as exc:
                    self._report_shutdown_error(exc)
            try:
                self._unbind_agent_events()
            except Exception as exc:
                self._report_shutdown_error(exc)
            try:
                if self.celune is not None:
                    self.celune.close()
            except Exception as exc:
                self._report_shutdown_error(exc)
        finally:
            self._interaction_state.runtime_shutdown_complete = True


def graceful_exit(self: _app.CeluneUI) -> None:
    """Exit the UI through the same graceful shutdown path as internal callers."""
    self._graceful_exit()


def tutorial_token(self: _app.CeluneUI) -> int:
    """Return the active tutorial cancellation token.

    Returns:
        int: The tutorial token currently used to invalidate pending tutorial work.
    """
    return self._tutorial_token


def tutorial_active(self: _app.CeluneUI) -> bool:
    """Return whether a tutorial flow is currently active.

    Returns:
        bool: ``True`` when tutorial work is active, otherwise ``False``.
    """
    return self._tutorial_active


def _split_command_input(text: str) -> list[str]:
    """Split one slash-command string into a command name and arguments."""
    posix = os.name != "nt"
    parts = shlex.split(text, posix=posix)
    if posix:
        return parts

    normalized: list[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] and part[0] in {"'", '"'}:
            normalized.append(part[1:-1])
        else:
            normalized.append(part)
    return normalized


def split_command_input(text: str) -> list[str]:
    """Split one slash-command string into a command name and arguments.

    Args:
        text: The command input to split.

    Returns:
        list[str]: The parsed command name followed by its arguments.
    """
    posix = os.name != "nt"
    parts = shlex.split(text, posix=posix)
    if posix:
        return parts

    normalized: list[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] and part[0] in {"'", '"'}:
            normalized.append(part[1:-1])
        else:
            normalized.append(part)
    return normalized


class InteractionHooks:
    """Expose explicit Textual hooks for the owning UI subsystem."""

    def _close_menu(self) -> None:
        """Delegate to the interaction implementation."""
        return _close_menu(cast(_app.CeluneUI, self))

    @staticmethod
    def _config_autocomplete(
        path: tuple[str, ...], value: _app.JSONSerializable
    ) -> Optional[tuple[_app.JSONSerializable, ...]]:
        """Delegate to the interaction implementation."""
        return _config_autocomplete(path, value)

    @staticmethod
    def _config_explanation(path: tuple[str, ...]) -> str:
        """Delegate to the interaction implementation."""
        return _config_explanation(path)

    def _graceful_exit(self, return_code: Optional[int] = None) -> None:
        """Delegate to the interaction implementation."""
        return _graceful_exit(cast(_app.CeluneUI, self), return_code)

    def _hide_scrollbars_for_exit(self) -> None:
        """Delegate to the interaction implementation."""
        return _hide_scrollbars_for_exit(cast(_app.CeluneUI, self))

    def _install_windows_signal_handler(self) -> None:
        """Delegate to the interaction implementation."""
        return _install_windows_signal_handler(cast(_app.CeluneUI, self))

    @staticmethod
    def _menu_footer(
        option: _app.SelectMenuOption,
        *,
        option_count: int,
        confirm_hint: str,
        include_search: bool,
    ) -> str:
        """Delegate to the interaction implementation."""
        return _menu_footer(
            option,
            option_count=option_count,
            confirm_hint=confirm_hint,
            include_search=include_search,
        )

    def _report_shutdown_error(self, exc: Exception) -> None:
        """Delegate to the interaction implementation."""
        return _report_shutdown_error(cast(_app.CeluneUI, self), exc)

    def _run_shutdown_step(self, callback: Callable[[], None]) -> None:
        """Delegate to the interaction implementation."""
        return _run_shutdown_step(cast(_app.CeluneUI, self), callback)

    def _request_restart(self) -> None:
        """Delegate to the graceful restart implementation."""
        return _request_restart(cast(_app.CeluneUI, self))

    def _save_settings(self, menu: _app.SelectMenuWidget) -> None:
        """Delegate to the interaction implementation."""
        return _save_settings(cast(_app.CeluneUI, self), menu)

    @staticmethod
    def _set_config_value(
        config: dict[str, _app.JSONSerializable],
        path: tuple[str, ...],
        value: _app.JSONSerializable,
    ) -> None:
        """Delegate to the interaction implementation."""
        return _set_config_value(config, path, value)

    def _show_menu(
        self,
        menu: _app.SelectMenuWidget,
        menu_kind: str,
        *,
        preview: bool = False,
    ) -> None:
        """Delegate menu opening with optional result discard for previews."""
        return _show_menu(cast(_app.CeluneUI, self), menu, menu_kind, preview=preview)

    def _shutdown_from_windows_signal(self) -> None:
        """Delegate to the interaction implementation."""
        return _shutdown_from_windows_signal(cast(_app.CeluneUI, self))

    def _shutdown_live_vc_recording(self) -> None:
        """Delegate to the interaction implementation."""
        return _shutdown_live_vc_recording(cast(_app.CeluneUI, self))

    def _shutdown_runtime(self) -> None:
        """Delegate to the interaction implementation."""
        return _shutdown_runtime(cast(_app.CeluneUI, self))

    def _signal_handler(self, sig: int, frame: Optional[types.FrameType]) -> None:
        """Delegate to the interaction implementation."""
        return _signal_handler(cast(_app.CeluneUI, self), sig, frame)

    def _signal_handler_windows(self, sig: int) -> bool:
        """Delegate to the interaction implementation."""
        return _signal_handler_windows(cast(_app.CeluneUI, self), sig)

    @staticmethod
    def _split_command_input(text: str) -> list[str]:
        """Delegate to the interaction implementation."""
        return _split_command_input(text)

    def _start_vc_recording(self) -> bool:
        """Delegate to the interaction implementation."""
        return _start_vc_recording(cast(_app.CeluneUI, self))

    def _submit_text(self, text: str, process_commands: bool = True) -> bool:
        """Delegate to the interaction implementation."""
        return _submit_text(cast(_app.CeluneUI, self), text, process_commands)

    async def action_quit(self) -> None:
        """Delegate to the interaction implementation."""
        return await action_quit(cast(_app.CeluneUI, self))

    def action_help_quit(self) -> None:
        """Delegate Textual's ^C hint to the Celune toast."""
        return action_help_quit(cast(_app.CeluneUI, self))

    def action_toggle_debug_inspector(self) -> None:
        """Delegate the debug-inspector binding to the interaction module."""
        return action_toggle_debug_inspector(cast(_app.CeluneUI, self))

    def action_toggle_audition_workspace(self) -> None:
        """Delegate the Audition workspace binding to the interaction module."""
        return action_toggle_audition_workspace(cast(_app.CeluneUI, self))

    def open_audition_workspace(self) -> None:
        """Delegate Audition screen creation to the interaction implementation."""
        return open_audition_workspace(cast(_app.CeluneUI, self))

    def enter_audition_workspace(self) -> None:
        """Delegate Audition entry to the interaction implementation."""
        return enter_audition_workspace(cast(_app.CeluneUI, self))

    def exit_audition_workspace(self) -> bool:
        """Delegate Audition cleanup and return to the speech workspace."""
        return exit_audition_workspace(cast(_app.CeluneUI, self))

    def set_audition_cleanup(
        self,
        *,
        stop_preview: Optional[Callable[[], None]] = None,
        cancel_generation: Optional[Callable[[], None]] = None,
    ) -> None:
        """Delegate Audition preview and generation cleanup registration."""
        return set_audition_cleanup(
            cast(_app.CeluneUI, self),
            stop_preview=stop_preview,
            cancel_generation=cancel_generation,
        )

    def begin_tutorial(self) -> None:
        """Delegate to the interaction implementation."""
        return begin_tutorial(cast(_app.CeluneUI, self))

    def cancel_tutorial(self, stop_audio: bool = True) -> bool:
        """Delegate to the interaction implementation."""
        return cancel_tutorial(cast(_app.CeluneUI, self), stop_audio)

    @staticmethod
    def config_label(path: tuple[str, ...]) -> str:
        """Delegate to the interaction implementation."""
        return config_label(path)

    def consume_buffer(self, text_len: int) -> None:
        """Delegate to the interaction implementation."""
        return consume_buffer(cast(_app.CeluneUI, self), text_len)

    def error(self, message: str) -> None:
        """Delegate to the interaction implementation."""
        return error(cast(_app.CeluneUI, self), message)

    def finish_tutorial(self) -> None:
        """Delegate to the interaction implementation."""
        return finish_tutorial(cast(_app.CeluneUI, self))

    def graceful_exit(self) -> None:
        """Delegate to the interaction implementation."""
        return graceful_exit(cast(_app.CeluneUI, self))

    @staticmethod
    def iter_config_values(
        config: dict[str, _app.JSONSerializable],
        prefix: tuple[str, ...] = (),
    ) -> Iterator[tuple[tuple[str, ...], _app.JSONSerializable]]:
        """Delegate to the interaction implementation."""
        return iter_config_values(config, prefix)

    def on_button_pressed(self, event: _app.Button.Pressed) -> None:
        """Delegate to the interaction implementation."""
        return on_button_pressed(cast(_app.CeluneUI, self), event)

    def on_key(self, event: _app.events.Key) -> None:
        """Delegate to the interaction implementation."""
        return on_key(cast(_app.CeluneUI, self), event)

    def on_lifecycle_control_message(self, event: _app.LifecycleControlMessage) -> None:
        """Apply queued lifecycle requests on the UI thread."""
        return on_lifecycle_control_message(cast(_app.CeluneUI, self), event)

    def on_select_menu_widget_cancelled(
        self, event: _app.SelectMenuWidget.Cancelled
    ) -> None:
        """Delegate to the interaction implementation."""
        return on_select_menu_widget_cancelled(cast(_app.CeluneUI, self), event)

    def on_select_menu_widget_confirmed(
        self, event: _app.SelectMenuWidget.Confirmed
    ) -> None:
        """Delegate to the interaction implementation."""
        return on_select_menu_widget_confirmed(cast(_app.CeluneUI, self), event)

    def on_text_area_changed(self, event: _app.TextArea.Changed) -> None:
        """Delegate to the interaction implementation."""
        return on_text_area_changed(cast(_app.CeluneUI, self), event)

    async def on_unmount(self) -> None:
        """Delegate to the interaction implementation."""
        await on_unmount(cast(_app.CeluneUI, self))

    def on_voice_button_held(self, event: _app.VoiceButton.Held) -> None:
        """Delegate to the interaction implementation."""
        return on_voice_button_held(cast(_app.CeluneUI, self), event)

    def open_settings_menu(self, *, preview: bool = False) -> None:
        """Delegate configuration-menu opening or its no-op preview."""
        return open_settings_menu(cast(_app.CeluneUI, self), preview=preview)

    def open_voice_menu(self, *, preview: bool = False) -> None:
        """Delegate voice-menu opening or its no-op preview."""
        return open_voice_menu(cast(_app.CeluneUI, self), preview=preview)

    def show_toast(
        self,
        msg: str,
        duration: Optional[float] = None,
        *,
        severity: str = "info",
    ) -> None:
        """Delegate transient message display to the interaction implementation."""
        return show_toast(cast(_app.CeluneUI, self), msg, duration, severity=severity)

    def process_command(self, command: str, args: list[str]) -> None:
        """Delegate to the interaction implementation."""
        return process_command(cast(_app.CeluneUI, self), command, args)

    def request_agent_test_response(
        self, prompt: str, timeout_seconds: float = 120.0
    ) -> Optional[str]:
        """Delegate to the interaction implementation."""
        return request_agent_test_response(
            cast(_app.CeluneUI, self), prompt, timeout_seconds
        )

    @staticmethod
    def split_command_input(text: str) -> list[str]:
        """Delegate to the interaction implementation."""
        return split_command_input(text)

    def stop_vc_debug_capture(
        self, announce: bool = True, discard_pending: bool = False
    ) -> bool:
        """Delegate to the interaction implementation."""
        return stop_vc_debug_capture(
            cast(_app.CeluneUI, self), announce, discard_pending
        )

    def toggle_vc_recording(self) -> bool:
        """Delegate to the interaction implementation."""
        return toggle_vc_recording(cast(_app.CeluneUI, self))

    def tts_idle(self) -> None:
        """Delegate to the interaction implementation."""
        return tts_idle(cast(_app.CeluneUI, self))

    def tts_log(
        self,
        msg: str,
        severity: str = "info",
        *,
        loglevel: _app.LogLevel = "info",
    ) -> None:
        """Delegate to the interaction implementation."""
        return tts_log(cast(_app.CeluneUI, self), msg, severity, loglevel=loglevel)

    def tts_queue_avail(self) -> None:
        """Delegate to the interaction implementation."""
        return tts_queue_avail(cast(_app.CeluneUI, self))

    def tts_voice_changed(self, name: str) -> None:
        """Delegate to the interaction implementation."""
        return tts_voice_changed(cast(_app.CeluneUI, self), name)

    def tutorial_active(self) -> bool:
        """Delegate to the interaction implementation."""
        return tutorial_active(cast(_app.CeluneUI, self))

    def tutorial_after(self, delay: float, callback: Callable[[], None]) -> None:
        """Delegate to the interaction implementation."""
        return tutorial_after(cast(_app.CeluneUI, self), delay, callback)

    def tutorial_token(self) -> int:
        """Delegate to the interaction implementation."""
        return tutorial_token(cast(_app.CeluneUI, self))
