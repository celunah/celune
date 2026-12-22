# SPDX-License-Identifier: Apache-2.0
"""Celune core sleep mode handler methods."""

from __future__ import annotations

import gc
import threading
import contextlib
from typing import TYPE_CHECKING, cast

import torch
from transformers.modeling_utils import PreTrainedModel

from ..constants import APP_NAME
from . import voice as core_voice
from . import reload as core_reload
from .reload import dispose_backend
from ..i18n import string, tagged_string
from ..utils import format_error_message
from . import lifecycle as core_lifecycle
from ..exceptions import NotAvailableError
from ..persona.impl import persona_enabled
from ..config import config_int, config_value
from ..vram import is_cuda_out_of_memory, release_cuda_after_oom

if TYPE_CHECKING:
    from ..celune import Celune


def unload_normalizer_state(self: Celune, release_cuda_cache: bool = True) -> None:
    """Unload only CeluneNorm components and release unused memory.

    Args:
        release_cuda_cache: Whether to synchronize CUDA and release cached accelerator blocks.
    """
    core_lifecycle.unload_normalizer_components(self)
    gc.collect()

    if release_cuda_cache and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            torch.cuda.synchronize()
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


def _sleep_config(self: Celune) -> tuple[bool, int, dict[str, bool]]:
    """Return sleep enablement, timeout, and unload settings."""
    sleep_config = config_value(self.config, "sleep", {})
    if isinstance(sleep_config, bool):
        return (
            sleep_config,
            10,
            {
                "persona": True,
                "normalizer": True,
                "tts": False,
                "vc": False,
            },
        )

    if not isinstance(sleep_config, dict):
        sleep_config = {}

    unload_config = sleep_config.get("unload", {})
    if not isinstance(unload_config, dict):
        unload_config = {}

    try:
        timeout = config_int(sleep_config.get("timeout", 10), 10)
    except (TypeError, ValueError):
        timeout = 10

    unload_tts = bool(unload_config.get("tts", False))

    return (
        bool(sleep_config.get("enabled", False)),
        max(1, timeout),
        {
            "persona": bool(unload_config.get("persona", True)),
            "normalizer": bool(unload_config.get("normalizer", True)),
            "tts": unload_tts,
            "vc": bool(unload_config.get("vc", unload_tts)),
        },
    )


def sleep_enabled(self: Celune) -> bool:
    """Return whether automatic sleep mode is enabled.

    Returns:
        bool: Whether automatic sleep mode is enabled.
    """
    enabled, _, _ = _sleep_config(self)
    return enabled


def sleep_timeout_seconds(self: Celune) -> float:
    """Return the configured idle timeout in seconds.

    Returns:
        float: The configured idle timeout in seconds.
    """
    _, timeout_minutes, _ = _sleep_config(self)
    return timeout_minutes * 60.0


def enter_sleep_mode(self: Celune) -> bool:
    """Put Celune to sleep and unload models according to configuration.

    Returns:
        bool: Whether Celune was put to sleep.
    """
    enabled, _, unload = _sleep_config(self)
    self.log(
        f"[SLEEP] enter requested enabled={enabled} sleeping={self.sleeping} "
        f"unload={unload}",
        loglevel="debug",
    )
    if not enabled or self.sleeping:
        return False

    with self.say_lock:
        playback_active = core_voice.any_playback_active(self)
        if (
            self.locked
            or self.cur_state
            in {
                "generating",
                "speaking",
                "reloading",
            }
            or playback_active
        ):
            self.log(
                "[SLEEP] enter deferred "
                f"locked={self.locked} state={self.cur_state} "
                f"playback_active={playback_active} "
                f"playback_sources={len(self.playback_source_meta)} "
                f"playback_done={self.playback_done.is_set()}",
                loglevel="debug",
            )
            return False
        self.sleeping = True
        self.loaded = False
        self.cur_state = "sleeping"
        if self.glow is not None:
            self.glow.sleep()

    from . import listening as core_listening

    core_listening.cancel_voice_session(self)
    core_listening.cancel_persona_recording(self)
    if not core_voice.try_play_signal(self, "sleeping"):
        self.log(
            string("celune.sleeping_signal_failed"),
            "warning",
            loglevel="verbose",
        )

    self._ready_announced = False
    self.model_ready.clear()
    try:
        self.progress_callback(0, 1)

        with (
            self._wake_background_lock,
            self._model_lock,
        ):
            if unload["persona"]:
                core_lifecycle.unload_persona_state(self)

            if unload["tts"]:
                self.unload_runtime_state(
                    include_normalizer=unload["normalizer"],
                    include_vc=unload["vc"],
                    close_backends=True,
                    release_cuda_cache=False,
                )
                self.model_name = ""
            elif unload["normalizer"]:
                self.unload_normalizer_state(release_cuda_cache=False)

            if unload["vc"] and not unload["tts"] and self.vc_backend is not None:
                dispose_backend(self.vc_backend, release_cuda_cache=False)
    finally:
        self.model_ready.set()

    self.log("[SLEEP] enter complete model_ready=True", loglevel="debug")
    return True


def wake_from_sleep(self: Celune) -> bool:
    """Wake Celune and reload anything unloaded by sleep mode.

    Returns:
        bool: Whether Celune was woken up from sleep.

    Raises:
        NotAvailableError: Celune has no valid model ID to reload after waking up.
        WarmupError: Celune cannot warm up after waking up.
    """
    with self._wake_lock:
        self.log(
            f"[SLEEP] wake requested sleeping={self.sleeping}",
            loglevel="debug",
        )
        if not self.sleeping:
            return True

        _, _, unload = _sleep_config(self)
        self.model_ready.clear()
        self.status_callback(string("status.waking_up"))
        self.progress_callback(None, None)
        self.cur_state = "waking"

        try:
            self.change_input_state_callback(locked=True)
            self.change_voice_lock_state_callback(locked=True)
            with self._model_lock:
                if core_lifecycle.is_voice_conversion_mode(self):
                    if self.vc_backend is None:
                        raise NotAvailableError(
                            "cannot wake without a configured voice conversion backend"
                        )
                    if unload["vc"] and core_reload.recreate_vc_backend(self):
                        self.log("[SLEEP] Recreated VC backend", loglevel="verbose")
                    self.vc_backend.preload_models()
                else:
                    from .loading import warmup

                    if unload["tts"]:
                        if self.backend is not None:
                            try:
                                if core_reload.recreate_tts_backend(self):
                                    self.log(
                                        "[SLEEP] Recreated TTS backend",
                                        loglevel="verbose",
                                    )
                            except Exception as error:
                                failed_backend = self.backend
                                self.backend = None
                                self.tts_backend = ""
                                self.backend_pipe.clear("left")
                                self.log(
                                    format_error_message(
                                        string(
                                            "inference.tts_startup_failed",
                                            backend=getattr(
                                                failed_backend, "name", "unknown"
                                            ),
                                            failure=str(error),
                                        ),
                                        error,
                                        self.log_level,
                                    ),
                                    "warning",
                                )
                        if self.right_backend is not None:
                            try:
                                core_reload.recreate_right_backend(self)
                            except Exception as error:
                                failed_backend = self.right_backend
                                self.right_backend = None
                                self.backend_pipe.clear("right")
                                self.log(
                                    format_error_message(
                                        string(
                                            "inference.tts_startup_failed",
                                            backend=getattr(
                                                failed_backend, "name", "unknown"
                                            ),
                                            failure=str(error),
                                        ),
                                        error,
                                        self.log_level,
                                    ),
                                    "warning",
                                )
                    active_backend = self.backend or self.right_backend
                    if active_backend is None:
                        raise NotAvailableError(
                            "cannot wake without an available backend slot"
                        )
                    active_voice = self.current_voice or (
                        self.voices[0] if self.voices else active_backend.default_voice
                    )
                    if active_voice is None:
                        raise NotAvailableError("cannot wake without an active voice")

                    active_model = (
                        self.model
                        if active_backend is self.backend
                        else active_backend.model
                    )
                    if unload["tts"] or active_model is None:
                        model_id = active_backend.model_id_for_voice(active_voice)
                        self.log(
                            tagged_string(
                                "celune.model_loading",
                                "SLEEP",
                                model=model_id,
                            ),
                            loglevel="verbose",
                        )
                        active_model = active_backend.load_model(model_id)
                        active_backend.model = active_model
                        if active_backend is self.backend:
                            self.model = active_model
                            self.model_name = model_id
                        if active_backend is self.backend:
                            warmup_ok = warmup(self)
                        else:
                            warmup_ok = warmup(
                                self,
                                backend=active_backend,
                                model=active_model,
                                voice=active_voice,
                            )
                        if not warmup_ok:
                            core_reload.raise_warmup_error(
                                self,
                                "warmup failed after sleep",
                            )
                        if active_backend is self.backend:
                            self.backend_pipe.assign("left", "tts", active_backend)
                        else:
                            self.backend_pipe.assign("right", "singing", active_backend)

                    if (
                        self.backend is not None
                        and self.right_backend is not None
                        and self.right_backend.model is None
                    ):
                        singer_model = self.right_backend.load_default_model()
                        if not warmup(
                            self,
                            backend=self.right_backend,
                            model=cast(PreTrainedModel, singer_model),
                            voice=self.current_voice,
                        ):
                            core_reload.raise_warmup_error(
                                self,
                                "singing warmup failed after sleep",
                            )
                        self.backend_pipe.assign("right", "singing", self.right_backend)

                is_voice_conversion = core_lifecycle.is_voice_conversion_mode(self)
                if (
                    not is_voice_conversion
                    and unload["persona"]
                    and persona_enabled(self.config)
                ):
                    self.vision = core_lifecycle.persona_conn(self)
                    self.persona_ready = False

                self.loaded = True
                self.sleeping = False
                self.cur_state = "idle"
                if self.glow is not None:
                    self.glow.wake()

            self.progress_callback(1, 1)
            self.status_callback(string("status.idle"))
            self.change_input_state_callback(locked=False)
            self.change_voice_lock_state_callback(locked=len(self.voices) < 2)
            self.log("[SLEEP] wake complete state=idle", loglevel="debug")
            if not is_voice_conversion:
                _start_wake_background_jobs(self, unload)
            return True
        except Exception as error:
            cuda_oom = is_cuda_out_of_memory(error)
            if cuda_oom:
                backend = self.backend or self.right_backend
                if backend is not None:
                    with contextlib.suppress(Exception):
                        backend.unload_model()
                self.model = None
                self.model_name = ""
                release_cuda_after_oom()
                self.sleeping = True
                self.cur_state = "sleeping"
            else:
                self.fatal()
            self.log(
                format_error_message(
                    tagged_string("celune.wake_error", "WAKE ERROR"),
                    error,
                    self.log_level,
                ),
                "error",
            )
            status = (
                string("pipeline.generation_oom", app_name=APP_NAME)
                if cuda_oom
                else string("status.could_not_wake", app_name=APP_NAME)
            )
            self.status_callback(status, "warning" if cuda_oom else "error")
            if not cuda_oom:
                self.error_callback(status)
            self.progress_callback(0, 1)
            return False
        finally:
            self.model_ready.set()


def _start_wake_background_jobs(self: Celune, unload: dict[str, bool]) -> None:
    """Start optional wake-up restoration after TTS becomes ready."""
    existing = self._wake_background_thread
    if existing is not None and existing.is_alive():
        return

    thread = threading.Thread(
        target=_run_wake_background_jobs,
        args=(self, unload),
        daemon=True,
    )
    self._wake_background_thread = thread
    thread.start()


def _run_wake_background_jobs(self: Celune, unload: dict[str, bool]) -> None:
    """Restore optional wake-up resources without delaying TTS readiness."""
    try:
        with self._wake_background_lock:
            if self.exit_requested or self.sleeping:
                return

            if (
                unload["vc"]
                and self.vc_backend is not None
                and not core_lifecycle.is_voice_conversion_mode(self)
            ):
                with self._model_lock:
                    if self.exit_requested or self.sleeping:
                        return
                    if core_reload.recreate_vc_backend(self):
                        self.log("[SLEEP] Recreated VC backend", loglevel="verbose")
                    self.vc_backend.preload_models()

            if (
                unload["normalizer"]
                and self.use_normalization
                and self.backend is not None
            ):
                self.load_normalizer()

            if not unload["persona"] or not persona_enabled(self.config):
                return

            with self._model_lock:
                vision = self.vision
                if vision is None or self.persona_ready or self.persona_loading:
                    return
                self.persona_loading = True
            core_lifecycle.load_persona_background(self, vision)
    except Exception as e:
        self.log(
            format_error_message(
                string("celune.wake_error"),
                e,
                self.log_level,
            ),
            "error",
        )
    finally:
        if self._wake_background_thread is threading.current_thread():
            self._wake_background_thread = None
