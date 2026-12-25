# SPDX-License-Identifier: Apache-2.0
"""Celune core loading methods."""

from __future__ import annotations

import gc
import os
import time
import threading
import contextlib
from typing import TYPE_CHECKING, Optional, cast
from functools import partial
from collections import deque

import torch
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from . import lifecycle
from ..i18n import string, tagged_string
from ..vram import vram_profile_fits, resolve_vram_preset, validate_vram_preset
from ..utils import (
    discard,
    format_error,
    custom_assert,
    format_number,
    is_port_usable,
    format_error_message,
    initialize_language_detector,
)
from ..cevoice import default_loader, bundle_display_name, announce_default_bundle
from ..runtime import validate_runtime, log_runtime_banner
from ..modeling import normalizer_device, load_normalizer_components
from ..terminal import supports_ansi, set_terminal_status
from ..constants import APP_NAME
from ..exceptions import (
    WarmupError,
    BackendError,
    NotAvailableError,
    RuntimeCheckError,
    ModelConsentRequired,
    InvalidCharacterError,
)
from .concurrency import run_in_daemon_thread
from ..backends.tts import CeluneBackend
from ..persona.impl import persona_enabled
from ..typing.celune import Generative, NormalizerTokenizer
from ..registry.other import NORMALIZER_MODEL_ID
from ..typing.aliases import LogLevel
from ..pipeline.output import saved_output_speech_seconds
from ..pipeline.playback import (
    force_stop_speech as force_stop_pipeline,
)
from ..pipeline.playback import (
    force_stop_speech_request,
)
from ..dataclasses.events import ReadyEvent

if TYPE_CHECKING:
    from ..celune import Celune


async def force_stop_speech_async(self: Celune) -> bool:
    """Forcefully stop Celune from speaking without blocking an async caller.

    Returns:
        bool: Whether an active utterance was interrupted.
    """
    return await run_in_daemon_thread(force_stop_pipeline, self)


async def force_stop_speech_request_async(self: Celune, request_id: str) -> bool:
    """Stop one active speech request without affecting a later request."""
    return await run_in_daemon_thread(
        lambda: force_stop_speech_request(self, request_id)
    )


async def enter_sleep_mode_async(self: Celune) -> bool:
    """Put Celune to sleep without blocking the caller's event loop.

    Returns:
        bool: Whether Celune entered sleep mode successfully.
    """
    await run_in_daemon_thread(self._async_runtime_lock.acquire)
    try:
        return await run_in_daemon_thread(self.enter_sleep_mode)
    finally:
        self._async_runtime_lock.release()


async def wake_from_sleep_async(self: Celune) -> bool:
    """Wake Celune without blocking the caller's event loop.

    Returns:
        bool: Whether Celune woke successfully.
    """
    await run_in_daemon_thread(self._async_runtime_lock.acquire)
    try:
        return await run_in_daemon_thread(self.wake_from_sleep)
    finally:
        self._async_runtime_lock.release()


# noinspection PyIncorrectDocstring
def load(
    self: Celune, raise_on_error: bool = False, skip_runtime_check: bool = False
) -> bool:
    """Load and initialize Celune.

    Args:
        raise_on_error: Whether Celune should raise for failures to load or signal fatal states.
        skip_runtime_check: Whether Celune should skip runtime checks during startup.

    Returns:
        bool: ``True`` when initialization completed successfully, otherwise ``False``.

    Raises:
        NotAvailableError: If no usable voice or backend is available.
        Exception: If an unexpected loading failure occurs and `raise_on_error` is enabled.
        RuntimeCheckError: If runtime validation fails. The message contains its diagnostics.
        BackendError: If backend initialization fails.
    """
    if self._startup_callback is not None:
        self._startup_callback(string("ui.startup_initializing_core"))
    initialize_language_detector()
    from .callbacks import _emit_runtime_banner_line

    runtime_backend = self.vc_backend or self.backend or self.right_backend
    if runtime_backend is None:
        self.fatal()
        if raise_on_error:
            raise NotAvailableError("no backend slot is available")
        return False
    log_runtime_banner(
        partial(_emit_runtime_banner_line, self),
        runtime_backend,
        self.backend_mode,
    )
    self._startup_banner_emitted = True
    from .callbacks import _flush_startup_logs

    _flush_startup_logs(self)
    self.historical_generated_speech_seconds = saved_output_speech_seconds()

    active_fake_backend = self.backend or self.right_backend
    if self.backend_mode == "ui_test" and getattr(
        active_fake_backend, "is_fake", False
    ):
        self.log(string("celune.test_mode_active", app_name=APP_NAME))
        return True

    from .voice import _reject_singing_backend

    if self.backend is not None and _reject_singing_backend(self, self.backend):
        self.fatal(semi_fatal=True)
        self.error_callback(string("celune.singing_capable_pack_required"))
        self.progress_callback(0, 1)
        if raise_on_error:
            raise BackendError("the active character has no singing voice")
        return False

    if self.backend is not None and self.backend.singing:
        try:
            self.backend.validate_refs()
        except InvalidCharacterError as error:
            self.log(string("celune.cannot_sing_with_character"), "warning")
            self.log(
                string(
                    "celune.character_has_no_usable_singing_voice",
                    character=error.character_name,
                ),
                "warning",
            )
            self.log(string("celune.singing_capable_pack_required"), "warning")
            self.fatal(semi_fatal=True)
            self.error_callback(string("celune.singing_capable_pack_required"))
            self.progress_callback(0, 1)
            if raise_on_error:
                raise BackendError(
                    "the active character has no usable singing voice"
                ) from error
            return False

    if self.right_backend is not None:
        try:
            if _reject_singing_backend(self, self.right_backend):
                raise InvalidCharacterError(
                    self.current_character or "active character"
                )
            validate_refs = getattr(self.right_backend, "validate_refs", None)
            if callable(validate_refs):
                validate_refs()
        except (ModelConsentRequired, PermissionError):
            raise
        except Exception as error:
            self.log(string("celune.singing_capable_pack_required"), "warning")
            _discard_failed_singing_slot(self, error)
            if self.backend is None and not (
                self.is_voice_conversion_mode() and self.vc_backend is not None
            ):
                self.fatal(semi_fatal=True)
                self.error_callback(string("celune.singing_capable_pack_required"))
                self.progress_callback(0, 1)
                if raise_on_error:
                    raise BackendError(
                        "the active character has no usable singing voice"
                    ) from error
                return False

    if not self.load_available_voices() and not self.is_voice_conversion_mode():
        self.fatal(semi_fatal=True)
        self.log(string("celune.no_voices_loaded"), "error")
        self.error_callback(string("celune.no_voices_loaded_short"))
        self.progress_callback(0, 1)
        if raise_on_error:
            raise NotAvailableError("no voices are available")
        return False

    voice_override = self.config.get("_one_shot_voice")
    if self.backend_mode == "one_shot" and isinstance(voice_override, str):
        if voice_override not in self.voices:
            message = string("celune.unknown_voice", voice=voice_override)
            self.fatal(semi_fatal=True)
            self.log(message, "error")
            self.error_callback(message)
            if raise_on_error:
                raise NotAvailableError(f"Error: {message}")
            return False
        self.current_voice = voice_override

    voice_backend = self.backend or self.right_backend
    if voice_backend is not None and voice_backend.uses_voice_bundles:
        announced_character = announce_default_bundle(self.log)
        character = self.current_character or announced_character
        self.current_character = character
        loader = default_loader()
        display_character = (
            bundle_display_name(loader.bundle) if loader is not None else character
        )
        self.log(string("celune.current_character", character=display_character))

    active_backend = (
        self.vc_backend
        if lifecycle.is_voice_conversion_mode(self) and self.vc_backend is not None
        else self.backend or self.right_backend
    )
    if (
        not skip_runtime_check
        and not getattr(self, "_runtime_preflight_done", False)
        and not getattr(active_backend, "is_fake", False)
    ):
        runtime_diagnostics: list[tuple[str, str]] = []
        runtime_errors: list[str] = []

        def log_runtime(
            msg: str,
            severity: str = "info",
            *,
            loglevel: LogLevel = "info",
        ) -> None:
            """Capture startup diagnostics and forward them to the live logger."""
            if severity in {"warning", "error"}:
                runtime_diagnostics.append((severity, msg))
            self.log(msg, severity, loglevel=loglevel)

        def report_runtime_error(msg: str) -> None:
            """Retain the validator's concise error for the final report."""
            runtime_errors.append(msg)

        if not validate_runtime(
            log=log_runtime,
            error=report_runtime_error,
            set_state=lambda state: setattr(self, "cur_state", state),
            glow_connect_failed=getattr(self.glow, "connect_failed", False),
            format_error=format_error,
            log_level=self.log_level,
            backend_name=lifecycle.active_runtime_backend_name(self),
        ):
            failure_details = list(runtime_errors)
            diagnostics = (
                [
                    message
                    for severity, message in runtime_diagnostics
                    if severity == "error"
                ]
                if runtime_errors
                else [message for _, message in runtime_diagnostics]
            )
            failure_details.extend(
                message for message in diagnostics if message not in failure_details
            )
            failure_message = "\n".join(failure_details) or string(
                "runtime.no_supported_backend"
            )
            self.error_callback(failure_message)
            self.fatal()
            if raise_on_error:
                raise RuntimeCheckError(failure_message)
            return False

        self._runtime_preflight_done = True

    if self.backend_mode == "normal":
        self.setup_extensions()

    vram_message = validate_vram_preset(self.config)
    if vram_message:
        self.log(vram_message, "warning")

    if vram_profile_fits(self.config) is False:
        message = string("vram.profile_exceeds_budget", app_name=APP_NAME)
        self.fatal(semi_fatal=True)
        self.log(message, "error")
        self.error_callback(message)
        self.progress_callback(0, 1)
        if raise_on_error:
            raise BackendError(
                f"The measured VRAM peak exceeds {APP_NAME}'s preset budget or current GPU headroom."
            )
        return False

    effective_vram_preset = resolve_vram_preset(self.config)
    self.log(
        string(
            "celune.current_vram_preset",
            preset=effective_vram_preset.tier.title(),
        )
    )

    self.progress_callback(None, None)
    voice_conversion_loaded = False
    if self.is_voice_conversion_mode() and self.vc_backend is not None:
        try:
            self.vc_backend.preload_models()
        except (ModelConsentRequired, PermissionError):
            raise
        except Exception as error:
            self.log(
                format_error_message(
                    string("celune.no_valid_vc_backend"), error, self.log_level
                ),
                "warning",
            )
            self.vc_backend = None
            self.voice_conversion_backend = ""
            self.input_mode = "text_to_speech"
        else:
            self.backend_pipe.assign("left", "vc", self.vc_backend)
            voice_conversion_loaded = True
            self.model = None
            self.model_name = ""
            self.log(string("celune.ready_for_vc"))

    slot_failure: Optional[BaseException] = None
    failed_slot_backend = "unknown"
    left_model_loaded = False
    left_backend = self.backend
    if not voice_conversion_loaded and left_backend is not None:
        try:
            left_backend.preload_models()
            self.log(string("celune.all_voices_available"))
            active_voice = self.current_voice or self.voices[0]
            if self.backend_mode == "one_shot":
                left_backend.model_name = left_backend.model_id_for_voice(active_voice)
            self.model = left_backend.load_default_model()
            self.model_name = left_backend.model_id_for_voice(active_voice)
            left_model_loaded = True
        except (ModelConsentRequired, PermissionError):
            raise
        except Exception as error:
            slot_failure = error
            failed_slot_backend = left_backend.name
            _discard_failed_tts_slot(self, error)

    right_model_loaded = False
    if self.right_backend is not None:
        try:
            self.backend_pipe.validate_assignment(
                "right",
                "singing",
                self.right_backend,
            )
            self.right_backend.preload_models()
            self.right_backend.load_default_model()
            right_model_loaded = True
        except (ModelConsentRequired, PermissionError):
            raise
        except Exception as error:
            slot_failure = error
            failed_slot_backend = self.right_backend.name
            _discard_failed_singing_slot(self, error)

    if left_model_loaded and left_backend is not None:
        if self.backend_mode == "one_shot" or warmup(self, fatal_on_failure=False):
            if self.backend_mode == "one_shot":
                self.backend_pipe.assign(
                    "middle",
                    "tts",
                    left_backend,
                    operations=("say",),
                )
            else:
                self.backend_pipe.assign("left", "tts", left_backend)
            left_backend.bind_fatal(self.fatal)
        else:
            slot_failure = self._last_warmup_error or BackendError("TTS warmup failed")
            failed_slot_backend = left_backend.name
            _discard_failed_tts_slot(self, slot_failure)

    if right_model_loaded:
        right_backend = self.right_backend
        if right_backend is not None and warmup(
            self,
            fatal_on_failure=False,
            backend=right_backend,
            model=cast(PreTrainedModel, right_backend.model),
            voice=self.current_voice,
        ):
            self.backend_pipe.assign("right", "singing", right_backend)
            right_backend.bind_fatal(self.fatal)
        else:
            slot_failure = self._last_warmup_error or BackendError(
                "singing warmup failed"
            )
            failed_slot_backend = (
                right_backend.name if right_backend is not None else "unknown"
            )
            _discard_failed_singing_slot(self, slot_failure)

    if self.exit_requested:
        return False

    if not self.backend_pipe.safe:
        self.fatal(semi_fatal=True)
        failure_message = (
            string(
                "inference.tts_startup_failed",
                backend=failed_slot_backend,
                failure=str(slot_failure),
            )
            if slot_failure is not None
            else string("runtime.no_supported_backend")
        )
        self.error_callback(failure_message)
        self.progress_callback(0, 1)
        if raise_on_error:
            raise NotAvailableError("no backend slot could be loaded")
        return False

    pipeline_thread = threading.Thread(target=self.run_pipeline_jobs, daemon=True)
    self._generation_thread = None
    self._playback_thread = pipeline_thread
    pipeline_thread.start()

    if self.exit_requested:
        return False

    self.loaded = True
    self._model_ready.set()
    self.release_pipeline()
    if self.glow is not None:
        self.glow.enter()

    if self.backend_mode != "one_shot":
        lifecycle.start_persona_background_load(self)

    if (
        self.backend_mode != "one_shot"
        and self.use_normalization
        and self.backend is not None
    ):
        self.load_normalizer()

    if self.backend_mode != "one_shot" and self.config.get("captions") is True:
        from ..pipeline.captions import preload_caption_aligner

        preload_caption_aligner(self.log, self.log_level)

    if self.backend_mode == "normal":
        _start_configured_api(self)

    if (
        self.backend_mode == "normal"
        and persona_enabled(self.config)
        and self.vision is None
    ):
        self.log(
            string("celune.personas_unavailable", app_name=APP_NAME),
            "warning",
        )

    if self.backend_mode == "normal":
        _play_readiness_signal_after_persona_load(self)
    self.emit_event("ready", ReadyEvent(celune=self))
    if self.backend_mode == "normal":
        lifecycle.start_discord_presence(self)
    if self.backend_mode != "one_shot" and supports_ansi():
        set_terminal_status(
            (
                APP_NAME,
                string("osc.state_ready"),
                string("osc.action_idle"),
            ),
            program_state="ready",
            message=string("status.idle"),
        )

    return True


def _play_readiness_signal_after_persona_load(self: Celune) -> None:
    """Play the readiness cue after background Persona initialization settles."""
    with self._model_lock:
        persona_thread = self._persona_load_thread

    if persona_thread is None or not persona_thread.is_alive():
        _play_readiness_signal(self)
        return

    def _wait_for_persona_and_announce() -> None:
        persona_thread.join()
        if not self.exit_requested:
            _play_readiness_signal(self)

    threading.Thread(
        target=_wait_for_persona_and_announce,
        name="celune-readiness-signal",
        daemon=True,
    ).start()


def _play_readiness_signal(self: Celune) -> None:
    """Play the readiness cue and log a failure without blocking startup."""
    from .voice import try_play_signal

    if (
        self.backend_mode == "normal"
        and self.backend is not None
        and not try_play_signal(self, "readiness")
    ):
        self.log(
            string("celune.readiness_signal_failed"),
            "warning",
            loglevel="verbose",
        )


def _report_backend_slot_failure(
    self: Celune,
    backend_name: str,
    error: BaseException,
) -> None:
    """Log one isolated slot failure without making the engine unavailable."""
    message = string(
        "inference.tts_startup_failed",
        backend=backend_name,
        failure=str(error),
    )
    self.log(format_error_message(message, error, self.log_level), "warning")


def _discard_failed_tts_slot(self: Celune, error: BaseException) -> None:
    """Remove a failed left TTS runtime while preserving other loaded slots."""
    from .reload import dispose_backend

    backend = self.backend
    backend_name = backend.name if backend is not None else "unknown"
    self.backend = None
    self.tts_backend = ""
    self.model = None
    self.model_name = ""
    self.backend_pipe.clear("left")
    if backend is not None:
        with contextlib.suppress(Exception):
            dispose_backend(backend)
    _report_backend_slot_failure(self, backend_name, error)


def _discard_failed_singing_slot(self: Celune, error: BaseException) -> None:
    """Remove a failed right singing runtime while preserving other loaded slots."""
    from .reload import dispose_backend

    backend = self.right_backend
    backend_name = backend.name if backend is not None else "unknown"
    self.right_backend = None
    self.backend_pipe.clear("right")
    if backend is not None:
        with contextlib.suppress(Exception):
            dispose_backend(backend)
    _report_backend_slot_failure(self, backend_name, error)


def _start_configured_api(self: Celune) -> None:
    """Start the API from config without blocking Celune startup."""
    enabled, host, port, token, requests_per_minute, access_level = (
        lifecycle.api_settings(self)
    )
    if not enabled or self._api_thread is not None:
        return

    if not is_port_usable(port):
        self.log(string("celune.api_port_in_use", port=port), "warning")
        self.log(string("celune.api_unavailable", app_name=APP_NAME), "warning")
        return

    try:
        from ..api import start_api
    except ModuleNotFoundError as package:
        self.log(
            string(
                "celune.required_package_missing",
                package=package.name,
            ),
            "warning",
        )
        self.log(string("celune.api_unavailable", app_name=APP_NAME), "warning")
        return
    except Exception as e:
        self.log(
            format_error_message(
                string("celune.package_import_failed"),
                e,
                self.log_level,
            ),
            "warning",
        )
        self.log(string("celune.api_unavailable", app_name=APP_NAME), "warning")
        return

    on_started = None
    if access_level == "everyone":
        from ..api import CloudflaredQuickTunnel

        # noinspection HttpUrlsUsage
        def start_public_tunnel(api_host: str, api_port: int) -> None:
            """Start the public tunnel after the local API socket is ready."""
            tunnel = self._api_tunnel
            if tunnel is None or not tunnel.start(api_port):
                self.log(
                    string(
                        "celune.api_started",
                        app_name=APP_NAME,
                        # why should I bother with HTTPS?
                        url=f"http://{api_host}:{api_port}",
                    )
                )

        self._api_tunnel = CloudflaredQuickTunnel(self.log)
        on_started = start_public_tunnel

    try:
        self._api_thread = start_api(
            self,
            host=host,
            port=port,
            token=token,
            requests_per_minute=requests_per_minute,
            on_started=on_started,
            defer_startup_log=access_level == "everyone",
        )
    except Exception as error:
        self.log(
            format_error_message(
                string("celune.internal_error"),
                error,
                self.log_level,
            ),
            "warning",
        )
        self.log(string("celune.api_unavailable", app_name=APP_NAME), "warning")
        return


def load_normalizer(self: Celune) -> None:
    """Load the normalizer LLM."""
    normalizer_backend = self.backend or self.right_backend
    if normalizer_backend is None:
        self.log(
            "[NORMALIZER] No backend is available to load the normalizer.", "warning"
        )
        return

    load_epoch = self._normalizer_load_epoch + 1
    self._normalizer_load_epoch = load_epoch

    def _worker() -> None:
        loaded_tokenizer: Optional[PreTrainedTokenizerBase] = None
        loaded_llm: Optional[PreTrainedModel] = None

        discard(loaded_tokenizer)
        discard(loaded_llm)
        try:
            loaded_tokenizer, loaded_llm = load_normalizer_components(
                self.log,
                normalizer_backend,
                self.config,
                progress_callback=None,
            )
            with self._model_lock:
                if (
                    self._normalizer_load_epoch != load_epoch
                    or self.sleeping
                    or self.exit_requested
                ):
                    discard(loaded_llm)
                    discard(loaded_tokenizer)
                    gc.collect()
                    if torch.cuda.is_available():
                        with contextlib.suppress(Exception):
                            torch.cuda.synchronize()
                        with contextlib.suppress(Exception):
                            torch.cuda.empty_cache()
                    self.log(
                        "[NORMALIZER] Discarded stale normalizer load.",
                        loglevel="verbose",
                    )
                    return

                self.tokenizer = loaded_tokenizer
                self.llm = loaded_llm
            self.log(string("celune.normalizer_loaded"))
        except Exception as e:
            self.log(
                format_error_message(
                    "[NORMALIZER ERROR]",
                    e,
                    self.log_level,
                ),
                "error",
            )
            self.log(string("celune.normalizer_failed"), "warning")
            self.log(string("celune.normalization_unavailable"), "warning")

    with self._model_lock:
        if self.persona_ready or self.persona_loading:
            return

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    self.log(
        string(
            "celune.normalizer_loading",
            model_id=NORMALIZER_MODEL_ID,
            device=normalizer_device(self.config),
        )
    )


def warmup(
    self: Celune,
    fatal_on_failure: bool = True,
    backend: Optional[CeluneBackend] = None,
    model: Optional[PreTrainedModel] = None,
    voice: Optional[str] = None,
) -> bool:
    """Warm up Celune's speech capabilities."""
    if self.exit_requested:
        return False

    self.log(tagged_string("celune.warmup_start", "WARMUP"))
    self.status_callback(string("status.warming_up"))
    self.progress_callback(None, None)
    self._last_warmup_error = None
    active_backend = backend if backend is not None else self.backend
    if active_backend is None:
        error = NotAvailableError("warmup requires a loaded backend slot")
        self._last_warmup_error = error
        if fatal_on_failure:
            self.fatal()
            self.error_callback(string("celune.warmup_failed_app", app_name=APP_NAME))
        return False
    active_model = model if model is not None else self.model
    active_voice = voice if voice is not None else self.current_voice
    warmup_text = "Hello. I am here, and I am listening carefully."
    if active_backend.singing:
        warmup_text = "[bpm:120,key:c,scale:major][lang:en][a4:4][ɑ] Ah"

    forced_error = os.getenv("CELUNE_FORCE_ERROR") in {
        "1",
        "true",
        "on",
        "yes",
        "enabled",
    }

    if forced_error:
        raise WarmupError("forced warmup failure")

    def run_warmup(candidate_model: Optional[PreTrainedModel]) -> None:
        """Run one speech probe against a loaded model."""
        with self._model_lock:
            if candidate_model is None:
                raise WarmupError("cannot warm up a null model")

            backend_text = (
                active_backend.cesn_to_model(warmup_text)
                if active_backend.singing
                else warmup_text
            )
            deque(
                (
                    chunk
                    for chunk, _, _ in active_backend.generate_stream(
                        candidate_model,
                        text=backend_text,
                        language=self.language,
                        chunk_size=self.chunk_size,
                        instruct=self.effective_voice_prompt(),
                        voice=active_voice,
                    )
                ),
                maxlen=0,
            )

    try:
        warmup_start = time.perf_counter()
        run_warmup(cast(Optional[PreTrainedModel], active_model))
        if self.exit_requested:
            return False

        warmup_end = time.perf_counter()
        warmup_took = warmup_end - warmup_start
        self.log(
            f"[WARMUP] done, took {format_number(warmup_took, 2)} seconds",
            loglevel="verbose",
        )

        self.progress_callback(1, 1)
        return True
    except Exception as error:
        if self.exit_requested:
            return False

        warmup_error = error
        if active_backend.quantization_active:
            try:
                active_backend.disable_runtime_quantization()
                active_backend.unload_model()
                if active_voice is None:
                    raise WarmupError(
                        "cannot recover a quantized model without a voice"
                    ) from error
                fallback_model = active_backend.load_model(
                    active_backend.model_id_for_voice(active_voice),
                    lang=self.language,
                )
                active_backend.model = fallback_model
                active_model = cast(PreTrainedModel, fallback_model)
                run_warmup(active_model)
                if active_backend is self.backend:
                    self.model = active_model
                self._last_warmup_error = None
                self.progress_callback(1, 1)
                return True
            except Exception as fallback_error:
                warmup_error = fallback_error
        self._last_warmup_error = warmup_error
        self.log(
            format_error_message(
                tagged_string("celune.warmup_error", "WARMUP ERROR"),
                warmup_error,
                self.log_level,
            ),
            "error",
        )
        self.progress_callback(0, 1)
        if fatal_on_failure:
            self.fatal()
            self.error_callback(string("celune.warmup_failed_app", app_name=APP_NAME))
        return False


# noinspection PyIncorrectDocstring
def normalize(self: Celune, text: str) -> Optional[str]:
    """Normalize input text using CeluneNorm.

    Args:
        text: The raw text to normalize before speech generation.

    Returns:
        Optional[str]: The normalized text, the original text for blank input, or ``None`` when normalization is
        unavailable or has failed.
    """

    if not self.use_normalization:
        return None

    if not text or not text.strip():
        return text

    if self.llm is None or self.tokenizer is None:
        return None

    llm = cast(Generative, self.llm)
    tokenizer = cast(NormalizerTokenizer, self.tokenizer)

    def _run_inference() -> Optional[str]:
        inf_start = time.perf_counter()
        try:
            bad_text = text.strip()
            norm_token = "<NORM>"

            # Are we using CeluneNorm?
            norm_token_id = tokenizer.convert_tokens_to_ids(norm_token)
            custom_assert(
                norm_token_id is not None, ValueError("not a CeluneNorm normalizer")
            )
            assert norm_token_id is not None

            custom_assert(
                norm_token_id != tokenizer.unk_token_id,
                ValueError("not a CeluneNorm normalizer"),
            )
            assert norm_token_id != tokenizer.unk_token_id

            prompt = f"{bad_text}{norm_token}"

            tokens = tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )

            device = next(llm.parameters()).device
            inputs = tokens.to(device)
            token_ids = cast(torch.Tensor, tokens["input_ids"])
            len_tokens = token_ids.shape[1]

            self.log(f"Tokens to normalize: {len_tokens}")
            if len_tokens > 512:
                self.log(string("celune.input_too_long_to_normalize"), "warning")
                return None

            with torch.inference_mode():
                output_ids = llm.generate(
                    **inputs,
                    # CeluneNorm will likely return less, unless you use up your whole context allowance
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            input_ids = inputs["input_ids"]

            if not isinstance(input_ids, torch.Tensor):
                self.log("Normalizer output was not a tensor.", "warning")
                return None

            prompt_len = input_ids.shape[1]
            new_ids = output_ids[0][prompt_len:]

            # CeluneNorm shouldn't do this, but if it does happen, stop Celune from saying nothing
            if new_ids.numel() == 0:
                self.log("Normalizer returned no tokens.", "warning")
                return None

            out = tokenizer.decode(new_ids, skip_special_tokens=True)

            # fix type checker
            if isinstance(out, list):
                out = out[0] if out else ""

            # too many <NORM>'s can break splitting
            if "<NORM>" in out:
                out = out.split("<NORM>", 1)[0].strip()

            # are we absolutely sure CeluneNorm did produce something before Celune gets to say it?
            if not out:
                self.log("Normalizer did not produce normal output.", "warning")
                return None

            inf_total = time.perf_counter() - inf_start
            self.log(f"Normalized text: {out}")
            self.log(f"Normalization took {format_number(inf_total, 2)} seconds.")

            return out

        except Exception as e:
            self.log(
                format_error_message(
                    "[NORMALIZATION ERROR]",
                    e,
                    self.log_level,
                ),
                "error",
            )
            return None

    return _run_inference()  # blocks the generation thread, but Celune doesn't mind it since the main thread is up
