# SPDX-License-Identifier: Apache-2.0
"""User-initiated loading and unloading of V-pipe backend slots."""

from __future__ import annotations

import contextlib
import time
from typing import TYPE_CHECKING, Union, Optional, cast

from transformers.modeling_utils import PreTrainedModel

from ..backends.environment import backend_manifest
from ..backends.tts import BACKENDS, CeluneBackend
from ..backends.vc import VC_BACKENDS, CeluneVCBackend
from ..typing.backends import BackendSlotName
from ..typing.modes import OperationState
from ..cevoice import default_loader
from ..exceptions import BackendError
from ..i18n import string
from ..utils import available, format_error_message
from . import lifecycle, reload
from .concurrency import run_in_daemon_thread

if TYPE_CHECKING:
    from ..celune import Celune


async def set_backend_slot_async(
    engine: Celune,
    slot: BackendSlotName,
    backend_name: Optional[str],
) -> bool:
    """Update one backend slot without blocking the caller's event loop.

    Args:
        engine: Celune runtime whose backend slots are changing.
        slot: Slot to update, either ``left`` or ``right``.
        backend_name: Registered backend name, or ``None`` to unload the slot.

    Returns:
        bool: Whether the requested slot change completed successfully.
    """
    return await run_in_daemon_thread(
        set_backend_slot,
        engine,
        slot,
        backend_name,
    )


def set_backend_slot(
    engine: Celune,
    slot: BackendSlotName,
    backend_name: Optional[str],
) -> bool:
    """Load a named backend into one V-pipe slot, or unload it with ``none``.

    Args:
        engine: Celune runtime whose backend slots are changing.
        slot: Slot to update, either ``left`` or ``right``.
        backend_name: Registered backend name, or ``None`` to unload the slot.

    Returns:
        bool: Whether the requested slot change completed successfully.
    """
    if slot not in {"left", "right"}:
        engine.log(string("commands.backend_slot_invalid"), "warning")
        return False

    normalized_name = (
        backend_name.strip().lower() if isinstance(backend_name, str) else "none"
    )
    if not normalized_name or normalized_name == "none":
        return _unload_slot(engine, slot)

    active_slot = (
        engine.backend_pipe.left if slot == "left" else engine.backend_pipe.right
    )
    if active_slot is not None and active_slot.backend.name == normalized_name:
        engine.log(string("commands.backend_already_loaded"), "warning")
        return False

    if slot == "left" and engine.backend is not None:
        return engine.set_backend_and_wait(normalized_name)

    if slot == "right" and engine.right_backend is not None:
        engine.log(string("commands.backend_right_unload_first"), "warning")
        return False

    return _load_slot_backend(engine, slot, normalized_name)


def _unload_slot(engine: Celune, slot: BackendSlotName) -> bool:
    """Remove one slot without leaving the engine without any usable runtime."""
    active_slot = (
        engine.backend_pipe.left if slot == "left" else engine.backend_pipe.right
    )
    if active_slot is None:
        engine.log(string("commands.backend_slot_empty", slot=slot), "warning")
        return False

    if slot == "left":
        can_unload = engine.backend_pipe.right is not None
    else:
        can_unload = engine.backend_pipe.left is not None
    if not can_unload:
        engine.log(string("commands.backend_last_slot"), "warning")
        return False

    if not _prepare_slot_reload(engine):
        return False

    component_lease = None
    try:
        acquired, component_lease = lifecycle.acquire_model_loading_lease(
            engine,
            f"backend-slot-unload:{slot}:{time.monotonic_ns()}",
        )
        if not acquired:
            return False
        with (
            engine.backend_generation_locks["left"],
            engine.backend_generation_locks["right"],
        ):
            if slot == "left":
                _clear_left_slot(engine, active_slot.backend)
            else:
                _clear_right_slot(
                    engine,
                    cast(CeluneBackend, active_slot.backend),
                )
        return True
    except Exception as error:
        engine.log(
            format_error_message(
                string("commands.backend_slot_failed", slot=slot),
                error,
                getattr(engine, "log_level", "info"),
            ),
            "error",
        )
        return False
    finally:
        if component_lease is not None:
            component_lease.release()
        _finish_slot_reload(engine)


def _load_slot_backend(
    engine: Celune,
    slot: BackendSlotName,
    backend_name: str,
) -> bool:
    """Initialize one backend and commit it to the requested slot after warmup."""
    try:
        manifest = backend_manifest(backend_name)
    except KeyError:
        engine.log(
            string(
                "celune.unknown_backend",
                backend=backend_name,
                available=", ".join((*BACKENDS.keys(), *VC_BACKENDS.keys())),
            ),
            "warning",
        )
        return False

    if slot == "right" and manifest.kind != "tts":
        engine.log(string("commands.backend_slot_role_error", slot=slot), "warning")
        return False
    if slot == "left" and manifest.kind not in {"tts", "vc"}:
        engine.log(string("commands.backend_slot_role_error", slot=slot), "warning")
        return False
    if slot == "right":
        loader = default_loader()
        if loader is None or loader.bundle.singing_voice is None:
            engine.log(string("celune.singing_capable_pack_required"), "warning")
            return False

    if not _prepare_slot_reload(engine):
        return False

    component_lease = None
    candidate_backend: Optional[Union[CeluneBackend, CeluneVCBackend]] = None
    try:
        acquired, component_lease = lifecycle.acquire_model_loading_lease(
            engine,
            f"backend-slot-load:{slot}:{time.monotonic_ns()}",
        )
        if not acquired:
            return False

        with (
            engine.backend_generation_locks["left"],
            engine.backend_generation_locks["right"],
        ):
            if manifest.kind == "vc":
                candidate_vc_backend = _load_vc_candidate(engine, backend_name)
                candidate_backend = candidate_vc_backend
                _commit_vc_candidate(engine, candidate_vc_backend, backend_name)
            else:
                candidate_tts_backend = _load_tts_candidate(
                    engine,
                    backend_name,
                    slot,
                )
                candidate_backend = candidate_tts_backend
                if slot == "right":
                    _commit_singing_candidate(
                        engine,
                        candidate_tts_backend,
                        backend_name,
                    )
                else:
                    _commit_tts_candidate(
                        engine,
                        candidate_tts_backend,
                        backend_name,
                    )
        return True
    except Exception as error:
        if candidate_backend is not None:
            with contextlib.suppress(Exception):
                reload.dispose_backend(candidate_backend)
        engine.log(
            format_error_message(
                string("commands.backend_slot_failed", slot=slot),
                error,
                getattr(engine, "log_level", "info"),
            ),
            "error",
        )
        return False
    finally:
        if component_lease is not None:
            component_lease.release()
        _finish_slot_reload(engine)


def _prepare_slot_reload(engine: Celune) -> bool:
    """Stop queued work and reserve the engine for a single slot change."""
    with engine.say_lock:
        # noinspection PyProtectedMember
        if engine._closed or engine.exit_requested:
            return False
        # noinspection PyProtectedMember
        if engine._reload_pending or engine.cur_state == "reloading":
            engine.log(string("celune.reload_already_in_progress"), "warning")
            return False
        engine._reload_pending = True
        # noinspection PyProtectedMember
        engine._model_ready.clear()

    engine.change_input_state_callback(locked=True)
    engine.change_voice_lock_state_callback(locked=True)
    engine.force_stop_speech()
    from .voice import try_play_signal

    try_play_signal(engine, "working")
    engine.cur_state = "reloading"
    engine.status_callback(string("status.reloading_backend"))
    engine.progress_callback(None, None)
    return True


def _finish_slot_reload(engine: Celune) -> None:
    """Restore input readiness after a slot change succeeds or fails."""
    engine._reload_pending = False
    # noinspection PyProtectedMember
    engine._model_ready.set()
    engine._last_component_busy = None
    if not engine.exit_requested and not lifecycle.restore_degraded(engine):
        if engine.operation_state is OperationState.DEGRADED:
            engine.cur_state = "degraded"
            engine.status(
                string("status.no_backends_loaded"),
                "warning",
            )
        else:
            engine.cur_state = "idle"
            engine.status_callback(string("status.idle"))
    engine.progress_callback(1, 1)
    engine.change_input_state_callback(
        locked=engine.operation_state is not OperationState.NORMAL
    )
    engine.change_voice_lock_state_callback(
        locked=(
            engine.operation_state is not OperationState.NORMAL
            or len(engine.voices) < 2
        )
    )


def _load_tts_candidate(
    engine: Celune,
    backend_name: str,
    slot: BackendSlotName,
) -> CeluneBackend:
    """Create and warm one registered TTS backend candidate."""
    kwargs = reload.backend_reload_kwargs(engine, backend_name)
    candidate_backend = reload.resolve_tts_backend(
        engine,
        backend_name,
        log=engine.log_callback,
        fatal=None,
        **kwargs,
    )
    try:
        engine.backend_pipe.validate_assignment(
            slot,
            "singing" if slot == "right" else "tts",
            candidate_backend,
        )
        if slot == "left" and candidate_backend.singing:
            raise BackendError("left slot accepts TTS or VC backends only")
        if slot == "right" and not candidate_backend.singing:
            raise BackendError("right slot accepts singing backends only")
        if slot == "left":
            reload.validate_backend_against_preset(
                candidate_backend,
                reload.resolve_vram_preset(engine.config),
            )
        candidate_backend.preload_models()
        if slot == "right":
            model = candidate_backend.load_default_model()
            from .loading import warmup

            if not warmup(
                engine,
                fatal_on_failure=False,
                backend=candidate_backend,
                model=cast(PreTrainedModel, model),
                voice=engine.current_voice,
            ):
                reload.raise_warmup_error(engine, "singing backend warmup failed")
        else:
            if candidate_backend.uses_voice_bundles:
                candidate_backend.validate_refs()
            (
                _voices,
                voice,
                _character,
                _persona,
                _is_default,
            ) = reload.resolve_voice_state(candidate_backend, engine.current_voice)
            if voice is None:
                raise BackendError("no voices found")
            model, _model_name = reload.load_backend_voice_runtime(
                candidate_backend,
                voice,
            )
            from .loading import warmup

            if not warmup(
                engine,
                fatal_on_failure=False,
                backend=candidate_backend,
                model=cast(PreTrainedModel, model),
                voice=voice,
            ):
                reload.raise_warmup_error(engine, "TTS backend warmup failed")
        return candidate_backend
    except Exception:
        with contextlib.suppress(Exception):
            reload.dispose_backend(candidate_backend)
        raise


def _load_vc_candidate(engine: Celune, backend_name: str) -> CeluneVCBackend:
    """Create and prepare one registered voice-conversion backend candidate."""
    candidate_backend = reload.resolve_vc_backend(
        engine,
        backend_name,
        log=engine.log_callback,
    )
    try:
        engine.backend_pipe.validate_assignment("left", "vc", candidate_backend)
        if available("f0_condition", obj=candidate_backend):
            candidate_backend.f0_condition = engine.vc_f0_condition
        candidate_backend.preload_models()
        return candidate_backend
    except Exception:
        with contextlib.suppress(Exception):
            reload.dispose_backend(candidate_backend)
        raise


def _commit_tts_candidate(
    engine: Celune,
    backend: CeluneBackend,
    backend_name: str,
) -> None:
    """Publish a warmed TTS backend in the left slot."""
    (
        voices,
        voice,
        character,
        persona,
        bundle_is_default,
    ) = reload.resolve_voice_state(backend, engine.current_voice)
    if voice is None:
        raise BackendError("no voices found")
    model_name = backend.model_id_for_voice(voice)
    _dispose_previous_left(engine, backend)
    if engine.use_normalization:
        with contextlib.suppress(Exception):
            lifecycle.unload_normalizer_components(engine)
    engine.backend_pipe.assign("left", "tts", backend)
    engine.backend = backend
    engine.vc_backend = None
    engine._vc_backend_spec = None
    engine.voice_conversion_backend = ""
    engine.input_mode = "text_to_speech"
    engine.tts_backend = backend_name
    engine.model = backend.model
    engine.model_name = model_name
    engine.voices = voices
    engine.current_voice = voice
    engine.current_character = character
    engine.current_character_persona = persona
    engine.voice_bundle_is_default = bundle_is_default
    engine._backend_spec = backend_name
    engine._backend_kwargs = reload.backend_reload_kwargs(engine, backend_name)
    backend.bind_fatal(engine.fatal)
    engine.loaded = True
    if engine.use_normalization:
        with contextlib.suppress(Exception):
            engine.load_normalizer()


def _commit_vc_candidate(
    engine: Celune,
    backend: CeluneVCBackend,
    backend_name: str,
) -> None:
    """Publish a prepared VC backend in the left slot."""
    _dispose_previous_left(engine, backend)
    with contextlib.suppress(Exception):
        lifecycle.unload_normalizer_components(engine)
    engine.backend_pipe.assign("left", "vc", backend)
    engine.backend = None
    engine._backend_spec = None
    engine._backend_kwargs = {}
    engine.tts_backend = ""
    engine.vc_backend = backend
    engine._vc_backend_spec = backend_name
    engine.voice_conversion_backend = backend_name
    engine.input_mode = "voice_conversion"
    engine.model = None
    engine.model_name = ""
    engine.loaded = True


def _commit_singing_candidate(
    engine: Celune,
    backend: CeluneBackend,
    backend_name: str,
) -> None:
    """Publish a warmed singing backend in the right slot."""
    engine.backend_pipe.assign("right", "singing", backend)
    engine.right_backend = backend
    engine._right_backend_spec = backend_name
    engine._right_backend_kwargs = reload.backend_reload_kwargs(
        engine,
        backend_name,
    )
    backend.bind_fatal(engine.fatal)
    engine.loaded = True
    if engine.backend is None:
        with contextlib.suppress(Exception):
            engine.load_available_voices()


def _dispose_previous_left(
    engine: Celune,
    candidate: Union[CeluneBackend, CeluneVCBackend],
) -> None:
    """Release prior left-runtime objects after a replacement is ready."""
    current_slot = engine.backend_pipe.left
    previous_backends = (
        None if current_slot is None else current_slot.backend,
        engine.backend,
        engine.vc_backend,
    )
    seen: set[int] = set()
    for previous in previous_backends:
        if previous is None or previous is candidate or id(previous) in seen:
            continue
        seen.add(id(previous))
        with contextlib.suppress(Exception):
            reload.dispose_backend(previous)


def _clear_left_slot(
    engine: Celune,
    slot_backend: Union[CeluneBackend, CeluneVCBackend],
) -> None:
    """Release the active left runtime and update its public state."""
    current_slot = engine.backend_pipe.left
    active_backend = (
        engine.vc_backend
        if current_slot is not None and current_slot.kind == "vc"
        else engine.backend
    )
    engine.backend_pipe.clear("left")
    backends = (slot_backend, active_backend, engine.backend, engine.vc_backend)
    seen: set[int] = set()
    for backend in backends:
        if backend is None or id(backend) in seen:
            continue
        seen.add(id(backend))
        with contextlib.suppress(Exception):
            reload.dispose_backend(backend)
    engine.backend = None
    engine._backend_spec = None
    engine._backend_kwargs = {}
    engine.tts_backend = ""
    engine.vc_backend = None
    engine._vc_backend_spec = None
    engine.voice_conversion_backend = ""
    engine.input_mode = "text_to_speech"
    engine.model = None
    engine.model_name = ""
    if engine.right_backend is not None:
        with contextlib.suppress(Exception):
            engine.load_available_voices()
    engine.loaded = True


def _clear_right_slot(engine: Celune, slot_backend: CeluneBackend) -> None:
    """Release the singing runtime and clear its stored reload recipe."""
    engine.backend_pipe.clear("right")
    with contextlib.suppress(Exception):
        reload.dispose_backend(slot_backend)
    engine.right_backend = None
    engine._right_backend_spec = None
    engine._right_backend_kwargs = {}
    engine.loaded = True
