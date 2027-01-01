# SPDX-License-Identifier: Apache-2.0
"""Engine orchestration for Persona conversation and speech delivery."""

from __future__ import annotations

import queue
import threading
from uuid import uuid4
from typing import TYPE_CHECKING, Union, Optional

from ..i18n import string
from ..utils import format_error_message, strip_reasoning_traces
from .concurrency import run_in_daemon_thread
from ..pipeline.submission import say, queue_speech
from ..pipeline.buffering import notify_component_busy
from ..pipeline.capture import (
    SpeechCapture,
    active_speech_capture,
    use_speech_capture,
)
from ..persona.impl import persona_enabled, compact_persona_history
from ..typing.agent import AgentRoute, AgentClassificationFailureKind
from ..typing.locks import (
    ComponentLockName,
    ComponentLockOwner,
    ComponentLockRequirement,
)
from ..persona.conversation import (
    extract_persona_text,
    build_persona_request,
    store_persona_memories,
    classify_persona_memories,
)
from ..dataclasses.celune import PersonaTurnInput
from ..typing.modes import OperationState

if TYPE_CHECKING:
    from ..celune import Celune


def think(engine: Celune, text: str) -> bool:
    """Queue one text input for Persona or the active agent route."""
    capture = active_speech_capture()
    transferred = False
    try:
        accepted, transferred = _submit_think(engine, text, capture)
        return accepted
    finally:
        if capture is not None and not transferred:
            capture.finish()


def _submit_think(
    engine: Celune,
    text: str,
    capture: Optional[SpeechCapture],
) -> tuple[bool, bool]:
    """Queue a turn and report whether capture ownership moved to its worker."""
    if (
        getattr(engine, "operation_state", OperationState.NORMAL)
        is OperationState.DEGRADED
    ):
        return False, False
    if engine.test_finished or engine.backend_mode == "agent_test":
        return False, False
    if not persona_enabled(engine.config):
        return say(engine, text), False
    if getattr(engine.backend, "singing", False):
        message = string("celune.persona_unavailable_singing")
        engine.log(message, "warning")
        engine.toast(message, severity="warning")
        return False, False
    if engine.input_mode != "text_to_speech":
        engine.log(string("celune.text_input_unavailable_vc"), "warning")
        engine.error_callback(string("celune.not_possible"))
        return False, False

    if engine.is_in_tutorial:
        message = string("celune.speech_input_disabled_tutorial")
        engine.log(message, "warning")
        engine.toast(message, severity="warning")
        return False, False

    from . import agent as core_agent

    with engine.persona_turn_lock:
        turn_generation = engine.persona_turn_generation
    with engine.say_lock:
        if engine.persona_queue.full():
            message = string("webui.busy_try_again")
            engine.log(message, "warning")
            engine.toast(message, severity="warning")
            return False, False
        core_agent.interrupt_active_agent_for_input(engine, text)
        engine.persona_queue.put_nowait(
            PersonaTurnInput(text, turn_generation, capture)
        )
        thread = engine.persona_thread
        if thread is not None and thread.is_alive():
            return True, capture is not None

        engine.status_callback(string("status.thinking"))
        engine.progress_callback(None, None)
        engine._ready_announced = False
        thread = threading.Thread(target=_think_worker, args=(engine,), daemon=True)
        engine._persona_thread = thread
        thread.start()
    return True, capture is not None


async def think_async(engine: Celune, text: str) -> bool:
    """Queue one Persona input without blocking an async caller."""
    return await run_in_daemon_thread(think, engine, text)


def current_persona_turn_generation(engine: Celune) -> int:
    """Return the generation that identifies current Persona work."""
    with engine.persona_turn_lock:
        return engine.persona_turn_generation


def invalidate_persona_turn(engine: Celune) -> int:
    """Invalidate work from the current Persona turn and return the new generation."""
    with engine.persona_turn_lock:
        engine.persona_turn_generation += 1
        return engine.persona_turn_generation


def _persona_turn_is_current(engine: Celune, generation: int) -> bool:
    """Return whether one Persona turn has not been superseded by barge-in."""
    return current_persona_turn_generation(engine) == generation


def _say_for_persona_turn(engine: Celune, text: str, generation: int) -> bool:
    """Queue Persona fallback speech only while its originating turn remains current."""
    with engine.persona_turn_lock:
        if engine.persona_turn_generation != generation:
            return False
        return say(engine, text)


def deliver_persona_response(
    engine: Celune,
    request: str,
    response: str,
    maintain_status: bool = False,
) -> bool:
    """Record and queue one response generated through the agent Persona bridge.

    Args:
        engine: Runtime that owns the Persona response.
        request: User request associated with the response.
        response: Generated text to queue for speech.
        maintain_status: Preserve the action status through playback completion.

    Returns:
        bool: ``True`` when response speech was queued.
    """
    if getattr(engine.backend, "singing", False):
        engine.log(string("celune.persona_unavailable_singing"), "warning")
        return False

    spoken_text = strip_reasoning_traces(response).strip()
    if not spoken_text:
        return False

    store_persona_memories(engine, request)
    history = getattr(engine, "persona_history", None)
    if isinstance(history, list):
        history.extend(
            [
                {"role": "user", "content": request.strip()},
                {"role": "assistant", "content": spoken_text},
            ]
        )

    queued = queue_speech(
        engine,
        spoken_text,
        save=False,
        display_text=spoken_text,
        maintain_status=maintain_status,
    )
    if isinstance(history, list):
        compact_persona_history(engine)
    classify_persona_memories(engine, request)
    return queued


def think_persona(
    engine: Celune,
    request: str,
    *,
    turn_generation: Optional[int] = None,
) -> bool:
    """Generate, record, and speak one ordinary Persona response."""
    if turn_generation is None:
        turn_generation = current_persona_turn_generation(engine)
    if getattr(engine.backend, "singing", False):
        engine.log(string("celune.persona_unavailable_singing"), "warning")
        return False

    if not _persona_turn_is_current(engine, turn_generation):
        return False
    store_persona_memories(engine, request)
    if not _persona_turn_is_current(engine, turn_generation):
        return False
    payload = build_persona_request(engine, request)
    attachments = getattr(engine, "persona_attachments", None)
    lease = None
    manager = getattr(engine, "component_locks", None)
    if manager is not None:
        acquisition, lease = manager.try_acquire_lease(
            (ComponentLockRequirement(ComponentLockName.VLM),),
            ComponentLockOwner(operation_id=f"persona:{uuid4().hex}"),
        )
        if not acquisition.acquired:
            busy = acquisition.busy
            assert busy is not None
            notify_component_busy(engine, "think", busy)
            if isinstance(attachments, list):
                attachments.clear()
            return False

    try:
        vision = engine.vision
        if vision is None:
            engine.log(string("pipeline.persona_not_connected"), "warning")
            return False

        response = vision.post(json=payload)
        response.raise_for_status()
        spoken_text = extract_persona_text(response.json())
        if not _persona_turn_is_current(engine, turn_generation):
            return False
    except Exception as error:
        engine.log(
            format_error_message(
                string("pipeline.persona_request_failed"),
                error,
                engine.log_level,
            ),
            "warning",
        )
        return False
    finally:
        if lease is not None:
            lease.release()
        if isinstance(attachments, list):
            attachments.clear()

    if not spoken_text:
        engine.log(string("pipeline.persona_empty_response"), "warning")
        return False

    with engine.persona_turn_lock:
        if engine.persona_turn_generation != turn_generation:
            return False
        history = getattr(engine, "persona_history", None)
        if isinstance(history, list):
            history.extend(
                [
                    {"role": "user", "content": request.strip()},
                    {"role": "assistant", "content": spoken_text},
                ]
            )

        queued = queue_speech(
            engine,
            spoken_text,
            save=False,
            display_text=spoken_text,
        )
    if not _persona_turn_is_current(engine, turn_generation):
        return queued
    if isinstance(history, list):
        compact_persona_history(engine)
    classify_persona_memories(engine, request)
    return queued


def _think_worker(engine: Celune) -> None:
    """Fetch queued Persona responses without blocking Celune's UI thread."""
    current_thread = threading.current_thread()
    try:
        while not engine.exit_requested:
            try:
                turn_input = engine.persona_queue.get(timeout=0.1)
            except queue.Empty:
                with engine.say_lock:
                    if not engine.persona_queue.empty():
                        continue
                    if engine.persona_thread is current_thread:
                        engine._persona_thread = None
                    return

            capture = (
                turn_input.speech_capture
                if isinstance(turn_input, PersonaTurnInput)
                else None
            )
            with use_speech_capture(capture, finish=True):
                _process_persona_turn(engine, turn_input)
    finally:
        while True:
            try:
                pending_input = engine.persona_queue.get_nowait()
            except queue.Empty:
                break
            if (
                isinstance(pending_input, PersonaTurnInput)
                and pending_input.speech_capture is not None
            ):
                pending_input.speech_capture.finish()
        with engine.say_lock:
            if engine.persona_thread is current_thread:
                engine._persona_thread = None


def _process_persona_turn(
    engine: Celune,
    turn_input: Union[PersonaTurnInput, str],
) -> None:
    """Route one queued input and submit its Persona or agent response."""
    from . import agent as core_agent
    from .lifecycle import persona_conn, start_persona_background_load

    if isinstance(turn_input, PersonaTurnInput):
        text = turn_input.text
        turn_generation = turn_input.generation
    else:
        text = turn_input
        turn_generation = current_persona_turn_generation(engine)
    if not _persona_turn_is_current(engine, turn_generation):
        return
    if not wait_for_persona_playback(engine, turn_generation):
        return

    engine.status_callback(string("status.thinking"))
    engine.cur_state = "thinking"
    engine.progress_callback(None, None)

    with engine.model_lock:
        persona_loading = engine.persona_loading
        persona_ready = engine.persona_ready
        vision = engine.vision

    route = core_agent.route_input(engine, text, persona_ready=persona_ready)
    if not _persona_turn_is_current(engine, turn_generation):
        return
    if route.failure is not None:
        can_prepare_persona = (
            route.failure.kind == AgentClassificationFailureKind.PERSONA_UNAVAILABLE
            and not persona_ready
        )
        if not can_prepare_persona:
            with engine.persona_turn_lock:
                if engine.persona_turn_generation == turn_generation:
                    core_agent.say_agent_classification_fallback(engine, text)
            return
    if route.route == AgentRoute.CLARIFICATION:
        clarification = route.clarification_prompt
        if clarification:
            _say_for_persona_turn(engine, clarification, turn_generation)
        return
    if route.route != AgentRoute.CONVERSATION:
        if _persona_turn_is_current(engine, turn_generation):
            core_agent.run_agent_route(
                engine,
                route,
                turn_generation=turn_generation,
            )
        return

    if persona_loading:
        _say_for_persona_turn(engine, text, turn_generation)
        return

    if not persona_ready:
        if vision is None:
            with engine.model_lock:
                if engine.vision is None:
                    engine.vision = persona_conn(engine)
                vision = engine.vision
        if vision is None:
            _say_for_persona_turn(engine, text, turn_generation)
            return
        start_persona_background_load(engine)
        _say_for_persona_turn(engine, text, turn_generation)
        return

    if think_persona(engine, text, turn_generation=turn_generation):
        return
    if not _persona_turn_is_current(engine, turn_generation):
        return
    if _say_for_persona_turn(engine, text, turn_generation):
        message = string("celune.persona_fallback_notice")
        engine.log(message, "warning")
        engine.toast(message, severity="warning")


def wait_for_persona_playback(
    engine: Celune,
    turn_generation: Optional[int] = None,
) -> bool:
    """Wait until playback is available, unless this turn has been interrupted."""
    while not engine.exit_requested:
        if turn_generation is not None and not _persona_turn_is_current(
            engine,
            turn_generation,
        ):
            return False
        engine.playback_done.wait(timeout=0.1)
        with engine.say_lock:
            if engine.reload_pending or engine.cur_state == "reloading":
                continue
            if not engine.locked and engine.cur_state not in {"generating", "speaking"}:
                return True
    return False
