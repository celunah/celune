# SPDX-License-Identifier: Apache-2.0
"""Lightweight UI and live agent test-mode workflows for Celune."""

from __future__ import annotations

import time
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional, cast

from .i18n import string
from .constants import APP_NAME
from .typing.modes import BackendMode, OperationState
from .typing.common import JSON, Config, JSONSerializable

_AGENT_TEST_REQUEST = "Check the current working directory and report the result."
_LIVE_CHECKS = (
    "live.persona",
    "live.routing",
    "live.task",
    "live.playback",
)

if TYPE_CHECKING:
    from .celune import Celune
    from .typing.agent import AgentClassificationResult


class _UITestBackend:
    """Identify the UI test runtime without importing a TTS backend."""

    is_fake = True
    singing = False


class UITestRuntime:
    """Provide the lightweight state and lifecycle used by UI test mode."""

    backend_mode: BackendMode = "ui_test"
    backend = _UITestBackend()
    voices: tuple[str, ...] = ()
    current_voice: Optional[str] = None
    current_character: Optional[str] = None
    use_normalization = False
    log_callback: Optional[Callable[[str, str], None]] = None

    def __init__(
        self,
        config: Config,
        backend_mode: BackendMode,
        log_level: str,
        startup_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        if backend_mode != "ui_test":
            raise ValueError(
                f"unknown backend mode for UI test runtime: {backend_mode}"
            )

        self.config = config
        self.log_level = log_level
        self._startup_callback = startup_callback
        self.cur_state = "idle"
        self.operation_state = OperationState.NORMAL
        self.test_finished = False
        self.test_result: Optional[JSON] = None
        self.locked = False
        self._closed = False

    def load(self) -> bool:
        """Complete lightweight startup without loading models or audio devices."""
        if self._startup_callback is not None:
            self._startup_callback(string("ui.startup_initializing_core"))
        self.log(string("celune.test_mode_active", app_name=APP_NAME))
        return not self._closed

    def log(self, message: str, severity: str = "info") -> None:
        """Send a runtime message to the attached UI when one is available."""
        if self.log_callback is not None:
            self.log_callback(message, severity)

    def finish_test_mode(
        self,
        mode: str,
        success: bool,
        *,
        detail: Optional[str] = None,
    ) -> JSON:
        """Record the UI test result and stop accepting runtime actions."""
        if self.test_result is not None:
            return self.test_result

        result: JSON = {
            "mode": mode,
            "success": success,
            "engine_state": "stopped",
            "task_state": None,
            "detail": detail,
        }
        self.test_result = result
        self.test_finished = True
        self.operation_state = OperationState.STOPPED
        self.cur_state = "stopped"
        self.locked = True
        return result

    def fatal(self) -> None:
        """Mark lightweight startup as failed."""
        self.operation_state = OperationState.FATAL
        self.cur_state = "error"

    def close(self) -> None:
        """Release the lightweight test runtime."""
        self._closed = True
        self.cur_state = "stopped"


def _task_state(engine: Celune, task_id: Optional[str]) -> Optional[str]:
    """Return a task state label when the controlled route created a task."""
    if task_id is None:
        return None
    try:
        return engine.agent_runtime.get_task(task_id).state.value
    except ValueError:
        return None


def _start_agent_test_pipeline(engine: Celune) -> None:
    """Start production speech workers with the test backend in the left slot."""
    backend = engine.backend
    if backend is None or not backend.is_fake:
        return
    if engine.backend_pipe.left is None and not backend.singing:
        engine.backend_pipe.assign("left", "tts", backend)

    playback_thread = engine.playback_thread
    if playback_thread is None or not playback_thread.is_alive():
        engine.loaded = True
        engine.model_ready.set()
        pipeline_thread = threading.Thread(
            target=engine.run_pipeline_jobs,
            daemon=True,
        )
        engine._playback_thread = pipeline_thread
        pipeline_thread.start()

    if engine.locked:
        engine.release_pipeline()


def _agent_test_route_failure(
    route: AgentClassificationResult, task_id: Optional[str]
) -> Optional[str]:
    """Describe why the controlled agent input did not start a task."""
    from .typing.agent import AgentRoute

    if route.failure is not None:
        return (
            f"{string('test.agent_classification_failed')}: {route.failure.kind.value}"
        )
    if route.route != AgentRoute.TASK:
        return string("test.agent_no_task_detected")
    if task_id is None:
        return string("test.agent_task_not_started")
    return None


def _wait_for_persona(engine: Celune, timeout_seconds: float) -> None:
    """Wait for the real Persona model to finish loading for agent test mode."""
    deadline = time.monotonic() + timeout_seconds
    while not engine.persona_ready:
        if not engine.persona_loading:
            raise RuntimeError("agent test Persona is unavailable")
        if time.monotonic() >= deadline:
            raise TimeoutError("agent test Persona loading timed out")
        time.sleep(0.1)


def _detail_for_error(engine: Celune, exc: Exception) -> str:
    """Return the normal or debug diagnostic for one live check failure."""
    from .utils import format_error

    detail = str(exc) or string("test.agent_failed")
    if getattr(engine, "log_level", "info") == "debug":
        return format_error(exc, "debug")
    return detail


def _check(name: str, status: str, detail: str) -> JSON:
    """Create one JSON-compatible diagnostic check record."""
    return {"name": name, "status": status, "detail": detail}


def agent_test_succeeded(result: Optional[JSON]) -> bool:
    """Return whether a completed agent diagnostic recorded overall success."""
    return result is not None and result.get("success") is True


def _skip_live_checks(checks: list[JSON], names: tuple[str, ...], reason: str) -> None:
    """Mark live stages skipped when an earlier prerequisite failed."""
    checks.extend(_check(name, "skipped", reason) for name in names)


def _speak_agent_test_message(
    engine: Celune,
    message: str,
    timeout_seconds: float,
) -> None:
    """Speak one test message and wait until its playback completes."""
    if not engine.playback_done.wait(timeout=timeout_seconds):
        raise TimeoutError("Previous speech did not finish before timeout.")
    if not engine.say(message, save=False):
        raise RuntimeError("The diagnostic message could not be queued for speech.")
    if not engine.playback_done.wait(timeout=timeout_seconds):
        raise TimeoutError("Diagnostic speech did not finish before timeout.")


def _announce_tool_result(
    engine: Celune,
    name: str,
    status: str,
    _detail: str,
    timeout_seconds: float,
) -> None:
    """Speak a short, localized status while keeping details in the test log."""
    status_message = string(
        "test.agent_tool_worked" if status == "passed" else "test.agent_tool_failed"
    )
    message = string(
        "test.agent_tool_announcement",
        tool=" ".join(name.split("_")),
        status=status_message,
    )
    _speak_agent_test_message(engine, message, timeout_seconds)


def _run_live_checks(
    engine: Celune,
    timeout_seconds: float,
    *,
    startup_success: bool,
    startup_detail: Optional[str],
) -> tuple[list[JSON], Optional[str]]:
    """Run the configured Persona, Needle, tool, response, and speech path."""
    from .typing.agent import (
        AgentTaskState,
        AgentToolExecutionStatus,
    )

    checks: list[JSON] = []
    task_id: Optional[str] = None
    if not startup_success:
        checks.append(
            _check(
                "live.startup",
                "failed",
                startup_detail or string("test.agent_startup_failed"),
            )
        )
        _skip_live_checks(checks, _LIVE_CHECKS, string("test.agent_startup_required"))
        return checks, task_id

    try:
        _wait_for_persona(engine, timeout_seconds)
    except Exception as exc:
        checks.append(_check("live.persona", "failed", _detail_for_error(engine, exc)))
        _skip_live_checks(
            checks,
            _LIVE_CHECKS[1:],
            string("test.agent_persona_required"),
        )
        return checks, task_id
    checks.append(_check("live.persona", "passed", string("test.agent_persona_ready")))

    try:
        _start_agent_test_pipeline(engine)
        route = engine.route_input(_AGENT_TEST_REQUEST, persona_ready=True)
    except Exception as exc:
        checks.append(_check("live.routing", "failed", _detail_for_error(engine, exc)))
        _skip_live_checks(
            checks,
            _LIVE_CHECKS[2:],
            string("test.agent_routing_required"),
        )
        return checks, task_id

    metadata = route.routing_metadata
    task_id = (
        metadata.get("task_id")
        if isinstance(metadata, dict) and isinstance(metadata.get("task_id"), str)
        else None
    )
    route_failure = _agent_test_route_failure(route, task_id)
    if route_failure is None and task_id is None:
        route_failure = string("test.agent_task_not_started")
    if route_failure is not None or task_id is None:
        checks.append(
            _check(
                "live.routing",
                "failed",
                route_failure or string("test.agent_task_not_started"),
            )
        )
        _skip_live_checks(
            checks,
            _LIVE_CHECKS[2:],
            string("test.agent_routing_required"),
        )
        return checks, task_id
    checks.append(_check("live.routing", "passed", string("test.agent_routing_passed")))

    try:
        delivered = engine.run_agent_route(route)
        final_state = _task_state(engine, task_id)
        if final_state != AgentTaskState.COMPLETED.value:
            if final_state in {
                AgentTaskState.FAILED.value,
                AgentTaskState.ABORTED.value,
                AgentTaskState.CANCELLED.value,
            }:
                engine.playback_done.wait(timeout=timeout_seconds)
            raise RuntimeError(
                f"agent test task ended in unexpected state: {final_state or 'none'}"
            )
        if not delivered:
            raise RuntimeError("agent test response was not queued")
        tool_result = engine.agent_runtime.get_context(task_id).last_tool_result
        if not isinstance(tool_result, dict):
            raise TypeError("agent test completed without executing a tool")
        result_metadata = cast(dict[str, JSONSerializable], tool_result)
        tool_id = result_metadata.get("tool_id")
        tool_status = result_metadata.get("status")
        if not isinstance(tool_id, str) or not tool_id.strip():
            raise RuntimeError("agent test tool result did not identify a tool")
        status_value = (
            tool_status.value
            if isinstance(tool_status, AgentToolExecutionStatus)
            else tool_status
            if isinstance(tool_status, str)
            else "unknown"
        )
        if status_value != AgentToolExecutionStatus.SUCCEEDED.value:
            raise RuntimeError(f"agent test tool execution failed: {status_value}")
        checks.append(
            _check(
                "live.task",
                "passed",
                f"tool={tool_id} status={status_value} state={final_state}",
            )
        )
    except Exception as exc:
        checks.append(_check("live.task", "failed", _detail_for_error(engine, exc)))
        checks.append(
            _check(
                "live.playback",
                "failed" if isinstance(exc, TimeoutError) else "skipped",
                _detail_for_error(engine, exc)
                if isinstance(exc, TimeoutError)
                else string("test.agent_task_required"),
            )
        )
        return checks, task_id

    if not engine.playback_done.wait(timeout=timeout_seconds):
        checks.append(
            _check(
                "live.playback",
                "failed",
                string("test.agent_playback_timeout"),
            )
        )
    else:
        checks.append(
            _check("live.playback", "passed", string("test.agent_playback_passed"))
        )
    return checks, task_id


def run_agent_test(
    engine: Celune,
    timeout_seconds: float = 30.0,
    *,
    startup_success: bool = True,
    startup_detail: Optional[str] = None,
    request_user: Optional[Callable[[str], Optional[str]]] = None,
) -> JSON:
    """Run the live task, announce tool results, and collect choice and approval.

    The test-only model catalog remains read-only. Every active production tool
    handler is exercised separately using temporary files and adapters for
    speech, memory, process, and application side effects. With a UI response
    callback, each tool result is spoken before the test presents a choice and
    an approval request for typed answers.

    Args:
        engine: A Celune engine instance.
        timeout_seconds: Maximum wait for Persona readiness and speech playback.
        startup_success: Whether the UI startup callback reported success.
        startup_detail: Optional startup failure detail for the report.
        request_user: Optional UI callback for the spoken choice and approval steps.

    Returns:
        JSON: The aggregate report recorded by the engine.
    """
    if timeout_seconds <= 0:
        raise ValueError("agent test timeout_seconds must be positive")

    from .agent.diagnostics import (
        run_agent_feature_checks,
        run_agent_interaction_checks,
    )

    checks: list[JSON] = []
    live_checks, task_id = _run_live_checks(
        engine,
        timeout_seconds,
        startup_success=startup_success,
        startup_detail=startup_detail,
    )
    checks.extend(live_checks)

    tool_result_callback: Optional[Callable[[str, str, str], None]] = None
    if request_user is not None:

        def announce_tool_result(name: str, status: str, detail: str) -> None:
            """Speak one tool result through the live test runtime."""
            _announce_tool_result(engine, name, status, detail, timeout_seconds)

        tool_result_callback = announce_tool_result
    try:
        checks.extend(
            run_agent_feature_checks(
                engine,
                tool_result_callback=tool_result_callback,
            )
        )
    except Exception as exc:
        checks.append(
            _check("features.setup", "failed", _detail_for_error(engine, exc))
        )

    if request_user is None:
        checks.extend(run_agent_interaction_checks(engine, None))
    else:

        def speak_before_request(prompt: str) -> Optional[str]:
            _speak_agent_test_message(engine, prompt, timeout_seconds)
            return request_user(prompt)

        checks.extend(run_agent_interaction_checks(engine, speak_before_request))
    final_state = _task_state(engine, task_id)
    success = not any(check.get("status") == "failed" for check in checks)
    return engine.finish_test_mode(
        "agent",
        success,
        task_state=final_state,
        checks=checks,
    )
