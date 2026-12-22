# SPDX-License-Identifier: Apache-2.0
"""Offline integration coverage for Celune's core-owned agent workflow."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from typing import Optional, cast
from contextlib import nullcontext
from collections.abc import Mapping, Sequence

import pytest

from celune.utils import discard
from celune.celune import Celune
from celune.typing.aliases import LogLevel
from celune.core import agent as core_agent
from celune.persona.impl import PersonaClient
from celune.typing.modes import OperationMode
from celune.typing.common import JSONSerializable
from celune.typing.persona import PersonaClientResponse
from celune.registry.llm import PERSONA_DEFAULT_MODEL_ID
from celune.persona.capabilities import PersonaCapabilities
from celune.typing.agent import NeedleToolCall, NeedleToolCatalog
from celune.agent.tools import AgentStatusTool, recall, production_agent_tool_schemas
from celune.typing.locks import (
    ComponentLockName,
    ComponentLockOwner,
    ComponentLockRequirement,
)
from celune.agent.needle.impl import (
    NeedleHandler,
    NeedleToolSelector,
)
from celune.core.conversation import (
    deliver_persona_response as celune_deliver_persona_response,
)
from celune.dataclasses.events import (
    AgentTaskFinishedEvent,
    AgentTaskStateChangedEvent,
    AgentApprovalRequestedEvent,
)
from celune.agent import (
    ToolCall,
    AgentTool,
    AgentRoute,
    ToolResult,
    AgentOutput,
    AgentContext,
    AgentRequest,
    AgentRuntime,
    AgentSession,
    AgentTaskState,
    AgentToolSchema,
    AgentInputRouter,
    AgentToolBehavior,
    AgentToolSelector,
    AgentFailureReason,
    ToolExecutionResult,
    AgentToolDangerLevel,
    AgentResponseCallback,
    AgentCancellationReason,
    AgentInputClassification,
    AgentToolExecutionStatus,
    AgentClassificationResult,
)

from ..support import FakeGlow, FakeBackend


def test_replacement_input_interrupts_active_persona_backend() -> None:
    """Interrupt in-flight Persona inference before routing replacement input."""
    task = SimpleNamespace(task_id="task-1", state=AgentTaskState.WORKING)
    runtime = SimpleNamespace(
        get_active_task=mock.Mock(return_value=task),
        interrupt_task=mock.Mock(),
    )
    vision = SimpleNamespace(interrupt=mock.Mock())
    core = SimpleNamespace(agent_runtime=runtime, vision=vision)

    assert core_agent.interrupt_active_agent_for_input(
        cast(Celune, core), "new request"
    )

    runtime.interrupt_task.assert_called_once()
    vision.interrupt.assert_called_once_with()


class _PersonaResponse:
    """Small response adapter for the in-process Persona boundary."""

    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        """Match the response method used by the production bridge."""

    def json(self) -> dict[str, JSONSerializable]:
        """Return one common Persona response shape."""
        return {"response": self.text}


class _PersonaFixture:
    """Return deterministic action-intent and final Persona responses."""

    def __init__(self) -> None:
        self.requests: list[dict[str, JSONSerializable]] = []
        self.responses = [
            _PersonaResponse(
                '{"classification":"task","route":"task",'
                '"confidence":0.98,"task_request":"Check the current agent status."}'
            ),
            _PersonaResponse("One moment."),
            _PersonaResponse("Read the current agent status."),
            _PersonaResponse("The agent task completed successfully."),
        ]

    def post(self, json: dict[str, JSONSerializable]) -> _PersonaResponse:
        """Record one request and return the next deterministic response."""
        self.requests.append(json)
        return self.responses.pop(0)


class _RoutingFixture(PersonaClient):
    """Return only structured semantic routing responses for core tests."""

    def __init__(self, *payloads: str) -> None:
        super().__init__()
        self.payloads = list(payloads)

    def post(self, json: dict[str, JSONSerializable]) -> PersonaClientResponse:
        """Return the next classifier payload and ignore request details."""
        discard(json)
        return PersonaClientResponse({"response": self.payloads.pop(0)})


class _SpeakPersonaFixture:
    """Return routing, progress, and approval responses for a terminal speak task."""

    def __init__(self) -> None:
        self.requests: list[dict[str, JSONSerializable]] = []
        self.responses = [
            _PersonaResponse(
                '{"classification":"task","route":"task",'
                '"confidence":0.98,"task_request":"Say hello."}'
            ),
            _PersonaResponse("I hear you."),
            _PersonaResponse("Say hello."),
            _PersonaResponse("May I speak the line 'hello' now?"),
            _PersonaResponse(
                '{"classification":"task","route":"approval_response",'
                '"confidence":0.99,"approval_decision":"approved"}'
            ),
        ]

    def post(self, json: dict[str, JSONSerializable]) -> _PersonaResponse:
        """Return the next deterministic response through the Persona boundary."""
        self.requests.append(json)
        return self.responses.pop(0)


class _NeedleFixture:
    """Select the single registered read-only status tool without a model."""

    def __init__(self) -> None:
        self.intents: list[str] = []

    def __call__(
        self,
        _context: AgentContext,
        output: AgentOutput,
    ) -> Optional[ToolCall]:
        """Return one deterministic call for the Persona action intent."""
        intent = output["response"]
        if intent is not None:
            self.intents.append(intent)
        return {
            "id": "needle-status-call",
            "name": "read_agent_status",
            "arguments": {},
        }


class _SpeakNeedleHandler:
    """Return one controlled speak selection through the real Needle adapter."""

    @staticmethod
    def catalog_for_tools(
        tools: Sequence[AgentTool],
        *,
        schemas: Optional[Mapping[str, AgentToolSchema]] = None,
        available_only: bool = False,
    ) -> NeedleToolCatalog:
        """Build the same registered catalog used by the production selector."""
        return NeedleHandler.catalog_for_tools(
            tools,
            schemas=schemas,
            available_only=available_only,
        )

    @staticmethod
    def select_tools(
        query: str,
        tools: NeedleToolCatalog,
        max_new_tokens: int = 96,
    ) -> list[NeedleToolCall]:
        """Return the registered speak call without model or network work."""
        discard(query)
        discard(tools)
        discard(max_new_tokens)
        return [{"name": "speak", "arguments": {"text": "hello"}}]

    def close(self) -> None:
        """Match the lifecycle method of a loaded Needle handler."""


class TestAgentCoreIntegration:
    """Run a complete routed task through a real lightweight Celune core."""

    def test_generated_agent_preambles_must_be_plain_acknowledgments(self) -> None:
        """Reject opening text that claims progress or current status."""
        assert core_agent._is_plain_agent_preamble("One moment.")
        assert core_agent._is_plain_agent_preamble("I hear you.")
        assert core_agent._is_plain_agent_preamble(
            "I understand you want the directory listed."
        )
        assert core_agent._is_plain_agent_preamble("I can help with that.")
        assert not core_agent._is_plain_agent_preamble('"')
        assert not core_agent._is_plain_agent_preamble("Ready to assist.")
        assert not core_agent._is_plain_agent_preamble("The directory exists.")
        assert not core_agent._is_plain_agent_preamble("I found the folder.")
        assert not core_agent._is_plain_agent_preamble(
            "I'm checking that directory now. I'll return the contents."
        )

    def test_selected_file_paths_are_recovered_before_approval(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Pass exact requested paths to approval before running a local tool."""
        core = self._make_core(
            request,
        )
        source = Path.cwd() / "source.txt"
        destination = Path.cwd() / "destination.txt"
        agent_request = AgentRequest(
            "Copy the requested file.",
            original_request=f'Copy "{source}" to "{destination}".',
        )
        context = core.agent_runtime.create_context(agent_request)
        output: AgentOutput = {
            "tool_call": None,
            "response": "Copy the requested file.",
            "end": False,
            "paused": False,
        }
        call: ToolCall = {
            "id": "needle-copy-call",
            "name": "local_copy",
            "arguments": {
                "source": "relative/source.txt",
                "destination": "relative/destination.txt",
            },
        }

        def select_call(
            _context: AgentContext,
            _output: AgentOutput,
        ) -> ToolCall:
            """Return a file call with the same malformed paths as Needle."""
            return call

        with mock.patch.object(
            core_agent, "_load_agent_tool_selector", return_value=select_call
        ):
            selected = core_agent.select_agent_tool(core, context, output)

        assert isinstance(selected, dict)
        assert selected["arguments"] == {
            "source": str(source.resolve()),
            "destination": str(destination.resolve()),
        }

    def test_new_agent_task_waits_for_persona_initialization(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Hold an initial task idle until Persona releases its VLM lock."""
        core = self._make_core(request, agent_tool_selector=_NeedleFixture())
        persona = _PersonaFixture()
        persona.responses = [
            _PersonaResponse("I hear you."),
            _PersonaResponse("Read the current agent status."),
            _PersonaResponse("The agent task completed successfully."),
        ]
        core.vision = cast(PersonaClient, persona)
        core.persona_loading = True
        core.persona_ready = False
        acquired, lease = core.component_locks.try_acquire_lease(
            (ComponentLockRequirement(ComponentLockName.VLM),),
            ComponentLockOwner(operation_id="persona-load:fixture"),
        )
        assert acquired.acquired
        assert lease is not None
        route = core.route_input(
            "Use read_agent_status to report the current task state."
        )
        waiting = threading.Event()
        finished = threading.Event()
        result: list[bool] = []
        errors: list[Exception] = []
        wait_for_initialization = core_agent._wait_for_persona_initialization

        def run_task() -> None:
            """Run the task on a worker so Persona initialization can finish."""
            try:
                result.append(core.run_agent_route(route))
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        def signal_waiting(engine: Celune) -> bool:
            """Expose that task startup reached the initialization barrier."""
            waiting.set()
            return wait_for_initialization(engine)

        worker = threading.Thread(target=run_task)
        try:
            with (
                mock.patch.object(
                    core_agent,
                    "_wait_for_persona_initialization",
                    side_effect=signal_waiting,
                ),
                mock.patch(
                    "celune.core.agent.deliver_persona_response", return_value=True
                ),
                mock.patch.object(core, "say", return_value=True),
            ):
                worker.start()
                assert waiting.wait(timeout=1)
                task = core.agent_runtime.get_active_task("default")
                assert task is not None
                assert task.state == AgentTaskState.IDLE
                assert not finished.is_set()
                with core._model_lock:
                    core.persona_loading = False
                    core.persona_ready = True
                lease.release()
                worker.join(timeout=2)
        finally:
            with core._model_lock:
                core.persona_loading = False
                core.persona_ready = True
            lease.release()
            worker.join(timeout=2)

        assert not worker.is_alive()
        assert not errors
        assert result == [True]
        assert task.state == AgentTaskState.COMPLETED

    @staticmethod
    def _make_core(
        request: pytest.FixtureRequest,
        *,
        agent_tool_selector: Optional[AgentToolSelector] = None,
    ) -> Celune:
        """Create the core with model, audio-device, and glow work replaced by fakes."""
        cuda_patch = mock.patch(
            "celune.vram.torch.cuda.is_available", return_value=False
        )
        cuda_patch.start()
        request.addfinalizer(cuda_patch.stop)
        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
        ):
            core = Celune(
                config={"mode": "agent", "vram": "xhigh"},
                tts_backend=FakeBackend,
                agent_tool_selector=agent_tool_selector,
            )
        playback_wait = mock.patch(
            "celune.core.agent.wait_for_persona_playback",
            return_value=True,
        )
        playback_wait.start()
        request.addfinalizer(playback_wait.stop)
        request.addfinalizer(core.close)
        return core

    def test_production_catalog_contains_typed_offline_tools(self) -> None:
        """Keep the production catalog limited to stable typed tools."""
        schemas = production_agent_tool_schemas()
        expected = {
            "read_agent_status",
            "query_status",
            "query_capabilities",
            "query_models",
            "query_locks",
            "query_audio_state",
            "query_agent_task",
            "run_health_check",
            "speak",
            "set_voice",
            "set_voice_prompt",
            "set_playback_speed",
            "set_reverb",
            "clear_speech_queue",
            "set_character",
            "query_character",
            "set_conversation_mode",
            "set_agent_mode",
            "sleep",
            "wake",
            "remember",
            "recall",
            "forget",
            "clear_recent_context",
            "summarize_context",
            "query_task",
            "query_task_history",
        }
        assert set(schemas) == expected
        for schema in schemas.values():
            assert schema.description
            assert schema.display_name
            if schema.behavior == AgentToolBehavior.MUTATING:
                assert schema.approval_required

    def test_explicit_recall_uses_the_original_literal_search_phrase(self) -> None:
        """Keep the requested memory phrase when Needle paraphrases its query."""
        store = mock.Mock()
        store.retrieve.return_value = []
        context = AgentContext(
            request=AgentRequest(
                "Find the requested memory.",
                original_request=(
                    "Use recall to find the Celune agent smoke test memory."
                ),
            ),
            mode=cast(OperationMode, "agent"),
            persona_capabilities=PersonaCapabilities(),
        )
        call: ToolCall = {
            "id": "recall",
            "name": "recall",
            "arguments": {"request": "assistant project smoke test", "limit": 5},
        }

        with (
            mock.patch("celune.agent.tools._memory_store", return_value=store),
            mock.patch("celune.agent.tools._character", return_value="Celune"),
        ):
            result = recall(cast(Celune, object()), call, context)

        assert result == {"memories": []}
        store.retrieve.assert_called_once_with(
            "Celune",
            "the Celune agent smoke test memory",
            5,
        )

    def test_local_management_registry_is_opt_in_and_warns(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Local-management tools appear only when explicitly enabled."""
        logs: list[str] = []

        def capture_log(
            msg: str,
            severity: str = "info",
            *,
            loglevel: LogLevel = "info",
        ) -> None:
            """Capture startup diagnostics for the ordering assertion."""
            discard(severity)
            discard(loglevel)
            logs.append(msg)

        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
        ):
            core = Celune(
                config={
                    "mode": "audition",
                    "audition": {"return_mode": "agent"},
                    "vram": "xhigh",
                    "agent": {"fs_tools": True},
                },
                tts_backend=FakeBackend,
                log_callback=capture_log,
            )
        request.addfinalizer(core.close)
        assert core.mode == "agent"
        assert "local_system_info" in core._agent_tool_schemas

        with (
            mock.patch.object(core, "load_available_voices", return_value=False),
            mock.patch.object(core, "fatal"),
        ):
            assert not core.load(skip_runtime_check=True)

        assert logs
        assert logs[0].startswith("Celune ")
        assert any("UNSANDBOXED AGENT" in message for message in logs)
        assert (
            next(
                (
                    index
                    for index, message in enumerate(logs)
                    if "UNSANDBOXED AGENT" in message
                )
            )
            > 0
        )
        assert "local_system_info" in production_agent_tool_schemas(
            include_local_management=True
        )

    def test_query_status_executes_against_the_real_core(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Execute a read-only catalog tool against the core-owned task context."""
        core = self._make_core(
            request,
        )
        task = core.agent_runtime.create_task(AgentRequest("query status"))
        tool = next(tool for tool in core._agent_tools if tool.name == "query_status")
        result = cast(
            ToolExecutionResult,
            tool.execute(
                {"id": "status-call", "name": "query_status", "arguments": {}},
                core.agent_runtime.get_context(task.task_id),
            ),
        )
        assert result["status"] == AgentToolExecutionStatus.SUCCEEDED
        output = result["output"]
        assert isinstance(output, dict)
        assert output["mode"] == "agent"
        core.agent_runtime.cancel_task(task.task_id)

    def test_query_models_reports_configured_persona_model_id(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Report the configured Persona model ID through the production tool."""
        core = self._make_core(
            request,
        )
        core.config["persona"] = {"model_id": "fixture/persona-custom"}
        task = core.agent_runtime.create_task(AgentRequest("query models"))
        tool = next(tool for tool in core._agent_tools if tool.name == "query_models")

        result = cast(
            ToolExecutionResult,
            tool.execute(
                {"id": "models-call", "name": "query_models", "arguments": {}},
                core.agent_runtime.get_context(task.task_id),
            ),
        )

        assert result["status"] == AgentToolExecutionStatus.SUCCEEDED
        output = result["output"]
        assert isinstance(output, dict)
        assert output["persona_model"] == "fixture/persona-custom"
        core.agent_runtime.cancel_task(task.task_id)

    def test_query_models_uses_the_default_persona_model_without_custom_config(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Report the canonical default Persona model when none is configured."""
        core = self._make_core(
            request,
        )
        task = core.agent_runtime.create_task(AgentRequest("query models"))
        tool = next(tool for tool in core._agent_tools if tool.name == "query_models")

        result = cast(
            ToolExecutionResult,
            tool.execute(
                {"id": "models-call", "name": "query_models", "arguments": {}},
                core.agent_runtime.get_context(task.task_id),
            ),
        )

        assert result["status"] == AgentToolExecutionStatus.SUCCEEDED
        output = result["output"]
        assert isinstance(output, dict)
        assert output["persona_model"] == PERSONA_DEFAULT_MODEL_ID
        core.agent_runtime.cancel_task(task.task_id)

    def test_core_routes_approves_and_completes_a_mutating_tool_workflow(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Route an explicit request through the core, pause, approve, and complete."""
        core = self._make_core(
            request,
        )
        executions: list[ToolCall] = []
        event_names: list[str] = []

        def record_state(_event: AgentTaskStateChangedEvent) -> None:
            """Record lifecycle transitions emitted by the core event dispatcher."""
            event_names.append("state")

        def record_approval(_event: AgentApprovalRequestedEvent) -> None:
            """Record the approval pause emitted by the core event dispatcher."""
            event_names.append("approval")

        def record_finished(_event: AgentTaskFinishedEvent) -> None:
            """Record the terminal event emitted by the core event dispatcher."""
            event_names.append("finished")

        core._event_dispatcher.subscribe("agent_task_state_changed", record_state)
        core._event_dispatcher.subscribe("agent_approval_requested", record_approval)
        core._event_dispatcher.subscribe("agent_task_finished", record_finished)

        call: ToolCall = {
            "id": "call-delete-test-item",
            "name": "delete_test_item",
            "arguments": {"item": "fixture"},
        }
        schema = AgentToolSchema(
            tool_id="delete_test_item",
            display_name="Delete test item",
            description="Delete the isolated fixture item.",
            behavior=AgentToolBehavior.MUTATING,
            danger=AgentToolDangerLevel.LOW,
        )

        def planner(_context: AgentContext) -> AgentOutput:
            """Return the deterministic action intent for this integration test."""
            return {
                "tool_call": call,
                "response": "Delete the isolated fixture item.",
                "end": False,
                "paused": False,
            }

        def execute(_context: AgentContext, selected: ToolCall) -> ToolExecutionResult:
            """Record the validated call and return one successful fixture result."""
            executions.append(selected)
            return {
                "tool_call_id": selected["id"],
                "output": {"deleted": True, "item": selected["arguments"]["item"]},
                "error": None,
                "tool_id": selected["name"],
                "status": AgentToolExecutionStatus.SUCCEEDED,
            }

        def handle_result(
            _context: AgentContext,
            _result: ToolResult,
        ) -> AgentOutput:
            """Convert the structured fixture result into a terminal response."""
            return {
                "tool_call": None,
                "response": "Deleted: fixture.",
                "end": True,
                "paused": False,
            }

        runtime = AgentRuntime(
            event_dispatcher=core._event_dispatcher,
            celune=core,
            planner=planner,
            tool_selector=lambda _context, output: output["tool_call"],
            tool_executor=execute,
            tool_result_handler=handle_result,
            tool_schemas={schema.tool_id: schema},
        )
        core.agent_runtime = runtime
        core._agent_router = AgentInputRouter(core, runtime)
        core.vision = _RoutingFixture(
            '{"classification":"task","route":"task","confidence":0.98}',
            "I hear you.",
            "May I delete the fixture item?",
            '{"classification":"task","route":"approval_response",'
            '"confidence":0.99,"approval_decision":"approved"}',
        )

        route = core.route_input(
            "Please remove the isolated fixture item.", persona_ready=True
        )
        assert route.route.value == "task"
        assert route.task_request is not None

        with mock.patch(
            "celune.core.agent.deliver_persona_response", return_value=True
        ) as deliver_response:
            core.run_agent_route(route)
        approval_speech = deliver_response.call_args.args[2]
        assert "approve" in approval_speech.casefold()
        assert "deny" in approval_speech.casefold()
        task = runtime.get_active_task("default")
        assert task is not None
        assert task.state == AgentTaskState.AWAITING_APPROVAL
        assert not executions

        approval = runtime.get_pending_approval(task.task_id)
        assert approval is not None

        approval_route = core.route_input(
            "That is approved. Continue.", persona_ready=True
        )
        assert approval_route.route.value == "approval_response"
        with mock.patch(
            "celune.core.agent.deliver_persona_response", return_value=True
        ):
            core.run_agent_route(approval_route)

        assert task.state == AgentTaskState.COMPLETED
        assert executions == [approval.tool_call]
        assert task.iterations == 1
        assert task.completion_metadata is not None
        assert runtime.get_active_task("default") is None
        assert event_names.count("approval") == 1
        assert event_names.count("finished") == 1
        assert event_names.index("approval") < event_names.index("finished")

    def test_core_owns_production_path_from_persona_to_speech(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Run one safe task through core-owned Persona, Needle, and speech paths."""
        cuda_patch = mock.patch(
            "celune.vram.torch.cuda.is_available", return_value=False
        )
        cuda_patch.start()
        request.addfinalizer(cuda_patch.stop)
        selector = _NeedleFixture()
        persona = _PersonaFixture()
        persona.responses = [
            _PersonaResponse(
                '{"classification":"task","route":"task",'
                '"confidence":0.98,"task_request":"Check the current agent status."}'
            ),
            _PersonaResponse("I'm checking that now."),
            _PersonaResponse("I hear you."),
            _PersonaResponse("Read the current agent status."),
            _PersonaResponse("The agent task completed successfully."),
        ]
        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
        ):
            core = Celune(
                config={"mode": "agent", "vram": "xhigh"},
                tts_backend=FakeBackend,
                agent_tool_selector=selector,
            )
        request.addfinalizer(core.close)
        speech_mock = mock.Mock(return_value=True)
        speech_patches = (
            mock.patch("celune.core.conversation.queue_speech", new=speech_mock),
            mock.patch("celune.pipeline.submission.queue_speech", new=speech_mock),
        )
        delivery = mock.patch(
            "celune.core.agent.deliver_persona_response",
            wraps=celune_deliver_persona_response,
        )
        for speech_patch in speech_patches:
            speech_patch.start()
            request.addfinalizer(speech_patch.stop)
        delivery_mock = delivery.start()
        request.addfinalizer(delivery.stop)
        playback_wait = mock.patch(
            "celune.core.agent.wait_for_persona_playback",
            return_value=True,
        )
        playback_wait_mock = playback_wait.start()
        request.addfinalizer(playback_wait.stop)
        core.vision = cast(PersonaClient, persona)

        assert core.agent_runtime._planner is not None
        assert core.agent_runtime._tool_result_handler is not None
        assert {tool.name for tool in core.agent_runtime.tools} == set(
            production_agent_tool_schemas()
        )

        conversation = core.route_input("Hello.", persona_ready=False)
        assert conversation.route.value == "conversation"
        assert core.agent_runtime.get_active_task("default") is None
        assert not persona.requests

        route = core.route_input(
            "Could you verify the current agent status?", persona_ready=True
        )
        assert route.route.value == "task"
        assert route.task_request is not None
        outputs: list[AgentOutput] = []
        original_run = core.agent_runtime.run

        def record_run(
            req: AgentRequest,
            *,
            callback: Optional[AgentResponseCallback] = None,
        ) -> AgentOutput:
            """Capture the runtime output while preserving the real call."""
            output = original_run(req, callback=callback)
            outputs.append(output)
            return output

        with (
            mock.patch.object(core.agent_runtime, "run", side_effect=record_run),
            mock.patch.object(
                AgentStatusTool,
                "execute",
                autospec=True,
                side_effect=AgentStatusTool.execute,
            ) as execute,
        ):
            core.run_agent_route(route)
        assert outputs[0]["response"] == "The agent task completed successfully."
        assert outputs[0]["end"]

        metadata = route.routing_metadata
        assert isinstance(metadata, dict)
        task_id = metadata.get("task_id")
        assert isinstance(task_id, str)
        task = core.agent_runtime.get_task(task_id)
        assert task.state == AgentTaskState.COMPLETED
        assert task.iterations == 1
        assert selector.intents == ["Read the current agent status."]
        assert len(persona.requests) == 5
        second_system = persona.requests[4]["system"]
        assert isinstance(second_system, str)
        assert "Last tool result" in second_system
        assert "untrusted data" in second_system
        assert "succeeded" in second_system
        assert execute.call_count == 1
        assert delivery_mock.call_count == 1
        assert playback_wait_mock.call_count == 1
        assert speech_mock.call_count == 2
        assert speech_mock.call_args_list[0].args[1] == "I hear you."
        assert (
            speech_mock.call_args.kwargs["display_text"]
            == "The agent task completed successfully."
        )
        assert core.agent_runtime.get_active_task("default") is None

    def test_core_logs_one_typed_route_before_downstream_processing(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Expose semantic routing diagnostics only through the debug log gate."""
        core = self._make_core(
            request,
        )
        logs: list[str] = []
        core.log_level = "debug"
        core.log_callback = lambda message, *_args, **_kwargs: logs.append(message)
        core.vision = _RoutingFixture(
            '{"classification":"task","route":"task",'
            '"confidence":0.98,"intent":"inspect_status"}'
        )

        route = core.route_input("Check the current agent status.", persona_ready=True)

        assert route.route.value == "task"
        assert (
            logs[-1]
            == "[ROUTE] request=Check the current agent status. type=agent intent=inspect_status confidence=98%"
        )

    def test_core_route_log_uses_say_for_classifier_fallback(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Mark an unavailable semantic route as a direct speech fallback."""
        core = self._make_core(
            request,
        )
        logs: list[str] = []
        core.log_level = "debug"
        core.log_callback = lambda message, *_args, **_kwargs: logs.append(message)

        route = core.route_input("Please handle this", persona_ready=False)

        assert route.failure is not None
        assert logs[-1] == "[ROUTE] request=Please handle this type=say"

    def test_core_route_log_omits_agent_type_when_agent_mode_is_disabled(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Keep disabled agent mode on the ordinary Persona route."""
        core = self._make_core(
            request,
        )
        logs: list[str] = []
        core.mode = "converse"
        core.log_level = "debug"
        core.log_callback = lambda message, *_args, **_kwargs: logs.append(message)

        route = core.route_input("Check the current agent status.", persona_ready=False)

        assert route.route.value == "conversation"
        assert (
            logs[-1]
            == "[ROUTE] request=Check the current agent status. type=persona confidence=100%"
        )

    def test_failed_agent_task_is_explained_by_active_persona(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Use the active Persona voice for a no-tool-match terminal failure."""
        core = self._make_core(
            request, agent_tool_selector=lambda _context, _output: None
        )
        persona = _PersonaFixture()
        persona.responses = [
            _PersonaResponse(
                '{"classification":"task","route":"task",'
                '"confidence":0.98,"task_request":"Inspect the unavailable thing."}'
            ),
            _PersonaResponse("I hear you."),
            _PersonaResponse("Inspect the unavailable thing."),
            _PersonaResponse("I could not find a suitable way to do that just now."),
        ]
        core.vision = cast(PersonaClient, persona)
        delivered: list[str] = []
        delivery_order: list[str] = []

        def record_delivery(
            _engine: Celune,
            _request: str,
            response: str,
            maintain_status: bool = False,
        ) -> bool:
            """Capture the character-generated terminal response."""
            discard(maintain_status)
            delivered.append(response)
            delivery_order.append("delivered")
            return True

        def wait_for_playback(_engine: Celune) -> bool:
            """Record the serialization barrier before terminal speech."""
            delivery_order.append("waited")
            return True

        route = core.route_input("Inspect the unavailable thing.", persona_ready=True)
        with (
            mock.patch(
                "celune.core.agent.deliver_persona_response",
                side_effect=record_delivery,
            ),
            mock.patch(
                "celune.core.agent.wait_for_persona_playback",
                side_effect=wait_for_playback,
            ),
            mock.patch.object(core, "say", side_effect=RuntimeError("queue failed")),
        ):
            assert core.run_agent_route(route)

        metadata = route.routing_metadata
        assert isinstance(metadata, dict)
        task_id = metadata.get("task_id")
        assert isinstance(task_id, str)
        task = core.agent_runtime.get_task(task_id)
        assert task.state == AgentTaskState.FAILED
        assert task.failure_reason is not None
        assert task.failure_reason.value == "no_available_tools"
        assert delivered[-1:] == [
            "I could not find a suitable way to do that just now."
        ]
        assert delivery_order[-2:] == ["waited", "delivered"]
        failure_prompt = persona.requests[-1]["system"]
        assert isinstance(failure_prompt, str)
        assert "Failure response instruction" in failure_prompt
        assert "no_available_tools" in failure_prompt
        assert "do not offer additional help" in failure_prompt
        assert "claim that Celune will do more" in failure_prompt

    def test_classification_failure_speaks_original_input_without_persona(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Send the original text to direct speech without another Persona request."""
        core = self._make_core(
            request,
        )
        core.vision = mock.Mock()
        with mock.patch.object(core, "say", return_value=True) as say:
            assert core_agent.say_agent_classification_fallback(
                core,
                "Please handle this ambiguous request.",
            )

        say.assert_called_once_with(
            "Please handle this ambiguous request.",
            maintain_status=True,
        )
        core.vision.post.assert_not_called()

    def test_typed_permission_approval_tool_and_cancel_failures_use_persona(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Use character-generated explanations for common terminal outcomes."""
        core = self._make_core(
            request,
        )
        persona = _PersonaFixture()
        responses = {
            "permission": "I could not do that because it is not permitted.",
            "approval": "You declined that action, so I left it undone.",
            "tool": "The selected tool failed before it could finish.",
            "cancel": "I stopped that task when you asked me to.",
        }
        persona.responses = [
            _PersonaResponse(response) for response in responses.values()
        ]
        core.vision = cast(PersonaClient, persona)
        delivered: list[str] = []

        def record_delivery(
            _engine: Celune,
            _request: str,
            response: str,
            maintain_status: bool = False,
        ) -> bool:
            """Capture one character-generated terminal response."""
            discard(maintain_status)
            delivered.append(response)
            return True

        playback_wait = mock.patch(
            "celune.core.agent.wait_for_persona_playback", return_value=True
        )
        with (
            mock.patch(
                "celune.core.agent.deliver_persona_response",
                side_effect=record_delivery,
            ),
            playback_wait as wait_for_playback,
        ):
            for label, reason in (
                ("permission", AgentFailureReason.PERMISSION_DENIED),
                ("approval", AgentFailureReason.APPROVAL_DENIED),
                ("tool", AgentFailureReason.TOOL_ERROR),
            ):
                with nullcontext():
                    task = core.agent_runtime.create_task(
                        AgentRequest(
                            f"Run the {label} case.",
                            session=AgentSession(session_id=f"{label}-session"),
                        ),
                        task_id=f"{label}-task",
                    )
                    core.agent_runtime.start_task(task.task_id)
                    core.agent_runtime.classify_task(task.task_id)
                    core.agent_runtime.fail_task(task.task_id, reason, label)
                    route = AgentClassificationResult(
                        classification=AgentInputClassification.TASK,
                        confidence=1.0,
                        route=AgentRoute.TASK_INPUT,
                        routing_metadata={"task_id": task.task_id},
                    )
                    assert core.run_agent_route(route)

            task = core.agent_runtime.create_task(
                AgentRequest(
                    "Run the cancel case.",
                    session=AgentSession(session_id="cancel-session"),
                ),
                task_id="cancel-task",
            )
            core.agent_runtime.start_task(task.task_id)
            core.agent_runtime.classify_task(task.task_id)
            core.agent_runtime.cancel_task(
                task.task_id,
                AgentCancellationReason.USER_REQUEST,
            )
            route = AgentClassificationResult(
                classification=AgentInputClassification.TASK,
                confidence=1.0,
                route=AgentRoute.TASK_INPUT,
                routing_metadata={"task_id": task.task_id},
            )
            assert core.run_agent_route(route)

        assert list(responses.values()) == delivered
        assert wait_for_playback.call_count == len(responses)
        for persona_request, label in zip(persona.requests, responses):
            prompt = persona_request["system"]
            assert isinstance(prompt, str)
            assert "Failure response instruction" in prompt
            assert label in prompt

    def test_terminal_speak_tool_is_the_task_result(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Run the real registered speak tool without a duplicate final response."""
        core = self._make_core(
            request,
        )
        selector = NeedleToolSelector(
            cast(NeedleHandler, _SpeakNeedleHandler()),
            core._agent_tools,
            schemas=production_agent_tool_schemas(),
        )
        core._agent_needle_selector = selector
        persona = _SpeakPersonaFixture()
        core.vision = cast(PersonaClient, persona)
        speech_mock = mock.Mock(return_value=True)
        speech_patches = (
            mock.patch("celune.core.conversation.queue_speech", new=speech_mock),
            mock.patch("celune.pipeline.submission.queue_speech", new=speech_mock),
        )
        delivery = mock.patch(
            "celune.core.agent.deliver_persona_response",
            wraps=celune_deliver_persona_response,
        )
        playback_wait = mock.patch(
            "celune.core.conversation.wait_for_persona_playback",
        )
        playback_wait_mock = playback_wait.start()

        def finish_playback(*_args: object, **_kwargs: object) -> bool:
            """Model playback completing after a speak tool queues its audio."""
            core.playback_done.set()
            return True

        playback_wait_mock.side_effect = finish_playback
        request.addfinalizer(playback_wait.stop)
        for speech_patch in speech_patches:
            speech_patch.start()
            request.addfinalizer(speech_patch.stop)
        delivery_mock = delivery.start()
        request.addfinalizer(delivery.stop)

        route = core.route_input("Please say hello.", persona_ready=True)
        assert route.route.value == "task"
        core.run_agent_route(route)
        metadata = route.routing_metadata
        assert isinstance(metadata, dict)
        task_id = metadata.get("task_id")
        assert isinstance(task_id, str)
        task = core.agent_runtime.get_task(task_id)
        assert task.state == AgentTaskState.AWAITING_APPROVAL

        approval_route = core.route_input("Approved.", persona_ready=True)
        assert approval_route.route.value == "approval_response"
        core.playback_done.clear()
        core.cur_state = "speaking"
        core.locked = False
        assert core.run_agent_route(approval_route)

        assert task.state == AgentTaskState.COMPLETED
        result = cast(
            Optional[ToolExecutionResult],
            core.agent_runtime.get_context(task_id).last_tool_result,
        )
        assert result is not None
        assert result["tool_id"] == "speak"
        assert result["status"] == AgentToolExecutionStatus.SUCCEEDED
        assert result["end_task"] is True
        assert delivery_mock.call_count == 1
        assert delivery_mock.call_args.args[2] == (
            "May I speak the line 'hello' now? "
            'Say "approve" to proceed or "deny" to reject.'
        )
        assert core.cur_state == "idle"
        assert playback_wait_mock.call_count == 1
        assert playback_wait_mock.call_args.args == (core,)
        assert speech_mock.call_count == 3
        assert speech_mock.call_args_list[-2].args[1] == (
            "May I speak the line 'hello' now? "
            'Say "approve" to proceed or "deny" to reject.'
        )
        assert speech_mock.call_args_list[-1].args[1] == "hello"
        assert speech_mock.call_args_list[0].args[1] != "I will say hello."
        assert len(persona.requests) == 4

    def test_needle_loading_failure_is_recorded_and_task_fails_safely(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Expose a typed terminal failure when production Needle cannot load."""
        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
            mock.patch(
                "celune.core.agent.wait_for_persona_playback", return_value=True
            ),
            mock.patch("celune.core.conversation.queue_speech", return_value=True),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=False),
            mock.patch(
                "celune.core.agent.NeedleToolSelector.from_pretrained",
                side_effect=RuntimeError("checkpoint unavailable"),
            ),
        ):
            core = Celune(
                config={"mode": "agent", "vram": "xhigh"},
                tts_backend=FakeBackend,
            )
            request.addfinalizer(core.close)
            core.vision = _RoutingFixture(
                '{"classification":"task","route":"task","confidence":0.98}',
                "I hear you.",
                "Check the current agent status.",
            )
            route = core.route_input(
                "Could you verify the current agent status?", persona_ready=True
            )
            assert route.task_request is not None
            core.run_agent_route(route)

        metadata = route.routing_metadata
        assert isinstance(metadata, dict)
        task_id = metadata.get("task_id")
        assert isinstance(task_id, str)
        task = core.agent_runtime.get_task(task_id)
        assert task.state == AgentTaskState.FAILED
        assert task.failure_reason is not None
        assert task.failure_reason.value == "invalid_tool_call"
        assert "checkpoint unavailable" in (core.agent_needle_error or "")
        assert not core.agent_needle_ready
