# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the bounded Phase 4 agent execution loop."""

from __future__ import annotations

from unittest import mock
from types import SimpleNamespace
from typing import Optional, cast
from contextlib import nullcontext

import pytest

from celune.celune import Celune
from celune.agent.persona import PersonaAgentBridge
from celune.extensions.events import EventDispatcher
from celune.typing.persona import PersonaClientResponse
from celune.typing.common import JSON
from celune.dataclasses.events import AgentTaskStateChangedEvent
from celune.agent import (
    ToolCall,
    AgentTool,
    ToolResult,
    AgentOutput,
    AgentRequest,
    AgentRuntime,
    AgentSession,
    AgentTaskState,
    AgentTaskConfig,
    AgentToolSchema,
    AgentAbortReason,
    AgentChoiceOption,
    AgentToolBehavior,
    ValidatedToolCall,
    AgentChoiceRequest,
    AgentFailureReason,
    AgentToolValueType,
    AgentChoiceResponse,
    ToolExecutionResult,
    AgentApprovalRequest,
    AgentToolDangerLevel,
    AgentApprovalDecision,
    AgentApprovalResponse,
    AgentToolArgumentSchema,
    AgentToolExecutionStatus,
)


def _request(session_id: str = "session-1") -> AgentRequest:
    """Build one explicit action request for loop tests."""
    return AgentRequest(
        request="Perform the requested action.",
        session=AgentSession(session_id=session_id),
    )


def _output(
    *,
    response: Optional[str] = None,
    tool_call: Optional[ToolCall] = None,
    end: bool = False,
    paused: bool = False,
) -> AgentOutput:
    """Build one complete typed planner output."""
    return {
        "tool_call": tool_call,
        "response": response,
        "end": end,
        "paused": paused,
    }


def _call(call_id: str = "call-1") -> ToolCall:
    """Build one single-call action for a fake selector."""
    return {
        "id": call_id,
        "name": "read_status",
        "arguments": {"name": "process"},
    }


def _result(call: ToolCall, *, error: Optional[str] = None) -> ToolExecutionResult:
    """Build one typed executor result."""
    return {
        "tool_call_id": call["id"],
        "output": None if error is not None else {"running": True},
        "error": error,
        "tool_id": call["name"],
        "status": (
            AgentToolExecutionStatus.FAILED
            if error is not None
            else AgentToolExecutionStatus.SUCCEEDED
        ),
    }


def _validated_call(call: ToolCall) -> ValidatedToolCall:
    """Add the existing Phase 1 validation metadata to one call."""
    return {
        "id": call["id"],
        "name": call["name"],
        "arguments": call["arguments"],
        "tool_id": call["name"],
        "behavior": AgentToolBehavior.READ_ONLY,
        "danger": AgentToolDangerLevel.LOW,
        "approval_required": True,
    }


class TestAgentLoop:
    """Verify bounded orchestration with replaceable dependencies."""

    def test_iteration_accounting_emits_a_status_refresh_event(self) -> None:
        """Notify status subscribers after an iteration counter is incremented."""
        events: list[tuple[AgentTaskStateChangedEvent, int]] = []
        dispatcher = EventDispatcher(log_warning=lambda _message, _severity: None)
        runtime = AgentRuntime(
            event_dispatcher=dispatcher,
            planner=lambda _context: _output(response="Done.", end=True),
        )
        task = runtime.create_task(_request(), task_id="progress-task")
        dispatcher.subscribe(
            "agent_task_state_changed",
            lambda event: events.append((event, task.iterations)),
        )

        runtime.run(task.request)

        assert task.iterations == 1
        assert any(
            event.old_state == AgentTaskState.PLANNING
            and event.new_state == AgentTaskState.RESPONDING
            and iterations == 1
            for event, iterations in events
        )

    def test_one_step_completion_consumes_phase_three_task(self) -> None:
        """Reuse a routed idle task and complete it without creating another task."""
        request = _request()
        runtime = AgentRuntime(
            planner=lambda _context: _output(response="Done.", end=True),
        )
        task = runtime.create_task(request, task_id="task-1")

        result = runtime.run(request)

        assert runtime.get_task("task-1") is task
        assert task.state == AgentTaskState.COMPLETED
        assert task.iterations == 1
        assert result["response"] == "Done."

    def test_multi_step_result_returns_to_planner(self) -> None:
        """Pass a typed tool result into the next planner context."""
        plans = [
            _output(response="Checking.", tool_call=_call()),
            _output(response="It is running.", end=True),
        ]
        planner_contexts = []
        handled_results: list[ToolResult] = []
        call = _call()

        def planner(context):
            planner_contexts.append(context)
            return plans.pop(0)

        def selector(_context, output):
            return output["tool_call"]

        def execute(_context, selected):
            assert selected == call
            return _result(call)

        def handle(context, res):
            handled_results.append(res)
            assert context.last_tool_result is res
            return _output(response="Result received.")

        runtime = AgentRuntime(
            planner=planner,
            tool_selector=selector,
            tool_executor=execute,
            tool_result_handler=handle,
        )

        task = runtime.create_task(_request(), task_id="task-1")
        result = runtime.run(task.request)

        assert task.state == AgentTaskState.COMPLETED
        assert task.iterations == 2
        assert len(handled_results) == 1
        assert planner_contexts[0].last_tool_result is None
        assert planner_contexts[1].last_tool_result == handled_results[0]
        assert result["response"] == "It is running."

    def test_iteration_limit_aborts_before_an_additional_decision(self) -> None:
        """Stop before planning a cycle beyond the configured iteration limit."""
        next_call = 0

        def planner(_context):
            nonlocal next_call
            next_call += 1
            return _output(tool_call=_call(f"call-{next_call}"))

        runtime = AgentRuntime(
            planner=planner,
            tool_selector=lambda _context, output: output["tool_call"],
            tool_executor=lambda _context, call: _result(call),
            tool_result_handler=lambda _context, _result: _output(
                response="Continuing."
            ),
        )
        task = runtime.create_task(
            _request(),
            AgentTaskConfig(max_loops=2, stuck_task_threshold=20),
            task_id="task-1",
        )

        runtime.run(task.request)

        assert task.state == AgentTaskState.ABORTED
        assert task.abort_reason == AgentAbortReason.MAX_LOOPS
        assert task.iterations == 2
        # noinspection PyNonOverlappingComparison
        assert next_call == 2

    def test_generated_token_limit_is_independent_of_iterations(self) -> None:
        """Abort on generated-token accounting without consuming an iteration."""
        runtime = AgentRuntime(
            planner=lambda _context: _output(response="too many words", end=True),
            token_counter=lambda _text: 4,
        )
        task = runtime.create_task(
            _request(),
            AgentTaskConfig(max_tokens=3),
            task_id="task-1",
        )

        result = runtime.run(task.request)

        assert task.state == AgentTaskState.ABORTED
        assert task.abort_reason == AgentAbortReason.MAX_TOKENS
        assert task.iterations == 0
        assert result["end"] is True

    def test_compaction_callback_runs_at_threshold(self) -> None:
        """Signal compaction through the injected dependency before planning."""
        compacted = []

        def compact(context):
            compacted.append(context)
            assert context.task is not None
            context.task.update_context_tokens(0)
            return context

        runtime = AgentRuntime(
            compactor=compact,
            planner=lambda _context: _output(response="Done.", end=True),
        )
        task = runtime.create_task(
            _request(),
            AgentTaskConfig(context_size=4, compact_at=100),
            task_id="task-1",
        )
        task.update_context_tokens(4)

        runtime.run(task.request)

        assert len(compacted) == 1
        assert task.state == AgentTaskState.COMPLETED
        assert task.context_tokens == 0

    def test_compaction_threshold_does_not_reject_context_below_limit(self) -> None:
        """Keep the configured context size as the hard limit."""
        runtime = AgentRuntime(
            planner=lambda _context: _output(response="Done.", end=True),
        )
        task = runtime.create_task(
            _request(),
            AgentTaskConfig(context_size=8, compact_at=75),
            task_id="task-1",
        )
        task.update_context_tokens(6)

        runtime.run(task.request)

        assert task.state == AgentTaskState.COMPLETED

    def test_context_above_hard_limit_aborts_without_compactor(self) -> None:
        """Reject actual context usage above the configured hard limit."""
        runtime = AgentRuntime(
            planner=lambda _context: _output(response="Done.", end=True),
        )
        task = runtime.create_task(
            _request(),
            AgentTaskConfig(context_size=8, compact_at=75),
            task_id="over-limit-task",
        )
        task.update_context_tokens(9)

        runtime.run(task.request)

        assert task.state == AgentTaskState.ABORTED
        assert task.abort_reason == AgentAbortReason.CONTEXT_LIMIT

    def test_persona_compaction_releases_old_history_references(self) -> None:
        """Replace task snapshots when Persona removes old conversation turns."""
        history = [
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"turn {index} " + ("detail " * 250),
            }
            for index in range(10)
        ]
        engine = SimpleNamespace(
            config={
                "persona": {
                    "memory": {
                        "max_short_term_messages": 10,
                        "context_compaction_keep_recent_messages": 2,
                        "context_summary_max_characters": 240,
                    }
                }
            },
            persona_history=[dict(message) for message in history],
            persona_session_summary="",
            vision=SimpleNamespace(
                summarize_history=lambda _messages, _previous, _maximum: (
                    "Earlier turns covered established facts and decisions."
                )
            ),
        )
        request = AgentRequest(
            request="Continue the task.",
            history=tuple(dict(message) for message in history),
            session=AgentSession(session_id="compact-session"),
        )
        runtime = AgentRuntime()
        task = runtime.create_task(
            request,
            AgentTaskConfig(context_size=100, compact_at=75),
            task_id="compact-task",
        )
        task.update_context_tokens(80)
        bridge = PersonaAgentBridge(cast(Celune, engine), {})

        compacted = bridge.compact(runtime.get_context(task.task_id))

        assert len(engine.persona_history) == 2
        assert len(task.request.history) == 2
        assert compacted.request is task.request
        assert task.context_tokens < 80
        assert engine.persona_session_summary
        assert all(
            "detail " * 250 not in str(message) for message in task.request.history
        )

    def test_persona_generation_updates_exact_agent_context_usage(self) -> None:
        """Track actual prompt and completion tokens for agent compaction."""
        response = PersonaClientResponse(
            {"response": "I will check that."},
            prompt_tokens=120,
            completion_tokens=6,
        )
        engine = SimpleNamespace(
            vision=SimpleNamespace(post=lambda **_kwargs: response),
            component_locks=None,
        )
        runtime = AgentRuntime()
        task = runtime.create_task(
            _request(),
            AgentTaskConfig(context_size=512, compact_at=75),
            task_id="usage-task",
        )
        bridge = PersonaAgentBridge(cast(Celune, engine), {})

        with mock.patch(
            "celune.agent.persona.build_persona_request",
            return_value={},
        ):
            bridge.plan(runtime.get_context(task.task_id))

        assert task.context_tokens == 126

    def test_persona_agent_rejects_punctuation_only_speech(self) -> None:
        """Do not pass a compaction artifact such as a lone quote to TTS."""
        response = PersonaClientResponse(
            {"response": '"'},
            prompt_tokens=10,
            completion_tokens=2,
        )
        engine = SimpleNamespace(
            vision=SimpleNamespace(post=mock.Mock(side_effect=[response, response])),
            component_locks=None,
        )
        runtime = AgentRuntime()
        task = runtime.create_task(_request(), task_id="punctuation-task")
        bridge = PersonaAgentBridge(cast(Celune, engine), {})

        with (
            mock.patch(
                "celune.agent.persona.build_persona_request",
                return_value={},
            ),
            pytest.raises(RuntimeError, match="empty agent response"),
        ):
            bridge.respond(runtime.get_context(task.task_id))
        assert engine.vision.post.call_count == 2
        assert task.context_tokens == 24

    def test_persona_agent_repairs_punctuation_only_speech_once(self) -> None:
        """Recover a usable response after Persona emits punctuation alone."""
        responses = [
            PersonaClientResponse({"response": '"'}),
            PersonaClientResponse({"response": "Understood."}),
        ]
        post = mock.Mock(side_effect=responses)
        engine = SimpleNamespace(
            vision=SimpleNamespace(post=post),
            component_locks=None,
        )
        runtime = AgentRuntime()
        task = runtime.create_task(_request(), task_id="recovered-speech-task")
        bridge = PersonaAgentBridge(cast(Celune, engine), {})
        payload = {
            "system": "Return one short acknowledgment.",
            "messages": [
                {"role": "system", "content": "Return one short acknowledgment."},
                {"role": "user", "content": "Check this."},
            ],
        }

        with mock.patch(
            "celune.agent.persona.build_persona_request",
            return_value=payload,
        ):
            output = bridge.respond(runtime.get_context(task.task_id))

        assert output["response"] == "Understood."
        assert post.call_count == 2
        repaired_request = cast(JSON, post.call_args.kwargs["json"])
        assert (
            "previous response contained no spoken content"
            in cast(str, repaired_request["system"]).casefold()
        )

    def test_persona_opening_retry_requests_a_grounded_character_acknowledgment(
        self,
    ) -> None:
        """Keep retries VLM-generated while correcting unsupported opening claims."""
        response = PersonaClientResponse({"response": "I hear you."})
        post = mock.Mock(return_value=response)
        engine = SimpleNamespace(
            vision=SimpleNamespace(post=post),
            component_locks=None,
        )
        runtime = AgentRuntime()
        task = runtime.create_task(_request(), task_id="opening-retry-task")
        bridge = PersonaAgentBridge(cast(Celune, engine), {})
        payload = {
            "system": "Return one short acknowledgment.",
            "messages": [
                {"role": "system", "content": "Return one short acknowledgment."},
                {"role": "user", "content": "List this directory."},
            ],
        }

        with mock.patch(
            "celune.agent.persona.build_persona_request",
            return_value=payload,
        ):
            output = bridge.opening(runtime.get_context(task.task_id), retry=True)

        assert output["response"] == "I hear you."
        retry_request = cast(JSON, post.call_args.kwargs["json"])
        system = cast(str, retry_request["system"])
        assert (
            "previous opening included a progress, status, or factual claim" in system
        )
        assert "active character's voice" in system

    def test_approval_pause_does_not_consume_iteration_or_lose_call(self) -> None:
        """Resume an approved pending call without repeating the planner cycle."""
        planner_calls = 0
        call = _call()

        def planner(context):
            nonlocal planner_calls
            planner_calls += 1
            if planner_calls == 1:
                assert context.task is not None
                runtime.request_approval(
                    context.task.task_id,
                    AgentApprovalRequest(
                        "approval-1",
                        context.task.task_id,
                        _validated_call(call),
                        "Allow the status check?",
                    ),
                )
                return _output(paused=True)
            return _output(response="Approved and complete.", end=True)

        runtime = AgentRuntime(
            planner=planner,
            tool_executor=lambda _context, selected: _result(selected),
            tool_result_handler=lambda _context, _result: _output(
                response="Complete.", end=True
            ),
        )
        task = runtime.create_task(_request(), task_id="task-1")

        paused = runtime.run(task.request)
        assert paused["paused"] is True
        assert task.state == AgentTaskState.AWAITING_APPROVAL
        assert task.iterations == 0
        runtime.respond_to_approval(
            task.task_id,
            AgentApprovalResponse("approval-1", AgentApprovalDecision.APPROVED),
        )
        runtime.run(task.request)

        assert task.state == AgentTaskState.COMPLETED
        # noinspection PyNonOverlappingComparison
        assert task.iterations == 1
        # noinspection PyNonOverlappingComparison
        assert planner_calls == 1

    def test_selector_approval_pause_preserves_selected_call(self) -> None:
        """Preserve a selected call when approval is requested by the selector."""
        call = _call()
        executions = 0

        def selector(context, output):
            assert context.task is not None
            runtime.request_approval(
                context.task.task_id,
                AgentApprovalRequest(
                    "approval-1",
                    context.task.task_id,
                    _validated_call(call),
                    "Allow the status check?",
                ),
            )
            return output["tool_call"]

        def execute(_context, selected):
            nonlocal executions
            executions += 1
            return _result(selected)

        runtime = AgentRuntime(
            planner=lambda _context: _output(tool_call=call),
            tool_selector=selector,
            tool_executor=execute,
            tool_result_handler=lambda _context, _result: _output(
                response="Complete.", end=True
            ),
        )
        task = runtime.create_task(_request(), task_id="task-1")

        paused = runtime.run(task.request)

        assert paused["paused"]
        assert task.state == AgentTaskState.AWAITING_APPROVAL
        assert task.iterations == 0
        runtime.respond_to_approval(
            task.task_id,
            AgentApprovalResponse("approval-1", AgentApprovalDecision.APPROVED),
        )
        runtime.run(task.request)

        assert task.state == AgentTaskState.COMPLETED
        # noinspection PyNonOverlappingComparison
        assert executions == 1

    def test_choice_pause_does_not_consume_iteration(self) -> None:
        """Resume a choice pause with the same task context and accounting."""
        planner_calls = 0

        def planner(context):
            nonlocal planner_calls
            planner_calls += 1
            if planner_calls == 1:
                assert context.task is not None
                runtime.request_choice(
                    context.task.task_id,
                    AgentChoiceRequest(
                        "choice-1",
                        context.task.task_id,
                        "Choose the output style.",
                        (AgentChoiceOption("brief", "Brief"),),
                    ),
                )
                return _output(paused=True)
            return _output(response="Brief result.", end=True)

        runtime = AgentRuntime(planner=planner)
        task = runtime.create_task(_request(), task_id="task-1")

        runtime.run(task.request)
        assert task.state == AgentTaskState.AWAITING_CHOICE
        assert task.iterations == 0
        runtime.respond_to_choice(
            task.task_id,
            AgentChoiceResponse("choice-1", choice_id="brief"),
        )
        runtime.run(task.request)

        assert task.state == AgentTaskState.COMPLETED
        # noinspection PyNonOverlappingComparison
        assert task.iterations == 1
        # noinspection PyNonOverlappingComparison
        assert planner_calls == 2

    def test_multiple_tool_candidates_require_choice_and_normal_approval(self) -> None:
        """Run only the chosen candidate after its normal approval gate."""
        planner_calls = 0
        executions: list[ToolCall] = []
        calls: list[ToolCall] = [
            {"id": "status", "name": "read_status", "arguments": {}},
            {
                "id": "write",
                "name": "write_file",
                "arguments": {
                    "file_path": "reports/weekly.txt",
                    "overwrite": False,
                },
            },
        ]
        outputs: list[AgentOutput] = []

        def planner(_context):
            nonlocal planner_calls
            planner_calls += 1
            return _output(response="Check the requested information.")

        def execute(_context, call):
            executions.append(call)
            return _result(call)

        def capture(output: AgentOutput) -> None:
            outputs.append(output)

        runtime = AgentRuntime(
            tools=(
                cast(
                    AgentTool,
                    SimpleNamespace(name="read_status", description="Read status."),
                ),
                cast(
                    AgentTool,
                    SimpleNamespace(name="write_file", description="Write a file."),
                ),
            ),
            planner=planner,
            tool_selector=lambda _context, _output: calls,
            tool_executor=execute,
            tool_schemas={
                "read_status": AgentToolSchema(
                    tool_id="read_status",
                    display_name="Read status",
                    description="Read status.",
                ),
                "write_file": AgentToolSchema(
                    tool_id="write_file",
                    display_name="Write file",
                    description="Write a file.",
                    arguments=(
                        AgentToolArgumentSchema(
                            "file_path",
                            AgentToolValueType.STRING,
                        ),
                        AgentToolArgumentSchema(
                            "overwrite",
                            AgentToolValueType.BOOLEAN,
                        ),
                    ),
                    behavior=AgentToolBehavior.MUTATING,
                ),
            },
            tool_result_handler=lambda _context, _result: _output(
                response="Done.", end=True
            ),
        )
        task = runtime.create_task(_request(), task_id="tool-choice-task")

        paused = runtime.run(task.request, callback=capture)

        assert paused["paused"]
        assert task.state == AgentTaskState.AWAITING_CHOICE
        assert task.iterations == 0
        assert not executions
        choice = runtime.get_pending_choice(task.task_id)
        assert choice is not None
        assert len(choice.options) == 2
        choice_prompt = outputs[-1]["response"]
        assert isinstance(choice_prompt, str)
        assert "Which tool should I run?" in choice_prompt
        assert "Read status" in choice.options[0].label
        assert "Write file" in choice.options[1].label
        assert "Read status with no arguments" in choice_prompt
        assert "file path is reports/weekly.txt" in choice_prompt
        assert "overwrite is no" in choice_prompt
        assert "{}" not in choice_prompt

        runtime.respond_to_choice(
            task.task_id,
            AgentChoiceResponse(choice.request_id, choice_id="tool-2"),
        )

        assert task.state == AgentTaskState.AWAITING_APPROVAL
        approval = runtime.get_pending_approval(task.task_id)
        assert approval is not None
        assert approval.tool_call["name"] == "write_file"
        assert not executions
        runtime.respond_to_approval(
            task.task_id,
            AgentApprovalResponse(
                approval.request_id,
                AgentApprovalDecision.APPROVED,
            ),
        )
        runtime.run(task.request, callback=capture)

        assert task.state == AgentTaskState.COMPLETED
        assert len(executions) == 1
        assert executions[0]["id"] == calls[1]["id"]
        assert executions[0]["name"] == calls[1]["name"]
        # noinspection PyNonOverlappingComparison
        assert planner_calls == 1

    def test_dependency_cancellation_leaves_terminal_task(self) -> None:
        """Handle cancellation during planning, selection, and execution."""

        def make_runtime(agent_phase: str) -> AgentRuntime:
            """Build one runtime whose selected dependency cancels the task."""
            agent_runtime: AgentRuntime

            def planner(context):
                if agent_phase == "planning":
                    assert context.task is not None
                    agent_runtime.cancel_task(context.task.task_id)
                return _output(tool_call=_call())

            def selector(context, output):
                if agent_phase == "selection":
                    assert context.task is not None
                    agent_runtime.cancel_task(context.task.task_id)
                return output["tool_call"]

            def execute(context, call):
                if agent_phase == "execution":
                    assert context.task is not None
                    agent_runtime.cancel_task(context.task.task_id)
                return _result(call)

            agent_runtime = AgentRuntime(
                planner=planner,
                tool_selector=selector,
                tool_executor=execute,
                tool_result_handler=lambda _context, _result: _output(
                    response="done", end=True
                ),
            )
            return agent_runtime

        for phase in ("planning", "selection", "execution"):
            with nullcontext():
                runtime = make_runtime(phase)
                task = runtime.create_task(
                    _request(session_id=f"session-{phase}"),
                    task_id=f"task-{phase}",
                )

                runtime.run(task.request)

                assert task.state == AgentTaskState.CANCELLED
                assert runtime.get_session(task.session_id).cancelled

    def test_planner_and_tool_failures_are_typed(self) -> None:
        """Convert planner and executor exceptions into terminal failure reasons."""
        planner_runtime = AgentRuntime(
            planner=lambda _context: (_ for _ in ()).throw(RuntimeError("planner")),
        )
        planner_task = planner_runtime.create_task(_request(), task_id="planner")
        planner_runtime.run(planner_task.request)
        assert planner_task.state == AgentTaskState.FAILED
        assert planner_task.failure_reason == AgentFailureReason.MODEL_ERROR

        tool_runtime = AgentRuntime(
            planner=lambda _context: _output(tool_call=_call()),
            tool_selector=lambda _context, output: output["tool_call"],
            tool_executor=lambda _context, _call: (_ for _ in ()).throw(
                RuntimeError("tool")
            ),
        )
        tool_task = tool_runtime.create_task(_request("tool-session"), task_id="tool")
        tool_runtime.run(tool_task.request)
        assert tool_task.state == AgentTaskState.FAILED
        assert tool_task.failure_reason == AgentFailureReason.TOOL_ERROR

    def test_empty_tool_catalog_is_reported_as_a_typed_failure(self) -> None:
        """Distinguish an empty tool catalog from a model or execution failure."""
        runtime = AgentRuntime(
            planner=lambda _context: _output(response="Perform the action."),
        )
        task = runtime.create_task(_request("empty-tools"), task_id="empty-tools")

        result = runtime.run(task.request)

        assert task.state == AgentTaskState.FAILED
        assert task.failure_reason == AgentFailureReason.NO_TOOLS_FOUND
        terminal = result.get("terminal")
        assert terminal is not None
        assert terminal.failure_reason == AgentFailureReason.NO_TOOLS_FOUND

    def test_successful_terminal_tool_completes_without_result_handler(self) -> None:
        """Treat a successful terminal tool result as the task result itself."""
        call = _call()
        handled: list[ToolResult] = []
        outputs: list[AgentOutput] = []

        def record_result(_context, res: ToolResult) -> AgentOutput:
            """Record a result if the terminal result guard regresses."""
            handled.append(res)
            return _output(response="unexpected")

        def record_output(output: AgentOutput) -> None:
            """Record the externally visible runtime outputs."""
            outputs.append(output)

        def execute_terminal(_context, selected: ToolCall) -> ToolExecutionResult:
            """Return one successfully executed terminal tool result."""
            return {
                "tool_call_id": selected["id"],
                "output": {"spoken": True},
                "error": None,
                "tool_id": selected["name"],
                "status": AgentToolExecutionStatus.SUCCEEDED,
                "end_task": True,
            }

        runtime = AgentRuntime(
            planner=lambda _context: _output(
                response="I will check that.",
                tool_call=call,
            ),
            tool_selector=lambda _context, output: output["tool_call"],
            tool_executor=execute_terminal,
            tool_result_handler=record_result,
        )
        task = runtime.create_task(_request(), task_id="terminal-tool")

        result = runtime.run(task.request, record_output)

        assert task.state == AgentTaskState.COMPLETED
        assert task.iterations == 1
        assert result["response"] is None
        assert not handled
        assert task.completion_metadata is not None
        tool_result = task.completion_metadata["tool_result"]
        assert isinstance(tool_result, dict)
        assert tool_result["status"] == "succeeded"
        assert tool_result["end_task"] is True
        assert [output["response"] for output in outputs] == ["I will check that."]

    def test_failed_typed_tool_result_fails_without_claiming_success(self) -> None:
        """Convert a typed executor failure into the runtime failure path."""
        call = _call()
        handled: list[ToolResult] = []

        def record_result(_context, result: ToolResult) -> AgentOutput:
            """Record a result if failed tools incorrectly reach the responder."""
            handled.append(result)
            return _output(response="unexpected")

        def execute_failed(_context, selected: ToolCall) -> ToolExecutionResult:
            """Return one structured executor failure."""
            return {
                "tool_call_id": selected["id"],
                "output": None,
                "error": "speech could not be queued",
                "tool_id": selected["name"],
                "status": AgentToolExecutionStatus.FAILED,
            }

        runtime = AgentRuntime(
            planner=lambda _context: _output(tool_call=call),
            tool_selector=lambda _context, output: output["tool_call"],
            tool_executor=execute_failed,
            tool_result_handler=record_result,
        )
        task = runtime.create_task(_request("failed-tool"), task_id="failed-tool")

        runtime.run(task.request)

        assert task.state == AgentTaskState.FAILED
        assert task.failure_reason == AgentFailureReason.TOOL_ERROR
        assert task.failure_detail == "speech could not be queued"
        assert not handled

    def test_malformed_outputs_and_repeated_actions_abort_safely(self) -> None:
        """Reject malformed dependencies and terminate repeated identical actions."""
        malformed = AgentRuntime(
            planner=lambda _context: cast(AgentOutput, {"end": True}),
        )
        malformed_task = malformed.create_task(_request(), task_id="malformed")
        malformed.run(malformed_task.request)
        assert malformed_task.state == AgentTaskState.FAILED

        invalid_selector = AgentRuntime(
            planner=lambda _context: _output(tool_call=_call()),
            tool_selector=lambda _context, _output: cast(
                ToolCall,
                {"id": "bad", "name": "bad", "arguments": []},
            ),
        )
        invalid_task = invalid_selector.create_task(
            _request("invalid-session"), task_id="invalid"
        )
        invalid_selector.run(invalid_task.request)
        assert invalid_task.state == AgentTaskState.FAILED
        assert invalid_task.failure_reason == AgentFailureReason.INVALID_TOOL_CALL

        callbacks: list[AgentOutput] = []
        stuck = AgentRuntime(
            planner=lambda _context: _output(tool_call=_call()),
            tool_selector=lambda _context, output: output["tool_call"],
            tool_executor=lambda _context, call: _result(call),
            tool_result_handler=lambda _context, _result: _output(response="again"),
        )
        stuck_task = stuck.create_task(
            _request("stuck-session"),
            AgentTaskConfig(stuck_task_threshold=2, max_loops=10),
            task_id="stuck",
        )

        def record_output(output: AgentOutput) -> None:
            """Record callback output with the public callback contract."""
            callbacks.append(output)

        final = stuck.run(stuck_task.request, record_output)
        assert stuck_task.state == AgentTaskState.ABORTED
        assert stuck_task.abort_reason == AgentAbortReason.STUCK_TASK
        assert final["response"] is None
        terminal = final.get("terminal")
        assert terminal is not None
        assert terminal.abort_reason == AgentAbortReason.STUCK_TASK
        assert callbacks[-1].get("terminal") == terminal
        assert (
            sum(1 for callback in callbacks if callback.get("terminal") is not None)
            == 1
        )

    def test_event_order_and_terminal_event_are_deterministic(self) -> None:
        """Publish lifecycle state changes before the single terminal event."""
        names: list[str] = []
        dispatcher = EventDispatcher(log_warning=lambda _message, _severity: None)
        dispatcher.subscribe(
            "agent_task_state_changed",
            lambda _event: names.append("state"),
        )
        dispatcher.subscribe(
            "agent_task_finished",
            lambda _event: names.append("finished"),
        )
        runtime = AgentRuntime(
            event_dispatcher=dispatcher,
            planner=lambda _context: _output(response="Done.", end=True),
        )
        task = runtime.create_task(_request("events"), task_id="events")

        runtime.run(task.request)
        runtime.run(task.request)

        assert names == ["state"] * 6 + ["finished"]
