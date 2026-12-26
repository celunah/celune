# SPDX-License-Identifier: Apache-2.0
"""Tests for pipeline helpers that do not perform real synthesis."""

import json as _json
import tempfile
import threading
from types import SimpleNamespace
from typing import Optional, cast
from pathlib import Path
from unittest import mock
from collections.abc import Iterator

import numpy as np
import pytest

from celune.audio.resampling import resample_audio
from celune.celune import Celune
from celune.core import conversation as core_conversation
from celune.cevoice import (
    CEVoice,
    CEVoiceLoader,
    persona_files_from_bundle,
)
from celune.persona import conversation as persona_conversation
from celune.pipeline import captions, playback, buffering, generation
from celune.i18n import string
from celune.utils import discard
from celune.constants import PipelineStates
from celune.dataclasses import pipeline as pipeline_types
from celune.persona.impl import compact_persona_history
from celune.typing.agent import (
    ToolCall,
    AgentTask,
    ToolResult,
    AgentContext,
    AgentRequest,
    AgentTaskState,
    AgentToolSchema,
    AgentToolBehavior,
    AgentToolValueType,
    AgentToolDangerLevel,
    AgentToolArgumentSchema,
)
from celune.typing.common import JSON, JSONSerializable
from celune.typing.backends import BackendGeneration
from celune.typing.locks import ComponentLockName
from celune.persona.prompts import PersonaPromptBuilder, render_markdown_subsection
from celune.dataclasses.cevoice import (
    CEVoicePersona,
    PersonaIdentity,
    PersonaStyleValues,
)
from celune.dataclasses.pipeline import CaptionAlignmentSection
from celune.persona.capabilities import PersonaCapabilities

from .helpers import (
    LanguageAwareBackend,
    StubEmbeddingMemoryStore,
    run_generation_worker,
    wait_for_persona_worker,
    prepare_persona_conversation_engine,
)
from ..support import make_pipeline_engine
from ..platform import LINUX_ONLY, WINDOWS_ONLY


@pytest.mark.anyio
class TestPipelineAsync:
    """Exercise persona-aware pipeline behavior."""

    def test_persona_context_omits_voice_prompt_when_unsupported(self) -> None:
        """Verify unsupported voice prompts do not leak into Persona context."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.voice_prompt = "gentle and airy"
        engine.voice_prompt_supported = lambda: False
        engine.persona_history = []
        engine.persona_attachments = []

        context = persona_conversation.build_persona_context(
            cast(Celune, engine), "Hello"
        )

        assert "Voice prompt:" not in context.persona_card.voice

    def test_persona_response_extraction_removes_reasoning_blocks(self) -> None:
        """Keep hidden model reasoning out of extracted Persona responses."""
        payload = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>Let me reason through this privately.</think> "
                            "The answer is ready."
                        )
                    }
                }
            ]
        }

        assert (
            persona_conversation.extract_persona_text(cast(JSONSerializable, payload))
            == "The answer is ready."
        )

    def test_agent_response_delivery_cleans_reasoning_before_history_and_speech(
        self,
    ) -> None:
        """Keep agent reasoning out of assistant history and queued speech."""
        engine = make_pipeline_engine()
        engine.persona_history = []
        response = "<think>Private reasoning.</think> The spoken answer."

        with (
            mock.patch("celune.core.conversation.store_persona_memories"),
            mock.patch(
                "celune.core.conversation.queue_speech", return_value=True
            ) as queue_speech,
            mock.patch("celune.core.conversation.compact_persona_history"),
            mock.patch("celune.core.conversation.classify_persona_memories"),
        ):
            queued = core_conversation.deliver_persona_response(
                cast(Celune, engine), "A request.", response
            )

        assert queued
        assert engine.persona_history == [
            {"role": "user", "content": "A request."},
            {"role": "assistant", "content": "The spoken answer."},
        ]
        queue_speech.assert_called_once_with(
            engine,
            "The spoken answer.",
            save=False,
            display_text="The spoken answer.",
            maintain_status=False,
        )

    def test_persona_card_uses_baseline_persona_for_non_default_voice_pack(
        self,
    ) -> None:
        """Verify custom CEVOICE/CECHAR packs do not inherit Celune-specific defaults.

        Raises:
            AssertionError: Persona card fallback behavior changes unexpectedly.
        """
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "bold"
        engine.voice_prompt = None
        engine.voice_bundle_is_default = False

        character_card = persona_conversation.build_persona_character_card(
            cast(Celune, engine)
        )

        assert "Name: Fixture" in character_card
        assert "Gender: unknown" in character_card
        assert (
            "When no persona is supplied, use a neutral, natural conversational style."
            in character_card
        )
        assert (
            "The user is speaking with an assistant through a local, real-time voice "
            "system titled" in character_card
        )
        assert "- Warmth: mid" in character_card
        assert "- Directness: mid" in character_card
        assert "- Formality: mid" in character_card
        assert "Gender: female" not in character_card
        assert "The speaker uses a more confident" not in character_card

    def test_persona_prompt_builder_renders_structured_context_blocks(self) -> None:
        """Verify Persona prompts include the requested structured RAG sections."""
        engine = make_pipeline_engine()
        engine.config = {
            "persona_character_profile": "A careful archivist with a dry wit.",
            "persona_state": "Thoughtful and slightly tired.",
            "persona_long_term_memory": [
                "The user prefers concise answers.",
                "The character once helped recover a lost journal.",
            ],
        }
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.voice_prompt = "steady cadence"
        engine.persona_history = [
            {"role": "user", "content": "Do you remember our last visit?"},
            {"role": "assistant", "content": "Yes, we catalogued the letters."},
        ]
        engine.persona_attachments = [
            {
                "type": "image",
                "path": "file:///C:/Users/user/Pictures/archive.png",
                "name": "archive.png",
            }
        ]

        context = persona_conversation.build_persona_context(
            cast(Celune, engine), "What do you notice?"
        )
        prompt = PersonaPromptBuilder.build(context)

        assert "<profile>" in prompt
        assert "## Identity" in prompt
        assert "<memory>" in prompt
        assert "- The user prefers concise answers." in prompt
        assert "- The character once helped recover a lost journal." in prompt
        assert "<mood>" in prompt
        assert "Thoughtful and slightly tired." in prompt
        assert "<history>" not in prompt
        assert "assistant: Yes, we catalogued the letters." not in prompt
        assert "user: What do you notice?" not in prompt
        assert "A careful archivist with a dry wit." in prompt
        assert "Respond to what the user just said." in prompt
        assert (
            "Use earlier turns and the conversation summary only when they help "
            "interpret or answer the current user message." in prompt
        )
        assert "without recapping the old topic or announcing the shift." in prompt
        assert (
            "Stop when the reply is complete. Ask a follow-up only when it serves "
            "the current exchange." in prompt
        )
        assert "Push the conversation forward naturally." not in prompt
        assert (
            "Never output emojis. Use plain text suitable for speech synthesis."
            in prompt
        )
        assert (
            "Treat facts in <memory> as true background context when they are relevant."
            in prompt
        )
        assert (
            "Keep facts from <memory> silent unless the current user message clearly asks for them"
            in prompt
        )
        assert "## Runtime Guidance" in prompt
        assert "Do not greet the user or restart the conversation." in prompt
        assert "## Reference Resolution" in prompt
        assert "The active character is Fixture." in prompt
        assert (
            "When the user refers to the active character by name, nickname, or matching third-person pronouns"
            in prompt
        )
        assert "he, him, his, she, her, hers, they, them, their" in prompt
        assert "What do you notice?" not in prompt
        assert "<request>" not in prompt

    def test_markdown_persona_headers_use_consistent_spacing(self) -> None:
        """Verify generated and embedded Persona Markdown headers have one blank line after them."""
        rendered = render_markdown_subsection(
            "Fixture",
            "Intro\n## Nested\n\n- first\n## Another\n- second",
        )

        assert (
            rendered
            == "## Fixture\n\nIntro\n## Nested\n\n- first\n## Another\n\n- second"
        )

    def test_cevoice_persona_metadata_populates_persona_card(self) -> None:
        """Verify CEVOICE persona metadata becomes the active Persona card."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Mirelle"
        engine.current_voice = "balanced"
        engine.current_character_persona = CEVoicePersona(
            identity=PersonaIdentity(
                name="Mirelle",
                age="27",
                gender="female",
                profile="A precise investigator who notices tiny shifts in tone.",
            ),
            speaking_style="Elegant, steady, and mildly teasing.",
            boundaries=(
                "Do not use sterile assistant framing.",
                "Do not sound detached.",
            ),
            prompt_rules=("Favor exact wording when recalling details.",),
            example_dialogue=(
                "User: status?",
                "Mirelle: It's holding, mostly.",
            ),
            style=PersonaStyleValues(
                warmth="mid",
                directness="high",
                humor="low",
                detail="high",
                formality="high",
                enthusiasm="low",
            ),
        )

        context = persona_conversation.build_persona_context(
            cast(Celune, engine), "What changed?"
        )
        card = context.persona_card.render()

        assert context.character_profile.name == "Mirelle"
        assert context.character_profile.age == "27"
        assert context.character_profile.gender == "female"
        assert (
            "A precise investigator who notices tiny shifts in tone."
            in context.character_profile.render()
        )
        assert context.persona_source_material.identity == (
            "Name: Mirelle\nAge: 27\nGender: female\n\n"
            "A precise investigator who notices tiny shifts in tone."
        )
        assert context.persona_source_material.speech_style == (
            "Elegant, steady, and mildly teasing.\n\n"
            "- Warmth: mid\n- Directness: high\n- Humor: low\n"
            "- Detail: high\n- Formality: high\n- Enthusiasm: low"
        )
        assert "Style Notes:" in card
        assert "Elegant, steady, and mildly teasing." in card
        assert "Boundaries:" in card
        assert "Prompt Rules:" in card
        assert "Example Dialogue:" in card
        assert "- Formality: high" in card
        assert "- Enthusiasm: low" in card

    def test_voice_persona_style_extends_shared_persona(self) -> None:
        """Verify a selected voice can refine the shared Persona response style."""
        engine = make_pipeline_engine()
        engine.backend.uses_voice_bundles = True
        engine.current_voice = "bold"
        engine.current_character = "Celune"
        engine.current_character_persona = CEVoicePersona(
            identity=PersonaIdentity(name="Celune", profile="A careful archivist."),
            speaking_style="Measured and observant.",
            style=PersonaStyleValues(
                warmth="high",
                directness="mid",
                enthusiasm="low",
            ),
        )
        engine.persona_history = []
        engine.persona_attachments = []
        engine.retrieved_long_term_memory = []
        engine.config = {"persona_state": "Neutral."}
        voice_persona = CEVoicePersona(
            speaking_style="More playful and energetic.",
            prompt_rules=("Use a brighter conversational rhythm.",),
            style=PersonaStyleValues(directness="high", enthusiasm="high"),
        )
        fake_loader = SimpleNamespace(bundle=SimpleNamespace())

        with (
            mock.patch("celune.persona.impl.default_loader", return_value=fake_loader),
            mock.patch("celune.persona.conversation.default_loader", return_value=None),
            mock.patch(
                "celune.persona.impl.persona_metadata_from_voice",
                return_value=voice_persona,
            ),
        ):
            context = persona_conversation.build_persona_context(
                cast(Celune, engine),
                "Hello.",
            )

        assert context.persona_card.directness == "high"
        assert context.persona_card.enthusiasm == "high"
        assert "Measured and observant." in context.persona_card.speaking_style
        assert "More playful and energetic." in context.persona_card.speaking_style
        assert (
            "Use a brighter conversational rhythm." in context.persona_card.prompt_rules
        )

    def test_different_cevoice_personas_produce_distinct_prompts(self) -> None:
        """Verify different CEVOICE persona packs shape different Persona prompts."""
        first = make_pipeline_engine()
        first.config = {}
        first.current_character = "Mirelle"
        first.current_voice = "balanced"
        first.current_character_persona = CEVoicePersona(
            identity=PersonaIdentity(profile="A precise investigator."),
            speaking_style="Elegant and steady.",
            style=PersonaStyleValues(detail="high", formality="high"),
        )

        second = make_pipeline_engine()
        second.config = {}
        second.current_character = "Rho"
        second.current_voice = "balanced"
        second.current_character_persona = CEVoicePersona(
            identity=PersonaIdentity(profile="A mischievous mechanic."),
            speaking_style="Fast, playful, and sharp.",
            style=PersonaStyleValues(humor="high", enthusiasm="high"),
        )

        first_prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(cast(Celune, first), "Status?")
        )
        second_prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(cast(Celune, second), "Status?")
        )

        assert first_prompt != second_prompt
        assert "A precise investigator." in first_prompt
        assert "A mischievous mechanic." in second_prompt

    def test_persona_prompt_prefers_manifest_markdown_files_when_available(
        self,
    ) -> None:
        """Verify CECHAR v3 persona Markdown overrides legacy-derived prompt text."""
        engine = make_pipeline_engine()
        engine.config = {"persona_persona": "Legacy personality text."}
        engine.current_character = "Mirelle"
        engine.current_voice = "balanced"
        engine.current_character_persona = CEVoicePersona(
            identity=PersonaIdentity(
                name="Mirelle",
                profile="Legacy identity text.",
            ),
            speaking_style="Legacy speech style.",
        )
        fake_loader = SimpleNamespace(
            bundle=SimpleNamespace(
                metadata={
                    "name": "Mirelle",
                    "assets": {
                        "identity.md": {
                            "offset": 0,
                            "length": 18,
                            "sha256": "0" * 64,
                        },
                        "personality.md": {
                            "offset": 18,
                            "length": 21,
                            "sha256": "1" * 64,
                        },
                        "speech_style.md": {
                            "offset": 39,
                            "length": 20,
                            "sha256": "2" * 64,
                        },
                    },
                },
                assets={
                    "identity.md": {},
                    "personality.md": {},
                    "speech_style.md": {},
                },
                read_bundle_asset=lambda name: {
                    "identity.md": b"Manifest identity.",
                    "personality.md": b"Manifest personality.",
                    "speech_style.md": b"Manifest speech style.",
                }[name],
            ),
        )

        with mock.patch(
            "celune.persona.conversation.default_loader", return_value=fake_loader
        ):
            prompt = PersonaPromptBuilder.build(
                persona_conversation.build_persona_context(
                    cast(Celune, engine), "Status?"
                )
            )

        assert "Manifest identity." in prompt
        assert "Manifest personality." in prompt
        assert "Manifest speech style." in prompt
        assert "<user_instructions>" in prompt
        assert "Legacy personality text." in prompt
        assert "Legacy identity text." not in prompt
        assert "Ignored text." not in prompt

    def test_persona_debug_overrides_replace_manifest_markdown_files(self) -> None:
        """Verify opt-in app-data Markdown replaces matching CECHAR source files."""
        engine = make_pipeline_engine()
        engine.config = {"persona": {"debug_overrides": True}}
        engine.current_character = "Mirelle"
        engine.current_character_persona = CEVoicePersona(
            identity=PersonaIdentity(name="Mirelle")
        )
        fake_loader = SimpleNamespace(
            bundle=SimpleNamespace(
                metadata={
                    "persona": {"identity": {"name": "Mirelle"}},
                },
            ),
        )

        with (
            mock.patch(
                "celune.persona.conversation.default_loader", return_value=fake_loader
            ),
            mock.patch(
                "celune.persona.conversation.persona_files_from_bundle",
                return_value={"personality.md": "Pack personality."},
            ),
            mock.patch(
                "celune.persona.conversation.persona_override_files",
                return_value={"personality.md": "Debug personality."},
            ),
        ):
            files = persona_conversation.persona_manifest_files(cast(Celune, engine))

        assert files == {"personality.md": "Debug personality."}

    def test_persona_prompt_does_not_hardcode_celune_identity(self) -> None:
        """Verify Persona prompts stay character-agnostic without pack metadata."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"

        prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(cast(Celune, engine), "Hello.")
        )

        assert "Name: Fixture" in prompt
        assert "Name: Celune" not in prompt

    def test_default_celune_prompt_uses_canonical_age_and_gender(self) -> None:
        """Verify default Celune prompts expose the intended identity fields."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = True

        prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(cast(Celune, engine), "Hello.")
        )

        assert "Name: Celune" in prompt
        assert f"Gender: {string('persona.default_gender')}" in prompt

    def test_default_cechar_pack_adds_celune_prompt_foundation(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify the bundled CECHAR pack assembles only its current prompt."""
        bundle = CEVoice.open(Path("voices/poc2.cevoice"))
        loader = CEVoiceLoader(bundle)
        request.addfinalizer(loader.close)

        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = True

        with mock.patch(
            "celune.persona.conversation.default_loader", return_value=loader
        ):
            prompt = PersonaPromptBuilder.build(
                persona_conversation.build_persona_context(
                    cast(Celune, engine), "Hello."
                )
            )

        for source_text in persona_files_from_bundle(bundle).values():
            assert source_text in prompt

        assert "Aliases: Cel" in prompt
        assert "Role: Lunar guardian" in prompt
        assert "Ground every claim in available evidence." in prompt
        assert "adopt the corrected meaning immediately" in prompt
        assert "Remain consistently yourself." in prompt
        assert "apply the correction immediately" not in prompt
        assert "Celune is a quiet nocturnal presence" not in prompt
        assert "These examples demonstrate tone and conversational style" not in prompt
        assert "Keep the familiar nocturnal tone grounded and concise." not in prompt
        assert "## Response Behavior" not in prompt
        assert "User: i think i fixed it" not in prompt

        voice_manifest = bundle.metadata["voices"]
        assert isinstance(voice_manifest, dict)
        for voice_name, voice_metadata in voice_manifest.items():
            assert isinstance(voice_metadata, dict)
            if voice_name == "sing":
                assert (voice_metadata.get("persona")) is None
                assert (voice_metadata.get("cfg_scale")) is None
                continue
            assert "persona" not in voice_metadata

    def test_non_default_character_pack_does_not_inherit_celune_foundation(
        self,
    ) -> None:
        """Verify another character pack does not receive Celune-only instructions."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Mirelle"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = False

        prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(cast(Celune, engine), "Hello.")
        )

        assert "You are Celune, commonly called Cel." not in prompt

    def test_agent_prompt_context_excludes_persona_memory_and_history(self) -> None:
        """Verify agent prompts use task data without Persona memory context."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = False
        engine.persona_history = [
            {"role": "user", "content": "Old conversation detail."},
            {"role": "assistant", "content": "Stale assistant claim."},
        ]
        engine.persona_session_summary = "Stale conversation summary."
        engine.retrieved_long_term_memory = ["Stale long-term memory."]

        request = AgentRequest("Check whether the process is running.")
        task = AgentTask(task_id="task-1", session_id="default", request=request)
        agent_context = AgentContext(
            request=request,
            mode="agent",
            persona_capabilities=PersonaCapabilities(),
            task=task,
            last_tool_result={
                "tool_call_id": "call-1",
                "output": "running",
                "error": None,
            },
        )
        schema = AgentToolSchema(
            tool_id="process_status",
            display_name="Process status",
            description="Check whether a local process is running.",
            arguments=(
                AgentToolArgumentSchema(
                    name="name",
                    value_type=AgentToolValueType.STRING,
                ),
            ),
            behavior=AgentToolBehavior.READ_ONLY,
            danger=AgentToolDangerLevel.LOW,
        )
        pending_call: ToolCall = {
            "id": "call-1",
            "name": "process_status",
            "arguments": {"name": "celune"},
        }

        context = persona_conversation.build_persona_context(
            cast(Celune, engine),
            request.request,
            agent_context=agent_context,
            tool_schemas=(schema,),
            pending_tool_call=pending_call,
        )
        prompt = PersonaPromptBuilder.build(context)

        assert "<agent_context>" in prompt
        assert '"tool_id": "process_status"' in prompt
        assert '"state": "queued"' in prompt
        assert '"output": "running"' in prompt
        assert "runtime remains authoritative" in prompt
        assert "\n\n<memory>\n" not in prompt
        assert "<conversation_summary>" not in prompt
        assert "Stale long-term memory" not in prompt
        assert "Stale conversation summary" not in prompt

        payload = persona_conversation.build_persona_request(
            cast(Celune, engine),
            request.request,
            agent_context=agent_context,
            tool_schemas=(schema,),
            pending_tool_call=pending_call,
        )
        messages = cast(list[JSON], payload["messages"])
        assert payload["system"] == messages[0]["content"]
        assert cast(str, payload["system"]).count("<agent_context>") == 1
        assert len(messages) == 2
        assert "Old conversation detail" not in str(messages)
        assert "Stale assistant claim" not in str(messages)

    def test_agent_opening_and_approval_prompts_use_restricted_instructions(
        self,
    ) -> None:
        """Constrain generated preambles and explain pending actions before approval."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = False
        request = AgentRequest("Use set_reverb to set reverb strength to 0.1.")
        task = AgentTask(
            task_id="approval-prompt", session_id="default", request=request
        )
        task.state = AgentTaskState.AWAITING_APPROVAL
        agent_context = AgentContext(
            request=request,
            mode="agent",
            persona_capabilities=PersonaCapabilities(),
            task=task,
            opening=True,
        )
        task.state = AgentTaskState.WORKING
        opening = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(
                cast(Celune, engine),
                request.request,
                agent_context=agent_context,
            )
        )
        assert "Do not say that you are ready" in opening
        assert "do not state the current runtime status" in opening.lower()

        pending_call: ToolCall = {
            "id": "call-reverb",
            "name": "set_reverb",
            "arguments": {"strength": 0.1},
        }
        task.state = AgentTaskState.AWAITING_APPROVAL
        approval = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(
                cast(Celune, engine),
                request.request,
                agent_context=agent_context,
                pending_tool_call=pending_call,
            )
        )
        assert "explain the exact pending action" in approval
        assert "say 'approve' to proceed or 'deny' to reject" in approval
        assert "The action has not run yet" in approval
        assert '"strength": 0.1' in approval

    def test_agent_prompt_keeps_original_request_after_task_summarization(self) -> None:
        """Expose the user's exact path to Persona when the task request is summarized."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = False
        original_request = r"List the directory C:\Games\XSanity\Program64"
        request = AgentRequest(
            "List the requested directory.",
            original_request=original_request,
        )
        task = AgentTask(
            task_id="summarized-request",
            session_id="default",
            request=request,
        )
        context = AgentContext(
            request=request,
            mode="agent",
            persona_capabilities=PersonaCapabilities(),
            task=task,
        )

        prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(
                cast(Celune, engine),
                request.request,
                agent_context=context,
            )
        )

        assert "Original user request:" in prompt
        assert original_request in prompt

    def test_agent_file_results_must_ground_dates_and_directory_paths(self) -> None:
        """Keep file summaries tied to the returned text and exact path."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = False

        read_request = AgentRequest("Find the date in README.md.")
        read_task = AgentTask(
            task_id="read-result",
            session_id="default",
            request=read_request,
        )
        read_context = AgentContext(
            request=read_request,
            mode="agent",
            persona_capabilities=PersonaCapabilities(),
            task=read_task,
            last_tool_result=cast(
                ToolResult,
                {
                    "tool_id": "local_read_text",
                    "status": "succeeded",
                    "output": {
                        "path": "C:/project/README.md",
                        "text": "The README contains no date.",
                    },
                },
            ),
        )
        read_prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(
                cast(Celune, engine),
                read_request.request,
                agent_context=read_context,
            )
        )
        assert "Report a requested date" in read_prompt
        assert "If it is absent" in read_prompt

        list_request = AgentRequest("List this directory.")
        list_task = AgentTask(
            task_id="list-result",
            session_id="default",
            request=list_request,
        )
        list_context = AgentContext(
            request=list_request,
            mode="agent",
            persona_capabilities=PersonaCapabilities(),
            task=list_task,
            last_tool_result=cast(
                ToolResult,
                {
                    "tool_id": "local_list_directory",
                    "status": "succeeded",
                    "output": {"path": "C:/Games/XSanity/Program64", "items": []},
                },
            ),
        )
        list_prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(
                cast(Celune, engine),
                list_request.request,
                agent_context=list_context,
            )
        )
        assert "Begin by stating the exact resolved path" in list_prompt
        assert "This is a final response" in list_prompt
        assert "including retrying" in list_prompt

    def test_named_celune_custom_pack_does_not_use_default_identity(self) -> None:
        """Verify custom packs named Celune do not inherit default identity fields."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.voice_bundle_is_default = False

        prompt = PersonaPromptBuilder.build(
            persona_conversation.build_persona_context(cast(Celune, engine), "Hello.")
        )

        assert "Name: Celune" in prompt

    def test_persona_context_uses_weighted_emotion_state_when_unconfigured(
        self,
    ) -> None:
        """Verify Persona state can come from weighted conversation emotion."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.persona_history = [
            {"role": "user", "content": "I feel awful."},
            {"role": "assistant", "content": "I am staying steady."},
        ]

        fake_analyzer = SimpleNamespace(
            summarize_history=mock.Mock(
                return_value=SimpleNamespace(
                    target_state=(
                        "Target emotion: gently reassuring. "
                        "The user's recent mood leans toward sadness."
                    )
                )
            )
        )

        with mock.patch(
            "celune.persona.conversation._persona_emotion_analyzer",
            return_value=fake_analyzer,
        ):
            context = persona_conversation.build_persona_context(
                cast(Celune, engine), "Please stay with me."
            )

        assert "Target emotion: gently reassuring." in context.mood_or_state
        fake_analyzer.summarize_history.assert_called_once()

    def test_persona_context_prefers_configured_state_over_emotion_analysis(
        self,
    ) -> None:
        """Verify an explicit persona_state still overrides automatic emotion blending."""
        engine = make_pipeline_engine()
        engine.config = {"persona_state": "Thoughtful and slightly tired."}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"

        with mock.patch(
            "celune.persona.conversation._persona_emotion_analyzer"
        ) as analyzer:
            context = persona_conversation.build_persona_context(
                cast(Celune, engine), "Hello."
            )

        assert context.mood_or_state == "Thoughtful and slightly tired."
        analyzer.assert_not_called()

    def test_persona_context_does_not_log_neutral_emotion_fallback(self) -> None:
        """Verify unavailable emotion analysis quietly falls back to Neutral."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        captured: list[tuple[str, str]] = []
        engine.log = lambda msg, severity="info", **kwargs: captured.append(
            (msg, severity)
        )

        fake_analyzer = SimpleNamespace(
            last_error="lunahr/emotispace-128 could not be loaded",
            summarize_history=mock.Mock(return_value=None),
        )

        with mock.patch(
            "celune.persona.conversation._persona_emotion_analyzer",
            return_value=fake_analyzer,
        ):
            context = persona_conversation.build_persona_context(
                cast(Celune, engine), "Hello."
            )

        assert context.mood_or_state == "Neutral."
        assert not captured

    def test_persona_prompt_builder_omits_vision_context_without_attachments(
        self,
    ) -> None:
        """Verify Persona prompts no longer serialize recent chat into the system prompt."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.persona_history = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]

        context = persona_conversation.build_persona_context(
            cast(Celune, engine), "Continue."
        )
        prompt = PersonaPromptBuilder.build(context)

        assert "<vision_context>" not in prompt
        assert "<history>" not in prompt
        assert "assistant: hi" not in prompt

    def test_persona_messages_keep_only_recent_history(self) -> None:
        """Verify stale Persona turns do not dilute the current character card."""
        engine = make_pipeline_engine()
        engine.config = {"persona": {"memory": {"max_short_term_messages": 6}}}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.persona_history = [
            {"role": "user", "content": f"old user {index}"}
            if index % 2 == 0
            else {"role": "assistant", "content": f"old reply {index}"}
            for index in range(12)
        ]

        messages = persona_conversation.build_persona_messages(
            cast(Celune, engine), "current"
        )

        assert messages[0]["role"] == "system"
        assert messages[-1] == {"role": "user", "content": "current"}
        assert len(messages) == 8
        assert messages[1] == {"role": "user", "content": "old user 6"}
        assert messages[-2] == {"role": "assistant", "content": "old reply 11"}
        system_prompt = cast(str, messages[0]["content"])
        assert "<history>" not in system_prompt
        assert "old user 4" not in str(messages)

    def test_persona_history_uses_configured_short_term_message_limit(self) -> None:
        """Verify Persona history rolls forward using the configured message limit."""
        engine = make_pipeline_engine()
        engine.config = {
            "vram": "xhigh",
            "persona": {"memory": {"max_short_term_messages": 4}},
        }
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.persona_history = [
            {"role": "user", "content": "old user 0"},
            {"role": "assistant", "content": "old reply 1"},
            {"role": "user", "content": "old user 2"},
            {"role": "assistant", "content": "old reply 3"},
        ]

        class FakeResponse:
            """Fake API response for rolling-history assertions."""

            @staticmethod
            def raise_for_status() -> None:
                """Fake return of raise_for_status()."""

            @staticmethod
            def json() -> JSONSerializable:
                """Return a fake response.

                Returns:
                    JSONSerializable: A JSON-serializable fake response.
                """
                return {"response": "new reply"}

        engine.vision = SimpleNamespace(
            post=lambda json: FakeResponse(),
        )
        engine.dev = False
        prepare_persona_conversation_engine(cast(Celune, engine))

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert core_conversation.think(cast(Celune, engine), "new user")

        wait_for_persona_worker(cast(Celune, engine))
        assert engine.persona_history == [
            {"role": "user", "content": "old user 2"},
            {"role": "assistant", "content": "old reply 3"},
            {"role": "user", "content": "new user"},
            {"role": "assistant", "content": "new reply"},
        ]

    def test_persona_history_compacts_older_turns_into_session_summary(self) -> None:
        """Verify older Persona turns are summarized and recent turns stay available."""
        engine = make_pipeline_engine()
        engine.config = {
            "vram": "xhigh",
            "persona": {
                "memory": {
                    "max_short_term_messages": 3,
                    "context_compaction_keep_recent_messages": 2,
                    "context_summary_max_characters": 240,
                }
            },
        }
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.persona_history = [
            {"role": "user", "content": "The archive is stored in the attic."},
            {"role": "assistant", "content": "I will keep that context in mind."},
        ]

        class FakeResponse:
            """Fake API response for context-compaction assertions."""

            @staticmethod
            def raise_for_status() -> None:
                """Fake return of raise_for_status()."""

            @staticmethod
            def json() -> JSONSerializable:
                """Return a fake response."""
                return {"response": "Understood."}

        engine.vision = SimpleNamespace(
            post=lambda json: FakeResponse(),
        )
        engine.dev = False
        prepare_persona_conversation_engine(cast(Celune, engine))

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert core_conversation.think(cast(Celune, engine), "What is next?")

        wait_for_persona_worker(cast(Celune, engine))
        assert engine.persona_history == [
            {"role": "user", "content": "What is next?"},
            {"role": "assistant", "content": "Understood."},
        ]
        assert "The archive is stored in the attic." in engine.persona_session_summary
        assert engine.persona_session_summary.startswith("Conversation context:")
        assert "Earlier summary:" not in engine.persona_session_summary
        assert "user:" not in engine.persona_session_summary
        assert "assistant:" not in engine.persona_session_summary

    def test_persona_history_summary_does_not_nest_previous_summary(self) -> None:
        """Verify repeated compaction removes wrappers and duplicate summary labels."""
        engine = make_pipeline_engine()
        engine.config = {
            "persona": {
                "memory": {
                    "max_short_term_messages": 1,
                    "context_compaction_keep_recent_messages": 1,
                    "context_summary_max_characters": 240,
                }
            }
        }
        engine.persona_session_summary = (
            "<conversation_summary>Earlier summary: Earlier summary: "
            "The archive is stored in the attic.</conversation_summary>"
        )
        engine.persona_history = [
            {"role": "user", "content": "The archive is stored in the attic."},
            {"role": "assistant", "content": "I will remember the archive location."},
        ]

        compact_persona_history(cast(Celune, engine))

        assert engine.persona_session_summary.count("archive") == 1
        assert engine.persona_session_summary.startswith("Conversation context:")
        assert "Earlier summary:" not in engine.persona_session_summary
        assert "<conversation_summary>" not in engine.persona_session_summary
        assert "</conversation_summary>" not in engine.persona_session_summary

    def test_persona_history_prefers_neutral_vlm_summary(self) -> None:
        """Verify compaction stores the VLM summary instead of raw conversation turns."""
        engine = make_pipeline_engine()
        engine.config = {
            "persona": {
                "memory": {
                    "max_short_term_messages": 1,
                    "context_compaction_keep_recent_messages": 1,
                    "context_summary_max_characters": 240,
                }
            }
        }
        engine.persona_session_summary = "Earlier context."
        engine.persona_history = [
            {"role": "user", "content": "The TTS response was cut off."},
            {"role": "assistant", "content": "I will keep that in mind."},
        ]
        summarize_history = mock.Mock(
            return_value="The conversation concerns a TTS cutoff."
        )
        engine.vision = SimpleNamespace(summarize_history=summarize_history)

        compact_persona_history(cast(Celune, engine))

        summarize_history.assert_called_once_with(
            [{"role": "user", "content": "The TTS response was cut off."}],
            "Earlier context.",
            240,
        )
        assert (
            engine.persona_session_summary
            == "Conversation context: The conversation concerns a TTS cutoff."
        )

    def test_think_persists_explicit_memory_before_persona_reply(self) -> None:
        """Verify explicit memory requests are stored before Persona responds."""

        class FakeResponse:
            """Fake API response for explicit-memory persistence."""

            @staticmethod
            def raise_for_status() -> None:
                """Fake return of raise_for_status()."""

            @staticmethod
            def json() -> JSONSerializable:
                """Return a fake response.

                Returns:
                    JSONSerializable: A JSON-serializable fake response.
                """
                return {"response": "Alright. I'll remember it."}

        class FakeVision:
            """Fake vision API that captures the built Persona payload."""

            def __init__(self) -> None:
                self.payload: Optional[JSON] = None

            def post(self, json: JSON) -> FakeResponse:
                """Post a fake request.

                Args:
                    json: The JSON body to be posted.

                Returns:
                    FakeResponse: A fake response object.
                """
                self.payload = json
                return FakeResponse()

        engine = make_pipeline_engine()
        with tempfile.TemporaryDirectory() as temp_dir:
            engine.config = {
                "vram": "high",
                "persona": {
                    "model_id": "fixture/persona-test",
                    "memory": {"storage_dir": temp_dir},
                },
            }
            engine.current_character = "Celune"
            engine.current_voice = "balanced"
            engine.vision = FakeVision()
            engine.dev = False
            engine.persona_history = [
                {"role": "user", "content": "My dog is named Luna."},
                {
                    "role": "assistant",
                    "content": "You are building a 3D presence and spec sheet.",
                },
            ]
            engine.persona_session_summary = "You are building a 3D presence."
            store = StubEmbeddingMemoryStore(storage_dir=temp_dir)
            store.return_none = True
            engine.persona_memory_store = store
            prepare_persona_conversation_engine(cast(Celune, engine))

            with mock.patch(
                "celune.pipeline.submission.detect_language",
                return_value={
                    "language": "en",
                    "languages": ["en"],
                    "supported": True,
                    "probabilities": {"en": 1.0},
                },
            ):
                assert core_conversation.think(
                    cast(Celune, engine),
                    "remember that my test word is moonlight",
                )

            wait_for_persona_worker(cast(Celune, engine))
            retrieved = store.retrieve("Celune", "what is my test word?")

        assert [record.content for record in retrieved] == ["my test word is moonlight"]

    def test_persona_memory_path_is_independent_of_markdown_debug_overrides(
        self,
    ) -> None:
        """Verify Markdown debug overrides do not change Persona memory storage."""
        with tempfile.TemporaryDirectory() as temp_dir:
            for debug_overrides in (False, True):
                engine = make_pipeline_engine()
                engine.config = {
                    "persona": {
                        "debug_overrides": debug_overrides,
                        "memory": {"automatic_max_age_days": 14},
                    },
                }
                with mock.patch(
                    "celune.persona.memory.persona_data_dir",
                    return_value=Path(temp_dir),
                ):
                    store = persona_conversation.persona_memory_store(
                        cast(Celune, engine)
                    )

                assert store is not None
                assert store.automatic_max_age_days == 14
                assert (
                    store._path_for_character("Celune")
                    == Path(temp_dir) / "celune" / "memory" / "records.json"
                )

    def test_think_uses_classifier_for_unmatched_durable_user_context(self) -> None:
        """Verify unmatched durable context can be saved by the local classifier."""

        class FakeResponse:
            """Fake response for Persona and memory-classifier requests."""

            def __init__(self, payload: JSON) -> None:
                self.payload = payload

            def raise_for_status(self) -> None:
                """Fake return of raise_for_status()."""

            def json(self) -> JSON:
                """Return the configured fake response payload."""
                return self.payload

        class FakeVision:
            """Fake Persona client exposing the classifier hook."""

            def __init__(self) -> None:
                self.classifier_payload: Optional[JSON] = None

            @staticmethod
            def post(json: JSON) -> FakeResponse:
                """Return the normal Persona response."""
                discard(json)
                return FakeResponse({"response": "I understand."})

            def classify_memory(self, json: JSON) -> FakeResponse:
                """Return one durable fact from the classifier."""
                self.classifier_payload = json
                return FakeResponse(
                    {
                        "response": _json.dumps(
                            {
                                "memories": [
                                    {
                                        "content": "The user has a dog named Luna.",
                                        "importance": 2,
                                        "confidence": 0.94,
                                    }
                                ]
                            }
                        )
                    }
                )

        engine = make_pipeline_engine()
        with tempfile.TemporaryDirectory() as temp_dir:
            engine.config = {
                "vram": "high",
                "persona": {
                    "model_id": "fixture/persona-test",
                    "memory": {"storage_dir": temp_dir},
                },
            }
            engine.current_character = "Celune"
            engine.current_voice = "balanced"
            engine.vision = FakeVision()
            engine.dev = False
            store = StubEmbeddingMemoryStore(storage_dir=temp_dir)
            store.return_none = True
            engine.persona_memory_store = store
            prepare_persona_conversation_engine(cast(Celune, engine))

            with mock.patch(
                "celune.pipeline.submission.detect_language",
                return_value={
                    "language": "en",
                    "languages": ["en"],
                    "supported": True,
                    "probabilities": {"en": 1.0},
                },
            ):
                assert core_conversation.think(
                    cast(Celune, engine),
                    "I recently adopted a dog named Luna.",
                )

            wait_for_persona_worker(cast(Celune, engine))
            classifier_payload = cast(FakeVision, engine.vision).classifier_payload
            assert classifier_payload is not None
            classifier_context = cast(str, classifier_payload["user"])
            assert "I recently adopted a dog named Luna." in classifier_context
            assert "3D presence" not in classifier_context
            assert "I understand." not in classifier_context
            records = store.load_records("Celune")

        assert [record.content for record in records] == [
            "The user has a dog named Luna"
        ]

    def test_persona_response_speech_is_not_saved(self) -> None:
        """Verify generated Persona replies skip saved utterance artifacts."""
        engine = make_pipeline_engine()
        engine.dev = False
        response = mock.Mock()
        response.json.return_value = {"response": "Generated reply."}
        engine.vision = SimpleNamespace(post=mock.Mock(return_value=response))

        with (
            mock.patch("celune.core.conversation.store_persona_memories"),
            mock.patch(
                "celune.core.conversation.build_persona_request", return_value={}
            ),
            mock.patch("celune.core.conversation.queue_speech", return_value=True) as q,
        ):
            assert core_conversation.think_persona(
                cast(Celune, engine), "User request."
            )

        q.assert_called_once_with(
            engine,
            "Generated reply.",
            save=False,
            display_text="Generated reply.",
        )

    def test_interrupted_persona_generation_does_not_queue_stale_response(self) -> None:
        """Discard a VLM result that returns after the voice turn was interrupted."""
        engine = make_pipeline_engine()
        engine.dev = False
        engine.persona_history = []
        response = mock.Mock()
        response.json.return_value = {"response": "Stale response."}

        def interrupt_during_post(**_kwargs: object) -> mock.Mock:
            core_conversation.invalidate_persona_turn(cast(Celune, engine))
            return response

        engine.vision = SimpleNamespace(
            post=mock.Mock(side_effect=interrupt_during_post),
        )
        with (
            mock.patch("celune.core.conversation.store_persona_memories"),
            mock.patch(
                "celune.core.conversation.build_persona_request",
                return_value={},
            ),
            mock.patch(
                "celune.core.conversation.queue_speech",
                return_value=True,
            ) as queue_speech,
        ):
            assert not core_conversation.think_persona(
                cast(Celune, engine),
                "Interrupt this turn.",
                turn_generation=0,
            )

        assert engine.persona_history == []
        queue_speech.assert_not_called()
        assert engine.component_locks.owner_for(ComponentLockName.VLM) is None

    def test_persona_prompt_builder_includes_compacted_summary_when_present(
        self,
    ) -> None:
        """Verify compacted older conversation remains available to Persona."""
        engine = make_pipeline_engine()
        engine.config = {"persona": {"memory": {"max_short_term_messages": 2}}}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.persona_session_summary = (
            "The user and character already discussed the archive."
        )
        engine.persona_history = [
            {"role": "user", "content": "What did we cover?"},
            {"role": "assistant", "content": "We reviewed the archive."},
            {"role": "user", "content": "And after that?"},
        ]

        context = persona_conversation.build_persona_context(
            cast(Celune, engine), "Continue."
        )
        prompt = PersonaPromptBuilder.build(context)

        assert "<conversation_summary>" in prompt
        assert "The user and character already discussed the archive." in prompt

    @staticmethod
    def _assert_persona_messages_include_pending_attachments(
        expected_image: str, expected_video: str
    ) -> None:
        """Verify local visual attachments are converted for Persona."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.persona_attachments = [
            {
                "type": "image",
                "path": "file:///C:/Users/user/Pictures/frame.png",
                "name": "frame.png",
            },
            {
                "type": "video",
                "path": "file:///C:/Users/user/Videos/clip.mp4",
                "name": "clip.mp4",
            },
        ]

        messages = persona_conversation.build_persona_messages(
            cast(Celune, engine), "What is this?"
        )

        user = messages[-1]
        assert user["role"] == "user"
        content = cast(list[dict[str, str]], user["content"])
        assert content == [
            {
                "type": "image",
                "image": expected_image,
            },
            {
                "type": "video",
                "video": expected_video,
            },
            {"type": "text", "text": "What is this?"},
        ]

    @LINUX_ONLY
    def test_persona_messages_include_pending_attachments_on_linux(self) -> None:
        """Verify Linux Persona messages use file URLs for local attachments."""
        self._assert_persona_messages_include_pending_attachments(
            "file:///C:/Users/user/Pictures/frame.png",
            "file:///C:/Users/user/Videos/clip.mp4",
        )

    @WINDOWS_ONLY
    def test_persona_messages_include_pending_attachments_on_windows(self) -> None:
        """Verify Windows Persona messages use local paths for attachments."""
        self._assert_persona_messages_include_pending_attachments(
            "C:/Users/user/Pictures/frame.png",
            "C:/Users/user/Videos/clip.mp4",
        )

    def test_persona_messages_preserve_remote_attachment_urls(self) -> None:
        """Verify remote visual URLs are passed through to Persona unchanged."""
        engine = make_pipeline_engine()
        engine.config = {}
        engine.current_character = "Celune"
        engine.current_voice = "balanced"
        engine.persona_attachments = [
            {
                "type": "image",
                "path": "https://example.com/images/frame.png",
                "name": "frame.png",
            }
        ]

        messages = persona_conversation.build_persona_messages(
            cast(Celune, engine), "What is this?"
        )

        user = messages[-1]
        assert user["role"] == "user"
        assert cast(list[dict[str, str]], user["content"]) == [
            {
                "type": "image",
                "image": "https://example.com/images/frame.png",
            },
            {"type": "text", "text": "What is this?"},
        ]

    def test_stale_attachment_does_not_leak_into_later_requests(self) -> None:
        """Verify one-shot attachments do not persist after a Persona request."""

        class FakeResponse:
            """Fake Persona API response."""

            @staticmethod
            def raise_for_status() -> None:
                """Fake return of raise_for_status()."""

            @staticmethod
            def json() -> JSONSerializable:
                """Return a fake response.

                Returns:
                    JSONSerializable: A JSON-serializable fake response.
                """
                return {"response": "noted"}

        class FakeVision:
            """Capture Persona request payloads."""

            def __init__(self) -> None:
                self.payloads: list[JSON] = []

            def post(self, json: JSON) -> FakeResponse:
                """Post a fake response.

                Args:
                    json: The JSON body to be posted.

                Returns:
                    FakeResponse: A fake response object.
                """
                self.payloads.append(json)
                return FakeResponse()

        engine = make_pipeline_engine()
        engine.config = {"vram": "xhigh"}
        engine.current_character = "Fixture"
        engine.current_voice = "balanced"
        engine.persona_attachments = [
            {
                "type": "image",
                "path": "file:///C:/Users/user/Pictures/frame.png",
                "name": "frame.png",
            }
        ]
        engine.vision = FakeVision()
        engine.dev = False
        prepare_persona_conversation_engine(cast(Celune, engine))

        with mock.patch(
            "celune.pipeline.submission.detect_language",
            return_value={
                "language": "en",
                "languages": ["en"],
                "supported": True,
                "probabilities": {"en": 1.0},
            },
        ):
            assert core_conversation.think(cast(Celune, engine), "What is this?")

        wait_for_persona_worker(cast(Celune, engine))
        assert engine.persona_attachments == []
        first_payload = engine.vision.payloads[0]
        first_messages = cast(list[JSON], first_payload["messages"])
        assert isinstance(first_messages[-1]["content"], list)

        second_payload = persona_conversation.build_persona_request(
            cast(Celune, engine), "And now?"
        )
        second_system = cast(str, second_payload["system"])
        second_messages = cast(list[JSON], second_payload["messages"])
        assert "<behavior>" in second_system
        assert second_messages[-1] == {"role": "user", "content": "And now?"}

    async def test_caption_alignment_does_not_block_the_next_request(self) -> None:
        """Verify new speech generation starts while a prior IPA alignment is pending.

        Raises:
            AssertionError: Chunk normalization behavior changes unexpectedly.
        """
        engine = make_pipeline_engine()
        engine.config = {"captions": True}
        engine.log_level = "debug"
        generated_texts: list[str] = []
        events: list[str] = []
        alignment_started = threading.Event()
        alignment_finished = threading.Event()
        release_alignment = threading.Event()
        alignment_timed_out = False
        generated_during_alignment = False
        alignment_calls: list[tuple[str, tuple[CaptionAlignmentSection, ...]]] = []

        def generate_stream(
            model: mock.Mock, **kwargs: JSONSerializable
        ) -> Iterator[BackendGeneration]:
            nonlocal generated_during_alignment
            discard(model)
            text = cast(str, kwargs["text"])
            events.append(f"generate:{text}")
            if text == "followup":
                assert alignment_started.wait(timeout=2.0)
                assert not alignment_finished.is_set()
                assert not alignment_timed_out
                celune = cast(Celune, engine)
                assert not celune.locked
                assert buffering.acquire_pipeline(celune, "caption alignment test")
                buffering.release_pipeline(celune, playback_idle=False)
                generated_during_alignment = True
                release_alignment.set()
            generated_texts.append(text)
            yield np.ones((8, 2), dtype=np.float32) * 0.01, 48000, None

        def normalize(value: str) -> str:
            events.append(f"normalize:{value}")
            return f"normalized {value}"

        engine.backend = SimpleNamespace(
            generate_stream=generate_stream,
        )
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None
        engine.normalize = mock.Mock(side_effect=normalize)

        def align_words(
            audio: np.ndarray,
            sample_rate: int,
            transcript: str,
            language: Optional[str],
            alignment_sections: tuple[CaptionAlignmentSection, ...] = (),
        ) -> tuple[tuple[float, float], ...]:
            nonlocal alignment_timed_out
            events.append(f"align:{transcript}:flushes={flush_mock.call_count}")
            alignment_calls.append((transcript, alignment_sections))
            alignment_started.set()
            assert audio.ndim == 1
            assert sample_rate == 48000
            assert language == "Auto"
            if not release_alignment.wait(timeout=5.0):
                alignment_timed_out = True
                raise AssertionError("next request did not start during alignment")
            alignment_finished.set()
            duration = len(audio) / sample_rate
            word_count = len(transcript.split())
            return tuple(
                (duration * index / word_count, duration * (index + 1) / word_count)
                for index in range(word_count)
            )

        flush_mock = mock.Mock(wraps=buffering.flush_buffered_speech_chunks)

        engine.text_queue.put(
            pipeline_types.SpeechRequest(
                "raw input", "raw input", save=True, normalize=True
            )
        )
        engine.text_queue.put(
            pipeline_types.SpeechRequest("follow-up", "followup", save=False)
        )
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch(
                "celune.pipeline.generation.split_text",
                side_effect=[["first", "second"], ["followup"]],
            ),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ),
            mock.patch("os.path.exists", return_value=True),
            mock.patch("celune.pipeline.generation.write_celune_flac"),
            mock.patch(
                "celune.pipeline.captions.get_caption_aligner",
                return_value=SimpleNamespace(align_words=align_words),
            ),
            mock.patch(
                "celune.pipeline.generation.flush_buffered_speech_chunks",
                new=flush_mock,
            ),
        ):
            await run_generation_worker(cast(Celune, engine))

        assert engine.normalize.call_args_list == (
            [mock.call("first"), mock.call("second")]
        )
        assert generated_texts == (
            ["normalized first", "normalized second", "followup"]
        )
        assert generated_during_alignment
        assert not alignment_timed_out
        assert "align:normalized first normalized second:flushes=2" in events
        assert (alignment_calls[0]) == (
            (
                "normalized first normalized second",
                (
                    CaptionAlignmentSection(0, 8, 0, 2, 0, 1),
                    CaptionAlignmentSection(8, 16, 2, 4, 1, 2),
                ),
            )
        )
        caption_states = captions.playback_caption_states(cast(Celune, engine))
        caption_state = next(iter(caption_states.values()))
        assert len(caption_state.segments) == 1
        assert len(caption_state.segments[0].word_start_frames) == 2

    @pytest.mark.parametrize(
        "error_message",
        (
            (
                "Calculated padded input size per channel: (6). "
                "Kernel size: (7). Kernel size can't be greater than actual input size"
            ),
            "min(): Expected reduction dim to be specified for input.numel() == 0",
        ),
    )
    async def test_generation_worker_releases_pipeline_after_backend_error(
        self, error_message: str
    ) -> None:
        """Verify a failed generation does not block the next utterance."""
        engine = make_pipeline_engine()
        engine.backend = SimpleNamespace(
            generate_stream=mock.Mock(side_effect=RuntimeError(error_message)),
            is_fake=False,
            supported_languages=("en",),
        )
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.dev = False
        engine.recently_saved = None

        assert buffering.acquire_pipeline(cast(Celune, engine), "speak")
        engine.text_queue.put(
            pipeline_types.SpeechRequest("What?", "What?", save=False)
        )
        engine.text_queue.put(engine.sentinel)

        with mock.patch(
            "celune.pipeline.generation.split_text", return_value=["What?"]
        ):
            await run_generation_worker(cast(Celune, engine))

        assert engine.cur_state == "idle"
        assert not engine.locked
        assert engine._pipeline_lock_owner is None
        assert engine.component_locks.snapshot() == {}
        assert engine.playback_done.is_set()
        assert engine.statuses == [
            ("Your input was too short. Please enter a longer utterance.", "warning")
        ]
        assert engine.errors == []

        assert buffering.acquire_pipeline(cast(Celune, engine), "speak")
        buffering.release_pipeline(cast(Celune, engine))

    async def test_missing_singing_notation_warns_and_releases_pipeline(
        self,
    ) -> None:
        """Warn about lyric-only singing input without changing the status."""
        engine = make_pipeline_engine()
        generate_stream = mock.Mock()
        engine.backend = SimpleNamespace(
            singing=True,
            generate_stream=generate_stream,
            supported_languages=("en",),
        )
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.dev = False
        engine.recently_saved = None

        engine.status_callback(string("status.generating"))
        assert buffering.acquire_pipeline(cast(Celune, engine), "speak")
        engine.text_queue.put(
            pipeline_types.SpeechRequest("plain lyrics", "plain lyrics", save=False)
        )
        engine.text_queue.put(engine.sentinel)

        await run_generation_worker(cast(Celune, engine))

        assert engine.errors == []
        assert (string("cesn.no_notation_found"), "warning") in engine.messages
        assert engine.statuses == [(string("status.generating"), "info")]
        assert engine.change_input_state_callback.call_args_list[0] == mock.call(
            locked=True
        )
        assert engine.change_input_state_callback.call_args_list[-1] == mock.call(
            locked=False
        )
        assert engine.change_voice_lock_state_callback.call_args_list[-1] == mock.call(
            locked=True
        )
        assert engine.cur_state == "idle"
        assert not engine.locked
        assert engine.text_queue.empty()
        generate_stream.assert_not_called()

    async def test_malformed_singing_notation_logs_error_and_returns_to_idle(
        self,
    ) -> None:
        """Log the parser problem and return the status to idle."""
        engine = make_pipeline_engine()
        generate_stream = mock.Mock()
        engine.backend = SimpleNamespace(
            singing=True,
            generate_stream=generate_stream,
            supported_languages=("en",),
        )
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.dev = False
        engine.recently_saved = None
        notation = "[lang:en]\n[bpm:120:key:c,scale:major][c4:4] word."

        engine.status_callback(string("status.generating"))
        assert buffering.acquire_pipeline(cast(Celune, engine), "speak")
        engine.text_queue.put(
            pipeline_types.SpeechRequest(notation, notation, save=False)
        )
        engine.text_queue.put(engine.sentinel)

        await run_generation_worker(cast(Celune, engine))

        diagnostic = next(
            message
            for message, severity in engine.messages
            if severity == "error" and message.startswith("Parse error in CESN")
        )
        assert "line 2, column 1" in diagnostic
        assert "\n\n[bpm:120:key:c,scale:major][c4:4] word.\n^" in diagnostic
        assert "Traceback" not in diagnostic
        assert engine.errors == []
        assert engine.statuses == [
            (string("status.generating"), "info"),
            (string("status.idle"), "info"),
        ]
        assert engine.cur_state == "idle"
        assert engine.change_input_state_callback.call_args_list[0] == mock.call(
            locked=True
        )
        assert engine.change_input_state_callback.call_args_list[-1] == mock.call(
            locked=False
        )
        assert engine.change_voice_lock_state_callback.call_args_list[-1] == mock.call(
            locked=True
        )
        generate_stream.assert_not_called()

    async def test_generation_worker_reloads_language_specific_model_when_needed(
        self,
    ) -> None:
        """Verify request-scoped language can trigger a backend model reload."""
        engine = make_pipeline_engine()
        backend = LanguageAwareBackend()
        engine.backend = backend
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "Auto"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None

        engine.text_queue.put(
            pipeline_types.SpeechRequest(
                "bonjour",
                "bonjour",
                language="fr",
                save=True,
            )
        )
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch(
                "celune.pipeline.generation.split_text", return_value=["bonjour"]
            ),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ),
            mock.patch("os.path.exists", return_value=True),
            mock.patch("celune.pipeline.generation.write_celune_flac"),
        ):
            await run_generation_worker(cast(Celune, engine))

        backend.unload_model.assert_called_once_with()
        backend.load_model.assert_called_once_with("fake/balanced", lang="fr")
        assert backend.current_language == "fr"
        assert engine.model.kwargs["lang"] == "fr"

    async def test_generation_worker_enters_fatal_state_after_language_reload_failure(
        self,
    ) -> None:
        """Verify failed language reload clears the model and enters fatal state."""
        engine = make_pipeline_engine()
        backend = LanguageAwareBackend()
        backend.generate_stream = mock.Mock(wraps=backend.generate_stream)
        backend.load_model.side_effect = RuntimeError("French reload failed")
        engine.backend = backend
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "Auto"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None

        def mark_fatal() -> None:
            engine.loaded = False
            engine.locked = True

        engine.fatal = mock.Mock(side_effect=mark_fatal)

        engine.text_queue.put(
            pipeline_types.SpeechRequest(
                "bonjour", "bonjour", language="fr", save=False
            )
        )
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch(
                "celune.pipeline.generation.split_text", return_value=["bonjour"]
            ),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ),
        ):
            await run_generation_worker(cast(Celune, engine))

        backend.unload_model.assert_called_once_with()
        backend.load_model.assert_called_once_with("fake/balanced", lang="fr")
        assert engine.model is None
        assert engine.cur_state == "error"
        assert not engine.loaded
        assert engine.locked
        engine.fatal.assert_called_once_with()
        backend.generate_stream.assert_not_called()

    async def test_generation_worker_disables_smart_buffer_for_realtime_speed(
        self,
    ) -> None:
        """Verify smart buffering gets out of the way when generation is realtime."""
        engine = make_pipeline_engine()
        queued_lengths: list[int] = []

        def generate_stream(
            model: mock.Mock, **kwargs: JSONSerializable
        ) -> Iterator[BackendGeneration]:
            discard(model)
            discard(kwargs)
            chunk = np.full((48000, 2), 0.1, dtype=np.float32)
            for _ in range(3):
                yield chunk.copy(), 48000, None

        engine.backend = SimpleNamespace(generate_stream=generate_stream)
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None
        engine.smart_buffer_generation_speeds["left"] = 1.3
        engine.config = {"smart_buffer": {"enabled": True}}

        engine.text_queue.put(pipeline_types.SpeechRequest("hello", "hello", save=True))
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch("celune.pipeline.generation.split_text", return_value=["hello"]),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ),
            mock.patch("os.path.exists", return_value=True),
            mock.patch("celune.pipeline.generation.write_celune_flac"),
            mock.patch(
                "celune.pipeline.buffering.queue_playback_chunk",
                side_effect=lambda _engine, _source_id, audio, _sr, _timing=None: (
                    queued_lengths.append(len(audio))
                ),
            ),
        ):
            await run_generation_worker(cast(Celune, engine))

        assert queued_lengths == [48000, 48000, 48000]
        assert engine.smart_buffer_target_seconds == 0.0

    async def test_generation_worker_expands_smart_buffer_when_speed_drops(
        self,
    ) -> None:
        """Verify slower observed generation expands the smart buffer target."""
        engine = make_pipeline_engine()
        queued_lengths: list[int] = []

        def generate_stream(
            model: mock.Mock, **kwargs: JSONSerializable
        ) -> Iterator[BackendGeneration]:
            discard(model)
            discard(kwargs)
            chunk = np.full((48000, 2), 0.1, dtype=np.float32)
            for _ in range(3):
                yield chunk.copy(), 48000, None

        engine.backend = SimpleNamespace(generate_stream=generate_stream)
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None
        engine.smart_buffer_generation_speeds["left"] = 1.3
        engine.config = {"smart_buffer": {"enabled": True}}

        engine.text_queue.put(pipeline_types.SpeechRequest("hello", "hello", save=True))
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch("celune.pipeline.generation.split_text", return_value=["hello"]),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ),
            mock.patch("os.path.exists", return_value=True),
            mock.patch("celune.pipeline.generation.write_celune_flac"),
            mock.patch(
                "celune.pipeline.buffering.queue_playback_chunk",
                side_effect=lambda _engine, _source_id, audio, _sr, _timing=None: (
                    queued_lengths.append(len(audio))
                ),
            ),
            mock.patch(
                "celune.pipeline.generation.monotonic_time",
                side_effect=[0.0] * 13 + [0.1, 0.2, 2.8, 5.6, 8.4] + [8.4] * 16,
            ),
        ):
            await run_generation_worker(cast(Celune, engine))

        assert queued_lengths == [48000, 48000, 48000]
        assert engine.smart_buffer_generation_speeds["left"] > 0.5
        assert engine.smart_buffer_generation_speeds["left"] < 1.3
        assert engine.smart_buffer_target_seconds > 0.0

    async def test_generation_worker_waits_for_completion_at_very_low_speed(
        self,
    ) -> None:
        """Verify very slow generation fully buffers the utterance before playback."""
        engine = make_pipeline_engine()
        queued_lengths: list[int] = []

        def generate_stream(
            model: mock.Mock, **kwargs: JSONSerializable
        ) -> Iterator[BackendGeneration]:
            discard(model)
            discard(kwargs)
            chunk = np.full((48000, 2), 0.1, dtype=np.float32)
            for _ in range(3):
                yield chunk.copy(), 48000, None

        engine.backend = SimpleNamespace(generate_stream=generate_stream)
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None
        engine.smart_buffer_generation_speeds["left"] = 0.35
        engine.config = {"smart_buffer": {"enabled": True}}

        engine.text_queue.put(pipeline_types.SpeechRequest("hello", "hello", save=True))
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch("celune.pipeline.generation.split_text", return_value=["hello"]),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ),
            mock.patch("os.path.exists", return_value=True),
            mock.patch("celune.pipeline.generation.write_celune_flac"),
            mock.patch(
                "celune.pipeline.buffering.queue_playback_chunk",
                side_effect=lambda _engine, _source_id, audio, _sr, _timing=None: (
                    queued_lengths.append(len(audio))
                ),
            ),
            mock.patch(
                "celune.pipeline.generation.monotonic_time",
                side_effect=[0.0] * 13 + [0.5, 2.0, 4.0, 6.0, 6.0] + [6.0] * 16,
            ),
        ):
            await run_generation_worker(cast(Celune, engine))

        assert queued_lengths == [48000, 48000, 48000]
        assert engine.smart_buffer_target_seconds == float("inf")

    def test_backend_stream_resampling_keeps_every_sample_in_order(self) -> None:
        """Verify backend frame resampling matches one continuous waveform."""
        source_rate = 24000
        time = np.arange(source_rate, dtype=np.float32) / source_rate
        source = np.asarray(1.2 * np.sin(2.0 * np.pi * 440.0 * time), dtype=np.float32)
        frames = [
            (source[start : start + 1920], source_rate, None)
            for start in range(0, len(source), 1920)
        ]

        output_chunks = list(generation._resample_backend_stream(iter(frames)))
        actual = np.concatenate([chunk for chunk, _rate, _timing in output_chunks])
        stereo_source = np.column_stack((source, source))
        expected = resample_audio(stereo_source, source_rate, 48000)

        np.testing.assert_array_equal(actual, expected)
        assert float(np.max(np.abs(actual))) > 1.0
        assert all(rate == source_rate for _chunk, rate, _timing in output_chunks)

    def test_playback_blocks_uses_true_50ms_chunks(self) -> None:
        """Verify mixer block splitting uses real wall-clock block lengths."""
        timing = pipeline_types.SpeechTiming(start_time=0.0)
        chunk = pipeline_types.PlaybackChunk(
            source_id=1,
            audio=np.zeros((4800, 2), dtype=np.float32),
            sample_rate=48000,
            timing=timing,
        )

        blocks = playback._playback_blocks(chunk)

        assert len(blocks) == 2
        first_block, first_timing = blocks[0]
        second_block, second_timing = blocks[1]
        assert first_block.shape == (2400, 2)
        assert second_block.shape == (2400, 2)
        assert first_timing is timing
        assert second_timing is None

    async def test_generation_worker_handles_save_false_without_concatenate_error(
        self,
    ) -> None:
        """Verify silence analysis does not crash when output saving is disabled."""
        engine = make_pipeline_engine()
        engine.backend = SimpleNamespace(
            generate_stream=lambda _model, **_kwargs: iter(
                [(np.full((8, 2), 0.1, dtype=np.float32), 48000, None)]
            )
        )
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None

        engine.text_queue.put(
            pipeline_types.SpeechRequest("hello", "hello", save=False)
        )
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch("celune.pipeline.generation.split_text", return_value=["hello"]),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ) as silent_mock,
            mock.patch("celune.pipeline.generation.write_celune_flac") as write_mock,
        ):
            await run_generation_worker(cast(Celune, engine))

        silent_mock.assert_called_once()
        write_mock.assert_not_called()
        assert engine.recently_saved is None

    async def test_generation_worker_accumulates_total_generated_speech_seconds(
        self,
    ) -> None:
        """Verify completed speech adds to the cumulative footer metric."""
        engine = make_pipeline_engine()
        engine.backend = SimpleNamespace(
            generate_stream=lambda _model, **_kwargs: iter(
                [(np.full((48000, 2), 0.1, dtype=np.float32), 48000, None)]
            )
        )
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None
        engine.total_generated_speech_seconds = 30.0

        engine.text_queue.put(
            pipeline_types.SpeechRequest("hello", "hello", save=False)
        )
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch("celune.pipeline.generation.split_text", return_value=["hello"]),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance",
                return_value=(False, 0),
            ),
            mock.patch("celune.pipeline.generation.write_celune_flac"),
        ):
            await run_generation_worker(cast(Celune, engine))

        assert engine.total_generated_speech_seconds == 31.0

    async def test_generation_worker_ignores_absolute_silence_without_retrying(
        self,
    ) -> None:
        """Verify absolute-silence chunks never enter playback or trigger retries."""
        engine = make_pipeline_engine()
        generate_stream = mock.Mock(
            side_effect=lambda _model, **_kwargs: iter(
                [(np.zeros((8, 2), dtype=np.float32), 48000, None)]
            )
        )

        engine.backend = SimpleNamespace(generate_stream=generate_stream)
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None

        engine.text_queue.put(
            pipeline_types.SpeechRequest("hello", "hello", save=False)
        )
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch("celune.pipeline.generation.split_text", return_value=["hello"]),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance", return_value=(True, 2)
            ),
            mock.patch(
                "celune.pipeline.generation.queue_playback_chunk"
            ) as queue_chunk,
        ):
            await run_generation_worker(cast(Celune, engine))

        assert generate_stream.call_count == 1
        queue_chunk.assert_not_called()
        retry_logs = [
            message
            for message, severity in engine.messages
            if severity == "warning" and "regenerating" in message
        ]
        assert retry_logs == []
        assert not any(
            "may be unexpectedly silent" in message
            for message, severity in engine.messages
            if severity == "warning"
        )
        assert engine.text_queue.empty()

    async def test_generation_worker_skips_requeue_once_silent_retry_limit_is_reached(
        self,
    ) -> None:
        """Verify capped silent requests are not put back into the queue."""
        engine = make_pipeline_engine()
        capped_request = pipeline_types.SpeechRequest(
            "hello",
            "hello",
            save=False,
            silent_retry_count=3,
        )
        generate_stream = mock.Mock(
            side_effect=lambda _model, **_kwargs: iter(
                [(np.full((8, 2), 0.0005, dtype=np.float32), 48000, None)]
            )
        )

        engine.backend = SimpleNamespace(generate_stream=generate_stream)
        engine.model_lock = threading.Lock()
        engine.model = mock.Mock()
        engine.language = "en"
        engine.chunk_size = 8
        engine.voice_prompt = None
        engine.current_voice = "balanced"
        engine.speed = 1.0
        engine.can_use_rubberband = False
        engine.reverb = SimpleNamespace(
            strength=0.0,
            reset=mock.Mock(),
            flush=mock.Mock(return_value=np.zeros((0, 2), dtype=np.float32)),
        )
        engine.queue_avail_callback = mock.Mock()
        engine.sentinel = PipelineStates.TERMINATE
        engine.exit_requested = False
        engine.dev = False
        engine.recently_saved = None
        engine.text_queue.put(capped_request)
        engine.text_queue.put(engine.sentinel)

        with (
            mock.patch("celune.pipeline.generation.split_text", return_value=["hello"]),
            mock.patch(
                "celune.pipeline.generation.is_silent_utterance", return_value=(True, 2)
            ),
        ):
            await run_generation_worker(cast(Celune, engine))

        assert generate_stream.call_count == 1
        assert any(
            "stayed silent after 3 retries" in message
            for message, severity in engine.messages
            if severity == "warning"
        )
        assert engine.text_queue.empty()
