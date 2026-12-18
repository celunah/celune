# SPDX-License-Identifier: Apache-2.0
"""Tests for global operation modes and Persona capabilities."""

from typing import cast
from unittest import mock
from types import SimpleNamespace

import pytest

from celune.typing.common import Config
from celune.celune import agent_task_config
from celune.persona.runtime import PersonaBackend
from celune.persona.capabilities import PersonaCapabilities
from celune.agent import AgentOutput, agent_mode_enabled
from celune.persona.impl import persona_enabled, persona_context_size
from celune.modes import (
    resolve_audition_return_mode,
    resolve_operation_mode,
    resolve_workspace,
    has_explicit_operation_mode,
)
from celune.typing.persona import PersonaModel, PersonaProcessor, PersonaTokenizer


class TestOperationMode:
    """Verify global modes provide the requested feature gates."""

    def test_operation_modes_are_resolved_directly(self) -> None:
        """Verify the active global modes include the production agent mode."""
        assert resolve_operation_mode({"mode": "performance"}) == "performance"
        assert resolve_operation_mode({"mode": "converse"}) == "converse"
        assert resolve_operation_mode({"mode": "agent"}) == "agent"

    def test_legacy_speak_mode_resolves_to_performance(self) -> None:
        """Keep existing configs using the former speak mode operational."""
        assert resolve_operation_mode({"mode": "speak"}) == "performance"
        assert has_explicit_operation_mode({"mode": "speak"})

    def test_legacy_input_mode_does_not_change_global_mode(self) -> None:
        """Verify legacy input-mode values remain compatible with the new switch."""
        assert resolve_operation_mode({"mode": "voice_conversion"}) == "converse"

    def test_audition_is_a_workspace_over_a_configured_operation_mode(self) -> None:
        """Resolve Audition separately while preserving its underlying mode."""
        config: Config = {
            "mode": "audition",
            "audition": {"return_mode": "agent"},
        }

        assert resolve_workspace(config) == "audition"
        assert resolve_workspace({"mode": "converse"}) == "speech"
        assert resolve_audition_return_mode(config) == "agent"
        assert resolve_operation_mode(config) == "agent"
        assert resolve_audition_return_mode(config, current_mode="converse") == (
            "converse"
        )
        assert resolve_operation_mode({"mode": "audition"}) == "performance"

    def test_audition_rejects_non_operation_return_modes(self) -> None:
        """Keep the Audition return mode inside the engine's existing mode set."""
        with pytest.raises(ValueError, match="unknown Celune Audition return mode"):
            resolve_operation_mode(
                {"mode": "audition", "audition": {"return_mode": "tts"}}
            )

    def test_vram_presets_gate_persona_and_agent_features(self) -> None:
        """Verify Persona and standard agent mode require the high VRAM tier."""
        speak_config: Config = {
            "mode": "performance",
            "vram": "high",
            "persona": {"enabled": True},
        }
        converse_config: Config = {
            "mode": "converse",
            "vram": "high",
            "persona": {"enabled": False},
        }
        converse_low_config: Config = {"mode": "converse", "vram": "medium"}
        agent_high_config: Config = {"mode": "agent", "vram": "high"}
        agent_xhigh_config: Config = {"mode": "agent", "vram": "xhigh"}

        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            assert not persona_enabled(speak_config)
            assert persona_enabled(converse_config)
            assert not persona_enabled(converse_low_config)
            assert persona_enabled(agent_high_config)
            assert persona_enabled(agent_xhigh_config)
            assert agent_mode_enabled(agent_high_config)
            assert agent_mode_enabled(agent_xhigh_config)
            smart_agent_config: Config = {
                "mode": "agent",
                "vram": "high",
                "persona": {"model_id": "Qwen/Qwen3-VL-8B-Instruct"},
            }
            assert not agent_mode_enabled(smart_agent_config)
            assert not persona_enabled(smart_agent_config)
            assert not agent_mode_enabled({"mode": "converse"})

    def test_persona_and_agent_context_sizes_are_capped(self) -> None:
        """Verify configured context values cannot exceed the VRAM policy caps."""
        assert persona_context_size({"persona": {"context_size": 8192}}) == 2048
        assert persona_context_size({}) == 2048
        assert (
            agent_task_config({"agent": {"context_size": 32768}}).context_size == 8192
        )
        assert agent_task_config({}).context_size == 8192

    def test_agent_compaction_uses_the_shared_persona_setting(self) -> None:
        """Use Persona's compaction percentage for agent context pressure."""
        config: Config = {
            "persona": {"compact_at": 40},
            "agent": {"compact_at": 25},
        }

        assert agent_task_config(config).compact_at == 40
        assert agent_task_config(config).context_compaction_threshold == 3276


class TestPersonaCapabilities:
    """Verify Persona capability declarations are explicit and architecture-aware."""

    def test_unloaded_backend_is_text_only(self) -> None:
        """Verify text remains available while optional capabilities are disabled."""
        capabilities = PersonaBackend().capabilities()

        assert capabilities == PersonaCapabilities(
            text=True,
            vision=False,
            image_uploads=False,
            emotion_probes=False,
        )

    def test_loaded_vlm_reports_multimodal_and_emotion_capabilities(self) -> None:
        """Verify a compatible loaded VLM reports its supported features."""
        backend = PersonaBackend()
        backend.model = cast(
            PersonaModel,
            SimpleNamespace(config=SimpleNamespace(hidden_size=16)),
        )
        backend.tokenizer = cast(PersonaTokenizer, SimpleNamespace())
        backend.processor = cast(PersonaProcessor, SimpleNamespace())
        backend.supports_vision = True
        backend.supports_emotion_probes = True

        capabilities = backend.capabilities()

        assert capabilities.text
        assert capabilities.vision
        assert capabilities.image_uploads
        assert capabilities.emotion_probes

    def test_agent_output_contract_has_stable_response_shape(self) -> None:
        """Verify the future agent output contract matches the public schema."""
        output: AgentOutput = {
            "tool_call": None,
            "response": "placeholder",
            "end": True,
            "paused": False,
        }

        assert set(output) == {"tool_call", "response", "end", "paused"}
