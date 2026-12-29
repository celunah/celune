# SPDX-License-Identifier: Apache-2.0
"""Core Celune protocols and callback types."""

from __future__ import annotations

from typing import TYPE_CHECKING, Union, Optional, Protocol
from pathlib import Path
from collections.abc import Mapping, Callable, Iterator, Sequence

import torch
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import BatchEncoding, PreTrainedTokenizerBase

from .modes import BackendMode, OperationMode, OperationState
from .common import JSON, Config, JSONSerializable
from .aliases import LogLevel

if TYPE_CHECKING:
    import queue
    import threading

    import sounddevice as sd

    from ..api import CloudflaredQuickTunnel
    from ..rpc import DiscordPresence
    from .locks import ComponentLockOwner, ComponentBusyResult
    from .aliases import AudioChunks
    from ..audio.dsp import StreamingPedalboardReverb
    from ..audio.reference import PlaybackReferenceTap
    from ..constants import PipelineStates
    from ..glow.core import AudioRGBGlow
    from ..backends.vc import CeluneVCBackend
    from ..cedts.vpipe import VBackendPipe
    from ..backends.tts import BackendModel, CeluneBackend
    from ..persona.impl import PersonaClient
    from ..agent.routing import AgentInputRouter
    from ..agent.persona import PersonaAgentBridge
    from ..agent.runtime import (
        AgentTool,
        AgentRuntime,
        AgentToolSchema,
        AgentToolSelector,
    )
    from ..persona.memory import PersonaMemoryStore
    from ..persona.emotion import PersonaEmotionAnalyzer
    from ..core.concurrency import ComponentLockManager, PriorityInferenceScheduler
    from ..extensions.events import EventDispatcher
    from ..dataclasses.celune import (
        CeluneAudioState,
        CeluneModelState,
        CeluneVoiceState,
        CeluneBackendState,
        CeluneRuntimeState,
        CeluneCallbackState,
        CelunePipelineState,
        PersonaTurnInput,
    )
    from ..extensions.manager import CeluneExtensionManager
    from ..dataclasses.cevoice import CEVoicePersona
    from ..pipeline.sequencing import SpeechPipelineSequencer
    from ..dataclasses.pipeline import SpeechRequest, CaptionPlaybackState
    from .pipeline import AudioQueueItem


type GenerationKwarg = Union[torch.Tensor, int, bool, None]


class SupportsClose(Protocol):
    """Protocol for objects that can be closed."""

    def close(self) -> None:
        """Release any resources owned by the object."""
        raise NotImplementedError("protocol not defined")


class SupportsUnload(Protocol):
    """Protocol for objects that can unload their runtime state."""

    def unload(self) -> None:
        """Unload any optional runtime state owned by the object."""
        raise NotImplementedError("protocol not defined")


class Generative(Protocol):
    """Protocol for normalization-capable language models."""

    def generate(self, **kwargs: GenerationKwarg) -> torch.Tensor:
        """Generate token IDs from the provided model inputs.

        Args:
            **kwargs: Backend-specific generation keyword arguments.

        Returns:
            torch.Tensor: Generated token IDs.
        """
        raise NotImplementedError("protocol not defined")

    def device(self) -> Union[torch.device, str]:
        """Return the device used by the generative model."""
        raise NotImplementedError("protocol not defined")

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        """Iterate over the model parameters."""
        raise NotImplementedError("protocol not defined")


type ReleasableObject = Union[
    SupportsClose,
    SupportsUnload,
    PreTrainedModel,
    PreTrainedTokenizerBase,
]


class NormalizerTokenizer(Protocol):
    """Tokenizer behavior CeluneNorm uses during normalization."""

    unk_token_id: Optional[int]
    pad_token_id: Optional[int]
    eos_token_id: Optional[int]

    def convert_tokens_to_ids(self, tokens: str) -> Optional[int]:
        """Convert one token to its integer ID.

        Args:
            tokens: Token text to resolve into an integer ID.

        Returns:
            Optional[int]: The token ID, or ``None`` when it is unknown.
        """
        raise NotImplementedError("protocol not defined")

    def __call__(
        self,
        text: str,
        *,
        return_tensors: str,
        add_special_tokens: bool,
    ) -> BatchEncoding:
        """Tokenize text for model input."""
        raise NotImplementedError("protocol not defined")

    def decode(
        self,
        token_ids: torch.Tensor,
        *,
        skip_special_tokens: bool,
    ) -> Union[str, list[str]]:
        """Decode generated token IDs.

        Args:
            token_ids: Generated token IDs to decode.
            skip_special_tokens: Whether special tokens should be omitted.

        Returns:
            Union[str, list[str]]: Decoded text for one or more sequences.
        """
        raise NotImplementedError("protocol not defined")


class MessageCallback(Protocol):
    """Callback accepting a message, severity, and log-level threshold."""

    def __call__(
        self,
        msg: str,
        severity: str = "info",
        *,
        loglevel: LogLevel = "info",
    ) -> None:
        """Handle a message emitted by Celune."""
        raise NotImplementedError("protocol not defined")


class ToastCallback(Protocol):
    """Callback accepting a toast message, severity, and optional duration."""

    def __call__(
        self,
        msg: str,
        *,
        severity: str = "info",
        duration: Optional[float] = None,
    ) -> None:
        """Display one transient message in the active UI."""
        raise NotImplementedError("protocol not defined")


class InputStateCallback(Protocol):
    """Callback accepting an input lock state."""

    def __call__(self, locked: bool) -> None:
        """Handle input lock-state changes."""
        raise NotImplementedError("protocol not defined")


class VoiceLockStateCallback(Protocol):
    """Callback accepting a voice lock state."""

    def __call__(self, locked: bool) -> None:
        """Handle voice lock-state changes."""
        raise NotImplementedError("protocol not defined")


class ProgressCallback(Protocol):
    """Callback accepting progress and total values."""

    def __call__(self, progress: Optional[float], total: Optional[float]) -> None:
        """Handle a progress update emitted by Celune."""
        raise NotImplementedError("protocol not defined")


class ChunkCaptionProgressCallback(Protocol):
    """Callback accepting playback progress and an optional revealed-word count."""

    def __call__(
        self,
        progress: Optional[float],
        total: Optional[float],
        visible_words: Optional[int] = None,
    ) -> None:
        """Handle caption progress for chunk-aligned speech."""
        raise NotImplementedError("protocol not defined")


CaptionProgressCallback = Union[ProgressCallback, ChunkCaptionProgressCallback]


class CaptionCallback(Protocol):
    """Callback accepting the active speech caption, or ``None`` when finished."""

    def __call__(self, caption: Optional[str]) -> None:
        """Handle a speech caption lifecycle update."""
        raise NotImplementedError("protocol not defined")


type ErrorCallback = Callable[[str], None]
type IdleCallback = Callable[[], None]
type QueueAvailableCallback = Callable[[], None]
type VoiceChangedCallback = Callable[[str], None]
type TTSBackendRecipe = Union[str, type[CeluneBackend]]
type VCBackendRecipe = Union[str, type[CeluneVCBackend]]
type TTSBackendSpec = Union[TTSBackendRecipe, CeluneBackend]
type VCBackendSpec = Union[VCBackendRecipe, CeluneVCBackend]
type CoreBackendSpec = Union[TTSBackendSpec, VCBackendSpec]


class CeluneStateAccessors:
    """Typed runtime state contract implemented by ``Celune``."""

    log_callback: MessageCallback
    toast_callback: ToastCallback
    status_callback: MessageCallback
    error_callback: Callable[[str], None]
    idle_callback: Callable[[], None]
    queue_avail_callback: Callable[[], None]
    voice_changed_callback: Callable[[str], None]
    change_input_state_callback: InputStateCallback
    change_voice_lock_state_callback: VoiceLockStateCallback
    progress_callback: ProgressCallback
    caption_progress_callback: CaptionProgressCallback
    caption_callback: CaptionCallback
    config: Config
    _callbacks: CeluneCallbackState
    _backend_state: CeluneBackendState
    _model_state: CeluneModelState
    _voice_state: CeluneVoiceState
    _pipeline_state: CelunePipelineState
    _audio_state: CeluneAudioState
    playback_reference_tap: PlaybackReferenceTap
    _startup_log_buffer: list[tuple[str, str, LogLevel]]
    _startup_banner_emitted: bool
    _startup_log_sink: MessageCallback
    _startup_callback: Optional[Callable[[str], None]]
    _startup_environment_callback: Optional[Callable[[str], None]]
    _voice_reload_guard: threading.Lock
    _voice_reload_active: bool
    _agent_needle_error: Optional[str]
    _event_dispatcher: EventDispatcher
    _runtime_state: CeluneRuntimeState
    _runtime_preflight_done: bool
    operation_state: OperationState
    _api_tunnel: Optional[CloudflaredQuickTunnel]
    _reload_backend: Optional[Union[CeluneBackend, CeluneVCBackend]]
    _async_runtime_lock: threading.Lock
    agent_runtime: AgentRuntime
    backend_mode: BackendMode
    _backend_spec: Optional[TTSBackendRecipe]
    _backend_kwargs: dict[str, JSONSerializable]
    backend: Optional[CeluneBackend]
    tts_backend: str
    _right_backend_spec: Optional[TTSBackendRecipe]
    _right_backend_kwargs: dict[str, JSONSerializable]
    right_backend: Optional[CeluneBackend]
    backend_pipe: VBackendPipe
    _vc_backend_spec: Optional[VCBackendRecipe]
    vc_backend: Optional[CeluneVCBackend]
    voice_conversion_backend: str
    vc_f0_condition: bool
    mode: OperationMode
    input_mode: str
    chunk_size: int
    language: str
    log_level: LogLevel
    use_normalization: bool
    model: Optional[BackendModel]
    model_name: str
    llm: Optional[PreTrainedModel]
    tokenizer: Optional[PreTrainedTokenizerBase]
    _last_warmup_error: Optional[Exception]
    _normalizer_load_epoch: int
    current_voice: Optional[str]
    current_character: Optional[str]
    current_character_persona: Optional[CEVoicePersona]
    voice_bundle_is_default: bool
    persona_history: list[dict[str, str]]
    persona_session_summary: str
    persona_attachments: list[dict[str, str]]
    voices: tuple[str, ...]
    voice_prompt: Optional[str]
    text_queue: queue.Queue
    audio_queue: queue.Queue[AudioQueueItem]
    _playback_thread: Optional[threading.Thread]
    _generation_thread: Optional[threading.Thread]
    _api_thread: Optional[threading.Thread]
    _persona_thread: Optional[threading.Thread]
    persona_turn_generation: int
    persona_turn_lock: threading.Lock
    _wake_background_thread: Optional[threading.Thread]
    _wake_background_lock: threading.Lock
    _persona_queue: queue.Queue[PersonaTurnInput | str]
    _queue_lock: threading.Lock
    _utterance_force_stop: threading.Event
    _speech_generation: int
    speech_sequencer: SpeechPipelineSequencer
    backend_generation_locks: dict[str, threading.Lock]
    active_speech_requests: dict[int, SpeechRequest]
    _active_speech_request_id: Optional[str]
    _playback_generation: int
    _next_playback_source_id: int
    _playback_source_statuses: dict[int, str]
    _speech_status_restore: dict[int, str]
    _maintain_status_after_playback: bool
    _playback_source_meta: dict[int, dict[str, Union[str, int, float]]]
    _playback_caption_states: dict[int, CaptionPlaybackState]
    _caption_source_id: Optional[int]
    discord_presence: Optional[DiscordPresence]
    playback_chunk_last_queued_at: dict[int, float]
    _playback_trace_last_logged_at: float
    _playback_progress_last_emit_at: float
    _playback_progress_last_source_id: int
    _model_ready: threading.Event
    _playback_done: threading.Event
    _say_lock: threading.Lock
    _wake_lock: threading.Lock
    _model_lock: threading.RLock
    _inference_scheduler: PriorityInferenceScheduler
    _component_locks: ComponentLockManager
    _pipeline_lock_owner: Optional[ComponentLockOwner]
    _last_component_busy: Optional[ComponentBusyResult]
    _exit_requested: bool
    _stream: Optional[sd.OutputStream]
    _current_sr: Optional[int]
    _audio_test_route: Optional[tuple[int, int]]
    _audio_unavailable: bool
    can_use_rubberband: bool
    speed: float

    @property
    def smart_buffer_generation_speed(self) -> Optional[float]:
        """Return the legacy alias for the left-slot estimate."""
        return self.smart_buffer_generation_speeds.get("left")

    @smart_buffer_generation_speed.setter
    def smart_buffer_generation_speed(self, value: Optional[float]) -> None:
        """Update the left-slot estimate through its canonical per-slot map."""
        if value is None:
            self.smart_buffer_generation_speeds.pop("left", None)
        else:
            self.smart_buffer_generation_speeds["left"] = value

    smart_buffer_generation_speeds: dict[str, float]
    smart_buffer_target_seconds: float
    playback_buffer_seconds: float
    playback_contention_level: float
    playback_underflows: int
    playback_queue_wait_seconds: float
    playback_generation_gap_seconds: float
    playback_writer_wait_seconds: float
    playback_writer_gap_seconds: float
    playback_writer_write_seconds: float
    playback_rebuffer_wait_seconds: float
    total_generated_speech_seconds: float
    historical_generated_speech_seconds: float
    reverb: StreamingPedalboardReverb
    recently_saved: Optional[str]
    kept_sfx_audio: Optional[AudioChunks]
    regenerate: bool
    locked: bool
    loaded: bool
    _reload_pending: bool
    sleeping: bool
    _last_flavor: Optional[str]
    _ready_announced: bool
    _closed: bool
    is_in_tutorial: bool
    extension_manager: Optional[CeluneExtensionManager]
    glow: Optional[AudioRGBGlow]
    vision: Optional[PersonaClient]
    persona_emotion_analyzer: Optional[PersonaEmotionAnalyzer]
    persona_memory_store: Optional[PersonaMemoryStore]
    persona_ready: bool
    persona_loading: bool
    test_finished: bool
    test_result: Optional[JSON]
    _persona_load_thread: Optional[threading.Thread]
    _active_speech_generation: Optional[int]
    _webui_callbacks_wrapped: bool
    stream: Optional[sd.OutputStream]
    say_lock: threading.Lock
    utterance_force_stop: threading.Event
    queue_lock: threading.Lock
    force_stop_marker: PipelineStates
    playback_done: threading.Event
    model_ready: threading.Event
    utterance_done: PipelineStates
    sentinel: PipelineStates
    generation_thread: Optional[threading.Thread]
    playback_thread: Optional[threading.Thread]
    exit_requested: bool
    model_lock: threading.RLock
    component_locks: ComponentLockManager
    last_component_busy: Optional[ComponentBusyResult]
    audio_unavailable: bool
    current_sr: Optional[int]
    _agent_tools: tuple[AgentTool, ...]
    _agent_tool_schemas: Mapping[str, AgentToolSchema]
    _agent_router: AgentInputRouter
    _agent_persona_bridge: PersonaAgentBridge
    _agent_needle_selector: Optional[AgentToolSelector]

    @property
    def cur_state(self) -> str:
        """Return the current runtime-state label."""
        raise NotImplementedError("typing surface only")

    @cur_state.setter
    def cur_state(self, value: str) -> None:
        """Store the current runtime-state label.

        Args:
            value: The runtime-state label to store.

        """
        raise NotImplementedError("typing surface only")

    @property
    def persona_queue(self) -> queue.Queue[PersonaTurnInput | str]:
        """Return the queue receiving Persona input text.

        Returns:
            queue.Queue[PersonaTurnInput | str]: Celune's current Persona queue.
        """
        return self._persona_queue

    @property
    def speech_generation(self) -> int:
        """Return the current speech-generation counter.

        Returns:
            int: Celune's current speech-generation counter.
        """
        return self._speech_generation

    @property
    def persona_thread(self) -> threading.Thread | None:
        """Property for Celune's current Persona thread."""
        return self._persona_thread

    @property
    def model_lock(self) -> threading.RLock:
        """Property for Celune's model lock."""
        return self._model_lock

    @property
    def reload_pending(self) -> bool:
        """Property for Celune's pending reload flag."""
        return self._reload_pending

    @property
    def inference_scheduler(self) -> PriorityInferenceScheduler:
        """Property for Celune's inference scheduler."""
        return self._inference_scheduler

    @property
    def persona_recording_active(self) -> bool:
        """Return whether Celune owns an active Persona microphone stream."""
        raise NotImplementedError("typing surface only")

    @property
    def persona_recording_stopping(self) -> bool:
        """Return whether final Persona transcription has been queued."""
        raise NotImplementedError("typing surface only")

    def start_persona_recording(
        self,
        *,
        on_partial: Optional[Callable[[str], None]] = None,
        on_complete: Optional[Callable[[str, Optional[Exception]], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_stopping: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Start engine-owned Persona recording."""
        raise NotImplementedError("typing surface only")

    def stop_persona_recording(self) -> bool:
        """Queue final transcription for active Persona recording."""
        raise NotImplementedError("typing surface only")

    def cancel_persona_recording(self) -> None:
        """Discard active Persona recording during lifecycle teardown."""
        raise NotImplementedError("typing surface only")

    @property
    def voice_session_state(self) -> str:
        """Return the wake listener's current lifecycle state."""
        raise NotImplementedError("typing surface only")

    @property
    def voice_session_active(self) -> bool:
        """Return whether the engine owns a starting or running wake listener."""
        raise NotImplementedError("typing surface only")

    def start_voice_session(
        self,
        *,
        wake_word: Optional[str] = None,
        prefixes: Sequence[str] = ("hey", "alright"),
        on_partial: Optional[Callable[[str], None]] = None,
        on_complete: Optional[Callable[[str, Optional[Exception]], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_state: Optional[Callable[[str], None]] = None,
    ) -> bool:
        """Start wake-activated Persona voice interaction.

        An omitted wake word uses the selected CECHAR identity name, or ``Cel``
        when no usable name is available. Whisper's first-turn spelling hint
        prefers the non-empty `preferred_alias` metadata, falling back to the
        full identity name without changing the wake word.
        """
        raise NotImplementedError("typing surface only")

    def stop_voice_session(self) -> bool:
        """Gracefully stop the wake listener and finalize current speech."""
        raise NotImplementedError("typing surface only")

    def cancel_voice_session(self) -> None:
        """Discard active voice-session audio during lifecycle teardown."""
        raise NotImplementedError("typing surface only")

    @property
    def active_speech_request_id(self) -> Optional[str]:
        """Return the identifier for the active speech request, if any."""
        return self._active_speech_request_id

    @property
    def caption_source_id(self) -> Optional[int]:
        """Return the playback source currently driving captions, if any."""
        return self._caption_source_id


class BundleWithPath(Protocol):
    """Protocol for bundle-like objects that expose a path."""

    @property
    def path(self) -> Union[str, Path]:
        """Return the bundle path."""
