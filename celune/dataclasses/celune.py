# SPDX-License-Identifier: Apache-2.0
"""Grouped Celune runtime state containers and property specs."""

from __future__ import annotations

import queue
import threading
from typing import TYPE_CHECKING, Union, Optional
from dataclasses import field, dataclass

import sounddevice as sd
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from ..glow.core import AudioRGBGlow
from ..config import Config
from .cevoice import CEVoicePersona
from .pipeline import SpeechRequest, CaptionPlaybackState
from ..audio.dsp import StreamingPedalboardReverb
from ..audio.reference import PlaybackReferenceTap
from ..constants import PipelineStates
from .properties import ConstantPropertySpec, ForwardedPropertySpec
from ..backends.vc import CeluneVCBackend
from ..cedts.vpipe import VBackendPipe
from ..backends.tts import CeluneBackend
from ..persona.impl import PersonaClient
from ..typing.locks import ComponentLockOwner, ComponentBusyResult
from ..typing.modes import BackendMode, OperationState
from ..typing.celune import (
    IdleCallback,
    ErrorCallback,
    ToastCallback,
    CaptionCallback,
    MessageCallback,
    VCBackendRecipe,
    ProgressCallback,
    TTSBackendRecipe,
    InputStateCallback,
    VoiceChangedCallback,
    QueueAvailableCallback,
    VoiceLockStateCallback,
    CaptionProgressCallback,
)
from ..typing.common import JSON, JSONSerializable
from ..typing.pipeline import AudioQueueItem
from ..typing.aliases import LogLevel, AudioChunks
from ..typing.backends import BackendModel
from ..core.concurrency import ComponentLockManager, PriorityInferenceScheduler
from ..extensions.manager import CeluneExtensionManager
from ..pipeline.sequencing import SpeechPipelineSequencer

if TYPE_CHECKING:
    from ..audio.recording import PersonaRecorder
    from ..audio.session import VoiceSession
    from ..pipeline.capture import SpeechCapture


@dataclass
class CeluneCallbackState:
    """Callbacks Celune uses to report state outward."""

    log_callback: MessageCallback
    toast_callback: ToastCallback
    status_callback: MessageCallback
    error_callback: ErrorCallback
    idle_callback: IdleCallback
    queue_avail_callback: QueueAvailableCallback
    voice_changed_callback: VoiceChangedCallback
    change_input_state_callback: InputStateCallback
    change_voice_lock_state_callback: VoiceLockStateCallback
    progress_callback: ProgressCallback
    caption_progress_callback: CaptionProgressCallback
    caption_callback: CaptionCallback


@dataclass
class CeluneBackendState:
    """Backend selection and configuration state."""

    config: Config
    backend_spec: Optional[TTSBackendRecipe] = None
    backend_kwargs: dict[str, JSONSerializable] = field(default_factory=dict)
    backend: Optional[CeluneBackend] = None
    tts_backend: str = ""
    right_backend_spec: Optional[TTSBackendRecipe] = None
    right_backend_kwargs: dict[str, JSONSerializable] = field(default_factory=dict)
    right_backend: Optional[CeluneBackend] = None
    backend_pipe: VBackendPipe = field(default_factory=VBackendPipe)
    vc_backend_spec: Optional[VCBackendRecipe] = None
    vc_backend: Optional[CeluneVCBackend] = None
    voice_conversion_backend: str = ""
    vc_f0_condition: bool = False
    input_mode: str = "text_to_speech"
    chunk_size: int = 0
    language: str = "Auto"
    log_level: LogLevel = "info"
    use_normalization: bool = False


@dataclass
class CeluneModelState:
    """Loaded TTS and normalizer model state."""

    model: Optional[BackendModel] = None
    model_name: str = ""
    llm: Optional[PreTrainedModel] = None
    tokenizer: Optional[PreTrainedTokenizerBase] = None
    last_warmup_error: Optional[Exception] = None
    normalizer_load_epoch: int = 0


@dataclass
class CeluneVoiceState:
    """Voice and character-related state."""

    current_voice: Optional[str] = None
    current_character: Optional[str] = None
    current_character_persona: Optional[CEVoicePersona] = None
    voice_bundle_is_default: bool = True
    persona_history: list[dict[str, str]] = field(default_factory=list)
    persona_session_summary: str = ""
    persona_attachments: list[dict[str, str]] = field(default_factory=list)
    voices: tuple[str, ...] = ()
    voice_prompt: Optional[str] = None


@dataclass(frozen=True)
class PersonaTurnInput:
    """One queued Persona input tied to its generation and optional API capture."""

    text: str
    generation: int
    speech_capture: Optional[SpeechCapture] = None


@dataclass
class CelunePipelineState:
    """Queues, worker threads, locks, and playback coordination."""

    text_queue: queue.Queue = field(default_factory=queue.Queue)
    audio_queue: queue.Queue[AudioQueueItem] = field(default_factory=queue.Queue)
    playback_thread: Optional[threading.Thread] = None
    generation_thread: Optional[threading.Thread] = None
    api_thread: Optional[threading.Thread] = None
    persona_thread: Optional[threading.Thread] = None
    persona_turn_generation: int = 0
    persona_turn_lock: threading.Lock = field(default_factory=threading.Lock)
    wake_background_thread: Optional[threading.Thread] = None
    wake_background_lock: threading.Lock = field(default_factory=threading.Lock)
    persona_queue: queue.Queue[PersonaTurnInput | str] = field(
        default_factory=lambda: queue.Queue(maxsize=4)
    )
    queue_lock: threading.Lock = field(default_factory=threading.Lock)
    utterance_force_stop: threading.Event = field(default_factory=threading.Event)
    speech_generation: int = 0
    speech_sequencer: SpeechPipelineSequencer = field(
        default_factory=SpeechPipelineSequencer
    )
    backend_generation_locks: dict[str, threading.Lock] = field(
        default_factory=lambda: {
            "left": threading.Lock(),
            "right": threading.Lock(),
        }
    )
    active_speech_requests: dict[int, SpeechRequest] = field(default_factory=dict)
    playback_generation: int = 0
    next_playback_source_id: int = 0
    playback_source_statuses: dict[int, str] = field(default_factory=dict)
    playback_source_meta: dict[int, dict[str, Union[str, int, float]]] = field(
        default_factory=dict
    )
    playback_caption_states: dict[int, CaptionPlaybackState] = field(
        default_factory=dict
    )
    caption_source_id: Optional[int] = None
    playback_chunk_last_queued_at: dict[int, float] = field(default_factory=dict)
    playback_trace_last_logged_at: float = 0.0
    playback_progress_last_emit_at: float = 0.0
    playback_progress_last_source_id: int = 0
    model_ready: threading.Event = field(default_factory=threading.Event)
    playback_done: threading.Event = field(default_factory=threading.Event)
    say_lock: threading.Lock = field(default_factory=threading.Lock)
    wake_lock: threading.Lock = field(default_factory=threading.Lock)
    model_lock: threading.RLock = field(default_factory=threading.RLock)
    component_locks: ComponentLockManager = field(default_factory=ComponentLockManager)
    inference_scheduler: PriorityInferenceScheduler = field(
        default_factory=PriorityInferenceScheduler
    )
    pipeline_lock_owner: Optional[ComponentLockOwner] = None
    last_component_busy: Optional[ComponentBusyResult] = None
    exit_requested: bool = False
    active_speech_request_id: Optional[str] = None


@dataclass
class CeluneAudioState:
    """Audio output and effect-related state."""

    stream: Optional[sd.OutputStream] = None
    current_sr: Optional[int] = None
    audio_test_route: Optional[tuple[int, int]] = None
    stream_lock: threading.RLock = field(default_factory=threading.RLock)
    playback_reference_tap: PlaybackReferenceTap = field(
        default_factory=PlaybackReferenceTap
    )
    persona_recorder_lock: threading.Lock = field(default_factory=threading.Lock)
    persona_recorder: Optional[PersonaRecorder] = None
    voice_session_lock: threading.Lock = field(default_factory=threading.Lock)
    voice_session: Optional[VoiceSession] = None
    audio_unavailable: bool = False
    can_use_rubberband: bool = True
    speed: float = 1.0
    smart_buffer_generation_speeds: dict[str, float] = field(default_factory=dict)
    smart_buffer_target_seconds: float = 0.0
    playback_buffer_seconds: float = 0.0
    playback_contention_level: float = 0.0
    playback_underflows: int = 0
    playback_queue_wait_seconds: float = 0.0
    playback_generation_gap_seconds: float = 0.0
    playback_writer_wait_seconds: float = 0.0
    playback_writer_gap_seconds: float = 0.0
    playback_writer_write_seconds: float = 0.0
    playback_rebuffer_wait_seconds: float = 0.0
    total_generated_speech_seconds: float = 0.0
    historical_generated_speech_seconds: float = 0.0
    reverb: StreamingPedalboardReverb = field(default_factory=StreamingPedalboardReverb)
    recently_saved: Optional[str] = None
    kept_sfx_audio: Optional[AudioChunks] = None


@dataclass
class CeluneRuntimeState:
    """Top-level lifecycle and runtime integration state."""

    operation_state: OperationState = OperationState.NORMAL
    closed: bool = False
    backend_mode: BackendMode = "normal"
    regenerate: bool = False
    locked: bool = True
    loaded: bool = False
    reload_pending: bool = False
    reload_backend: Optional[Union[CeluneBackend, CeluneVCBackend]] = None
    sleeping: bool = False
    last_flavor: Optional[str] = None
    ready_announced: bool = False
    cur_state: str = "init"
    is_in_tutorial: bool = False
    extension_manager: Optional[CeluneExtensionManager] = None
    glow: Optional[AudioRGBGlow] = None
    vision: Optional[PersonaClient] = None
    persona_ready: bool = False
    persona_loading: bool = False
    persona_load_thread: Optional[threading.Thread] = None
    test_finished: bool = False
    test_result: Optional[JSON] = None


CELUNE_FORWARDED_PROPERTIES = (
    ForwardedPropertySpec(
        "log_callback", "_callbacks", "log_callback", reject_duplicate=True
    ),
    ForwardedPropertySpec(
        "toast_callback", "_callbacks", "toast_callback", reject_duplicate=True
    ),
    ForwardedPropertySpec(
        "status_callback", "_callbacks", "status_callback", reject_duplicate=True
    ),
    ForwardedPropertySpec(
        "error_callback", "_callbacks", "error_callback", reject_duplicate=True
    ),
    ForwardedPropertySpec(
        "idle_callback", "_callbacks", "idle_callback", reject_duplicate=True
    ),
    ForwardedPropertySpec(
        "queue_avail_callback",
        "_callbacks",
        "queue_avail_callback",
        reject_duplicate=True,
    ),
    ForwardedPropertySpec(
        "voice_changed_callback",
        "_callbacks",
        "voice_changed_callback",
        reject_duplicate=True,
    ),
    ForwardedPropertySpec(
        "change_input_state_callback",
        "_callbacks",
        "change_input_state_callback",
        reject_duplicate=True,
    ),
    ForwardedPropertySpec(
        "change_voice_lock_state_callback",
        "_callbacks",
        "change_voice_lock_state_callback",
        reject_duplicate=True,
    ),
    ForwardedPropertySpec(
        "progress_callback",
        "_callbacks",
        "progress_callback",
        reject_duplicate=True,
    ),
    ForwardedPropertySpec(
        "caption_progress_callback",
        "_callbacks",
        "caption_progress_callback",
        reject_duplicate=True,
    ),
    ForwardedPropertySpec(
        "caption_callback",
        "_callbacks",
        "caption_callback",
        reject_duplicate=True,
    ),
    ForwardedPropertySpec("config", "_backend_state", "config"),
    ForwardedPropertySpec("_backend_spec", "_backend_state", "backend_spec"),
    ForwardedPropertySpec("_backend_kwargs", "_backend_state", "backend_kwargs"),
    ForwardedPropertySpec("backend", "_backend_state", "backend"),
    ForwardedPropertySpec("tts_backend", "_backend_state", "tts_backend"),
    ForwardedPropertySpec(
        "_right_backend_spec", "_backend_state", "right_backend_spec"
    ),
    ForwardedPropertySpec(
        "_right_backend_kwargs", "_backend_state", "right_backend_kwargs"
    ),
    ForwardedPropertySpec("right_backend", "_backend_state", "right_backend"),
    ForwardedPropertySpec(
        "backend_pipe", "_backend_state", "backend_pipe", read_only=True
    ),
    ForwardedPropertySpec("_vc_backend_spec", "_backend_state", "vc_backend_spec"),
    ForwardedPropertySpec("vc_backend", "_backend_state", "vc_backend"),
    ForwardedPropertySpec(
        "voice_conversion_backend",
        "_backend_state",
        "voice_conversion_backend",
    ),
    ForwardedPropertySpec("vc_f0_condition", "_backend_state", "vc_f0_condition"),
    ForwardedPropertySpec("input_mode", "_backend_state", "input_mode"),
    ForwardedPropertySpec("chunk_size", "_backend_state", "chunk_size"),
    ForwardedPropertySpec("language", "_backend_state", "language"),
    ForwardedPropertySpec("log_level", "_backend_state", "log_level"),
    ForwardedPropertySpec("use_normalization", "_backend_state", "use_normalization"),
    ForwardedPropertySpec("model", "_model_state", "model"),
    ForwardedPropertySpec("model_name", "_model_state", "model_name"),
    ForwardedPropertySpec("llm", "_model_state", "llm"),
    ForwardedPropertySpec("tokenizer", "_model_state", "tokenizer"),
    ForwardedPropertySpec("_last_warmup_error", "_model_state", "last_warmup_error"),
    ForwardedPropertySpec(
        "_normalizer_load_epoch",
        "_model_state",
        "normalizer_load_epoch",
    ),
    ForwardedPropertySpec("current_voice", "_voice_state", "current_voice"),
    ForwardedPropertySpec("current_character", "_voice_state", "current_character"),
    ForwardedPropertySpec(
        "current_character_persona",
        "_voice_state",
        "current_character_persona",
    ),
    ForwardedPropertySpec(
        "voice_bundle_is_default",
        "_voice_state",
        "voice_bundle_is_default",
    ),
    ForwardedPropertySpec("persona_history", "_voice_state", "persona_history"),
    ForwardedPropertySpec(
        "persona_session_summary",
        "_voice_state",
        "persona_session_summary",
    ),
    ForwardedPropertySpec("persona_attachments", "_voice_state", "persona_attachments"),
    ForwardedPropertySpec("voices", "_voice_state", "voices"),
    ForwardedPropertySpec("voice_prompt", "_voice_state", "voice_prompt"),
    ForwardedPropertySpec("text_queue", "_pipeline_state", "text_queue"),
    ForwardedPropertySpec("audio_queue", "_pipeline_state", "audio_queue"),
    ForwardedPropertySpec("_playback_thread", "_pipeline_state", "playback_thread"),
    ForwardedPropertySpec("_generation_thread", "_pipeline_state", "generation_thread"),
    ForwardedPropertySpec("_api_thread", "_pipeline_state", "api_thread"),
    ForwardedPropertySpec("_persona_thread", "_pipeline_state", "persona_thread"),
    ForwardedPropertySpec(
        "persona_turn_generation",
        "_pipeline_state",
        "persona_turn_generation",
    ),
    ForwardedPropertySpec(
        "persona_turn_lock",
        "_pipeline_state",
        "persona_turn_lock",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "_wake_background_thread",
        "_pipeline_state",
        "wake_background_thread",
    ),
    ForwardedPropertySpec(
        "_wake_background_lock",
        "_pipeline_state",
        "wake_background_lock",
        read_only=True,
    ),
    ForwardedPropertySpec("_persona_queue", "_pipeline_state", "persona_queue"),
    ForwardedPropertySpec("_queue_lock", "_pipeline_state", "queue_lock"),
    ForwardedPropertySpec(
        "_utterance_force_stop",
        "_pipeline_state",
        "utterance_force_stop",
    ),
    ForwardedPropertySpec("_speech_generation", "_pipeline_state", "speech_generation"),
    ForwardedPropertySpec("speech_sequencer", "_pipeline_state", "speech_sequencer"),
    ForwardedPropertySpec(
        "backend_generation_locks",
        "_pipeline_state",
        "backend_generation_locks",
    ),
    ForwardedPropertySpec(
        "active_speech_requests",
        "_pipeline_state",
        "active_speech_requests",
    ),
    ForwardedPropertySpec(
        "_active_speech_request_id",
        "_pipeline_state",
        "active_speech_request_id",
    ),
    ForwardedPropertySpec(
        "_playback_generation", "_pipeline_state", "playback_generation"
    ),
    ForwardedPropertySpec(
        "next_playback_source_id",
        "_pipeline_state",
        "next_playback_source_id",
    ),
    ForwardedPropertySpec(
        "playback_source_statuses",
        "_pipeline_state",
        "playback_source_statuses",
    ),
    ForwardedPropertySpec(
        "playback_source_meta", "_pipeline_state", "playback_source_meta"
    ),
    ForwardedPropertySpec(
        "playback_caption_states", "_pipeline_state", "playback_caption_states"
    ),
    ForwardedPropertySpec("_caption_source_id", "_pipeline_state", "caption_source_id"),
    ForwardedPropertySpec(
        "playback_chunk_last_queued_at",
        "_pipeline_state",
        "playback_chunk_last_queued_at",
    ),
    ForwardedPropertySpec(
        "_playback_trace_last_logged_at",
        "_pipeline_state",
        "playback_trace_last_logged_at",
    ),
    ForwardedPropertySpec(
        "_playback_progress_last_emit_at",
        "_pipeline_state",
        "playback_progress_last_emit_at",
    ),
    ForwardedPropertySpec(
        "_playback_progress_last_source_id",
        "_pipeline_state",
        "playback_progress_last_source_id",
    ),
    ForwardedPropertySpec("_model_ready", "_pipeline_state", "model_ready"),
    ForwardedPropertySpec("_playback_done", "_pipeline_state", "playback_done"),
    ForwardedPropertySpec("_say_lock", "_pipeline_state", "say_lock"),
    ForwardedPropertySpec("_wake_lock", "_pipeline_state", "wake_lock"),
    ForwardedPropertySpec("_model_lock", "_pipeline_state", "model_lock"),
    ForwardedPropertySpec(
        "_inference_scheduler",
        "_pipeline_state",
        "inference_scheduler",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "_component_locks",
        "_pipeline_state",
        "component_locks",
    ),
    ForwardedPropertySpec(
        "_pipeline_lock_owner",
        "_pipeline_state",
        "pipeline_lock_owner",
    ),
    ForwardedPropertySpec(
        "_last_component_busy",
        "_pipeline_state",
        "last_component_busy",
    ),
    ForwardedPropertySpec("_exit_requested", "_pipeline_state", "exit_requested"),
    ForwardedPropertySpec("_stream", "_audio_state", "stream"),
    ForwardedPropertySpec("_current_sr", "_audio_state", "current_sr"),
    ForwardedPropertySpec("_audio_test_route", "_audio_state", "audio_test_route"),
    ForwardedPropertySpec("_audio_unavailable", "_audio_state", "audio_unavailable"),
    ForwardedPropertySpec("can_use_rubberband", "_audio_state", "can_use_rubberband"),
    ForwardedPropertySpec("speed", "_audio_state", "speed"),
    ForwardedPropertySpec(
        "smart_buffer_generation_speeds",
        "_audio_state",
        "smart_buffer_generation_speeds",
    ),
    ForwardedPropertySpec(
        "smart_buffer_target_seconds",
        "_audio_state",
        "smart_buffer_target_seconds",
    ),
    ForwardedPropertySpec(
        "playback_buffer_seconds",
        "_audio_state",
        "playback_buffer_seconds",
    ),
    ForwardedPropertySpec(
        "playback_contention_level",
        "_audio_state",
        "playback_contention_level",
    ),
    ForwardedPropertySpec(
        "playback_underflows",
        "_audio_state",
        "playback_underflows",
    ),
    ForwardedPropertySpec(
        "playback_queue_wait_seconds",
        "_audio_state",
        "playback_queue_wait_seconds",
    ),
    ForwardedPropertySpec(
        "playback_generation_gap_seconds",
        "_audio_state",
        "playback_generation_gap_seconds",
    ),
    ForwardedPropertySpec(
        "playback_writer_wait_seconds",
        "_audio_state",
        "playback_writer_wait_seconds",
    ),
    ForwardedPropertySpec(
        "playback_writer_gap_seconds",
        "_audio_state",
        "playback_writer_gap_seconds",
    ),
    ForwardedPropertySpec(
        "playback_writer_write_seconds",
        "_audio_state",
        "playback_writer_write_seconds",
    ),
    ForwardedPropertySpec(
        "playback_rebuffer_wait_seconds",
        "_audio_state",
        "playback_rebuffer_wait_seconds",
    ),
    ForwardedPropertySpec(
        "total_generated_speech_seconds",
        "_audio_state",
        "total_generated_speech_seconds",
    ),
    ForwardedPropertySpec(
        "historical_generated_speech_seconds",
        "_audio_state",
        "historical_generated_speech_seconds",
    ),
    ForwardedPropertySpec("reverb", "_audio_state", "reverb"),
    ForwardedPropertySpec("recently_saved", "_audio_state", "recently_saved"),
    ForwardedPropertySpec("kept_sfx_audio", "_audio_state", "kept_sfx_audio"),
    ForwardedPropertySpec("regenerate", "_runtime_state", "regenerate"),
    ForwardedPropertySpec("backend_mode", "_runtime_state", "backend_mode"),
    ForwardedPropertySpec("operation_state", "_runtime_state", "operation_state"),
    ForwardedPropertySpec("locked", "_runtime_state", "locked"),
    ForwardedPropertySpec("loaded", "_runtime_state", "loaded"),
    ForwardedPropertySpec("sleeping", "_runtime_state", "sleeping"),
    ForwardedPropertySpec("_last_flavor", "_runtime_state", "last_flavor"),
    ForwardedPropertySpec("_ready_announced", "_runtime_state", "ready_announced"),
    ForwardedPropertySpec("_reload_pending", "_runtime_state", "reload_pending"),
    ForwardedPropertySpec("_reload_backend", "_runtime_state", "reload_backend"),
    ForwardedPropertySpec("_closed", "_runtime_state", "closed"),
    ForwardedPropertySpec("cur_state", "_runtime_state", "cur_state"),
    ForwardedPropertySpec("is_in_tutorial", "_runtime_state", "is_in_tutorial"),
    ForwardedPropertySpec("extension_manager", "_runtime_state", "extension_manager"),
    ForwardedPropertySpec("glow", "_runtime_state", "glow"),
    ForwardedPropertySpec("vision", "_runtime_state", "vision"),
    ForwardedPropertySpec("persona_ready", "_runtime_state", "persona_ready"),
    ForwardedPropertySpec("persona_loading", "_runtime_state", "persona_loading"),
    ForwardedPropertySpec("test_finished", "_runtime_state", "test_finished"),
    ForwardedPropertySpec("test_result", "_runtime_state", "test_result"),
    ForwardedPropertySpec(
        "_persona_load_thread", "_runtime_state", "persona_load_thread"
    ),
    ForwardedPropertySpec("stream", "_audio_state", "stream"),
    ForwardedPropertySpec(
        "playback_reference_tap",
        "_audio_state",
        "playback_reference_tap",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "stream_lock",
        "_audio_state",
        "stream_lock",
        read_only=True,
    ),
    ForwardedPropertySpec("say_lock", "_pipeline_state", "say_lock", read_only=True),
    ForwardedPropertySpec(
        "utterance_force_stop",
        "_pipeline_state",
        "utterance_force_stop",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "queue_lock", "_pipeline_state", "queue_lock", read_only=True
    ),
    ForwardedPropertySpec(
        "playback_done", "_pipeline_state", "playback_done", read_only=True
    ),
    ForwardedPropertySpec(
        "model_ready", "_pipeline_state", "model_ready", read_only=True
    ),
    ForwardedPropertySpec(
        "generation_thread",
        "_pipeline_state",
        "generation_thread",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "playback_thread",
        "_pipeline_state",
        "playback_thread",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "exit_requested", "_pipeline_state", "exit_requested", read_only=True
    ),
    ForwardedPropertySpec(
        "model_lock", "_pipeline_state", "model_lock", read_only=True
    ),
    ForwardedPropertySpec(
        "component_locks",
        "_pipeline_state",
        "component_locks",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "last_component_busy",
        "_pipeline_state",
        "last_component_busy",
        read_only=True,
    ),
    ForwardedPropertySpec(
        "audio_unavailable",
        "_audio_state",
        "audio_unavailable",
        read_only=True,
    ),
    ForwardedPropertySpec("current_sr", "_audio_state", "current_sr"),
)

CELUNE_CONSTANT_PROPERTIES = (
    ConstantPropertySpec(
        "force_stop_marker",
        PipelineStates.UTTERANCE_FORCE_END,
    ),
    ConstantPropertySpec(
        "utterance_done",
        PipelineStates.UTTERANCE_END,
    ),
    ConstantPropertySpec(
        "sentinel",
        PipelineStates.TERMINATE,
    ),
)
