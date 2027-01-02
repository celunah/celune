# Python API

The package root is intentionally small:

```python
from celune import Celune, CeluneContext, CeluneExtension, subscribe
```

Only create one `Celune` engine and one UI owner per process. Multiple engines
can load duplicate GPU models, compete for audio devices, and violate the
runtime's singleton lifecycle.

## Package metadata

| Name                  | Meaning                |
|-----------------------|------------------------|
| `celune.__version__`  | Project version.       |
| `celune.REVISION`     | Build/revision marker. |
| `celune.__tagline__`  | User-facing tagline.   |
| `celune.__codename__` | Release codename.      |
| `celune.__comment__`  | Release comment.       |

The root lazily resolves `Celune`, `CeluneContext`, `CeluneExtension`, and
`subscribe` so importing `celune` does not eagerly load the heavy engine/UI.

## `Celune` construction

The constructor accepts a configuration mapping plus optional backend, VC,
device, log, toast, and lifecycle callbacks, log-level, agent-selector, and
test-mode arguments. The common integration shape is:

```python
from celune import Celune

engine = Celune(config={"mode": "performance", "voice_bundle": "default"})
try:
    engine.load()
    engine.say("Hello from Python.")
finally:
    engine.close()
```

The constructor does not replace the need for `load()`: loading initializes the
selected model and backend resources. The engine owns queues, model state,
Persona state, events, and audio lifecycle until `close()`.

## Lifecycle and state

| Call/property                                                                | Contract                                                                                                |
|------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------|
| `load() -> bool`                                                             | Load the configured character, backend, model, and audio runtime.                                       |
| `close() -> None`                                                            | Stop work, release backend/model/audio state, and make shutdown idempotent.                             |
| `fatal(*, semi_fatal=False) -> None`                                         | Enter the fatal runtime path and notify listeners. Configuration failures can preserve settings access. |
| `wait_until_idle_async(timeout=None) -> bool`                                | Await the shared playback/generation idle condition.                                                    |
| `sleep_enabled`                                                              | Whether configured sleep is active.                                                                     |
| `sleep_timeout_seconds`                                                      | Resolved idle timeout.                                                                                  |
| `enter_sleep_mode() -> bool`                                                 | Unload configured components and enter sleep.                                                           |
| `wake_from_sleep() -> bool`                                                  | Restore the runtime synchronously.                                                                      |
| `enter_sleep_mode_async() -> bool`                                           | Async sleep operation.                                                                                  |
| `wake_from_sleep_async() -> bool`                                            | Async wake operation.                                                                                   |
| `loaded`, `sleeping`, `cur_state`, `locked`                                  | Read lifecycle and queue state.                                                                         |
| `mode`, `input_mode`                                                         | Read or set the resolved operation/input route where the caller owns mode control.                      |
| `backend`, `vc_backend`                                                      | Active backend objects. Use their stable names/capabilities rather than backend-specific imports.       |
| `tts_backend`, `model_name`                                                  | Active backend/model identifiers.                                                                       |
| `current_voice`, `voices`                                                    | Selected voice and available voice names.                                                               |
| `current_character`, `voice_bundle_is_default`                               | Selected character identity and pack provenance.                                                        |
| `agent_tools`, `agent_tool_schemas`, `agent_router`, `agent_needle_selector` | Typed collaborators for controlled setup of Celune's built-in agent runtime.                            |
| `emit_event(event_name, event) -> None`                                      | Dispatch a typed runtime event to subscribers.                                                          |
| `update_cur_state(value) -> Optional[StateChangedEvent]`                     | Store a state label and return its transition event without dispatching it.                             |
| `run_pipeline_jobs() -> None`                                                | Run generation and playback workers in the engine's worker thread.                                      |

`load()` may download models and create isolated environments. Callers that run
inside an event loop should prefer the async reload methods below.

`operation_state` is independent of `cur_state` and normal actions such as
speaking, sleeping, or reloading. It starts as `OperationState.NORMAL`, becomes
`OperationState.STOPPED` after engine shutdown or test completion, and records
fatal failures as `OperationState.FATAL`. Set `semi_fatal=True` when calling
`fatal()` for a configuration failure that leaves the settings manager useful.
This records `OperationState.SEMI_FATAL`. The `/settings` command is accepted in
`NORMAL` and `SEMI_FATAL`. During `SEMI_FATAL`, other commands and speech input
are unavailable. Fatal and stopped states reject submitted text and commands.
The TUI still permits editing a draft. Import the enum from
`celune.typing.modes`.

```python
from celune import Celune
from celune.typing.modes import OperationState

engine = Celune(config={})
if engine.operation_state is OperationState.NORMAL:
    engine.load()
```

When a configuration failure prevents normal operation but settings can fix
it, integrations can mark that failure explicitly:

```python
engine.fatal(semi_fatal=True)
assert engine.operation_state is OperationState.SEMI_FATAL
```

## Runtime coordination

The engine exposes typed collaborators and event helpers for Celune's split
runtime modules. Integrations should normally use the higher-level speech,
agent, and lifecycle methods above. When a runtime extension needs to publish a
state transition directly, `update_cur_state(value: str) ->
Optional[StateChangedEvent]`
stores the state and returns an event only when the value changed.
`emit_event(event_name: EventName, event: EventPayload) -> None` dispatches a
typed event to subscribers. `run_pipeline_jobs() -> None` is the worker-thread
entry point for generation and playback. The
`run_agent_route(route: AgentClassificationResult) -> bool` method executes one
classified route, and
`reset_persona_conversation() -> None` clears Persona history, summary, and
pending attachments.

```python
event = engine.update_cur_state("ready")
if event is not None:
    engine.emit_event("state_changed", event)
```

Assigning `engine.cur_state` performs the state update and event dispatch
together. The `agent_tools`, `agent_tool_schemas`, `agent_router`, and
`agent_needle_selector` properties expose the engine's typed agent
collaborators. Replace them only during controlled runtime setup.

Playback coordination exposes its source identifier, status, metadata, and
caption maps through `next_playback_source_id`, `playback_source_statuses`,
`playback_source_meta`, and `playback_caption_states`. These properties let
Celune's pipeline modules share engine-owned state. Integrations should use the
playback methods and callbacks instead of mutating the maps directly.

## Notifications

`toast(msg: str, severity: str = "info", *, duration: Optional[float] = None) ->
None`
asks the active UI to display a transient message. It returns immediately and
does nothing when the engine has no interactive toast callback. `severity` may
be `info`, `warning`, or `error`. Unsupported values use the info
style in the TUI. The TUI renders warning messages in the theme's warning color
and errors in its error color. `duration` is the visible time in seconds before
the toast fades. Omitting it uses the TUI's three-second default.

```python
engine.toast("Settings saved")
engine.toast("Check the selected path", severity="warning")
engine.toast("The operation failed", severity="error", duration=5.0)
```

The constructor's optional `toast_callback` receives the message, severity, and
optional duration. The Textual UI registers this callback automatically.

## Backends, voices, and character packs

| Call                                                 | Contract                                                                    |
|------------------------------------------------------|-----------------------------------------------------------------------------|
| `set_voices(voices: tuple[str, ...])`                | Replace the exposed voice-name sequence for an integration or test backend. |
| `load_voice_bundle(bundle=None) -> bool`             | Load/validate a pack and update its voice metadata.                         |
| `load_available_voices() -> bool`                    | Refresh voice availability from the active bundle/backend.                  |
| `set_voice(name) -> bool`                            | Request a voice change without waiting for the reload to finish.            |
| `set_voice_and_wait(name, timeout=30.0) -> bool`     | Change voice and wait for completion.                                       |
| `set_voice_async(name, timeout=30.0) -> bool`        | Async voice change.                                                         |
| `set_backend(spec) -> bool`                          | Request a backend change.                                                   |
| `set_backend_and_wait(spec, timeout=30.0) -> bool`   | Change backend and wait for completion.                                     |
| `set_backend_async(spec, timeout=30.0) -> bool`      | Async backend change.                                                       |
| `set_backend_slot(slot, backend_name) -> bool`       | Load a registered backend into one slot or unload it.                       |
| `set_backend_slot_async(slot, backend_name) -> bool` | Async form of `set_backend_slot`.                                           |
| `set_cevoice(bundle) -> bool`                        | Request a CEVOICE/CECHAR change.                                            |
| `set_cevoice_and_wait(bundle, timeout=30.0) -> bool` | Change character pack and wait for completion.                              |
| `set_cevoice_async(bundle, timeout=30.0) -> bool`    | Async character-pack change.                                                |
| `with_backend(name)`                                 | Context manager that restores the previous backend.                         |
| `with_cevoice(bundle)`                               | Context manager that restores the previous character pack.                  |
| `change_voice(voice)`                                | Callback-oriented voice-change path used by the pipeline.                   |
| `voice_prompt_supported()`                           | Report whether the active backend supports voice prompting.                 |
| `effective_voice_prompt`                             | Read the prompt after backend capability filtering.                         |
| `voice_prompt`                                       | Get/set the active voice prompt.                                            |
| `set_voice_prompt` through agent/API surfaces        | Use the validated runtime property rather than mutating backend internals.  |

`set_backend_slot(slot: Literal["left", "right"], backend_name: Optional[str])
-> bool` loads the registered backend into the
selected slot. The left slot accepts TTS or VC backends, and the right slot
accepts singing backends only. Pass `None` or `"none"` to unload that slot.
Celune rejects an unload that would leave no backend slot available. The right
slot also requires an active CECHAR pack with a `sing` voice. The method returns
`True` when the change completes and `False` when it is rejected or fails. A
successful change interrupts active speech while the slot reloads. Backend
initialization may download the registered backend's models and dependencies.
Failed candidates are discarded while an existing slot remains usable.
`set_backend_slot_async()` has the same arguments and contract without blocking
the caller's event loop. If a different singing backend already occupies the
right slot, unload it before loading its replacement.

```python
await engine.set_backend_slot_async("right", "soulxsinger")
engine.set_backend_slot("right", "none")
```

Reload calls coordinate with component locks and the CEDTS worker. A caller that
needs to speak immediately after a change should await the `*_and_wait()` or
async form.

## Speech and Persona

| Call                                                                                                                                                      | Contract                                                                                                                                                       |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `say(text, save=True, display_text=None, maintain_status=False, pause=0.0) -> bool`                                                                       | Queue literal text for the left TTS slot. `display_text` changes only logs/captions. `pause` is seconds to wait after host playback before the next utterance. |
| `say_async(text, save=True, display_text=None, pause=0.0) -> bool`                                                                                        | Non-blocking async form of `say`.                                                                                                                              |
| `say_stream(text, save=True, *, host_playback=False, speed=None, instructions=None, request_id=None, cancel_event=None, pause=0.0) -> SpeechStreamQueue`  | Queue speech and mirror generated audio chunks to a bounded queue. Optional request identity and cancellation event support targeted cancellation.             |
| `say_stream_async(text, save=True, *, host_playback=False, speed=None, instructions=None, request_id=None, pause=0.0) -> SpeechStreamQueue`               | Async form of streaming speech. `request_id` labels playback events and supports targeted cancellation.                                                        |
| `sing(text, save=True, display_text=None, maintain_status=False, pause=0.0) -> bool`                                                                      | Queue CESN notation for the right singing slot.                                                                                                                |
| `sing_async(text, save=True, display_text=None, pause=0.0) -> bool`                                                                                       | Non-blocking async form of `sing`.                                                                                                                             |
| `sing_stream(text, save=True, *, host_playback=False, speed=None, instructions=None, request_id=None, cancel_event=None, pause=0.0) -> SpeechStreamQueue` | Queue CESN and mirror generated chunks to a bounded queue.                                                                                                     |
| `sing_stream_async(text, save=True, *, host_playback=False, speed=None, instructions=None, request_id=None, pause=0.0) -> SpeechStreamQueue`              | Async form of streaming singing. `request_id` labels playback events and supports targeted cancellation.                                                       |
| `think(text) -> bool`                                                                                                                                     | Route text through Persona and the shared speech pipeline.                                                                                                     |
| `think_async(text) -> bool`                                                                                                                               | Async Persona turn.                                                                                                                                            |
| `start_persona_recording(*, on_partial=None, on_complete=None, on_error=None, on_stopping=None) -> bool`                                                    | Start engine-owned push-to-talk capture and background transcription.                                                                                          |
| `stop_persona_recording() -> bool`                                                                                                                        | Queue the active recording for final transcription.                                                                                                            |
| `cancel_persona_recording() -> None`                                                                                                                      | Discard active capture during shutdown or mode changes.                                                                                                        |
| `persona_recording_active`, `persona_recording_stopping`                                                                                                  | Read whether capture is active and whether final transcription is queued.                                                                                     |
| `start_voice_session(*, wake_word=None, prefixes=("hey", "alright"), on_partial=None, on_complete=None, on_error=None, on_state=None) -> bool`          | Start engine-owned wake activation and persistent Persona listening.                                                                                          |
| `stop_voice_session() -> bool`                                                                                                                             | Gracefully stop the listener and finalize a current utterance.                                                                                                |
| `cancel_voice_session() -> None`                                                                                                                           | Discard current listener audio during lifecycle teardown.                                                                                                    |
| `voice_session_state`, `voice_session_active`                                                                                                               | Read the listener state and whether it is starting or running.                                                                                               |
| `normalize(text) -> Optional[str]`                                                                                                                        | Apply the optional text normalizer. Returns `None` when unavailable/rejected.                                                                                  |
| `force_stop_speech() -> bool`                                                                                                                             | Interrupt active speech and queued generation.                                                                                                                 |
| `force_stop_speech_async() -> bool`                                                                                                                       | Async interruption path for active and queued speech.                                                                                                          |
| `force_stop_speech_request_async(request_id) -> bool`                                                                                                     | Stop only the active stream with the matching request identity.                                                                                                |
| `try_play_signal(name) -> bool`                                                                                                                           | Play a readiness/sleep/working/error signal.                                                                                                                   |
| `is_voice_conversion_mode`                                                                                                                                | Report whether text-to-speech calls are currently unavailable.                                                                                                 |
| `vision.capabilities()`                                                                                                                                   | Read text/vision/upload/emotion support when Persona is loaded.                                                                                                |
| `persona_history`, `persona_session_summary`                                                                                                              | Read bounded session context for integrations.                                                                                                                 |
| `persona_attachments`                                                                                                                                     | Pending attachment descriptors for the next vision turn.                                                                                                       |
| `agent_needle_ready`, `agent_needle_error`                                                                                                                | Read agent selector availability/diagnostics.                                                                                                                  |
| `run_agent_route(route: AgentClassificationResult) -> bool`                                                                                               | Execute one classified agent route through the shared runtime.                                                                                                 |
| `reset_persona_conversation() -> None`                                                                                                                    | Clear Persona history, summary, and pending attachments.                                                                                                       |

C-Aware (Celestial Awareness) is the user-facing name for Celune's full-duplex
conversation subsystem. `start_persona_recording()` returns `False` when
C-Aware voice input is unavailable, the engine is not in text-to-speech mode, or
a required component is busy. An input-device or stream startup failure raises
its underlying exception. The optional `on_partial(text)`,
`on_complete(text, error)`, `on_error(error)`, and `on_stopping()` callbacks can
run outside the caller's UI thread. Callers must marshal presentation updates
to their own event loop. The engine owns the microphone stream, VAD, Whisper
worker, locks, and teardown. Whisper loads only
when transcription begins and is unloaded after the recording. The configured
default model can use the optional CUDA-enabled whisper.cpp backend. Otherwise,
Celune retains the Transformers path. Final text is returned through
`on_complete`. Callers can route it through `think()`.

Install the `duplex-voice` extra to enable WebRTC echo cancellation and noise
suppression during Persona capture. The engine aligns captured blocks with the
final playback mix on a worker thread and resets AEC after a reference gap. If
the extra is absent or processing fails, capture falls back to the existing
VAD/RMS path.

The `duplex-voice` extra provides engine-owned wake listening and the optional
Whisper.cpp runtime. Without it, `wake_word` comes from the selected CECHAR
identity name, falling back to "Cel" when that name is unavailable. The default
phrases are the bare name, "hey" plus the name, and "alright" plus the name.
Callers can configure optional prefixes or provide an explicit wake word.
For the first post-activation utterance, Whisper uses the selected CECHAR pack's
non-empty `preferred_alias` as a short spelling hint. If it is unavailable or
empty, the full identity name is used, then the active wake word as a final
fallback. This hint does not change wake-phrase detection. In the Textual UI, set
`persona.voice_input_mode` to `wake_session` through `/settings` to reuse `^R`
for session start/stop. The WebUI recording control follows the same mode. Both
retain their existing push-to-talk behavior by default.
`start_voice_session()` downloads the pinned English Sherpa-ONNX KWS model only
after the standard model acknowledgement is recorded, then verifies the release
SHA-256. The GigaSpeech-derived model and
training-data terms are still under review, so commercial mode blocks this model
for now.
Prompting biases ASR spelling only and does not change Sherpa wake detection.
Whisper is preloaded before the microphone stream opens. The session acquires
ASR before provider loading, then acquires the microphone immediately before
capture opens, and both leases remain held while armed or active. It keeps Whisper,
KWS, VAD, and available AEC warm through idle periods, and returns to armed after
Persona's 5-second no-input timeout or 30 seconds idle after a turn without
evicting Whisper. On explicit stop or cancellation, it unloads only its
session-owned providers and Whisper instance, then releases the microphone and
ASR leases. Other engine model slots remain loaded. The `duplex-voice` extra
provides the Sherpa KWS
runtime and optional AEC provider. AEC-based barge-in also requires a continuous
playback reference.
A wake hit or 180 ms of sustained post-AEC speech cancels only the current
sequenced speech request, preserves unrelated SFX, and invalidates late Persona
responses. A block already submitted to the output writer may finish. Playback-
time barge-in is disabled when AEC is unavailable or its reference is
interrupted. Capture still works while output is idle. The engine routes final
transcripts through `think()`. Callbacks may run on worker threads and callers
must marshal UI updates themselves.

Celune core routes `say()` to the left TTS slot and `sing()` to the right
singing slot, independently of worker protocol version. Legacy CEDTS 1.x
workers can serve the left slot. A worker in the right slot must negotiate
CEDTS 2.0. A loaded left VC backend masks singing until it is unloaded or
replaced. A right-only runtime can sing but cannot speak. The public methods
remain available when their selected slot is unavailable and return `False`
when a request cannot be queued. `pause` is a finite, non-negative duration in
seconds: `pause=0.2` means 200ms. For host playback it starts after that
utterance's source-local completion and delays later host audio. Streaming
clients receive their audio terminal marker without waiting for the host pause.

`say()` and `think()` use the same playback queue used by the UI/API. Do not
call a backend's generator directly from application code.

Runtime integrations that dispatch their own state transitions can pair
`update_cur_state()` with `emit_event()`:

```python
event = engine.update_cur_state("ready")
if event is not None:
    engine.emit_event("state_changed", event)
```

Most integrations should assign `engine.cur_state`, which performs both steps.

## Audio and voice conversion

| Call                                                                                                      | Contract                                                                                                        |
|-----------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| `submit_audio(audio, sample_rate, label="audio input", f0_condition=None, ...) -> bool`                   | Submit audio to the active non-TTS mode for playback/conversion.                                                |
| `convert_audio(audio, sample_rate, label="audio input", f0_condition=None) -> Optional[AudioOutput]`      | Convert one block and return the output metadata/audio.                                                         |
| `convert_live_audio(audio, sample_rate, label="audio input", f0_condition=None) -> Optional[AudioOutput]` | Convert one low-latency live block while preserving VC overlap state.                                           |
| `stop_live_audio() -> None`                                                                               | Reset live VC backend state.                                                                                    |
| `play(sound_path, keep=False, volume=1.0) -> bool`                                                        | Queue an SFX file, optionally prepending it to the next saved utterance.                                        |
| `play_audio(audio, sample_rate, label="uploaded SFX", keep=False) -> bool`                                | Queue decoded SFX data.                                                                                         |
| `test_audio() -> bool`                                                                                    | Speak each detected speaker position on its own output channel. Use an unfiltered 60 Hz tone for the subwoofer. |
| `speed`                                                                                                   | Get/set playback speed.                                                                                         |
| `reverb.strength`                                                                                         | Get/set DSP reverb strength from 0 through 1.                                                                   |
| `playback_buffer_seconds`                                                                                 | Read the application-side seconds currently reserved for output.                                                |
| `playback_contention_level`                                                                               | Read smoothed output contention from 0 through 1.                                                               |
| `playback_underflows`                                                                                     | Read the cumulative PortAudio output-underflow count for this runtime.                                          |
| `playback_queue_wait_seconds`                                                                             | Read the latest time spent waiting to enqueue a chunk into the bounded playback queue.                          |
| `playback_generation_gap_seconds`                                                                         | Read the latest time since the previous chunk from the same source was enqueued.                                |
| `playback_writer_wait_seconds`                                                                            | Read the latest time a mixed block waited for the output writer thread.                                         |
| `playback_writer_gap_seconds`                                                                             | Read the latest gap between the previous write finishing and this write starting.                               |
| `playback_writer_write_seconds`                                                                           | Read the latest time spent inside the output stream write.                                                      |
| `playback_rebuffer_wait_seconds`                                                                          | Read cumulative time spent waiting for the adaptive reserve target.                                             |
| `vc_f0_condition`                                                                                         | Read/write VC F0 conditioning state.                                                                            |

Arrays passed to audio calls should be numeric mono/stereo data. Celune converts
them to normalized float32. The returned `AudioOutput` includes the actual
sample rate and channel data.

The DSP module also exposes
`generate_test_tone(frequency: float, duration: float, sample_rate: int =
BASE_SR) -> AudioChunk`.
It returns contiguous stereo float32 audio with short fades and raises
`BadAudioError` when the frequency is not strictly between zero and the Nyquist
rate, or when the duration or sample rate is not positive.

```python
from celune.audio.dsp import generate_test_tone

tone = generate_test_tone(440.0, duration=0.5)
```

`test_audio()` waits for active playback, then uses the operating system's
speaker map when available to route each localized position label to one output
channel at a time. It uses a standard layout for the detected channel count when
the system does not expose position names. It sends an unfiltered low tone to
the LFE channel and closes the temporary multichannel stream when the test
ends. It returns `False` when the active mode cannot synthesize speech, no
output channels are available, or a channel test does not complete. An
ambiguous configured output device raises `ValueError`. The `/restartaudio`
command runs this test and then attempts the readiness signal.

```python
channel_test_completed = engine.test_audio()
```

## Events and extensions

```python
from celune import CeluneExtension, subscribe


@subscribe("audio_end")
def record_audio_end(event) -> None:
    print(event.saved_path)
```

`setup_extensions()` initializes the extension manager. `CeluneExtension`
provides `log`, `say`, `think`, `play`, `status`, `set_voice`,
`with_backend`, and `with_cevoice`. The `CeluneContext` object contains the
same operations in a narrower form. Event names and payloads are documented in
[Extensions](../interfaces/extensions.md).

## Utility namespace checks

`celune.utils.available()` provides one predicate for checking a name in a
scope, an attribute on an object, or the availability of a module import
specification. It is useful for optional integration capabilities. It does not
replace lifecycle flags or required facade assembly checks.

```python
from celune.utils import available

available("config")
available("f0_condition", obj=backend)
available("silero_vad")
```

The call shape is:

```text
available(name, obj=None, scope=None) -> bool
```

With no object or scope selected, the caller's local, global, and builtin
namespaces are searched first. If the name is not bound there, an import
specification is searched without importing the module. Passing `scope`
restricts the lookup to that explicit name container. Passing `obj` checks the
named attribute using `hasattr()` semantics. A name bound to `None` is still
available. `obj` and `scope` are mutually exclusive.

## CEVOICE calls

The stable pack API is:

```python
from celune.cevoice import (
    CEVoice,
    add_cevoice_entries,
    remove_cevoice_entries,
    validate_v4_embedding,
    write_cevoice,
    write_cechar_v4,
    write_cechar_v5,
)

bundle = CEVoice.open("voices/poc2.cevoice")
bundle_without_tensor_validation = CEVoice.open(
    "voices/poc2.cevoice",
    validate_embeddings=False,
)
wav_bytes = bundle.read_asset("balanced", "wav")
entries = bundle.entries
identity = bundle.read_entry("identity.md")
add_cevoice_entries("my_pack.cevoice", ["speech_style.md"], position=1)
remove_cevoice_entries("my_pack.cevoice", ["speech_style.md"])
write_cevoice("legacy-compatible.cevoice", voices, metadata, voice_metadata)
write_cechar_v4("character.cechar", files, metadata, compression=0)
write_cechar_v5("character-with-singing.cechar", files, metadata, voice_metadata)
validate_v4_embedding("balanced.pt", bundle.read_asset("balanced", "pt"))
```

`CEVoice.open(path, *, validate_embeddings=True)` validates the header,
metadata, safe names, ranges, and indexed `.pt` tensor contents by default.
Set `validate_embeddings=False` for archive operations that do not need tensor
validation. `read_asset()` and `read_entry()` validate the selected asset
digest before returning bytes. `write_cevoice()` writes the legacy-compatible
layout. `write_cechar_v4()` writes indexed v4 archives, and `write_cechar_v5()`
writes the current schema with an optional hidden `sing` voice.
`validate_v4_embedding(name, data)` checks one indexed `.pt` asset against the
restricted float32 speaker-embedding contract. It returns `None`, raises
`CEVoiceError` for invalid data, and raises
`CEVoiceDependencyUnavailableError` when PyTorch is missing.
`CEVoice.singing_voice` returns `"sing"` when a v5 pack defines it, otherwise
`None`. TTS voice lists
exclude that reserved singing entry. `CEVoice.singing_pitch_range` returns its
inclusive `(min_midi, max_midi)` pair, or `(0, 127)` for an older v5 pack with
no declared range. Packs without a singing voice return `None`. New v5 writers
require a valid `range` object on the singing entry. See
[CEVOICE and CECHAR](../CEVOICE.md) for the binary schemas and constraints.

`CEVoice.entries` returns a tuple of `CEVoiceEntry` values (`name` and byte
`size`) in stored order. Legacy packs use payload offsets for this order.
Indexed packs use their `files` list. `read_entry(name)` returns the named
entry's bytes after checksum validation and raises `KeyError` when the name is
absent or `CEVoiceError` when the bytes fail validation.

`add_cevoice_entries(path, sources, position=None, *,
validate_embeddings=True)` appends files when `position` is omitted or inserts
them at a 1-based position. It accepts `Path` or string inputs and returns the
reopened pack. It raises `CEVoiceError` when an asset is unsupported or the edit
would leave invalid metadata, `FileNotFoundError` for missing input files, and
`OSError` for filesystem failures. `remove_cevoice_entries(path, names, *,
validate_embeddings=True)` removes exact entry names and returns the reopened
pack. It raises `CEVoiceError` for missing names or an invalid resulting pack.
Both calls validate a temporary sibling pack before atomically replacing
`path`, preserving its generation and indexed compression.
`validate_embeddings=False` skips tensor checks on existing indexed `.pt`
entries. Callers adding a new `.pt` asset should leave validation enabled.

```python
bundle = CEVoice.open("my_pack.cevoice")
print([(entry.name, entry.size) for entry in bundle.entries])
add_cevoice_entries("my_pack.cevoice", ["identity.md"], position=1)
remove_cevoice_entries("my_pack.cevoice", ["identity.md"])
```

## CESN parsing

`parse_cesn(text: str, *, supported_languages: Optional[tuple[str, ...]] =
None) -> tuple[CESNSection, ...]` parses the section-based notation and aligns
explicit IPA syllables with pitched notes. A `CESNSection` carries BPM, key,
scale, explicit language, singer identity, and ordered note blocks. Each block
carries its `CESNTimeSignature(unit, measure)`, defaulting to 4/4. A signature
converts quarter-note beats into exact note units and measure lengths. Blocks
expose exact `duration_beats`, `duration_units`, and fractional
`duration_measures`, so incomplete measures remain representable. Meter changes
do not split sections. `CESNSection.event_timings` returns ordered
`CESNEventTiming` records with exact quarter-note `start_beats` from the section
start, `duration_beats`, zero-based `measure_index`, and zero-based meter-unit
`beat_offset`. Tuplet positions remain fractional and are not quantized. A meter
change begins a measure at its exact timeline position without padding the
previous measure. A block keeps `CESNNotePair` entries and `CESNRestEvent`
values in event order. Each note pair stores its IPA syllable and slur state.
Rests consume no syllable.
Every group follows `[extra tags][notes][raw dot-separated IPA] lyrics`, with
one IPA syllable per pitched note. `render_cesn(sections:
tuple[CESNSection, ...]) -> str`
serializes all sections into one canonical notation string with settings
repeated at each section boundary. `CESNTuplet(actual_count, normal_count)`
scales the next `actual_count` note/rest events by `normal_count / actual_count`
and then expires. Each parsed note/rest exposes its exact `duration_beats` as a
`fractions.Fraction`. `tuplet_start` identifies where the directive belongs in
canonical rendering. Language tags are required. Providing
`supported_languages` checks the selected model.

```python
from celune.cesn import parse_cesn, render_cesn

sections = parse_cesn(
    "[lang:en][bpm:120,key:c,scale:major][tuplet:3,2][c3:4,r:4,d3:4][ˈkwaɪ.ət]Quiet."
)
notation = render_cesn(sections)
```

The parser raises `CESNValidationError` for malformed notation,
`CESNUnsupportedFeatureError` for unsupported scales, languages, or explicit
singers, `CESNAlignmentError` when IPA syllables outnumber pitched notes, and
`CESNMatchError` when a pitched event has no IPA syllable. These types inherit
from
`CESNSyntaxError` for compatibility. Resolving the active singer can raise
`InvalidCharacterError` when its CECHAR v5 pack has no `sing` voice.
Out-of-scale
pitches emit `CESNNotationWarning`. Singing backend preprocessing raises
`CESNRangeError` when a note falls outside the selected pack's declared singing
range, and `CESNBackendFormatError` when an internal serialized score violates
the backend format. See
[CESN format and parsing](../formats/cesn.md) for the grammar, supported
scales, section boundaries, and recovery behavior.

## Supporting module calls

| Module                        | Public call families                                                                                                                                                                                    |
|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `celune.audio.resampling`     | `resample_audio()` for declared-rate conversion.                                                                                                                                                        |
| `celune.audio.server`         | `restart_audio_server()` for device/stream recovery.                                                                                                                                                    |
| `celune.audio.dsp`            | `pad_note()`, `pitch_shift_audio()`, readiness/sleep/working/error signals, `is_silent_utterance()`, and `StreamingPedalboardReverb`. `pad_note()` is also lazily available as `celune.audio.pad_note`. |
| `celune.vc`                   | Pitch clamping, RMS/VAD helpers, frame calculations, and `LiveVoiceActivityDetector`.                                                                                                                   |
| `celune.analysis`             | Audio metrics, reference similarity, trait computation, radar plots, reports, and `analyze_voice_audio()`.                                                                                              |
| `celune.paths`                | App-data, runtime, Hugging Face cache, voice, backend-environment, config, output, and migration paths.                                                                                                 |
| `celune.extensions`           | Extension base, context, manager, event dispatcher, and event decorator.                                                                                                                                |
| `celune.exceptions`           | Canonical Celune-owned exception hierarchy, including CESN, backend, agent, environment, and checkpoint failures.                                                                                       |
| `celune.api`                  | `configure_api_security()`, `resolve_api_host()`, `bind_celune()`, `run_api()`, `start_api()`, `audio_bytes()`, and `stream_headers()`.                                                                 |
| `celune.backends.environment` | `BackendManifest`, `BackendEnvironment`, and `BackendEnvironmentManager`.                                                                                                                               |
| `celune.cedts.protocol`       | CEDTS framing, typed values, handshake, and stream exceptions.                                                                                                                                          |
| `celune.registry.consent`     | `is_api_model_request() -> bool` reports whether the current context is handling an API or WebUI request.                                                                                               |

```python
from celune.registry.consent import is_api_model_request

api_context = is_api_model_request()
```

Internal helpers, private backend implementations, UI widget methods, and
dataclass fields not listed above are implementation details. Extend the
existing abstractions when a new integration needs one. Do not fork the
pipeline or invent a second event/worker protocol.
