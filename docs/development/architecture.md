# Architecture

Celune is organized as one core engine with several frontends and isolated
model workers. The important rule is that frontends share the engine. They do
not implement separate speech pipelines.

## Runtime layers

```text
CLI / Textual UI / Headless UI / REST + WebUI / Extensions
                         │
                    Celune engine
       ┌─────────────────┼─────────────────┐
   Persona             Agent             Pipeline
       │                 │                 │
 CEVOICE/CECHAR     typed tools       buffers/DSP/audio
                         │                 │
              core-side backend proxy
                         │ CEDTS
                isolated backend worker
```

The engine owns configuration, singleton lifecycle, queues, component locks,
events, model readiness, and shutdown. Persona and agent requests enter the
same speech pipeline used by direct TTS. Voice conversion enters the same
playback path through an audio-input request.

The TUI workspace is separate from `OperationMode`. `mode: audition` resolves
the engine mode from `audition.return_mode`, while interactive entry captures
the current mode. Escape runs preview-stop and generation-cancel hooks, then
returns to the speech workspace without reloading the engine or changing its
active voice. The three engine operation modes remain unchanged.

## Ownership and dependency direction

`celune.celune.Celune` is the concrete public façade. It owns singleton
identity, construction, state properties, and explicitly declared public
methods. Those methods delegate to `celune.core`, which coordinates startup,
shutdown, loading, reload transactions, voice changes, sleep and wake,
callbacks, speech requests, Persona conversation, and engine-specific agent
workflows. Core modules keep their private helpers with the workflow that owns
them instead of installing them onto `Celune` dynamically.

Feature packages own their implementations. `celune.pipeline` owns request
submission, generation, buffering, playback, caption tracking, and output.
`celune.persona` owns prompt construction, inference, history, memory, and
emotion. `celune.agent` owns routing, tools, permissions, Needle, and task
runtime. Core coordinates those packages without making them import the
concrete façade at runtime. Narrow contracts in `celune.typing` and explicit
callbacks carry engine operations such as language reload across that boundary.
`celune.core.speech` owns the engine-level speech entry points and delegates
request preparation and playback work to `celune.pipeline`.

`celune.api` owns documented API entrypoints, FastAPI wiring, and the public
Cloudflared tunnel lifecycle. Shared transport state, authentication, jobs,
subscriptions, and transport audio helpers belong to `celune.server`. Textual
and Gradio presentation stay in `celune.ui` and `celune.webui`. WebUI builders
receive the shared server session instead of importing API globals. `CeluneUI`
composes typed hooks from its runtime, recording, and interaction modules.
Frontend startup remains lazy so theme registration and the loading screen
precede core and feature imports.

The 100 KB Python source recommendation is a review signal. Group modules by
cohesive subsystem ownership. Retain a substantial standalone module or a
larger cohesive file when splitting it would create artificial boundaries.

## Startup and lazy imports

`celune.__init__` configures Celune's managed temporary directory and cache
defaults, then exposes lazy root symbols. Python temporary-file APIs and child
processes such as `uv` use `%LOCALAPPDATA%\Celune\temp` on Windows and
`~/.local/share/Celune/temp` on Linux. A
Celune binary registers the default Celune palette and mounts the loading screen
before importing or initializing the engine, Persona, agent runtime, backend
environments, audio backends, or model libraries. The first-frame path is
limited to launcher state and lightweight Textual/loading/theme primitives. The
existing post-frame worker loads the selected runtime and later applies
pack-derived colors. This keeps startup responsive and lets `^C` use the UI
shutdown path even while runtime loading fails.

The GPU runtime preflight runs from `Celune.load()` after the UI callbacks are
attached, startup logs are flushed, character compatibility is checked, and
voices are discovered. It runs before extension setup and backend model
loading, uses the live logging callbacks, and carries failure diagnostics into
the startup error report.

`Celune`, `CeluneUI`, and `CeluneHeadlessUI` are marked `@final` and reject
runtime subclass creation. Integrations should use their callbacks, protocols,
backend interfaces, and composition points rather than inheriting from these
single-instance runtime classes.

Celune modules use public functions and properties when they share state or
behavior across module boundaries. Underscore-prefixed members stay inside
their owning module or class. Adapters around third-party APIs isolate any
necessary access to upstream protected members.

Playback source identifiers, statuses, metadata, and caption timing live on the
engine behind typed properties. Playback helpers use those properties rather
than attaching undeclared attributes dynamically. Queue draining is a shared
utility used by both the pipeline and agent tools.

When verbose or debug logging is enabled, the loading overlay shows only three
startup checkpoints: checking dependencies immediately on process startup,
loading the core at `Celune` construction, and initializing the core during
`Celune.load()`. The checkpoints are emitted at those boundaries, so the
loading screen does not present later UI/runtime/model work as separate startup
stages. The current log line reports the latest information-level runtime
message while initialization is in progress.

The terminal title follows the same startup and runtime transitions using the
format `Celune ・ state ・ action`. The state and action portion is limited to
20 characters, so titles remain visible in narrow terminal tabs. ANSI-capable
terminals also receive [OSC 9;4 progress
updates](https://docs.otty.sh/vt/osc/osc-9-4)
and [OSC 7501 program status](https://docs.otty.sh/vt/osc/osc-7501):
Celune shows an indeterminate progress spinner while working, clears it while
idle or blocked, and marks errors. OSC 7501 carries `app=Celune`, the protocol
state (`working`, `idle`, `blocked`, `done`, or `error`), and the current status
message as base64-encoded UTF-8 in `msg`. OSC 7501 support is experimental and
terminals that do not recognize it ignore the sequence. Detailed diagnostics
remain in the loading screen or main log.

## Speech pipeline

1. A frontend submits text, audio, or an SFX request.
2. The engine validates the current mode and component locks.
3. Text is normalized/segmented and placed in the bounded text queue.
4. English speech requests receive context-specific preparation in
   `celune/normalization/en.py`. Language modules use ISO 639-1 codes such as
   `en.py`. This preparation changes synthesis text only and reads cardinal
   values, decimal digits, signs, percentages, currencies, dates, units, and
   numeric ranges. IPv4 address separators are spoken as "point",
   and likely Git hashes are spelled character by character. Recognized
   uppercase identifiers such as `README` and `PYTHONDONTWRITEBYTECODE` are
   segmented into words. Unknown tokens retain letter spelling. CEVOICE and
   CECHAR receive component readings, VRAM is spoken as "v ram", and recognized
   acronym plurals retain their spoken suffix. Captions,
   `SpeechRequest.display_text`, and CEMETA `display_text` retain the source.
5. The backend generates chunks, locally or through a CEDTS worker.
6. The smart buffer and contention monitor decide when to start and how much
   output reserve to maintain.
7. Audio is resampled/normalized and optionally reverberated.
8. A persistent playback input reader feeds the mixer, and a persistent audio
   writer drains mixed blocks to the sounddevice stream. The mixer yields
   briefly after each submitted block so the writer can keep its reserve moving
   during CPU contention. Playback traces are sampled rather than written for
   every block, separating bounded-queue backpressure, per-source generation
   gaps, writer scheduling gaps, stream-write duration, and adaptive rebuffer
   waiting without adding file I/O to the audio clock. The writer tracks pending
   reserve in audio frames, so a drained output queue reaches an exact zero for
   completion and idle transitions. A single bounded playback-reference
   subscriber can receive copies of the final routed mix, with sequence,
   submission time, output latency, and discontinuity metadata. The output
   writer never waits for the reference consumer, and queue overflow or an
   aborted stream marks the next reference as discontinuous.
9. The final 48 kHz stereo FLAC is saved when requested.

C-Aware (Celestial Awareness) is the user-facing name for Celune's full-duplex
conversation subsystem. It spans Persona capture, playback-reference handoff,
and optional acoustic echo cancellation without introducing a second playback
path or changing the engine's public contracts.

`celune.audio.duplex.DuplexAudioProcessor` wraps the optional WebRTC APM
provider from the `duplex-voice` extra. The engine-owned Persona recorder copies
input callback blocks into a bounded queue, aligns them to timestamped playback
references on its audio worker, and runs AEC/noise suppression before VAD and
ASR. A reference discontinuity resets WebRTC's adaptive filters and supplies
the latest reported output latency as its delay hint. If the optional provider
is unavailable or fails, capture falls back to the existing VAD/RMS path. The
writer itself only publishes references. It never performs AEC or waits for the
capture worker.

`celune.audio.session.VoiceSession` is a separate engine-owned listener state
machine (`off`, `starting`, `armed`, `active`, `stopping`, `error`). At session
startup it acquires the ASR lease, loads the optional Sherpa-ONNX English KWS
provider, initializes VAD and available AEC, and preloads its Whisper provider.
It acquires the microphone lease immediately before opening the input stream,
then retains both leases through armed and active states. The ASR lease stays
held for the entire session, so other ASR operations are busy until the listener
stops. The pinned KWS artifact is downloaded only after model
acknowledgement. The archive is SHA-256 verified before selective safe
extraction. Its GigaSpeech-derived license and training-data terms remain
unreviewed, so commercial mode rejects it until those rights are cleared. By
default, wake phrases use the selected CECHAR identity name, with `Cel` as a
fallback, and accept that name alone or after `hey`/`alright`. Wake detection
and AEC run on the session worker, never in the PortAudio callback. Whisper,
KWS, VAD, and available AEC remain warm through armed and active idle periods.
The 5-second no-first-utterance timeout and 30-second post-turn idle timeout
return the listener to armed without evicting Whisper. On explicit stop or
cancellation, the session drains or discards pending transcription as
appropriate, closes session-owned providers, unloads its Whisper instance, and
releases its ASR and microphone leases. Engine TTS, Persona, and other shared
model slots are not unloaded by this session cleanup. With a continuous,
gap-free playback reference, the listener runs wake detection while armed and
debounced VAD while active during assistant output. A wake hit or 180 ms of
sustained post-AEC user speech invalidates the current Persona turn and cancels
its sequenced speech source. The mixer preserves unrelated SFX. A mixed block
already submitted to the output writer may still drain. Turn-generation checks
suppress late Persona and agent responses. During output, barge-in is gated off
when AEC is absent or its reference is discontinuous. Ordinary capture
continues while output is idle.

`celune.persona.asr.WhisperTranscriber` remains the shared ASR boundary for
Persona recording, voice sessions, and API transcription. Each VoiceSession
owns and preloads its own transcriber instance. Its session-long ASR lease
serializes competing consumers rather than sharing a model object. For the configured
default Whisper model, it selects `celune.persona.cpp.WhisperCppTranscriber`
only when the optional `pywhispercpp` extension reports a CUDA build. The
adapter downloads the large-v3 Turbo Q5_0 artifact at its pinned repository
revision and verifies its SHA-256 before loading. Custom model IDs and CPU-only
or unavailable native builds retain the Transformers path. Snapshots for the
first post-activation utterance receive a short spelling prompt using the
selected CECHAR pack's non-empty `preferred_alias`, then the full identity name,
then the wake name as a final fallback. The prompt is translated to
`prompt_ids` for Transformers or `initial_prompt` for whisper.cpp. It can bias
spelling but does not change Sherpa detection and may bias output when the
prompted name was not spoken. Native token timing
is adapted into Celune's existing segment and word records. PyTorch cannot see
the native CUDA allocator, so `/vram` marks that component's detailed memory
report unavailable rather than reporting a misleading zero. The PyPI
`pywhispercpp` wheels are CPU-only. CUDA selection requires a CUDA-enabled
source build. A Windows 11, Python 3.13, RTX 5070 build was verified, while
Linux CUDA packaging and release-bundle inclusion still need validation. On a
3.76-second synthetic TTS clip, native warm decode median was 85.6 ms (RTF
0.023), compared with 335.6 ms for the Transformers 8-bit path. Whole-device
memory rose about 927 MiB during native model load and 1,038 MiB during the HF
load. These are single-clip measurements with other GPU activity present, not
per-process totals or a full Celune workload profile. The native output rendered
"Cel" as "Sal" while HF rendered it as "cell", so speed and timing parity do
not imply identical recognition text.

For a CUDA-enabled Windows build, add `--extra duplex-voice` to the existing
`uv sync` command for the selected CUDA extra, then rebuild pywhispercpp from
source. The verified RTX 5070 command was:

```powershell
$env:GGML_CUDA = "1"
$env:CMAKE_GENERATOR = "Visual Studio 17 2022"
$env:CMAKE_ARGS = "-DCMAKE_CUDA_ARCHITECTURES=120"
$env:CMAKE_BUILD_PARALLEL_LEVEL = "6"
uv pip install --python .venv\Scripts\python.exe --no-deps --no-binary pywhispercpp --reinstall-package pywhispercpp pywhispercpp==1.5.1
```

This requires the matching CUDA toolkit and Visual Studio C++ tools. Change the
CUDA architecture for other GPUs. The default PyPI wheel remains CPU-only, and
Linux CUDA compilation and release packaging are not verified.

Submission and prepared-audio requests share the same generation, buffering,
playback, caption, and output owners. Contention policy stays with buffering,
and timing constants stay inside the pipeline package.

Cancellation travels through the same queue and worker boundary. Barge-in
sets a request-local cancellation event, cancels the matching backend request
when possible, and retires only that request's playback sources rather than
aborting the shared output stream. It does not create a second “stop” path that
could leave a backend generation alive. Playback completion is source-aware:
speech completion closes speech captions
without waiting for unrelated SFX overlays, while the global idle transition
still waits for every source and deferred queue-reader handoffs. A completion
marker retains its idle notification until the final playback stage drains, so
readiness and speech cannot leave the runtime in a stale speaking state.
Caption progress forwards revealed-word counts to compatible consumers while
preserving existing two-argument progress callbacks.
Output failures clear the source maps, mark
playback complete, and release any held pipeline lease.
Automatic sleep also waits for every registered playback source, including SFX
overlays, before unloading runtime state. If an unload fails, the model-ready
signal is still released and Celune remains asleep so the wake path can recover.

## Async coordination and blocking boundaries

The global runtime event bus lives in `celune.events.bus`. Core typed events,
API callbacks, playback boundaries, speech-task transitions, and CEDTS packet
metadata publish into its bounded, process-local history. The `/events`
WebSocket and MCP `wait_for` tool subscribe to the same bus. Subscribers own
bounded asyncio queues, and publication from runtime threads schedules delivery
onto each subscriber's event loop without waiting for network clients. Slow
subscribers drop the oldest queued events and receive a `dropped_before` count.
The playback mixer publishes `playback_start` when the first audio block is
submitted to the playback writer, and records `[PLAY] playback_start` in the
debug log. This is a queue handoff boundary, not a measured physical speaker
onset. Speech events include the source ID, `say`/`sing` operation, and request
identity when supplied. `playback_done` follows after that source drains, while
`speech_request_done` follows after every source for one request drains and
reports cancellation. CEDTS publication contains validated packet metadata
only, never raw binary audio payloads. Gradio's mounted
WebSocket remains its own transport, and the per-job task WebSocket remains as
a compatibility surface.

The API task WebSocket uses an `asyncio.Queue` owned by its event loop. Core
callbacks may publish from generation or playback threads through a
thread-safe loop callback, while WebSocket send and receive tasks remain native
async workers. The UI GPU sampler follows the same boundary: its
`nvidia-smi` query uses an asyncio subprocess task, while synchronous footer
renderers read the latest cached sample.

Model inference, audio devices, voice conversion, Persona transcription, VAD,
CEDTS IPC, and other blocking or native operations remain on their
dedicated threads or processes. An async-facing method for one of those
operations does not make the operation native async. It only keeps the caller's
event loop responsive while the synchronous work runs elsewhere.

Celune-owned async wrappers run blocking callables in daemon threads rather
than `asyncio`'s default executor. Cancelling an async wrapper cannot safely
kill arbitrary Python code already executing in a thread, so shutdown first
signals the owning backend or process through its cancellation hook and then
allows the daemon worker to be abandoned without delaying process exit.
`celune.core.concurrency` owns those wrappers and the shared component-lock
manager used by engine, pipeline, and frontend operations.

## Component locks

Reloads and concurrent operations use named component locks for TTS, VC, audio,
Persona, and agent work. A voice/backend/character switch captures a rollback
snapshot before replacing state. If a reload fails, the runtime attempts to
restore the previous working configuration rather than leaving half-loaded
objects exposed.

## Backend isolation

Core application dependencies and backend dependencies are separate. A
`BackendManifest` declares the worker requirements, module/class entrypoint,
Python version, indexes, and fingerprint. The environment manager creates a
per-backend `venv`, records `manifest.json`, and launches the worker with the
matching interpreter. See [Backends](backends.md).

The worker's stdout/stderr is not the control channel. CEDTS control frames,
binary payloads, progress, cancellation, fatal state, and frontend timed
updates are typed and length framed. The TUI publishes timed UI state through
the in-process frontend channel so the WebUI does not maintain a second clock.
See [CEDTS](../formats/cedts.md).

## Persona and agent

Persona keeps bounded short-term history and character-scoped long-term memory.
Agent mode adds planning, schema validation, approvals, and task lifecycle on
top of Persona. The agent can choose only registered tools. Local management is
an explicit opt-in catalog, not a hidden fallback.

## VRAM budgets and profiles

`celune/constants.py` keeps the minimum total capacity for each preset and
subtracts a fixed 2 GiB system reserve to derive Celune's budget. On Windows,
hardware capacity includes the adapter's dedicated memory plus the WDDM
shared-memory limit. Microsoft's formula is
`min(80% of RAM, max(RAM - 16 GiB, 50% of RAM))`. See the [graphics memory
calculation](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/calculating-graphics-memory).
Admission uses current dedicated GPU free memory and shared-memory headroom
above
the system reserve.
`celune/vram.py` resolves the active GPU, backend and artifact revisions,
quantization, model tiers, context limits, and enabled GPU components into an
exact profile key. `VramProfile` stores load, warmup, and inference peaks plus
dtype, quantization, revision, and component metadata. Its runtime report keeps
device totals, per-process driver readings, and backend allocator reports as
separate measurements. `celune/gpu.py` loads NVML at report time and guards the
Windows PDH `GPU Process Memory` fallback behind a Windows platform check. The
TUI renders these readings through the existing RichLog path without parsing
ordinary backend log strings as markup.

At startup, Celune looks for that exact key in `VRAM_PROFILES`. A known profile
is rejected if its peak exceeds the preset budget or the current free memory
after subtracting this process's current allocations and the 2 GiB reserve. A
missing profile only produces a localized warning. Celune proceeds and handles
a runtime CUDA out-of-memory error by releasing partial allocations and
returning generation to an idle state. Windows profile peaks sum the Celune
process tree's dedicated and shared allocations. The stored peak is rounded up
by 0.01 GiB from the two-decimal sample before admission.

The shipped measurements are specific to a Windows NVIDIA GeForce RTX 5070.
TTS quantization was requested for Torch backends but reported inactive, so
those peaks do not assume quantization savings.

| Configuration                                      |     Load |   Warmup | Inference |
|----------------------------------------------------|---------:|---------:|----------:|
| Qwen3 TTS only, xhigh                              | 4.53 GiB | 4.91 GiB |  4.91 GiB |
| dots.tts TTS only, xhigh                           | 5.43 GiB | 6.26 GiB |  6.26 GiB |
| FireRedTTS3 only, xhigh                            | 6.39 GiB | 6.39 GiB |  6.39 GiB |
| Pocket TTS only, xhigh                             | 0.46 GiB | 0.46 GiB |  0.46 GiB |
| Qwen3 TTS, 4B Persona, and on-demand Whisper, high | 8.67 GiB | 9.00 GiB |  9.98 GiB |

The VoxCPM2 run completed, but its exact per-phase peaks were not preserved, so
it remains unprofiled. Other model revisions, normalizer-enabled configurations,
and unmeasured component combinations also remain unprofiled and use the
warning-and-proceed path.

Persona and agent context are capped at 2,048 and 8,192 tokens respectively.
Emotion analysis calls the Qwen text decoder directly with hidden-state
collection and KV caching disabled, retaining only `last_hidden_state`.
Whisper is loaded for a push-to-talk recording and unloaded after its final
queued transcription or cancellation. In a wake session, it is loaded after
activation and remains resident across turns until the listener rearms after
idle or is stopped. Profile keys include the cached Whisper revision. The default
model is pinned to the measured commit, while custom model IDs without a fixed
revision cannot match a measured profile.

An interrupted 8,192-token agent diagnostic reached 20.35 GiB during Persona's
context prefill, before the Needle selector was loaded. The standalone Needle
max-length run used 168 MiB of peak CUDA allocations and 200 MiB reserved. This
does not establish a complete agent profile. Agent configurations remain
unprofiled until Celune can control the Persona context-prefill peak.

TTS quantization defaults to enabled for supported TorchAO backends. Ming3
selects Q8_0 or BF16 GGUF weights directly. CUDA out-of-memory errors do not
trigger BF16 recovery, which could require more memory. The active request fails
with a warning while the runtime remains usable.

Validation uses `python scripts/run_ci.py`. GPU profile records require
sequential measurements of load, warmup, and inference on the target hardware.
Static tests verify profile matching, preset budgets, unknown-profile behavior,
and out-of-memory cleanup without requiring a GPU.

## Shutdown

UI unmount, `^Q`, API shutdown, process-loss detection, and `Celune.close()`
converge on idempotent teardown. Active live recording is stopped, workers are
asked to shut down, streams are closed, models release their state, and event
listeners receive terminal notifications. Pipeline blocking work uses daemon
threads rather than the event loop's default executor, so a cancelled backend
or reload operation cannot make `asyncio.run()` wait for the executor's
300-second join window during restart. The Textual UI also uses daemon threads
for deferred runtime construction and model loading. On Windows, Textual timer
waits use cancellable event-loop sleeps instead of blocking default-executor
threads. These paths let UI shutdown finish without waiting for abandoned
startup work or timer threads. CEDTS backends receive an abort/shutdown request
before their daemon caller is abandoned. Active TTS work is cancelled before
shutdown waits for the model lock. If a CEDTS stream still holds that lock after
one second, the engine terminates its worker so generation blocked before the
first
output cannot prevent shutdown. A fatal state can stop generation
without pretending that the engine is healthy. The fatal WebUI hook requests a
normal Uvicorn shutdown so the ASGI lifespan can complete its cleanup.
The TUI and API await cancellation of the GPU usage sampler so an active
`nvidia-smi` subprocess and its pipes are drained before their event loop stops.
