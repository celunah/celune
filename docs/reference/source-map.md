# Source map

This page maps the repository's implementation packages to the behavior they
own. It is the index to use when a feature needs a precise code entrypoint.

## Runtime and public surfaces

| Path                          | Responsibility                                                                                                    |
|-------------------------------|-------------------------------------------------------------------------------------------------------------------|
| `celune/__init__.py`          | Lazy package exports and build metadata.                                                                          |
| `celune/exceptions.py`        | Canonical Celune-owned exception hierarchy and structured failure metadata.                                       |
| `celune/events/bus.py`        | Bounded, thread-safe runtime event history and async subscriber fan-out.                                          |
| `celune/process/control.py`   | OS-specific requests and listeners for graceful process shutdown and restart.                                     |
| `celune/celune.py`            | Concrete singleton façade, state properties, constructor, and declared public calls.                              |
| `celune/core/lifecycle.py`    | Engine construction, shutdown, cleanup, worker startup, Persona lifecycle, and callbacks.                         |
| `celune/core/loading.py`      | Runtime loading, warmup, normalizer loading, and normalization.                                                   |
| `celune/core/reload.py`       | Backend/character reload transactions, rollback, and language reload coordination.                                |
| `celune/core/voice.py`        | Voice, backend, and CEVOICE changes plus extension setup.                                                         |
| `celune/core/sleep.py`        | Sleep/wake orchestration and runtime restoration.                                                                 |
| `celune/core/speech.py`       | Engine-level speech, audio submission, and SFX entry points coordinated with the pipeline.                        |
| `celune/core/conversation.py` | Persona request orchestration, response delivery, and the conversation worker.                                    |
| `celune/core/agent.py`        | Engine-specific agent coordination and result delivery.                                                           |
| `celune/core/callbacks.py`    | State, callback, status, and event publication helpers.                                                           |
| `celune/core/concurrency.py`  | Shared component ownership locks and daemon-thread async bridging.                                                |
| `celune/audition/drafts.py`     | Collision-safe local draft folders with request provenance and PCM24 FLAC audio.                                  |
| `celune/audition/generation.py` | Isolated Qwen3 VoiceDesign generation, A/B/C seeding, cancellation, and worker cleanup.                            |
| `celune/audition/pack.py`       | Speech-only CECHAR v5 creation from a selected Audition take.                                                       |
| `celune/audition/types.py`      | Audition request, settings, progress, take, and batch records.                                                    |
| `celune/entrypoint.py`        | CLI dispatch, CEVOICE pack commands and file-open startup, doctor, config commands, updates, and UI handoff.       |
| `celune/association.py`       | Per-user Windows CEVOICE/CECHAR/CESN file associations with the packaged launcher.                             |
| `celune/file_open.py`         | Single-instance Windows file forwarding and in-process pack/CESN dispatch.                                     |
| `celune/updater.py`           | Signed compiled updates, Git updates, and launcher handoff.                                                       |
| `celune/signature.py`         | Ed25519 manifest verification and appended keyring handling.                                                      |
| `main.py`                     | Lightweight interpreter-safe launcher.                                                                            |
| `celune/config.py`            | Config coercion, merge/default behavior, logging, device, and environment lookup.                                 |
| `celune/constants.py`         | Names, sample-rate/VRAM/context constants, release-keyring trust anchor, and exit codes.                          |
| `celune/gpu.py`               | NVML device/process telemetry and the guarded Windows GPU Process Memory PDH fallback.                          |
| `celune/vram.py`              | VRAM policy, runtime component aggregation, and separation of device and allocator measurements.                |
| `celune/terminal.py`          | TTY capability, terminal title, and runtime log handling.                                                         |
| `celune/modes.py`             | Operation-mode resolution and mode capability predicates.                                                         |
| `celune/paths.py`             | User data, cache, runtime, draft, pack, output, config, and migration paths.                                      |
| `celune/runtime.py`           | Lazy runtime imports and shared test/headless runtime assembly.                                                   |
| `celune/test.py`              | Lightweight UI test runtime and live agent diagnostics.                                                           |

## Audio and pipeline

| Path                            | Responsibility                                                                                    |
|---------------------------------|---------------------------------------------------------------------------------------------------|
| `celune/pipeline/submission.py` | Speech/audio request submission, prepared audio, singing setup, and SFX requests.                 |
| `celune/pipeline/generation.py` | Generation worker, segmentation, synthesis, and generated chunk handling.                         |
| `celune/pipeline/buffering.py`  | Bounded buffering, contention policy, and release coordination.                                   |
| `celune/pipeline/playback.py`   | Playback workers, stream lifecycle, cancellation, and signal playback.                            |
| `celune/pipeline/captions.py`   | Caption alignment, playback-source tracking, and completion state.                                |
| `celune/pipeline/output.py`     | Saved speech/SFX output and output metadata helpers.                                              |
| `celune/pipeline/timing.py`     | Shared speech-pipeline timing constants.                                                          |
| `celune/english/speech.py`      | English-only text preparation for speech backend input.                                           |
| `celune/english/numbers.py`     | Context-aware English number, date, and identifier pronunciation.                                 |
| `celune/audio/server.py`        | Host audio-server recovery.                                                                       |
| `celune/audio/resampling.py`    | Sample-rate conversion at boundaries.                                                             |
| `celune/audio/dsp.py`           | Pitch/speed support, readiness signals, silence detection, and streaming reverb.                  |
| `celune/vc.py`                  | Stable VC helper entrypoints for normalization, RMS/VAD, live conversion, and diagnostic capture. |
| `celune/modeling.py`            | CeluneNorm loading and quantized autoregressive cache helpers.                                    |
| `celune/glow/core.py`           | Audio reactivity, sleep/wake, lifecycle, and fatal glow state.                                    |
| `celune/glow/registry.py`       | Registered output drivers and capability contract.                                               |
| `celune/glow/ext/openrgb.py`    | Existing OpenRGB output and its device correction.                                               |
| `celune/glow/ext/chroma/kraken.py` | Exact-collection Kraken V4 direct HID output.                                                 |
| `celune/glow/ext/thor660.py`    | Thor 660 profile codec, readback-gated updates, and low-rate writer.                              |
| `celune/glow/ext/thor660_transport.py` | Exact Thor 660 HID profile transport and checksum verification.                             |
| `celune/glow/ext/thor660_wear.py` | Durable Thor 660 worst-page flash-wear accounting.                                              |
| `celune/chroma.py`              | Compatibility import for the glow controller.                                                    |
| `celune/theme/colors.py`        | Built-in themes and pack color integration.                                                       |
| `celune/analysis.py`            | Voice metrics, embedding similarity, traits, assessments, plots, and reports.                     |

## Backend boundary

| Path                                  | Responsibility                                                              |
|---------------------------------------|-----------------------------------------------------------------------------|
| `celune/backends/tts/base.py`         | TTS backend contract and common model/voice behavior.                       |
| `celune/backends/tts/contracts.py`    | Pinned TTS model revisions, weight inventories, and validation helpers.     |
| `celune/backends/tts/quantization.py` | GPU capability selection and contract-approved TorchAO weight quantization. |
| `celune/backends/tts/mini.py`         | Pocket TTS adapter.                                                         |
| `celune/backends/tts/qwen3.py`        | Qwen3 voice-cloning and isolated VoiceDesign streaming adapter.              |
| `celune/backends/tts/firered.py`      | FireRedTTS3 CEDTS adapter, source bootstrap, and BF16 loading.              |
| `celune/backends/tts/voxcpm2.py`      | VoxCPM2 streaming adapter and CFG metadata.                                 |
| `celune/backends/tts/dots/tts.py`     | Celune's forked dots.tts adapter.                                           |
| `celune/backends/tts/audio/cpp.py`    | Shared runtime, download, and streaming support for audio.cpp backends.     |
| `celune/registry/audio/cpp.py`        | Verified audio.cpp GGUF artifacts, checksums, and compatibility metadata.   |
| `celune/backends/tts/soulx/singer.py` | Score-conditioned SoulX-Singer adapter.                                     |
| `celune/backends/tts/ming3.py`        | Native-streaming Ming 3.0 voice-cloning adapter backed by audio.cpp.        |
| `celune/backends/vc/base.py`          | Voice-conversion backend contract.                                          |
| `celune/backends/vc/seedvc.py`        | Seed-VC file and live conversion adapter.                                   |
| `celune/backends/environment.py`      | Per-backend manifests, uv environments, fingerprints, and readiness.        |
| `celune/cedts/remote.py`              | Core-side proxy around a worker process.                                    |
| `celune/cedts/middle.py`              | Non-routable transient worker batches and cleanup lifecycle.                 |
| `celune/cedts/vpipe.py`               | Left/right and opt-in middle routing plus transient batch ownership.          |
| `celune/cedts/worker.py`              | Worker-side operation dispatch and lifecycle.                               |
| `celune/cedts/protocol.py`            | CEDTS serialization, framing, negotiation, and limits.                      |
| `celune/cedts/ui.py`                  | CEDTS-framed TUI-to-WebUI timed-update channel.                             |
| `celune/dataclasses/ui.py`            | Shared timed UI update records.                                             |
| `celune/cedts/bootstrap.py`           | CEDTS worker process bootstrap and isolated import setup.                   |

## Character and Persona

| Path                             | Responsibility                                                                             |
|----------------------------------|--------------------------------------------------------------------------------------------|
| `celune/cevoice/base.py`         | Shared CEVOICE/CECHAR API, bundle model, mutations, lazy assets, and pack selection.       |
| `celune/dataclasses/cevoice.py`  | Persona metadata records parsed from CEVOICE and CECHAR packs.                             |
| `celune/cevoice/v1.py`           | CEVOICE v1 compatibility rules.                                                            |
| `celune/cevoice/v2.py`           | CECHAR v2 compatibility rules.                                                             |
| `celune/cevoice/v3.py`           | CECHAR v3 writer and compatibility rules.                                                  |
| `celune/cevoice/v4.py`           | Indexed CECHAR container, compression, parsing, and v4 validation.                         |
| `celune/cevoice/v5.py`           | CECHAR v5 singing-role schema and writer.                                                  |
| `celune/cevoice/registry.py`     | Repository-bundled default pack names and accepted SHA-256 checksums.                      |
| `celune/cesn.py`                 | CESN parsing, X-SAMPA conversion, singing validation/preparation, and canonical rendering. |
| `celune/persona/runtime.py`      | Model loading, quantization, generation, and context capacity.                             |
| `celune/persona/quantization.py` | Memory-efficient Raon PLE lookup-table quantization.                                       |
| `celune/persona/cache.py`        | Device-aware INT8/FP8 Persona KV-cache storage and dynamic-cache fallback boundary.        |
| `celune/persona/impl.py`         | Configured Persona client and engine integration.                                          |
| `celune/persona/conversation.py` | Persona prompt construction, context, history, memory extraction, and request helpers.     |
| `celune/persona/asr.py`          | Whisper transcription and speech-input lifecycle using shared timestamp records.           |
| `celune/dataclasses/asr.py`      | Shared timestamped speech-recognition records.                                             |
| `celune/persona/capabilities.py` | Text/vision/upload/emotion capability detection.                                           |
| `celune/persona/memory.py`       | Character-scoped JSON memory, semantic retrieval, fallback matching, and filtering.        |
| `celune/persona/emotion.py`      | Emotion model outputs and response-style cues.                                             |
| `celune/persona/prompts.py`      | System/task prompts and routing contracts.                                                 |
| `celune/persona/paths.py`        | Character slug and Persona override paths.                                                 |

## Agent and integrations

| Path                                                               | Responsibility                                                                                               |
|--------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| `celune/agent/runtime.py`                                          | Task state, iteration accounting, approvals, choices, cancellation, and execution.                           |
| `celune/agent/routing.py`                                          | Input/approval/choice/cancellation routing.                                                                  |
| `celune/core/agent.py`                                             | Core-owned coordination between routed requests, engine state, tools, and speech delivery.                   |
| `celune/agent/tools.py`                                            | Typed built-in and optional local-management tool catalog.                                                   |
| `celune/agent/needle/__init__.py`                                  | Public Needle model, checkpoint, and tool-selection package surface.                                         |
| `celune/agent/needle/impl.py`                                      | Registered-tool selection and schema validation.                                                             |
| `celune/agent/needle/checkpoints.py`                               | Needle checkpoint validation/preparation.                                                                    |
| `celune/agent/needle/models.py`                                    | Inference-only PyTorch Needle model implementation.                                                          |
| `celune/agent/persona.py`                                          | Persona-to-agent bridge.                                                                                     |
| `celune/agent/contracts.py`                                        | Public agent data contracts.                                                                                 |
| `celune/extensions/base.py`                                        | Extension context and base class.                                                                            |
| `celune/extensions/manager.py`                                     | Discovery, registration, invocation, and teardown.                                                           |
| `celune/extensions/events.py`                                      | Event names, subscription, and dispatch.                                                                     |
| `celune/dataclasses/events.py`                                     | Event payload dataclasses.                                                                                   |
| `celune/typing/lua.py`                                             | Type aliases and runtime protocols for embedded Lua values and tables.                                       |
| `celune/api.py`                                                    | Documented API entrypoints, FastAPI application wiring, endpoints, WebUI mount, and public-tunnel lifecycle. |
| `celune/server/session.py`                                         | Shared typed API/WebUI session state.                                                                        |
| `celune/server/auth.py`                                            | API authentication and rate limiting.                                                                        |
| `celune/server/jobs.py`                                            | Speech jobs, task subscriptions, and transport audio helpers.                                                |
| `celune/server/limits.py`                                          | Request-body limits for audio uploads.                                                                       |
| `celune/webui/`                                                    | Gradio presentation, actions, and command handlers.                                                          |
| `celune/ui/commands.py`                                            | Slash-command parser and command behavior.                                                                   |
| `celune/ui/log.py`                                                 | Selectable RichLog rendering for plain and explicitly styled text.                                          |
| `celune/ui/app.py`                                                 | Textual application composition, startup pack activation, and presentation hooks.                          |
| `celune/ui/audition.py`                                            | Audition screen, responsive take actions, pack/draft saving, and preview controls.                             |
| `celune/ui/capture.py`, `runtime.py`, `interaction.py`, `theme.py` | Textual recording, startup/runtime, interaction, and theme workflows.                                        |
| `celune/ui/headless.py`                                            | Non-interactive log/status surface.                                                                          |

## Scripts and bundled data

| Path                                            | Responsibility                                                                                  |
|-------------------------------------------------|-------------------------------------------------------------------------------------------------|
| `scripts/cac.py`                                | Interactive/simple CEVOICE pack creator.                                                        |
| `scripts/run_ci.py`                             | Canonical Windows-safe CI process wrapper.                                                      |
| `scripts/update_docstrings.py`                  | Docstring coverage helper. Inspect its diff for mechanical collateral.                          |
| `CMakeLists.txt`, `CMakePresets.json`, `cmake/` | Pinned libsodium build, native launcher verification, Nuitka core build, and release packaging. |
| `scripts/make_signing_key.py`                   | Protected release/root key setup, trust-pin synchronization, and signed preset configuration.   |
| `scripts/append_release_keyring.py`             | Root-sign and append the release-key catalog to the launcher.                                   |
| `scripts/celune-bin.cmd`                        | Windows compiled-binary handoff.                                                                |
| `scripts/ci_warnings.py`                        | CI warning annotations.                                                                         |
| `scripts/write_update_manifest.py`              | Release update metadata.                                                                        |
| `launcher/release_keys.h`                       | Empty source-build header; signed builds generate root trust only under the build directory.       |
| `celune/lang/`                                  | Localized runtime strings.                                                                      |
| `voices/`                                       | Bundled CEVOICE packs.                                                                          |

The tests mirror these boundaries: `tests/core/`, `tests/pipeline/`,
`tests/persona/`, `tests/agent/`, `tests/agent/needle/`, `tests/backends/`,
`tests/server/`, and `tests/ui/`. Standalone CEVOICE and CESN tests remain under
`tests/` because those packages are cohesive modules with their own contracts.
