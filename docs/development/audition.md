# Audition voice-design service

This page documents the isolated Qwen3 VoiceDesign service used by Audition to
create three comparable voice samples without changing Celune's active speech
backend or voice.

## Ownership and boundary

`celune.audition.generation.VoiceDesignGenerator` prepares one generation batch
and its ordered take jobs. `VBackendPipe.middle_batch` owns the ephemeral CEDTS
worker while those jobs run, then releases it. This non-routable batch manager is
separate from the optional operation-routed `VBackendPipe.middle` backend.
`celune.audition.types` defines the request, settings, progress, take, and
batch records. `celune.backends.tts.qwen3`
handles the VoiceDesign-only inference mode. Generation does not call the active
engine's left or right backend, alter its selected voice, write audio files, or
install a voice pack.
`celune.audition.drafts` owns the separate, explicit persistence operation.

The Qwen3 VoiceDesign worker uses native inference with quantization disabled.
Its constructor requires the pinned
`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` model and does not bind an active CEVOICE
bundle. The active TTS worker and its model remain separate.

`celune/ui/audition.py` owns the Textual screen. `celune/ui/app.py` exposes it
through the visible Audition button and `F4`, and opens startup-configured
Audition only after the speech runtime is ready. `celune/ui/interaction.py`
captures the current engine mode when Audition is entered interactively. Escape
stops preview, cancels generation, and restores the speech workspace without
rebuilding the engine. Escape is the screen's only keyboard binding.

The screen runs generation, draft writes, and CECHAR writes on daemon threads
and marshals progress and results back to Textual's event loop. The one-line
status displays setup and generation progress. Preview audio is RMS-matched in a
separate float32 copy, then queued in chunks through the existing SFX playback
path. Take selection and details are read-only. Generated audio stays in memory
until the user explicitly saves one selected take as a draft or CECHAR pack.
Neither save changes the active voice.

## Request and result

`VoiceDesignGenerator(config, log, *, startup_progress_callback=None,
worker_factory=None, middle_slot=None)` accepts Celune configuration, a
`LogCallback`, optional backend-environment progress reporting, an optional
CEDTS-compatible worker factory for tests, and an optional generation batch
slot. The Audition UI passes `VBackendPipe.middle_batch`. Standalone use creates
a private transient slot. Construction does not start a worker or load a model.

`generate(request, *, progress_callback=None) -> VoiceDesignBatch` accepts a
`VoiceDesignRequest` with these fields:

| Field | Contract |
|-------|----------|
| `brief` | Required voice description, 1 to 2,000 characters. |
| `script` | Required shared speech sample, 1 to 5,000 characters. |
| `language` | Qwen3 language name or supported code: Chinese (`zh-cn`), English (`en`), Japanese (`ja`), Korean (`ko`), German (`de`), French (`fr`), Russian (`ru`), Portuguese (`pt`), Spanish (`es`), or Italian (`it`). |
| `base_seed` | Optional integer from 0 through 4,294,967,293. When omitted, the service chooses one. |
| `settings` | One `VoiceDesignSettings` shared by all three takes. |

`VoiceDesignSettings` defaults to 2,048 maximum new tokens, temperature 0.9,
top-k 50, top-p 1.0, repetition penalty 1.05, and 12 codec frames per streamed
chunk. The service also uses the same sampling mode and non-streaming text
conditioning for each take. Maximum new tokens must be 2 through 4,096, top-k
1 through 100, top-p greater than 0 through 1, temperature greater than 0
through 2, and chunk size 1 through 24.

The service generates labels A, B, and C with seeds `base_seed`, `base_seed +
1`, and `base_seed + 2`. The brief, script, language, and settings remain
identical. `VoiceDesignBatch` records the normalized request, model ID, pinned
revision, license identifier, creation time, and three `VoiceDesignTake` values.
Each take contains its label, seed, contiguous normalized `np.float32` audio,
and sample rate. The audio remains in memory for later preview or draft saving.

The optional progress callback receives `VoiceDesignProgress` after each audio
chunk. It identifies the take, its one-based index, total take count, samples
produced, and sample rate. `cancel()` requests cancellation of the active CEDTS
stream. If cancellation happens during model setup or another non-streaming
worker operation, the isolated worker is aborted. A cancelled batch raises
`InterruptedError` and is not returned as a complete A/B/C result.

## Draft persistence

`save_voice_design_draft(batch: VoiceDesignBatch, take_index: int, name: str)
-> Path` writes one selected take as a draft directory under
`app_data_dir() / "audition" / "drafts"`. The path helper
`celune.paths.audition_drafts_dir(create=False) -> Path` resolves this location
in portable and user-local installations. A draft contains `draft.json` and `voice.flac`.
The JSON manifest has `format: "CELUNE_AUDITION_DRAFT"`, version 1, the draft
name and timestamps, model ID/revision/license, the complete generation request
and settings, selected label/seed/source rate/duration, and the audio file's
format, subtype, sample rate, and channel count. The waveform is resampled to
48 kHz stereo and written as PCM24 FLAC. Each save uses a unique directory, and
the finished directory is published only after both files are complete.

Arguments are the completed batch, its zero-based selected-take index, and a
1-to-80-character human-readable name. The function returns the published
folder path. It raises `TypeError` for wrong argument types, `ValueError` for an
invalid name, index, rate, or waveform. It raises `OSError` for filesystem
failures and `RuntimeError` when FLAC encoding fails. It does not create a
CEVOICE pack, invoke CAC, install a pack, or change the active voice.

## CECHAR pack saving

`save_voice_design_pack(batch: VoiceDesignBatch, take_index: int, name: str)
-> Path` writes one selected take as a minimal CECHAR v5 pack in Celune's
user-local `voices` directory. It creates a unique `.cechar` file, validates it
with `CEVoice.open()`, then publishes it. The selected audio becomes one 24 kHz,
mono, PCM16 WAV. The manifest contains the pack name, one default speaking voice,
and the request's shared script as that voice's `reference_text`. CECHAR v5 adds
the required `cesn: null` for the speaking voice. The pack has no `sing` role,
Persona, embeddings, or model-generation provenance. See the
[CEVOICE format specification](../CEVOICE.md) for the canonical manifest
contract.

Arguments are the completed batch, its zero-based selected-take index, and a
1-to-80-character pack name. The function returns the validated pack path. It
raises `TypeError` for wrong argument types, `ValueError` for an invalid index,
name, sample rate, or waveform, `OSError` for filesystem failures, and
`CEVoiceError` if the writer rejects the v5 pack. PCM encoding failures are
reported as `RuntimeError`. For example:

```python
from celune.audition.pack import save_voice_design_pack

pack_path = save_voice_design_pack(batch, 1, "Rook bright tenor")
```

The pack appears in Celune's voice selector but is not activated automatically.
This operation does not retain the model revision, license, seed, voice brief,
or settings. Use draft saving when that full provenance is wanted.

## Model, consent, cache, and VRAM

The model is registered in `celune.registry.tts` at immutable revision
`5ecdb67327fd37bb2e042aab12ff7391903235d3`. Its model-card license is
Apache-2.0. Celune checks the model registry before model access and loads from
the app-managed Hugging Face cache at the pinned revision. Celune's license does
not cover this third-party model.

The service honors Celune's VRAM tier and rejects the low tier. Before model
preload or download, the dedicated worker must report at least 8 GiB of free
dedicated CUDA memory. The batch slot serializes the batch, preloads or reuses
the cached snapshot, loads the model once, and runs all three queued takes on
that worker. The generator unloads the model, then the batch slot closes the
worker or aborts it if graceful shutdown fails. A failed preflight does not
download the model or disturb the active speech runtime.

The Qwen worker environment requires `faster-qwen3-tts>=0.3.2,<0.4.0` for its
streaming VoiceDesign API. The service does not fall back to another model,
backend, CPU inference, or an unpinned repository.

Seeds and settings make a comparison reproducible at the request level. GPU
kernels are not guaranteed to produce bit-identical audio across hardware,
driver, or library versions. Draft manifests preserve the model revision and
full request metadata.

## Errors and side effects

`generate` raises `TypeError` when the request, brief, script, language, or
settings object has the wrong runtime type. It raises `ValueError` for empty or
out-of-range text, unsupported language, seed, or settings values. It raises
`RuntimeError` when the selected VRAM tier, CUDA device, free-memory headroom,
or worker cannot support generation. `NotImplementedError`
indicates that the installed Qwen adapter lacks the required streaming method.
Model access may raise `ModelConsentRequired` or `ModelConsentDeclined` from the
shared registry gate. Cancellation raises `InterruptedError`.

The generation service may create or reuse the Qwen backend environment,
download the pinned model into Celune's Hugging Face cache after the registry
check, and allocate CUDA memory in its isolated worker. Stream cancellation is
cooperative between audio chunks. Cancellation during a non-streaming model
operation aborts the worker. Environment provisioning may finish before the
worker exists and becomes cancellable. The generator unloads model state, and
the batch slot closes or aborts its worker on success, failure, and cancellation.
Generated samples are not persisted by the generation service. Draft saving
writes one explicit selection under app data and never changes the active
speech runtime.

## Example

```python
from celune.audition.drafts import save_voice_design_draft
from celune.audition.generation import VoiceDesignGenerator
from celune.audition.types import VoiceDesignRequest, VoiceDesignSettings

config = {"vram": "high"}
generator = VoiceDesignGenerator(
    config,
    log=lambda message, severity="info": print(f"{severity}: {message}"),
)
batch = generator.generate(
    VoiceDesignRequest(
        brief="A low-register feminine voice, clear and steady with mild airiness.",
        script="Take your time. We can talk through what comes next.",
        language="English",
        base_seed=1200,
        settings=VoiceDesignSettings(max_new_tokens=512),
    )
)
draft_folder = save_voice_design_draft(batch, take_index=1, name="Celeste warm")
print(draft_folder / "draft.json")
```

## Verification and recovery

Run the focused automated coverage through the canonical project CI command:

```powershell
python scripts/run_ci.py
```

The automated suite verifies ordered middle-slot jobs, cleanup after setup,
generation, and close failures, draft metadata, collision-safe publication,
FLAC format/sample rate, invalid-input rejection, and cleanup after an encoder
failure. For this GPU-backed feature, also verify the CEDTS worker can preload
the pinned model, stream a non-empty A/B/C batch, cancel a take, unload the
model, and leave the active voice unchanged. Do not start a live inference
while another workload is using the GPU. If the VRAM preflight fails, close or
unload other GPU workloads and retry. A declined license decision or
unavailable model must not be bypassed.

## See also

- [Model registry and license consent](model-registry.md) for catalog and
  revision rules.
- [CEDTS transport](../formats/cedts.md) for worker isolation and cancellation.
- [Operation modes](../user-guide/modes.md) for the boundary between Audition
  and engine modes.
- [Voice design](../VOICES.md) for existing voice-reference information.
