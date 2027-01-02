# Backends

This page describes how the application resolves, launches, and extends its
text-to-speech and voice-conversion backends.

## Backend environments

Normal startup resolves a registered backend ID through `resolve_backend()`,
which creates a `RemoteBackendProxy` and runs it in the manifest-specific CEDTS
worker environment. This applies to `mini` as well as GPU backends. Core modules
must not import backend-specific packages at startup. Before configuring the
worker environment, Celune validates the active runtime's hardware
requirements. GPU backends fail before dependency setup on unsupported
systems. Mini remains usable on CPU-only systems and bypasses the GPU
requirement.

Passing a backend class or instance to `resolve_backend()` is the explicit
in-process path. It constructs or binds that implementation in the current
application environment and does not create a managed worker environment.
Inference modes such as `native` and `audio_cpp` are worker runtime choices,
not application-versus-worker selection.

`BackendEnvironmentManager` in `celune/backends/environment.py` stores each
worker environment under its backend and manifest fingerprint. After the
current environment is ready, it removes older fingerprinted environments for
that backend. If installation fails, the prior environment remains available.
Worker setup gives uv a 300-second HTTP read timeout for package downloads and
a separate 900-second timeout for the full uv operation.
`tests/backends/test_environment.py` covers this cleanup behavior.

The packaged `celune` launcher, `python main.py`, and `python -m celune`
expose the same internal `cedts` entry point. `RemoteBackendProxy` launches it
under the selected backend environment's Python as
`python -m celune cedts --backend <id>`, followed by backend options and the
platform's inherited binary-channel descriptors. The worker receives these
arguments unchanged and owns the CEDTS handshake and
request loop. Do not launch the worker without the core-created pipe or handle
pair. The packaged `celune/` source remains necessary: each worker runs in its
own Python environment and imports the shared worker and adapter modules from
the runtime root. The compiled core is not a substitute for these isolated
Python dependencies.

CEDTS worker startup distinguishes a missing initial handshake from invalid
client input and reports the typed stream error. See [CEDTS
transport](../formats/cedts.md#handshake)
for the timeout and invalid-client conditions.

## Registered manifests

| ID            | Kind | Worker                                          | Extra requirements                                                                                                                          |
|---------------|------|-------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| `mini`        | TTS  | `celune.backends.tts.mini:Mini`                 | `pocket-tts>=3.2.0`                                                                                                                         |
| `qwen3`       | TTS  | `celune.backends.tts.qwen3:Qwen3`               | `faster-qwen3-tts>=0.2.4`                                                                                                                   |
| `fireredtts3` | TTS  | `celune.backends.tts.firered:FireRedTTS3`       | FireRedTTS3 source, Transformers 5.6.2, and TorchCodec 0.16.0. BF16 transformer path with PyTorch SDPA and latent streaming.                |
| `dotstts`     | TTS  | `celune.backends.tts.dots.tts:DotsTtsMF`        | Celune's `dots.tts` fork. Python 3.13.                                                                                                      |
| `voxcpm2`     | TTS  | `celune.backends.tts.voxcpm2:VoxCPM2`           | Celune's VoxCPM `fix/latent-consistency` branch. Python 3.13.                                                                               |
| `ming3`       | TTS  | `celune.backends.tts.ming3:Ming3`               | Multilingual Ming 3.0 voice cloning through audio.cpp v0.9.8-mr3-acemusic's native streaming CUDA server.                                   |
| `zonos3`      | TTS  | `celune.backends.tts.zonos3:Zonos3`             | ZONOS3-Mini reference model with progressive PCM callbacks. Python 3.13 and PyTorch 2.9.1 CUDA 12.8.                                        |
| `soulxsinger` | TTS  | `celune.backends.tts.soulx.singer:SoulXSinger`  | Score-conditioned singing. Python 3.13, pinned upstream source and Transformers 4.45.2, `iso639-lang` for CESN, explicit English IPA, CUDA. |
| `seed-vc`     | VC   | `celune.backends.vc.seedvc:CeluneSeedVCBackend` | Celune's Seed-VC fork.                                                                                                                      |

Most workers share a compatibility baseline that includes GitPython for
Celune's shared repository helpers, Hugging Face Hub and `hf-xet`, Transformers
below 5, Lingua, librosa, llvmlite, NumPy/Numba, Pillow, platformdirs, psutil,
sounddevice, soundfile, and Zstandard. They also use the CEDTS-compatible
PyTorch 2.11 CUDA 12.8 worker stack.
Ming3 uses the shared worker environment for Celune integration and starts a
pinned audio.cpp v0.9.8-mr3-acemusic CUDA server as a child process. On
Windows it downloads the CUDA 13.3 binary and runtime archives. On Linux it uses
the CUDA 12.8 Colab server bundle. The server runs only on loopback and is
stopped when the backend runtime is released. The Ming weights are converted
GGUF packages from
[audio-cpp](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF), pinned
separately from the official
[Ming 3.0 model card](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B).
The model's MIT license applies to the weights. Celune's source license does not
replace third-party model terms.
FireRedTTS3 is intentionally separate from that Hugging Face portion: its
manifest uses `huggingface-hub>=1.5.0,<2.0.0` and `transformers==5.6.2`, which
cannot be resolved alongside the shared Hub-below-1 and Transformers-below-5
constraints. The core project's `cu128`, `cu130`, `cu132`, and `cu134` extras
select an explicit PyTorch index and compatible `torch`, `torchaudio`, and
`torchvision` ranges. Each also includes Silero VAD, which uses PyTorch's
TorchScript `torch.jit.load` API. `cu132` is the recommended default. There is
no unconditional Torch dependency, so a sync without a CUDA extra cannot fall
back to PyPI's CPU build. Use exactly one CUDA extra with `uv sync` to select
its matching GPU build. The CUDA extras are mutually exclusive. The
core and backend environments are intentionally not the same lockfile. PyTorch does
publish every release for every CUDA index, so check the
[release compatibility
matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)
and resolve the complete stack before changing the lockfile. For PyTorch 2.15,
CUDA 13.2 is stable and CUDA 13.4 is experimental. DotsTTS, VoxCPM2,
ZONOS3-Mini, and SoulX-Singer have each passed a real CEDTS load-and-generation
check under Python 3.13. SoulX-Singer now pins Transformers 4.45.2: its
original 4.41.2 and Tokenizers 0.19.1 combination did not install on Windows
Python 3.13, while 4.45.2 installed and completed inference with Celune's
pinned adapter. Transformers emits an upstream attention API transition
warning, but the tested score-generation path succeeds.

## Runtime slots

`CeluneBackendState` owns the persistent left and right backend candidates and
one `VBackendPipe` registry. The left slot accepts an initialized TTS or VC
runtime. The right slot accepts an initialized singing TTS runtime only. The
core-owned middle slot accepts any supported TTS, VC, or singing runtime
for an ephemeral job and is not exposed through the public slot controls.
Operation routing is opt-in for this slot, so bookkeeping-only or
voice-design-only workers cannot become ordinary speech fallbacks by being
registered. Startup loads and warms each eligible runtime independently, then
publishes it to the pipe. A failed slot is disposed without invalidating
another loaded slot. Startup is fatal only when no supported runtime slot is
available.

`VBackendPipe.middle` is an optional routed backend slot. It can accept TTS,
VC, or singing backends, but only operations explicitly enabled at assignment
are routed through it. One-shot speech uses it as a `say` fallback. By default,
it is bookkeeping-only and does not satisfy runtime availability or operation
routing.

`VBackendPipe.middle_batch` is a separate, non-routable manager for ephemeral
generation workers. It serializes batches, retains their ordered jobs with the
worker, and releases model and worker resources when a batch completes, fails,
or is cancelled. Audition uses this manager without changing the routed middle,
left, or right slots.

VC occupies the left slot and masks, but does not erase, a singer assigned to
the right. Clearing or replacing left VC can make that singer available again.
An empty left slot with a loaded singer is a valid, but degraded runtime, and it
does not provide speech. Consumers should check operation-specific pipe
availability rather than infer it from the configured backend name.

The `right_backend` config key selects the optional singing runtime. For
compatibility, a singing backend selected through the legacy left `backend`
setting is migrated to the right, with the VRAM preset's default TTS backend
selected for the left. Selecting both forms is rejected as ambiguous. The
configuration contract is documented in
[Configuration](../user-guide/configuration.md#tts-vc-and-singing-slots).

Core operations route by role: `say` prefers left TTS, `sing` prefers the
right singer, and `convert` prefers left VC. If the matching persistent slot is
empty, an operation may resolve a compatible routed middle backend only when
that operation is explicitly enabled. One-shot CLI assigns its TTS runtime to
the middle slot with `say` enabled and clears it during shutdown. Audition uses
the separate `middle_batch` manager, which is not exposed to operation routing.
The negotiated worker version constrains slot assignment instead of changing
public operation routing: legacy 1.x workers can serve left or middle TTS/VC,
while singing requires a CEDTS 2.0 worker. In-process backends have no worker
connection and use the current runtime contract. Public speech methods remain
present when an operation is unavailable.

`VBackendPipe.assign(name, kind, backend, operations=()) -> None` validates
and publishes a backend. The optional `operations` tuple is configurable only
for the middle slot. An empty tuple keeps the backend registered for
bookkeeping only. The operation allow-list must match the backend role: TTS
may enable `say`, VC may enable `convert`, and singing may enable `sing`. For
example:

```python
pipe.assign("middle", "tts", backend, operations=("say",))
```

A mismatched operation or unsupported worker version raises `ValueError`.
See the [Python API](../reference/public-api.md#speech-and-persona) for call
signatures and the [CEDTS transport contract](../formats/cedts.md) for
per-worker version negotiation and compatibility.

### Concurrent synthesis and ordered playback

Speech submissions receive a monotonically increasing sequence while they are
inserted into the FIFO text queue. The generation worker dispatches requests
independently and serializes model access within each backend slot. The shared
inference scheduler permits the left and right speech lanes to overlap while
keeping Persona inference exclusive. Request-local reverb and per-slot adaptive
buffer estimates prevent mutable DSP and throughput state from crossing lanes.

Host audio is staged until its utterance owns the playback turn. The turn passes
only after the source's mixer buffers and pending writer audio drain, so later
speech cannot overlap or overtake earlier speech even when synthesis completes
out of order. Unrelated sources such as SFX may still mix with speech. Client
stream delivery remains independent of host playback order. A shared speech
pipeline lease stays held until all submitted host sources complete. Shutdown
waits for generation tasks and caption alignment before forwarding the audio
sentinel, including audio staged behind an earlier source.

`tests/pipeline/test_sequencing.py` covers out-of-order staging, non-overlapping
host output, cancellation, and independent backend dispatch. The existing
mixed-source test in `tests/pipeline/test_basics.py` protects intentional SFX
mixing.

## Backend behavior

### ZONOS3-Mini

`zonos3` adapts the Apache-2.0 [ZONOS3-Mini
model](https://huggingface.co/Zyphra/ZONOS3-Mini) through Zyphra's pinned
[PyTorch reference
implementation](https://github.com/Zyphra/ZONOS3-Mini/tree/a50e14117d99181ba7f28047b451ba03ba1a09a9/model).
The model snapshot is pinned to Hugging Face revision
`2921b8821772b0bd10a04456863d21abf9d2f283`. The upstream Python package is MIT
licensed, separately from the Apache-2.0 model weights.

The backend uses Python 3.13 and a separate PyTorch 2.9.1 CUDA 12.8 environment
to match the reference package's torchaudio and Transformers constraints. Its
worker manifest also installs Celune's shared CEDTS runtime dependencies,
including Lingua language detection. It clones from the active CEVOICE/CECHAR
reference WAV in speaker-embedding mode. ZONOS3 does not need the voice pack's
reference transcript. Celune's language detector maps to the model's 43
languages, and missing or unsupported codes fall back to US English.

The pinned upstream package caps `pyicu-wheels` below 2.15. On Windows, Celune
uses the available [2.15.2 wheel](https://pypi.org/project/pyicu-wheels/2.15.2/)
through a `uv` resolver override. Other platforms keep the upstream range.

The first model download is about 11 GB. It includes the 1.77 GB language model
and the matched codec's 7.96 GB generator checkpoint, teacher, decoder,
tokenizer, pause rows, and speaker encoder. The language model loads in BF16 on
CUDA. Celune preloads the matched decoder during model loading and defaults it
to the language model's CUDA device for faster progressive decoding. If it does
not fit, Celune clears the failed allocation and retries on CPU. Set
`ZONOS3_AUDIO_CODEC_DEVICE` to `cpu`, `cuda`, or a device such as `cuda:1` to
override automatic placement. The reference implementation emits progressive PCM
chunks through its `on_audio` callback. Celune forwards these callbacks through
a bounded producer thread as normalized float32 audio at 44.1 kHz.

Pinned `hf://` asset URIs reject lexical path traversal. Celune keeps paths
inside the snapshot unresolved so Hugging Face cache symlinks can reach their
adjacent blob store.

ZONOS3 has both native and audio.cpp inference paths. The verified audio.cpp
package and its offline-mode limitations are documented in the
[inference runtime guide](inference-runtimes.md#tts-compatibility).

### Qwen3

`qwen3` streams at 12.5 chunks per second and supports `zh-cn`, `en`, `ja`,
`ko`, `de`, `fr`, `ru`, `pt`, `es`, and `it`. Medium and larger VRAM presets use
the 1.7B clone model. Low VRAM can select the 0.6B model. It reads a CEVOICE
reference WAV and per-voice transcript. The backend-specific
`backend_options.qwen3.x_vector_only` setting favors identity stability over
full reference expressiveness.

### Mini

`mini` adapts Pocket TTS 3.2.0 or newer, streams at 12.5 chunks per second, and
supports English, French, German, Italian, Portuguese, and Spanish. Version
3.2.0 adds the 24-layer French model used by Celune's pinned snapshot
([upstream
release](https://github.com/kyutai-labs/pocket-tts/releases/tag/v3.2.0)).
The application matches each snapshot language variant to its corresponding
package config, which keeps the model architecture aligned with its weights.
The Mini adapter uses `lsd_decode_steps=2` with the pre-3.0.0 API and
`sampler_decode_steps=2` with the 3.0.0-or-newer API. Generated model configs
select the matching tokenizer loader for either the JSON tokenizer or
SentencePiece model stored in the
snapshot. Mini remains the supported CPU-friendly path and uses pack reference
data for cloning. If a language-specific reload fails during generation,
The runtime clears the model reference and enters a fatal state instead of
continuing with a stale model.

### FireRedTTS3

`fireredtts3` adapts the FireRedTTS3 base model for zero-shot voice cloning
across 24 languages and 21 Chinese dialect tags. It consumes the active voice's
complete reference WAV and exact `reference_text`, then streams progressive 24
kHz
audio chunks to the CEDTS worker. FireRed's autoregressive core emits four
RedAE frames per generation step. The backend runtime keeps the RedAE decoder's
Qwen3 KV cache and incrementally overlap-adds the decoder's ISTFT frames,
forwarding each newly stable audio segment without waiting for the final
waveform. The runtime loads the RedAE and transformer checkpoints directly in
BF16 before moving them to CUDA, then runs FireRed generation under BF16
autocast
to keep the FP32 prompt tensors compatible with the loaded model. During
construction,
every FireRed Qwen configuration that requests `flash_attention_2` is replaced
with PyTorch SDPA. The backend reports model-construction stages through the
CEDTS progress and log callbacks, so a blocking load remains observable. The
source and Transformers modules are primed before the worker announces
readiness. This keeps their native SciPy imports out of the CEDTS request
thread on Windows without loading model weights during worker startup. The
official source-only repository is downloaded into Celune runtime data on first
use, and the model snapshot is cached through Hugging Face Hub. This backend
therefore does not build or require the unsupported `flash-attn` package.
Its redundant upstream text-front-end completion notice is filtered through
Celune's shared runtime log suppression list. Fallback warnings and failures
remain visible.

### VoxCPM2

`voxcpm2` streams at 6.25 chunks per second and covers the multilingual list
implemented by the adapter, including Polish, English, Chinese, Japanese,
Korean, and many European and Southeast Asian languages. It uses reference WAV
plus a positive per-voice `cfg_scale`. Native build tooling may be required by
its dependencies. The isolated backend environment installs Celune's
`fix/latent-consistency` branch, which provides the streaming and voice-anchor
interfaces used by the adapter.

### dots.tts MF

`dotstts` is a 6.25-chunk-per-second diffusion backend using Celune's fork of
the upstream package. It receives the complete reference WAV because the
runtime identifies and removes its prompt span before yielding generated audio.
Truncating the WAV while keeping its full transcript can make the prompt tail
appear in the response. Use the fork declared by the manifest. The upstream
package can carry incompatible build requirements.

### Ming3

`ming3` adapts the official [Ming 3.0 TTS 0.5B
model](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) and the pinned
[audio.cpp v0.9.8-mr3-acemusic runtime](https://github.com/0xShug0/audio.cpp/tree/v0.9.8-mr3-acemusic).
The official Python wrapper collects the complete waveform before returning.
Celune instead uses audio.cpp's `streaming` session and server-sent PCM deltas,
which arrive while acoustic generation is active. This meets the backend's
model-time streaming contract without patching the Python package.

The backend supports Chinese, English, Japanese, Korean, German, French, and
Spanish. It clones from the active CEVOICE/CECHAR voice's reference WAV and
exact
`reference_text`. The server runs one request at a time on the active CUDA
device, binds only to loopback, eagerly loads one selected GGUF, and is owned by
the CEDTS backend runtime. The application downloads and verifies the pinned
Windows CUDA 13.3 binary and runtime packages or the Linux CUDA 12.8 Colab
server bundle, then stores them under application data. The backend selects
Q8_0 weights when `quantize: true` and BF16 weights when quantization is disabled.
A load failure does not silently switch the selected precision. The model card
is MIT-licensed. Its usage disclaimer does not mark it research-only or
non-commercial.

When Celune's language is `Auto`, the submission pipeline uses Lingua to detect
the text language. Ming receives that detected language when supported and falls
back to English for unsupported or unrecognized values. It does not use Qwen3's
`Auto` language token.

| Celune quantization | Package   | Download size |
|---------------------|-----------|--------------:|
| Enabled (`true`)    | Q8_0 GGUF |       1.74 GB |
| Disabled (`false`)  | BF16 GGUF |       3.00 GB |

Startup downloads the selected model package and native runtime during
`preload_models`. The `load_model` call waits for the server to report that the
model is resident. Generation decodes SSE PCM deltas into Celune's normalized
float32 44.1 kHz audio chunks and rejects an empty, incomplete, too-short, or
implausibly long response. The runtime log is retained in Celune's temporary
data directory when server startup or inference fails.

### SoulX-Singer

`soulxsinger` implements the score-controlled path from the
[SoulX-Singer model](https://huggingface.co/Soul-AILab/SoulX-Singer) and its
[pinned upstream
source](https://github.com/Soul-AILab/SoulX-Singer/tree/81aeb3ae772c70093c3de74dc23c92d983801ae4).
The model repository is licensed under Apache-2.0. Its terms are separate from
Celune's source license. The registry pins both model weights and source code.
The worker downloads only `config.yaml` and the selected checkpoint from its
reviewed model revision, then strictly loads the state dictionary with
`weights_only=True`. The original `model.pt` retains its existing model and
source revisions, including offline cache compatibility. The registry lists the
original and MeanFlow checkpoint commits separately. Cache lookup and consent
resolve the selected commit against those explicit pins, and reject any other
revision for this built-in repository.

In `gguf` inference mode, Celune can load the verified audio.cpp SVS package
for this backend. It writes the reference and target score metadata required by
upstream and uses the offline task endpoint, returning one complete WAV per
CESN section. The audio.cpp path is score-controlled only. `streaming`,
`high_precision`, and MeanFlow remain native-only and select the native adapter
when requested. Celune exposes SVS here, not upstream's separate SVC task. See
the [inference runtime guide](inference-runtimes.md#tts-compatibility) for the
artifact revision and format details.

The optional MeanFlow variant selects `model-mf.pt` from the
[distilled model revision](https://huggingface.co/Soul-AILab/SoulX-Singer/tree/ecbb8cd605dcd557e15637b3327230cd933dcad8)
and uses the immutable
[upstream contributor patch](https://github.com/Soul-AILab/SoulX-Singer/pull/52)
at commit `c6cffefe012bc31de9271d39daf4b7064846fede`, fetched from the official
repository. It is not merged upstream as of this integration. The worker keeps
the original source revision separate. Celune attaches the interval projection
before strict checkpoint loading, rejects mismatched variants, and uses the
upstream two-dimensional time conditioning and left-endpoint sampler. The model
weights remain FP32, with selective CUDA autocast rather than blanket FP16.
The original CFM path keeps the existing FP16 behavior. MeanFlow's guidance is
fixed at zero, with any positive integer step count selected through the backend
option (8 by default). Four and eight are useful comparison points, while other
counts are experimental. No modified checkpoint, voice reference, or weights are
distributed with Celune.

Preloading also prepares the selected pinned source checkout. High-precision
mode additionally downloads
the pinned `rmvpe/rmvpe.pt` checkpoint from the
[SoulX-Singer preprocessing
model](https://huggingface.co/Soul-AILab/SoulX-Singer-Preprocess),
which is also listed under its Apache-2.0 license. That checkpoint is not
downloaded when score mode is selected. The score author supplies IPA directly,
so the worker does not install or download G2P dictionaries. On Windows, the
isolated SoulX worker defaults `OPENBLAS_NUM_THREADS` to `1` unless the host
already sets it, limiting BLAS thread oversubscription.
During worker startup, SoulX imports its pinned model and processor modules
before CEDTS starts handling requests. Model loading reuses those cached modules
and reports numeric progress through config and checkpoint loading, weight
application, CUDA transfer, and score-processor setup without logging each
internal step. Direct callers still load the pinned modules on demand.
The score processor decodes its reference WAV through `soundfile` and calls
`torchaudio.functional.resample` only when resampling is needed, so this path
does not require TorchCodec or FFmpeg.
Concurrent worker startups serialize checkout preparation with a cross-process
lock. Each worker rechecks the pinned checkout after acquiring the lock, so a
worker can reuse a checkout another process just installed. The checkout is
cloned directly into its revision directory while holding the lock, avoiding a
directory rename that Windows can reject while another process scans the tree.
An incomplete checkout is removed before the next installation attempt.

The backend accepts English CESN and requires an active CECHAR v5 pack with a
hidden `sing` WAV and `cesn` reference. It uses that reference as the prompt,
converts each explicitly supplied IPA syllable into the model's English
ARPAbet inventory, maps pitches to MIDI note numbers, and converts CESN beat
lengths to seconds using each section's BPM. It does not infer pronunciation or
syllable boundaries from the lyric spelling. Unsupported IPA sounds raise a
backend error before model inference. See the [CESN format](../formats/cesn.md)
for the notation and conversion behavior.
Changes in singer, tempo, key, or scale remain section boundaries. By default,
the model synthesizes each section in one call and Celune concatenates the
resulting audio. Long results are emitted as sub-megabyte CEDTS frames after
inference, so `streaming: false` still waits for the full section before yielding
audio. With `backend_options.soulxsinger.streaming: true`, Celune
splits sections at event boundaries around 1.92 seconds (three default TTS
chunk lengths), keeping ties and slurs intact, then yields each completed inference
chunk for playback. At a boundary between adjacent pitched events, the next inference
repeats the preceding event as context, trims that duplicate from its output,
and crossfades 80 ms of the shared note. If the new event repeats the same
phones or continues the same vowel, the adapter marks that internal seam as a
continuation rather than a fresh onset. A boundary beside a rest is left
untouched. Chunk lengths follow cumulative CESN frame positions, preventing
per-call rounding from shortening a long score. Every chunk remains a complete
SoulX inference call. Celune does not stream from inside the model's
reverse-diffusion pass. Chunked inference can still reset expression and adds
model calls plus onset and continuation context, so it remains opt-in. See
[backend-specific
options](../user-guide/configuration.md#backend-specific-options)
for the configuration contract. By default, each section uses one
score-conditioned inference pass. With
`backend_options.soulxsinger.high_precision: true`, Celune first makes a
score-conditioned teacher pass, extracts its framewise F0 with RMVPE, recenters
each note's median pitch on the written CESN pitch, then performs a second
melody-conditioned pass. This keeps the score's note centers while retaining
within-note pitch movement from the teacher performance. Celune bridges RMVPE
unvoiced gaps up to 60 ms inside a pitched event. For a single-vowel event, it
bridges bounded gaps and fills leading or trailing gaps up to 800 ms by holding
the nearest voiced frequency. It preserves note-edge gaps in consonant-bearing
events and all gaps longer than those limits. Rests remain unvoiced, and a note
with no detected F0 still falls back to its written pitch. The singer reference
uses its measured F0 track, cached with its prompt tensors. High-precision mode
therefore takes longer and uses more memory than the default score path.
Each section is conditioned with a two-second leading rest so the first sung
event is not placed at the model's generation boundary. Celune removes those
rest samples and their F0 frames before returning audio, preserving the written
score timing.

The startup probe is CESN notation with explicit `[bpm:120,key:c,scale:major]`
metadata and the synthetic note `[a4:4][ɑ] Ah`. A singing backend rejects input
without any note or rest event with `No CESN notation found.` It requires a CUDA
GPU. If the source checkout, model weights, or singing reference cannot be
prepared, the backend raises an English technical error and does not synthesize
the request.

## Generation timing and reference reuse

The speech pipeline owns the canonical `TTFC` measurement. Its clock starts
when Celune enqueues a `SpeechRequest` and records the first nonempty,
non-silent audio chunk after sample-rate conversion and configured DSP,
immediately before buffering it. This includes speech-queue wait, inference
scheduler wait, backend chunk aggregation, conversion, and DSP. Backend
`first_chunk_time` metadata does not override this value. Generation speed and
RTF use a separate timer that begins when the worker starts processing, so
request-queue delay does not make model throughput appear slower. `TTFC`
measures audio ready for the playback buffer. It does not measure when playback
becomes audible.

`TTFP` records when the output writer begins writing the first mixed block.
Device playback and audible onset follow that marker.

At the debug log level, Celune also reports request wait, text preparation,
normalization, inference wait, language resolution and reload, backend first
frame, core audio processing, adaptive buffering, playback dispatch, and output
queue wait. Request wait runs from submission until generation starts, including
any wait for model readiness. Backend first-frame time includes backend and
worker transport latency. Core audio processing runs from that frame until
Celune has the first usable chunk. Adaptive buffering then runs until the audio
enters the playback queue. Playback dispatch runs from there until the mixed
block is queued for output, and output queue wait measures until the writer
starts writing it. These breakdown lines and the generation duration/speed
summary are hidden at info and verbose levels. `TTFC` and `TTFP` remain the
latency summaries there.

Streaming adapters retain their configured chunk batches and final-chunk
metadata. Once the first batch is ready, they release it when the next
nonempty backend chunk arrives instead of waiting for a complete second batch.
This preserves final-chunk reporting while reducing the initial buffering delay.

Reference audio truncated to Celune's ten-second limit is reused while its
resolved path, modification time, and size remain unchanged. FireRedTTS3 also
caches each loaded voice's resampled prompt latents and speaker embedding while
the model is loaded. Its feature cache retains up to four references and clears
on model unload.

## Model weight contracts

`celune.backends.tts.contracts` records the pinned Hugging Face revision and
weight inventory for every supported TTS backend. Each safetensors artifact is
identified by its expected size and SHA-256 digest, then described by its
tensor count, parameter count, dtype distribution, and canonical tensor
inventory digest. The inventory digest covers tensor names, shapes, and dtypes.
It lets a worker reject missing, unexpected, or structurally changed weights
without embedding a several-thousand-name list in the source tree.

The contract includes the currently supported model variants:

- Pocket TTS uses `lunahr/pocket-tts-ungated`, not the gated upstream
  repository. Its language variants are separate contracts because the
  current French `french_24l` artifact has a different tensor inventory from
  the other selected language artifacts.
- Qwen3 includes both the 0.6B and 1.7B Base checkpoints and their shared F32
  speech tokenizer.
- FireRedTTS3 records the upstream F32 source inventories separately from its
  runtime dtype rules: the Qwen backbone, stop head, and RedAE encoder are
  BF16, while the flow and decoder paths remain F32.
- Ming3 uses separate pinned BF16 and Q8_0 GGUF artifacts from the audio.cpp
  package repository. The source model card remains the consent and license
  identity.

`validate_safetensors_artifact` validates a cached artifact without loading
its tensors into VRAM. `validate_model_state` validates a loaded component's
exact structural inventory, runtime dtypes, parameter count, and finite values.
Both validators raise `celune.exceptions.InvalidCheckpoint` on failure. The
exception exposes the backend, checkpoint filename and path, and when a
specific tensor is responsible, the tensor name, owning layer, shape, dtype,
expected dtype and actual dtype. Contract lookup failures remain
`ModelContractError` because they indicate a missing Celune contract rather
than a corrupt checkpoint.
Each quantizable component also carries a `QuantizationRule`. It lists the
linear-module suffixes that are safe for weight-only conversion and explicit
module names that must remain at their contract dtype. The runtime validates
the BF16 state before conversion and calls `validate_model_state` again with
`allow_quantized=True` afterward. That mode permits only approved INT8/FP8
weights and continues checking counts, parameter totals, runtime dtypes for
other tensors, and finite values. `celune.backends.tts.quantization` selects
INT8 for Ampere (`sm80`/`sm86`) and FP8 for `sm89` or newer, using TorchAO's
version-2 weight-only configs. It does not quantize embeddings, norms, output
heads, speaker-conditioning paths, or vocoders. Conversion releases the
temporary pre-quantization state references before TorchAO replaces weights.
The heavy VoxCPM2, dots.tts, and FireRedTTS3 loaders construct the model on
CPU, quantize the contract-approved components there, and transfer the single
resulting model to CUDA once. This prevents the full BF16 model and its
quantized replacement from overlapping in VRAM during conversion. The lighter
backends retain their existing load order. After conversion Celune clears
unreferenced CUDA cache blocks, so the runtime retains only the quantized model
storage and backend-required unquantized components in VRAM.
Component resolution checks the contract component name on the backend wrapper
and its nested `model` before falling back to a native root module. This keeps
TorchAO scoped to the declared component, for example, Pocket TTS's `flow_lm`
or dots.tts's `core` instead of quantizing a wrapper that also owns a vocoder
or speaker encoder.

When importing or using integrations that may load TorchAO, Celune skips only
the redundant pytree registration for Enum classes that the active PyTorch
version already supports as opaque compile values. Other TorchAO constant
registrations remain unchanged, so this compatibility path removes the known
`register_constant()` deprecation warning without disabling quantization. The
Transformers imports are also deferred into this boundary because its
quantizer registry can import TorchAO eagerly. The same boundary covers the
lazy Qwen3 voice-embedding model used by post-speech voice analysis.
The isolated worker log bridge also suppresses the known TorchAO invalid-escape
source warning and PyTorch's Windows/macOS redirect-support note. Backend
tracebacks and actionable errors remain visible.

Runtime KV-cache quantization is separate from TorchAO's weight-only policy.
With `quantize_kv_cache: true`, Persona and the Qwen3 and FireRedTTS3 decoder
caches store older full-attention keys and values as INT8 on Ampere or FP8 on
`sm89+`, while keeping a short recent-token tail in the model's compute dtype.
Attention receives dequantized values in that dtype. Qwen3 uses its dynamic
quantized cache for prompt prefill and transfers it into fixed-capacity
quantized storage for CUDA-graph decoding. The graph cache keeps the recent
tail in the computing dtype and uses a shared dense workspace for attention.
Older keys and values remain INT8 or FP8 in resident cache storage. When cache
construction is unsupported by the device or cache layout, Qwen3 keeps its
native graph cache. If an installed Qwen API lacks Celune's graph-cache adapter
surface, Qwen3 retains the dynamic quantized-cache fallback.

VoxCPM2 uses two custom static MiniCPM caches, so its adapter supplies compact
prefix storage and dequantizes each prefix for attention while preserving the
existing cache capacity bound. Mini/Pocket TTS, dots.tts MeanFlow, and Ming3 do
not use autoregressive KV caches. Whisper and Needle are outside this policy.

VoxCPM2 does not expose a Transformers cache boundary. Its two private static
MiniCPM caches are therefore bounded at the adapter boundary to 2048 positions
before the model is used, and are rebuilt at that capacity when a CPU-quantized
runtime moves to CUDA. This removes the unused 8192-position resident
allocation without modifying the isolated upstream package. The cap is sized
for Celune's ten-second reference limit and 512-step speech chunks. Extending
those limits requires revisiting the adapter cap and checking the model's
position budget.

When quantized loading, the startup speech probe, or a later speech generation
fails, the backend disables quantization, unloads the model, and reloads the
same model in BF16. A failed BF16 recovery invokes the fatal engine transition
immediately.

## CESN singing hook

`CeluneBackend` accepts `singing: bool = False`. A singing-capable TTS backend
opts in by passing `singing=True` to the base initializer. For a request with
CESN tags, Celune parses the original notation, validates the explicit language
against the backend's `supported_languages`, and records warnings in the runtime
log before calling `cesn_to_model(text)`. The hook receives the user's original
source so backend validation can report exact line and character locations. It
runs once before generation chunking.

`celune/cesn.py` owns X-SAMPA conversion, parsing, singing validation,
syllabification, synthesis preparation, and canonical rendering. It calls the
backend hook before the pipeline chunks the request. A backend resolves its
active singer when the notation does not name one.

Each `CESNSection` has one singer, language, BPM, key, and scale. A change to
any of those values begins a new section. Time signatures belong to parsed
blocks and do not split sections. `CESNSection.event_timings` supplies each
event's exact section-relative quarter-note start, duration, measure index, and
meter-unit beat offset. Tuplets retain rational positions. The SoulX-Singer
score payload carries these positions per event alongside the meter and
quarter-note duration. A singing backend must reset its inference state at each
section boundary and process the section metadata. SoulX-Singer emits each
generated section as a separate audio chunk and includes
`section_caption` and `section_final` in the chunk timing metadata. The core
uses the queued frame span to switch the caption when playback reaches that
section. A backend that combines multiple sections into one chunk cannot provide
section-specific captions. Parsed blocks retain note/IPA pairs and positioned
rests. Out-of-scale notes remain available after a `CESNNotationWarning` is
displayed.

`[tuplet:a,b]` scales the next `a` pitched-note or rest events by `b/a` and
expires automatically. The parser preserves this ratio on each event and
exposes its effective duration in quarter-note beats so a backend can convert
it to the model's timing units. Tuplets may span adjacent blocks but cannot
overlap or cross a section boundary.

The core parser requires an explicit `[lang:...]` tag and rejects languages
unsupported by the selected model. Each note group uses the order
`[extra tags][notes][raw IPA] lyrics`. The author supplies one dot-separated
IPA syllable per pitched note. `[singer:...]` resolves a character name to a
CECHAR v5 pack with a hidden `sing` voice. See
[`parse_cesn()` and the CESN format](../formats/cesn.md) for tag syntax, data
types, and errors.

The hook signature remains `cesn_to_model(self, text: str) -> str`. Its input is
the complete source notation, which may contain X-SAMPA or omit a singer tag.
Override it to parse the sections and translate them into the selected model's
notation while preserving source locations for validation errors. The base
implementation returns the input unchanged. Ordinary TTS backends leave
`singing` false and do not invoke CESN parsing.

## Adding a backend

1. Implement the existing TTS or VC base contract.
2. Add a manifest with all worker-only requirements and the worker entrypoint.
3. Implement the CEDTS operation/capability behavior instead of importing the
   package into the core path.
4. Declare languages, chunk rate, voice/reference requirements, and failure
   behavior in the adapter.
5. Add focused tests for loading, streaming, cancellation, normalization, and
   reload rollback.
6. Update this page and the relevant user-facing capability table immediately.

When a backend candidate fails during a hot reload, Celune reports the detailed
failure to the log, restores the previous backend when possible, and then
invokes the app-facing error callback with the localized reload failure. The
UI can therefore show the failure after rollback instead of silently returning
to an idle-looking screen. Backend installer diagnostics from `uv` are decoded
as UTF-8 with replacement for malformed bytes, preserving Unicode resolver
symbols on Windows instead of displaying code-page mojibake.

The core must remain importable without the backend package installed.

## See also

- [CEVOICE and CECHAR formats](../CEVOICE.md)
- [Speech guide](../user-guide/speech.md)
