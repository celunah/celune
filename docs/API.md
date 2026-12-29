# REST API

Celune can expose a local REST API for speech, singing, sound effects, and voice
control.
The API is enabled by default in `default_config.yaml`:

```yaml
api:
  enabled: true
  access: same_machine
  port: 2060
  token: null
  rate_limit_per_minute: 60
```

Audio upload endpoints accept files up to 25 MiB and cap decoded audio at
16,777,216 sample values across all channels. Oversized uploads return `413`.

## Access and authentication

Celune generates a key automatically when `api.token` is `null` and
`CELUNE_API_TOKEN` is unset. A nonempty `CELUNE_API_TOKEN` is used when the
configuration token is `null`. The generated key uses the `C-` prefix followed
by 25 uppercase base-36 characters, and persists in Celune's app-data
`api.key` file. Set `api.token: ""` to disable API authentication. This explicit
empty value also overrides `CELUNE_API_TOKEN`. Any other token value is used as
the API key. With authentication disabled, requests to the API and WebUI are
not gated by a key, so keep the listener on localhost unless unauthenticated
network access is intended. The helper `celune.api.get_or_create_api_key()`
returns the generated or configured key to Python integrations.
`celune.api.generate_api_key()` creates a new key without storing it.

Choose `api.access` to control where Celune listens:

| Value          | Listener                       | Reach                                                            |
|----------------|--------------------------------|------------------------------------------------------------------|
| `same_machine` | `127.0.0.1`                    | Programs and browsers on this computer.                          |
| `same_network` | `0.0.0.0`                      | Other devices that can reach this computer on the local network. |
| `everyone`     | `127.0.0.1` plus `cloudflared` | A temporary public Cloudflare Quick Tunnel.                      |

The `same_network` mode may need a host-firewall rule for local devices. Router
port forwarding is needed only if you also want to reach that listener from
outside the local network. The `everyone` mode requires `cloudflared` on `PATH`.
The application stops the quick-tunnel process when it closes. If `cloudflared`
is unavailable, the application keeps the API on loopback and reports that the
public tunnel did not start.

When the API starts in `everyone` mode, the application uses the Cloudflare URL
in its startup message when `cloudflared` publishes it within ten seconds. If
the tunnel fails or does not publish a URL by then, the startup message uses the
loopback API URL. A public URL that appears later is logged separately.

The API is an optional core extra. Install it with
`uv sync --extra api --extra glow-hid --extra cu132` (or select another CUDA
extra). Keep a network-facing listener behind authentication and an appropriate
firewall. The API can start speech, load voices, and play uploaded audio.

Authenticated requests may send either header:

```http
Authorization: Bearer YOUR_API_KEY
X-Celune-Token: YOUR_API_KEY
```

## API key helpers

`celune.api.generate_api_key() -> str` creates a new key using Python's
cryptographic `secrets` generator. It takes no arguments and does not write to
disk:

```python
from celune.api import generate_api_key

new_key = generate_api_key()
```

`celune.api.get_or_create_api_key(configured_key: Optional[str] = None, path:
Optional[Path] = None) -> str`
uses a configured key first, then `CELUNE_API_TOKEN`, and otherwise loads or
creates the persisted generated key. Its optional `path` argument selects a
different key file:

```python
from celune.api import get_or_create_api_key

api_key = get_or_create_api_key()
```

`celune.paths.api_key_path(create_parent: bool = False) -> Path` returns the
default key-file path. Set `create_parent=True` when the caller will create or
write the file:

```python
from celune.paths import api_key_path

key_file = api_key_path()
api_key = key_file.read_text(encoding="utf-8").strip()
```

## Endpoints

| Method      | Path                             | Description                                                                                                    |
|-------------|----------------------------------|----------------------------------------------------------------------------------------------------------------|
| `GET`       | `/v1`                            | Return Celune's current status.                                                                                |
| `GET`       | `/v1/version`                    | Return the running Celune version.                                                                             |
| `GET`       | `/`                              | Redirect to the mounted WebUI at `/ui/`.                                                                       |
| `GET`       | `/ui/`                           | Load the mounted WebUI.                                                                                        |
| `GET`       | `/ui/key`                        | Show the API-key prompt when authentication is enabled.                                                        |
| `POST`      | `/ui/key`                        | Exchange the API key for a browser WebUI session.                                                              |
| `POST`      | `/v1/think`                      | Ask Celune to think through Persona, optionally returning the reply's speech audio.                               |
| `POST`      | `/v1/speak`                      | Stream audio by default, or accept a job with `non_blocking: true`.                                            |
| `POST`      | `/v1/audio/speech`               | Accept the OpenAI audio speech request shape and return MP3, FLAC, or WAV.                                     |
| `POST`      | `/v1/audio/transcriptions`       | Transcribe an uploaded audio file with the current Persona Whisper model.                                      |
| `POST`      | `/v1/chat/completions`           | Generate a text completion with the current Persona LLM.                                                       |
| `POST`      | `/v1/speak/stream`               | Return generated speech progressively as multipart FLAC or WAV chunks.                                         |
| `POST`      | `/v1/sing`                       | Validate CESN, queue singing, and stream FLAC or WAV.                                                          |
| `POST`      | `/v1/speak/async`                | Add speech to the bounded FIFO and return `202 Accepted` with a job ID.                                        |
| `GET`       | `/v1/speak/jobs/{job_id}`        | Poll an async speech job. Returns `202` while pending and its selected audio format when complete.             |
| `POST`      | `/v1/speak/jobs/{job_id}/cancel` | Cancel a queued job or stop an active async speech job.                                                        |
| `WebSocket` | `/events`                        | Subscribe to Celune's unified runtime event stream.                                                            |
| `WebSocket` | `/v1/ws/tasks/{job_id}`          | Replay and stream typed lifecycle events for an async speech job.                                              |
| `POST`      | `/v1/voice`                      | Change the active voice.                                                                                       |
| `POST`      | `/v1/sfx`                        | Upload and play a sound effect.                                                                                |
| `POST`      | `/v1/convert`                    | Upload audio for voice conversion in VC mode.                                                                  |
| `GET`       | `/v1/models`                     | List OpenAI-compatible available models and Celune's consent catalog.                                          |
| `POST`      | `/v1/models/consent`             | Record consent for one exact model revision.                                                                   |

`/v1/sing` uses the same `content`, optional `save`, `response_format`, and
`pause` fields as `/v1/speak`. It requires a loaded singing runtime and valid
CESN notation. It returns `409 Conflict` when singing is unavailable or the
request cannot be queued and `422 Unprocessable Content` with a line and column
for malformed notation. `/v1/speak` targets the left TTS slot and `/v1/sing`
targets the right singing slot. A loaded left VC backend masks the right slot.
Both endpoints remain available when a slot is unavailable. A right-only
runtime can sing but speech requests return `409 Conflict` because no TTS
backend is loaded. The optional MCP server is available at `/mcp`. See
[MCP server](interfaces/mcp.md).

`/v1` and `/v1/version` are authenticated JSON endpoints. The root redirect is
useful when a browser opens the API port. Programmatic clients should call the
`/v1` paths directly. `/ui` is the Gradio WebUI mounted by the optional API
runtime.

## Model terms and consent

Before loading a restricted, unregistered, unknown-license, or unreviewed model,
Celune asks for consent to that exact Hugging Face commit. The Textual UI shows
the localized license prompt and keeps its bottom-left status at
`registry.waiting_status` while it waits. The WebUI displays an obstructing
consent modal with license details, restriction flags, and the source link.

`GET /v1/models` lists the built-in catalog, including model ID, display name,
category, pinned revision, license and license URL, non-commercial and
research-only flags, optional `supports_vision` capability, consent state,
whether commercial mode is enabled, and whether each model's reviewed terms
confirm commercial use. Custom model
metadata is included in a `428 Precondition Required` response when an
operation first needs consent. When commercial mode blocks a model operation,
Celune returns `403 Forbidden` with the model metadata and a localized reason.

`POST /v1/models/consent` accepts a model ID, a full commit SHA, and an
`accepted` boolean. A successful acknowledgement is stored in Celune app data
for that exact model and revision. If the model changes revision, it requires a
new acknowledgement. After a `428` response, submit consent and retry the
operation. A declined decision returns `403 Forbidden` and the affected load
does not continue.

See [Model registry and license consent](development/model-registry.md) for
catalog ownership, revision pinning, and consent workflow details.

## Request and response shapes

The JSON models are intentionally small:

```json
{"content":"Hello from Celune.","save":true}
```

`SpeakRequest.content` is a non-empty string, `save` defaults to `true`,
`response_format` defaults to `flac`, `non_blocking` defaults to `false`, and
`pause` defaults to `0.0` seconds. `pause` must be a finite non-negative
number, not a boolean. The supported formats are `flac` and `wav`.
`ThinkRequest` has `content`, `return_utterance` (default `false`), and
`response_format` (default `flac`, with `wav` also supported). `VoiceRequest` has
`voice_name`.

`speed` defaults to the configured Celune speed. When provided, it overrides
speech or singing speed for that request from 0.25 to 4.0 without changing the
configured default. Render-only asynchronous speech jobs stretch their completed
waveform in one pass when Rubber Band is available, avoiding per-chunk speed
artifacts.
Synchronous speech returns `audio/flac` or `audio/wav` according to
`response_format`. Audio is encoded as signed 24-bit PCM at 48 kHz. Set
`non_blocking` to `true` on `/v1/speak` to accept a queued job and return
`202 Accepted` with `status`, `job_id`, and `location`. This is the same job
contract as the compatible `/v1/speak/async` route. Polling returns JSON while
queued or running and the selected format when complete.
Task event objects contain `task_id`, `event`, `status`, optional `message`,
`severity`, `current`, `total`, `location`, and `error`. WebSocket commands
currently accept:

```json
{"command":"cancel"}
```

The server validates the command and returns a typed command result. A socket
disconnect removes only that subscriber. It does not cancel the job.

## OpenAI-compatible API

Celune exposes OpenAI-compatible text-to-speech, transcription, and chat
completion routes. The endpoints use Celune's currently configured local models
and do not contact OpenAI. Persona-backed endpoints appear only when the active
operation mode enables Persona and its model is ready.

### Text-to-speech

`POST /v1/audio/speech` accepts the OpenAI audio speech request fields `model`,
`input`, `voice`, `response_format`, `speed`, `instructions`, and
`stream_format`, plus Celune's optional `pause` duration in seconds. Text
inputs to `/v1/audio/speech`, `/v1/speak`, `/v1/sing`, and `/v1/think` are
limited to 65,536 characters. Chat completions accept at most 64
messages with up to 16,384 characters per message. Oversized fields or message
lists return FastAPI's standard `422` validation response. Celune uses its
currently selected TTS backend. The `model`
field is required for client compatibility and does not switch the backend.
`voice` must match one of Celune's configured voice names. Selecting a
different voice makes it the active Celune voice, as with `POST /v1/voice`.

Celune returns MP3 by default, using the standard `audio/mpeg` media type. Set
`response_format` to `flac` for PCM24 FLAC or `wav` for PCM24 WAV.
`speed` accepts values from `0.25` to `4.0` and uses Rubber Band when it is
available. If Rubber Band is unavailable, Celune uses normal speed.
`instructions` are added to the active voice prompt when the backend supports
voice prompts. `pause` defaults to `0.0` and delays later host audio after this
utterance completes, but the client audio stream is not delayed. `stream_format`
supports `audio`, SSE is not supported.
`response_format` supports `mp3`, `flac`, and `wav`. Requests use the usual
bearer API key when authentication is enabled. Speech responses are returned to
the requesting client without being sent to the host playback mixer. Speech
submitted directly through the main TUI continues to play on the host.

```json
{
  "model": "tts-1",
  "input": "Hello from Celune.",
  "voice": "Balanced",
  "response_format": "wav",
  "speed": 1.0,
  "instructions": "Speak clearly and warmly."
}
```

For example, the OpenAI Python client can use Celune as its base URL:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:2060/v1",
    api_key="YOUR_CELUNE_API_KEY",
)
response = client.audio.speech.create(
    model="tts-1",
    voice="Balanced",
    input="Hello from Celune.",
    response_format="wav",
)
response.write_to_file("celune.wav")
```

The route supports Celune TTS with `mp3`, `flac`, and `wav` responses. Other
OpenAI audio encodings are not supported. Celune-specific operations such as
CESN
singing, voice conversion, Persona, and sound effects remain available through
their `/v1` endpoints.

### Audio transcriptions

`POST /v1/audio/transcriptions` accepts a multipart `file`, `model`, optional
`language`, and `response_format`. `whisper-1` selects the configured Persona
speech model, which defaults to `openai/whisper-large-v3-turbo`. The
`whisper-tiny` alias selects `openai/whisper-tiny`. The exact configured model
ID is also accepted. Files must be readable by Celune's SoundFile decoder and
satisfy the shared audio upload limits above.

`response_format` supports `json` (the default), `text`, `verbose_json`, `srt`,
and `vtt`. When `language` is omitted, Celune uses the configured Persona speech
language or automatic detection. Transcription is available when Persona is
enabled and ready, except while voice-conversion input mode is active. The
Whisper model is loaded for the request and unloaded afterward. A busy ASR
component returns `409 Conflict`, pending model consent returns `428`.

```python
with open("input.wav", "rb") as audio_file:
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        response_format="json",
    )
print(transcript.text)
```

### Chat completions

`POST /v1/chat/completions` accepts text-only `system`, `developer`, `user`,
and `assistant` messages. Use `celune-current` or the active Persona model ID
for `model`. Celune applies the active character's Persona prompt and the
messages supplied by the client. The request does not speak the response or
change Celune's stored conversation history. Requests are limited to 64 text
messages, each at most 16,384 characters.

The route supports one choice and the `max_tokens` or `max_completion_tokens`,
`temperature`, and `top_p` parameters. Streaming, tool calls, and multimodal
message content are not supported. Chat completions require Persona to be
enabled and ready in the active operation mode. Requests return `409 Conflict`
while Persona is unavailable or its model is busy.

```python
completion = client.chat.completions.create(
    model="celune-current",
    messages=[{"role": "user", "content": "Hello, Celune."}],
)
print(completion.choices[0].message.content)
```

### Model discovery

`GET /v1/models` includes the OpenAI list fields `object` and `data` while
retaining Celune's existing `models` consent catalog. It lists `tts-1` only
when text-to-speech is available. Persona model IDs, `celune-current`,
`whisper-1`, and `whisper-tiny` appear only when their mode and readiness
requirements are met.

## Think

Use `/v1/think` when the client wants Celune to respond through Persona instead
of speaking the provided text literally. By default, the endpoint returns as
soon as Celune accepts the request and produces the reply later through the
normal playback pipeline. Set `return_utterance` to `true` to keep the request
open and return the generated speech as one PCM24 FLAC or WAV file at 48 kHz.
This also plays the reply through Celune's normal host playback path.

Linux, macOS, or Git Bash:

```bash
curl -i -X POST http://127.0.0.1:2060/v1/think \
  -H "Content-Type: application/json" \
  -d '{"content":"What changed since the last build?"}'
```

PowerShell:

```powershell
curl.exe -i -X POST http://127.0.0.1:2060/v1/think -H "Content-Type: application/json" -d '{"content":"What changed since the last build?"}'
```

Command Prompt:

```bat
curl.exe -i -X POST http://127.0.0.1:2060/v1/think ^
  -H "Content-Type: application/json" ^
  -d "{\"content\":\"What changed since the last build?\"}"
```

To receive the reply's audio instead, set `return_utterance` and save the
selected response format:

```bash
curl -X POST http://127.0.0.1:2060/v1/think \
  -H "Content-Type: application/json" \
  -d '{"content":"What changed since the last build?","return_utterance":true}' \
  --output reply.flac
```

Set `response_format` to `wav` and use a `.wav` output path when WAV is
preferred. The response stays open until the turn's generated utterances have
finished synthesis, then contains their audio in order.

Response:

- `202 application/json` with `{"status":"accepted"}` when Celune accepts a
  request without `return_utterance`.
- `audio/flac` or `audio/wav` with `return_utterance: true` when Celune accepts
  and captures the generated reply.
- `409 application/json` when Celune is busy or the Persona input queue is full.
- `503 application/json` when Celune is unavailable.

Submitting another request does not cancel speech that is already playing. An
explicit `/stop` command or speech-job cancellation is required to interrupt it.

## Speak (Synchronous)

Use `/v1/speak` when the client wants the generated audio on the same request.
The request stays open until generation finishes.

Linux, macOS, or Git Bash:

```bash
curl -X POST http://127.0.0.1:2060/v1/speak \
  -H "Content-Type: application/json" \
  -d '{"content":"Hello from Celune.","save":true}' \
  --output celune.flac
```

PowerShell:

```powershell
curl.exe -X POST http://127.0.0.1:2060/v1/speak -H "Content-Type: application/json" -d '{"content":"Hello from Celune.","save":true}' --output celune.flac
```

Command Prompt:

```bat
curl.exe -X POST http://127.0.0.1:2060/v1/speak ^
  -H "Content-Type: application/json" ^
  -d "{\"content\":\"Hello from Celune.\",\"save\":true}" ^
  --output celune.flac
```

Response:

- `200 audio/flac` by default, or `audio/wav` when requested.
- `409 application/json` when Celune is unavailable or cannot accept speech.

Submitting another synchronous speech request does not cancel speech that is
already playing. Speech requests are queued in FIFO order and begin when the
shared pipeline is available. Use `/v1/speak/async` when the client needs a
job ID and polling instead of an open audio response.

## Speak (Streaming)

Use `/v1/speak/stream` with the same request fields as `/v1/speak` when the
client can consume multipart responses and wants
audio before the full utterance has finished. Each part is an independent,
complete PCM24 FLAC or WAV file at 48 kHz stereo. Set `response_format` to
`wav` to receive WAV parts. The response uses
`multipart/mixed; boundary=celune-audio`. Clients decode each part and append
its
frames in order. A disconnected client stops the active request. A slow client
applies backpressure to audio delivery.

```bash
curl -N -X POST http://127.0.0.1:2060/v1/speak/stream \
  -H "Content-Type: application/json" \
  -d '{"content":"Hello from Celune.","save":false}' \
  --output celune.multipart
```

The synchronous `/v1/speak` endpoint returns one complete FLAC response by
default. Set `response_format` to `wav` for one complete WAV response.
`/v1/speak/stream` queues requests behind active speech and begins streaming
when their turn reaches the shared pipeline. Use the asynchronous endpoint when
requests should return a job ID immediately.

## Speak (Asynchronous)

Use `/v1/speak/async` when the client needs a quick acknowledgement and can poll
for the result later. Celune runs one API speech job at a time and keeps up to
four waiting jobs in FIFO order. If that waiting queue is full, the endpoint
returns `429 Too Many Requests` with `queue_full`.

Linux, macOS, or Git Bash:

```bash
curl -i -X POST http://127.0.0.1:2060/v1/speak/async \
  -H "Content-Type: application/json" \
  -d '{"content":"Hello from Celune.","save":true}'
```

PowerShell:

```powershell
curl.exe -i -X POST http://127.0.0.1:2060/v1/speak/async -H "Content-Type: application/json" -d '{"content":"Hello from Celune.","save":true}'
```

Command Prompt:

```bat
curl.exe -i -X POST http://127.0.0.1:2060/v1/speak/async ^
  -H "Content-Type: application/json" ^
  -d "{\"content\":\"Hello from Celune.\",\"save\":true}"
```

Accepted response:

```json
{
  "status": "accepted",
  "job_id": "6f98c8f3a4a94a049d84dd9fce8a63c5",
  "location": "/v1/speak/jobs/6f98c8f3a4a94a049d84dd9fce8a63c5"
}
```

Poll the `location` until the job completes:

```bash
curl -i http://127.0.0.1:2060/v1/speak/jobs/6f98c8f3a4a94a049d84dd9fce8a63c5
```

When the job completes, it returns the format selected in the submission's
`response_format` field, which defaults to `flac`:

```bash
curl http://127.0.0.1:2060/v1/speak/jobs/6f98c8f3a4a94a049d84dd9fce8a63c5 \
  --output celune.flac
```

Job responses:

- `202 application/json` with `{"status":"queued"}` or `{"status":"running"}`
  while Celune is still working.
- `200 audio/flac` by default, or `audio/wav` when WAV was selected.
- `404 application/json` if the job ID is unknown.
- `500 application/json` if the job failed.
- `429 application/json` from submission when the waiting queue is full.

Queued and running jobs remain available for their full duration. Terminal jobs
are kept in memory for 15 minutes after their last status update and are not
persisted across Celune restarts. Queued jobs wait until the shared speech
pipeline is available, including while local speech is playing. Cancelling a
queued job removes it from the FIFO. Cancelling a running job targets that
request without stopping a replacement request.

## Request scheduling

TTS and Persona inference share a priority scheduler for the active accelerator.
When both are waiting, speech inference runs first. An inference already in
progress is allowed to finish. This keeps waiting Persona work from starting
ahead of speech that is ready to use the accelerator.

### Task WebSocket Events

After receiving a job ID from `/v1/speak/async`, connect to
`ws://127.0.0.1:2060/v1/ws/tasks/{job_id}`. The connection replays retained
events
so clients may connect after speech has already started, then streams live
events:

```json lines
{"task_id":"...","event":"started","status":"running"}
{"task_id":"...","event":"progress","status":"running","current":1.0}
{"task_id":"...","event":"log","status":"running","message":"Generating"}
{"task_id":"...","event":"completed","status":"completed","location":"/v1/speak/jobs/..."}
```

Authenticated clients should send the API key in the `X-Celune-Token`
handshake header. The optional `token` query parameter can expose credentials in
URLs and access logs. Use it only when a client cannot set headers, over TLS,
with access logs configured not to retain query strings.

Every event includes its task ID. Terminal events are `completed`, `failed`, or
`cancelled`. A disconnected WebSocket only removes that client subscription. It
does not stop or alter the Celune task. Cancellation is explicit through
`POST /v1/speak/jobs/{job_id}/cancel` or by sending this API-layer command
through
the WebSocket. Each job permits 16 concurrent subscribers. Slow subscribers have
bounded event queues, which discard the oldest queued events when full.

```json
{"command":"cancel"}
```

The WebSocket layer never runs speech generation itself and does not expose
internal exception details. Polling and synchronous speech endpoints remain
available alongside the event stream.

### Unified Runtime Events

Connect to `ws://127.0.0.1:2060/events` to observe Celune's runtime-wide event
bus. This includes typed core lifecycle events, runtime callback updates,
`playback_start` and `playback_done`, API speech-task events, and CEDTS packet
metadata. CEDTS event records contain packet direction, kind, operation,
correlation IDs, field names, and payload counts. They do not expose audio or
other binary payload contents.

Authenticate with `X-Celune-Token` or `Authorization: Bearer ...`. Event
filters may be supplied on connection with `?events=state_changed,playback_start`
and changed later with a subscription message. `after_id` replays retained
records after a numeric event ID. The server retains the most recent 512
records. Each connection has a bounded queue and reports the number of dropped
records in `dropped_before` on the next delivered event.

An event envelope has a monotonic process-local `id`, event name, source,
Unix timestamp, JSON-safe data, and overflow count. Playback events include a
source ID and kind. Speech events also include `request_id` and the `say` or
`sing` operation when the request supplied an identity. `playback_start` marks
the first audio block submitted to the playback writer, not a measured physical
speaker onset. `speech_request_done` reports when all sources for one request
have drained, or when that request is cancelled; unlike `playback_done`, it
aggregates the request rather than an individual playback source:

```json
{"id":42,"event":"playback_start","source":"playback","timestamp":1796412345.5,"data":{"source_id":7,"kind":"speech","request_id":"mcp-task-123","operation":"sing"},"dropped_before":0}
```

Subscribe or change the event filter after connecting:

```json
{"type":"subscribe","events":["playback_start","playback_done"]}
```

Omit `events` to receive all event types. Send `{"type":"ping"}` for a
`{"type":"pong"}` response. Runtime events may contain log text, captions,
transcription text, and other local activity. Treat the stream as sensitive and
protect the API key. Gradio's `/ui` transport remains owned by Gradio. The
per-job `/v1/ws/tasks/{job_id}` socket remains available for compatibility and
supports task cancellation.

## Voice

Linux, macOS, or Git Bash:

```bash
curl -X POST http://127.0.0.1:2060/v1/voice \
  -H "Content-Type: application/json" \
  -d '{"voice_name":"Balanced"}'
```

PowerShell:

```powershell
curl.exe -X POST http://127.0.0.1:2060/v1/voice -H "Content-Type: application/json" -d '{"voice_name":"Balanced"}'
```

Command Prompt:

```bat
curl.exe -X POST http://127.0.0.1:2060/v1/voice ^
  -H "Content-Type: application/json" ^
  -d "{\"voice_name\":\"Balanced\"}"
```

Response:

- `200 application/json` with `{"status":"ok"}` when the voice was changed.
- `400 application/json` when the voice name is unknown.
- `500 application/json` when the voice could not be changed.

## Sound Effects

```bash
curl -X POST http://127.0.0.1:2060/v1/sfx \
  -F "file=@sound.wav" \
  -F "keep=true" \
  --output sfx.flac
```

Response:

- `200 audio/flac` with the uploaded sound effect encoded as FLAC.
- `400 application/json` when the upload is not valid audio.
- `409 application/json` when Celune cannot play the sound right now.
- `413 application/json` when the upload is too large.

## Voice conversion

The conversion endpoint accepts multipart form data:

```bash
curl -X POST http://127.0.0.1:2060/v1/convert \
  -F "file=@input.wav" \
  -F "f0_condition=false" \
  --output converted.flac
```

`file` is required. `f0_condition` is an optional boolean override. The endpoint
returns `audio/flac`
when conversion succeeds, `409` when VC mode is not active or the engine is
busy, `400` for malformed audio/fields, `413` when the upload limit is
exceeded, and `500` when the conversion backend raises an internal request
failure. See [Voice conversion](user-guide/voice-conversion.md) for the
interactive capture path.

## Authentication, limits, and errors

When an API key is configured, send either:

```http
Authorization: Bearer YOUR_API_KEY
```

or:

```http
X-Celune-Token: YOUR_API_KEY
```

The configured per-minute rate limit applies independently to API clients and
WebUI generation actions. Celune's authenticated loopback SAPI hook identifies
itself with the `Celune-SAPI/<version>` user agent. SAPI speech-start requests
count against the API-client limit, while version checks, job polls, and
cancellations do not. This request-specific exemption is restricted to loopback
and does not skip API-key authentication. WebSocket connection and reconnection
events do not count toward either request limit. Authenticated WebSocket
connections still require a valid session or API key and a same-origin request.
Only WebUI speech and conversion submissions consume the WebUI generation limit.
Polling, page-load refreshes, voice and recording controls, and other Gradio
transport requests do not consume it. Failed validation, busy-state, missing-job,
and backend errors are returned as JSON with an HTTP status instead of exposing
raw internal tracebacks. Queued and running jobs remain available until they
reach a terminal state. Terminal jobs expire after 15 minutes and are also
bounded to 64 retained jobs and 64 MB of audio, with the oldest terminal jobs
evicted first. Jobs are not persisted across a restart.

## WebUI behavior

The Gradio WebUI is mounted at `/ui` and uses the same Celune engine, voice
state, and Persona and agent submission path as the other interfaces. It
supports text input, voice selection, and `ALT+R` capture when the active
mode supports recording. Touch and coarse-pointer layouts show a visible
recording button as an alternative to the shortcut. The WebUI does not include
the TUI settings editor.

When API authentication is enabled, `/ui` prompts for an API key. A valid key
creates an opaque, signed `HttpOnly`, `SameSite=Strict` cookie scoped to `/ui`
for 30 days with a sliding expiry. The cookie contains a random client ID and
expiry, not the API key, and is invalidated when the configured key changes.
The browser does not store the key in its URL or browser storage. The key
exchange is rate-limited, and browser writes reject cross-origin requests.
WebUI actions and WebSocket connections require a valid session and same-origin
request. Setting `api.token: ""` disables the prompt and session requirement,
as described under
[Access and authentication](#access-and-authentication).

A reverse proxy or Cloudflare Tunnel must forward `/ui/assets/` to Celune
without rewriting that path. A remembered browser may need to authenticate
again after its network or browser request signature changes.

## Embedding the server

Python integrations can bind the engine explicitly:

```python
from celune.api import run_api, start_api

run_api(celune, host="127.0.0.1", port=2060, token=None)
# Or keep the main thread free:
thread = start_api(celune, host="127.0.0.1", port=2060)
```

`run_api()` blocks in Uvicorn. `start_api()` starts a daemon thread and waits
for startup confirmation. Its optional `on_started(host, port)` callback runs
when the socket starts listening. Startup logging reports the listener URL by
default. Set `defer_startup_log=True` with an `on_started` callback when that
callback reports a different public URL. Without a callback, Celune still logs
the listener URL. The supporting calls `bind_celune()`,
`configure_api_security()`, `resolve_api_host()`, `audio_bytes()`, and
`stream_headers()` are the existing integration hooks for custom hosts. Use
them instead of mounting a second FastAPI app around the engine. Core callback
properties are single-registration slots: assigning the same callable to the
same callback property again raises `ValueError`, so integrations should
replace a handler only when they intentionally change the callback.

## See also

- [Configuration](user-guide/configuration.md) for the API access setting.
- [Validation](development/validation.md) for the repository verification
  commands.
