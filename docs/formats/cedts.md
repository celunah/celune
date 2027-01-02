# CEDTS transport

CEDTS is Celune's private **C**elune **E**xtensible **D**ata **T**ransport
**S**tandard for isolated backend workers and in-process frontend timed-update
notifications. It is an implementation contract, not a public network API.
The current protocol version is `(2, 0)`, written as `[2, 0]` in JSON. The
pair is ordered as `(major, minor)`. Workers negotiate the highest mutually
supported version. The core also supports legacy versions 1.0 through 1.5.

The design keeps control frames and binary payloads separate, uses explicit
lengths, and never relies on backend stdout for protocol data. Worker logs are
forwarded through a separate diagnostic path so a third-party library cannot
corrupt the transport by printing to stdout.

## Streams and framing

### Control frames

Each control frame is:

```text
uint32 network-order frame length
UTF-8 compact JSON object
```

JSON is encoded with `allow_nan=False`. A zero-length frame is reserved as a
boundary/termination marker where the stream reader needs one.

### Binary frames

Each binary frame is:

```text
uint32 network-order frame length
uint16 identifier length
uint64 payload length
identifier bytes
payload bytes
```

The frame length covers the binary header, identifier, and payload. Binary
payloads are referenced by name from the JSON envelope instead of being copied
into JSON. A zero-size frame marks the end of a binary collection.

## Packet envelope

Control packets use these fields:

| Field           | Meaning                                                                          |
|-----------------|----------------------------------------------------------------------------------|
| `cedts_version` | Two-element `[major, minor]` protocol version, negotiated per worker connection. |
| `kind`          | Packet kind.                                                                     |
| `message_id`    | Unique ID for a request/event.                                                   |
| `reply_to`      | Message ID being answered, when applicable.                                      |
| `operation`     | Operation or lifecycle verb.                                                     |
| `data`          | JSON-compatible typed value.                                                     |
| `payloads`      | Named binary descriptors.                                                        |

The packet kinds are `hello`, `hello_ack`, `ready`, `request`, `response`,
`event`, `callback`, `progress`, `cancel`, `cancel_ack`, `error`, `ping`,
`pong`, `shutdown`, and `shutdown_ack`. The `event` kind supports `metadata`
for worker-to-core model runtime reports and `ui_timed_update` for
TUI-to-WebUI state synchronization.

### Worker model metadata

After a successful `load_model` request, a backend worker may send an `event`
with operation `metadata` to the core. Its `data` object has exactly these
fields:

| Field   | Meaning                                                                                                                                                           |
|---------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `model` | Loaded model identifier.                                                                                                                                          |
| `type`  | `native` or `gguf`, identifying the effective inference implementation.                                                                                           |
| `quant` | `full` for BF16, `float` for FP16, `bnb_8bit` or `bnb_4bit` for Celune's native BitsAndBytes load, or the model's GGUF quantization type (for example, `Q4_K_M`). |

The core validates these values, stores them on the remote backend proxy, and
logs the effective model runtime.

### Frontend timed updates

The TUI publishes one CEDTS-framed `event` with operation
`ui_timed_update` whenever shared timed state changes. The WebUI accepts only
newer sequence numbers for the bound runtime and uses the transmitted resource
page, theme, status text, severity, and marquee offset. Browser polling remains
as a stale-channel fallback for standalone or reconnecting clients.

The update data has this layout:

| Field                   | Meaning                                   |
|-------------------------|-------------------------------------------|
| `runtime_id`            | Bound Celune runtime identity.            |
| `sequence`              | Monotonic update number for that runtime. |
| `emitted_at`            | TUI monotonic emission timestamp.         |
| `resource_page`         | Current shared resource-footer page.      |
| `theme_name`            | Active Celune theme.                      |
| `status_text`           | Current status text.                      |
| `status_severity`       | Current status severity.                  |
| `status_marquee_offset` | Current TUI marquee offset.               |

The channel is intentionally separate from backend worker operations and does
not expose a second public socket or permit arbitrary frontend commands.

## Handshake

The core sends `hello` with an ordered list of supported versions, operations,
media types, and capability flags. The worker chooses the highest version in
common, returns it in both the `hello_ack` envelope and payload, and sends
`ready` after backend setup. The selected version frames all later packets on
that connection. The core validates the envelope/payload agreement and rejects
versions that were not offered. Limits are negotiated by taking the smaller
peer limit. Capability flags cover streaming, cancellation, and callbacks. The
core callback capability is currently false.

The proxy first offers CEDTS 2.0 and legacy 1.x versions in one 2.0-framed
hello. A strict pre-2.0 worker can reject that envelope before acknowledging
it. Only in that unacknowledged case, the proxy restarts the worker and retries
with one exact legacy version at a time, newest first from 1.5 through 1.0.
It does not downgrade after a successful acknowledgement or after ordinary
backend errors. Handshake events sent between `hello_ack` and `ready` are
forwarded without losing their order.

Legacy minor versions retain their distinct schemas. Versions 1.0 and 1.1 do
not carry CESN source offsets on errors. Version 1.2 adds optional paired
`source_start` and `source_end` integers, which are zero-based, half-open CESN
source offsets. Version 1.3 adds the worker-to-core `metadata` event. Version
1.4 adds core-to-worker `ping` and correlated worker-to-core `pong` packets
under operation `protocol`. Version 1.5 uses operation `heartbeat` instead.
Versions before 1.4 do not use heartbeats. Version 2.0 uses the current
heartbeat operation name `heartbeat`.

## Worker compatibility with runtime slots

CEDTS version is negotiated independently for each backend worker connection.
A worker using CEDTS 1.x retains the legacy single-worker contract and can be
assigned only to the core's left slot. The right singing slot requires a worker
that negotiated CEDTS 2.0. In-process backends do not use a worker connection
and are governed by the current core runtime contract.

CEDTS does not route speech operations. Celune core owns V-pipe assignment and
request routing: `say` prefers left TTS, `sing` prefers the right singing slot,
and voice conversion prefers left VC. If a matching persistent slot is empty,
a compatible backend in the routed middle slot may handle the operation only
when that operation was explicitly enabled at assignment. The separate
`VBackendPipe.middle_batch` manager owns non-routable ephemeral workers and
ordered generation jobs. It cannot satisfy speech, singing, or runtime
availability. Public `say` and `sing` interfaces are independent of worker
protocol version. A legacy worker on the left does not change public API
availability, and it cannot be used to satisfy the right singing slot. A loaded
left VC backend masks right singing regardless of worker version.

Before reading the initial hello, the worker waits up to ten seconds for the
complete control packet and its empty binary boundary. If no control bytes
arrive, it exits with `CEDTSStreamError: timed out waiting for handshake`. If
bytes arrive but the packet, handshake, or binary boundary is invalid, it exits
with `CEDTSStreamError: invalid client`. The worker writes these early errors to
stderr, and the core proxy restores their `CEDTSStreamError` type when reporting
the worker's exit. If either inherited binary channel descriptor is invalid,
the worker exits with `CEDTSStreamError: not connected to Celune`.

The supported operation names are:

`describe`, `model_is_available_locally`, `preload_models`, `load_model`,
`unload_model`, `convert`, `call`, and `generate_stream`.

Protocol-level operations include `cancel`, `fatal`, `handshake`, `heartbeat`,
`protocol`, `ready`, and `shutdown`.

## Heartbeats and worker failure

For negotiated versions 1.4, 1.5, and 2.0, the core sends an empty `ping`
packet every five seconds. Version 1.4 uses operation `protocol`, while versions
1.5 and 2.0 use `heartbeat`. The worker replies with a matching empty `pong`, and
the core consumes these pongs outside request response queues. Versions 1.0
through 1.3 do not run the heartbeat protocol.

For versions with heartbeats, the worker tracks the most recent ping using a
monotonic clock. If it receives no ping for 30 seconds while no request is
active, it logs the timeout and exits with status 1. The worker's control loop
reads pings while accepted backend requests run on a separate request thread.
The watchdog pauses from request acceptance through response transmission, so
backend request duration does not cause a false worker death. Request payloads
are decoded before acceptance, so an unusually long payload transfer remains
subject to the 30-second idle deadline. Process termination releases resources
owned by the worker, including its GPU allocations. This forced exit skips
Python backend unload hooks. A normal core process exit closes the worker's
input stream, which makes the worker exit immediately without waiting for the
heartbeat timeout. The worker disables the heartbeat watchdog when it receives a
graceful shutdown packet so its shutdown cleanup can complete.

When the core observes that an assigned worker exited, it removes that dead
backend from its V-pipe slot instead of sending recovery RPCs to the closed
connection. If no routable backend remains, the engine enters the recoverable
`DEGRADED` operation state. Normal input is blocked, the UI and glow turn yellow,
and the TUI status reads `No backends loaded`. Use `/backend <slot> <backend>`
to load a replacement into either supported slot. A successful slot load
returns the engine to `NORMAL`. A failed load leaves it degraded so another
backend can be tried. If another healthy V-pipe slot remains, Celune keeps
operating through that slot and asks the user to replace the failed backend.

## Media and typed values

Supported media types include:

- `audio/pcm_f32le`
- `audio/pcm_s16le`
- `application/octet-stream`
- `application/x-tensor`
- `image/jpeg`
- `image/png`

Supported scalar dtypes include `bool`, `float32`, `float64`, `int8`, `int16`,
and `uint8`. Typed values include `numpy_array`,
`voice_conversion_request`, `audio_output`, `backend_generation`, and `tuple`.

Audio descriptors declare dtype, shape, sample rate, and channel count. Float
audio must already be normalized to -1 through 1 and is peak-limited to 0.95
when encoded. Signed 16-bit audio is converted to float32 using `/32768` when
decoded. The application-level canonical format remains 48 kHz stereo float32.
The descriptor's sample rate is authoritative at the worker boundary.

## Limits

The protocol rejects oversized or deeply nested input before handing it to a
backend. Current limits include:

| Limit                           |          Value |
|---------------------------------|---------------:|
| Control frame                   |          1 MiB |
| Binary frame                    |          8 MiB |
| Aggregate payload collection    |         64 MiB |
| Payload descriptors/collections |          1,024 |
| JSON depth                      |             64 |
| String length                   |          1 MiB |
| Array shape dimensions          |              8 |
| Shape dimension                 | 16 Mi elements |
| Identifier length               |      256 bytes |

These limits are part of the protocol safety boundary. A worker should return a
typed protocol/payload error instead of attempting to allocate an unbounded
buffer.

## Requests, streaming, and cancellation

The worker allows one active request at a time. `generate_stream`, `convert`,
and `call` can be cancelled through the cancellation path where the backend
supports it. Progress packets are throttled to approximately 100ms. Streaming
outputs carry typed audio or backend-generation values and finish with a
terminal response/event.

`call` accepts only the methods registered by the worker. The
`cesn_to_model` call requires a string `text` and accepts an optional
`voice_bundle` string. Omitting `voice_bundle` or sending JSON `null` keeps the
worker's currently selected bundle. A string selects that bundle before the
backend converts the notation. CEDTS transports the bundle path. The CECHAR
manifest remains in the file and is validated by the backend's CECHAR loader.

Progress packets require a non-negative integer `step`. Their optional `total`
is a non-negative integer when known. Omission means the total is unknown.

Worker stderr is retained for failure diagnostics, but CEDTS applies the same
known-benign runtime-message suppression list used by Celune's local runtime
log redirect. This keeps isolated workers from reintroducing filtered model,
Transformers, tqdm, and Triton notices into the UI log. Actionable worker
messages remain visible and retained for error reporting. Known multiline
diagnostics are suppressed as a block, including their unprefixed continuation
lines. Backend output that is redirected from stdout is write-through and
line-buffered before backend imports begin, so a library's diagnostic is
reported during the operation that produced it rather than being flushed later
when the worker shuts down.

State events use `loading`, `ready`, `processing`, `streaming`, `paused`,
`cancelling`, `cancelled`, `completed`, `failed`, and `shutdown_requested`.
Event operations include the matching state names plus `fatal`.

Cancellation is cooperative: the core requests it, the worker acknowledges it,
and the backend decides how quickly to release the current operation. A fatal
protocol error tears down the worker rather than trying to reuse a stream with
unknown framing state.

If a CEDTS stream reaches EOF or reports another transport, protocol, or
payload failure, the proxy stores the typed error, wakes the active request
waiter, and emits the failure through Celune's log callback immediately. The
worker is then torn down. The caller does not wait for the operation's normal
timeout boundary.

Worker exceptions and JSON response-encoding failures are returned to the
requesting core as correlated `error` packets when the control stream remains
writable. The proxy raises the worker error in the requesting operation and
preserves the worker traceback as an exception note. At debug log level,
Celune writes both the core traceback and that worker traceback to
`celune_traceback.txt`.

## Errors and implementation API

The transport defines these exception categories:

`CEDTSError`, `CEDTSStreamError`, `CEDTSEOFError`, `CEDTSTimeoutError`,
`CEDTSProtocolError`, and `CEDTSPayloadError`.

Packet envelope version mismatches include the received and expected versions
in the protocol error so stale peers can be identified without a traceback.

The implementation lives in `celune.cedts.protocol` and is used by
`celune.cedts.worker` and `celune.cedts.remote`. Backend authors should
use the existing encoders/decoders and typed descriptors rather than creating
a parallel socket or serialization layer.
