# MCP server

The MCP server lets MCP-compatible clients call Celune's live runtime. It shares
the REST API process, authentication, and request limits, so tools act on the
same active backend and voice pack as the app.

## Connect

The server uses Streamable HTTP at `/mcp`. With the default API port, connect
to:

```text
http://127.0.0.1:2060/mcp
```

Send the Celune API key in the `Authorization` header:

```http
Authorization: Bearer YOUR_API_KEY
```

The API key is the configured `api.token`, `CELUNE_API_TOKEN`, or generated key
stored in the app-data `api.key` file. The endpoint shares API authentication. Its
separate per-client request buckets are described below. For network access,
use the machine address accepted by the API listener. MCP validates the Host
against loopback and the machine's active network interfaces.

Install the optional API dependencies with
`uv sync --extra api --extra glow-hid --extra cu132`,
or select another CUDA extra. The MCP endpoint starts with the API and shuts
down with it. It does not start a second Celune process.

MCP uses two independent rolling-minute buckets per client. Calls to `speak`,
`sing`, and `run_persona` use the configured `api.rate_limit_per_minute` speech
limit. Other MCP requests, including status checks and speech-task polling, get
10 times that allowance. The buckets are separate from each other and from REST
request limits. Setting `api.rate_limit_per_minute` to `0` disables both MCP
limits.

## Tools

| Tool             | Arguments                                                                                                                                                   | Result                                                                                                    |
|------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| `status`         | None                                                                                                                                                        | Runtime state, readiness, and loaded/usable operations in each backend slot.                              |
| `wait_for`       | `event: str`, `timeout: float = 30`                                                                                                                         | Wait asynchronously for one future runtime event, or return a timeout result.                             |
| `wake`           | None                                                                                                                                                        | Runtime status after the engine finishes waking, with an `awake` flag.                                    |
| `speak`          | `content: str`, `save: bool = true`, `return_utterance: bool = true`, `wait_for_completion: bool = false`, `concurrent: bool = false`, `pause: float = 0.0` | FLAC audio, a playback acknowledgment, or a task ID. Requires a loaded left TTS slot.                     |
| `sing`           | `content: str`, `save: bool = true`, `return_utterance: bool = true`, `wait_for_completion: bool = false`, `concurrent: bool = false`, `pause: float = 0.0` | FLAC audio, a playback acknowledgment, or a task ID. Requires a loaded right singing slot and valid CESN. |
| `run_persona`    | `content: str`                                                                                                                                              | Text confirming that Persona accepted the request.                                                        |
| `change_voice`   | Exactly one of `voice_name: str` or `pack_name: str`                                                                                                        | Text confirming the selected voice or pack.                                                               |
| `change_backend` | `backend_name: str`, optional `slot: left or right`                                                                                                         | Text confirming a speech/VC switch or explicit slot load/unload.                                          |

`status` returns `engine_state`, `loaded`, `sleeping`, `locked`, and `ready`.
`ready` is true when the runtime is loaded, awake, unlocked, and its model-ready
signal is set. `backend_slots.left` reports the backend name, whether it is
loaded, and speech/conversion availability. `backend_slots.right` reports the
backend name, whether it is loaded, and singing availability. A loaded right
slot can be unavailable for singing while a left VC backend masks it. Call
`wake` when `sleeping` is true. It waits for the normal reload and warmup path
before returning. `wake` is safe to call while the runtime is already awake.
Check `ready` before starting other actions.

For example, an MCP client can inspect the runtime, wake it if needed, then
verify readiness:

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"status","arguments":{}}}
```

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"wake","arguments":{}}}
```

Both tools take an empty argument object. Call `status` again after `wake` when
the returned `ready` flag is false.

Speech and singing tools start work without blocking by default and return a
task ID. Use `get_speech_task` to check for completion. Set
`wait_for_completion=true` when the client should wait for the FLAC result or
host playback to finish. When `return_utterance=false` sends speech to the host,
`concurrent=false` waits for existing playback to end before starting. Set
`concurrent=true` to skip that initial wait. Celune still serializes submitted
speech and singing utterances in order without overlap. `save` defaults to
`true`, matching `/v1/speak` and `/v1/sing`. The optional `pause` is a
finite non-negative number of seconds. For example, `pause: 0.2` means 200ms.
After host playback completes, it delays later host audio without delaying the
client's streamed audio result.

`wait_for` listens to the same event bus exposed by Celune's `/events`
WebSocket endpoint. `playback_start` and `playback_done` carry the playback
`source_id`, broad `kind`, and, for identified speech requests, `request_id` and
`say`/`sing` operation. MCP speech-task UUIDs are forwarded as `request_id`.
`speech_request_done` marks completion of all sources for one request and
includes its `request_id`, operation, sequence ID, and cancellation status.
`playback_start` marks the first audio block submitted to the playback writer,
not a measured physical speaker onset. Use `wss://` when the endpoint is served
over TLS. It accepts an event name such as `playback_start`, `playback_done`,
or `speech_request_done`, plus a timeout from greater than zero through 300
seconds. It starts listening when
the tool is called, returns the matching event envelope, and always removes its
subscription on match, timeout, or cancellation. It does not block the MCP event
loop. Use `/events` for continuous observation or `wait_for` when the MCP client
cannot open a WebSocket.

The TUI and WebUI disable their controls while Celune wakes, reloads a voice or
backend, generates speech, or plays audio. `speak` and `sing` keep those
controls disabled until playback finishes. The same runtime callbacks apply when
these actions start from the REST API, WebUI, or TUI. `run_persona` reports when
a request is accepted. Persona processing continues in the background and the
interface remains available for follow-up input.

`change_voice` accepts either voice name from the active pack, or an installed
voice pack's filename or stem. A voice name must exist in the active pack and is
subject to Celune's normal reload rules. Voice selection remains locked while a
singing backend is active. A pack change on a singing backend succeeds only when
the selected pack contains a singing entry.

`change_backend(backend_name)` preserves the legacy speech/VC switch. To manage
a specific slot, pass `slot: "left"` or `slot: "right"`. The right slot accepts
singing TTS backends. Pass `backend_name: "none"` with an explicit slot to
unload it, subject to the rule that at least one usable slot must remain. For
example, `change_backend("soulxsinger", slot="right")` loads a singer, and
`change_backend("none", slot="right")` unloads it. A failed reload is returned
as a tool error from the normal Celune control path.

`speak` always targets the left TTS slot and `sing` the right singing slot. A
loaded left VC backend masks the right slot. When only the right slot is loaded,
`sing` remains available while `speak` returns a tool error. `run_persona` uses
its own configured policy and does not become a singing operation.

## Runtime logs

MCP SDK log records are tagged `[MCP]` and emitted at Celune's debug log level.
They appear only when `log_level: debug` or `--debug` is active. The SDK's
`Terminating session` record remains unchanged. A matching Windows Proactor pipe
teardown is reported once as `[MCP] Session <ID> was terminated` at info
severity. An uncorrelated teardown callback is shown as `[MCP] Connection lost`
at warning severity. Other asyncio errors keep their error severity.

## Errors and compatibility

`sing` checks the committed singing slot and parses CESN before queueing.
Missing notation or parse failures return a tool error. CESN parse diagnostics
include the source line and column. REST clients receive `409 Conflict` when
singing is unavailable or the request cannot be queued, and `422 Unprocessable
Content` for invalid notation.

If Celune cannot reload or warm up, `wake` returns `awake: false` with the
current runtime state. Call `status` to inspect that state before retrying. The
MCP endpoint is available only when the optional API dependencies are installed.
Local and LAN MCP clients must send the API key. See [REST API](../API.md) for
API access settings and [CESN](../formats/cesn.md) for score syntax.

## See also

- [REST API](../API.md)
- [CESN format](../formats/cesn.md)
