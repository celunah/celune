# Modes

Celune has three engine operation modes and a separate legacy input-mode
layer. The operation mode decides how text is routed. The input mode decides
whether the engine accepts text or audio. Audition is a TUI workspace over an
ordinary operation mode, not a fourth engine mode.

## Modes

| Mode          | Text route                                                                        | Typical use                                              |
|---------------|-----------------------------------------------------------------------------------|----------------------------------------------------------|
| `performance` | Text goes directly to the TTS queue.                                              | Speech-only applications and deterministic playback.     |
| `converse`    | Text goes to Persona, whose response is spoken through the same queue.            | Character conversation, memory, vision, and talkback.    |
| `agent`       | Persona plans, selects a registered tool, executes it under policy, and responds. | Bounded local tasks with typed tool calls and approvals. |

Set the mode in YAML:

```yaml
mode: converse
```

The resolver accepts `performance`, `converse`, and `agent`. Existing
configurations that use the former name `speak` continue to resolve to
`performance`. The older input names `text_to_speech`, `tts`,
`voice_conversion`, and `revoice` remain accepted when older integrations
construct the runtime. They are normalized internally and should not be used
as new public configuration.

## Audition workspace

Set `mode: audition` to select the TUI workspace. The engine retains the
operation mode in `audition.return_mode`, which defaults to `performance`:

```yaml
mode: audition
audition:
  return_mode: performance
```

Entering Audition interactively captures the current engine mode instead. Escape
stops a preview, cancels active generation, and returns to the speech workspace
without restarting Celune or changing the active voice. Audition changes the
interface workspace only; the engine keeps using the captured or configured
operation mode.

## Text-to-speech flow

In `performance` mode, `say()` and `/say` queue the supplied text literally. A
new
request does not implicitly stop an utterance that is already playing. New
requests are queued in FIFO order and generated after current playback finishes.
Use `/stop` or `force_stop_speech()` when interruption is intentional. Celune
normalizes special characters, removes horizontal whitespace before colons,
segments long input, asks the active backend for streaming chunks, applies the
smart buffer and DSP, then sends normalized audio to the playback worker. A
request can save the final result, expose chunks to a Python queue, or stream
the result through the REST API.

## Button actions

The voice button cycles through loaded voices when pressed and opens the voice
selector when held. While Celune sleeps, a short press does nothing, but holding
the button opens the selector and wakes Celune when you choose a voice. Singing
backends lock voice cycling and show only packs with a `sing` voice.

## Conversation flow

In `converse` mode, typed text is handled by Persona. The response may use the
loaded CEVOICE character metadata, short-term history, long-term memory, visual
attachments, and emotion cues. The final response is passed to the normal
speech pipeline. Persona does not own a separate playback implementation.

`/think` is the direct UI command for this route. The REST `/v1/think` endpoint
accepts a request asynchronously and returns `202` when the turn is accepted.

## Agent flow

Agent mode extends Persona with a typed, allowlisted tool catalog. A task can
plan, call read-only tools, pause for approval, execute an approved mutating
tool, and answer through the speech pipeline. The production limits are 20
loops, up to 8,192 context tokens, and the shared Persona compaction threshold
(75 percent by default). See
[Agent mode](agent.md) for every built-in tool family and its permissions.
Persona and standard agent models require at least the `high` VRAM preset.
Smart 8B-tier Persona models require `xhigh`. An incompatible preset disables
the corresponding feature instead of being raised automatically.

## Voice-conversion input

Voice conversion is an audio-input mode. Text commands that require TTS are
not accepted while VC is active. Use `/vc <file>` for a file or `^R` to
toggle live microphone capture. The converted audio still passes through the
shared playback and save path, but it does not load a TTS model. See
[Speech buffering and playback](configuration.md#speech-buffering-and-playback)
for live microphone playback latency behavior.

## Mode changes

The stable Python calls are `set_backend*`, `set_cevoice*`, `set_voice*`, and
the `mode`/input-mode configuration. Slash commands provide the interactive
surface. A backend or character change may reload models and therefore should
be awaited with the `*_and_wait()` or async form when the caller needs the new
state immediately.
