# Persona

Persona is Celune's local character runtime. It turns text, speech, and vision
inputs into a response that is spoken by the active TTS pipeline. Persona is
available in `converse` and `agent` modes. `performance` mode deliberately
bypasses
it.

## Model and capabilities

The default model is `Qwen/Qwen3-VL-4B-Instruct`. Celune also supports
registered Qwen3-VL, Qwen3.5, Gemma, and KRAFTON Raon-1-nano models. The
selected `vram` tier controls loading and quantization. The `high` preset
supports standard registered models, including the 4B tier. Registered smart
8B-tier models require `xhigh`.

Raon-1-nano is text-only and does not accept attachments. Its native
Transformers loader requires Transformers 5.16.1 or newer within the supported
5.x range. Native 4-bit and 8-bit quantization of its embedding table is
approximate and may affect output quality. Persona's GGUF runtime does not yet
support the Raon architecture.

Persona context is capped at 2,048 tokens outside agent mode. Agent requests use
a separate 8,192-token cap.

## Character context

The active CEVOICE/CECHAR pack supplies the character identity, speaking style,
boundaries, prompt rules, examples, and per-voice refinements. The shared
character layer is combined with the selected voice layer. Changing voice does
not discard the character identity.

The default short-term history keeps up to 20 messages. The shared
`persona.compact_at` setting controls when conversation history is compacted in
both `converse` and `agent` modes. When context summarization is enabled, the
runtime retains the configured recent messages and asks a neutral summarizer to
produce a bounded summary. In agent mode, the same percentage is applied to the
larger agent context window.

Persona prioritizes the current user message. Recent turns and the summary help
interpret follow-ups, but are not topics to raise on their own. When the user
changes topics, Persona follows their lead without recapping the earlier topic
or adding a routine follow-up question.

## C-Aware (Celestial Awareness)

C-Aware is Celune's existing full-duplex conversation subsystem. It coordinates
Persona voice capture with the normal speech pipeline without replacing Persona
or adding an engine mode. The `persona.voice_input_mode` setting chooses
`push_to_talk` or `wake_session`. The optional `duplex-voice` extra provides
WebRTC echo cancellation and noise suppression. In `wake_session` mode, a
continuous playback reference lets C-Aware detect a wake word or sustained user
speech during assistant output and interrupt the current speech request. If AEC
or a continuous reference is unavailable, playback-time barge-in is disabled
while ordinary capture remains available when output is idle.

## Text and speech input

Type directly in the UI and press `^ENTER`, call `Celune.think()` or
`think_async()`, or post to `/v1/think`. In the Textual UI, `^R` uses the
configured `persona.voice_input_mode`. The default `push_to_talk` mode preserves
one-shot recording. Set it to `wake_session` in `/settings` to make the same
`^R` shortcut start or stop C-Aware wake-activated listening. The WebUI
recording control uses the same mode and reflects whether listening is active.
The app status returns to listening while idle, and uses its normal thinking and
speaking statuses during a reply. Wake mode requires the `duplex-voice` extra and
explicit acknowledgement of its pinned KWS model. The GigaSpeech-derived model
and data terms remain under review, so commercial mode blocks it. Whisper uses
the configured speech model, automatic language detection by default, a five-second
no-input timeout, and a 1.5-second speech-end delay. The default large-v3 Turbo
model uses the optional `whisper-cpp` backend only when its native extension
reports CUDA support. Add `--extra duplex-voice` to your existing `uv sync`
command to install the runtime. The ordinary PyPI wheel is CPU-only, so Celune
keeps the Transformers loader unless you build the extension with CUDA. The
native Q5_0 model is pinned and SHA-256 verified before use. Its native CUDA
allocations are not measured by PyTorch's `/vram` component report. See the
development architecture page for the backend boundary and verification notes.

Input audio is resampled before transcription. Speech captions use the separate
IPA aligner documented in [Speech](speech.md).

## Attachments

`/attach` accepts local images (`.jpeg`, `.jpg`, `.png`, `.webp`) and videos
(`.mp4`, `.webm`). HTTP and HTTPS image/video URLs are accepted when their path
extension identifies one of those types. Use `/attach clear` to remove all
pending attachments. Attachments are sent on the next vision-capable Persona
turn. They are not interpreted by a speech-only backend.

`/say <text>` is useful after an attachment: it sends the text as a direct
vision prompt.

## Emotion probes

When enabled, the `lunahr/emotispace-128` model can provide emotion labels as a
response-style cue. These labels are not a diagnostic claim about the user's
mental state.

## Long-term memory

Memory is scoped to the active character and stored under
`<Celune app-data>/persona/<character-slug>/memory/records.json`. Use explicit
phrases such as "remember this" or "save this" to persist a detail. Automatic
suggestions use user-authored messages only. Credentials and similar sensitive
secrets are rejected rather than stored.

Explicit memories remain until forgotten. Inferred memories expire 60 days
after their last update by default. Set
`persona.memory.automatic_max_age_days` to `null` to disable that expiry.
Retrieval combines semantic similarity with literal text matching when local
embeddings are available, and uses text matching otherwise.

Agent mode provides `remember`, `recall`, `forget`, `clear_recent_context`, and
`summarize_context` tools. Ordinary Persona turns use the same memory store.

## Debug Markdown overrides

Set `persona.debug_overrides: true` to develop a character without rebuilding
the pack. Persona looks in the character-slug directory for the supported
Markdown files described in [Persona Markdown](../formats/persona-markdown.md).
Overrides replace the matching embedded file only. Memory remains in its
separate `memory/` directory.

Malformed or missing character packs do not silently become a different
character. The loader reports that no compatible bundle is available.
