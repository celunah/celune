# C-Aware benchmark

This page explains how to run the local C-Aware hardware benchmark and
interpret its measurements. The suite exercises the real wake-to-Whisper-to-
Persona-to-TTS path, alongside virtual-cable, wake detection, duplex audio,
session lifecycle, and latency checks. It does not use a physical microphone
or speaker.

## Prerequisites

Run the benchmark on Windows with PowerShell, the configured SAPI voices, a
48 kHz VB-Audio Cable pair, and a configured Celune environment. Install the
`duplex-voice` extra for Sherpa ONNX and WebRTC audio processing. The default
CUDA 13.2 setup is:

```bash
uv sync --dev --extra api --extra cu132 --extra duplex-voice --locked --exact
```

The CUDA extras constrain compatible Torch, TorchAudio, and TorchVision release
ranges. Use one CUDA extra at a time. The benchmark loads the configured TTS,
Whisper, and Persona models through Celune's normal setup and consent checks. It
fails rather than bypassing a required model acknowledgement. Persona and talkback
must be enabled in the active configuration. The benchmark redirects Persona
memory into a temporary directory and disables API, captions, and sleep for the
run.

The benchmark refuses endpoints whose names do not identify a virtual cable
and verifies a 48 kHz loopback before loading models. SAPI prompts are generated
locally for each run. They are not redistributed.

## Run the benchmark

Use the default Cable B pair, run ten session restart cycles, and perform the
default one-hour self-output soak:

```bash
uv run --no-sync python scripts/benchmark_c_aware.py --cable B --cycles 10 --soak-seconds 3600
```

Use explicit audio device indices when more than one Cable B pair is present:

```bash
uv run --no-sync python scripts/benchmark_c_aware.py --capture-device 38 --playback-device 33 --cycles 10 --soak-seconds 3600
```

Both endpoints must support 48 kHz and identify as virtual cable devices. The
benchmark stops if the loopback check fails. Missing SAPI voices are recorded
as skipped scenarios, which prevents the full-stack suite from passing.
Silent SAPI output is reported as a failed stimulus rather than a successful
conversation.

| Option | Default | Purpose |
| --- | --- | --- |
| `--cable` | `B` | Select a VB-Audio cable by label when device indices are omitted |
| `--capture-device` | automatic | Select the cable capture input index |
| `--playback-device` | automatic | Select the cable playback output index |
| `--cycles` | `10` | Number of voice-session start/stop cycles |
| `--soak-seconds` | `3600` | Self-output soak duration. Use `0` to disable it |
| `--output-interval-seconds` | `300` | Time between TTS self-output checks during the soak |
| `--resource-interval-seconds` | `10` | Time between CPU, memory, GPU, and session samples |
| `--raw-output` | `C-Aware-Benchmark.raw.json` | Full measurement artifact path |
| `--summary-output` | `C-Aware-Benchmark.summary.json` | Aggregated result path |

Raw and summary paths must be different. The fixture file contains two
arithmetic scenarios across installed SAPI voices and a two-turn context
retention scenario. Its `wake_word` field explicitly selects the wake phrase
used by the benchmark. The current fixture uses `Cel`, matching the voice-pack
alias, while Celune's normal default comes from the selected character identity.
The report records the tested word and runtime default. A passing run with
this fixture validates the explicit `Cel` path, not the runtime's default
`Celune` wake phrase. For a first turn, the harness makes up to three wake
attempts, each with a five-second activation window. A later turn reuses the
already-active session without another
wake prefix. The report's `wake_attempts` field shows how many prompts were
needed.

Each scenario goes through the real engine-owned session: Sherpa wake
detection, Whisper transcription, Persona response generation, TTS playback,
and virtual-cable capture. Transcript and response expectations are checked.
The output capture is cleared when ASR completes so captured response levels do
not include the input prompt. The report records whether ASR and Persona
actually ran, per-stage latencies, playback completion, and captured response
levels. The soak remains a separate armed-session self-output and resource
check, not a conversational soak.

The raw artifact includes environment and model-consent metadata, SAPI and demo
wake trials, synthetic AEC/noise measurements, TTS timings, live-session checks,
full-stack turns, and resource samples. It also contains the test transcripts
and generated response text. Keep the report local if that content is sensitive.

## Interpret results and failures

A complete run records `status: complete`. The summary's `suite_passed` value
is the pass/fail result for the full-stack scenarios and any requested soak. A
completed run can still have `suite_passed: false` when a wake, transcript,
response, playback, capture, or fixture expectation fails. The script returns a
nonzero exit code for that result. Startup failures record `status: failed` and
a `failure` object before re-raising.

Treat the synthetic AEC/noise measurements as controlled signal-path checks,
not as evidence of real-room audio quality. The full-stack conversations use
locally synthesized SAPI through the virtual cable. They do not measure
microphone acoustics or general speech recognition accuracy.

A missing or mismatched VB-Audio endpoint is a hard failure. Pass the correct
capture and playback indices, then verify both endpoint sample rates are
48 kHz. Missing SAPI voices and demo files appear in skipped or missing-file
records. If model loading is blocked by required consent or an unavailable
dependency, resolve the normal Celune setup requirement rather than bypassing
it.

The text-only stimulus definitions and expectations are in
`benchmarks/c_aware/fixtures.json`. Fixture schema version 2 keeps prompts
separate from temporary SAPI audio, which is deleted after its trials.

## See also

- [Testing](testing.md) for the development environment and test commands
- [Persona](../user-guide/persona.md) for consent and runtime behavior exercised
  by this benchmark
