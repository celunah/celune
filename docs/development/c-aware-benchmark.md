# C-Aware benchmark

This page explains how to run the local C-Aware hardware benchmark and
interpret its measurements. The harness exercises wake detection, virtual-cable
playback, duplex audio processing, session lifecycle, and TTS timing without
running Persona or Whisper inference.

## Prerequisites

Run the benchmark on Windows with PowerShell, an installed SAPI voice, a 48 kHz
VB-Audio Cable pair, and a configured Celune environment. Install the
`duplex-voice` extra so Sherpa ONNX and WebRTC audio processing are available.
For the default CUDA 13.2 development setup, the extra sync is:

```bash
uv sync --dev --extra api --extra cu132 --extra duplex-voice --locked --exact
```

The benchmark uses the configured TTS backend and pinned wake-word model, so
their normal model consent requirements still apply. It refuses devices whose
names do not identify a virtual cable and verifies a 48 kHz loopback before
continuing. It does not open a physical microphone or speaker.

The live-session tests set `engine.persona_ready` only to permit session
startup. They replace `WhisperTranscriber.transcribe` with an empty-result
guard, so neither Whisper nor Persona inference runs. The raw report records
the number of suppressed transcription calls under `asr_guard`. This benchmark
therefore does not measure ASR accuracy, Persona response time, or end-to-end
conversation quality.

## Run the benchmark

Use the default Cable B pair, run ten session restart cycles, and perform the
default one-hour soak:

```bash
uv run --no-sync python scripts/benchmark_c_aware.py --cable B --cycles 10 --soak-seconds 3600
```

Use explicit audio device indices when more than one Cable B pair is present:

```bash
uv run --no-sync python scripts/benchmark_c_aware.py --capture-device 38 --playback-device 33 --cycles 10 --soak-seconds 3600
```

Both endpoints must support 48 kHz and identify as virtual cable devices. The
benchmark stops if the loopback check fails. SAPI voice or fixture failures are
recorded as skipped trials when possible.

| Option | Default | Purpose |
| --- | --- | --- |
| `--cable` | `B` | Select a VB-Audio cable by label when device indices are omitted |
| `--capture-device` | automatic | Select the cable capture input index |
| `--playback-device` | automatic | Select the cable playback output index |
| `--cycles` | `10` | Number of voice-session start/stop cycles |
| `--soak-seconds` | `3600` | Soak duration. Use `0` to disable the soak |
| `--output-interval-seconds` | `300` | Time between TTS self-output checks during the soak |
| `--resource-interval-seconds` | `10` | Time between CPU, memory, GPU, and session samples |
| `--raw-output` | `C-Aware-Benchmark.raw.json` | Full measurement artifact path |
| `--summary-output` | `C-Aware-Benchmark.summary.json` | Aggregated result path |

Raw and summary paths must be different. The raw artifact includes environment
and consent metadata, SAPI and demo wake trials, synthetic AEC/noise
measurements, TTS timings, live-session checks, and resource samples. The
summary contains aggregate wake, latency, and status values. Generated SAPI
audio is temporary and is deleted after its trials.

## Interpret results and failures

A complete run has `status: complete` in the raw artifact. If the run fails,
the artifact records `status: failed` and a `failure` object before the error
is re-raised. Treat the synthetic AEC/noise measurements as controlled
signal-path checks, not as evidence of real-room audio quality.

A missing or mismatched VB-Audio endpoint is a hard failure. Pass the correct
capture and playback indices, then verify both endpoint sample rates are
48 kHz. Missing SAPI voices and demo files appear in the skipped or missing-file
records. If TTS or wake-model loading is blocked by consent or an unavailable
dependency, resolve the normal Celune setup requirement rather than bypassing
it.

The text-only stimulus definitions and expected phrases are in
`benchmarks/c_aware/fixtures.json`. Schema version 1 keeps the corpus prompts
separate from generated SAPI audio, which is created only for the current run.

## See also

- [Testing](testing.md) for the development environment and test commands
- [Persona](../user-guide/persona.md) for the consent and runtime behavior that
  this benchmark intentionally does not exercise
