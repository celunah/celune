# Troubleshooting

This page maps common Celune symptoms to checks, likely causes, and recovery
steps across startup, audio, backends, Persona, agent mode, and CI.

## Startup or import failures

Run `celune doctor` first. Confirm Python is 3.12-3.14, the active `uv`
environment is the expected one, and the CUDA/PyTorch architecture is supported.
If a heavy library fails before the loading UI, check that the source-tree
entrypoint is being run through the supported environment and that a stale
compiled artifact is not shadowing the checkout.

## Backend environment failures

Check the backend name and manifest. Isolated environments are backend-specific.
The core environment being healthy does not prove a TTS worker is installed.
Read the environment's manifest and worker logs, then retry the backend-specific
setup after Celune exits. Do not mix the core CUDA 13.2 default with the worker
CUDA 12.8 compatibility stack by manually installing packages into both.

## No audio or a stale device

Use `/restartaudio`, verify `audio_api`, `input_device`, and `output_device`,
and check PortAudio permissions. On Windows, disconnect/reconnect invalidated
devices before restarting the stream. In text-to-speech mode, the restart test
speaks each detected speaker position through its own channel, plays a low tone
through the subwoofer channel, and then plays the readiness signal. A failed
channel test or readiness signal is reported separately from model loading.

## Distorted audio

Verify that every boundary declares sample rate, channels, and dtype. Celune
expects normalized float32 internally. Do not feed signed int16 values directly
to a playback helper. For VC, remember that Seed-VC's F0 and non-F0 paths have
different intermediate sample rates and are resampled before playback.

## Voice pack rejected

Use `CEVoice.open()` or the `celune.cevoice` loader to validate the archive.
Check safe asset names, supported extensions, UTF-8 metadata, WAV format,
embedding shape, checksum, `default_voice`, and `voice_order`. A valid archive
may still be incompatible with a backend if it lacks the reference kind or
transcript that backend requires.

## C-Aware voice input does not work

Confirm `mode` is `converse` or `agent` and a text-capable Persona model is
active. Check `persona.voice_input_mode`: `push_to_talk` uses one-shot input,
while `wake_session` requires the `duplex-voice` extra and acknowledgement of the
pinned KWS model. `^R` first wakes Celune when sleeping. Press it again after
the engine is ready to capture speech. Whisper has a five-second no-input
timeout and a configured speech-end delay, so silence does not create an
infinite recording. Playback-time barge-in also requires the `duplex-voice`
extra and a continuous playback reference.

## Agent is waiting

`awaiting_approval` and `awaiting_choice` are intentional task states. Review
the typed operation and danger level in the UI, then approve, deny, answer, or
cancel. If local management is unexpectedly available, inspect
`agent.fs_tools`. Keep it disabled in
normal deployments.

## CI or build issues

Use `python scripts/run_ci.py` for the canonical gate. Native DLL collection,
GPU drivers, PortAudio, and cache permissions are environment failures, not
proof that the code assertions passed. For documentation-only work, run the
strict MkDocs build and report Python CI as not required rather than implying it
was executed.
