# Voice conversion

Voice conversion accepts recorded or live audio and renders it in the active
voice. It is an input mode, not a TTS mode: text speech commands are disabled
while the engine is in VC mode.

## Backends

The Seed-VC backend is the production conversion path. It supports
reference-based conversion, optional F0 conditioning, and a low-latency live
path.

Seed-VC's primary controls are:

| Control             | Default | Meaning                                                                 |
|---------------------|--------:|-------------------------------------------------------------------------|
| diffusion steps     |      20 | Quality/latency tradeoff.                                               |
| length adjust       |       1 | Timing adjustment.                                                      |
| inference CFG rate  |     0.5 | Diffusion guidance.                                                     |
| F0 condition        | `false` | Uses talk mode by default and the singing/intonation path when enabled. |
| automatic F0 adjust | `false` | Aligns pitch for conversion.                                            |

The active CEVOICE/CECHAR pack supplies the target reference WAV. A pack with
no compatible WAV cannot be used as a VC target.

## File conversion

Use:

```text
/vc path/to/input.wav
```

The command decodes the file as float32, submits it through the shared audio
pipeline, and plays the converted output. Python callers can use
`submit_audio()` for fire-and-play behavior or `convert_audio()` when they need
an `AudioOutput` value back.

The REST API exposes the same operation at `POST /v1/convert` as a multipart
upload. The optional `f0_condition` form field overrides the runtime default
for that request.

The engine plays converted audio with 2 dB attenuation to bring the playback
level closer to TTS. This affects file and live VC playback only. Conversion
results returned to Python or the REST API retain the backend's original level.

## Live microphone conversion

Press `^R` in VC mode to start or stop microphone capture. The capture path
uses preroll, hangover, voice-activity checks, and a bounded submission queue
so the first phonemes are not cut off and stale audio cannot grow without
limit. The selected CUDA extra supplies Silero VAD. If it is unavailable, the
application uses the built-in energy detector. VAD is always active during live
capture.

Use `/vcmode talk` for ordinary speech and `/vcmode sing` for F0-conditioned
singing. The UI exposes a button for changing F0 mode.

To inspect the live signal, run `/vcdebug on`, speak through live VC, stop the
microphone stream, then run `/vcdebug off`. The application saves the raw
microphone
capture and converted output as `microphone.flac` and `converted.flac` in a
temporary folder under the application's AppData directory. Both files use 48
kHz, 24-bit
FLAC. Debug capture writes asynchronously and does not change the audio sent to
the converter or playback. Turn it off to finish exporting the files. The files
remain there for inspection. Delete the temporary folder when they are no
longer needed.

The live backend keeps overlap state between blocks. Call
`convert_live_audio()` for each low-latency block and `stop_live_audio()` when
the stream ends so that backend state is flushed. Stopping live conversion
clears its stream buffers but keeps the loaded models available. A later
non-F0 file conversion can reuse those cached native models. F0-conditioned
conversion continues to use its wrapper path.

## Audio and rate behavior

Input arrays may be mono or stereo and are normalized to float32. Seed-VC's
non-F0 conversion path returns 22,050 Hz audio. Its F0 path returns 44,100 Hz
audio before Celune resamples for the shared 48 kHz playback path. Do not infer
the sample rate from the number of samples. Use the returned metadata.

Feedback protection stops a live capture when playback leakage creates a large
RMS spike. If live capture stops unexpectedly, move the microphone away from
speakers, lower output volume, or use headphones before changing VAD thresholds.

## See also

- [TUI commands](../interfaces/tui.md#slash-commands)
- [Configuration](configuration.md)
