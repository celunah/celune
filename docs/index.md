# Celune

Celune is a local-first character engine for expressive text-to-speech, voice
conversion, Persona conversation, and constrained agent work. The application
buffers speech for responsive playback, keeps its core runtime usable from
Python, and exposes the same engine through the terminal UI, REST API, WebUI,
and extension system.

This site documents the behavior implemented in the repository, including
C-Aware (Celestial Awareness), Celune's full-duplex conversation subsystem, the
custom CEVOICE/CECHAR voice-pack format, and CEDTS isolated-worker protocol.

## Choose a path

| If you want to…                         | Start here                                                                                                      |
|-----------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| Install and launch Celune               | [Installation](getting-started/installation.md)                                                                 |
| Understand the first startup            | [First run](getting-started/first-run.md)                                                                       |
| Change runtime behavior                 | [Configuration](user-guide/configuration.md)                                                                    |
| Choose an operation mode                | [Modes](user-guide/modes.md)                                                                                    |
| Write a song for a singing backend      | [CESN singing tutorial](user-guide/cesn-tutorial.md)                                                            |
| Call Celune from another program        | [REST API](API.md) or [Python API](reference/public-api.md)                                                     |
| Listen to current and historical voices | [Voice samples](development/samples.md)                                                                         |
| Build a voice pack or character         | [CEVOICE/CECHAR](CEVOICE.md)                                                                                    |
| Add a plugin-like extension             | [Extensions](interfaces/extensions.md)                                                                          |
| Work on a backend or worker             | [Architecture](development/architecture.md), [Backends](development/backends.md), and [CEDTS](formats/cedts.md) |

## The short version

```text
input text/audio
      │
      ├─ performance ──► TTS backend ─► buffered pipeline ─► DSP ─► playback
      ├─ converse ────► Persona ─────► speech pipeline ────────► playback
      ├─ agent ────────► planner/tools ► Persona response ──────► playback
      └─ voice input ──► VC backend ─► normalized audio ────────► playback
```

The core uses normalized `numpy.float32` audio, 48 kHz stereo output, and FLAC
for saved files and API responses. Backends may run in isolated environments.
The core communicates with them over CEDTS rather than importing backend-only
packages into the main application.

## Licensing

Celune is Apache 2.0-licensed since version 5.0.0, earlier releases remain
MIT-licensed.
Models, backend packages, recordings, and other assets have separate
terms. See the [licensing guide](licensing.md) before redistributing them.
