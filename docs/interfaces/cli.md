# CLI

The `celune` command starts Celune, speaks one request from standard input, or
runs management operations. Help, version, configuration, voice-pack, doctor,
and UI test commands avoid loading the full inference runtime. Agent test mode
loads the configured engine and integrations.

## Commands

| Command                                                            | Behavior                                                        |
|--------------------------------------------------------------------|-----------------------------------------------------------------|
| `celune`                                                           | Start Celune interactively, or speak piped input once.          |
| `celune <file>`                                                    | Activate a CEVOICE/CECHAR pack or submit a CESN score.          |
| packaged `celune --root <path>`                                    | Start from a validated Celune root, bypassing automatic lookup. |
| `celune start` / `celune run`                                      | Start explicitly.                                               |
| `celune start --verbose` / `-v`                                    | Start with verbose startup diagnostics.                         |
| `celune start --debug`                                             | Start with debug diagnostics.                                   |
| <code>celune start --log-level=info&#124;verbose&#124;debug</code> | Choose one startup log level.                                   |
| `celune start --test` / `-t`                                       | Run the lightweight UI test runtime.                            |
| `celune test`                                                      | Print available explicit test modes.                            |
| `celune test ui`                                                   | Open the UI without starting the engine or audio runtime.       |
| `celune test agent`                                                | Run the agent test mode.                                        |
| `celune config view`                                               | Print the active YAML configuration.                            |
| `celune config edit`                                               | Open the active configuration in the system editor.             |
| `celune ls <pack.cevoice>`                                         | List a pack's ordered entries and byte sizes.                   |
| `celune tar --help`                                                | Show CEVOICE listing, extraction, and edit operations.          |
| `celune doctor`                                                    | Run environment checks without starting the app.                |
| `celune doctor --fix`                                              | Run checks and ask the setup helper to repair supported issues. |
| `celune shutdown <pid>`                                            | Request graceful shutdown of a running Celune process.          |
| `celune restart <pid>`                                             | Request a graceful, launcher-managed restart.                   |
| `celune help` / `--help` / `-h`                                    | Print command help.                                             |
| `celune version` / `--version`                                     | Print version, revision, and tagline.                           |

`celune test agent` checks the configured Persona, Needle, TTS path, and active
tool handlers. It uses isolated test state, temporary filesystem paths, and
test doubles for process or application actions. Interactive checks request
typed answers, with a two-minute timeout. Disabled tools are skipped, and
independent checks continue after failures. A failed active check returns the
standard failure exit code.

`celune test ui` opens the Textual interface for visual inspection without the
production engine, TTS backend, model, GPU, or audio integrations. Runtime
actions remain disabled.

## One-shot speech from a pipe

When non-empty standard input is piped and no command is given, `celune` reads
it to EOF, then speaks it through the configured TTS backend and exits after
playback. Plain text is spoken as-is. A JSON object may provide `text` and
optionally `pack` and `voice`. Empty text, whitespace-only input, unknown fields,
or an invalid voice fail without starting the interactive application. A pipe
that reaches EOF without any input keeps the normal startup behavior.

```bash
echo "Text goes here." | celune
echo '{"pack":"poc2","voice":"balanced","text":"Text goes here."}' | celune
```

The request's `pack` overrides `voice_bundle` for that run, and `voice` must
name an available voice in the selected pack. Output files are not saved. This
mode loads its TTS backend into the core-owned ephemeral middle slot with
`say` routing enabled, then clears it when the one-shot runtime closes. It
requires a working local output device, waits for the utterance to finish
playing, and reports device or playback errors as failures. Unlike interactive
startup, it skips the separate
model warm-up inference, so the piped request is the first synthesis. Runtime
validation, model loading, and playback pipeline setup still run. It does not
start the TUI, glows, Persona, the normalizer, captions, API, extensions,
readiness cues, or Discord presence. Diagnostics are written to standard error.

## Lifecycle control

Use the process ID of the running Celune instance:

```bash
celune shutdown 12345
celune restart 12345
```

On Linux, Celune handles `SIGUSR1` and `SIGTERM` as shutdown requests, and
`SIGUSR2` as restart. The CLI uses `SIGUSR1` for shutdown and `SIGUSR2` for
restart, with Linux enforcing its normal process-signal permissions. On Windows,
Celune waits on two session-local named events scoped to
the target process instance. Their access control allows the owning user, and
the event handles close when Celune shuts down. These commands do not use or
require the native API. Windows requests must come from the same user and logon
session as the target process.

A running instance coalesces repeated or concurrent requests into one lifecycle
operation. The target instance exits with the existing launcher-managed restart
code `7`, so start it through its launcher for automatic relaunch. Invalid
command syntax returns code `5`. A missing process, inaccessible event, or
unavailable control listener returns code `1`.

## Voice pack operations

`celune ls <pack.cevoice>` and `celune tar -tf <pack.cevoice>` validate the
container structure and entry checksums, then list its filename, optional
character name, and entries in stored order. They do not load PyTorch to
inspect `.pt` tensor contents. Each entry has a 1-based number and size in
bytes.

`celune tar` accepts one operation per invocation:

| Syntax                                        | Behavior                                                      |
|-----------------------------------------------|---------------------------------------------------------------|
| `celune tar -tf <pack.cevoice>`               | List entries.                                                 |
| `celune tar -xf <pack.cevoice> [destination]` | Extract to the current directory or the optional destination. |
| `celune tar -rf <pack.cevoice> <file...>`     | Remove entries by exact filename.                             |
| `celune tar -df <pack.cevoice> <entry...>`    | Remove entries by exact filename or 1-based index.            |
| `celune tar -af<N> <pack.cevoice> <file...>`  | Insert files before entry N. Use entry count + 1 to append.   |

The packaged launcher preserves the directory from which you ran a CLI command.
Relative pack and destination paths, and extraction's default destination, use
that directory.

Extraction creates the optional destination and any subdirectories used by
entry names. It checks every output path before writing and fails if an output
already exists. Files are never overwritten.

Add only `.wav`, `.pt`, and the supported Persona Markdown filenames described
in [CEVOICE and CECHAR](../CEVOICE.md). A WAV entry needs matching voice
metadata with a non-empty `reference_text`. New names must be unique without
regard to letter case. `-af<N>` accepts a positive decimal position from 1
through the current entry count plus one.

For `-df`, Celune first looks for an exact case-sensitive filename. If there is
no exact match and the selector is decimal, it is treated as a 1-based index.
Repeated selectors, missing entries, and out-of-range indexes are argument
errors. `-rf` accepts filenames only. Removing a voice's final asset also
removes its voice metadata references. An edit that would leave an invalid
pack fails without replacing the original.

Successful edits preserve the pack generation, metadata, compression, and
unaffected entry order. The new pack is written to a temporary sibling,
validated, and then moved over the original.

```bash
celune ls voices/poc2.cevoice
celune tar -xf voices/poc2.cevoice ./unpacked
celune tar -af4 voices/custom.cevoice ./assets/identity.md
celune tar -df voices/custom.cevoice identity.md 2
```

Syntax errors and invalid selectors return exit code `5`. Invalid packs,
unsupported files, metadata violations, duplicate additions, existing
extraction targets, unavailable compression dependencies, and filesystem
failures return exit code `1`. When a pack uses an unavailable codec, Celune
names the required dependency instead of reporting the pack as invalid.
Adding a new indexed `.pt` entry requires PyTorch to validate the tensor.

The `-v` spelling is accepted both as the verbose start flag and as the version
alias by the dispatcher. Use `--verbose` and `--version` in scripts to avoid
ambiguity.

## Environment overrides

The launcher reads `CELUNE_LOG_LEVEL`, `CELUNE_BACKEND`, `CELUNE_HEADLESS`,
`CELUNE_LAUNCHER`, and `CELUNE_ROOT`. `CELUNE_ROOT` and the packaged launcher's
`--root <path>` option select a validated installation when automatic lookup
should be bypassed. Persistent settings belong in `config.yaml`. Environment
overrides are useful for one process, a service wrapper, or a packaged launcher.

## Headless logs

Headless logs use Python's `logging` pipeline and are written to standard error
as `LEVEL LOGGER MESSAGE`. Severity labels are padded for alignment and colored
on ANSI terminals: info is blue, warnings are yellow, and errors are red.
Leading message tags such as `[CEDTS]` are removed. Celune callback logs and
third-party Python logger records share the same handler, for example
`INFO     celune.core Initializing...` and `INFO     httpx HTTP Request: ... 200
OK`.
`log_level: info` shows info and higher-severity records, `verbose` also enables
Celune's verbose records, and `debug` includes debug records such as CEDTS
protocol diagnostics. Headless mode restores the previous root logging
configuration when it exits.

## Doctor checks

Doctor checks Python version, repository/default-config paths, version metadata,
the active interpreter/venv, core Python imports, system binaries, runtime
configuration, PyTorch build and CUDA backend, GPU architecture, and a compute
smoke test where possible. TTS backend dependencies belong to isolated CEDTS
worker environments, so doctor does not look for them in Celune's core Python
environment. Source-tree runs also check for a committed Git
checkout with a commit and show the upstream clone command when Git metadata is
missing.
Compiled releases use their bundled update manifest and do not need a local Git
checkout. The report distinguishes a missing prerequisite from an accelerator
that is present but unusable. `--fix` does not promise to repair third-party
GPU drivers or arbitrary backend environments. The optional eSpeak NG check is
a warning: without eSpeak NG, Celune still runs, but word-timed captions are
unavailable.

## CPU compatibility

The compiled Windows and Linux launchers check for AVX before starting Python.
On x86-64, AVX is a consistent startup requirement on both platforms. The
Python-side `doctor` report also checks the x86-64-v2 baseline used by Celune's
native dependencies: SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, and
LAHF/SAHF. ARM64 uses its native instruction-set baseline because AVX is an
x86 instruction set.

If AVX is unavailable, the launcher exits with code `9` and does not start the
Python runtime. Run `celune doctor` to inspect the complete CPU compatibility
report on a system where the feature probe is available.

## Exit behavior

The launcher uses typed exit codes for success, generic failure, unknown
arguments, already-running instances, no ANSI-capable terminal, launcher loss,
pending updates, and an unsupported CPU. Invalid piped input returns code `5`,
missing dependencies return code `4`, and speech or cleanup failures return
code `1`. A normal interactive start should use the launcher so process-loss,
CPU compatibility, and update handoff behavior are preserved.
Press ^C during the initial backend picker to interrupt startup. The
launcher reports the interruption.

## See also

- [Agent mode](../user-guide/agent.md)
