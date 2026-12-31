# Installation

This page lists supported environments and system dependencies, then shows how
to install and launch Celune from the source repository.

## Supported environments

Celune supports Python 3.12, 3.13, and 3.14 on Windows and Linux. The core
environment is GPU-oriented: most Persona and TTS features expect an NVIDIA
RTX 30-series-or-newer GPU, while CPU-only operation is supported for the Mini
backend. VRAM presets name the minimum total GPU capacity and reserve 2 GiB for
the system and other GPU users:

| Preset   | Total VRAM |   Allocated budget |
|----------|-----------:|-------------------:|
| `low`    |       6 GB |              4 GiB |
| `medium` |       8 GB |              6 GiB |
| `high`   |      12 GB |             10 GiB |
| `xhigh`  | All memory | All memory - 2 GiB |

An unprofiled hardware/model combination is allowed to start with a warning that
it may not work on that hardware. A confirmed profile that exceeds the budget
or current GPU headroom is rejected. Persona and standard agent models require
`high`. Registered smart 8B-tier models require `xhigh`.

The `doctor` command reports the active Python, PyTorch, CUDA, GPU, and system
dependency state. It is the first diagnostic to run when a feature is missing.

## System tools

Install these before using the corresponding features:

- SoX for audio inspection and conversion helpers.
- Rubber Band for high-quality time stretching and pitch shifting. Celune
  falls back to a simpler speed path when it is unavailable.
- OpenRGB, plus a compatible device, for audio-reactive lighting. Source setup
  and release builds include direct HID support for the Kraken V4. Thor 660
  supports discrete static color changes only with its verified static mode
  active. It receives no fades, brightness animation, or speech-reactive output.
  Updates persist the profile to flash. Source users need `glow-hid`.
- A C/C++ compiler for VoxCPM2 and any backend that builds native extensions.
- A driver that supports the installed PyTorch CUDA build. Celune's runtime
  check accepts CUDA 12.8 to 13.4. The setup helper defaults to CUDA 13.2,
  and CEDTS workers use a separate CUDA 12.8 stack.
- Symbolic-link support on Windows when developing or using workflows that
  create links.

The setup helper can install system tools with `apt` on Debian, Ubuntu, Mint,
and Pop!_OS, `pacman` on Arch, Manjaro, and EndeavourOS, `dnf` on Fedora,
Rocky Linux, and AlmaLinux, and `zypper` on openSUSE. Alpine Linux is supported
experimentally through `apk`, where some required packages may be unavailable.
On Debian-like Linux distributions, `sounddevice` commonly requires PortAudio
development headers such as `portaudio19-dev`. Install the equivalent package
on other distributions.

## Source installation

From a clean checkout:

GitHub's **Download ZIP** archive does not include Git metadata. Source builds
and in-place source updates require a Git checkout with a commit. Celune reports
when that metadata is missing and prints the upstream clone command. Clone the
repository with:

```bash
git clone https://github.com/celunah/celune
```

The project uses `uv` for dependency resolution. Run the setup helper from the
repository root:

```bash
python configure.py
```

The helper installs required system tools, synchronizes the Python environment,
creates Celune's AppData directories, and seeds the default configuration and
voice pack. It selects the recommended `cu132` PyTorch extra on both platforms.
Linux also installs the API, captions, and OpenZL extras. Windows installs the
API extra and leaves captions optional. OpenZL is skipped there because it is
not currently buildable. Choose another PyTorch CUDA index with
`--cuda-index cu128`, `--cuda-index cu130`, or `--cuda-index cu134`.
If all setup criteria are already satisfied, it asks, `You have already
configured Celune. Repair Celune?` Answer `yes` to remove and recreate the
project `.venv` before synchronizing dependencies, or press Enter to leave the
existing installation unchanged. Run the helper with a system Python
interpreter rather than the `.venv` interpreter when repairing, because the
active environment cannot safely remove itself.
Silero VAD is included with the selected CUDA extra for AI-assisted live
voice-conversion capture. `cechar4-openzl` adds
OpenZL-compressed CECHAR v4/v5 support on Linux.

For a dependency-only manual setup, select one CUDA extra. The `cu132` examples
below use the recommended index:

```bash
uv sync --dev --extra all --extra cechar4-openzl --extra cu132
```

```powershell
uv sync --dev --extra all --extra cu132
```

Do not use `--all-extras`, because the CUDA extras are mutually exclusive. Keep
the selected CUDA extra and either `all` or `glow-hid` on every `uv sync`
command. The `all` extra includes direct HID support, so Kraken support remains
installed alongside the API, captions, and duplex-voice dependencies.
Without a CUDA extra, uv does not install PyTorch. The CI runner uses
`uv run --no-sync` after syncing to preserve that selected environment.

Backend-specific dependencies are normally installed by Celune's isolated
backend environment manager. Do not add backend packages to core application
modules merely to make one backend importable.

## Launching

For source development, run the supported entrypoint through the project
environment:

```bash
uv run python main.py
```

The packaged launchers are preferred for compiled builds:

```powershell
.\bin\celune.exe
```

```bash
./bin/celune.AppImage
```

`celune-bin` is the implementation executable used by the launcher. Run the
user-facing `celune` launcher so environment setup, update checks, process
ownership, and shutdown behavior remain intact.

On Windows, the packaged launcher registers `.cevoice` and `.cechar` as Celune
character packs and `.cesn` as a singing score for the current user.
Double-clicking a pack activates it in Celune, even when Celune is already open.
If the pack cannot be activated, Celune keeps the configured character.
Double-clicking a `.cesn` file submits it to the singing runtime in the right
V-pipe slot. If needed, Celune loads SoulX-Singer there, provided the active
character pack has a singing voice. The Windows release also includes
`association.reg` for manual association setup. If you move the package
after extraction, launch Celune once to refresh its associations.

## First model download

The first load downloads the selected model and backend assets from their
configured sources. All launch modes use a Celune-owned Hugging Face cache
under the application data directory by default, including isolated backend
workers. On Windows this is typically
`C:\Users\<user>\AppData\Local\Celune\huggingface\hub`. Explicit
`HF_HOME` or `HF_HUB_CACHE` environment variables override these defaults.
Downloads are reported through Celune's startup progress path rather than raw
model progress bars. When an isolated backend environment must be created,
Celune also reports environment preparation, Python environment creation, and
dependency installation as they begin. These updates appear in the loading UI or
headless console while setup is still running.

## Optional environment variables

These variables are useful for diagnostics and deployment:

| Variable                | Effect                                                                               |
|-------------------------|--------------------------------------------------------------------------------------|
| `CELUNE_LOG_LEVEL`      | Initial log level: `info`, `verbose`, or `debug`.                                    |
| `CELUNE_BACKEND`        | Overrides the configured backend name.                                               |
| `CELUNE_HEADLESS`       | Overrides `headless`. Enabled values start without Textual.                          |
| `CELUNE_API_TOKEN`      | Supplies the API key as a bearer token when config does not contain one.             |
| `CELUNE_LAUNCHER`       | Marks a launch as owned by the Celune launcher.                                      |
| `CELUNE_THEME`          | Overrides the selected UI theme.                                                     |
| `CELUNE_AGENT_FS_TOOLS` | Overrides `agent.fs_tools` for the agent's unsandboxed filesystem and process tools. |
