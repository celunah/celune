# Packaging

This page describes how contributors build, package, update, and deploy
Celune's compiled artifacts and documentation.

## CMake release builds

CMake builds a pinned static libsodium, compiles the C launcher and runs its
signature verification, compiles the Python core with Nuitka, then packages the
release. Use the `unsigned` preset for a validation archive or the `signed`
preset for a release archive:

```powershell
cmake --preset unsigned
cmake --build --preset unsigned
```

```bash
cmake --preset unsigned
cmake --build --preset unsigned
```

Prepare the external signing keys and configure the signed preset before its
first build:

```powershell
uv run python scripts\make_signing_key.py
```

```bash
uv run python scripts/make_signing_key.py
```

The signed preset then keeps the same two-step build workflow:

```powershell
cmake --preset signed
cmake --build --preset signed
```

```bash
cmake --preset signed
cmake --build --preset signed
```

Both presets build the `celune_release` target with at most two build jobs.
Nuitka's C compiler is also capped at two jobs.
The dependency chain enforces libsodium → C launcher and native signature
verification → Python core (Nuitka) → release packaging. Set up the source
environment with `python configure.py` first. It defaults to CUDA 13.2 and
installs direct HID support for Kraken V4. Use `--cuda-index` to choose another
supported index. Nuitka compiles Celune's own modules and uses the matching
`.venv` for third-party imports, including `hidapi`. The build uses
`uv run --no-sync` so synchronization cannot remove selected extras. Third-party
Python packages are not bundled into the Nuitka executable.
Run build tasks with
`uv run --no-sync poe build` for the unsigned preset or
`uv run --no-sync poe build_signed` for the signed preset, preserving the
selected PyTorch build.
The CI workflow also builds both platform archives for pushed tags matching
`v*`. These workflow artifacts are unsigned validation builds. Publish the
original ZIPs with their signed counterparts, following the signature steps
below.

## Python build target

Celune source installations support Python 3.12 through 3.14. Compiled
artifacts use Python 3.13 deliberately so v4 and v5 releases share one
CPython ABI. The CMake build pins the Nuitka invocation to Python 3.13.

Build from a Git checkout with at least one commit. CMake checks for a valid
`HEAD` before checking for running Celune binaries from this checkout, stopping
only those processes, or changing build artifacts. A GitHub
**Download ZIP** has no commit history and cannot supply the revision recorded
in `.celune-root` and the update manifest. Use a Git clone to build release
artifacts.

Celune treats a build as non-development only when `HEAD` matches an annotated
tag named for the project version, with or without a leading `v`. Lightweight
tags do not count, and tracked source changes or untracked non-ignored files
keep the development warning enabled. Release preparation generates
`.celune-root` directly in the package staging directory from the checkout
revision, without modifying or tracking a source-tree marker. Compiled bundles
store this decision in the `development` field of `celune-update.json`, so the
runtime can retain the correct status without shipping Git metadata. Earlier
manifests without this field are treated as development builds.

Compiled releases keep the matching Python 3.13 runtime environment separate
from the native launcher. On Windows, if `.venv` is absent, the launcher runs
the bundled `configure.py` to provision it with Python 3.13. A system
`python.exe` must be available on `PATH`, and first-run setup may download
Python and package dependencies. Python 3.14 remains available for source
development and source-based launches. A Python 3.14 `.venv` cannot run the
compiled 3.13 executable.

Each packaged Windows launcher run sets `CELUNE_LAUNCHER_EXE`. The Python
entrypoint uses that path to register `.cevoice` and `.cechar` under the
current user's `HKCU\Software\Classes` as `Celune.CharacterPack`, and `.cesn`
as `Celune.SingingScore`. Each open command quotes the launcher and passes the
selected file path. Source launches do not write associations. A pack opened
while Celune is running switches the existing instance to that pack. A CESN
score opened while running is submitted through the singing runtime. If no
singing backend is loaded, Celune tries to load SoulX-Singer into the right
V-pipe slot. The active pack must provide a singing voice; Celune does not
silently replace it with another character.

The packaged Windows app owns a per-user named pipe before runtime startup.
Subsequent launcher invocations forward the associated path to that owner and
exit instead of starting another UI. Requests wait in a bounded queue until the
engine is ready, then run sequentially. Windows packaging generates
`cevoice_association.reg` with the build's launcher path and includes it in the
release archive and update manifest. If the package is moved after extraction,
launch Celune once to refresh its current-user associations.

Windows builds use CMake, Visual Studio C++ tools, the launcher C sources, the
project icon/resource, and `scripts/write_update_manifest.py`. Linux builds
use CMake, GCC, Make, and `appimagetool`. Release preparation compares running
process executable paths with the current checkout's output binaries, leaving
same-named Celune processes from other checkouts untouched. CMake downloads the
pinned libsodium 1.0.22 source archive, verifies its SHA-256 digest, and builds
a static library as part of the release target. Linux compiles libsodium
without LTO so the launcher does not depend on a host archive or its LTO plugin
configuration.
The Windows build uses libsodium's `StaticRelease` MSVC project, whose static
CRT matches the launcher's `/MT` runtime. Install CMake 3.25 or newer, `uv`, and
the platform C compiler and build tools before configuring. Windows requires
the Visual Studio 2022 C++ tools. Linux also needs `appimagetool`.

CMake reads the project version from `pyproject.toml` during configuration and
watches that file for changes, so a version update refreshes the generated
launcher resource and release manifest on the next build. CMake configures
`resources/celune.rc.in` with that version, then compiles and links the resource
with the Windows C launcher. It supplies the Celune icon and the
`Celune Launcher` file identity.

On Windows, Nuitka includes Windows runtime DLLs, and the tracked
`resources/vcruntime140.dll` is placed beside the release executables and added
to the update manifest and archive. Linux builds produce the launcher,
Nuitka executable, AppImage, and archive. CMake stops only Celune processes
using the current checkout's output binaries before preparing output artifacts.

Typical output files are:

| Platform | Artifacts                                                                                                                                                                                                 |
|----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Windows  | `bin/celune.exe`, `bin/celune-bin.exe`, `bin/vcruntime140.dll`, `bin/cevoice_association.reg`, `bin/celune-update.json`, optional `bin/celune-update.sig`, `bin/Celune-win-x64.zip` or `bin/Celune-win-x64-signed.zip` |
| Linux    | `bin/bin/celune`, `bin/bin/celune-bin`, `bin/celune/`, `bin/celune.AppImage`, `bin/celune-update.json`, optional `bin/celune-update.sig`, `bin/Celune-linux-x64.zip` or `bin/Celune-linux-x64-signed.zip` |

The Windows archive contains `celune.exe`, `celune-bin.exe`,
`vcruntime140.dll`, `cevoice_association.reg`, update metadata, the packaged
`celune` worker sources,
`default_config.yaml`, the bundled voices, `resources/`, the update helper
`main.py`, and setup inputs `configure.py`, `pyproject.toml`, `uv.lock`, and
`README.md`. It also includes
`.celune-root`. Signed builds include `celune-update.sig`. Every packaged
sidecar is covered by the update manifest. The release ZIP defaults to a normal
install that stores mutable state in the platform's user-data directory. To
install it portably, create an empty `celune.portable` beside the launcher
before first launch, or set `CELUNE_PORTABLE=1` for the launch process.
The archive does not contain the legacy `celune-bin.cmd` compatibility wrapper.
The Linux ZIP contains the launcher and compiled runtime under `bin/`, with
the Python package under `celune/`, alongside these sidecars and runtime trees.
Inside the AppImage, the launcher and compiled runtime live in
`usr/bin/`, while the Python `celune/` package and repository marker remain at
the AppDir root. This keeps the executable name distinct from the package
directory and lets the launcher find the runtime and root marker by walking up
from `usr/bin`. `AppRun` resolves the launcher through the AppImage mount
point. The native launcher owns the runtime environment setup and checks for
AVX in native C before starting Python on x86-64,
consistently on Windows and Linux. The `doctor`, help, and version commands
remain available so a missing AVX capability can be diagnosed. The launcher
sets the compiled environment, owns update handoff, and preserves
process-loss behavior. Its terminal cleanup restores modes without scrolling
the cursor through the console buffer, so returning to the shell does not leave
a large blank region. If startup fails, the launcher preserves the visible
console and scans the rendered buffer for the last non-blank row before placing
diagnostics. This avoids trusting a cursor coordinate that Rich or Textual may
leave at the start of an earlier traceback row, so stale loading-screen
characters cannot overprint the error. `celune-bin` is not the user-facing
command. When the runtime is moved, the Windows and Linux launchers search
nearby user/system roots and fixed filesystem roots for a validated runtime.
They keep searching for up to sixty seconds or five hundred thousand folders
before reporting that Celune cannot be found. Each directory enumeration
has its own five-second budget. Before traversal, the launcher checks the
directory from which it was invoked and uses a valid local runtime immediately
when one is present. Fatal Textual UI return codes are propagated to this
launcher, so callback failures use the same preserved-output failure path as
startup errors. Search traversal is breadth-first, so progress levels are
processed in ascending order. Level transitions repaint immediately. Repeated
updates within one level are throttled. The loading screen's terminal-title and
early-shutdown helpers stay lightweight, so exiting before runtime
initialization cannot enter an undefined or heavy runtime-import path. ^C stops
an active runtime search, and the launcher failure screen handles errors from
the default, `start`, and `run` operations. Other CLI commands return their
own exit status directly. On Windows, a `CreateProcessA` failure with
`ERROR_FILE_CORRUPT` (1392) while starting the compiled runtime displays the
recovery guidance in [First
run](../getting-started/first-run.md#recover-a-corrupted-windows-runtime).
When the automatic lookup should be bypassed, the compiled launchers accept
`CELUNE_ROOT=/path/to/celune`, `--root /path/to/celune`, or
`--root=/path/to/celune`. The selected path must identify a valid Celune root.
The launcher removes `--root` and its value before forwarding the remaining
arguments to the runtime.

The native launcher's runtime root is identified by a `.celune-root` marker
containing a version, abbreviated commit, and date in the form
`v5.0.0 (d870260), 23/08/2026`. Release preparation generates this marker in
the package staging directory, and the archive includes it. The source
checkout's marker is ignored by Git. Run `python scripts/root.py` to refresh it
for local launcher searches. The optional post-commit hook does this
automatically without staging the marker. Configure it with
`git config core.hooksPath .githooks`. On Linux, make the hook executable with
`chmod +x .githooks/post-commit`. Release packaging does not depend on the
hook.

## Relocatable data

The runtime root is the packaged distribution root resolved from the compiled
executable, not the executable's containing directory or a Git checkout
installed above it. This matters for CMake Linux releases, where the launcher
and runtime live under `bin/` while the manifest and sidecars live at package
root. Release archives carry the default config,
voice packs, fonts, icon, and CEDTS worker source there. Workers import the
packaged source under their selected backend environment's Python, keeping
backend dependencies isolated from the core. See [Backend
environments](backends.md#backend-environments)
for the shared dispatch contract.

When `celune.portable` is present, mutable state lives under `data/` beside
the runtime: configuration, installed voices, extensions, outputs, caches,
Persona memory, logs, and backend environments. Without the marker, Celune uses
the platform's normal user-data directory. The AppImage defaults to user data
because its mounted image is read-only. Source-tree launches retain their
Git-checkout root for development and updates, while runtime data remains
outside the checkout. Set `CELUNE_PORTABLE=1` to use the portable layout for
source runs too. Portable mode requires a writable runtime directory. Explicit
`HF_HOME` and `HF_HUB_CACHE` values remain authoritative.

## Updates

The update manifest records the project version, Git revision, build branch,
artifact name, development status, and files. The `branch` field lets compiled
runtime banners identify the build without shipping `.git`. Detached builds
store an empty branch, and older manifests without this field leave the branch
label unavailable. The `development` field is `false` only for a matching
annotated release tag. Both fields are covered by the manifest signature when
the bundle is signed. Exit code 7 is `EXIT_PENDING_RESTART`: the launcher
silently restarts Celune when no manifest is present, and uses the existing
update helper and internal `__apply_update` command when the compiled bundle
contains a manifest. The UI terminal title changes to `Restarting` before the
handoff. Do not call that internal command directly. It is a launcher protocol.

The current signed-era updater accepts manifest paths beneath the package
root, such as `bin/celune` and `bin/celune-bin`. It verifies the complete
extracted file set and each manifest digest before replacing installed paths.
On POSIX, it restores regular-file permission bits from ZIP metadata so
launcher and runtime executables remain runnable after extraction.

### Manifest lookup and update handoff

Keep `celune-update.json` beside the compiled launchers. Source-build output
places it in `bin/`, while a standalone ZIP places it at the runtime root. The
native launcher checks the runtime root and its `bin/` child before starting
the update helper. The compiled updater prefers the manifest beside
`celune-bin` and falls back to the project root for older bundle layouts. The
helper applies updates beside the launcher, so the adjacent manifest advances
with the installed executables. New builds should not keep a second root copy,
which can become stale after an update.

Older v5.0.0 Windows launchers only check the project root when handing off an
update. For an already-built v5.0.0 checkout, copy the manifest to the root
once before launching the update:

```powershell
Copy-Item -LiteralPath .\bin\celune-update.json -Destination .\celune-update.json -Force
```

This bootstrap copy is ignored by Git. After the update, the newer compiled
updater prefers the current manifest beside its launcher in `bin/`. Rebuild
v5.0.0 with its source-repair patch or use v5.3.1 and later to avoid the
bootstrap step.

### Release signatures

Compatible release ZIPs carry `celune-update.json` and its detached
`celune-update.sig` Ed25519 signature. The signature covers the exact manifest
bytes. The manifest contains SHA-256 digests for the shipped executables and
runtime files. Signed launchers carry a root-signed public-key catalog in a
trailer after the executable image. The C launcher reads that keyring from its
own file, verifies the manifest signature and selected runtime digest, then
starts the runtime. The Python entrypoint independently reads the same launcher
trailer and verifies the signature and every listed file during startup. A
present but
invalid signature or a mismatched runtime digest rejects startup. When no
signature is present, the C launcher allows startup and Python warns that the
copy is unsigned. This keeps legacy JSON-manifest bundles usable. The updater
still rejects unsigned remote release ZIPs.

Release catalogs and root public keys are not stored in tracked source files.
The signing tool writes the build-local catalog and root public key outside the
checkout. Source-mode verification reads those external files from the paths in
`CELUNE_RELEASE_KEY_CATALOG_FILE` and `CELUNE_RELEASE_ROOT_PUBLIC_KEY_FILE`, or
from the standard user key directory. Without external trust data, source mode
rejects signed manifests. CMake generates the launcher root-key header under
its build directory, and the package carries the matching public key beside
the launcher for the compiled Python verifier. The root signs the build-local
catalog before the builder appends it to the launcher. A missing or invalid
trailer rejects a signed bundle. Private keys remain outside the checkout.
Previously published launchers keep their original key lists. Releases that
must remain verifiable by those launchers must use a key they already trust.

The key-preparation command above creates or reuses an unencrypted Ed25519
release-key PEM at
`%LOCALAPPDATA%\Celune\keys\release-ed25519-private.pem` on Windows and
`~/.celune/release-signing-key.pem` on Linux. It keeps the separate root key at
`%LOCALAPPDATA%\Celune\keys\release-keyring-root.pem` or
`~/.celune/release-keyring-root.pem`. The build-local public-key catalog is
`%LOCALAPPDATA%\Celune\keys\release_keyring.json` or
`~/.celune/release_keyring.json`. The generated root public key is written to
`%LOCALAPPDATA%\Celune\keys\release-keyring-root.pub` or
`~/.celune/release-keyring-root.pub`.

The script restricts generated private-key access to the current account,
rejects all key and trust-data destinations inside the checkout, never
overwrites an existing private key, and does not print private-key contents.
It preserves entries in an existing external catalog and adds the generated
root and release public keys. No release trust values are written to tracked
source files. CMake uses the external root public key to generate a
build-directory header, and the signed package includes the root public key
beside the launcher. `--no-configure` prepares these external files without
running CMake. The release key signs the manifest, while the root signs the
public-key catalog trailer.

`--output`, `--root-key`, `--catalog`, and `--root-public-key` select the
external release key, root key, catalog, and root public-key paths. The CMake
cache variables and matching environment variables select these paths when
configuring outside this script. For example, with keys created using
`--no-configure`:

```powershell
cmake --preset signed `
  -DCELUNE_RELEASE_SIGNING_KEY_FILE="C:\path\to\release-ed25519-private.pem" `
  -DCELUNE_RELEASE_ROOT_KEY_FILE="C:\secure\release-keyring-root.pem" `
  -DCELUNE_RELEASE_KEY_CATALOG_FILE="C:\secure\release_keyring.json" `
  -DCELUNE_RELEASE_ROOT_PUBLIC_KEY_FILE="C:\secure\release-keyring-root.pub"
cmake --build --preset signed
```

When using an existing root key at a custom path:

```powershell
uv run python scripts\make_signing_key.py `
  --output "C:\path\to\release-ed25519-private.pem" `
  --root-key "C:\secure\release-keyring-root.pem"
cmake --build --preset signed
```

```bash
uv run python scripts/make_signing_key.py --output "$HOME/keys/release-ed25519-private.pem"
cmake --build --preset signed
```

The native C signature tests run as part of both platform launcher builds. The
build fails before compilation when signed mode has no key. Publishing compiled
release assets must use signed ZIPs and preserve the detached
`celune-update.sig` file. Unsigned CI build artifacts are for build validation
and cannot be installed through the signed updater path. Historical ZIP releases
with compatible update metadata must retain their version and file contents and
gain a signed manifest and sidecar when migrated. Precompiled legacy clients do
not verify signatures themselves.

For each compatible GitHub release, keep the original ZIP under its existing
name as the unsigned archive and publish a second archive named
`Celune-{platform}-x64-{tag}-signed.zip`, for example
`Celune-win-x64-v5.0.0-signed.zip`. Signed builds now produce a
`Celune-win-x64-signed.zip` or `Celune-linux-x64-signed.zip` package. Rename it
to the versioned release name before publishing. The updater selects only the
signed archive whose name matches the release tag. It ignores the original
unsigned archive.

The `signed` suffix means that Celune's custom Ed25519 bundle anti-tamper
signature verifies against the root-authenticated keyring appended to the
launcher. It does not mean
that the executable has a CA-issued or Authenticode code-signing certificate.
The original ZIPs, which keep their existing names without the `-signed` suffix,
are unsigned because they have no Celune bundle signature. Legacy copies remain
allowed with a startup warning.

The published Windows and Linux ZIPs from v4.1.0 through v5.0.0 have signed
counterparts. Their original ZIP assets remain unchanged as unsigned copies.
Earlier source-only releases did not publish compatible update ZIPs.

### Signature troubleshooting

If Celune reports invalid update metadata, confirm that the archive contains
both update files, that the signature was made with the matching release key,
and that every manifest-listed file still matches its SHA-256 digest. Rebuild
the archive from the matching release output rather than editing a signed ZIP.

## See also

- [Source map](../reference/source-map.md)

## Documentation deployment

ReadTheDocs is configured by `.readthedocs.yaml`:

```yaml
version: 2
build:
  os: ubuntu-24.04
  tools:
    python: "3.13"
mkdocs:
  configuration: mkdocs.yml
python:
  install:
    - requirements: docs/requirements.txt
```

The documentation source is `docs/`, the navigation is `mkdocs.yml`, and
`mkdocs-material` is installed from `docs/requirements.txt`. Pushing the
configured repository branch triggers the ReadTheDocs webhook when the
project's GitHub integration is enabled. The published URL is
`https://celune.readthedocs.io/en/latest/`. The repository's
`.github/workflows/docs.yml` workflow builds the same MkDocs site in GitHub
Actions for documentation changes, but it does not replace the ReadTheDocs
incoming webhook. The site loads the canonical palette from
`celune/theme/colors.py`
into `docs/assets/stylesheets/celune.css` and uses Michroma for display text
and Outfit for body text.
