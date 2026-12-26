# Celune's Philosophies

## What you are working on

Celune is a local-first, real-time character and voice ecosystem for expressive
speech, singing, and voice conversion. C-Aware provides full-duplex conversation,
VPipe routes speech, voice-conversion, and singing runtimes, Audition supports
voice design, and Persona powers character conversations and agent workflows.
Celune also combines configurable voice packs, long-form narration, DSP, GPU
inference, a Textual TUI, a FastAPI service, and a Gradio WebUI. It targets
Windows and Linux with Python 3.12-3.14. Many features require an RTX 30-series
GPU or newer. CPU-only support is limited to Pocket TTS.

**Project map:** `celune/core/` owns startup and lifecycle.
`celune/pipeline/`, `celune/persona/`, and `celune/agent/` own generation,
character conversations, and tool execution. `celune/backends/` contains
isolated TTS/VC integrations. `celune/audio/`, `celune/cedts/`,
`celune/cevoice/`, `celune/registry/`, and `celune/dataclasses/` hold shared
audio, transport, voice-pack, registry, and event contracts. `celune/ui/`,
`celune/webui/`, `celune/server/`, and `celune/extensions/` provide the TUI,
browser UI, API, and extension surfaces.
`docs/` is the technical documentation, `tests/` the automated coverage, and
`scripts/`, `launcher/`, and `cmake/` support development and packaging.

## Do this

- **Work in scope.** Inspect the worktree and relevant callers, tests, and docs
  first. Preserve intentional edits. Keep changes focused, reuse the existing
  architecture, and prefer small cohesive modules. Create a focused subpackage
  instead of growing a long top-level module when responsibilities form a
  boundary. Python source files, including tests and scripts, should usually
  stay at or below 100 KB. This is a recommendation, not a hard limit.
- **Search commands.** Prefer `rg` over plain `grep` for repository searches.
- **Choose the right workflow.** Use one agent for coupled, small, or unclear
  work. Delegate only independent work when it saves coordination time. Give
  each worker exclusive files and keep integration, final review, docs,
  localization, formatting, and validation with the lead. When controls exist,
  use a coding-capable model with medium reasoning for solo/lead work and a
  strong reasoning-capable model with extra-high reasoning for delegated
  workers. If an effort level is unavailable, use the closest supported one.
  Select from the available configuration based on capability, not a required
  model name or provider.
- **Use project conventions.** Prefer concrete types and classic `Union` /
  `Optional` unions. Reuse existing values and helpers. Keep standard-library,
  third-party, and local imports in separate groups. Sort statements in each
  group from shortest to longest, preserve multiline imports, prefer relative
  local imports, and keep Pylint `C0412` clean without ignore directives.
  At task end, sort and verify imports in each modified Python file. Keep Python
  module names under `celune/` to one word each. When a responsibility needs a
  compound name, use a focused subpackage with one-word path components instead
  of an underscored or concatenated module name. Preserve Python special module
  names such as `__init__.py` and `__main__.py`.
  Format exceptions in Python style (`Error: error description`), reuse matching
  exceptions from `celune.exceptions`, and define new Celune-specific
  categories there.
- **Localize user-visible text.** Resolve UI, CLI, API, script, and example
  strings through `string("key", **kwargs)`. Keep keys at most 50 characters
  and values at most 100. Use stable keys and remove obsolete entries. Keep
  tracebacks, paths, protocol data, and raw technical errors out of the locale
  database.
- **Keep platform and dependencies portable.** Support Windows and Linux on
  Python 3.12-3.14. Check `pyproject.toml` before adding core imports. Backend
  packages belong in backend code or isolated workers. Guard platform-specific
  APIs so other supported platforms can type-check, and skip tests for other
  platforms. Use `uv`. Run `python configure.py` for setup. It selects CUDA
  13.2 by default; use `--cuda-index cu128`, `cu130`, or `cu134` to choose
  another PyTorch index. If `uv` reports access denied, retry with `--no-cache`.
  Do not alter the environment to work around failures.
- **Preserve runtime contracts.** Keep startup's default theme and loading
  screen ahead of core or backend imports. Reuse audio, playback, buffering,
  stream, and DSP abstractions. Apply runtime themes after initialization. Use
  normalized `np.float32` audio in `[-1, 1]`
  and keep audio calculations in float32 unless precision requires float64.
  Write audio files as 24-bit, 48 kHz FLAC. Preserve API behavior and
  request/response models. Keep WebUI behavior consistent with the TUI and do
  not make it depend on raw REST calls. Retain checks and fallbacks for system
  tools such as SoX, Rubber Band, OpenRGB, CUDA, and native build tools.
- **Keep the UI Celune-specific.** Preserve the established palette and visual
  identity. Treat the WebUI as the high-resolution counterpart to the TUI,
  support touch as well as keyboard input with visible button alternatives for
  shortcuts, and use current Gradio APIs. Prefer pointer/hover queries when the
  input method matters.
- **Document behavior with the change.** Put technical docs under `docs/` and
  follow the detailed structure and writing conventions in
  `docs/development/documentation.md`. Include the information readers need to
  safely choose, configure, operate, and troubleshoot changed behavior. Keep
  `mkdocs.yml` navigation current when pages or navigation change, and run
  strict MkDocs and MarkdownLint for documentation changes. Distinguish
  Celune's Apache 2.0 license (5.0.0+) from its earlier MIT license and from
  third-party model and asset licenses.
- **Validate proportionally and report honestly.** After code changes, run
  `python scripts/update_docstrings.py`, replace remaining placeholder
  docstrings (remove typing/dataclass placeholders), then run
  `uv run ruff format .`. Run CI when the diff changes Celune Python. Skip it
  for docs-only or non-Celune-Python changes. Use the canonical
  `python scripts/run_ci.py`. It includes Ruff, Pylint, Pyrefly, Semgrep CE,
  and tests. Use
  `poe test_basic` only when host resources cannot support `poe test`. Do not
  rerun completed CI stages after a stall. Find the cause and run only
  incomplete checks after fixing it. Do not narrow validation after a failure.
  Report failures, timeouts, warnings, and unavailable checks accurately. After
  validation, remove project-owned `__pycache__` directories, excluding virtual
  environments.
- **Publish cleanly.** Keep `dev` as the integrated branch and push complete
  merged Celune work there. Create `<version>/<feature>` branches only when
  requested. Review requested feature branches before merging them to `main`.
  Use one Conventional Commit per meaningful change.

## Don't do that

- Don't make unrelated refactors, re-export symbols during refactors, create a
  parallel architecture, or hardcode values already owned by the project.
- Don't use semicolons when writing documentation, strings, Markdown files, etc.
  Prefer using colons or commas instead.
- Don't add unnecessary dependencies, placeholder implementations, or TODOs.
  Don't silently disable features to satisfy tests.
- Don't use PEP 604 unions or broad `Any` / `object` types without a concrete
  need. Don't inline English UI/API strings or localize raw diagnostics.
- Don't import backend-only packages into core code, use `pip` directly, run
  tests through a standalone `pytest` or `.venv` Python command, or use cache
  overrides such as `UV_CACHE_DIR`.
- Don't bypass Celune's audio/runtime abstractions, skip system dependency
  checks without understanding their impact, emit unnormalized audio, or
  produce audio files outside the required FLAC format. Protect long-form
  narration and don't add unsupported markup/control tags or large audio/game
  frameworks for small playback tasks.
- Don't move heavy imports ahead of the startup loading screen, replace
  established UI behavior with generic Hugging Face-style styling, rely on
  screen width alone for touch behavior, or route WebUI actions through raw
  REST calls.
- Don't duplicate technical contracts across docs, omit required docs/nav or
  validation updates, or put `README.md`, `AGENTS.md`, or lore-only Markdown in
  `docs/` unless the repository explicitly requires it. Ignore
  `about-celune.md` and similar lore files as factual project documentation.
  Don't imply third-party models or assets are covered by Celune's license.
