# Testing

This page is for Celune contributors who run or extend the pytest suite. It
defines Celune's friendly pytest output, the parallel worker contract, the
local test commands, and the limits of incremental test selection.

## Read the test output

The test suite loads `tests/celtest.py` as a pytest plugin through
`tests/conftest.py`. It keeps pytest's collection, fixtures, warning capture,
reporting hooks, and exit codes, while replacing pytest's terminal presentation.
Its result-status hook takes precedence over other pytest plugins, so foreign
categories such as an `u`/unknown marker cannot leak into Celtest's status row
or add a second percentage progress display.
Without `-v`, it prints a compact status row as tests finish, followed by the
totals:

```text
testing [app name and version]

....................

passed 20/20 time 0:10 warnings 0
```

Non-verbose output does not include test descriptions or failure tracebacks. If
tests fail or emit warnings, concise details appear directly below the totals.
With `-v`, ANSI-capable terminals show a processing line followed by the final
result and detailed display:

```text
testing [app name and version]

? friendly test description
. friendly test description
F friendly test description
[pytest's exact failure representation]
W friendly test description
E friendly test description

passed 2/4 time 0:01 warnings 1

W warnings
[warnings reported during tests]

test failure hint
[a concise assertion or exception explanation]
```

When ANSI markup is unavailable, verbose mode omits the processing `?` line and
emits each final result directly as a plain line terminated by `\n`. It does not
use carriage-return replacement.

`F` marks assertion-style failures, while `E` marks execution, setup, teardown,
collection, and other errors. Timed-out tests use the red `T` marker. Configured
skips use the blue `S` marker. Tests that were collected but never started use
`N`.

If ^C interrupts a run after collection, Celtest keeps any completed test
results already shown and ends with a simple `interrupted` message. It omits
the interruption hint, totals, and all incomplete or skipped test entries:

```text
interrupted
```

The header uses `project.version` and `tool.celtest.display_name` from the
active project's `pyproject.toml`, falling back to `project.name` when no
display name is configured. Non-verbose output appends each completed status
symbol once, avoiding carriage-return redraws in interactive terminals and
redirected output. When ANSI markup is unavailable, these symbols and summary
details are emitted without color. ANSI-capable verbose terminals use a raw
carriage return and fixed-width padding for processing lines, including
controller output from parallel runs. Non-ANSI verbose output emits only final
results as plain newline-terminated lines.
Assertion-style failures are marked `F`. Execution, setup, teardown, collection,
and other errors are marked `E`, including when a failed test also produces
warnings. Skipped tests are omitted from the final list, count, and summary.
Fallback descriptions preserve common Celune acronyms such as `UI`, `TTS`, and
`VRAM`. Parallel runs label worker startup as `setting up parallel test
harness`.
Collection and other fatal errors use a separate failure block with module names
and a concise hint. Configured skips appear as blue `S` markers in the
non-verbose status row, while tests prevented from starting use `N` and are
reported as `N not run N`. The `test collection failed` block is reserved for
actual collection failures. Interruptions use `interrupted`.

Decorate tests with a friendly description, and optionally provide a stable
failure explanation:

```python
from tests.celtest import celtest


@celtest("loads the default voice")
def test_default_voice() -> None: ...


@celtest(
    "rejects an unknown voice",
    hint="The selected voice is not present in the active voice pack.",
)
def test_unknown_voice() -> None: ...
```

The decorator stores metadata without wrapping the test callable and preserves
the supplied description exactly, including its capitalization and punctuation.
Existing tests without metadata use their first non-empty docstring line as the
friendly description after lowercasing its sentence opener and removing one
terminal period. Names and acronyms elsewhere in that line are preserved.

## Run the suite

Set up the environment with `python configure.py` first. It installs the
platform's test dependencies and defaults to the recommended `cu132` index.
Use `python configure.py --cuda-index cu128` (or `cu130` or `cu134`) to select a
different index.

The default development test task uses two xdist workers and keeps each test
module on one worker:

```bash
uv run --no-sync poe test
```

CI uses the complete serial task so worker startup, process-global state, and
subprocess tests run in one pytest process. Use the same task when debugging a
failure or investigating process-global state:

```bash
uv run --no-sync poe test_basic
```

The basic task runs the complete `tests/` collection without xdist. Both
tasks return pytest's exit status and include all selected tests.

When the repository's `.githooks/pre-push` hook is enabled, it runs
`scripts.pre_push` before `scripts/run_ci.py`. The helper uses
`configure.sync_arguments` and `uv.lock` to synchronize the platform's test
extras with `uv sync --locked --exact`. It detects the selected CUDA extra
from installed PyTorch wheel tags, including torchvision and torchaudio when a
CPU PyTorch wheel has replaced only the main package. Clean CPU environments
stay CPU-only, and fully installed non-CUDA extras are explicitly retained.
Exact syncing removes stale CUDA companions when the CPU stack is selected,
preventing CPU Torch from coexisting with CUDA torchvision or torchaudio. If
companion CUDA wheel tags conflict, the hook stops rather than guessing.

Every test has a 125-second timeout supplied by `pytest-timeout`. Celtest marks
a timed-out test with a red `T`. On platforms with `SIGALRM`, pytest reports the
timeout as a test failure and continues. Celtest also marks failed positive
`Event.wait(timeout=...)` assertions with `T`, since they represent an expired
synchronization deadline rather than an ordinary assertion. If a timeout is
reported as an error, Celtest includes it in both the `T timeouts` and `E errors`
details. On platforms without `SIGALRM`, including Windows, the timeout plugin
uses a timer thread, and Celtest prints `T` before
the plugin terminates the test process and writes thread traces. In serial mode,
that hard exit prevents the normal final totals. With xdist, Celtest's controller
watchdog records the timed-out worker and fails the run while preserving its
summary.

Override the limit with `PYTEST_TIMEOUT`, in seconds. For example:

```bash
PYTEST_TIMEOUT=300 uv run --no-sync poe test_basic
```

## Run end-to-end workflows

The `e2e` marker selects deterministic user-facing smoke tests across Celune's
HTTP API, mounted Gradio event graph, and Textual startup/shutdown path. These
tests use fixture audio and fake runtime responses, so they do not download
models or require a GPU or physical audio device. The normal development and CI
tasks include them.

Run only the marked workflows with:

```bash
uv run --no-sync poe test_e2e
```

Celtest reports their pass, failure, warning, and skip outcomes like other
pytest items. Their `E2E:` descriptions identify them in verbose output. The
marker also supports ordinary pytest selection with `-m e2e`.

GitHub Actions prepares a `Core engine` row and one row for every backend in
`BACKEND_MANIFESTS`. The core row runs the complete serial suite with
`uv run --no-sync poe test_basic`, linting, type checking, and the import smoke
check after syncing one CUDA extra.
Each backend row provisions that backend's declared CEDTS dependencies and runs
Ruff, Pylint error checks, Pyrefly, and docstring coverage against its adapter
source using the manifest's Python version. Pylint's `no-member` and
`not-callable` diagnostics are disabled for adapters because it cannot resolve
some Torch callables or source-only classes. Pyrefly checks their types, while
Ruff checks style and syntax. The core row also checks shared backend support
modules, which are excluded from the general Pylint and Pyrefly runs. Backend
rows perform static analysis only: they do not import or start an adapter, load
model weights, or run inference.

The core row allows 30 minutes for checkout, system packages, dependency
installation, linting, type checking, and tests. Backend rows allow 60 minutes
for a cold CEDTS dependency environment and static analysis. At most two matrix
rows run concurrently to limit pressure from the CUDA-enabled PyTorch packages.

Platform-specific tests use the shared `tests.platform` skip markers. Linux-only
tests are skipped on Windows, and Windows-only tests are skipped on Linux.
Celtest reports those configured skips with `S`. Tests that only model another
platform's branch with mocks remain portable and run on both systems.

## Keep tests parallel-safe

Each xdist worker receives a unique Celune data root before test modules are
collected. Hugging Face and Numba caches are placed below that root, so tests
must resolve application data through Celune's path helpers instead of writing
to a fixed user directory.

Tests should follow these rules:

- use pytest's `tmp_path` or `tempfile` for generated files.
- mock audio devices, GPU queries, network ports, and external subprocesses.
- restore environment variables, singleton guards, background threads, and
  process handles during teardown.
- bound asynchronous synchronization waits so a broken test fails instead of
  waiting indefinitely.
- pass fake TTS and voice-conversion backends, or patch backend resolution, in
  orchestration tests so named backends cannot provision model environments.
- keep tests within one module when they intentionally share class or module
  fixtures, because `--dist loadfile` does not split a module across workers.

The worker roots isolate filesystem caches, but they do not virtualize physical
audio devices, GPUs, operating-system ports, or external services. Tests that
need those resources must provide fakes or use an explicitly serial task.

## Use incremental local selection

For local iteration, testmon records coverage-based test dependencies in the
ignored `.testmondata` file:

```bash
uv run --no-sync poe test_changed
```

The first run establishes dependency data. Later runs select tests affected by
changed Python code and retain failing tests. Testmon can observe Python code
executed in the pytest process, but it cannot reliably infer changes to
generated assets, runtime configuration, external tools, or code executed only
inside CEDTS worker subprocesses. Run `uv run --no-sync poe test` before
handing off a change and in CI.

## Verify failures

The plugin retains setup, call, and teardown failures and writes pytest's
original failure representation immediately after the failed test's `F` or `E`
line. It derives the final hint from pytest's assertion or exception message,
without stack frames. A decorator `hint=` overrides that derived text.

Collection failures, fatal pytest errors, and interruptions retain pytest's
non-zero exit status and are reported with a concise explanation instead of a
second terminal traceback. Interruptions omit incomplete and skipped test
entries as well as the normal totals summary.

When parallel execution fails:

1. Re-run the affected node with `uv run --no-sync poe test_basic` or a
   focused pytest invocation.
2. Check for fixed paths, environment mutations, open worker processes,
   singleton state, physical-device access, or shared cache writes.
3. Add isolation or teardown to the test before restoring it to the parallel
   task.

After syncing the selected CUDA extra, the canonical project validation command
uses the existing environment without resynchronizing it:

```bash
python scripts/run_ci.py
```

## See also

- [Validation standards](validation.md)
- [Architecture](architecture.md)
