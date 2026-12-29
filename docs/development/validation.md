# Validation standards

This page defines the validation workflow for Celune code, documentation,
packaging, and cross-platform changes.

## Canonical checks

For logical Python changes, the repository's canonical command is:

```bash
python scripts/run_ci.py
```

Before CI, format the repository:

```bash
uv run ruff format .
```

The CI workflow checks formatting, Pylint, Pyrefly, docstring coverage, unit
tests, import smoke tests, Semgrep CE, and Windows/Linux launcher builds. It
syncs
one CUDA extra before running project checks with `uv run --no-sync`:

```bash
uv sync --dev --extra all --extra cechar4-openzl --extra cu132 --extra glow-hid
```

```powershell
uv sync --dev --extra all --extra cu132 --extra glow-hid
```

The wrapper ignores Celtest status and summary lines, so descriptions
containing warning-related words do not become false-positive GitHub warning
annotations, including the final `warnings N` summary.

## Semgrep CE check

The canonical CI sequence runs Semgrep Community Edition through
`scripts/run_semgrep.py`. It installs the pinned Semgrep CLI version `1.187.0`
in an isolated `uvx` environment and uses the public community rules without a
Semgrep account or token. The rules are retrieved from the Semgrep Registry at
scan time, so their contents can change independently of the pinned CLI.

Semgrep compares the working tree with a Git baseline and fails on findings
introduced since that baseline. GitHub Actions uses the pull request merge base
or the previous push commit. Local runs default to `HEAD^`, or accept an
explicit
commit through `CELUNE_SEMGREP_BASELINE`. This delta gate avoids blocking on
existing repository findings. It does not establish that all existing findings
are resolved, and the scanner is not a proof of security.

To run the same local check directly:

```bash
uv run python scripts/run_semgrep.py
```

The standalone CLI requires network access to download Semgrep and its community
rules. Celune's runtime dependencies do not include Semgrep.

Do not infer success from a reduced test collection. If a native DLL, CUDA,
PortAudio, SciPy, safetensors, or cache permission failure prevents collection,
report it as an environment failure and distinguish it from test assertions.

## Docstrings and imports

After changing Python, run `scripts/update_docstrings.py`, inspect every
mechanical edit, replace placeholders with real documentation, and run Ruff
format again. It is allowed to update many files, so review the diff and keep
only changes belonging to the task. Sort imports in every modified Python file
as standard library, third party, then local relative imports, with the
repository's length-sorted convention.

Delete generated `__pycache__` directories before handing off. They are not
part of Celune's compiled-artifact boundary.

## Documentation checks

MarkdownLint checks every technical page under `docs/` using the repository
root `.markdownlint.json` configuration:

```bash
npx --yes markdownlint-cli2 "docs/**/*.md"
```

This command requires Node.js 22 or newer. The GitHub Action supplies Node.js
24 automatically.

ReadTheDocs builds the repository with `.readthedocs.yaml`, Python 3.13, and
`docs/requirements.txt`, which installs `mkdocs-material`. Validate locally
with:

```bash
uv run --no-project --with mkdocs-material mkdocs build --strict
```

Strict mode catches missing navigation pages and broken relative links. Check
that gallery assets are under `docs/`, because ReadTheDocs only publishes the
configured MkDocs documentation tree.

## Focused checks

For a docs-only change, a strict MkDocs build, link/path inspection, and Git
diff review are the relevant gates. Do not claim the full Python CI passed when
no Python validation was needed or when native prerequisites prevent it. For
format/protocol/API changes, add the corresponding focused tests and then run
the canonical CI when the environment allows it.

## Localization database

The English localization table in `celune/lang/en.json` is the source of truth
for user-facing source strings. Keep keys at 50 characters or fewer and values
at 100 characters or fewer. Split longer notices into multiple entries. CEDTS
protocol failures, exception details, paths, and other implementation
diagnostics stay in code. Only their user-facing summary belongs in the table.
Diagnostic tags such as `[ERROR]` and `[Core]` are engine-owned prefixes and
must be added by runtime code, never stored in translated values.
The localization tests verify these limits, reject technical CEDTS namespaces,
reject tagged values, and check static `string()` and `tagged_string()`
references.
