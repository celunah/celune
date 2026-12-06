# SPDX-License-Identifier: Apache-2.0
"""Run a pinned Semgrep CE scan against changes from a Git baseline."""

from __future__ import annotations

import os
import subprocess
import sys

SEMGREP_VERSION = "1.187.0"


def _baseline_commit() -> str:
    """Resolve the caller-provided baseline or the current commit's parent."""
    configured_baseline = os.environ.get("CELUNE_SEMGREP_BASELINE")
    if configured_baseline:
        return configured_baseline

    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^"],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode == 0:
        return result.stdout.strip()

    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError("Semgrep CE requires a Git baseline commit")
    return result.stdout.strip()


def main() -> int:
    """Run Semgrep CE and preserve its exit status."""
    command = [
        "uvx",
        "--python",
        "3.13",
        "--from",
        f"semgrep=={SEMGREP_VERSION}",
        "semgrep",
        "scan",
        "--error",
        "--baseline-commit",
        _baseline_commit(),
    ]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(2)
