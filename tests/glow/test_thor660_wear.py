# SPDX-License-Identifier: Apache-2.0
"""Verify durable and fail-closed Thor flash-wear accounting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from celune.glow.ext.wear.thor660 import (
    MAX_WORST_PAGE_OPERATIONS,
    WARNING_WORST_PAGE_OPERATIONS,
    ThorWearLedger,
)


class TestThorWearLedger:
    """Verify commits are charged before writes and survive process restart."""

    def test_attempts_persist_as_two_worst_page_operations_each(
        self, tmp_path: Path
    ) -> None:
        """Persist each attempted commit as two page-program operations."""
        path = tmp_path / "thor-wear.json"
        ledger = ThorWearLedger(path)
        first = ledger.record_attempt()
        second = ThorWearLedger(path).record_attempt()
        assert (first.attempted_commits, first.worst_page_program_operations) == (1, 2)
        assert (second.attempted_commits, second.worst_page_program_operations) == (
            2,
            4,
        )
        assert ledger.status().worst_page_program_operations == 4

    def test_warning_is_persisted_at_conservative_threshold(
        self, tmp_path: Path
    ) -> None:
        """Persist and emit the warning only once at the configured threshold."""
        path = tmp_path / "thor-wear.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "attempted_commits": 2249,
                    "worst_page_program_operations": WARNING_WORST_PAGE_OPERATIONS - 2,
                    "warning_emitted": False,
                }
            ),
            encoding="utf-8",
        )
        ledger = ThorWearLedger(path)
        assert ledger.record_attempt().warning
        assert not ThorWearLedger(path).record_attempt().warning

    def test_budget_exhaustion_fails_before_another_commit_is_charged(
        self, tmp_path: Path
    ) -> None:
        """Reject attempts above the cumulative worst-page operation budget."""
        path = tmp_path / "thor-wear.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "attempted_commits": MAX_WORST_PAGE_OPERATIONS // 2,
                    "worst_page_program_operations": MAX_WORST_PAGE_OPERATIONS,
                    "warning_emitted": True,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="budget is exhausted"):
            ThorWearLedger(path).record_attempt()
        assert ThorWearLedger(path).status().attempted_commits == 2500

    def test_invalid_ledger_fails_closed(self, tmp_path: Path) -> None:
        """Reject unreadable JSON objects and inconsistent counters."""
        path = tmp_path / "thor-wear.json"
        path.write_text("not-json", encoding="utf-8")
        with pytest.raises(RuntimeError, match="unreadable"):
            ThorWearLedger(path).record_attempt()

        path.write_text("[]", encoding="utf-8")
        with pytest.raises(TypeError, match="unknown format"):
            ThorWearLedger(path).record_attempt()

        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "attempted_commits": 1,
                    "worst_page_program_operations": 4,
                    "warning_emitted": False,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="invalid counters"):
            ThorWearLedger(path).record_attempt()
