# SPDX-License-Identifier: Apache-2.0
"""Durable flash-wear accounting for Thor 660 profile commits."""

from __future__ import annotations

import os
import json
import logging
import importlib
import threading
from types import TracebackType
from typing import Self, BinaryIO, Optional, Protocol, cast
from pathlib import Path
from dataclasses import dataclass

from ....paths import app_data_dir

MAX_WORST_PAGE_OPERATIONS = 5000
WARNING_WORST_PAGE_OPERATIONS = 4500
OPERATIONS_PER_COMMIT = 2
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ThorWearStatus:
    """Durable count of attempted worst-case Thor page-program operations."""

    attempted_commits: int
    worst_page_program_operations: int
    warning: bool


class FcntlModule(Protocol):
    """The POSIX file-lock calls used when Celune runs on Linux."""

    LOCK_EX: int
    LOCK_UN: int

    def flock(self, file_descriptor: int, operation: int) -> None:
        """Lock or unlock one ledger file descriptor."""


class MsvcrtModule(Protocol):
    """The Windows file-lock calls used when Celune runs on Windows."""

    LK_LOCK: int
    LK_UNLCK: int

    def locking(self, file_descriptor: int, mode: int, byte_count: int) -> None:
        """Lock or unlock a byte range in the ledger lock file."""


class _FileLock:
    """Cross-process lock for the small JSON wear ledger."""

    def __init__(self, path: Path) -> None:
        """Store the lock path without opening it."""
        self.path = path
        self._handle: Optional[BinaryIO] = None
        self._fcntl: Optional[FcntlModule] = None

    def __enter__(self) -> Self:
        """Open and lock the ledger lock file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        self._handle = handle
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\x00")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                msvcrt = cast(MsvcrtModule, importlib.import_module("msvcrt"))
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                fcntl = cast(FcntlModule, importlib.import_module("fcntl"))
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                self._fcntl = fcntl
        except Exception:
            handle.close()
            self._handle = None
            raise
        return self

    def __exit__(
        self,
        _exception_type: Optional[type[BaseException]],
        _exception: Optional[BaseException],
        _traceback: Optional[TracebackType],
    ) -> None:
        """Unlock and close the lock file."""
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            if os.name == "nt":
                msvcrt = cast(MsvcrtModule, importlib.import_module("msvcrt"))
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            elif self._fcntl is not None:
                self._fcntl.flock(handle.fileno(), self._fcntl.LOCK_UN)
        finally:
            handle.close()


class ThorWearLedger:
    """Count every profile commit attempt before its first flash operation."""

    def __init__(self, path: Optional[Path] = None) -> None:
        """Create a process-safe ledger at the provided or application path.

        Args:
            path: Optional ledger file path, injectable for tests.
        """
        self.path = path or app_data_dir(create=False) / "glow" / "thor660-wear.json"
        self._thread_lock = threading.Lock()

    def _read(self) -> tuple[int, int, bool]:
        """Load and validate the on-disk counters, failing closed if damaged."""
        if not self.path.exists():
            return 0, 0, False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError("Error: Thor 660 wear ledger is unreadable") from error
        if not isinstance(data, dict):
            raise TypeError("Error: Thor 660 wear ledger has an unknown format")
        version = data.get("version")
        if not isinstance(version, int) or isinstance(version, bool) or version != 1:
            raise RuntimeError("Error: Thor 660 wear ledger has an unknown format")
        commits = data.get("attempted_commits")
        operations = data.get("worst_page_program_operations")
        warning_emitted = data.get("warning_emitted")
        if (
            not isinstance(commits, int)
            or isinstance(commits, bool)
            or commits < 0
            or not isinstance(operations, int)
            or isinstance(operations, bool)
            or operations < 0
            or not isinstance(warning_emitted, bool)
            or operations != commits * OPERATIONS_PER_COMMIT
        ):
            raise RuntimeError("Error: Thor 660 wear ledger has invalid counters")
        return commits, operations, warning_emitted

    def _write(self, commits: int, operations: int, warning_emitted: bool) -> None:
        """Atomically and durably persist counters while the file lock is held."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        payload = {
            "version": 1,
            "attempted_commits": commits,
            "worst_page_program_operations": operations,
            "warning_emitted": warning_emitted,
        }
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(payload, indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            if os.name != "nt":
                directory_descriptor = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_descriptor)
                finally:
                    os.close(directory_descriptor)
        finally:
            temporary.unlink(missing_ok=True)

    def record_attempt(self) -> ThorWearStatus:
        """Durably count one ambiguous or completed commit before writing.

        Returns:
            ThorWearStatus: The persisted commit and worst-page operation counts.

        Raises:
            RuntimeError: If the ledger is unreadable, invalid, or the conservative
                budget is exhausted. Callers must not send the flash command after
                an error.
            TypeError: If the ledger's JSON value is not an object.
        """
        lock_path = self.path.with_suffix(".lock")
        with self._thread_lock, _FileLock(lock_path):
            commits, operations, warning_emitted = self._read()
            next_operations = operations + OPERATIONS_PER_COMMIT
            if next_operations > MAX_WORST_PAGE_OPERATIONS:
                raise RuntimeError("Error: Thor 660 flash-wear budget is exhausted")
            next_commits = commits + 1
            should_warn = (
                next_operations >= WARNING_WORST_PAGE_OPERATIONS and not warning_emitted
            )
            self._write(next_commits, next_operations, warning_emitted or should_warn)

        if should_warn:
            LOGGER.warning(
                "Thor 660 reached %s of %s worst-page flash-program operations",
                next_operations,
                MAX_WORST_PAGE_OPERATIONS,
            )
        return ThorWearStatus(next_commits, next_operations, should_warn)

    def status(self) -> ThorWearStatus:
        """Return the durable counters without adding a write attempt."""
        with self._thread_lock, _FileLock(self.path.with_suffix(".lock")):
            commits, operations, warning_emitted = self._read()
        return ThorWearStatus(commits, operations, warning_emitted)
