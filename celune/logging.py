# SPDX-License-Identifier: Apache-2.0
"""Standard Python logging integration for headless mode."""

import re
import sys
import copy
import logging
from typing import Optional, TextIO

from .terminal import supports_ansi
from .typing.aliases import LogLevel

_LOG_TAG_PREFIX = re.compile(r"^(?:\[[A-Za-z][A-Za-z0-9_-]*]\s*)+")
_LOG_LEVEL_WIDTH = 8
_LOG_LEVEL_COLORS = {
    "INFO": "34",
    "WARNING": "33",
    "ERROR": "31",
    "CRITICAL": "31",
}

_CENTRAL_CELUNE_LOGGERS = frozenset(
    {
        "celune.celune",
        "celune.core.callbacks",
        "celune.logging",
    }
)


def _logger_name_from_module(module_name: str) -> Optional[str]:
    """Return the compact Celune logger name for one implementation module."""
    if not module_name.startswith("celune.") or module_name in _CENTRAL_CELUNE_LOGGERS:
        return None
    return ".".join(module_name.split(".", maxsplit=2)[:2])


def _celune_logger_name() -> str:
    """Infer the Celune package logger that originated a callback log."""
    try:
        frame = sys._getframe(1)
    except ValueError:
        return "celune"

    while frame is not None:
        module_name = frame.f_globals.get("__name__")
        if isinstance(module_name, str):
            logger_name = _logger_name_from_module(module_name)
            if logger_name is not None:
                del frame
                return logger_name
        frame = frame.f_back
    return "celune"


def _record_level(
    severity: str,
    loglevel: LogLevel,
    logger_name: str,
    message: str,
) -> int:
    """Map callback severity and source verbosity to Python's log levels."""
    if severity == "error":
        return logging.ERROR
    if severity == "warning":
        return logging.WARNING
    if (
        loglevel == "debug"
        or logger_name == "celune.cedts"
        or message.startswith("[CEDTS] ")
    ):
        return logging.DEBUG
    return logging.INFO


class _HeadlessLogFormatter(logging.Formatter):
    """Remove message tags and align, then color, severity labels."""

    def __init__(self, use_color: bool) -> None:
        super().__init__("%(levelname)s %(name)s %(message)s")
        self._use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        """Format one record with stripped tags and an aligned level column."""
        formatted_record = copy.copy(record)
        formatted_record.msg = _LOG_TAG_PREFIX.sub("", record.getMessage())
        formatted_record.args = ()
        level_name = formatted_record.levelname
        padded_level = level_name.ljust(_LOG_LEVEL_WIDTH)
        color = _LOG_LEVEL_COLORS.get(level_name)
        if self._use_color and color is not None:
            padded_level = (
                f"\x1b[{color}m{level_name}\x1b[0m{padded_level[len(level_name) :]}"
            )
        formatted_record.levelname = padded_level
        return super().format(formatted_record)


class HeadlessLogging:
    """Temporarily route Celune and Python log records to one stream handler."""

    def __init__(self, log_level: LogLevel, output: Optional[TextIO] = None) -> None:
        self._log_level = log_level
        self._root_logger = logging.getLogger()
        self._previous_handlers = self._root_logger.handlers[:]
        self._previous_level = self._root_logger.level
        minimum_level = logging.DEBUG if log_level == "debug" else logging.INFO
        self._handler = logging.StreamHandler(output)
        self._handler.setLevel(minimum_level)
        self._handler.setFormatter(
            _HeadlessLogFormatter(supports_ansi(self._handler.stream))
        )
        for handler in self._previous_handlers:
            self._root_logger.removeHandler(handler)
        self._root_logger.addHandler(self._handler)
        self._root_logger.setLevel(minimum_level)
        self._closed = False

    def log_callback(
        self,
        msg: str,
        severity: str = "info",
        *,
        loglevel: LogLevel = "info",
    ) -> None:
        """Forward one Celune callback message as a standard log record."""
        if self._log_level == "info" and loglevel != "info":
            return
        if self._log_level == "verbose" and loglevel == "debug":
            return

        logger_name = _celune_logger_name()
        logger = logging.getLogger(logger_name)
        logger.log(_record_level(severity, loglevel, logger_name, msg), msg)

    @staticmethod
    def error_callback(msg: str) -> None:
        """Forward one Celune error callback as a standard error record."""
        logging.getLogger(_celune_logger_name()).error(msg)

    @staticmethod
    def startup_callback(msg: str) -> None:
        """Forward one startup progress message through Celune's core logger."""
        logging.getLogger("celune.core").info(msg)

    def close(self) -> None:
        """Restore the root logger configuration that preceded headless mode."""
        if self._closed:
            return

        for handler in self._root_logger.handlers[:]:
            self._root_logger.removeHandler(handler)
        for handler in self._previous_handlers:
            self._root_logger.addHandler(handler)
        self._root_logger.setLevel(self._previous_level)
        self._handler.close()
        self._closed = True
