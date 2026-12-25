# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared standard-library logging bridge."""

import io
import logging
from unittest import mock

# noinspection PyProtectedMember
from celune.logging import (
    HeadlessLogging,
    _logger_name_from_module,
)


def test_logger_names_follow_celune_package_boundaries() -> None:
    """Compress Celune module paths into the expected logger namespaces."""
    assert _logger_name_from_module("celune.core.lifecycle") == "celune.core"
    assert _logger_name_from_module("celune.audio") == "celune.audio"
    assert _logger_name_from_module("celune.cedts.remote") == "celune.cedts"
    assert _logger_name_from_module("celune.core.callbacks") is None
    assert _logger_name_from_module("httpx") is None


def test_headless_logging_unifies_celune_and_third_party_records() -> None:
    """Format Celune callbacks and third-party records through one handler."""
    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers[:]
    original_level = root_logger.level
    httpx_logger = logging.getLogger("httpx")
    httpx_level = httpx_logger.level
    httpx_handlers = httpx_logger.handlers[:]
    httpx_propagate = httpx_logger.propagate
    httpx_logger.handlers.clear()
    httpx_logger.setLevel(logging.NOTSET)
    httpx_logger.propagate = True
    output = io.StringIO()
    headless_logging = HeadlessLogging("debug", output)

    try:
        with mock.patch(
            "celune.logging._celune_logger_name",
            side_effect=(
                "celune.core",
                "celune.audio",
                "celune.core",
                "celune.core",
            ),
        ):
            headless_logging.log_callback("[AGENT] Initializing...")
            headless_logging.log_callback(
                "No suitable audio device.",
                "warning",
            )
            httpx_logger.info("HTTP Request: GET https://example.test/ 200 OK")
            headless_logging.log_callback(
                "[CEDTS] HANDSHAKE, version=[1,5], "
                "client=core, server=worker, id=98d0f0c659b14c32b54349603a65c887"
            )
            headless_logging.error_callback("Core failed to initialize.")
            headless_logging.startup_callback("Core initialized.")
    finally:
        headless_logging.close()
        httpx_logger.handlers[:] = httpx_handlers
        httpx_logger.setLevel(httpx_level)
        httpx_logger.propagate = httpx_propagate

    assert output.getvalue().splitlines() == [
        "INFO     celune.core Initializing...",
        "WARNING  celune.audio No suitable audio device.",
        "INFO     httpx HTTP Request: GET https://example.test/ 200 OK",
        (
            "DEBUG    celune.core HANDSHAKE, version=[1,5], "
            "client=core, server=worker, id=98d0f0c659b14c32b54349603a65c887"
        ),
        "ERROR    celune.core Core failed to initialize.",
        "INFO     celune.core Core initialized.",
    ]
    assert root_logger.handlers == original_handlers
    assert root_logger.level == original_level


def test_headless_logging_colors_and_aligns_severity_columns() -> None:
    """Color severity labels, strip leading tags, and align logger names."""
    output = io.StringIO()
    with mock.patch("celune.logging.supports_ansi", return_value=True):
        headless_logging = HeadlessLogging("debug", output)

    try:
        with mock.patch(
            "celune.logging._celune_logger_name",
            side_effect=(
                "celune.core",
                "celune.audio",
                "celune.core",
                "celune.core",
            ),
        ):
            headless_logging.log_callback("[AGENT] Initializing...")
            headless_logging.log_callback(
                "No suitable audio device.",
                "warning",
            )
            headless_logging.error_callback("Core failed to initialize.")
            headless_logging.log_callback("[CEDTS] worker packet received")
    finally:
        headless_logging.close()

    lines = output.getvalue().splitlines()
    assert lines == [
        "\x1b[34mINFO\x1b[0m     celune.core Initializing...",
        "\x1b[33mWARNING\x1b[0m  celune.audio No suitable audio device.",
        "\x1b[31mERROR\x1b[0m    celune.core Core failed to initialize.",
        "DEBUG    celune.core worker packet received",
    ]
    plain_lines = [
        line.replace("\x1b[34m", "")
        .replace("\x1b[33m", "")
        .replace("\x1b[31m", "")
        .replace("\x1b[0m", "")
        for line in lines
    ]
    assert len({line.index("celune.") for line in plain_lines}) == 1


def test_headless_info_level_filters_debug_from_both_sources() -> None:
    """Apply the same minimum level to Celune and third-party records."""
    httpx_logger = logging.getLogger("httpx")
    httpx_level = httpx_logger.level
    httpx_handlers = httpx_logger.handlers[:]
    httpx_propagate = httpx_logger.propagate
    httpx_logger.handlers.clear()
    httpx_logger.setLevel(logging.NOTSET)
    httpx_logger.propagate = True
    output = io.StringIO()
    headless_logging = HeadlessLogging("info", output)

    try:
        headless_logging.log_callback("hidden verbose", loglevel="verbose")
        headless_logging.log_callback("hidden debug", loglevel="debug")
        with mock.patch(
            "celune.logging._celune_logger_name",
            return_value="celune.core",
        ):
            headless_logging.log_callback("[CEDTS] hidden CEDTS debug record")
        httpx_logger.debug("hidden third-party record")
        httpx_logger.info("visible record")
    finally:
        headless_logging.close()
        httpx_logger.handlers[:] = httpx_handlers
        httpx_logger.setLevel(httpx_level)
        httpx_logger.propagate = httpx_propagate

    assert output.getvalue().splitlines() == ["INFO     httpx visible record"]


def test_headless_verbose_level_shows_verbose_but_not_debug_records() -> None:
    """Show verbose Celune callbacks without enabling standard debug logs."""
    output = io.StringIO()
    headless_logging = HeadlessLogging("verbose", output)

    try:
        with mock.patch(
            "celune.logging._celune_logger_name",
            return_value="celune.core",
        ):
            headless_logging.log_callback("visible verbose", loglevel="verbose")
            headless_logging.log_callback("visible info")
            headless_logging.log_callback("hidden debug", loglevel="debug")
    finally:
        headless_logging.close()

    assert output.getvalue().splitlines() == [
        "INFO     celune.core visible verbose",
        "INFO     celune.core visible info",
    ]
