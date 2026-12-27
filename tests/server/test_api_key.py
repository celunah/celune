# SPDX-License-Identifier: Apache-2.0
"""Tests for Celune API-key generation and persistence."""

import asyncio
import json
import os
import re
import stat
from pathlib import Path
from collections import deque

from starlette.requests import Request

from celune.config import config_api_settings
from celune.server import auth as server_auth
from celune.server.session import server_session
from celune.server.auth import (
    generate_api_key,
    resolve_api_host,
    get_or_create_api_key,
    configure_api_security,
)


def test_generate_api_key_uses_the_celune_base36_format() -> None:
    """Verify generated keys use the fixed prefix and uppercase base-36 body."""
    key = generate_api_key()

    assert re.fullmatch(r"C-[0-9A-Z]{25}", key) is not None


def test_get_or_create_api_key_persists_a_private_generated_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify a generated key is stable across calls and stored privately."""
    monkeypatch.delenv("CELUNE_API_TOKEN", raising=False)
    key_file = tmp_path / "api.key"

    key = get_or_create_api_key(path=key_file)

    assert get_or_create_api_key(path=key_file) == key
    assert key_file.read_text(encoding="utf-8").strip() == key
    if os.name != "nt":
        assert stat.S_IMODE(key_file.stat().st_mode) == 0o600


def test_get_or_create_api_key_prefers_configured_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify explicit configuration takes precedence and avoids key-file writes."""
    monkeypatch.setenv("CELUNE_API_TOKEN", "environment-key")
    key_file = tmp_path / "api.key"

    assert get_or_create_api_key("configured-key", path=key_file) == "configured-key"
    assert not key_file.exists()


def test_get_or_create_api_key_uses_environment_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify CELUNE_API_TOKEN takes precedence over generated-key storage."""
    monkeypatch.setenv("CELUNE_API_TOKEN", "environment-key")
    key_file = tmp_path / "api.key"

    assert get_or_create_api_key(path=key_file) == "environment-key"
    assert not key_file.exists()


def test_mcp_speech_and_non_speech_use_separate_rate_limit_buckets() -> None:
    """Keep speech calls restrictive while allowing more non-speech MCP calls."""
    previous_limit = server_session.rate_limit_per_minute
    previous_hits = {
        key: deque(hits) for key, hits in server_session.rate_limit_hits.items()
    }
    previous_cleanup = server_session.rate_limit_last_cleanup

    def mcp_tool_request(name: str) -> Request:
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": {}},
            }
        ).encode()

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "headers": [],
                "client": ("127.0.0.1", 2060),
                "scheme": "http",
                "server": ("127.0.0.1", 2060),
                "query_string": b"",
            },
            receive,
        )

    server_session.rate_limit_per_minute = 1
    server_session.rate_limit_hits.clear()
    server_session.rate_limit_last_cleanup = 0.0
    try:
        assert not asyncio.run(server_auth.mcp_rate_limited(mcp_tool_request("speak")))
        assert asyncio.run(
            server_auth.mcp_rate_limited(mcp_tool_request("run_persona"))
        )
        assert all(
            not asyncio.run(server_auth.mcp_rate_limited(mcp_tool_request("status")))
            for _ in range(10)
        )
        assert asyncio.run(server_auth.mcp_rate_limited(mcp_tool_request("status")))
    finally:
        server_session.rate_limit_per_minute = previous_limit
        server_session.rate_limit_hits.clear()
        server_session.rate_limit_hits.update(previous_hits)
        server_session.rate_limit_last_cleanup = previous_cleanup


def test_rate_limit_state_has_a_fixed_client_bound(monkeypatch) -> None:
    """Keep distinct client addresses from growing limiter state indefinitely."""
    previous_limit = server_session.rate_limit_per_minute
    previous_hits = {
        key: deque(hits) for key, hits in server_session.rate_limit_hits.items()
    }
    previous_cleanup = server_session.rate_limit_last_cleanup
    monkeypatch.setattr(server_auth, "MAX_RATE_LIMIT_CLIENTS", 2)
    server_session.rate_limit_per_minute = 10
    server_session.rate_limit_hits.clear()
    server_session.rate_limit_last_cleanup = 0.0
    try:
        assert not server_auth._rate_limited_client("client-a")
        assert not server_auth._rate_limited_client("client-b")
        assert not server_auth._rate_limited_client("client-c")
        assert len(server_session.rate_limit_hits) == 3
        assert "__rate_limit_overflow__" in server_session.rate_limit_hits
        assert not server_auth._rate_limited_client("client-d")
        assert len(server_session.rate_limit_hits) == 3
    finally:
        server_session.rate_limit_per_minute = previous_limit
        server_session.rate_limit_hits.clear()
        server_session.rate_limit_hits.update(previous_hits)
        server_session.rate_limit_last_cleanup = previous_cleanup


def test_config_api_settings_empty_token_disables_authentication(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify an explicit empty token disables auth and overrides the environment."""
    monkeypatch.setenv("CELUNE_API_TOKEN", "environment-key")
    key_file = tmp_path / "api.key"

    settings = config_api_settings(
        {"api": {"token": ""}},
        lambda _message, _severity: None,
        path_factory=lambda _create_parent: key_file,
    )

    assert settings[3] == ""
    assert not key_file.exists()


def test_explicit_empty_token_disables_environment_authentication(monkeypatch) -> None:
    """Verify runtime auth and host resolution preserve an explicit empty token."""
    monkeypatch.setenv("CELUNE_API_TOKEN", "environment-key")
    monkeypatch.setattr(server_session, "auth_token", "previous-key")

    configure_api_security(token="")

    assert server_session.auth_token is None
    assert resolve_api_host(token="") == "127.0.0.1"
