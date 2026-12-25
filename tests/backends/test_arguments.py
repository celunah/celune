# SPDX-License-Identifier: Apache-2.0
"""Tests for validated JSON backend generation arguments."""

import pytest

# noinspection PyProtectedMember
from celune.backends.tts.base import (
    _pop_backend_boolean,
    _pop_backend_float,
    _pop_backend_integer,
    _pop_backend_string,
)
from celune.typing.backends import BackendArgumentValue


def test_backend_argument_helpers_narrow_supported_values() -> None:
    """Convert valid scalar arguments and remove each consumed value."""
    arguments: dict[str, BackendArgumentValue] = {
        "voice": "Celeste",
        "chunk_size": "3",
        "temperature": "0.75",
        "enabled": True,
    }

    assert _pop_backend_string(arguments, "voice") == "Celeste"
    assert _pop_backend_integer(arguments, "chunk_size", 1) == 3
    assert _pop_backend_float(arguments, "temperature", 0.5) == 0.75
    assert _pop_backend_boolean(arguments, "enabled", False)
    assert not arguments


def test_backend_argument_helpers_reject_wrong_scalar_types() -> None:
    """Reject booleans as numbers and reject non-string or non-boolean values."""
    arguments: dict[str, BackendArgumentValue] = {
        "voice": {"name": "Celeste"},
        "chunk_size": True,
        "temperature": False,
        "enabled": 1,
    }

    with pytest.raises(TypeError, match="Error: voice must be a string"):
        _pop_backend_string(arguments, "voice")
    with pytest.raises(TypeError, match="Error: chunk_size must be an integer"):
        _pop_backend_integer(arguments, "chunk_size", 1)
    with pytest.raises(TypeError, match="Error: temperature must be a number"):
        _pop_backend_float(arguments, "temperature", 0.5)
    with pytest.raises(TypeError, match="Error: enabled must be a boolean"):
        _pop_backend_boolean(arguments, "enabled", False)
