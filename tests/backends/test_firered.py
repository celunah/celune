# SPDX-License-Identifier: Apache-2.0
"""Tests for FireRed model contracts."""

from types import SimpleNamespace

import torch

from celune.backends.tts.firered import FireRedModel


def test_firered_model_protocol_supports_runtime_validation() -> None:
    """Allow the backend's runtime structural model check."""
    model = SimpleNamespace(
        redae=SimpleNamespace(),
        tts_core=SimpleNamespace(),
        spk_extractor=SimpleNamespace(),
        device=torch.device("cpu"),
        _tokenize_text=lambda _text: torch.empty(0),
    )

    assert isinstance(model, FireRedModel)
    assert not isinstance(SimpleNamespace(), FireRedModel)
