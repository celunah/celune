# SPDX-License-Identifier: Apache-2.0
"""Tests for optional voice-activity detector startup."""

import warnings
from types import SimpleNamespace

from celune import vc


class FakeSileroModel:
    """Minimal model object accepted by the live detector wrapper."""

    def reset_states(self) -> None:
        """Keep initialization deterministic without model inference."""


def test_live_vad_hides_only_known_torch_jit_warnings(monkeypatch) -> None:
    """Suppress Silero's known JIT deprecation without hiding other warnings."""
    model = FakeSileroModel()
    known_warnings = (
        (
            DeprecationWarning,
            "`torch.jit.load` is deprecated. Please switch to `torch.export`.",
        ),
        (
            DeprecationWarning,
            (
                "`torch.jit.load` is not supported in Python 3.14+ and may break. "
                "Please switch to `torch.export`."
            ),
        ),
        (
            FutureWarning,
            "`torch.jit.load` is deprecated. Please switch to `torch.export`.",
        ),
    )

    def load_model() -> FakeSileroModel:
        for category, message in known_warnings:
            warnings.warn(message, category, stacklevel=2)
        warnings.warn("unrelated warning", UserWarning, stacklevel=2)
        return model

    monkeypatch.setattr(
        vc,
        "importlib",
        SimpleNamespace(
            import_module=lambda _name: SimpleNamespace(load_silero_vad=load_model)
        ),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        detector = vc.create_live_voice_activity_detector()

    assert isinstance(detector, vc.LiveVoiceActivityDetector)
    assert detector.model is model
    assert [str(warning.message) for warning in caught] == ["unrelated warning"]
