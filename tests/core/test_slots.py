# SPDX-License-Identifier: Apache-2.0
"""Test explicit V-pipe backend slot changes."""

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from celune.core import slots as core_slots
from celune.celune import Celune
from celune.typing.modes import OperationState
from ..support import FakeBackend, patch_owner
from .fixtures import CeluneCoreTestSupport


class TestBackendSlots(CeluneCoreTestSupport):
    """Exercise user-requested loading and unloading of backend slots."""

    def test_left_backend_command_delegates_to_existing_reload(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Keep established TTS and VC replacement behavior for the left slot."""
        engine = self._make_celune(request, {})
        assert engine.backend is not None
        engine.backend_pipe.assign("left", "tts", engine.backend)

        with mock.patch.object(
            engine, "set_backend_and_wait", return_value=True
        ) as change:
            assert core_slots.set_backend_slot(engine, "left", "mini")

        change.assert_called_once_with("mini")

    def test_unloading_last_slot_is_rejected(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Keep the runtime safe when the user tries to unload its only backend."""
        engine = self._make_celune(request, {})
        assert engine.backend is not None
        engine.backend_pipe.assign("left", "tts", engine.backend)

        assert not core_slots.set_backend_slot(engine, "left", "none")

        assert engine.backend_pipe.left is not None
        assert engine.backend_pipe.right is None

    def test_right_slot_loads_only_a_singing_backend(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Load a singing backend into the right slot without touching the left."""
        engine = self._make_celune(request, {})
        assert engine.backend is not None
        left_backend = engine.backend
        engine.backend_pipe.assign("left", "tts", left_backend)
        engine.loaded = True
        singer = FakeBackend(singing=True)
        patch_owner(
            request,
            core_slots,
            "default_loader",
            return_value=SimpleNamespace(
                bundle=SimpleNamespace(singing_voice=object())
            ),
        )
        patch_owner(
            request,
            core_slots,
            "_load_tts_candidate",
            return_value=singer,
        )
        patch_owner(
            request,
            core_slots.lifecycle,
            "acquire_model_loading_lease",
            return_value=(True, None),
        )

        with (
            mock.patch.object(engine, "force_stop_speech"),
            mock.patch("celune.core.voice.try_play_signal", return_value=False),
        ):
            assert core_slots.set_backend_slot(engine, "right", "soulxsinger")

        assert engine.backend is left_backend
        assert engine.right_backend is singer
        assert engine.backend_pipe.right is not None
        assert engine.backend_pipe.right.backend is singer

        with (
            mock.patch.object(engine, "force_stop_speech"),
            mock.patch("celune.core.voice.try_play_signal", return_value=False),
        ):
            assert core_slots.set_backend_slot(engine, "right", "none")

        assert engine.right_backend is None
        assert engine.backend_pipe.right is None

    def test_loading_a_backend_slot_restores_degraded_engine(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Return to normal only after a replacement backend is committed."""
        engine = self._make_celune(request, {})
        previous_backend = engine.backend
        assert previous_backend is not None
        engine.backend_pipe.clear("left")
        engine.backend = None
        engine.model = None
        engine.loaded = False
        engine.operation_state = OperationState.DEGRADED
        engine.cur_state = "degraded"
        candidate = FakeBackend()
        candidate.model = candidate.load_model("fake/balanced")
        patch_owner(
            request,
            core_slots.lifecycle,
            "acquire_model_loading_lease",
            return_value=(True, None),
        )
        patch_owner(
            request,
            core_slots,
            "_load_tts_candidate",
            return_value=candidate,
        )

        with (
            mock.patch.object(engine, "force_stop_speech"),
            mock.patch("celune.core.voice.try_play_signal", return_value=False),
        ):
            assert core_slots.set_backend_slot(engine, "left", "mini")

        assert engine.backend is candidate
        assert engine.backend_pipe.left is not None
        assert engine.operation_state.value == "normal"
        assert engine.loaded
        assert engine.cur_state == "idle"

    def test_unloading_and_reloading_left_slot_keeps_singer_available(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Permit a left-slot unload when the right singer remains usable."""
        engine = self._make_celune(request, {})
        assert engine.backend is not None
        left_backend = engine.backend
        singer = FakeBackend(singing=True)
        engine.right_backend = singer
        engine._right_backend_spec = FakeBackend
        engine.backend_pipe.assign("left", "tts", left_backend)
        engine.backend_pipe.assign("right", "singing", singer)
        engine.loaded = True
        candidate = FakeBackend()
        candidate.model = candidate.load_model("fake/balanced")
        patch_owner(
            request,
            core_slots.lifecycle,
            "acquire_model_loading_lease",
            return_value=(True, None),
        )
        patch_owner(
            request,
            core_slots,
            "_load_tts_candidate",
            return_value=candidate,
        )

        with (
            mock.patch.object(engine, "load_available_voices", return_value=True),
            mock.patch.object(engine, "force_stop_speech"),
            mock.patch("celune.core.voice.try_play_signal", return_value=False),
        ):
            assert core_slots.set_backend_slot(engine, "left", "none")
            assert engine.backend is None
            assert engine.backend_pipe.left is None
            assert engine.backend_pipe.singing_available

            assert core_slots.set_backend_slot(engine, "left", "mini")

        assert engine.backend is candidate
        assert engine.backend_pipe.left is not None
        assert engine.backend_pipe.left.backend is candidate
        assert engine.right_backend is singer


def test_public_backend_slot_async_delegates_to_daemon_worker() -> None:
    """Keep asynchronous slot changes off the caller's event loop."""
    engine = mock.Mock(spec=Celune)

    async def run() -> bool:
        return await core_slots.set_backend_slot_async(engine, "right", "none")

    with mock.patch.object(
        core_slots,
        "run_in_daemon_thread",
        new=mock.AsyncMock(return_value=True),
    ) as run_in_thread:
        assert asyncio.run(run())

    run_in_thread.assert_awaited_once_with(
        core_slots.set_backend_slot,
        engine,
        "right",
        "none",
    )
