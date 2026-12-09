# SPDX-License-Identifier: Apache-2.0
"""Tests for Celune core behavior without real models or GPU work."""

import asyncio
import weakref
import threading
import contextlib
from types import SimpleNamespace, MappingProxyType
from typing import Optional, cast
from pathlib import Path
from unittest import mock
from functools import partial

import pytest
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from celune.core import sleep as core_sleep
from celune.core import voice as core_voice
from celune.core import reload as core_reload
from celune.core import loading as core_loading
from celune.core import lifecycle as core_lifecycle
from celune.utils import discard
from celune.celune import Celune
from celune.exceptions import WarmupError, BackendError
from celune.typing.common import JSONSerializable

from ..support import FakeGlow, FakeBackend, FakeVCBackend, patch_owner
from .fixtures import CeluneCoreTestSupport


def _fake_voice_loader(path: Path, character: str) -> SimpleNamespace:
    """Build the minimal voice-loader shape consumed by reload tests."""
    return SimpleNamespace(
        bundle=SimpleNamespace(
            path=path,
            voice_order=("balanced", "bold"),
            metadata={"name": character, "default_voice": "balanced"},
        )
    )


class LegacyWorkerBackend(FakeBackend):
    """Fake a singing backend connected through a legacy CEDTS worker."""

    @property
    def cedts_version(self) -> tuple[int, int]:
        """Return the negotiated legacy worker protocol version."""
        return (1, 5)

    def close(self) -> None:
        """Provide a worker cleanup hook for rejected candidates."""


class TestCeluneReload(CeluneCoreTestSupport):
    """Exercise backend reload behavior of the Celune core."""

    def test_dispose_backend_closes_dead_worker_without_unloading(self) -> None:
        """Avoid sending an unload request to a CEDTS worker that already exited."""
        backend = FakeBackend()

        with (
            mock.patch.object(backend, "worker_running", False, create=True),
            mock.patch.object(backend, "unload_model") as unload_model,
            mock.patch.object(backend, "close", create=True) as close_backend,
        ):
            core_reload.dispose_backend(backend)

        unload_model.assert_not_called()
        close_backend.assert_called_once()

    def test_failed_cedts_worker_clears_and_reloads_the_active_backend(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Rebuild the selected backend after its isolated worker exits."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        previous_backend = celune.backend
        celune.loaded = True
        celune.cur_state = "error"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        previous_backend.model = celune.model
        celune.model_name = "fake/balanced"
        patch_owner(request, core_loading, "warmup", return_value=True)

        with (
            mock.patch.object(previous_backend, "worker_running", False, create=True),
            mock.patch(
                "celune.core.voice.threading.Thread",
                side_effect=self._immediate_thread,
            ),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            assert core_voice.recover_failed_backend(celune)

        assert celune.backend is not previous_backend
        assert celune.backend.name == "fake"
        assert celune.loaded
        assert celune.model is not None
        assert celune.backend.model is celune.model
        assert celune.model_name == "fake/balanced"
        assert celune.cur_state == "idle"

    def test_right_recreation_rejects_legacy_worker_before_disposing_current(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Keep the active singer when its replacement has legacy transport."""
        celune = self._make_celune(request, {})
        current_backend = FakeBackend(singing=True)
        celune.right_backend = current_backend
        celune._right_backend_spec = FakeBackend
        celune.backend_pipe.assign("right", "singing", current_backend)

        candidate_backend = LegacyWorkerBackend(singing=True)
        with (
            mock.patch.object(candidate_backend, "close") as close_backend,
            mock.patch(
                "celune.core.reload.resolve_tts_backend",
                return_value=candidate_backend,
            ),
            pytest.raises(ValueError, match="requires a CEDTS 2.0 worker"),
        ):
            core_reload.recreate_right_backend(celune)

        close_backend.assert_called_once_with()
        assert celune.right_backend is current_backend
        right_slot = celune.backend_pipe.right
        assert right_slot is not None
        assert right_slot.backend is current_backend

    def test_failed_backend_recovery_stays_recoverable_when_reload_cannot_start(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Leave Celune recoverable and nonfatal when recovery cannot start."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "error"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        original_operation_state = celune.operation_state
        error_callback = mock.Mock()
        celune._callbacks.error_callback = error_callback

        with (
            mock.patch.object(
                celune.backend,
                "worker_running",
                False,
                create=True,
            ),
            mock.patch("celune.core.voice._start_backend_reload", return_value=False),
            mock.patch.object(celune, "fatal") as fatal,
        ):
            assert not core_voice.recover_failed_backend(celune)

        assert celune.model is None
        assert celune.backend.model is None
        assert celune.model_name == ""
        assert not celune.loaded
        assert celune.cur_state == "error"
        assert celune.operation_state is original_operation_state
        fatal.assert_not_called()
        error_callback.assert_called_once()
        assert "switch to another backend manually" in error_callback.call_args.args[0]

    def test_backend_recovery_reload_failure_prompts_manual_switch(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Ask for a manual switch when reloading the failed worker raises."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        candidate_backend = FakeBackend()
        candidate_backend.load_model = mock.Mock(
            side_effect=RuntimeError("worker could not reload")
        )
        failure_message = "Celune could not recover. Switch backends manually."
        error_callback = mock.Mock()
        celune.error_callback = error_callback
        fatal = mock.Mock()
        celune.fatal = fatal
        patch_owner(
            request,
            core_reload,
            "resolve_tts_backend",
            return_value=candidate_backend,
        )

        assert not core_reload._hot_reload_backend_impl(
            celune,
            FakeBackend,
            failure_message=failure_message,
        )

        error_callback.assert_called_once_with(failure_message)
        fatal.assert_not_called()
        assert celune.operation_state.value == "normal"
        assert not celune.loaded

    def test_quantized_backend_reload_failure_does_not_enter_fatal_state(self) -> None:
        """Leave fatal handling to the active runtime, not a reload candidate."""
        fatal = mock.Mock()
        backend = FakeBackend(fatal=fatal, quantize=True)
        backend.quantization_requested = True
        backend.load_model = mock.Mock(side_effect=RuntimeError("model load failed"))

        with pytest.raises(RuntimeError, match="model load failed"):
            core_reload._load_backend_voice_runtime(backend, "balanced")

        fatal.assert_not_called()

    def test_tts_runtime_selection_uses_backend_capabilities(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Keep configured inference mode when a backend is reloaded."""

        class AudioCppFakeBackend(FakeBackend):
            """Backend fixture that has an audio.cpp implementation."""

            name = "audio-cpp-fake"
            supports_audio_cpp = True

        celune = self._make_celune(request, {"inference_mode": "gguf"})
        assert celune.backend is not None
        log_callback = mock.Mock()
        celune.log_callback = log_callback
        reload_kwargs = core_reload._backend_reload_kwargs(celune, FakeBackend)
        assert reload_kwargs["inference_mode"] == "gguf"
        unsupported = FakeBackend(log=mock.Mock())
        with mock.patch(
            "celune.core.reload.resolve_backend",
            return_value=unsupported,
        ):
            core_reload.resolve_tts_backend(
                celune,
                FakeBackend,
                log=celune.log_callback,
                **reload_kwargs,
            )
        assert unsupported.requested_inference_mode == "gguf"
        assert unsupported.effective_inference_mode == "native"
        fallback_logs = [
            call
            for call in log_callback.call_args_list
            if "audio.cpp adapter" in call.args[0]
        ]
        assert len(fallback_logs) == 1
        assert fallback_logs[0].args[1] == "info"

        supported = AudioCppFakeBackend(log=mock.Mock())
        with mock.patch(
            "celune.core.reload.resolve_backend",
            return_value=supported,
        ):
            core_reload.resolve_tts_backend(
                celune,
                AudioCppFakeBackend,
                log=celune.log_callback,
                **core_reload._backend_reload_kwargs(celune, AudioCppFakeBackend),
            )
        assert supported.requested_inference_mode == "gguf"
        assert supported.effective_inference_mode == "audio_cpp"

    def test_hot_backend_reload_unloads_previous_runtime_before_loading_new_one(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify backend swaps release the old runtime before loading the next one."""

        events: list[str] = []

        class AltFakeBackend(FakeBackend):
            """Alternative backend fixture used by unload-order tests."""

            name = "altfake"
            voice_models = MappingProxyType({"storm": "alt/storm"})
            default_voice = "storm"

            def load_model(self, model_id: str, **kwargs: JSONSerializable):
                events.append(f"load:{model_id}")
                return super().load_model(model_id, **kwargs)

        toast_callback = mock.Mock()
        celune = self._make_celune(request, {}, toast_callback=toast_callback)
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")
        patch_owner(request, core_loading, "warmup", return_value=True)
        original_unload = celune.backend.unload_model

        def record_unload() -> None:
            events.append("unload:fake")
            original_unload()

        celune.backend.unload_model = mock.Mock(side_effect=record_unload)

        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert core_reload.reload_backend(celune, AltFakeBackend, "storm")

        assert events[:2] == ["unload:fake", "load:alt/storm"]
        toast_callback.assert_called_once_with(
            "Switched backend to altfake.",
            severity="info",
            duration=None,
        )

    def test_set_backend_marks_reload_pending_before_playing_working_signal(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify backend switching marks reload pending before the transition signal."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.cur_state = "idle"
        celune.loaded = True
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()
        signal_states: list[tuple[str, str, bool, bool]] = []

        def record_signal(_engine: Celune, signal_type: str) -> bool:
            signal_states.append(
                (signal_type, celune.cur_state, celune.loaded, celune._reload_pending)
            )
            return True

        patch_owner(request, core_voice, "try_play_signal", side_effect=record_signal)

        with mock.patch("celune.core.voice.threading.Thread") as thread_cls:
            assert celune.set_backend("mini")

        assert signal_states == [("working", "idle", True, True)]
        celune.change_input_state_callback.assert_called_once_with(locked=True)
        celune.change_voice_lock_state_callback.assert_called_once_with(locked=True)
        assert celune.cur_state == "idle"
        assert celune.loaded
        assert celune._reload_pending
        assert not celune._model_ready.is_set()
        thread_cls.return_value.start.assert_called_once_with()

    def test_set_voice_async_prepares_voice_with_the_core_helper(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Run async voice preparation through its module-level core helper."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")

        def set_active_voice(name: str) -> None:
            """Make the fake reload publish its selected voice."""
            celune.current_voice = name
            celune.loaded = True

        with (
            mock.patch.object(
                core_voice,
                "_prepare_voice_change",
                return_value=True,
            ) as prepare_voice,
            mock.patch.object(celune, "change_voice", side_effect=set_active_voice),
        ):
            assert asyncio.run(celune.set_voice_async("bold"))

        prepare_voice.assert_called_once_with(celune, "bold")
        assert celune.current_voice == "bold"

    def test_set_voice_locks_voice_controls_during_reload(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Lock voice selection for every caller while one voice is reloading."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.cur_state = "idle"
        celune.loaded = True
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()

        with (
            mock.patch.object(core_voice, "speech_playback_active", return_value=False),
            mock.patch.object(core_reload, "wait_until_idle", return_value=True),
            mock.patch("celune.core.voice.threading.Thread") as thread_cls,
        ):
            assert celune.set_voice("bold")

        celune.change_input_state_callback.assert_called_once_with(locked=True)
        celune.change_voice_lock_state_callback.assert_called_once_with(locked=True)
        thread_cls.return_value.start.assert_called_once_with()

    def test_set_backend_rejects_non_singing_character_before_reload(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Warn in yellow and leave the active backend untouched without a singer."""
        toast_callback = mock.Mock()
        celune = self._make_celune(request, {}, toast_callback=toast_callback)
        assert celune.backend is not None
        celune.cur_state = "idle"
        celune.loaded = True
        celune.current_character = "Nol"
        celune.log_callback = mock.Mock()
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()
        celune.force_stop_speech = mock.Mock()
        loader = SimpleNamespace(bundle=SimpleNamespace(singing_voice=None))

        with (
            mock.patch.object(core_voice, "default_loader", return_value=loader),
            mock.patch("celune.core.voice.threading.Thread") as thread_cls,
            mock.patch.object(core_voice, "try_play_signal") as play_signal,
        ):
            assert not celune.set_backend("soulxsinger")

        assert celune.log_callback.call_args_list == [
            mock.call("Cannot sing with this character.", "warning"),
            mock.call("Nol is not a singer.", "warning"),
            mock.call(
                "Please switch to a singing-capable pack, then try again.",
                "warning",
            ),
        ]
        toast_callback.assert_called_once_with(
            "Please switch to a singing-capable pack, then try again.",
            severity="warning",
            duration=None,
        )
        thread_cls.assert_not_called()
        celune.change_input_state_callback.assert_not_called()
        celune.change_voice_lock_state_callback.assert_not_called()
        celune.force_stop_speech.assert_not_called()
        play_signal.assert_not_called()
        assert not celune._reload_pending
        assert celune.loaded
        assert celune.cur_state == "idle"
        assert celune._model_ready.is_set()

    def test_with_backend_rejects_non_singing_character_before_reload(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Apply the singing-pack preflight to temporary backend overrides."""
        celune = self._make_celune(request, {"cache": {"enabled": False}})
        assert celune.backend is not None
        celune.cur_state = "idle"
        celune.loaded = True
        celune.current_character = "Nol"
        celune.locked = False
        celune._model_ready.set()
        celune._playback_done.set()
        celune.log_callback = mock.Mock()
        loader = SimpleNamespace(bundle=SimpleNamespace(singing_voice=None))

        with (
            mock.patch.object(core_voice, "default_loader", return_value=loader),
            pytest.raises(BackendError),
            celune.with_backend("soulxsinger"),
        ):
            pytest.fail("the non-singing character must reject the override")

        assert celune.backend.name == "fake"
        assert celune.log_callback.call_args_list == [
            mock.call("Cannot sing with this character.", "warning"),
            mock.call("Nol is not a singer.", "warning"),
            mock.call(
                "Please switch to a singing-capable pack, then try again.",
                "warning",
            ),
        ]

    def test_load_voice_bundle_rejects_non_singer_under_singing_backend(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Keep direct voice-bundle selection from invalidating SoulX-Singer."""
        celune = self._make_celune(request, {"cache": {"enabled": False}})
        assert celune.backend is not None
        celune.backend.singing = True
        celune.log_callback = mock.Mock()
        candidate = SimpleNamespace(
            singing_voice=None,
            path=Path("Nol.cevoice"),
        )

        with (
            mock.patch.object(
                core_voice, "resolve_bundle_path", return_value=Path("Nol.cevoice")
            ),
            mock.patch.object(core_voice.CEVoice, "open", return_value=candidate),
            mock.patch.object(core_voice, "bundle_character_name", return_value="Nol"),
            mock.patch.object(core_voice, "select_voice_bundle") as select_bundle,
        ):
            assert not celune.load_voice_bundle("Nol")

        select_bundle.assert_not_called()
        assert celune.log_callback.call_args_list == [
            mock.call("Cannot sing with this character.", "warning"),
            mock.call("Nol is not a singer.", "warning"),
            mock.call(
                "Please switch to a singing-capable pack, then try again.",
                "warning",
            ),
        ]

    def test_startup_rejects_singing_backend_without_compatible_pack(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Reject an incompatible configured pack before backend model loading."""
        celune = self._make_celune(request, {"cache": {"enabled": False}})
        assert celune.backend is not None
        celune.backend.singing = True
        celune.current_character = "Nol"
        celune.log_callback = mock.Mock()
        loader = SimpleNamespace(bundle=SimpleNamespace(singing_voice=None))

        with (
            mock.patch.object(core_voice, "default_loader", return_value=loader),
            mock.patch.object(core_loading, "log_runtime_banner"),
            mock.patch.object(
                core_loading, "saved_output_speech_seconds", return_value=0.0
            ),
            mock.patch("celune.core.callbacks._flush_startup_logs"),
            mock.patch.object(celune, "load_available_voices") as load_voices,
        ):
            assert not core_loading.load(celune)

        load_voices.assert_not_called()
        assert celune.log_callback.call_args_list[:3] == [
            mock.call("Cannot sing with this character.", "warning"),
            mock.call("Nol is not a singer.", "warning"),
            mock.call(
                "Please switch to a singing-capable pack, then try again.",
                "warning",
            ),
        ]

    def test_set_backend_and_wait_failure_keeps_previous_runtime_loaded(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify failed backend switches preserve the previously loaded backend runtime."""

        class FailingBackend(FakeBackend):
            """Backend fixture whose model load always fails."""

            name = "failing"

            def load_model(self, model_id: str, **kwargs: JSONSerializable):
                raise RuntimeError("boom")

        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")

        with (
            mock.patch(
                "celune.core.voice.threading.Thread", side_effect=self._immediate_thread
            ),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            assert not celune.set_backend_and_wait(FailingBackend)

        assert celune.tts_backend == "fake"
        assert celune.current_voice == "balanced"
        assert celune.model_name == "fake/balanced"
        assert celune.loaded
        assert celune.model is not None
        assert celune.backend.model is celune.model

    def test_set_backend_and_wait_recovers_when_reload_setup_crashes(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify backend reload setup failures still release the waiting caller."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")

        with (
            mock.patch(
                "celune.core.voice.threading.Thread", side_effect=self._immediate_thread
            ),
            mock.patch.object(
                core_reload,
                "_backend_reload_kwargs",
                side_effect=RuntimeError("setup blew up"),
            ),
        ):
            assert not celune.set_backend_and_wait("mini", timeout=0.1)

        assert celune.cur_state == "idle"
        assert celune.loaded
        assert not celune._reload_pending
        assert celune._model_ready.is_set()
        assert celune.tts_backend == "fake"
        assert celune.current_voice == "balanced"

    def test_set_backend_rejects_reentrant_reload_requests(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify a second backend switch is refused while reloading is already active."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.cur_state = "reloading"
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()
        celune.log_callback = mock.Mock()

        with mock.patch("celune.core.voice.threading.Thread") as thread_cls:
            assert not celune.set_backend("mini")

        thread_cls.assert_not_called()
        celune.change_input_state_callback.assert_not_called()
        celune.change_voice_lock_state_callback.assert_not_called()
        celune.log_callback.assert_called_once_with(
            "A backend or character reload is already in progress.",
            "warning",
        )

    def test_set_backend_and_wait_uses_unbounded_wait_by_default(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify direct backend switches wait indefinitely unless a timeout is supplied."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune._model_ready.wait = mock.Mock(return_value=True)
        set_backend = patch_owner(request, core_voice, "set_backend", return_value=True)
        active_backend_name = patch_owner(
            request, core_lifecycle, "active_runtime_backend_name", return_value="mini"
        )

        assert celune.set_backend_and_wait("mini")

        set_backend.assert_called_once_with(celune, "mini")
        celune._model_ready.wait.assert_called_once_with(timeout=None)
        active_backend_name.assert_called_once_with(celune)

    def test_set_backend_and_wait_can_switch_between_tts_and_vc_backends(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify backend hot reloads can move across the TTS and VC backend families."""

        class CountingBackend(FakeBackend):
            """Fake TTS backend that records unload requests."""

            name = "mini"

            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.unload_calls = 0

            def unload_model(self, release_cuda_cache: bool = True) -> None:
                self.unload_calls += 1
                super().unload_model(release_cuda_cache=release_cuda_cache)

        class CountingVCBackend(FakeVCBackend):
            """Fake VC backend that records preload and unload requests."""

            name = "counting-vc"

            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.preload_calls = 0
                self.unload_calls = 0

            def preload_models(self) -> None:
                self.preload_calls += 1

            def unload_model(self, release_cuda_cache: bool = True) -> None:
                self.unload_calls += 1

        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
            mock.patch(
                "celune.core.voice.threading.Thread", side_effect=self._immediate_thread
            ),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            celune = Celune(config={}, tts_backend=CountingBackend)
            request.addfinalizer(partial(self._close_celune, celune))
            assert celune.backend is not None

            initial_backend = cast(CountingBackend, celune.backend)
            celune.loaded = True
            celune.model = {"model_id": "counting/balanced", "kwargs": {}}
            celune.backend.model = celune.model
            celune.model_name = "counting/balanced"
            celune.current_voice = "balanced"
            celune.voices = ("balanced", "bold")

            assert celune.set_backend_and_wait(CountingVCBackend)

            switched_vc_backend = cast(CountingVCBackend, celune.vc_backend)
            assert initial_backend.unload_calls == 1
            assert switched_vc_backend.preload_calls == 1  # pylint: disable=E1101
            assert celune.input_mode == "voice_conversion"
            assert core_lifecycle.active_runtime_backend_name(celune) == "counting-vc"
            assert celune.backend_pipe.left is not None
            assert celune.backend_pipe.left.kind == "vc"
            assert celune.backend_pipe.left.backend is switched_vc_backend
            assert celune.model is None
            assert celune.model_name == ""

            assert celune.set_backend_and_wait(FakeBackend)

            assert switched_vc_backend.unload_calls == 1  # pylint: disable=E1101
            assert celune.input_mode == "text_to_speech"
            assert celune.vc_backend is None
            assert celune.backend_pipe.left is not None
            assert celune.backend_pipe.left.kind == "tts"
            assert celune.backend_pipe.left.backend is celune.backend
            assert core_lifecycle.active_runtime_backend_name(celune) == "fake"
            assert celune.tts_backend == "fake"
            assert celune.model is not None

    def test_set_backend_and_wait_restores_vc_runtime_after_failed_tts_switch(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify failed VC-to-TTS switches rebuild the previous VC runtime."""

        class CountingVCBackend(FakeVCBackend):
            """Fake VC backend that records lifecycle operations."""

            name = "counting-vc"

            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.preload_calls = 0
                self.unload_calls = 0

            def preload_models(self) -> None:
                self.preload_calls += 1

            def unload_model(self, release_cuda_cache: bool = True) -> None:
                self.unload_calls += 1

        class FailingBackend(FakeBackend):
            """Backend fixture whose model load always fails."""

            name = "failing"

            def load_model(self, model_id: str, **kwargs: JSONSerializable):
                raise RuntimeError("boom")

        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
            mock.patch(
                "celune.core.voice.threading.Thread", side_effect=self._immediate_thread
            ),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            celune = Celune(config={}, tts_backend=FakeBackend)
            request.addfinalizer(partial(self._close_celune, celune))

            assert celune.set_backend_and_wait(CountingVCBackend)
            previous_vc_backend = cast(CountingVCBackend, celune.vc_backend)

            assert not celune.set_backend_and_wait(FailingBackend)

            assert previous_vc_backend.unload_calls == 1  # pylint: disable=E1101
            assert celune.input_mode == "voice_conversion"
            assert celune.vc_backend is not None
            assert isinstance(celune.vc_backend, CountingVCBackend)
            assert celune.vc_backend is not previous_vc_backend
            assert core_lifecycle.active_runtime_backend_name(celune) == "counting-vc"
            assert celune.voice_conversion_backend == "counting-vc"

    def test_set_backend_rejects_unknown_backend_before_reload_side_effects(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify unknown backend names do not trigger reload state or working signals."""
        toast_callback = mock.Mock()
        celune = self._make_celune(request, {}, toast_callback=toast_callback)
        assert celune.backend is not None
        celune.cur_state = "idle"
        celune.loaded = True
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()
        celune.log_callback = mock.Mock()
        try_play_signal = patch_owner(request, core_voice, "try_play_signal")

        with mock.patch("celune.core.voice.threading.Thread") as thread_cls:
            assert not celune.set_backend("qwen")

        thread_cls.assert_not_called()
        celune.change_input_state_callback.assert_not_called()
        celune.change_voice_lock_state_callback.assert_not_called()
        try_play_signal.assert_not_called()
        celune.log_callback.assert_called_once_with(
            "unknown backend: qwen (available: mini, qwen3, fireredtts3, dotstts, voxcpm2, ming3, zonos3, "
            "soulxsinger, seed-vc)",
            "warning",
        )
        toast_callback.assert_called_once_with(
            "unknown backend: qwen (available: mini, qwen3, fireredtts3, dotstts, voxcpm2, ming3, zonos3, "
            "soulxsinger, seed-vc)",
            severity="warning",
            duration=None,
        )
        assert celune.cur_state == "idle"
        assert celune.loaded
        assert not celune._reload_pending

    def test_set_backend_unknown_name_keeps_previous_runtime_live(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify invalid backend names leave the previously loaded backend fully usable."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"

        assert not celune.set_backend_and_wait("qwen")

        assert celune.backend.name == "fake"
        assert celune.tts_backend == "fake"
        assert celune.model_name == "fake/balanced"
        assert celune.current_voice == "balanced"
        assert celune.loaded
        assert celune.backend.model is celune.model
        assert not celune._reload_pending

    def test_set_cevoice_rejects_reentrant_reload_requests(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify a second character switch is refused while reloading is already active."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.cur_state = "reloading"
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()
        celune.log_callback = mock.Mock()

        with mock.patch("celune.core.voice.threading.Thread") as thread_cls:
            assert not celune.set_cevoice("nova")

        thread_cls.assert_not_called()
        celune.change_input_state_callback.assert_not_called()
        celune.change_voice_lock_state_callback.assert_not_called()
        celune.log_callback.assert_called_once_with(
            "A backend or character reload is already in progress.",
            "warning",
        )

    def test_set_cevoice_and_wait_uses_unbounded_wait_by_default(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify direct character switches wait indefinitely unless a timeout is supplied."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        target_bundle = Path("celune.cevoice")
        celune.loaded = True
        celune._model_ready.wait = mock.Mock(return_value=True)

        with (
            mock.patch.object(
                core_voice, "set_cevoice", return_value=True
            ) as set_cevoice,
            mock.patch(
                "celune.core.voice.active_bundle_path", return_value=target_bundle
            ),
            mock.patch(
                "celune.core.voice.resolve_bundle_path", return_value=target_bundle
            ),
        ):
            assert celune.set_cevoice_and_wait(target_bundle)

        set_cevoice.assert_called_once_with(celune, target_bundle)
        celune._model_ready.wait.assert_called_once_with(timeout=None)

    def test_set_cevoice_rejects_missing_bundle_before_reload_side_effects(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify missing CEVOICE bundles do not start a reload or lock the UI."""
        toast_callback = mock.Mock()
        celune = self._make_celune(request, {}, toast_callback=toast_callback)
        assert celune.backend is not None
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()
        celune.log_callback = mock.Mock()

        with mock.patch("celune.core.voice.threading.Thread") as thread_cls:
            assert not celune.set_cevoice("invalid_character")

        thread_cls.assert_not_called()
        celune.change_input_state_callback.assert_not_called()
        celune.change_voice_lock_state_callback.assert_not_called()
        celune.log_callback.assert_called_once_with(
            "Voice pack not found: invalid_character",
            "warning",
        )
        toast_callback.assert_called_once_with(
            "Voice pack not found: invalid_character",
            severity="warning",
            duration=None,
        )
        assert not celune._reload_pending

    def test_hot_backend_reload_warmup_does_not_publish_candidate_backend_early(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify candidate backend warmup runs before the live backend pointer is swapped."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")
        observed_backend_names: list[str] = []

        class FailingWarmupBackend(FakeBackend):
            """Backend fixture whose warmup generation fails after observing live state."""

            name = "failingwarmup"
            voice_models = MappingProxyType({"storm": "alt/storm"})
            default_voice = "storm"

            def generate_stream(self, model, **kwargs: JSONSerializable):
                active_backend = celune.backend
                assert active_backend is not None
                observed_backend_names.append(active_backend.name)
                discard(model)
                discard(kwargs)
                raise RuntimeError("warmup blew up")

        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert not core_reload.reload_backend(celune, FailingWarmupBackend, "storm")

        assert observed_backend_names == ["fake"]
        assert celune.backend is not None
        assert celune.backend.name == "fake"
        assert celune.loaded

    def test_with_backend_temporarily_switches_and_restores_backend(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify the backend context manager restores the original backend after use."""

        class AltFakeBackend(FakeBackend):
            """Alternative backend fixture used by context-manager tests."""

            name = "altfake"
            voice_models = MappingProxyType({"storm": "alt/storm", "calm": "alt/calm"})
            default_voice = "storm"

        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")
        celune.locked = False
        celune.model_ready.set()
        celune.playback_done.set()
        patch_owner(request, core_loading, "warmup", return_value=True)

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch("celune.core.voice.play_signal", return_value=False)
            )
            with celune.with_backend(AltFakeBackend):
                assert celune.tts_backend == "altfake"
                assert celune.current_voice == "storm"
                assert celune.model_name == "alt/storm"

        assert celune.tts_backend == "fake"
        assert celune.current_voice == "balanced"
        assert celune.model_name == "fake/balanced"

    def test_with_backend_does_not_pin_old_backend_instance_during_override(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify temporary backend overrides do not keep the old backend instance alive."""

        class AltFakeBackend(FakeBackend):
            """Alternative backend fixture used by backend lifetime tests."""

            name = "altfake"
            voice_models = MappingProxyType({"storm": "alt/storm"})
            default_voice = "storm"

        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
        ):
            original_backend = FakeBackend()
            backend_ref = weakref.ref(original_backend)
            celune = Celune(config={}, tts_backend=original_backend)
            request.addfinalizer(partial(self._close_celune, celune))
            assert celune.backend is not None

        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")
        celune.locked = False
        celune.model_ready.set()
        celune.playback_done.set()
        patch_owner(request, core_loading, "warmup", return_value=True)
        del original_backend

        with (
            mock.patch("celune.core.voice.play_signal", return_value=False),
            celune.with_backend(AltFakeBackend),
        ):
            import gc as _gc

            _gc.collect()
            assert backend_ref() is None

    def test_cevoice_reload_supports_a_singing_only_runtime(
        self,
        request: pytest.FixtureRequest,
        tmp_path: Path,
    ) -> None:
        """Change voice packs with only the committed right singing slot loaded."""
        celune = self._make_celune(request, {})
        left_backend = celune.backend
        assert left_backend is not None
        celune.backend_pipe.clear("left")
        celune.backend = None
        celune.model = None
        celune.model_name = ""
        celune.loaded = True
        celune._model_ready.set()
        celune.voices = ("balanced", "bold")
        celune.current_voice = "balanced"
        right_backend = FakeBackend(singing=True)
        right_backend.uses_voice_bundles = True
        right_backend.validate_refs = mock.Mock()
        right_backend.model = {"model_id": "fake/singer"}
        celune.right_backend = right_backend
        celune.backend_pipe.assign("right", "singing", right_backend)

        current_pack = tmp_path / "current.cevoice"
        target_pack = tmp_path / "target.cevoice"
        target_pack.touch()
        selected = {"path": current_pack}
        loaders = {
            current_pack: _fake_voice_loader(current_pack, "Celune"),
            target_pack: _fake_voice_loader(target_pack, "Nova"),
        }

        def select_pack(bundle=None) -> Path:
            selected["path"] = Path(bundle) if bundle is not None else current_pack
            return selected["path"]

        with (
            mock.patch(
                "celune.core.voice.resolve_bundle_path",
                return_value=target_pack,
            ),
            mock.patch(
                "celune.core.voice.active_bundle_path",
                side_effect=lambda: selected["path"],
            ),
            mock.patch(
                "celune.core.voice.threading.Thread",
                side_effect=self._immediate_thread,
            ),
            mock.patch(
                "celune.core.reload.select_voice_bundle",
                side_effect=select_pack,
            ),
            mock.patch(
                "celune.core.reload.default_loader",
                side_effect=lambda: loaders[selected["path"]],
            ),
            mock.patch(
                "celune.core.reload.active_bundle_path",
                side_effect=lambda: selected["path"],
            ),
            mock.patch(
                "celune.core.reload.bundle_matches_default_pack_checksum",
                return_value=False,
            ),
            mock.patch("celune.core.loading.warmup") as warmup,
        ):
            assert celune.set_cevoice_and_wait(target_pack)

        assert selected["path"] == target_pack
        assert celune.backend is None
        assert celune.right_backend is right_backend
        assert celune.current_character == "Nova"
        assert celune.loaded
        assert not celune._reload_pending
        assert celune._model_ready.is_set()
        right_backend.validate_refs.assert_called_once_with()
        warmup.assert_not_called()
        discard(left_backend)

    def test_cevoice_reload_validates_and_warms_both_committed_voice_slots(
        self,
        request: pytest.FixtureRequest,
        tmp_path: Path,
    ) -> None:
        """Validate the pack for both slots and warm the new left voice before commit."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        left_backend = celune.backend
        left_backend.uses_voice_bundles = True
        left_backend.validate_refs = mock.Mock()
        old_model = {"model_id": "fake/balanced"}
        new_model = {"model_id": "fake/balanced", "candidate": True}
        left_backend.model = old_model
        left_backend.model_id_for_voice = mock.Mock(return_value="fake/balanced")
        left_backend.load_model = mock.Mock(return_value=new_model)
        celune.model = old_model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.current_character = "Celune"
        celune.voices = ("balanced", "bold")
        celune.loaded = True
        celune._model_ready.set()
        right_backend = FakeBackend(singing=True)
        right_backend.uses_voice_bundles = True
        right_backend.validate_refs = mock.Mock()
        right_backend.model = {"model_id": "fake/singer"}
        celune.right_backend = right_backend
        celune.backend_pipe.assign("right", "singing", right_backend)

        current_pack = tmp_path / "current.cevoice"
        target_pack = tmp_path / "target.cevoice"
        selected = {"path": current_pack}
        loaders = {
            current_pack: _fake_voice_loader(current_pack, "Celune"),
            target_pack: _fake_voice_loader(target_pack, "Nova"),
        }

        def select_pack(bundle=None) -> Path:
            selected["path"] = Path(bundle) if bundle is not None else current_pack
            return selected["path"]

        with (
            mock.patch(
                "celune.core.reload.select_voice_bundle",
                side_effect=select_pack,
            ),
            mock.patch(
                "celune.core.reload.default_loader",
                side_effect=lambda: loaders[selected["path"]],
            ),
            mock.patch(
                "celune.core.reload.active_bundle_path",
                side_effect=lambda: selected["path"],
            ),
            mock.patch(
                "celune.core.reload.bundle_matches_default_pack_checksum",
                return_value=False,
            ),
            mock.patch(
                "celune.core.loading.warmup",
                return_value=True,
            ) as warmup,
        ):
            assert core_reload.reload_cevoice(celune, target_pack)

        left_backend.validate_refs.assert_called_once_with()
        right_backend.validate_refs.assert_called_once_with()
        left_backend.load_model.assert_called_once_with("fake/balanced")
        assert warmup.call_args.kwargs["backend"] is left_backend
        assert warmup.call_args.kwargs["model"] is new_model
        assert celune.model is new_model
        assert left_backend.model is new_model
        assert celune.current_character == "Nova"
        assert celune._model_ready.is_set()

    def test_cevoice_reload_rolls_back_when_singer_rejects_candidate_pack(
        self,
        request: pytest.FixtureRequest,
        tmp_path: Path,
    ) -> None:
        """Keep the old pack and speech readiness when the singer rejects a candidate."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        left_backend = celune.backend
        left_backend.uses_voice_bundles = True
        left_backend.validate_refs = mock.Mock()
        old_model = {"model_id": "fake/balanced"}
        left_backend.model = old_model
        celune.model = old_model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.current_character = "Celune"
        celune.loaded = True
        celune._model_ready.set()
        right_backend = FakeBackend(singing=True)
        right_backend.uses_voice_bundles = True
        right_backend.model = {"model_id": "fake/singer"}
        selected = {"path": tmp_path / "current.cevoice"}
        target_pack = tmp_path / "broken.cevoice"

        def reject_target_pack() -> None:
            if selected["path"] == target_pack:
                raise BackendError("singing reference is invalid")

        right_backend.validate_refs = mock.Mock(side_effect=reject_target_pack)
        celune.right_backend = right_backend
        celune.backend_pipe.assign("right", "singing", right_backend)
        loaders = {
            selected["path"]: _fake_voice_loader(selected["path"], "Celune"),
            target_pack: _fake_voice_loader(target_pack, "Broken"),
        }

        def select_pack(bundle=None) -> Path:
            selected["path"] = (
                Path(bundle) if bundle is not None else tmp_path / "current.cevoice"
            )
            return selected["path"]

        with (
            mock.patch(
                "celune.core.reload.select_voice_bundle",
                side_effect=select_pack,
            ),
            mock.patch(
                "celune.core.reload.default_loader",
                side_effect=lambda: loaders[selected["path"]],
            ),
            mock.patch(
                "celune.core.reload.active_bundle_path",
                side_effect=lambda: selected["path"],
            ),
            mock.patch(
                "celune.core.reload.bundle_matches_default_pack_checksum",
                return_value=False,
            ),
            mock.patch("celune.core.loading.warmup") as warmup,
        ):
            assert not core_reload.reload_cevoice(celune, target_pack)

        left_backend.validate_refs.assert_called_once_with()
        right_backend.validate_refs.assert_called_once_with()
        warmup.assert_not_called()
        assert selected["path"].name == "current.cevoice"
        assert celune.current_character == "Celune"
        assert celune.current_voice == "balanced"
        assert celune.model is old_model
        assert left_backend.model is old_model
        assert celune.loaded
        assert not celune._reload_pending
        assert celune._model_ready.is_set()

    def test_hot_cevoice_reload_failure_restores_previous_bundle_state(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify failed CEVOICE reloads restore the previous bundle and voice state."""
        toast_callback = mock.Mock()
        celune = self._make_celune(request, {}, toast_callback=toast_callback)
        assert celune.backend is not None
        celune.log_level = "verbose"
        celune.log_callback = mock.Mock()
        celune.backend.uses_voice_bundles = True
        celune.backend.validate_refs = mock.Mock()
        celune.backend.model_id_for_voice = mock.Mock(
            side_effect=lambda voice: f"fake/{voice}"
        )
        celune.backend.load_model = mock.Mock(
            side_effect=lambda model_id: {"model_id": model_id}
        )
        patch_owner(request, core_loading, "warmup", return_value=True)
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced"}
        celune.backend.model = celune.model
        celune.model_name = "fake/balanced"
        celune.current_voice = "balanced"
        celune.current_character = "Celune"
        celune.voices = ("balanced", "bold")

        selected = {"path": Path("celune.cevoice")}
        first_bundle = SimpleNamespace(
            path=Path("celune.cevoice"),
            voice_order=("balanced", "bold"),
            metadata={"name": "Celune", "default_voice": "balanced"},
        )

        def fake_select(bundle=None):
            selected["path"] = (
                Path(bundle) if bundle is not None else Path("celune.cevoice")
            )
            return selected["path"]

        def fake_loader():
            if selected["path"].name == "celune.cevoice":
                return SimpleNamespace(bundle=first_bundle)
            if selected["path"].name == "broken.cevoice":
                return SimpleNamespace(
                    bundle=SimpleNamespace(
                        path=Path("broken.cevoice"),
                        voice_order=(),
                        metadata={"name": "Broken"},
                    )
                )
            return None

        with (
            mock.patch(
                "celune.core.reload.select_voice_bundle", side_effect=fake_select
            ),
            mock.patch("celune.core.reload.default_loader", side_effect=fake_loader),
            mock.patch(
                "celune.core.reload.bundle_matches_default_pack_checksum",
                side_effect=lambda path: Path(path).name == "celune.cevoice",
            ),
            mock.patch(
                "celune.core.reload.active_bundle_path",
                side_effect=lambda: selected["path"],
            ),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            assert not core_reload.reload_cevoice(celune, Path("broken.cevoice"))

        assert selected["path"] == Path("celune.cevoice")
        assert celune.current_character == "Celune"
        assert celune.current_voice == "balanced"
        assert celune.model_name == "fake/balanced"
        assert celune.loaded
        assert any(
            "no voices found" in str(call.args[0])
            for call in celune.log_callback.call_args_list
            if call.args
        )
        toast_callback.assert_called_once_with(
            "Could not switch to this character. The previous character was restored.",
            severity="warning",
            duration=None,
        )

    def test_set_cevoice_and_wait_recovers_when_reload_setup_crashes(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify CEVOICE reload setup failures still release the waiting caller."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.cur_state = "idle"
        celune.current_voice = "balanced"

        with (
            mock.patch(
                "celune.core.voice.threading.Thread", side_effect=self._immediate_thread
            ),
            mock.patch(
                "celune.core.lifecycle.default_loader", side_effect=RuntimeError("boom")
            ),
        ):
            assert not celune.set_cevoice_and_wait(Path("broken.cevoice"), timeout=0.1)

        assert celune.cur_state == "idle"
        assert celune.loaded
        assert not celune._reload_pending
        assert celune._model_ready.is_set()
        assert celune.current_voice == "balanced"

    def test_voice_conversion_mode_rejects_text_input(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify VC mode rejects text input instead of using the TTS backend."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.input_mode = "voice_conversion"

        with mock.patch(
            "celune.pipeline.submission.queue_speech", return_value=True
        ) as say_pipeline:
            assert not celune.say("hello")

        say_pipeline.assert_not_called()

    def test_constructor_defaults_to_seedvc_vc_backend_in_voice_conversion_mode(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify VC mode resolves the default Seed-VC backend cleanly."""
        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
            mock.patch("celune.runtime.validate_runtime", return_value=True),
            mock.patch(
                "celune.core.reload.resolve_vc_backend",
                return_value=FakeVCBackend(
                    log=lambda _msg, _severity="info": None,
                ),
            ) as resolve_vc,
        ):
            celune = Celune(
                config={"mode": "voice_conversion"}, tts_backend=FakeBackend
            )
            request.addfinalizer(partial(self._close_celune, celune))

        resolve_vc.assert_called_once()
        assert resolve_vc.call_args.args[1] == "seed-vc"
        assert celune.input_mode == "voice_conversion"
        assert celune.vc_backend is not None
        assert celune.vc_backend.name == "fake-vc"

    def test_constructor_falls_back_when_unknown_vc_backend_has_tts(self) -> None:
        """Verify a usable TTS slot survives an unknown VC backend."""
        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
            mock.patch(
                "celune.core.reload.resolve_vc_backend",
                side_effect=ValueError("unknown voice-conversion backend: 'missing'"),
            ) as resolve_vc,
        ):
            celune = Celune(
                config={"mode": "voice_conversion"},
                tts_backend=FakeBackend,
                vc_backend="missing",
            )

        resolve_vc.assert_called_once()
        assert celune.vc_backend is None
        assert celune.input_mode == "text_to_speech"
        assert celune.backend is not None
        celune.close()

    def test_load_success_and_model_failure_paths_are_stubbed(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify successful startup and default-model failure handling.

        Raises:
            AssertionError: Startup behavior changes unexpectedly.
        """
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.setup_extensions = mock.Mock()
        patch_owner(request, core_loading, "warmup", return_value=True)
        patch_owner(request, core_loading, "_start_configured_api")
        celune.backend.preload_models = mock.Mock()
        celune.backend.load_default_model = mock.Mock(return_value={"model": "ok"})
        celune.backend.model_id_for_voice = mock.Mock(return_value="fake/balanced")
        with (
            mock.patch("celune.core.loading.threading.Thread") as thread_cls,
            mock.patch("celune.core.loading.validate_runtime", return_value=True),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            thread_cls.return_value.start = mock.Mock()
            assert (celune.load()) is True
        assert celune.loaded
        assert (getattr(celune.glow, "entered")) is True  # noqa: B009
        celune.close()

        failing = self._make_celune(request, {})
        assert failing.backend is not None
        failing.setup_extensions = mock.Mock()
        failing.backend.preload_models = mock.Mock()
        failing.backend.load_default_model = mock.Mock(side_effect=RuntimeError("boom"))
        errors: list[str] = []
        failing.error_callback = errors.append
        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert (failing.load()) is False
        assert errors == ["TTS backend 'fake' could not initialize: boom"]
        assert getattr(failing.glow, "fatal_called") is True  # noqa: B009

    def test_load_does_not_report_warmup_failure_after_shutdown_starts(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Avoid turning an interrupted startup warmup into a fatal error."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.setup_extensions = mock.Mock()
        celune.backend.preload_models = mock.Mock()
        celune.backend.load_default_model = mock.Mock(return_value={"model": "ok"})
        celune.backend.model_id_for_voice = mock.Mock(return_value="fake/balanced")
        celune.error_callback = mock.Mock()

        def shutdown_during_warmup(engine: Celune, **_kwargs) -> bool:
            """Mark shutdown before returning the warmup cancellation result."""
            engine._exit_requested = True
            return False

        with (
            mock.patch(
                "celune.core.loading.warmup", side_effect=shutdown_during_warmup
            ),
            mock.patch("celune.core.loading.threading.Thread") as thread_cls,
            mock.patch("celune.core.loading.validate_runtime", return_value=True),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            thread_cls.return_value.start = mock.Mock()
            assert celune.load() is False

        assert getattr(celune.glow, "fatal_called") is False  # noqa: B009
        celune.error_callback.assert_not_called()

    def test_left_buffer_speed_alias_uses_the_per_slot_estimate(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Keep the legacy left-slot attribute backed by the per-slot map."""
        celune = self._make_celune(request, {})

        celune.smart_buffer_generation_speed = 1.2
        assert celune.smart_buffer_generation_speeds["left"] == 1.2
        celune.smart_buffer_generation_speeds["right"] = 0.8
        celune.smart_buffer_generation_speed = 0.9
        assert celune.smart_buffer_generation_speed == 0.9
        assert celune.smart_buffer_generation_speeds["left"] == 0.9

        celune.smart_buffer_generation_speed = None
        assert "left" not in celune.smart_buffer_generation_speeds
        assert celune.smart_buffer_generation_speeds["right"] == 0.8

    def test_unload_runtime_state_clears_models_without_cuda(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify model references are cleared without touching CUDA.

        Raises:
            AssertionError: Unload behavior changes unexpectedly.
        """
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.model = cast(PreTrainedModel, mock.Mock(spec=PreTrainedModel))
        celune.llm = cast(PreTrainedModel, mock.Mock(spec=PreTrainedModel))
        celune.tokenizer = cast(
            PreTrainedTokenizerBase,
            mock.Mock(spec=PreTrainedTokenizerBase),
        )
        celune.backend.model = mock.Mock()
        with mock.patch(
            "celune.core.lifecycle.torch.cuda.is_available", return_value=False
        ):
            celune.unload_runtime_state(include_normalizer=True)
        assert celune.model is None
        assert celune.llm is None
        assert celune.tokenizer is None
        assert celune.backend.model is None

    def test_unload_runtime_state_uses_one_policy_for_each_backend_slot(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Apply identical model-unload policy to TTS, singing, and VC slots."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        right_backend = FakeBackend(singing=True)
        vc_backend = FakeVCBackend(log=lambda _message, _severity="info": None)
        celune.right_backend = right_backend
        celune.vc_backend = vc_backend

        with (
            mock.patch.object(celune.backend, "unload_model") as left_unload,
            mock.patch.object(right_backend, "unload_model") as right_unload,
            mock.patch.object(vc_backend, "unload_model") as vc_unload,
            mock.patch(
                "celune.core.lifecycle.torch.cuda.is_available", return_value=False
            ),
        ):
            celune.unload_runtime_state(release_cuda_cache=False)

        left_unload.assert_called_once_with(release_cuda_cache=False)
        right_unload.assert_called_once_with(release_cuda_cache=False)
        vc_unload.assert_called_once_with(release_cuda_cache=False)

    def test_unload_runtime_state_runs_model_close_hooks(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify TTS and normalizer teardown calls object-level release hooks."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        tts_model = SimpleNamespace(close=mock.Mock())
        llm = SimpleNamespace(close=mock.Mock())
        tokenizer = SimpleNamespace(close=mock.Mock())
        celune.model = cast(PreTrainedModel, tts_model)
        celune.backend.model = tts_model
        celune.llm = cast(PreTrainedModel, llm)
        celune.tokenizer = cast(PreTrainedTokenizerBase, tokenizer)

        with mock.patch(
            "celune.core.lifecycle.torch.cuda.is_available", return_value=False
        ):
            celune.unload_runtime_state(include_normalizer=True)

        tts_model.close.assert_called_once_with()
        llm.close.assert_called_once_with()
        tokenizer.close.assert_called_once_with()
        assert celune.model is None
        assert celune.backend.model is None
        assert celune.llm is None
        assert celune.tokenizer is None

    def test_sleep_transition_defers_cuda_cache_release(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify automatic sleep unloads references without flushing the CUDA allocator."""
        celune = self._make_celune(
            request,
            {
                "sleep": {
                    "enabled": True,
                    "unload": {"persona": False, "normalizer": True, "tts": True},
                }
            },
        )
        assert celune.backend is not None
        celune.locked = False
        celune.loaded = True
        celune.cur_state = "idle"
        celune.current_voice = "balanced"
        celune.voices = ("balanced",)
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.llm = cast(PreTrainedModel, mock.Mock(spec=PreTrainedModel))
        celune.tokenizer = cast(
            PreTrainedTokenizerBase,
            mock.Mock(spec=PreTrainedTokenizerBase),
        )

        with (
            mock.patch("celune.core.voice.play_signal", return_value=False),
            mock.patch("celune.core.sleep.torch.cuda.is_available", return_value=True),
            mock.patch("celune.core.sleep.torch.cuda.synchronize") as synchronize,
            mock.patch("celune.core.sleep.torch.cuda.empty_cache") as empty_cache,
        ):
            assert celune.enter_sleep_mode()

        synchronize.assert_not_called()
        empty_cache.assert_not_called()
        assert celune.sleeping
        assert celune.llm is None
        assert celune.tokenizer is None

    def test_sleep_unload_failure_restores_model_readiness(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify a failed sleep unload does not strand readiness waiters."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.loaded = True
        celune.locked = False
        celune.cur_state = "idle"
        sleep_config = patch_owner(
            request,
            core_sleep,
            "_sleep_config",
            return_value=(
                True,
                10,
                {
                    "persona": False,
                    "normalizer": False,
                    "tts": True,
                    "vc": True,
                },
            ),
        )
        celune.unload_runtime_state = mock.Mock(
            side_effect=RuntimeError("backend unload failed")
        )

        with pytest.raises(RuntimeError, match="backend unload failed"):
            celune.enter_sleep_mode()

        assert celune.sleeping
        assert not celune.loaded
        assert celune.cur_state == "sleeping"
        assert celune.model_ready.is_set()
        sleep_config.assert_called_once_with(celune)
        celune.unload_runtime_state.assert_called_once_with(
            include_normalizer=False,
            include_vc=True,
            close_backends=True,
            release_cuda_cache=False,
        )

    def test_stale_normalizer_load_does_not_restore_released_references(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify background normalizer loads cannot repopulate state after unload."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        ready = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        progress_events: list[tuple[Optional[float], Optional[float]]] = []
        celune.progress_callback = lambda progress, total: progress_events.append(
            (progress, total)
        )
        fake_tokenizer = cast(
            PreTrainedTokenizerBase,
            mock.Mock(spec=PreTrainedTokenizerBase),
        )
        fake_llm = cast(PreTrainedModel, mock.Mock(spec=PreTrainedModel))

        def fake_load_components(*_args, **_kwargs):
            ready.set()
            assert release.wait(timeout=2)
            finished.set()
            return fake_tokenizer, fake_llm

        with (
            mock.patch(
                "celune.core.loading.load_normalizer_components",
                side_effect=fake_load_components,
            ) as load_components,
            mock.patch(
                "celune.core.loading.torch.cuda.is_available", return_value=False
            ),
        ):
            celune.load_normalizer()
            assert ready.wait(timeout=2)
            celune.unload_normalizer_state()
            release.set()
            assert finished.wait(timeout=2)

        assert celune.llm is None
        assert celune.tokenizer is None
        load_components.assert_called_once()
        assert load_components.call_args.kwargs["progress_callback"] is None
        assert not progress_events

    def test_sleep_mode_unloads_configured_models_and_wakes(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify sleep mode honors unload settings and reloads on wake."""
        celune = self._make_celune(
            request,
            {
                "vram": "high",
                "sleep": {
                    "enabled": True,
                    "timeout": 1,
                    "unload": {"persona": True, "normalizer": True, "tts": True},
                },
                "persona": {"enabled": True},
                "use_normalizer": True,
            },
        )
        assert celune.backend is not None
        celune.locked = False
        celune.loaded = True
        celune.cur_state = "idle"
        celune.current_voice = "balanced"
        celune.voices = ("balanced", "bold")
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.model_name = "fake/balanced"
        celune.llm = cast(PreTrainedModel, mock.Mock(spec=PreTrainedModel))
        celune.tokenizer = cast(
            PreTrainedTokenizerBase,
            mock.Mock(spec=PreTrainedTokenizerBase),
        )
        persona_client = mock.Mock()
        celune.vision = persona_client
        warmup = patch_owner(request, core_loading, "warmup", return_value=True)
        celune.load_normalizer = mock.Mock()
        patch_owner(
            request, core_lifecycle, "persona_conn", return_value=persona_client
        )
        old_backend = celune.backend
        persona_load_started = threading.Event()
        release_persona_load = threading.Event()

        def load_persona(*_args, **_kwargs) -> None:
            persona_load_started.set()
            release_persona_load.wait(timeout=2)

        persona_client.load.side_effect = load_persona

        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert (celune.enter_sleep_mode()) is True

        assert celune.sleeping is True
        assert not celune.loaded
        assert celune.cur_state == "sleeping"
        assert getattr(celune.glow, "sleep_called") is True  # noqa: B009
        assert celune.model is None
        assert celune.model_name == ""
        assert celune.llm is None
        assert celune.tokenizer is None
        assert celune.vision is None
        persona_client.close.assert_called_once_with()

        wake_result: list[bool] = []
        celune.change_input_state_callback = mock.Mock()
        celune.change_voice_lock_state_callback = mock.Mock()
        wake_thread = threading.Thread(
            target=lambda: wake_result.append(celune.wake_from_sleep())
        )
        wake_thread.start()
        wake_thread.join(timeout=1)
        assert not wake_thread.is_alive()
        assert wake_result == [True]
        assert celune.change_input_state_callback.call_args_list == [
            mock.call(locked=True),
            mock.call(locked=False),
        ]
        assert celune.change_voice_lock_state_callback.call_args_list == [
            mock.call(locked=True),
            mock.call(locked=False),
        ]
        assert persona_load_started.wait(timeout=2)
        release_persona_load.set()
        background_thread = celune._wake_background_thread
        if background_thread is not None:
            background_thread.join(timeout=2)

        assert celune.backend is not old_backend
        assert not celune.sleeping
        assert celune.loaded
        assert celune.cur_state == "idle"
        assert getattr(celune.glow, "wake_called") is True  # noqa: B009
        assert celune.model == {"model_id": "fake/balanced", "kwargs": {}}
        assert celune.model_name == "fake/balanced"
        warmup.assert_called_once_with(celune)
        celune.load_normalizer.assert_called_once_with()
        persona_client.load.assert_called_once_with(
            "Qwen/Qwen3-VL-4B-Instruct",
            "4bit",
        )

    def test_sleep_mode_can_unload_vc_without_unloading_tts(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify sleep mode can explicitly unload and reload the active VC backend."""

        class CountingVCBackend(FakeVCBackend):
            """Fake VC backend that records sleep lifecycle calls."""

            name = "counting-vc"

            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.preload_calls = 0
                self.unload_calls = 0

            def preload_models(self) -> None:
                self.preload_calls += 1

            def unload_model(self, release_cuda_cache: bool = True) -> None:
                self.unload_calls += 1

        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
        ):
            celune = Celune(
                config={
                    "mode": "voice_conversion",
                    "sleep": {
                        "enabled": True,
                        "unload": {
                            "persona": False,
                            "normalizer": False,
                            "tts": False,
                            "vc": True,
                        },
                    },
                },
                tts_backend=FakeBackend,
                vc_backend=CountingVCBackend,
            )
            request.addfinalizer(partial(self._close_celune, celune))
            assert celune.backend is not None

        celune.locked = False
        celune.loaded = True
        celune.cur_state = "idle"
        celune.backend.unload_model = mock.Mock()
        original_vc_backend = cast(CountingVCBackend, celune.vc_backend)

        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert celune.enter_sleep_mode()

        assert original_vc_backend.unload_calls == 1  # pylint: disable=E1101
        celune.backend.unload_model.assert_not_called()

        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert celune.wake_from_sleep()

        restored_vc_backend = cast(CountingVCBackend, celune.vc_backend)
        assert restored_vc_backend is not original_vc_backend
        assert restored_vc_backend.preload_calls == 1  # pylint: disable=E1101

    def test_sleep_tts_unload_can_keep_vc_loaded_when_explicitly_disabled(
        self,
        request: pytest.FixtureRequest,
    ) -> None:
        """Verify ``sleep.unload.vc`` can opt out of the legacy TTS-coupled VC unload."""

        class CountingVCBackend(FakeVCBackend):
            """Fake VC backend that records unload requests."""

            name = "counting-vc"

            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.unload_calls = 0

            def unload_model(self, release_cuda_cache: bool = True) -> None:
                self.unload_calls += 1

        with (
            mock.patch("celune.core.lifecycle.AudioRGBGlow", FakeGlow),
            mock.patch("celune.core.lifecycle.default_loader", return_value=None),
            mock.patch(
                "celune.core.lifecycle.persona_is_available", return_value=False
            ),
        ):
            celune = Celune(
                config={
                    "sleep": {
                        "enabled": True,
                        "unload": {
                            "persona": False,
                            "normalizer": False,
                            "tts": True,
                            "vc": False,
                        },
                    },
                },
                tts_backend=FakeBackend,
                vc_backend=CountingVCBackend,
            )
            request.addfinalizer(partial(self._close_celune, celune))

        celune.locked = False
        celune.loaded = True
        celune.cur_state = "idle"
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        vc_backend = cast(CountingVCBackend, celune.vc_backend)

        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert celune.enter_sleep_mode()

        assert celune.vc_backend is vc_backend
        assert vc_backend.unload_calls == 0  # pylint: disable=E1101

    def test_sleep_mode_closes_persona_even_if_close_raises(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify sleep still clears Persona references when client shutdown fails."""
        celune = self._make_celune(
            request,
            {"sleep": {"enabled": True, "unload": {"persona": True, "tts": False}}},
        )
        assert celune.backend is not None
        celune.locked = False
        celune.loaded = True
        celune.cur_state = "idle"
        celune.vision = mock.Mock(close=mock.Mock(side_effect=RuntimeError("boom")))

        with mock.patch("celune.core.voice.play_signal", return_value=False):
            assert celune.enter_sleep_mode()
        assert celune.vision is None

    def test_sleep_mode_plays_signal_after_releasing_pipeline_lock(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify the sleeping signal is not invoked while ``say_lock`` is still held."""
        celune = self._make_celune(
            request,
            {"sleep": {"enabled": True, "unload": {"persona": False, "tts": False}}},
        )
        assert celune.backend is not None
        celune.locked = False
        celune.loaded = True
        celune.cur_state = "idle"

        def play_sleep_signal(engine: Celune, signal_type: str) -> bool:
            assert signal_type == "sleeping"
            assert engine.say_lock.acquire(blocking=False)
            engine.say_lock.release()
            return False

        with mock.patch("celune.core.voice.play_signal", side_effect=play_sleep_signal):
            assert celune.enter_sleep_mode()

    def test_sleep_mode_waits_for_active_sfx_playback(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify sleep does not unload runtime state while an SFX source drains."""
        celune = self._make_celune(
            request,
            {"sleep": {"enabled": True, "unload": {"persona": False, "tts": False}}},
        )
        assert celune.backend is not None
        celune.locked = False
        celune.loaded = True
        celune.cur_state = "idle"
        celune.playback_source_meta[1] = {"kind": "sfx"}

        with mock.patch("celune.core.voice.play_signal") as play_signal_mock:
            assert not celune.enter_sleep_mode()

        play_signal_mock.assert_not_called()
        assert not celune.sleeping

    def test_wake_failure_switches_glow_to_fatal_color(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify wake failures trigger the fixed fatal OpenRGB glow state."""
        celune = self._make_celune(
            request,
            {
                "vram": "high",
                "sleep": {
                    "enabled": True,
                    "timeout": 1,
                    "unload": {"persona": False, "normalizer": False, "tts": True},
                },
            },
        )
        assert celune.backend is not None
        celune.sleeping = True
        celune.loaded = False
        celune.cur_state = "sleeping"
        celune.current_voice = "balanced"
        celune.voices = ("balanced",)
        failing_backend = FakeBackend()
        failing_backend.load_model = mock.Mock(side_effect=RuntimeError("boom"))

        with (
            mock.patch(
                "celune.core.reload.resolve_backend", return_value=failing_backend
            ),
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            assert (celune.wake_from_sleep()) is False
        assert (getattr(celune.glow, "fatal_called")) is True  # noqa: B009

    def test_concurrent_wake_requests_only_recreate_backend_once(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify repeated wake requests cannot duplicate backend recreation."""
        celune = self._make_celune(
            request,
            {
                "vram": "high",
                "sleep": {
                    "enabled": True,
                    "timeout": 1,
                    "unload": {"persona": False, "normalizer": False, "tts": True},
                },
            },
        )
        assert celune.backend is not None
        celune.sleeping = True
        celune.loaded = False
        celune.cur_state = "sleeping"
        celune.current_voice = "balanced"
        celune.voices = ("balanced",)
        celune.model = None
        patch_owner(request, core_loading, "warmup", return_value=True)

        load_started = threading.Event()
        release_load = threading.Event()
        recreated_backend = FakeBackend()

        def blocking_load_model(model_id: str) -> dict[str, JSONSerializable]:
            load_started.set()
            assert release_load.wait(timeout=1)
            return {"model_id": model_id, "kwargs": {}}

        recreated_backend.load_model = mock.Mock(side_effect=blocking_load_model)

        with (
            mock.patch(
                "celune.core.reload.resolve_backend", return_value=recreated_backend
            ) as resolve_backend,
            mock.patch("celune.core.voice.play_signal", return_value=False),
        ):
            results: list[bool] = []

            def wake() -> None:
                results.append(celune.wake_from_sleep())

            first = threading.Thread(target=wake)
            second = threading.Thread(target=wake)
            first.start()
            assert load_started.wait(timeout=1)
            second.start()
            release_load.set()
            first.join(timeout=1)
            second.join(timeout=1)

        assert results == [True, True]
        assert resolve_backend.call_count == 1
        recreated_backend.load_model.assert_called_once_with("fake/balanced")
        assert not celune.sleeping
        assert celune.cur_state == "idle"

    def test_raise_warmup_error_preserves_original_cause(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify WarmupError keeps the underlying warmup failure as its cause."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        cause = RuntimeError("tensor mismatch")
        celune._last_warmup_error = cause

        with pytest.raises(WarmupError) as exc_info:
            celune.raise_warmup_error("warmup failed after sleep")

        assert exc_info.value.__cause__ is cause

    def test_singing_warmup_includes_an_explicit_ipa_syllable(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Give singing backends a CESN probe that follows the explicit IPA syntax."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.backend.singing = True
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model

        with mock.patch.object(
            celune.backend,
            "generate_stream",
            return_value=iter(()),
        ) as generate_stream:
            assert core_loading.warmup(celune)

        generate_stream.assert_called_once()
        assert generate_stream.call_args.kwargs["text"] == (
            "[bpm:120,key:c,scale:major][lang:en][a4:4][ɑ] Ah"
        )

    def test_nonfatal_warmup_failure_does_not_enter_fatal_error_state(
        self, request: pytest.FixtureRequest
    ) -> None:
        """Verify rollback-scoped warmup failures stay non-fatal."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.cur_state = "reloading"
        celune.loaded = True
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.error_callback = mock.Mock()
        celune.backend.generate_stream = mock.Mock(
            side_effect=RuntimeError("warmup blew up")
        )

        result = core_loading.warmup(celune, fatal_on_failure=False)

        assert result is False
        assert celune.cur_state == "reloading"
        assert celune.loaded
        assert getattr(celune.glow, "fatal_called") is False  # noqa: B009
        celune.error_callback.assert_not_called()

    @pytest.mark.parametrize("raises", [False, True])
    def test_warmup_cancellation_during_shutdown_is_not_fatal(
        self, request: pytest.FixtureRequest, raises: bool
    ) -> None:
        """Treat a warmup interrupted by shutdown as cancellation, not failure."""
        celune = self._make_celune(request, {})
        assert celune.backend is not None
        celune.model = {"model_id": "fake/balanced", "kwargs": {}}
        celune.backend.model = celune.model
        celune.error_callback = mock.Mock()

        def cancel_stream(*_args: object, **_kwargs: object) -> object:
            """Simulate the worker returning or failing after shutdown begins."""
            celune._exit_requested = True
            if raises:
                raise RuntimeError("backend worker aborted")
            return iter(())

        celune.backend.generate_stream = mock.Mock(side_effect=cancel_stream)

        assert core_loading.warmup(celune) is False

        celune.backend.generate_stream.assert_called_once()
        assert celune._last_warmup_error is None
        assert getattr(celune.glow, "fatal_called") is False  # noqa: B009
        celune.error_callback.assert_not_called()
