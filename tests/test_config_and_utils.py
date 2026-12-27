# SPDX-License-Identifier: Apache-2.0
"""Tests for configuration and lightweight utility helpers."""

import sys
import math
import datetime
import textwrap
import subprocess
from types import SimpleNamespace
from typing import Literal, Optional, cast
from unittest import mock
from collections.abc import Mapping

import pytest

from celune import utils, config
from celune.i18n import string
from celune.typing.common import JSON, JSONSerializable

from .platform import WINDOWS_ONLY


class TestConfig:
    """Tests for configuration value resolution."""

    def test_env_bool_uses_fallback_and_strict_enabled_values(self) -> None:
        """Verify strict environment booleans and unset fallbacks.

        Raises:
            AssertionError: Environment parsing changes unexpectedly.
        """
        with mock.patch.dict("os.environ", {}, clear=True):
            assert config.env_bool("MISSING", fallback=True)

        with mock.patch.dict("os.environ", {"FLAG": " Enabled "}):
            assert config.env_bool("FLAG")

        with mock.patch.dict("os.environ", {"FLAG": "definitely"}):
            assert not config.env_bool("FLAG", fallback=True)

    def test_config_value_and_config_bool_precedence(self) -> None:
        """Verify configuration lookup and environment precedence.

        Raises:
            AssertionError: Configuration precedence changes unexpectedly.
        """
        values: config.Config = {"enabled": True}
        assert config.config_value(values, "enabled")
        assert config.config_value(None, "missing", 3) == 3

        with mock.patch.dict("os.environ", {"CELUNE_TEST": "false"}):
            assert not config.config_bool(
                values, "CELUNE_TEST", "enabled", default=False
            )

        with mock.patch.dict("os.environ", {}, clear=True):
            assert config.config_bool(values, "CELUNE_TEST", "enabled", default=False)
            assert not config.config_bool(
                {"enabled": "false"}, "CELUNE_TEST", "enabled", default=True
            )
            assert config.config_bool(
                {"enabled": "yes"}, "CELUNE_TEST", "enabled", default=False
            )
            assert not config.config_bool(
                {"enabled": "invalid"}, "CELUNE_TEST", "enabled", default=False
            )

    def test_inference_mode_defaults_normalizes_and_rejects_invalid_values(
        self,
    ) -> None:
        """Keep the persisted inference selection strict and backward compatible."""
        assert config.inference_mode({}) == "native"
        assert config.inference_mode({"inference_mode": " GGUF "}) == "gguf"
        with pytest.raises(ValueError, match="Inference mode must be native or GGUF"):
            config.inference_mode({"inference_mode": "automatic"})

    def test_config_audio_device_supports_null_name_and_index(self) -> None:
        """Verify audio-device config accepts null, trimmed names, and indices."""
        assert config.config_audio_device({}, "missing") is None
        assert config.config_audio_device({"device": None}, "device") is None
        assert config.config_audio_device({"device": "   "}, "device") is None
        assert (
            config.config_audio_device({"device": "  Stereo Mix  "}, "device")
            == "Stereo Mix"
        )
        assert config.config_audio_device({"device": 3}, "device") == 3
        assert config.config_audio_device({"device": True}, "device") is None

    @WINDOWS_ONLY
    def test_config_audio_device_appends_windows_hostapi_from_audio_api(self) -> None:
        """Verify Windows audio config auto-appends the selected host API."""
        assert (
            config.config_audio_device(
                {"device": "Razer Kraken V4 - Chat", "audio_api": "wasapi"},
                "device",
            )
            == "Razer Kraken V4 - Chat, Windows WASAPI"
        )

    @WINDOWS_ONLY
    def test_config_audio_device_preserves_explicit_windows_hostapi_suffix(
        self,
    ) -> None:
        """Verify an explicit Windows host API suffix is kept stable."""
        assert (
            config.config_audio_device(
                {
                    "device": "Razer Kraken V4 - Chat, Windows DirectSound",
                    "audio_api": "wasapi",
                },
                "device",
            )
            == "Razer Kraken V4 - Chat, Windows DirectSound"
        )

    @WINDOWS_ONLY
    def test_config_audio_api_accepts_supported_windows_hostapis(self) -> None:
        """Verify Windows host API config only accepts supported values."""
        assert config.config_audio_api({}) is None
        assert config.config_audio_api({"audio_api": " WASAPI "}) == "wasapi"
        assert config.config_audio_api({"audio_api": "directsound"}) == "directsound"
        assert config.config_audio_api({"audio_api": "wdm-ks"}) is None

    def test_resolve_audio_device_formats_friendly_multiple_input_matches(self) -> None:
        """Verify ambiguous input device names raise a friendly localized message."""
        devices = [
            {
                "name": "CABLE-A Output (VB-Audio Cable A)",
                "max_input_channels": 2,
                "max_output_channels": 0,
                "hostapi": 0,
            },
            {
                "name": "CABLE-A Output (VB-Audio Cable A)",
                "max_input_channels": 8,
                "max_output_channels": 0,
                "hostapi": 1,
            },
        ]
        hostapis = [{"name": "MME"}, {"name": "Windows WASAPI"}]

        with (
            mock.patch("sounddevice.query_devices", return_value=devices),
            mock.patch("sounddevice.query_hostapis", return_value=hostapis),
            pytest.raises(
                ValueError, match="the specified input device name has multiple matches"
            ) as caught,
        ):
            config.resolve_audio_device(
                {"input_device": "CABLE-A Output"},
                "input_device",
                "input",
            )

        message = str(caught.value)
        assert "- [0] CABLE-A Output (VB-Audio Cable A), MME" in message
        assert "- [1] CABLE-A Output (VB-Audio Cable A), Windows WASAPI" in message
        assert "please specify one of the above devices" in message

    def test_resolve_audio_device_prefers_exact_single_output_index(self) -> None:
        """Verify one matching output device is resolved to its exact index."""
        devices = [
            {
                "name": "Speakers",
                "max_input_channels": 0,
                "max_output_channels": 2,
                "hostapi": 0,
            },
            {
                "name": "CABLE-B Input (VB-Audio Cable B)",
                "max_input_channels": 0,
                "max_output_channels": 2,
                "hostapi": 1,
            },
        ]
        hostapis = [{"name": "MME"}, {"name": "Windows WASAPI"}]

        with (
            mock.patch("sounddevice.query_devices", return_value=devices),
            mock.patch("sounddevice.query_hostapis", return_value=hostapis),
        ):
            resolved = config.resolve_audio_device(
                {"output_device": "CABLE-B Input"},
                "output_device",
                "output",
            )

        assert resolved == 1

    def test_resolve_audio_device_accepts_single_device_mapping_shape(self) -> None:
        """Verify resolver tolerates a direct device-info mapping from mocks."""
        device_info = {
            "name": "Stereo Mix (Realtek)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "hostapi": 0,
        }
        hostapis = [{"name": "Windows WASAPI"}]

        with (
            mock.patch("sounddevice.query_devices", return_value=device_info),
            mock.patch("sounddevice.query_hostapis", return_value=hostapis),
        ):
            resolved = config.resolve_audio_device(
                {"input_device": "Stereo Mix (Realtek)"},
                "input_device",
                "input",
            )

        assert resolved == 0

    @WINDOWS_ONLY
    def test_resolve_audio_device_filters_windows_hostapi_matches(self) -> None:
        """Verify Windows host API config resolves ambiguous device names cleanly."""
        devices = [
            {
                "name": "Microphone (Razer Kraken V4 - Chat)",
                "max_input_channels": 2,
                "max_output_channels": 0,
                "hostapi": 0,
            },
            {
                "name": "Microphone (Razer Kraken V4 - Chat)",
                "max_input_channels": 2,
                "max_output_channels": 0,
                "hostapi": 1,
            },
        ]
        hostapis = [{"name": "Windows DirectSound"}, {"name": "Windows WASAPI"}]

        with (
            mock.patch("sounddevice.query_devices", return_value=devices),
            mock.patch("sounddevice.query_hostapis", return_value=hostapis),
        ):
            resolved = config.resolve_audio_device(
                {
                    "input_device": "Microphone (Razer Kraken V4 - Chat)",
                    "audio_api": "wasapi",
                },
                "input_device",
                "input",
            )

        assert resolved == 1

    @WINDOWS_ONLY
    def test_resolve_audio_device_returns_exact_index_after_direct_query_on_windows(
        self,
    ) -> None:
        """Verify Windows host API selection returns an exact index, not an ambiguous string."""
        direct_info = {
            "name": "CABLE-B Input (VB-Audio Cable B)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "hostapi": 1,
        }
        devices = [
            {
                "name": "CABLE-B Input (VB-Audio Cable B)",
                "max_input_channels": 0,
                "max_output_channels": 2,
                "hostapi": 0,
            },
            direct_info,
        ]
        hostapis = [{"name": "Windows DirectSound"}, {"name": "Windows WASAPI"}]

        with (
            mock.patch(
                "sounddevice.query_devices",
                side_effect=[direct_info, devices],
            ),
            mock.patch("sounddevice.query_hostapis", return_value=hostapis),
        ):
            resolved = config.resolve_audio_device(
                {
                    "output_device": "CABLE-B Input (VB-Audio Cable B)",
                    "audio_api": "wasapi",
                },
                "output_device",
                "output",
            )

        assert resolved == 1

    @WINDOWS_ONLY
    def test_resolve_audio_device_accepts_sequence_results_from_sounddevice(
        self,
    ) -> None:
        """Verify exact-index recovery works when sounddevice returns non-list sequences."""
        direct_info = {
            "name": "CABLE-B Input (VB-Audio Cable B)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "hostapi": 1,
        }
        devices = (
            {
                "name": "CABLE-B Input (VB-Audio Cable B)",
                "max_input_channels": 0,
                "max_output_channels": 2,
                "hostapi": 0,
            },
            direct_info,
        )
        hostapis = (
            {"name": "Windows DirectSound"},
            {"name": "Windows WASAPI"},
        )

        with (
            mock.patch(
                "sounddevice.query_devices",
                side_effect=[direct_info, devices],
            ),
            mock.patch("sounddevice.query_hostapis", return_value=hostapis),
        ):
            resolved = config.resolve_audio_device(
                {
                    "output_device": "CABLE-B Input (VB-Audio Cable B)",
                    "audio_api": "wasapi",
                },
                "output_device",
                "output",
            )

        assert resolved == 1

    @WINDOWS_ONLY
    def test_resolve_audio_device_accepts_appended_windows_hostapi_selector(
        self,
    ) -> None:
        """Verify copied runtime labels can disambiguate Windows devices directly."""
        devices = [
            {
                "name": "Microphone (Razer Kraken V4 - Chat)",
                "max_input_channels": 2,
                "max_output_channels": 0,
                "hostapi": 0,
            },
            {
                "name": "Microphone (Razer Kraken V4 - Chat)",
                "max_input_channels": 2,
                "max_output_channels": 0,
                "hostapi": 1,
            },
        ]
        hostapis = [{"name": "Windows DirectSound"}, {"name": "Windows WASAPI"}]

        with (
            mock.patch("sounddevice.query_devices", return_value=devices),
            mock.patch("sounddevice.query_hostapis", return_value=hostapis),
        ):
            resolved = config.resolve_audio_device(
                {
                    "input_device": (
                        "Microphone (Razer Kraken V4 - Chat), Windows WASAPI"
                    ),
                },
                "input_device",
                "input",
            )

        assert resolved == 1

    @WINDOWS_ONLY
    def test_format_audio_device_name_appends_windows_hostapi(self) -> None:
        """Verify runtime labels show the Windows host API when available."""
        label = config.format_audio_device_name(
            {"name": "Microphone", "hostapi": 1},
            [{"name": "MME"}, {"name": "Windows WASAPI"}],
        )

        assert label == "Microphone, Windows WASAPI"

    def test_merge_missing_defaults_preserves_user_values_and_adds_nested_keys(
        self,
    ) -> None:
        """Verify old configs gain new defaults without losing custom values.

        Raises:
            AssertionError: Config merging behavior changes unexpectedly.
        """
        current: Optional[Mapping[str, JSONSerializable]] = {
            "backend": "qwen3",
            "api": {"enabled": False, "port": 9999},
            "theme": "light",
        }
        defaults: JSON = {
            "backend": None,
            "api": {
                "enabled": True,
                "host": "0.0.0.0",
                "port": 2060,
                "token": None,
            },
            "theme": "dark",
            "voice_bundle": "default",
        }

        merged, changed = config.merge_missing_defaults(current, defaults)

        assert changed
        assert merged["backend"] == "qwen3"
        assert merged["theme"] == "light"
        assert merged["voice_bundle"] == "default"
        assert merged["api"] == {
            "enabled": False,
            "host": "0.0.0.0",
            "port": 9999,
            "token": None,
        }
        assert current == {
            "backend": "qwen3",
            "api": {"enabled": False, "port": 9999},
            "theme": "light",
        }

    def test_merge_missing_defaults_restores_default_key_order(self) -> None:
        """Rewrite managed configuration keys in the canonical schema order."""
        merged, changed = config.merge_missing_defaults(
            {
                "theme": "light",
                "api": {"port": 9999, "enabled": False},
                "backend": "qwen3",
            },
            {
                "backend": None,
                "api": {"enabled": True, "port": 2060, "token": None},
                "theme": "dark",
            },
        )

        assert changed
        assert list(merged) == ["backend", "api", "theme"]
        api_config = merged["api"]
        assert isinstance(api_config, dict)
        assert list(api_config) == ["enabled", "port", "token"]
        assert merged == {
            "backend": "qwen3",
            "api": {"enabled": False, "port": 9999, "token": None},
            "theme": "light",
        }

    def test_merge_missing_defaults_keeps_non_mapping_user_overrides(self) -> None:
        """Verify explicit scalar overrides are not replaced by nested defaults.

        Raises:
            AssertionError: Config merging behavior changes unexpectedly.
        """
        merged, changed = config.merge_missing_defaults(
            {"api": False},
            {"api": {"enabled": True}},
        )

        assert not changed
        assert merged == {"api": False}

    def test_merge_missing_defaults_migrates_legacy_api_host(self) -> None:
        """Verify old listener addresses become the matching access level."""
        merged, changed = config.merge_missing_defaults(
            {
                "api": {
                    "enabled": True,
                    "host": "0.0.0.0",
                    "port": 2060,
                    "token": None,
                }
            },
            {
                "api": {
                    "enabled": True,
                    "access": "same_machine",
                    "port": 2060,
                    "token": None,
                }
            },
        )

        assert changed
        assert merged["api"] == {
            "enabled": True,
            "access": "same_network",
            "port": 2060,
            "token": None,
        }

    def test_merge_missing_defaults_migrates_legacy_qwen3_option(self) -> None:
        """Move the former top-level Qwen3 option into its backend section."""
        current: Mapping[str, JSONSerializable] = {
            "qwen3_x_vector_only": True,
            "backend_options": {"soulxsinger": {"high_precision": True}},
        }
        defaults: JSON = {
            "backend_options": {
                "qwen3": {"x_vector_only": False},
                "soulxsinger": {"high_precision": True},
            },
        }

        merged, changed = config.merge_missing_defaults(current, defaults)

        assert changed
        assert "qwen3_x_vector_only" not in merged
        assert merged["backend_options"] == {
            "qwen3": {"x_vector_only": True},
            "soulxsinger": {"high_precision": True},
        }
        assert current["qwen3_x_vector_only"] is True

    def test_merge_missing_defaults_prefers_nested_qwen3_option(self) -> None:
        """Keep the new backend-specific value when both config keys exist."""
        merged, changed = config.merge_missing_defaults(
            {
                "qwen3_x_vector_only": True,
                "backend_options": {"qwen3": {"x_vector_only": False}},
            },
            {"backend_options": {"qwen3": {"x_vector_only": False}}},
        )

        assert changed
        assert merged == {"backend_options": {"qwen3": {"x_vector_only": False}}}

    def test_merge_missing_defaults_removes_unknown_schema_keys(self) -> None:
        """Verify removed configuration options are pruned at the schema boundary."""
        current: Mapping[str, JSONSerializable] = {
            "backend": "mini",
            "gpt_sovits_root": "C:/old-runtime",
            "ignore_celine_day": True,
            "gpt_sovits_variant": "v4",
            "gpt_sovits_t2s_weights_path": "C:/old-weights.pth",
            "persona": {
                "context_size": 8192,
                "removed_option": True,
            },
        }
        defaults: JSON = {
            "backend": None,
            "persona": {"context_size": 4096},
        }

        merged, changed = config.merge_missing_defaults(current, defaults)

        assert changed
        assert merged == {"backend": "mini", "persona": {"context_size": 8192}}
        assert current["gpt_sovits_root"] == "C:/old-runtime"
        assert current["gpt_sovits_variant"] == "v4"
        assert current["gpt_sovits_t2s_weights_path"] == "C:/old-weights.pth"


class TestUtils:
    """Tests for lightweight common utility functions."""

    def test_importing_utils_does_not_probe_language_detector(self) -> None:
        """Keep optional detector imports out of utility-only consumers."""
        script = textwrap.dedent(
            """\
            import builtins
            original_import = builtins.__import__

            def reject_lingua(name, *args, **kwargs):
                if name == "lingua":
                    raise AssertionError("utility import tried to load Lingua")
                return original_import(name, *args, **kwargs)

            builtins.__import__ = reject_lingua
            import celune.utils
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr
        assert result.stderr == ""

    def test_available_checks_namespaces_attributes_and_modules(self) -> None:
        """Verify the supported name, attribute, and module lookup modes."""
        local_value = None
        explicit_namespace = {"explicit_value": None}
        owner = SimpleNamespace(attribute=None)

        assert local_value is None
        assert utils.available("local_value")
        assert utils.available("utils")
        assert utils.available("len")
        assert not utils.available("missing_value")
        assert utils.available("explicit_value", scope=explicit_namespace)
        assert not utils.available("missing_value", scope=explicit_namespace)
        assert not utils.available("json", scope=explicit_namespace)
        assert utils.available("attribute", obj=owner)
        assert not utils.available("missing_attribute", obj=owner)
        assert utils.available("json")

        with mock.patch("celune.utils.importlib.util.find_spec", return_value=None):
            assert not utils.available("missing_module")

    def test_available_rejects_conflicting_lookup_modes(self) -> None:
        """Verify lookup modes cannot silently override one another."""
        with pytest.raises(TypeError, match="obj cannot be combined"):
            utils.available("attribute", SimpleNamespace(), {"attribute"})

    def test_special_character_normalization_keeps_default_mode_and_formats_tts(
        self,
    ) -> None:
        """Verify TTS-only formatting handles technical punctuation and Markdown."""
        assert (utils.normalize_special_characters("“hello”—*world*…")) == (
            '"hello": world...'
        )
        assert (utils.normalize_special_characters(r"C:\Users\user", for_tts=True)) == (
            "C drive, Users, user"
        )
        assert (utils.normalize_special_characters("foo_bar.py", for_tts=True)) == (
            "foo underscore bar dot P Y"
        )
        assert (
            utils.normalize_special_characters("soft-pad - now", for_tts=True)
            == "softpad, now"
        )
        assert (
            utils.normalize_special_characters(
                "Run rg from script.py. Use the API.",
                for_tts=True,
            )
            == "Run R G from script dot P Y. Use the A P I."
        )
        assert (
            utils.normalize_special_characters("Save config.json", for_tts=True)
            == "Save config dot J S O N"
        )
        assert (
            utils.normalize_special_characters("Version 3.14 is current.", for_tts=True)
            == "Version 3 point 14 is current."
        )
        assert (
            utils.normalize_special_characters("Use yt-dlp and ffmpeg", for_tts=True)
            == "Use Y T D L P and F F M P E G"
        )
        assert (utils.normalize_special_characters('{status: "ok"}', for_tts=True)) == (
            "status, ok"
        )
        assert (
            utils.normalize_special_characters("Status\u00a0: ready", for_tts=True)
        ) == "Status, ready"
        assert (
            utils.normalize_special_characters(
                "# **status** / ready - now",
                for_tts=True,
            )
        ) == "status, ready, now"
        assert (
            utils.normalize_special_characters(
                "Before <think>private thoughts</think> spoken answer",
                for_tts=True,
            )
            == "Before spoken answer"
        )

    def test_reasoning_trace_removal_handles_nested_and_incomplete_tags(self) -> None:
        """Remove nested reasoning blocks without discarding visible completion text."""
        assert (
            utils.strip_reasoning_traces(
                "Before <think>inner <think>nested</think> still hidden</think> After"
            )
            == "Before  After"
        )
        assert (
            utils.strip_reasoning_traces("Visible <analysis>unfinished internal text")
            == "Visible "
        )
        assert (
            utils.strip_reasoning_traces("internal text</think> Visible answer")
            == " Visible answer"
        )

    def test_format_number_handles_precision_and_non_finite_values(self) -> None:
        """Verify number formatting and invalid precision handling.

        Raises:
            AssertionError: Formatting behavior changes unexpectedly.
        """
        assert utils.format_number(12.3400, 3) == "12.34"
        assert utils.format_number(0.0) == "0"
        assert utils.format_number(math.nan) == "N/A"
        with pytest.raises(ValueError, match="precision must be >= 0"):
            utils.format_number(1.0, -1)

    def test_color_and_text_helpers_validate_inputs(self) -> None:
        """Verify RGB parsing and simple text helpers.

        Raises:
            AssertionError: Helper behavior changes unexpectedly.
        """
        assert utils.to_rgb("#abc") == (170, 187, 204)
        assert utils.to_rgb("0x00ff7f") == (0, 255, 127)
        with pytest.raises(ValueError, match="expected a 3 or 6-character"):
            utils.to_rgb("zzzzzz")

        assert utils.indent("Celune", 2) == "  Celune"
        assert utils.indent("Celune", 2, "right") == "Celune  "
        with pytest.raises(ValueError, match="can't indent"):
            utils.indent(
                "Celune",
                2,
                cast(Literal["left", "right"], "up"),
            )

        assert utils.title_case("celune") == "Celune"

    def test_lunar_cuda_and_interpolation_helpers(self) -> None:
        """Verify lunar, interpolation, and CUDA label helpers.

        Raises:
            AssertionError: Helper output changes unexpectedly.
        """
        phase, illumination, days = utils.lunar_info(
            datetime.datetime(2000, 1, 6, 18, 14, tzinfo=datetime.UTC)
        )
        assert phase == pytest.approx(0.0)
        assert illumination == pytest.approx(0.0)
        assert days > 14.0
        assert utils.lunar_phase(0.5) == "full moon"
        assert utils.celune_day_status(
            datetime.datetime(2026, 6, 2, tzinfo=datetime.UTC)
        ) == string("ui.footer_celune_day_today", year=2026)
        assert utils.celune_day_status(
            datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC)
        ) == string("ui.footer_celune_day_one", days=1, year=2026)
        assert utils.celune_day_status(
            datetime.datetime(2026, 6, 3, tzinfo=datetime.UTC)
        ) == string("ui.footer_celune_day_other", days=364, year=2027)
        assert utils.range_interpolated(-1.0, 10, 20) == 10.0
        assert utils.range_interpolated(1.0, 10, 20) == 20.0
        assert utils.cuda_architecture((8, 9)) == "Ada Lovelace"
        with pytest.raises(NotImplementedError):
            utils.cuda_architecture((7, 5))
        with pytest.raises(ValueError):
            utils.cuda_architecture((8, 5))

    def test_assertions_language_and_random_replacement(self) -> None:
        """Verify assertions, language fallback, and random replacement.

        Raises:
            AssertionError: Utility behavior changes unexpectedly.
        """
        utils.custom_assert(True, RuntimeError("unused"))

        with pytest.raises(RuntimeError, match="failed"):
            utils.custom_assert(False, RuntimeError("failed"))

        with pytest.raises(AssertionError):
            utils.custom_assert(False, None)

        with pytest.raises(TypeError):
            utils.custom_assert(False, "invalid")  # type: ignore[arg-type]

        result = utils.detect_language("Hello, how are you today?", ["en"])
        assert result["language"] == "en"
        assert result["supported"]

        result = utils.detect_language(
            "Bonjour, comment allez-vous aujourd'hui?", ["en"]
        )
        assert result["language"] == "fr"
        assert not result["supported"]

        result = utils.detect_language("", ["en"])
        assert result["probabilities"] == {"en": 1.0}

        with (
            mock.patch("celune.utils.random.random", return_value=0.0),
            mock.patch("celune.utils.random.choice", return_value="celine"),
        ):
            assert (
                utils.rng_replace("CELUNE Celune celune", ["celune"], ["celine"])
                == "CELINE Celine celine"
            )

    def test_language_detector_warning_is_deferred_until_core_initialization(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Keep utility fallback quiet until Celune explicitly starts its core."""
        monkeypatch.setattr(utils, "_LANGUAGE_DETECTOR", None)
        monkeypatch.setattr(utils, "_LANGUAGE_DETECTOR_INITIALIZED", False)
        monkeypatch.setattr(utils, "_LANGUAGE_DETECTOR_IMPORT_ERROR", None)
        monkeypatch.setattr(utils, "_LANGUAGE_DETECTOR_WARNING_EMITTED", False)

        with mock.patch(
            "builtins.__import__",
            side_effect=ModuleNotFoundError("No module named 'lingua'"),
        ):
            result = utils.detect_language("Bonjour", ["en"])

        assert result["language"] == "en"
        assert capsys.readouterr().err == ""

        utils.initialize_language_detector()
        assert "language detection is disabled" in capsys.readouterr().err

        utils.initialize_language_detector()
        assert capsys.readouterr().err == ""

    def test_discard_can_clear_attributes(self) -> None:
        """Verify ``discard`` consumes values and clears attributes.

        Raises:
            AssertionError: Discard behavior changes unexpectedly.
        """
        holder = mock.Mock()
        holder.value = "present"
        assert utils.discard("unused") is None
        assert utils.discard(holder, "value") is None
        assert cast(Optional[str], holder.value) is None

    def test_detected_ide_recognizes_supported_markers(self) -> None:
        """Verify the supported IDE environment hints."""
        with mock.patch.dict("os.environ", {"PYCHARM_HOSTED": "1"}, clear=True):
            assert utils.detected_ide() == "PyCharm"
        with mock.patch.dict("os.environ", {"TERM_PROGRAM": "vscode"}, clear=True):
            assert utils.detected_ide() == "VS Code"
        with mock.patch.dict("os.environ", {"TERM_PROGRAM": "wezterm"}, clear=True):
            assert utils.detected_ide() is None
