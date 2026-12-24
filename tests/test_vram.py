# SPDX-License-Identifier: Apache-2.0
"""Tests for VRAM preset and backend compatibility rules."""

import os
from types import SimpleNamespace
from typing import Union
from unittest import mock

import torch
from torch import nn

from celune.typing.common import JSON, Config
from celune.constants import VRAM_BUDGETS
from celune.celune import tts_quantization_enabled
from celune.vram import (
    VRAM_PROFILES,
    VramProfile,
    backend_allowed,
    vram_profile_key,
    format_vram_bytes,
    vram_profile_fits,
    resolve_vram_preset,
    resolve_backend_name,
    validate_vram_preset,
    is_cuda_out_of_memory,
    component_memory_usage,
    cuda_total_capacity_bytes,
    runtime_vram_report,
    windows_shared_memory_capacity_bytes,
    windows_shared_memory_headroom_bytes,
)


class TestVram:
    """Test VRAM-aware backend selection."""

    def test_agent_mode_is_enabled_at_high_with_standard_persona(self) -> None:
        """Verify standard Persona agent mode fits the high preset policy."""
        config: Config = {
            "mode": "agent",
            "vram": "high",
            "persona": {"enabled": True},
        }
        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            preset = resolve_vram_preset(config)
            assert preset.tier == "high"
            assert preset.persona_quantization == "4bit"
            assert resolve_backend_name(config, "dotstts") == "dotstts"

    def test_capacity_fraction_below_tier_requirement_downgrades_preset(self) -> None:
        """Do not round fractional GiB capacity up when choosing a VRAM tier."""
        config: Config = {"vram": "high"}
        with (
            mock.patch("celune.vram.torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.vram.cuda_total_capacity_bytes",
                return_value=11 * 1024**3 + 1024**2,
            ),
            mock.patch("celune.vram.vram_profile_fits", return_value=None),
        ):
            assert resolve_vram_preset(config).tier == "medium"
            warning = validate_vram_preset(config)

        assert warning == (
            "Only 11 GiB VRAM is available. Selecting 'medium' instead of 'high'.\n"
            "This configuration is unprofiled and may not work on your hardware "
            "configuration."
        )

    def test_unprofiled_high_persona_backend_is_allowed(self) -> None:
        """Verify an unprofiled TTS combination proceeds at high VRAM."""
        config: Config = {"vram": "high", "persona": {"enabled": True}}
        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            assert resolve_backend_name(config, "mini") == "mini"
            assert resolve_backend_name(config, "qwen3") == "qwen3"
            assert resolve_backend_name(config, "dotstts") == "dotstts"
            assert resolve_backend_name(config, "voxcpm2") == "voxcpm2"
            assert backend_allowed(config, "dotstts")
            assert backend_allowed(config, "voxcpm2")
            assert resolve_vram_preset(config).allow_voxcpm2

    def test_high_tier_allows_heavy_unprofiled_tts_without_persona(self) -> None:
        """Verify high-tier heavy TTS backends remain available without Persona."""
        config: Config = {"vram": "high", "persona": {"enabled": False}}
        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            assert resolve_backend_name(config, "dotstts") == "dotstts"
            assert resolve_backend_name(config, "voxcpm2") == "voxcpm2"
            assert backend_allowed(config, "dotstts")
            assert backend_allowed(config, "voxcpm2")
            assert resolve_vram_preset(config).allow_voxcpm2

    def test_xhigh_persona_allows_heavy_tts_backends(self) -> None:
        """Verify xhigh-tier Persona sessions allow the other TTS backends."""
        config: Config = {"vram": "xhigh", "persona": {"enabled": True}}
        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            assert resolve_backend_name(config, "dotstts") == "dotstts"
            assert resolve_backend_name(config, "voxcpm2") == "voxcpm2"
            assert backend_allowed(config, "dotstts")
            assert backend_allowed(config, "voxcpm2")

    def test_component_usage_reports_cpu_storage_and_device(self) -> None:
        """Verify component accounting reports CPU storage and its device."""
        report = component_memory_usage("test", nn.Linear(4, 4, dtype=torch.float32))

        assert report["loaded"] is True
        assert report["device"] == "cpu"
        assert report["allocated_bytes"] == 80
        assert report["reserved_bytes"] == 80
        assert report["peak_allocated_bytes"] == 80
        assert report["tensor_count"] == 2

    def test_native_model_memory_report_preserves_unmeasured_status(self) -> None:
        """Do not present native CUDA allocations as zero PyTorch memory."""

        class NativeModel:
            """Expose a native allocator report to the accounting helper."""

            @staticmethod
            def component_vram_report(
                name: str,
            ) -> dict[str, Union[bool, int, str]]:
                """Return deliberately unmeasured native allocation data."""
                return {
                    "name": name,
                    "loaded": True,
                    "available": False,
                    "device": "CUDA (native allocator)",
                    "allocated_bytes": 0,
                    "reserved_bytes": 0,
                    "peak_allocated_bytes": 0,
                    "tensor_count": 0,
                }

        report = component_memory_usage("speech/whisper", NativeModel())

        assert report["loaded"] is True
        assert report["available"] is False
        assert report["device"] == "CUDA (native allocator)"

    def test_runtime_report_covers_all_vpipe_slots_and_child_processes(self) -> None:
        """Keep device process accounting separate from allocator totals."""
        gibibyte = 1024**3
        backend_specs = (
            ("tts", "qwen3", 210, 128 * 1024**2, gibibyte),
            ("vc", "seedvc", 211, 256 * 1024**2, gibibyte // 2),
            ("singing", "soulxsinger", 212, 512 * 1024**2, gibibyte // 2),
        )
        slots: dict[str, object] = {}
        for slot_name, (
            kind,
            backend_name,
            process_id,
            allocated,
            process_bytes,
        ) in zip(
            ("left", "middle", "right"),
            backend_specs,
            strict=True,
        ):
            backend = SimpleNamespace(name=backend_name)

            def worker_report(
                backend_name: str = backend_name,
                process_id: int = process_id,
                allocated: int = allocated,
                process_bytes: int = process_bytes,
            ) -> JSON:
                return {
                    "component": {
                        "name": backend_name,
                        "loaded": True,
                        "available": True,
                        "device": "cuda:0",
                        "allocated_bytes": allocated,
                        "reserved_bytes": allocated,
                        "peak_allocated_bytes": allocated,
                        "tensor_count": 1,
                    },
                    "process_scope": "worker",
                    "process_id": process_id,
                    "process_available": True,
                    "process_allocated_bytes": process_bytes,
                    "process_reserved_bytes": process_bytes * 2,
                    "process_peak_allocated_bytes": process_bytes * 3,
                }

            backend.vram_report = worker_report
            slots[slot_name] = SimpleNamespace(kind=kind, backend=backend)

        llama_pid = 213
        whisper = type("WhisperModel", (), {})()
        whisper.component_vram_report = lambda _name: {
            "name": "speech/whisper",
            "loaded": True,
            "available": False,
            "device": "CUDA (native allocator)",
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "peak_allocated_bytes": 0,
            "tensor_count": 0,
        }
        runtime = SimpleNamespace(
            backend_pipe=SimpleNamespace(**slots),
            vision=SimpleNamespace(
                runtime=SimpleNamespace(
                    backend=SimpleNamespace(model=None),
                    _gguf_runtime=SimpleNamespace(
                        _process=SimpleNamespace(pid=llama_pid, poll=lambda: None)
                    ),
                )
            ),
            llm=None,
            agent_needle_selector=None,
        )
        main_pid = os.getpid()
        driver_processes = [
            {"pid": main_pid, "used_bytes": gibibyte, "source": "NVML"},
            {"pid": 210, "used_bytes": gibibyte, "source": "NVML"},
            {"pid": 211, "used_bytes": gibibyte // 2, "source": "NVML"},
            {"pid": 212, "used_bytes": gibibyte // 2, "source": "NVML"},
            {"pid": llama_pid, "used_bytes": gibibyte // 2, "source": "NVML"},
            {"pid": 214, "used_bytes": gibibyte // 2, "source": "NVML"},
            {"pid": 700, "used_bytes": gibibyte, "source": "NVML"},
        ]
        device_report = {
            "available": True,
            "provider": "NVML",
            "device_count": 1,
            "name": "Mock GPU",
            "total_bytes": 16 * gibibyte,
            "used_bytes": 5 * gibibyte,
            "free_bytes": 11 * gibibyte,
            "process_accounting_available": True,
            "process_accounting_complete": True,
            "process_accounting_device_scoped": True,
            "process_accounting_source": "NVML",
            "processes": driver_processes,
        }

        def label_descendant_processes(labels: dict[int, str]) -> None:
            labels[214] = "Celune worker (whisper worker)"

        with (
            mock.patch("celune.vram.sys.platform", "linux"),
            mock.patch(
                "celune.vram.cuda_process_memory",
                return_value={
                    "available": True,
                    "allocated_bytes": 64 * 1024**2,
                    "reserved_bytes": 128 * 1024**2,
                    "peak_allocated_bytes": 256 * 1024**2,
                    "device_count": 1,
                },
            ),
            mock.patch("celune.vram.nvml_device_memory", return_value=device_report),
            mock.patch(
                "celune.vram._add_descendant_process_labels",
                side_effect=label_descendant_processes,
            ),
        ):
            report = runtime_vram_report(runtime, {"speech/whisper": whisper})

        assert report["device_used_bytes"] == 5 * gibibyte
        assert report["engine_used_bytes"] == 4 * gibibyte
        assert report["other_or_unattributed_bytes"] == gibibyte
        assert report["allocatable_bytes"] == 9 * gibibyte
        assert report["allocated_bytes"] == 64 * 1024**2 + 2 * 1024**3
        components = report["components"]
        assert isinstance(components, list)
        assert [item["name"] for item in components if isinstance(item, dict)] == [
            "tts/left:qwen3",
            "vc/middle:seedvc",
            "singing/right:soulxsinger",
            "speech/whisper",
        ]
        last_component = components[-1]
        assert isinstance(last_component, dict)
        assert last_component["available"] is False
        processes = report["processes"]
        assert isinstance(processes, list)
        process_names = {
            item["pid"]: item["name"] for item in processes if isinstance(item, dict)
        }
        assert process_names[main_pid] == "Celune main process"
        assert process_names[210] == "left tts (qwen3)"
        assert process_names[211] == "middle vc (seedvc)"
        assert process_names[212] == "right singing (soulxsinger)"
        assert process_names[llama_pid] == "Persona llama.cpp"
        assert process_names[214] == "Celune worker (whisper worker)"

    def test_runtime_report_uses_windows_counter_fallback_without_changing_policy(
        self,
    ) -> None:
        """Use WDDM process counters while keeping the existing reserve policy."""
        gibibyte = 1024**3
        device_report = {
            "available": True,
            "provider": "NVML",
            "device_count": 1,
            "name": "Mock WDDM GPU",
            "total_bytes": 12 * gibibyte,
            "used_bytes": 4 * gibibyte,
            "free_bytes": 8 * gibibyte,
            "process_accounting_available": False,
            "process_accounting_complete": False,
            "process_accounting_source": None,
            "processes": [],
        }
        process_id = os.getpid()
        windows_report = {
            "available": True,
            "source": "Windows GPU Process Memory counters",
            "complete": False,
            "device_scope": "all Windows GPU adapters",
            "processes": [
                {
                    "pid": process_id,
                    "used_bytes": 3 * gibibyte,
                    "source": "Windows GPU Process Memory counters",
                }
            ],
        }
        with (
            mock.patch("celune.vram.sys.platform", "win32"),
            mock.patch(
                "celune.vram.cuda_process_memory",
                return_value={
                    "available": False,
                    "allocated_bytes": 0,
                    "reserved_bytes": 0,
                    "peak_allocated_bytes": 0,
                    "device_count": 0,
                },
            ),
            mock.patch("celune.vram.nvml_device_memory", return_value=device_report),
            mock.patch(
                "celune.vram.windows_gpu_process_memory", return_value=windows_report
            ),
            mock.patch(
                "celune.vram.windows_shared_memory_headroom_bytes",
                return_value=2 * gibibyte,
            ),
            mock.patch("celune.vram._add_descendant_process_labels"),
        ):
            report = runtime_vram_report(SimpleNamespace())

        assert report["device_source"] == "NVML"
        assert report["process_accounting_source"] == (
            "Windows GPU Process Memory counters (all Windows GPU adapters)"
        )
        assert report["engine_used_bytes"] is None
        assert report["engine_process_used_bytes"] == 3 * gibibyte
        assert report["other_or_unattributed_bytes"] is None
        assert report["protected_reserve_bytes"] == 0
        assert report["shared_headroom_bytes"] == 2 * gibibyte
        assert report["allocatable_bytes"] == 10 * gibibyte

    def test_runtime_report_keeps_unavailable_telemetry_unknown(self) -> None:
        """Do not turn unavailable device and allocator queries into zero bytes."""
        with (
            mock.patch("celune.vram.sys.platform", "linux"),
            mock.patch(
                "celune.vram.cuda_process_memory",
                return_value={
                    "available": False,
                    "allocated_bytes": 0,
                    "reserved_bytes": 0,
                    "peak_allocated_bytes": 0,
                    "device_count": 0,
                },
            ),
            mock.patch("celune.vram.nvml_device_memory", return_value=None),
            mock.patch("celune.vram._torch_device_memory", return_value=None),
            mock.patch("celune.vram._add_descendant_process_labels"),
        ):
            report = runtime_vram_report(SimpleNamespace())

        assert report["available"] is False
        assert report["device_total_bytes"] is None
        assert report["device_used_bytes"] is None
        assert report["device_free_bytes"] is None
        assert report["allocator_available"] is False
        assert report["allocated_bytes"] is None
        assert report["reserved_bytes"] is None
        assert report["peak_allocated_bytes"] is None

    def test_format_vram_bytes_uses_binary_units(self) -> None:
        """Verify the diagnostic formatter keeps byte units readable."""
        assert format_vram_bytes(0) == "0 B"
        assert format_vram_bytes(1024**3) == "1.00 GiB"

    def test_tts_quantization_defaults_on_for_ming3_package_selection(self) -> None:
        """Verify Ming3 follows the TTS quantization setting for package selection."""
        with mock.patch(
            "celune.config.env_bool",
            side_effect=lambda _name, fallback=False: fallback,
        ):
            assert tts_quantization_enabled(None, "qwen3")
            assert tts_quantization_enabled(None, "ming3")
            assert not tts_quantization_enabled({"quantize": False}, "qwen3")
            assert not tts_quantization_enabled({"quantize": False}, "ming3")

    def test_cuda_oom_classifier_accepts_worker_wrapped_errors(self) -> None:
        """Verify local and CEDTS-wrapped CUDA OOM errors are recognized."""
        assert is_cuda_out_of_memory(torch.cuda.OutOfMemoryError("CUDA OOM"))
        assert is_cuda_out_of_memory(
            RuntimeError("backend_worker_error: CUDA error: out of memory")
        )
        assert not is_cuda_out_of_memory(RuntimeError("invalid CUDA device index"))

    def test_presets_reserve_two_gib_and_unprofiled_is_warning_only(self) -> None:
        """Verify each preset preserves system headroom without rejecting unknown profiles."""
        config: Config = {"vram": "high", "backend": "voxcpm2"}
        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            assert validate_vram_preset(config) == (
                "This configuration is unprofiled and may not work on your hardware configuration."
            )
            assert VRAM_BUDGETS == {
                "low": 4,
                "medium": 6,
                "high": 10,
                "xhigh": 14,
            }

    def test_windows_shared_capacity_is_stable_and_headroom_keeps_reserve(self) -> None:
        """Separate Windows shared capacity from live system-memory headroom."""
        system_total = 32 * 1024**3
        with (
            mock.patch("celune.vram.sys.platform", "win32"),
            mock.patch(
                "celune.vram.psutil.virtual_memory",
                return_value=mock.Mock(total=system_total, available=4 * 1024**3),
            ),
            mock.patch(
                "celune.vram.torch.cuda.mem_get_info",
                return_value=(1024**3, 12 * 1024**3),
            ),
        ):
            assert windows_shared_memory_capacity_bytes() == 16 * 1024**3
            assert windows_shared_memory_headroom_bytes() == 2 * 1024**3
            assert cuda_total_capacity_bytes() == 28 * 1024**3

        with (
            mock.patch("celune.vram.sys.platform", "win32"),
            mock.patch(
                "celune.vram.psutil.virtual_memory",
                return_value=mock.Mock(total=64 * 1024**3),
            ),
        ):
            assert windows_shared_memory_capacity_bytes() == 48 * 1024**3

        with (
            mock.patch("celune.vram.sys.platform", "win32"),
            mock.patch(
                "celune.vram.psutil.virtual_memory",
                return_value=mock.Mock(total=system_total, available=1024**3),
            ),
        ):
            assert windows_shared_memory_headroom_bytes() == 0

        with mock.patch("celune.vram.sys.platform", "linux"):
            assert windows_shared_memory_capacity_bytes() == 0
            assert windows_shared_memory_headroom_bytes() == 0

    def test_windows_profile_headroom_combines_dedicated_and_shared_free_memory(
        self,
    ) -> None:
        """Use current shared headroom once without subtracting the reserve twice."""
        config: Config = {"vram": "high", "backend": "qwen3"}
        with (
            mock.patch("celune.vram.sys.platform", "win32"),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.vram.torch.cuda.get_device_name", return_value="test GPU"
            ),
            mock.patch(
                "celune.vram.torch.cuda.get_device_capability", return_value=(8, 9)
            ),
            mock.patch(
                "celune.vram.cuda_total_capacity_bytes", return_value=12 * 1024**3
            ),
        ):
            key = vram_profile_key(config)
        profile = VramProfile(
            gpu_name=key[0],
            configuration=key,
            model_revision="persona-revision",
            tts_revision="tts-revision",
            dtype="bfloat16",
            quantization="int8",
            components=("tts",),
            context_size=2048,
            load_peak_bytes=10 * 1024**3,
            warmup_peak_bytes=10 * 1024**3,
            inference_peak_bytes=10 * 1024**3,
        )
        with (
            mock.patch.dict(VRAM_PROFILES, {key: profile}),
            mock.patch("celune.vram.sys.platform", "win32"),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.vram.torch.cuda.get_device_name", return_value="test GPU"
            ),
            mock.patch(
                "celune.vram.torch.cuda.get_device_capability", return_value=(8, 9)
            ),
            mock.patch(
                "celune.vram.cuda_total_capacity_bytes", return_value=12 * 1024**3
            ),
            mock.patch(
                "celune.vram.torch.cuda.mem_get_info",
                return_value=(1024**3, 12 * 1024**3),
            ),
            mock.patch("celune.vram.torch.cuda.memory_allocated", return_value=0),
            mock.patch(
                "celune.vram.windows_shared_memory_headroom_bytes",
                return_value=10 * 1024**3,
            ),
        ):
            assert vram_profile_fits(config) is True

    def test_measured_profiles_match_model_identity_and_leave_agent_unprofiled(
        self,
    ) -> None:
        """Match measured revisions exactly while keeping agent mode unprofiled."""
        whisper_revision = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
        persona_config: Config = {
            "enabled": True,
            "model_id": "huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated",
            "context_size": 2048,
            "speech_model_id": "openai/whisper-large-v3-turbo",
        }
        config: Config = {
            "mode": "converse",
            "vram": "high",
            "backend": "qwen3",
            "quantize": True,
            "use_normalizer": False,
            "persona": persona_config,
        }
        with (
            mock.patch("celune.vram.sys.platform", "win32"),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.vram.torch.cuda.get_device_name",
                return_value="NVIDIA GeForce RTX 5070",
            ),
            mock.patch(
                "celune.vram.torch.cuda.get_device_capability", return_value=(8, 9)
            ),
            mock.patch(
                "celune.vram.cuda_total_capacity_bytes", return_value=28 * 1024**3
            ),
            mock.patch.dict("celune.vram.os.environ", {"CELUNE_TTS_QUANTIZE": "true"}),
        ):
            key = vram_profile_key(config)
            assert "tts-kv:True" in key
            assert key not in VRAM_PROFILES

            persona_config["quantize_kv_cache"] = True
            config["quantize_kv_cache"] = False
            native_cache_key = vram_profile_key(config)
            assert native_cache_key in VRAM_PROFILES
            assert native_cache_key[23] == "whisper-id:openai/whisper-large-v3-turbo"
            assert native_cache_key[24] == f"whisper-revision:{whisper_revision}"

            persona_config["speech_model_id"] = "openai/whisper-small"
            custom_whisper_key = vram_profile_key(config)
            assert custom_whisper_key not in VRAM_PROFILES

            agent_config = dict(config)
            agent_config["mode"] = "agent"
            audition_agent_config = dict(agent_config)
            audition_agent_config["mode"] = "audition"
            audition_agent_config["audition"] = {"return_mode": "agent"}
            with mock.patch("celune.vram.agent_vram_compatible", return_value=True):
                agent_key = vram_profile_key(agent_config)
                audition_agent_key = vram_profile_key(audition_agent_config)
            assert agent_key == audition_agent_key
            assert agent_key[-1].startswith("needle-revision:")
            assert agent_key not in VRAM_PROFILES

    def test_confirmed_profile_fits_only_when_reserve_remains_free(self) -> None:
        """Verify a confirmed combination must fit preset and live GPU budgets."""
        config: Config = {"vram": "high", "backend": "qwen3"}
        with (
            mock.patch("celune.vram.sys.platform", "linux"),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.vram.torch.cuda.get_device_name", return_value="test GPU"
            ),
            mock.patch(
                "celune.vram.torch.cuda.get_device_capability", return_value=(8, 9)
            ),
            mock.patch(
                "celune.vram.torch.cuda.mem_get_info",
                return_value=(12 * 1024**3, 12 * 1024**3),
            ),
        ):
            key = vram_profile_key(config)
        profile = VramProfile(
            gpu_name=key[0],
            configuration=key,
            model_revision="persona-revision",
            tts_revision="tts-revision",
            dtype="bfloat16",
            quantization="int8",
            components=("tts",),
            context_size=2048,
            load_peak_bytes=7 * 1024**3,
            warmup_peak_bytes=8 * 1024**3,
            inference_peak_bytes=9 * 1024**3,
        )
        with (
            mock.patch.dict(VRAM_PROFILES, {key: profile}),
            mock.patch("celune.vram.sys.platform", "linux"),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=True),
            mock.patch(
                "celune.vram.torch.cuda.get_device_name", return_value="test GPU"
            ),
            mock.patch(
                "celune.vram.torch.cuda.get_device_capability", return_value=(8, 9)
            ),
            mock.patch(
                "celune.vram.torch.cuda.mem_get_info",
                return_value=(12 * 1024**3, 12 * 1024**3),
            ),
            mock.patch("celune.vram.torch.cuda.memory_allocated", return_value=0),
        ):
            assert vram_profile_fits(config) is True
            assert validate_vram_preset(config) is None

        with (
            mock.patch.dict(VRAM_PROFILES, {key: profile}),
            mock.patch("celune.vram.sys.platform", "linux"),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=True),
            mock.patch("celune.vram.torch.cuda.get_device_name", return_value=key[0]),
            mock.patch(
                "celune.vram.torch.cuda.get_device_capability", return_value=(8, 9)
            ),
            mock.patch(
                "celune.vram.torch.cuda.mem_get_info",
                return_value=(10 * 1024**3, 12 * 1024**3),
            ),
            mock.patch("celune.vram.torch.cuda.memory_allocated", return_value=0),
        ):
            assert vram_profile_fits(config) is False

    def test_confirmed_profile_over_budget_is_rejected(self) -> None:
        """Verify a measured peak above the preset budget is known-incompatible."""
        config: Config = {"vram": "high", "backend": "qwen3"}
        with mock.patch("celune.vram.torch.cuda.is_available", return_value=False):
            key = vram_profile_key(config)
        profile = VramProfile(
            gpu_name=key[0],
            configuration=key,
            model_revision="persona-revision",
            tts_revision="tts-revision",
            dtype="bfloat16",
            quantization="int8",
            components=("tts",),
            context_size=2048,
            load_peak_bytes=11 * 1024**3,
            warmup_peak_bytes=10 * 1024**3,
            inference_peak_bytes=9 * 1024**3,
        )
        with (
            mock.patch.dict(VRAM_PROFILES, {key: profile}),
            mock.patch("celune.vram.torch.cuda.is_available", return_value=False),
        ):
            assert vram_profile_fits(config) is False
            assert validate_vram_preset(config) is not None
