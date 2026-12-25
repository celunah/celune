# SPDX-License-Identifier: Apache-2.0
"""Tests for guarded GPU telemetry providers."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Optional, cast
from unittest import mock

from celune import gpu


class _FakeFunction:
    """Callable test stand-in for a dynamically loaded native function."""

    def __init__(self, callback: Callable[..., int]) -> None:
        self.callback = callback
        self.argtypes: list[object] = []
        self.restype: object = ctypes.c_int
        self.calls = 0

    def __call__(self, *arguments: object) -> int:
        """Forward one native-style invocation to the test callback."""
        self.calls += 1
        return self.callback(*arguments)


def _pointer_value(pointer: ctypes._Pointer[ctypes.c_uint32], value: int) -> None:
    """Write a 32-bit scalar through a ctypes pointer from the provider."""
    ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint32)).contents.value = value


def _nvml_library(*, wddm_process_values: bool = False) -> object:
    """Build a fake NVML library with one device and one compute process."""
    library = type("FakeNvmlLibrary", (), {})()
    library.nvmlInit_v2 = _FakeFunction(lambda: 0)
    library.nvmlShutdown = _FakeFunction(lambda: 0)

    def device_count(output: ctypes._Pointer[ctypes.c_uint32]) -> int:
        _pointer_value(output, 1)
        return 0

    def device_handle(
        _index: object,
        output: ctypes._Pointer[ctypes.c_void_p],
    ) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p)).contents.value = 123
        return 0

    # noinspection PyProtectedMember
    def device_memory(
        _handle: object,
        output: ctypes._Pointer[gpu._NvmlMemory],
    ) -> int:
        memory = ctypes.cast(output, ctypes.POINTER(gpu._NvmlMemory)).contents
        memory.total = 16 * 1024**3
        memory.used = 5 * 1024**3
        memory.free = 11 * 1024**3
        return 0

    def device_name(
        _handle: object,
        output: ctypes.Array[ctypes.c_char],
        _size: object,
    ) -> int:
        ctypes.memmove(output, b"Mock NVIDIA GPU" + bytes((0,)), 16)
        return 0

    # noinspection PyProtectedMember
    def compute_processes(
        _handle: object,
        count_pointer: ctypes._Pointer[ctypes.c_uint32],
        process_rows: Optional[ctypes._Pointer[gpu._NvmlProcessInfo]],
    ) -> int:
        count = ctypes.cast(count_pointer, ctypes.POINTER(ctypes.c_uint))
        if process_rows is None:
            count.contents.value = 1
            return gpu._NVML_INSUFFICIENT_SIZE
        rows = ctypes.cast(process_rows, ctypes.POINTER(gpu._NvmlProcessInfo))
        rows[0].pid = 4242
        rows[0].used_gpu_memory = (
            gpu._NVML_VALUE_NOT_AVAILABLE if wddm_process_values else 2 * 1024**3
        )
        count.contents.value = 1
        return 0

    # noinspection PyProtectedMember
    def no_graphics_processes(
        _handle: object,
        count_pointer: ctypes._Pointer[ctypes.c_uint32],
        process_rows: Optional[ctypes._Pointer[gpu._NvmlProcessInfo]],
    ) -> int:
        _pointer_value(count_pointer, 0)
        assert process_rows is None
        return 0

    library.nvmlDeviceGetCount_v2 = _FakeFunction(device_count)
    library.nvmlDeviceGetHandleByIndex_v2 = _FakeFunction(device_handle)
    library.nvmlDeviceGetMemoryInfo = _FakeFunction(device_memory)
    library.nvmlDeviceGetName = _FakeFunction(device_name)
    library.nvmlDeviceGetComputeRunningProcesses_v3 = _FakeFunction(compute_processes)
    library.nvmlDeviceGetGraphicsRunningProcesses_v3 = _FakeFunction(
        no_graphics_processes
    )
    return library


class _FakePdhLibrary:
    """Mock PDH query exposing two instances for one process and one other PID."""

    def __init__(self) -> None:
        self.counter_values: dict[int, int] = {}
        self.counter_paths: list[str] = []
        self._next_handle = 10
        self.PdhOpenQueryW = _FakeFunction(self._open_query)
        self.PdhEnumObjectItemsW = _FakeFunction(self._enumerate_items)
        self.PdhAddEnglishCounterW = _FakeFunction(self._add_counter)
        self.PdhCollectQueryData = _FakeFunction(lambda _query: 0)
        self.PdhGetFormattedCounterValue = _FakeFunction(self._get_counter_value)
        self.PdhCloseQuery = _FakeFunction(lambda _query: 0)

    @staticmethod
    def _open_query(
        _source: object,
        _user_data: object,
        output: ctypes._Pointer[ctypes.c_void_p],
    ) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p)).contents.value = 1
        return 0

    # noinspection PyProtectedMember
    @staticmethod
    def _enumerate_items(
        _source: object,
        _machine: object,
        _object: object,
        counter_buffer: Optional[ctypes.Array[ctypes.c_wchar]],
        counter_size: ctypes._Pointer[ctypes.c_uint32],
        instance_buffer: Optional[ctypes.Array[ctypes.c_wchar]],
        instance_size: ctypes._Pointer[ctypes.c_uint32],
        _detail: object,
        _flags: object,
    ) -> int:
        counters = "Dedicated Usage\0\0"
        instances = (
            "pid_4242_luid_0x0_0x0_phys_0\0"
            "pid_4242_luid_0x0_0x0_phys_1\0"
            "pid_7000_luid_0x0_0x0_phys_0\0\0"
        )
        if counter_buffer is None or instance_buffer is None:
            _pointer_value(counter_size, len(counters))
            _pointer_value(instance_size, len(instances))
            return gpu._PDH_MORE_DATA
        for buffer, value in ((counter_buffer, counters), (instance_buffer, instances)):
            target = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_wchar))
            for index, character in enumerate(value):
                target[index] = character
        return 0

    def _add_counter(
        self,
        _query: object,
        path: str,
        _user_data: object,
        output: ctypes._Pointer[ctypes.c_void_p],
    ) -> int:
        self.counter_paths.append(path)
        handle = self._next_handle
        self._next_handle += 1
        self.counter_values[handle] = (
            700 * 1024**2
            if "phys_0" in path and "pid_7000" in path
            else 300 * 1024**2
            if "phys_1" in path
            else 500 * 1024**2
        )
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p)).contents.value = handle
        return 0

    # noinspection PyProtectedMember
    def _get_counter_value(
        self,
        handle: ctypes.c_void_p,
        _format: object,
        _type: object,
        output: ctypes._Pointer[gpu._PdhCounterValue],
    ) -> int:
        value = ctypes.cast(output, ctypes.POINTER(gpu._PdhCounterValue)).contents
        value.status = gpu._PDH_CSTATUS_VALID_DATA
        value.value.large_value = self.counter_values[handle.value or 0]
        return 0


def test_nvml_reports_device_and_compute_process_memory() -> None:
    """Use NVML device totals and process rows rather than allocator estimates."""
    library = _nvml_library()
    with mock.patch.object(
        gpu, "_load_nvml_library", return_value=cast(ctypes.CDLL, library)
    ):
        report = gpu.nvml_device_memory()

    assert report is not None
    assert report["provider"] == "NVML"
    assert report["name"] == "Mock NVIDIA GPU"
    assert report["total_bytes"] == 16 * 1024**3
    assert report["used_bytes"] == 5 * 1024**3
    assert report["process_accounting_available"] is True
    assert report["processes"] == [
        {"pid": 4242, "used_bytes": 2 * 1024**3, "source": "NVML"}
    ]
    shutdown = getattr(library, "nvmlShutdown", None)
    assert isinstance(shutdown, _FakeFunction)
    assert shutdown.calls == 1


def test_nvml_marks_wddm_process_memory_unavailable() -> None:
    """Do not turn NVML's WDDM sentinel into a zero-byte process allocation."""
    library = _nvml_library(wddm_process_values=True)
    with mock.patch.object(
        gpu, "_load_nvml_library", return_value=cast(ctypes.CDLL, library)
    ):
        report = gpu.nvml_device_memory()

    assert report is not None
    assert report["used_bytes"] == 5 * 1024**3
    assert report["process_accounting_available"] is False
    assert report["processes"] == []


def test_windows_pdh_process_memory_fallback_aggregates_gpu_instances() -> None:
    """Aggregate documented GPU Process Memory counter instances by PID."""
    library = _FakePdhLibrary()
    with (
        mock.patch.object(gpu.sys, "platform", "win32"),
        mock.patch.object(
            gpu, "_load_pdh_library", return_value=cast(ctypes.CDLL, library)
        ),
    ):
        report = gpu.windows_gpu_process_memory()

    rows = report["processes"]
    assert report["available"] is True
    assert report["source"] == "Windows GPU Process Memory counters"
    assert report["complete"] is False
    assert rows == [
        {
            "pid": 4242,
            "used_bytes": 800 * 1024**2,
            "source": "Windows GPU Process Memory counters",
        },
        {
            "pid": 7000,
            "used_bytes": 700 * 1024**2,
            "source": "Windows GPU Process Memory counters",
        },
    ]
    assert len(library.counter_paths) == 3


def test_windows_pdh_provider_is_not_loaded_on_linux() -> None:
    """Keep Windows PDH imports and calls out of Linux execution."""
    with (
        mock.patch.object(gpu.sys, "platform", "linux"),
        mock.patch.object(gpu, "_load_pdh_library") as load_library,
    ):
        report = gpu.windows_gpu_process_memory()

    assert report["available"] is False
    load_library.assert_not_called()
