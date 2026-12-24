# SPDX-License-Identifier: Apache-2.0
"""GPU memory telemetry through NVML and guarded Windows PDH counters."""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from collections.abc import Callable
from typing import Optional, cast

from .typing.common import JSON, JSONSerializable

_NVML_SUCCESS = 0
_NVML_INSUFFICIENT_SIZE = 7
_NVML_VALUE_NOT_AVAILABLE = (1 << 64) - 1
_PDH_MORE_DATA = 0x800007D2
_PDH_FORMAT_LARGE = 0x00000400
_PDH_CSTATUS_VALID_DATA = 0
_PDH_CSTATUS_NEW_DATA = 1
_GPU_PROCESS_MEMORY_OBJECT = "GPU Process Memory"
_GPU_PROCESS_MEMORY_COUNTER = "Dedicated Usage"


class _NvmlMemory(ctypes.Structure):
    """Stable v1 NVML device memory structure."""

    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlProcessInfo(ctypes.Structure):
    """NVML process fields shared by the v1, v2, and v3 query functions."""

    _fields_ = [
        ("pid", ctypes.c_uint),
        ("used_gpu_memory", ctypes.c_ulonglong),
        ("gpu_instance_id", ctypes.c_uint),
        ("compute_instance_id", ctypes.c_uint),
    ]


class _PdhCounterValueUnion(ctypes.Union):
    """PDH formatted counter value union."""

    _fields_ = [
        ("long_value", ctypes.c_long),
        ("double_value", ctypes.c_double),
        ("large_value", ctypes.c_longlong),
        ("ansi_string_value", ctypes.c_char_p),
        ("wide_string_value", ctypes.c_wchar_p),
    ]


class _PdhCounterValue(ctypes.Structure):
    """PDH formatted counter result."""

    _fields_ = [
        ("status", ctypes.c_uint32),
        ("value", _PdhCounterValueUnion),
    ]


def nvml_device_memory(device_index: int = 0) -> Optional[JSON]:
    """Read device totals and compute/graphics process memory from NVML.

    NVML reports per-process memory as unavailable under WDDM. Callers may use
    :func:`windows_gpu_process_memory` for the documented Windows fallback.
    """
    library = _load_nvml_library()
    if library is None:
        return None

    init_function = getattr(library, "nvmlInit_v2", None)
    shutdown_function = getattr(library, "nvmlShutdown", None)
    count_function = getattr(library, "nvmlDeviceGetCount_v2", None)
    handle_function = getattr(library, "nvmlDeviceGetHandleByIndex_v2", None)
    memory_function = getattr(library, "nvmlDeviceGetMemoryInfo", None)
    name_function = getattr(library, "nvmlDeviceGetName", None)
    if any(
        function is None
        for function in (
            init_function,
            shutdown_function,
            count_function,
            handle_function,
            memory_function,
            name_function,
        )
    ):
        return None
    init = cast(Callable[[], int], init_function)
    shutdown = cast(Callable[[], int], shutdown_function)
    get_count = cast(Callable[..., int], count_function)
    get_handle = cast(Callable[..., int], handle_function)
    get_memory = cast(Callable[..., int], memory_function)
    get_name = cast(Callable[..., int], name_function)

    try:
        if init() != _NVML_SUCCESS:
            return None
    except (OSError, TypeError, ValueError):
        return None

    try:
        device_count = ctypes.c_uint()
        if get_count(ctypes.pointer(device_count)) != _NVML_SUCCESS:
            return None
        if device_index < 0 or device_index >= device_count.value:
            return None

        handle = ctypes.c_void_p()
        if (
            get_handle(ctypes.c_uint(device_index), ctypes.pointer(handle))
            != _NVML_SUCCESS
        ):
            return None

        memory = _NvmlMemory()
        if get_memory(handle, ctypes.pointer(memory)) != _NVML_SUCCESS:
            return None

        name_buffer = ctypes.create_string_buffer(256)
        name_result = get_name(
            handle,
            name_buffer,
            ctypes.c_uint(len(name_buffer)),
        )
        device_name = (
            name_buffer.value.decode("utf-8", errors="replace")
            if name_result == _NVML_SUCCESS
            else f"CUDA device {device_index}"
        )

        processes, process_available, process_complete = _nvml_process_memory(
            library,
            handle,
        )
        process_values: list[JSONSerializable] = [
            {
                "pid": pid,
                "used_bytes": used_bytes,
                "source": "NVML",
            }
            for pid, used_bytes in sorted(processes.items())
        ]
        return {
            "available": True,
            "provider": "NVML",
            "device_index": device_index,
            "device_count": device_count.value,
            "name": device_name,
            "total_bytes": memory.total,
            "used_bytes": memory.used,
            "free_bytes": memory.free,
            "process_accounting_available": process_available,
            "process_accounting_complete": process_complete,
            "process_accounting_device_scoped": True,
            "process_accounting_source": (
                "NVML" if process_available or processes else None
            ),
            "processes": process_values,
        }
    except (OSError, TypeError, ValueError, ctypes.ArgumentError):
        return None
    finally:
        shutdown()


def windows_gpu_process_memory() -> JSON:
    """Read Windows GPU Process Memory dedicated usage through PDH.

    The Windows-only PDH DLL is loaded at call time. Each GPU adapter instance
    is enumerated rather than inferred from a PID, and its dedicated usage is
    grouped by the PID encoded in the documented performance-counter instance.
    The counter can be inaccurate on some Windows versions, so the result is
    explicitly marked as potentially incomplete.
    """
    if sys.platform != "win32":
        return {
            "available": False,
            "source": None,
            "complete": False,
            "processes": [],
        }

    library = _load_pdh_library()
    if library is None:
        return {
            "available": False,
            "source": None,
            "complete": False,
            "processes": [],
        }

    try:
        return _read_windows_gpu_process_memory(cast(ctypes.CDLL, library))
    except (OSError, TypeError, ValueError, AttributeError, ctypes.ArgumentError):
        return {
            "available": False,
            "source": None,
            "complete": False,
            "processes": [],
        }


def _load_nvml_library() -> Optional[ctypes.CDLL]:
    """Load the platform NVML library without importing a third-party binding."""
    candidates = (
        ("nvml.dll", "nvidia-ml.dll")
        if sys.platform == "win32"
        else tuple(
            name
            for name in (ctypes.util.find_library("nvidia-ml"), "libnvidia-ml.so.1")
            if name
        )
    )
    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def _load_pdh_library() -> Optional[ctypes.CDLL]:
    """Load the Windows Performance Data Helper library on Windows only."""
    if sys.platform != "win32":
        return None
    try:
        return ctypes.CDLL("pdh.dll")
    except OSError:
        return None


def _nvml_process_memory(
    library: ctypes.CDLL,
    handle: ctypes.c_void_p,
) -> tuple[dict[int, int], bool, bool]:
    """Return supported NVML compute and graphics process allocations."""
    process_memory: dict[int, int] = {}
    complete = True
    found_query = False
    unavailable_values = False
    for query_group in ("Compute", "Graphics"):
        query = None
        for version in ("_v3", "_v2", ""):
            query = getattr(
                library,
                f"nvmlDeviceGet{query_group}RunningProcesses{version}",
                None,
            )
            if query is not None:
                break
        if query is None:
            complete = False
            continue

        found_query = True
        query.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(_NvmlProcessInfo),
        ]
        query.restype = ctypes.c_int
        supported, rows, values_available = _query_nvml_processes(query, handle)
        if not supported:
            complete = False
            continue
        if not values_available:
            complete = False
            unavailable_values = True
        for pid, used_bytes in rows.items():
            process_memory[pid] = max(process_memory.get(pid, 0), used_bytes)

    available = bool(process_memory) or (found_query and not unavailable_values)
    return process_memory, available, found_query and complete


def _query_nvml_processes(
    query: Callable[..., int],
    handle: ctypes.c_void_p,
) -> tuple[bool, dict[int, int], bool]:
    """Call one NVML process API using its documented count-and-fill pattern."""
    count = ctypes.c_uint()
    result = query(handle, ctypes.byref(count), None)
    if result == _NVML_SUCCESS and count.value == 0:
        return True, {}, True
    if result != _NVML_INSUFFICIENT_SIZE or count.value == 0:
        return False, {}, False

    rows: dict[int, int] = {}
    has_unavailable_value = False
    for _attempt in range(2):
        process_info = (_NvmlProcessInfo * count.value)()
        result = query(handle, ctypes.byref(count), process_info)
        if result == _NVML_SUCCESS:
            for entry in process_info[: count.value]:
                used_bytes = int(entry.used_gpu_memory)
                if used_bytes == _NVML_VALUE_NOT_AVAILABLE:
                    has_unavailable_value = True
                    continue
                rows[int(entry.pid)] = max(rows.get(int(entry.pid), 0), used_bytes)
            return True, rows, not has_unavailable_value
        if result != _NVML_INSUFFICIENT_SIZE:
            return False, {}, False
    return False, {}, False


def _read_windows_gpu_process_memory(library: ctypes.CDLL) -> JSON:
    """Query each enumerated GPU Process Memory counter instance with PDH."""
    open_query = getattr(library, "PdhOpenQueryW", None)
    enum_items = getattr(library, "PdhEnumObjectItemsW", None)
    add_counter = getattr(library, "PdhAddEnglishCounterW", None)
    collect = getattr(library, "PdhCollectQueryData", None)
    get_value = getattr(library, "PdhGetFormattedCounterValue", None)
    close_query = getattr(library, "PdhCloseQuery", None)
    if (
        open_query is None
        or enum_items is None
        or add_counter is None
        or collect is None
        or get_value is None
        or close_query is None
    ):
        return _unavailable_windows_process_report()

    open_query.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    open_query.restype = ctypes.c_uint32
    enum_items.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_wchar),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_wchar),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    enum_items.restype = ctypes.c_uint32
    add_counter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    add_counter.restype = ctypes.c_uint32
    collect.argtypes = [ctypes.c_void_p]
    collect.restype = ctypes.c_uint32
    get_value.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(_PdhCounterValue),
    ]
    get_value.restype = ctypes.c_uint32
    close_query.argtypes = [ctypes.c_void_p]
    close_query.restype = ctypes.c_uint32

    query_handle = ctypes.c_void_p()
    if open_query(None, 0, ctypes.pointer(query_handle)) != 0:
        return _unavailable_windows_process_report()

    try:
        instances = _enumerate_gpu_process_instances(enum_items)
        if instances is None:
            return _unavailable_windows_process_report()

        counter_handles: list[tuple[int, ctypes.c_void_p]] = []
        for instance in instances:
            pid = _gpu_process_pid(instance)
            if pid is None:
                continue
            counter_path = (
                f"\\{_GPU_PROCESS_MEMORY_OBJECT}({instance})"
                f"\\{_GPU_PROCESS_MEMORY_COUNTER}"
            )
            counter_handle = ctypes.c_void_p()
            if (
                add_counter(
                    query_handle, counter_path, 0, ctypes.pointer(counter_handle)
                )
                == 0
            ):
                counter_handles.append((pid, counter_handle))
        if not instances:
            return {
                "available": True,
                "source": "Windows GPU Process Memory counters",
                "complete": False,
                "device_scope": "all Windows GPU adapters",
                "processes": [],
            }
        if not counter_handles:
            return _unavailable_windows_process_report()
        if collect(query_handle) != 0:
            return _unavailable_windows_process_report()

        process_memory: dict[int, int] = {}
        for pid, counter_handle in counter_handles:
            counter_value = _PdhCounterValue()
            result = get_value(
                counter_handle,
                _PDH_FORMAT_LARGE,
                None,
                ctypes.pointer(counter_value),
            )
            if (
                result == 0
                and counter_value.status
                in {_PDH_CSTATUS_VALID_DATA, _PDH_CSTATUS_NEW_DATA}
                and counter_value.value.large_value >= 0
            ):
                process_memory[pid] = process_memory.get(pid, 0) + int(
                    counter_value.value.large_value
                )

        if not process_memory:
            return _unavailable_windows_process_report()
        process_rows: list[JSONSerializable] = [
            {
                "pid": pid,
                "used_bytes": used_bytes,
                "source": "Windows GPU Process Memory counters",
            }
            for pid, used_bytes in sorted(process_memory.items())
        ]
        return {
            "available": True,
            "source": "Windows GPU Process Memory counters",
            "complete": False,
            "device_scope": "all Windows GPU adapters",
            "processes": process_rows,
        }
    finally:
        close_query(query_handle)


def _enumerate_gpu_process_instances(
    enum_items: Callable[..., int],
) -> Optional[tuple[str, ...]]:
    """Enumerate GPU Process Memory instances and require Dedicated Usage."""
    counter_size = ctypes.c_uint32()
    instance_size = ctypes.c_uint32()
    result = enum_items(
        None,
        None,
        _GPU_PROCESS_MEMORY_OBJECT,
        None,
        ctypes.pointer(counter_size),
        None,
        ctypes.pointer(instance_size),
        0,
        0,
    )
    if result not in {_PDH_MORE_DATA, 0}:
        return None
    if counter_size.value == 0 or instance_size.value == 0:
        return ()

    counter_buffer = ctypes.create_unicode_buffer(counter_size.value)
    instance_buffer = ctypes.create_unicode_buffer(instance_size.value)
    result = enum_items(
        None,
        None,
        _GPU_PROCESS_MEMORY_OBJECT,
        counter_buffer,
        ctypes.pointer(counter_size),
        instance_buffer,
        ctypes.pointer(instance_size),
        0,
        0,
    )
    if result != 0:
        return None

    counter_names = _multistring(counter_buffer)
    if _GPU_PROCESS_MEMORY_COUNTER.casefold() not in {
        counter_name.casefold() for counter_name in counter_names
    }:
        return None
    return tuple(_multistring(instance_buffer))


def _multistring(buffer: ctypes.Array[ctypes.c_wchar]) -> tuple[str, ...]:
    """Return non-empty values from a Windows MULTI_SZ buffer."""
    return tuple(value for value in "".join(buffer).split("\0") if value)


def _gpu_process_pid(instance: str) -> Optional[int]:
    """Extract the PID from a Windows GPU-process counter instance name."""
    prefix, separator, remainder = instance.partition("_")
    if prefix.casefold() != "pid" or not separator:
        return None
    pid_text = remainder.partition("_")[0]
    if not pid_text.isdecimal():
        return None
    return int(pid_text)


def _unavailable_windows_process_report() -> JSON:
    """Return an explicit unavailable result for Windows process counters."""
    return {
        "available": False,
        "source": None,
        "complete": False,
        "processes": [],
    }
