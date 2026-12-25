# SPDX-License-Identifier: Apache-2.0
"""Local process-control requests for graceful Celune lifecycle actions."""

import os
import sys
import ctypes
import signal
import logging
import threading
from collections.abc import Callable
from typing import Literal, Optional, cast

LifecycleAction = Literal["shutdown", "restart"]

_LOGGER = logging.getLogger(__name__)
_EVENT_ACCESS_MODIFY_STATE = 0x0002
_WAIT_OBJECT_0 = 0
_WAIT_FAILED = 0xFFFFFFFF
_INFINITE = 0xFFFFFFFF
_ERROR_ALREADY_EXISTS = 183
_SDDL_REVISION_1 = 1


class _SecurityAttributes(ctypes.Structure):
    """Win32 security attributes used to restrict named-event access."""

    _fields_ = (
        ("length", ctypes.c_ulong),
        ("security_descriptor", ctypes.c_void_p),
        ("inherit_handle", ctypes.c_int),
    )


def _windows_libraries() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Load Win32 libraries lazily so other platforms can import this module."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise OSError("Error: Windows process control is unavailable")
    return cast(ctypes.CDLL, windll.kernel32), cast(ctypes.CDLL, windll.advapi32)


def _last_windows_error() -> int:
    """Return the last Win32 error without importing Windows-only ctypes APIs."""
    kernel32, _advapi32 = _windows_libraries()
    get_last_error = kernel32.GetLastError
    get_last_error.argtypes = ()
    get_last_error.restype = ctypes.c_ulong
    return int(get_last_error())


def _event_name(pid: int, creation_time: float, action: LifecycleAction) -> str:
    """Build a session-local event name unique to one process instance."""
    instance_id = int(creation_time * 1_000_000)
    return f"Local\\celune.lifecycle.v1.{pid}.{instance_id}.{action}"


def _process_creation_time(pid: int) -> float:
    """Read a target process start time for its Windows event namespace."""
    import psutil

    try:
        return psutil.Process(pid).create_time()
    except psutil.NoSuchProcess as exc:
        raise ProcessLookupError(f"Error: process {pid} does not exist") from exc
    except psutil.AccessDenied as exc:
        raise PermissionError(f"Error: cannot inspect process {pid}") from exc


def _security_attributes() -> tuple[_SecurityAttributes, ctypes.c_void_p, ctypes.CDLL]:
    """Create an owner-only DACL for a named event."""
    kernel32, advapi32 = _windows_libraries()
    convert_descriptor = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert_descriptor.argtypes = (
        ctypes.c_wchar_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_ulong),
    )
    convert_descriptor.restype = ctypes.c_int

    descriptor = ctypes.c_void_p()
    if not convert_descriptor(
        "D:P(A;;GA;;;OW)",
        _SDDL_REVISION_1,
        ctypes.byref(descriptor),
        None,
    ):
        error_code = _last_windows_error()
        raise OSError(
            error_code, f"Error: cannot create event access rules ({error_code})"
        )

    attributes = _SecurityAttributes(
        ctypes.sizeof(_SecurityAttributes),
        descriptor,
        False,
    )
    return attributes, descriptor, kernel32


def _create_event(name: Optional[str], *, restrict_access: bool = False) -> int:
    """Create a Win32 event and return its native handle."""
    kernel32, _advapi32 = _windows_libraries()
    create_event = kernel32.CreateEventW
    create_event.argtypes = (
        ctypes.POINTER(_SecurityAttributes),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_wchar_p,
    )
    create_event.restype = ctypes.c_void_p

    attributes: Optional[_SecurityAttributes] = None
    descriptor = ctypes.c_void_p()
    security_library: Optional[ctypes.CDLL] = None
    if restrict_access:
        attributes, descriptor, security_library = _security_attributes()

    try:
        set_last_error = kernel32.SetLastError
        set_last_error.argtypes = (ctypes.c_ulong,)
        set_last_error.restype = None
        set_last_error(0)
        handle = create_event(
            ctypes.byref(attributes) if attributes is not None else None,
            False,
            False,
            name,
        )
        error_code = _last_windows_error()
        if not handle:
            raise OSError(
                error_code, f"Error: cannot create process-control event ({error_code})"
            )
        if name is not None and error_code == _ERROR_ALREADY_EXISTS:
            _close_handle(int(handle))
            raise FileExistsError("Error: process-control event name is already in use")
        return int(handle)
    finally:
        if descriptor.value and security_library is not None:
            local_free = security_library.LocalFree
            local_free.argtypes = (ctypes.c_void_p,)
            local_free.restype = ctypes.c_void_p
            local_free(descriptor)


def _close_handle(handle: int) -> None:
    """Close a native event handle."""
    kernel32, _advapi32 = _windows_libraries()
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (ctypes.c_void_p,)
    close_handle.restype = ctypes.c_int
    if not close_handle(ctypes.c_void_p(handle)):
        error_code = _last_windows_error()
        raise OSError(
            error_code, f"Error: cannot close process-control event ({error_code})"
        )


def _set_event(handle: int) -> None:
    """Signal a native event handle."""
    kernel32, _advapi32 = _windows_libraries()
    set_event = kernel32.SetEvent
    set_event.argtypes = (ctypes.c_void_p,)
    set_event.restype = ctypes.c_int
    if not set_event(ctypes.c_void_p(handle)):
        error_code = _last_windows_error()
        raise OSError(
            error_code, f"Error: cannot signal process-control event ({error_code})"
        )


def send_process_control(pid: int, action: LifecycleAction) -> None:
    """Request a graceful shutdown or restart of a Celune process.

    Args:
        pid: Process ID of the Celune instance to control.
        action: Either ``"shutdown"`` or ``"restart"``.

    Raises:
        OSError: If the target process or its control event cannot be reached.
        ValueError: If the PID or action is invalid.
    """
    if isinstance(pid, bool) or pid <= 0:
        raise ValueError("Error: process ID must be a positive integer")
    if action not in {"shutdown", "restart"}:
        raise ValueError("Error: lifecycle action must be shutdown or restart")

    if sys.platform == "win32":
        creation_time = _process_creation_time(pid)
        name = _event_name(pid, creation_time, action)
        kernel32, _advapi32 = _windows_libraries()
        open_event = kernel32.OpenEventW
        open_event.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_wchar_p)
        open_event.restype = ctypes.c_void_p
        handle = open_event(_EVENT_ACCESS_MODIFY_STATE, False, name)
        if not handle:
            error_code = _last_windows_error()
            if error_code == 2:
                raise ProcessLookupError(
                    f"Error: Celune process {pid} has no active control event"
                )
            raise OSError(
                error_code, f"Error: cannot open process-control event ({error_code})"
            )
        try:
            _set_event(int(handle))
        finally:
            _close_handle(int(handle))
        return

    if sys.platform.startswith("linux"):
        signal_name = "SIGUSR1" if action == "shutdown" else "SIGUSR2"
        signum = getattr(signal, signal_name, None)
        if signum is None:
            raise OSError(f"Error: {signal_name} is unavailable on this platform")
        os.kill(pid, signum)
        return

    raise OSError(
        "Error: graceful process control is supported only on Windows and Linux"
    )


class WindowsControlEventListener:
    """Wait for per-instance shutdown/restart events without polling."""

    def __init__(self, callback: Callable[[LifecycleAction], None]) -> None:
        self._callback = callback
        self._handles: tuple[int, ...] = ()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Create secured named events and start the interruptible waiter."""
        if sys.platform != "win32":
            raise OSError("Error: Windows process control is unavailable")
        if self._thread is not None:
            raise RuntimeError("Error: process-control listener has already started")

        pid = os.getpid()
        creation_time = _process_creation_time(pid)
        handles: list[int] = []
        try:
            handles.append(
                _create_event(
                    _event_name(pid, creation_time, "shutdown"),
                    restrict_access=True,
                )
            )
            handles.append(
                _create_event(
                    _event_name(pid, creation_time, "restart"),
                    restrict_access=True,
                )
            )
            handles.append(_create_event(None))
            self._handles = (handles[0], handles[1], handles[2])
            self._thread = threading.Thread(
                target=self._wait_for_requests,
                name="celune-process-control",
                daemon=True,
            )
            self._thread.start()
        except Exception:
            for handle in handles:
                _close_handle(handle)
            self._handles = ()
            self._thread = None
            raise

    def stop(self) -> None:
        """Wake and join the waiter, which closes its native event handles."""
        thread = self._thread
        if thread is None:
            return
        if thread.is_alive():
            _set_event(self._handles[2])
            if thread is not threading.current_thread():
                thread.join()

    def _wait_for_requests(self) -> None:
        """Wait for either lifecycle request or the private stop event."""
        kernel32, _advapi32 = _windows_libraries()
        wait_for_multiple_objects = kernel32.WaitForMultipleObjects
        wait_for_multiple_objects.argtypes = (
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_ulong,
        )
        wait_for_multiple_objects.restype = ctypes.c_ulong
        handles = (ctypes.c_void_p * len(self._handles))(
            *(ctypes.c_void_p(handle) for handle in self._handles)
        )

        try:
            while True:
                result = wait_for_multiple_objects(
                    len(self._handles),
                    handles,
                    False,
                    _INFINITE,
                )
                if result == _WAIT_OBJECT_0 + 2:
                    return
                if result in {_WAIT_OBJECT_0, _WAIT_OBJECT_0 + 1}:
                    action: LifecycleAction = (
                        "shutdown" if result == _WAIT_OBJECT_0 else "restart"
                    )
                    # noinspection PyBroadException
                    try:
                        self._callback(action)
                    except Exception:
                        _LOGGER.exception("Process-control request could not be queued")
                    continue
                if result == _WAIT_FAILED:
                    error_code = _last_windows_error()
                    _LOGGER.error(
                        "Process-control wait failed with Windows error %s",
                        error_code,
                    )
                    return
                _LOGGER.error("Unexpected process-control wait result: %s", result)
                return
        finally:
            for handle in self._handles:
                try:
                    _close_handle(handle)
                except OSError:
                    _LOGGER.exception(
                        "Process-control event handle could not be closed"
                    )
            self._handles = ()
