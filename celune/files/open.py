# SPDX-License-Identifier: Apache-2.0
"""Forward associated files to one running Windows Celune instance."""

from __future__ import annotations

import os
import json
import queue
import hashlib
import logging
import threading
from typing import TYPE_CHECKING, Optional
from pathlib import Path
from collections.abc import Callable
from multiprocessing.connection import Client, Listener

from ..constants import APP_NAME

LOGGER = logging.getLogger(__name__)
_SUPPORTED_EXTENSIONS = frozenset({".cechar", ".cevoice", ".cesn"})
_MAX_REQUEST_BYTES = 131072
_ACCEPTED = b"accepted"
_REJECTED = b"rejected"
_STOP = object()

FileOpenHandler = Callable[[Path], None]


def _pipe_address() -> str:
    """Return the per-user Windows pipe address for associated-file requests."""
    from ..paths import app_data_dir

    identity = str(app_data_dir(create=False)).casefold().encode("utf-8")
    user_hash = hashlib.sha256(identity).hexdigest()[:32]
    return rf"\\.\pipe\Celune.FileOpen.v1.{user_hash}"


def _encode_request(path: Path) -> bytes:
    """Encode one validated, absolute file path for the local pipe."""
    resolved_path = path.expanduser().resolve()
    if resolved_path.suffix.casefold() not in _SUPPORTED_EXTENSIONS:
        raise ValueError("Error: unsupported Celune associated-file extension")
    payload = json.dumps(
        {"version": 1, "path": str(resolved_path)},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(payload) > _MAX_REQUEST_BYTES:
        raise ValueError("Error: associated-file request is too large")
    return payload


def _decode_request(payload: bytes) -> Path:
    """Decode and validate one associated-file request from the pipe."""
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Error: associated-file request is malformed") from error
    if not isinstance(data, dict):
        raise TypeError("Error: associated-file request has an invalid shape")
    version = data.get("version")
    raw_path = data.get("path")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != 1
        or not isinstance(raw_path, str)
    ):
        raise ValueError("Error: associated-file request has invalid fields")
    path = Path(raw_path)
    if not path.is_absolute() or path.suffix.casefold() not in _SUPPORTED_EXTENSIONS:
        raise ValueError("Error: associated-file request path is not supported")
    return path


class AssociatedFileBroker:
    """Own or forward same-user Windows file-open requests through a named pipe."""

    def __init__(self, listener: Listener, initial_path: Optional[Path] = None) -> None:
        """Start the owner listener and retain requests until a handler is ready."""
        self._listener = listener
        self._requests: queue.Queue[object] = queue.Queue(maxsize=32)
        if initial_path is not None:
            self._requests.put_nowait(initial_path.expanduser().resolve())
        self._handler: Optional[FileOpenHandler] = None
        self._handler_lock = threading.Lock()
        self._closed = threading.Event()
        self._server_thread = threading.Thread(
            target=self._serve,
            daemon=True,
            name="celune-associated-file-server",
        )
        self._dispatch_thread: Optional[threading.Thread] = None
        self._server_thread.start()

    @classmethod
    def try_create(
        cls,
        address: Optional[str] = None,
        initial_path: Optional[Path] = None,
    ) -> Optional[AssociatedFileBroker]:
        """Create the unique per-user pipe, or return ``None`` if it is owned.

        Args:
            address: Optional pipe address for isolated tests.
            initial_path: Optional file to queue before accepting other launches.

        Returns:
            Optional[AssociatedFileBroker]: The owner broker, or ``None`` when
                another process already owns the pipe or the platform is not Windows.
        """
        if os.name != "nt":
            return None
        selected_address = address or _pipe_address()
        listener: Optional[Listener] = None
        try:
            listener = Listener(
                selected_address,
                family="AF_PIPE",
                authkey=None,
            )
        except (OSError, ValueError):
            return None
        if listener is not None:
            return cls(listener, initial_path)
        return None

    @staticmethod
    def forward(path: Path, address: Optional[str] = None) -> bool:
        """Send one associated-file request to the current pipe owner.

        Args:
            path: CEVOICE, CECHAR, or CESN path to open.
            address: Optional pipe address for isolated tests.

        Returns:
            bool: Whether the owner accepted the request.
        """
        if os.name != "nt":
            return False
        try:
            payload = _encode_request(path)
            with Client(
                address or _pipe_address(),
                family="AF_PIPE",
                authkey=None,
            ) as connection:
                connection.send_bytes(payload)
                return connection.recv_bytes(maxlength=16) == _ACCEPTED
        except (OSError, ValueError, EOFError):
            return False

    def enqueue(self, path: Path) -> bool:
        """Queue an initial launch-path request for the current process."""
        try:
            self._requests.put_nowait(path.expanduser().resolve())
        except queue.Full:
            return False
        return True

    def set_handler(self, handler: FileOpenHandler) -> None:
        """Start sequential dispatch after the application runtime is ready."""
        with self._handler_lock:
            if self._closed.is_set():
                raise RuntimeError("Error: associated-file broker is closed")
            if self._handler is not None:
                raise RuntimeError("Error: associated-file handler is already set")
            self._handler = handler
            self._dispatch_thread = threading.Thread(
                target=self._dispatch,
                daemon=True,
                name="celune-associated-file-dispatch",
            )
            self._dispatch_thread.start()

    def close(self) -> None:
        """Close the pipe and stop its daemon workers during application exit."""
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._listener.close()
        except OSError:
            LOGGER.debug("Associated-file listener was already closed", exc_info=True)
        with self._handler_lock:
            dispatch_thread = self._dispatch_thread
        if dispatch_thread is not None:
            try:
                self._requests.put_nowait(_STOP)
            except queue.Full:
                pass
        for thread in (self._server_thread, dispatch_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)

    def _serve(self) -> None:
        """Receive and acknowledge requests without waiting for model loading."""
        while not self._closed.is_set():
            try:
                connection = self._listener.accept()
            except (OSError, EOFError):
                if not self._closed.is_set():
                    LOGGER.exception("Associated-file pipe stopped unexpectedly")
                return
            with connection:
                try:
                    path = _decode_request(
                        connection.recv_bytes(maxlength=_MAX_REQUEST_BYTES)
                    )
                    self._requests.put_nowait(path)
                except (EOFError, OSError, TypeError, ValueError, queue.Full):
                    LOGGER.debug("Associated-file request was rejected", exc_info=True)
                    try:
                        connection.send_bytes(_REJECTED)
                    except (EOFError, OSError):
                        LOGGER.debug("Could not acknowledge rejected file request")
                    continue
                try:
                    connection.send_bytes(_ACCEPTED)
                except (EOFError, OSError):
                    LOGGER.debug("Could not acknowledge accepted file request")

    def _dispatch(self) -> None:
        """Handle accepted paths in arrival order on a dedicated worker."""
        while not self._closed.is_set():
            try:
                request = self._requests.get(timeout=0.2)
            except queue.Empty:
                continue
            if request is _STOP:
                return
            if not isinstance(request, Path):
                LOGGER.warning("Associated-file request had an invalid queued value")
                continue
            with self._handler_lock:
                handler = self._handler
            if handler is None:
                LOGGER.warning("Associated-file request arrived before the handler")
                continue
            try:
                handler(request)
            except Exception:
                LOGGER.exception("Associated-file request could not be handled")


def handle_associated_file(engine: Celune, path: Path) -> None:
    """Switch character packs or submit a CESN file through the active runtime."""
    from ..i18n import string

    extension = path.suffix.casefold()
    if not path.is_file():
        engine.log(string("association.file_missing", filename=path.name), "warning")
        return
    if getattr(engine, "sleeping", False) and not engine.wake_from_sleep():
        return
    if extension in {".cechar", ".cevoice"}:
        engine.set_cevoice_and_wait(path)
        return
    if extension != ".cesn":
        engine.log(
            string(
                "association.unsupported_file",
                app_name=APP_NAME,
                filename=path.name,
            ),
            "warning",
        )
        return

    try:
        score = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        engine.log(
            string("association.file_read_failed", filename=path.name), "warning"
        )
        return

    singing_backend = engine.right_backend
    if singing_backend is None or not getattr(singing_backend, "singing", False):
        if not engine.set_backend_slot("right", "soulxsinger"):
            return
        singing_backend = engine.right_backend
    if singing_backend is None or not getattr(singing_backend, "singing", False):
        engine.log(string("association.singing_backend_unavailable"), "warning")
        return

    from ..cesn import validate_singing_notation

    notation_error = validate_singing_notation(
        engine,
        score,
        backend=singing_backend,
    )
    if notation_error is not None:
        engine.log(notation_error, "warning")
        return
    if not engine.sing(score):
        engine.log(
            string("association.cesn_submit_failed", filename=path.name),
            "warning",
        )


if TYPE_CHECKING:
    from ..celune import Celune
