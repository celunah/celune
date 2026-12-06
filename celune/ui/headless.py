# SPDX-License-Identifier: Apache-2.0
"""Headless UI."""

import os
import time
import ctypes
import signal
import logging
from types import FrameType
from collections.abc import Callable
from typing import Never, ClassVar, Optional, cast, final

from ..i18n import string
from ..celune import Celune
from ..utils import discard
from ..constants import SIGTSTP, APP_NAME
from ..watchdog import launcher_loss_requested
from ..terminal import clear_terminal_status, supports_ansi


@final
class CeluneHeadlessUI:
    """Celune's bare terminal interface."""

    def __init_subclass__(cls, **kwargs: Never) -> Never:
        raise TypeError(f"{__class__.__name__} is final and cannot be subclassed")

    _instance: ClassVar[Optional["CeluneHeadlessUI"]] = None

    def __init__(self) -> None:
        if CeluneHeadlessUI._instance is not None:
            raise RuntimeError(f"can only instantiate {self.__class__.__name__} once")

        self.celune = cast(Celune, None)
        self._exit = False
        self._windows_signal_handler: Optional[Callable[[int], bool]] = None

        CeluneHeadlessUI._instance = self

    def _has_celune(self) -> bool:
        """Is the app attached to this UI instance?"""
        return self.celune is not None

    def run(self) -> None:
        """Start the headless interface."""
        if not self._has_celune():
            logging.getLogger(__name__).warning(
                string(
                    "headless.no_attached_instance",
                    class_name=self.__class__.__name__,
                    app_name=APP_NAME,
                )
            )

        if os.name == "nt":
            self._install_windows_signal_handler()
        else:
            signal.signal(signal.SIGINT, self._signal_handler)
            signal.signal(signal.SIGTERM, self._signal_handler)

            if SIGTSTP is not None:
                signal.signal(SIGTSTP, self._signal_handler)

        try:
            while not self._exit:
                if launcher_loss_requested():
                    self._exit = True
                    break
                time.sleep(0.1)
        finally:
            self.close()

    def close(self) -> None:
        """Exit from Celune's headless interface."""
        self._exit = True
        try:
            if self.celune is not None:
                self.celune.close()
        finally:
            try:
                if supports_ansi():
                    clear_terminal_status()
            finally:
                CeluneHeadlessUI._instance = None

    def _install_windows_signal_handler(self) -> None:
        """Install Windows console shutdown handler."""
        winfunctype = getattr(ctypes, "WINFUNCTYPE", None)
        windll = getattr(ctypes, "windll", None)

        if winfunctype is None or windll is None:
            return

        handler_type = winfunctype(ctypes.c_bool, ctypes.c_uint)
        self._windows_signal_handler = handler_type(self._signal_handler_windows)

        windll.kernel32.SetConsoleCtrlHandler(
            self._windows_signal_handler,
            True,
        )

    def _signal_handler_windows(self, sig: int) -> bool:
        """Request orderly shutdown after an incoming Windows signal."""
        if sig in (2, 5, 6):
            self._exit = True
            return True
        return False

    def _signal_handler(self, sig: int, frame: Optional[FrameType]) -> None:
        """Request orderly shutdown after an incoming signal."""
        discard(frame)

        if SIGTSTP is not None and sig == SIGTSTP:
            return

        self._exit = True
