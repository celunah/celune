# SPDX-License-Identifier: Apache-2.0
"""UI protocol definitions."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Optional, Protocol

if TYPE_CHECKING:
    from ..celune import Celune
    from ..dataclasses.ui import UiTimedUpdate as _UiTimedUpdate
    from ..ui.app import CeluneUI


type UiTimedUpdateCallback = Callable[["_UiTimedUpdate"], None]
type CommandHandler = Callable[["CeluneUI", list[str]], None]
type CommandAvailability = Callable[["CeluneUI"], bool]
type Position = tuple[int, int]


class CeluneBaseUI(Protocol):
    """Celune base UI protocols."""

    celune: Celune

    def run(self) -> None:
        """Run the UI's main loop."""


class CeluneTextualUI(CeluneBaseUI, Protocol):
    """Protocol for Celune's interactive Textual UI callbacks."""

    def tts_log(self, msg: str, severity: str = "info") -> None:
        """Handle log messages coming from Celune.

        Args:
            msg: Message text emitted by Celune.
            severity: Message severity label.
        """

    def safe_status(self, msg: str, severity: str = "info") -> None:
        """Update current status.

        Args:
            msg: Status text to display.
            severity: Status severity label.
        """

    def safe_progress(
        self, progress: Optional[float], total: Optional[float] = None
    ) -> None:
        """Update current progress.

        Args:
            progress: Current completed progress amount.
            total: Optional total progress amount.
        """

    def error(self, error: str) -> None:
        """Set the UI status to the error message.

        Args:
            error: Error text to surface to the user.
        """

    def tts_idle(self) -> None:
        """Reset UI state after Celune stops talking."""

    def tts_queue_avail(self) -> None:
        """Unlock input queueing after Celune completes generation."""

    def tts_voice_changed(self, name: str) -> None:
        """Set UI state after changing Celune's voice.

        Args:
            name: Newly selected voice name.
        """

    def change_input_state(self, locked: bool) -> None:
        """Lock or unlock Celune's UI layer.

        Args:
            locked: Whether input should be locked.
        """

    def change_voice_lock_state(self, locked: bool) -> None:
        """Lock or unlock Celune's voice change button.

        Args:
            locked: Whether voice selection should be locked.
        """


class CeluneHeadlessBaseUI(CeluneBaseUI, Protocol):
    """Protocol for Celune's headless interface."""
