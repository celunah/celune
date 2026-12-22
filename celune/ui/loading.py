# SPDX-License-Identifier: Apache-2.0
"""Lightweight loading overlay owned by the main UI."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Optional

from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Static
from textual.css.query import NoMatches
from textual.containers import Center, Vertical, Horizontal

from ..i18n import string
from ..constants import APP_NAME


class CeluneLoadingScreen(Widget):
    """Display startup progress as an overlay widget."""

    def __init__(self, *, widget_id: Optional[str] = None) -> None:
        super().__init__(id=widget_id)
        self._spinner_frames = (
            "⠋",
            "⠙",
            "⠹",
            "⠸",
            "⠼",
            "⠴",
            "⠦",
            "⠧",
            "⠇",
            "⠏",
        )
        self._spinner_index = 0
        self._startup_messages: list[str] = []
        self._status_message = string("status.initializing")
        self._latest_log_message = string("ui.loading_waiting_for_log")
        self._wait_message = string("ui.loading_wait")
        self._help_message = ""
        self._footer_message = string("ui.loading_starting", app_name=APP_NAME)
        self._reveal_available = False
        self._spinner_timer: Optional[Timer] = None
        self._failed = False

    @property
    def opacity(self) -> float:
        """Return the overlay opacity used by the Textual animator."""
        return self.styles.opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        """Set the overlay opacity through its CSS styles."""
        self.styles.opacity = value

    def compose(self) -> Generator[Widget, None, None]:
        """Compose the startup overlay widgets.

        Yields:
            Widget: A child widget in the loading overlay tree.
        """
        with Center(id="loading-center"), Vertical(id="loading-content"):
            with Horizontal(id="header-container"):
                yield Static("", classes="line", markup=False)
                yield Static("  ".join(APP_NAME.upper()), id="header", markup=False)
                yield Static("", classes="line", markup=False)
            yield Static(
                self._status_message,
                id="loading-state-label",
                markup=False,
            )
            with Vertical(id="loading-log"):
                yield Static(
                    "",
                    id="loading-diagnostics",
                    markup=False,
                )
                yield Static(
                    self._latest_log_message,
                    id="loading-log-message",
                    markup=False,
                )
            yield Static(self._spinner_frames[0], id="loading-spinner", markup=False)
            yield Static(
                self._wait_message,
                id="loading-wait",
                markup=False,
            )
            yield Static(
                self._help_message,
                id="loading-help",
                markup=False,
            )
        with Horizontal(id="loading-footer"):
            yield Static(
                self._footer_message,
                id="loading-footer-starting",
                markup=False,
            )
            yield Static(
                self._quit_message(),
                id="loading-footer-quit",
                markup=False,
            )

    def _quit_message(self) -> str:
        """Return the footer hint for the currently available key actions."""
        if self._reveal_available:
            return string("ui.loading_quit_reveal")
        return string("ui.loading_quit")

    def set_reveal_available(self, available: bool) -> None:
        """Update whether Escape can reveal the main interface during startup.

        Args:
            available: Whether the initialized core can report to the main UI.
        """
        self._reveal_available = available
        with contextlib.suppress(NoMatches):
            self.query_one("#loading-footer-quit", Static).update(self._quit_message())

    def on_mount(self) -> None:
        """Start the loading spinner after the overlay is mounted."""
        if self._failed:
            self.query_one("#loading-spinner", Static).display = False
            self.query_one("#loading-help", Static).display = bool(self._help_message)
            return

        # for some reason this spinner originally "spun" at a rate of 13 frames @ 50 FPS
        # just shy off that zero and, and it would be so celine... never asked for her
        self._spinner_timer = self.set_interval(5 / 60, self._advance_spinner)

    def _advance_spinner(self) -> None:
        """Advance the loading spinner by one frame."""
        self._spinner_index = (self._spinner_index + 1) % len(self._spinner_frames)
        with contextlib.suppress(NoMatches):
            self.query_one("#loading-spinner", Static).update(
                self._spinner_frames[self._spinner_index]
            )

    def set_latest_log_message(self, message: str) -> None:
        """Show the latest useful startup log message.

        Args:
            message: Log message to display below the loading state.
        """
        if self._failed:
            return
        self._latest_log_message = message
        with contextlib.suppress(NoMatches):
            self.query_one("#loading-log-message", Static).update(message)

    def set_startup_messages(self, messages: list[str]) -> None:
        """Show diagnostic startup messages that occurred before Textual mounted.

        Args:
            messages: Startup messages to keep visible while the engine loads.
        """
        self._startup_messages = list(messages)
        self._update_startup_messages_widget()

    def append_startup_message(self, message: str) -> None:
        """Append one diagnostic startup message to the loading screen.

        Args:
            message: Startup message emitted after the loading screen mounted.
        """
        self._startup_messages.append(message)
        self._update_startup_messages_widget()

    def _update_startup_messages_widget(self) -> None:
        """Refresh the diagnostic startup message block when it is mounted."""
        try:
            diagnostics = self.query_one("#loading-diagnostics", Static)
        except NoMatches:
            return

        diagnostics.update("\n".join(self._startup_messages))
        diagnostics.display = bool(self._startup_messages)

    def set_status_message(self, message: str) -> None:
        """Show the current startup status.

        Args:
            message: Current status text.
        """
        if self._failed:
            return
        self._status_message = message
        with contextlib.suppress(NoMatches):
            self.query_one("#loading-state-label", Static).update(message)

    def show_error(
        self,
        message: str,
        *,
        status_message: Optional[str] = None,
        footer_message: Optional[str] = None,
        help_message: Optional[str] = None,
    ) -> None:
        """Switch the overlay from startup progress to its failure state.

        Args:
            message: Initialization failure to show to the user.
            status_message: Optional replacement for the failure heading.
            footer_message: Optional status to show in the lower-left footer.
            help_message: Optional actionable help to display below the error message.
        help_message: Optional recovery steps to show below the failure message.
        """
        self._failed = True
        self._status_message = status_message or string("status.failed_to_start")
        self._latest_log_message = message
        self._help_message = help_message or ""
        self._wait_message = string(
            "ui.loading_cannot_continue",
            app_name=APP_NAME,
        )
        self._footer_message = footer_message or string(
            "ui.app_could_not_start",
            app_name=APP_NAME,
        )
        if self._spinner_timer is not None:
            self._spinner_timer.pause()
        with contextlib.suppress(NoMatches):
            self.query_one("#loading-state-label", Static).update(self._status_message)
            self.query_one("#loading-log-message", Static).update(message)
            self.query_one("#loading-wait", Static).update(self._wait_message)
            help_widget = self.query_one("#loading-help", Static)
            help_widget.update(self._help_message)
            help_widget.display = bool(self._help_message)
            self.query_one("#loading-spinner", Static).display = False
            self.query_one("#loading-footer-starting", Static).update(
                self._footer_message
            )
