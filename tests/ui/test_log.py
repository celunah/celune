# SPDX-License-Identifier: Apache-2.0
"""Tests for the selectable Rich log widget."""

import pytest
from rich.text import Text

from textual import events
from textual.app import App
from textual.widgets import Button

from celune.ui.log import SelectableRichLog


class LogTestApp(App[None]):
    """Minimal app for mounting the selectable log widget."""

    CSS = """
    SelectableRichLog {
        width: 1fr;
        height: 1fr;
        min-width: 0;
        padding: 0;
        border: none;
    }
    """

    def compose(self):
        """Compose a single test log."""
        yield SelectableRichLog(id="logs", wrap=True)
        yield Button("Outside", id="outside")


@pytest.mark.anyio
async def test_mouse_drag_selects_wrapped_log_text_and_copy_shortcut() -> None:
    """Select text across rows and copy it using Ctrl+C."""
    async with LogTestApp().run_test(size=(24, 8)) as pilot:
        log = pilot.app.query_one("#logs", SelectableRichLog)
        log.min_width = 0
        log.write(Text("first line"), width=5, scroll_end=False)
        log.write(Text("second line"), width=6, scroll_end=False)
        await pilot.pause()

        log.on_mouse_down(events.MouseDown(log, 1, 0, 0, 0, 1, False, False, False))
        log.on_mouse_move(events.MouseMove(log, 2, 2, 1, 2, 1, False, False, False))
        log.on_mouse_up(events.MouseUp(log, 2, 2, 0, 0, 1, False, False, False))

        assert log.selected_text == "irst\nline\nsec"
        selected_strip = log.render_line(0)
        assert any(
            segment.style and segment.style.reverse for segment in selected_strip
        )

        await pilot.press("ctrl+c")
        assert pilot.app.clipboard == "irst\nline\nsec"


@pytest.mark.anyio
async def test_clicking_outside_clears_selection() -> None:
    """Clear the text highlight when focus moves to another widget."""
    async with LogTestApp().run_test(size=(24, 8)) as pilot:
        log = pilot.app.query_one("#logs", SelectableRichLog)
        log.write(Text("selectable text"), scroll_end=False)
        await pilot.pause()

        log.on_mouse_down(events.MouseDown(log, 1, 0, 0, 0, 1, False, False, False))
        log.on_mouse_up(events.MouseUp(log, 1, 0, 0, 0, 1, False, False, False))
        assert log.selected_text == "e"

        await pilot.click("#outside")
        await pilot.pause()

        assert log.selected_text == ""
        assert not any(
            segment.style and segment.style.reverse for segment in log.render_line(0)
        )


@pytest.mark.anyio
async def test_clicking_after_line_text_does_not_select_padding() -> None:
    """A click in blank log space must not highlight a trailing blank cell."""
    async with LogTestApp().run_test(size=(24, 8)) as pilot:
        log = pilot.app.query_one("#logs", SelectableRichLog)
        log.write(Text("short"), scroll_end=False)
        await pilot.pause()

        log.on_mouse_down(events.MouseDown(log, 10, 0, 10, 0, 1, False, False, False))

        assert log.selected_text == ""
        assert not log._selecting
        assert not any(
            segment.style and segment.style.reverse for segment in log.render_line(0)
        )


def test_clear_discards_selection() -> None:
    """Clearing the log also clears its selection state."""
    log = SelectableRichLog()
    log._selection_start = (0, 0)
    log._selection_end = (0, 1)

    log.clear()

    assert log.selected_text == ""
