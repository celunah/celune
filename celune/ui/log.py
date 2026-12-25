# SPDX-License-Identifier: Apache-2.0
"""Selectable Rich log widget for the Textual interface."""

from typing import ClassVar, Optional, Self

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text

from textual.strip import Strip
from textual.reactive import var
from textual import binding, events
from textual.widgets import RichLog as TextualRichLog

from ..typing.ui import Position


class SelectableRichLog(TextualRichLog):
    """A RichLog that supports mouse selection and clipboard copying."""

    BINDINGS: ClassVar[list[binding.BindingType]] = [
        binding.Binding("ctrl+c", "copy_selection", show=False, priority=True)
    ]
    _selection_start: var[Optional[Position]] = var(None)
    _selection_end: var[Optional[Position]] = var(None)
    _selecting: var[bool] = var(False)

    def write_rich(
        self,
        text: Text,
        *,
        base_style: Style,
        scroll_end: bool = True,
    ) -> None:
        """Write explicit Rich Text while retaining span and base attributes.

        Args:
            text: Rich text with caller-created style spans. Content is never
                interpreted as markup.
            base_style: Default style for otherwise unstyled text, such as the
                log entry's severity color.
            scroll_end: Whether the log should scroll to the new entry.
        """
        entry = text.copy()
        if isinstance(entry.style, Style):
            base_style = base_style + entry.style
        elif isinstance(entry.style, str):
            base_style = base_style + Style.parse(entry.style)
        entry.style = base_style
        super().write(entry, scroll_end=scroll_end)

    @property
    def selected_text(self) -> str:
        """Return the currently selected log text."""
        bounds = self._selection_bounds()
        if bounds is None:
            return ""

        start, end = bounds
        selected_lines = []
        for line_index in range(start[0], end[0] + 1):
            if line_index >= len(self.lines):
                break
            line = self.lines[line_index]
            start_column = start[1] if line_index == start[0] else 0
            end_column = end[1] + 1 if line_index == end[0] else line.cell_length
            selected_lines.append(line.crop(start_column, end_column).text.rstrip())
        return "\n".join(selected_lines)

    def clear(self) -> Self:
        """Clear the log and discard any active text selection."""
        self._clear_selection()
        return super().clear()

    def on_blur(self, _event: events.Blur) -> None:
        """Discard selection highlighting when the log loses focus."""
        self._clear_selection()

    def render_line(self, y: int) -> Strip:
        """Render a log line with the active selection highlighted."""
        scroll_x, scroll_y = self.scroll_offset
        line_index = scroll_y + y
        line = self._render_line(
            line_index, scroll_x, self.scrollable_content_region.width
        ).apply_style(self.rich_style)
        bounds = self._selection_bounds()
        if bounds is None or not bounds[0][0] <= line_index <= bounds[1][0]:
            return line

        start, end = bounds
        content_end = self._line_content_length(line_index)
        start_column = start[1] if line_index == start[0] else scroll_x
        end_column = end[1] + 1 if line_index == end[0] else content_end
        start_column = max(scroll_x, start_column)
        end_column = min(scroll_x + line.cell_length, content_end, end_column)
        start_column -= scroll_x
        end_column -= scroll_x
        if end_column <= start_column:
            return line

        return Strip.join(
            (
                line.crop(0, start_column),
                line.crop(start_column, end_column).apply_style(Style(reverse=True)),
                line.crop(end_column),
            )
        )

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Begin selecting text when the left mouse button is pressed."""
        if event.button != 1 or not self.lines:
            return

        position = self._position_from_event(event)
        if position is None:
            self._clear_selection()
            event.stop()
            return

        self._selection_start = position
        self._selection_end = position
        self._selecting = True
        self.capture_mouse()
        self.focus()
        self.refresh()
        event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Extend the selection while the mouse is captured."""
        if not self._selecting:
            return

        position = self._position_from_event(event, captured=True)
        if position is not None:
            self._selection_end = position
            self.refresh()
        event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Finish the current mouse selection."""
        if not self._selecting:
            return

        position = self._position_from_event(event, captured=True)
        if position is not None:
            self._selection_end = position
        self._selecting = False
        self.release_mouse()
        self.refresh()
        event.stop()

    def action_copy_selection(self) -> None:
        """Copy the selected log text to the system clipboard."""
        if self.selected_text:
            self.app.copy_to_clipboard(self.selected_text)

    def _position_from_event(
        self,
        event: events.MouseEvent,
        *,
        captured: bool = False,
    ) -> Optional[Position]:
        offset = (
            event.get_content_offset_capture(self)
            if captured
            else event.get_content_offset(self)
        )
        if offset is None:
            offset = event.get_content_offset_capture(self)

        scroll_x, scroll_y = self.scroll_offset
        line_index = min(max(0, scroll_y + offset.y), len(self.lines) - 1)
        line_length = self._line_content_length(line_index)
        column = max(0, scroll_x + offset.x)
        if not captured and column >= line_length:
            return None
        return line_index, min(column, line_length)

    def _line_content_length(self, line_index: int) -> int:
        """Return the cell width before RichLog's trailing padding."""
        return cell_len(self.lines[line_index].text.rstrip())

    def _clear_selection(self) -> None:
        """Clear selection coordinates and release an active mouse capture."""
        has_selection = (
            self._selection_start is not None
            or self._selection_end is not None
            or self._selecting
        )
        selecting = self._selecting
        self._selection_start = None
        self._selection_end = None
        self._selecting = False
        if selecting:
            self.release_mouse()
        if has_selection:
            self.refresh()

    def _selection_bounds(self) -> Optional[tuple[Position, Position]]:
        start = self._selection_start
        end = self._selection_end
        if start is None or end is None:
            return None
        if start <= end:
            return start, end
        return end, start
