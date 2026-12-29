# SPDX-License-Identifier: Apache-2.0
"""Tests for debug inspector call tracing and no-core startup behavior."""

import time
import asyncio
import threading
from types import ModuleType, SimpleNamespace
from typing import Optional, cast
from pathlib import Path
from unittest import mock

from rich.cells import cell_len
from rich.text import Text as RichText
from textual.app import App, ComposeResult
from textual.content import Content
from textual.widgets import Input, Button, Static, Checkbox, DataTable

from celune.i18n import string

# noinspection PyProtectedMember
from celune.ui.debug import (
    DebugCallEntry,
    DebugCallTrace,
    DebugInspectorScreen,
    _classify_source,
    _is_python_callable,
    _has_python_call_method,
    _module_matches_filters,
    _snapshot_module_values,
)


def _static_text(widget: Static) -> str:
    """Return the plain text stored in a test widget."""
    content = widget.content
    if isinstance(content, str):
        return content
    if isinstance(content, (Content, RichText)):
        return content.plain
    raise AssertionError(f"Expected plain text content, found {type(content).__name__}")


class _InspectorHost(App[None]):
    """Mount the inspector with a minimal UI object for lifecycle tests."""

    def __init__(self, ui: object, trace: DebugCallTrace) -> None:
        super().__init__()
        self.inspector = DebugInspectorScreen(ui, trace)

    def compose(self) -> ComposeResult:
        yield Static()

    def on_mount(self) -> None:
        """Open the inspector as soon as the host app is ready."""
        self.push_screen(self.inspector)


def test_source_classification_covers_known_and_unknown_sources(
    tmp_path: Path,
) -> None:
    """Classify Celune, standard, third-party, built-in, and unknown sources."""
    package_root = tmp_path / "site-packages"
    package_file = package_root / "sample_package" / "module.py"
    with mock.patch("celune.ui.debug._SITE_PACKAGE_ROOTS", (package_root,)):
        assert _classify_source("celune.ui.debug", "celune/ui/debug.py") == "celune"
        assert _classify_source("json.encoder", None) == "standard_library"
        assert _classify_source("builtins", None) == "built_in"
        assert _classify_source("sample_package.module", str(package_file)) == (
            "third_party"
        )
        assert _classify_source("application.module", None) == "unknown"
        assert _classify_source(None, None) == "unknown"


def test_source_filters_append_package_names_and_reset() -> None:
    """Append module filters and return to matching calls from every source."""
    trace = DebugCallTrace(object())

    assert trace.add_source_filter("numpy")
    assert trace.add_source_filter("pathlib")
    assert trace.source_filters == ("numpy", "pathlib")
    assert _module_matches_filters("numpy.linalg", trace.source_filters)
    assert _module_matches_filters("pathlib", trace.source_filters)
    assert not _module_matches_filters("json", trace.source_filters)

    assert trace.add_source_filter("celune")
    assert _module_matches_filters("celune", trace.source_filters)
    assert _module_matches_filters("celune.ui.debug", trace.source_filters)
    assert not _module_matches_filters("celunex.ui", trace.source_filters)

    trace.reset_source_filters()

    assert trace.source_filters == ()
    assert _module_matches_filters("json", trace.source_filters)


def test_module_value_snapshot_tolerates_concurrent_module_changes() -> None:
    """Skip modules whose globals change during an inspector refresh."""
    module = ModuleType("changing_module")
    with mock.patch(
        "celune.ui.debug.vars",
        side_effect=RuntimeError("dictionary changed size during iteration"),
        create=True,
    ):
        assert _snapshot_module_values(module) is None


def test_monitor_scope_skips_its_rendering_framework_by_default() -> None:
    """Avoid tracing the inspector's high-volume Textual and Rich rendering."""
    trace = DebugCallTrace(object())

    assert not trace._should_monitor_module("celune.ui.debug")
    assert not trace._should_monitor_module("textual.widget")
    assert not trace._should_monitor_module("rich.segment")
    assert trace._should_monitor_module("json.encoder")
    assert trace._should_monitor_module("sample_package.module")

    assert not trace.add_source_filter("textual")
    assert not trace.add_source_filter("rich.segment")
    assert trace.source_filters == ()

    assert trace.add_source_filter("celune.ui.debug")
    assert trace._should_monitor_module("celune.ui.debug")
    assert not trace._should_monitor_module("json.encoder")

    trace.reset_source_filters()

    assert not trace._should_monitor_module("textual.widget")
    assert trace._should_monitor_module("json.encoder")


def test_callable_detection_caches_types_and_keeps_python_callables() -> None:
    """Cache repeated C-call type checks and identify Python callable objects."""
    _has_python_call_method.cache_clear()

    assert not _is_python_callable(abs)
    initial_hits = _has_python_call_method.cache_info().hits
    assert not _is_python_callable(len)
    assert _has_python_call_method.cache_info().hits == initial_hits + 1

    class PythonCallable:
        """Provide a Python implementation of ``__call__``."""

        def __call__(self) -> None:
            return None

    assert _is_python_callable(PythonCallable())
    assert _is_python_callable(PythonCallable())


def test_local_monitor_records_python_and_builtin_calls() -> None:
    """Trace loaded function code and the built-in call it makes."""
    trace = DebugCallTrace(object())

    def monitored_sample() -> int:
        return len((1, 2, 3))

    class MonitoredObject:
        """Provide a special method for the inspector toggle test."""

        def __init__(self) -> None:
            self.ready = True

    assert trace.start()
    tool_id = trace._tool_id
    monitored_code = monitored_sample.__code__
    try:
        trace.clear()
        assert monitored_sample() == 3
        entries = trace.entries()
        assert any(entry.name.endswith("monitored_sample") for entry in entries)
        assert any(
            entry.name == "builtins.len"
            and entry.source_category == "built_in"
            and entry.duration_ms is not None
            for entry in entries
        )

        trace.clear()
        MonitoredObject()
        assert not any(entry.name.endswith(".__init__") for entry in trace.entries())

        trace.set_show_special_methods(True)
        trace.clear()
        MonitoredObject()
        assert any(entry.name.endswith(".__init__") for entry in trace.entries())
    finally:
        trace.stop()
    assert tool_id is not None
    assert trace._monitoring is not None
    assert trace._monitoring.get_tool(tool_id) is None
    assert monitored_code not in trace._active_codes


def test_inspector_remains_usable_without_an_attached_core() -> None:
    """Mount the debug inspector while startup has not attached the engine."""
    ui = type("DebugUI", (), {"celune": None, "_startup_log_level": "debug"})()
    trace = DebugCallTrace(ui)
    trace.set_enabled(True)
    trace.set_paused(True)
    host = _InspectorHost(ui, trace)

    async def inspect_screen() -> None:
        async with host.run_test(size=(110, 32)) as pilot:
            await pilot.pause()
            assert trace.available
            status = host.screen.query_one("#debug-status", Static)
            sources = host.screen.query_one("#debug-source-status", Static)
            title = host.screen.query_one("#debug-live-title", Static)
            live_pane = host.screen.query_one("#debug-live-pane")
            calls = host.screen.query_one("#debug-call-table", DataTable)
            pause_button = host.screen.query_one("#debug-pause", Button)
            source_input = host.screen.query_one("#debug-source-filter", Input)
            special_methods = host.screen.query_one(
                "#debug-show-special-methods", Checkbox
            )
            live_buttons = (
                pause_button,
                host.screen.query_one("#debug-clear", Button),
                host.screen.query_one("#debug-select-source", Button),
                host.screen.query_one("#debug-reset-sources", Button),
            )
            assert "not attached" in _static_text(status)
            assert _static_text(sources) == "Tracing all function calls"
            assert sources.region.y == title.region.y + 1
            assert calls.region.y >= (
                special_methods.region.y + special_methods.region.height + 1
            )
            assert live_pane.region.height <= 10
            assert len(calls.ordered_columns) == 4
            assert calls.ordered_columns[3].width == 18
            assert calls.max_scroll_x == 0
            assert pause_button.label == "Resume"
            for button in live_buttons:
                label = button.label
                assert isinstance(label, Content)
                assert button.content_region.width == cell_len(label.plain) + 2

            pause_button.label = Content.from_text("Pause")
            await pilot.pause()
            pause_button.label = Content.from_text("Resume")
            await pilot.pause()
            assert pause_button.content_region.width == cell_len("Resume") + 2

            assert trace.source_filters == ()
            assert 16 <= source_input.region.width <= 34
            inspector = host.screen
            assert isinstance(inspector, DebugInspectorScreen)
            for widget_id, key in (
                ("debug-filter", "debug.filter_tooltip"),
                ("debug-components", "debug.components_tooltip"),
                ("debug-glow-color", "debug.glow_color_tooltip"),
                ("debug-glow-duration", "debug.glow_duration_tooltip"),
                ("debug-glow-set", "debug.glow_set_tooltip"),
                ("debug-glow-reset-special-effects", "debug.glow_reset_tooltip"),
                ("debug-glow-effect-halloween", "debug.glow_special_tooltip"),
                ("debug-glow-effect-christmas", "debug.glow_special_tooltip"),
                ("debug-glow-effect-june", "debug.glow_special_tooltip"),
                ("debug-source-filter", "debug.source_filter_tooltip"),
                ("debug-select-source", "debug.select_source_tooltip"),
                ("debug-reset-sources", "debug.reset_sources_tooltip"),
                ("debug-pause", "debug.pause_tooltip"),
                ("debug-clear", "debug.clear_tooltip"),
                ("debug-invoke-expression", "debug.invoke_expression_tooltip"),
                ("debug-invoke-call", "debug.invoke_call_tooltip"),
                ("debug-invoke-mode", "debug.invoke_mode_tooltip"),
                (
                    "debug-show-special-methods",
                    "debug.show_special_methods_tooltip",
                ),
            ):
                assert host.screen.query_one(f"#{widget_id}").tooltip == string(key)

            source_input.value = "celune"
            await pilot.pause()
            assert await pilot.click("#debug-select-source")
            for _ in range(300):
                await pilot.pause()
                if trace.source_filters == ("celune",):
                    break
            assert trace.source_filters == ("celune",)
            assert source_input.value == "celune"

            source_input.value = "celune.ui.debug"
            await pilot.pause()
            assert source_input.value == "celune.ui.debug"
            assert await pilot.click("#debug-select-source")
            for _ in range(300):
                await pilot.pause()
                if trace.source_filters == ("celune", "celune.ui.debug"):
                    break
            assert trace.source_filters == ("celune", "celune.ui.debug")
            assert source_input.value == "celune.ui.debug"

            assert await pilot.click("#debug-reset-sources")
            for _ in range(300):
                await pilot.pause()
                if trace.source_filters == ():
                    break
            assert trace.source_filters == ()
            assert trace.paused
            with trace._lock:
                trace._entries.clear()
                trace._entries.extend(
                    DebugCallEntry(
                        entry_id=entry_id,
                        timestamp_ns=entry_id,
                        name=f"sample_package.module.call_{entry_id}",
                        display_name=(
                            "sample_package.module." + "very_long_function_name_" * 8
                        ),
                        source_category="third_party",
                        module_name="sample_package.module",
                        special_method=False,
                        call_path=("sample_package.module.call",),
                        arguments=(),
                        thread_id=1,
                        source_path="sample_package/module.py",
                        source_line=1,
                        started_ns=time.perf_counter_ns(),
                    )
                    for entry_id in range(1, DebugInspectorScreen._CALL_TABLE_LIMIT + 1)
                )
                trace._next_entry_id = DebugInspectorScreen._CALL_TABLE_LIMIT
            inspector._refresh_live_calls(force=True)
            await pilot.pause()
            inspector._refresh_live_calls()
            assert calls.row_count <= DebugInspectorScreen._CALL_TABLE_LIMIT
            assert calls.cursor_row == calls.row_count - 1
            assert len(trace.entries()) <= DebugCallTrace._TRACE_LIMIT
            assert calls.max_scroll_y > 0
            assert calls.max_scroll_x == 0
            calls.scroll_to(y=0, animate=False, force=True)
            assert calls.scroll_y == 0, (
                f"scroll did not move: scroll_y={calls.scroll_y}, "
                f"max_scroll_y={calls.max_scroll_y}"
            )
            await pilot.pause()
            assert not calls.is_vertical_scroll_end, (
                f"scroll_y={calls.scroll_y}, max_scroll_y={calls.max_scroll_y}"
            )
            assert " ms running" in calls.render_line(1).text
            calls.move_cursor(row=9, column=0, animate=False, scroll=True)
            for _ in range(300):
                await pilot.pause()
                if (
                    inspector._selected_call_id == 10
                    and inspector._shown_call_detail_id == 10
                ):
                    break
            assert inspector._selected_call_id == 10
            assert inspector._shown_call_detail_id == 10
            calls.scroll_to(y=0, animate=False, force=True)
            with trace._lock:
                trace._next_entry_id += 1
                trace._entries.append(
                    DebugCallEntry(
                        entry_id=trace._next_entry_id,
                        timestamp_ns=trace._next_entry_id,
                        name="sample_package.module.new_call",
                        display_name="sample_package.module.new_call",
                        source_category="third_party",
                        module_name="sample_package.module",
                        special_method=False,
                        call_path=("sample_package.module.new_call",),
                        arguments=(),
                        thread_id=1,
                        source_path="sample_package/module.py",
                        source_line=1,
                        started_ns=trace._next_entry_id,
                    )
                )
            inspector._refresh_live_calls()
            await pilot.pause()
            shown_ids = []
            for row in calls.ordered_rows:
                row_id = row.key.value
                assert row_id is not None
                shown_ids.append(int(row_id))
            assert shown_ids == list(range(2, 27))
            assert inspector._selected_call_id == 10
            assert inspector._shown_call_detail_id == 10
            assert calls.scroll_y == 0
            row_tops = {
                int(row.key.value): sum(
                    preceding_row.height for preceding_row in calls.ordered_rows[:index]
                )
                for index, row in enumerate(calls.ordered_rows)
                if row.key.value is not None
            }
            calls.scroll_to(y=row_tops[10], animate=False, force=True)
            scroll_anchor_id: Optional[int] = None
            for _ in range(300):
                await pilot.pause()
                scroll_anchor_id, _ = inspector._call_table_scroll_anchor(calls)
                if scroll_anchor_id == 10:
                    break
            assert scroll_anchor_id == 10, (
                f"scroll anchor did not move: scroll_y={calls.scroll_y}, "
                f"max_scroll_y={calls.max_scroll_y}, target_y={row_tops[10]}"
            )
            with trace._lock:
                trace._next_entry_id += 1
                trace._entries.append(
                    DebugCallEntry(
                        entry_id=trace._next_entry_id,
                        timestamp_ns=trace._next_entry_id,
                        name="sample_package.module.next_call",
                        display_name="sample_package.module.next_call",
                        source_category="third_party",
                        module_name="sample_package.module",
                        special_method=False,
                        call_path=("sample_package.module.next_call",),
                        arguments=(),
                        thread_id=1,
                        source_path="sample_package/module.py",
                        source_line=1,
                        started_ns=trace._next_entry_id,
                    )
                )
            inspector._refresh_live_calls()
            restored_anchor_id: Optional[int] = None
            for _ in range(300):
                await pilot.pause()
                restored_anchor_id, _ = inspector._call_table_scroll_anchor(calls)
                if restored_anchor_id == scroll_anchor_id:
                    break
            assert restored_anchor_id == scroll_anchor_id
            assert inspector._selected_call_id == 10
            calls.scroll_to(y=calls.max_scroll_y, animate=False, force=True)
            await pilot.pause()
            assert calls.is_vertical_scroll_end
            calls.scroll_to(y=0, animate=False, force=True)
            await pilot.pause()
            assert not calls.is_vertical_scroll_end

            assert await pilot.click("#debug-show-special-methods")
            for _ in range(300):
                await pilot.pause()
                if trace._show_special_methods:
                    break
            assert trace._show_special_methods

            trace.set_paused(True)
            entries_before_close = {entry.entry_id for entry in trace.entries()}
            await pilot.press("escape")
            await pilot.pause()
            assert not trace.available
            retained_entry_ids = {entry.entry_id for entry in trace.entries()}
            assert entries_before_close <= retained_entry_ids

            host.push_screen(DebugInspectorScreen(ui, trace))
            await pilot.pause()
            assert trace.available
            assert trace.paused
            trace.set_paused(False)

    asyncio.run(inspect_screen())


def test_invoke_mode_runs_calls_off_thread_and_restores_trace_controls() -> None:
    """Keep the inspector responsive and preserve hidden trace filter values."""
    started = threading.Event()
    release = threading.Event()

    def slow_call() -> str:
        started.set()
        release.wait()
        return "invoke complete"

    def fail() -> None:
        raise ValueError("call failed")

    ui = SimpleNamespace(
        celune=SimpleNamespace(slow_call=slow_call, fail=fail),
        _startup_log_level="debug",
    )
    trace = DebugCallTrace(ui)
    trace.set_enabled(True)
    trace.set_paused(True)
    host = _InspectorHost(ui, trace)

    async def inspect_invoke_mode() -> None:
        async with host.run_test(size=(110, 32)) as pilot:
            await pilot.pause()
            inspector = cast(DebugInspectorScreen, host.screen)
            trace_controls = host.screen.query_one("#debug-live-trace-controls")
            invoke_controls = host.screen.query_one("#debug-live-invoke-controls")
            source_input = host.screen.query_one("#debug-source-filter", Input)
            invoke_input = host.screen.query_one("#debug-invoke-expression", Input)
            invoke_toggle = host.screen.query_one("#debug-invoke-mode", Checkbox)
            trace_status = host.screen.query_one("#debug-source-status", Static)
            special_methods = host.screen.query_one(
                "#debug-show-special-methods", Checkbox
            )
            mode_row = host.screen.query_one("#debug-source-status-row")
            assert invoke_toggle.region.y == special_methods.region.y
            assert invoke_toggle.region.x < special_methods.region.x

            invocation_finished = asyncio.Event()
            finish_invocation = inspector._finish_invocation

            # noinspection PyShadowingNames
            def on_invocation_finished(generation: int, detail: str) -> None:
                """Signal after the inspector has applied a worker result."""
                finish_invocation(generation, detail)
                invocation_finished.set()

            inspector._finish_invocation = on_invocation_finished

            async def wait_for_invocation() -> None:
                """Wait for the UI-thread completion handler, with a deadline."""
                await asyncio.wait_for(invocation_finished.wait(), timeout=15.0)
                assert not inspector._invoke_running

            source_input.value = "celune.audio"
            await pilot.click("#debug-invoke-mode")
            assert not trace_controls.display
            assert invoke_controls.display
            assert mode_row.display
            assert trace_status.display
            invoke_input.value = "engine.slow_call()"
            await pilot.click("#debug-invoke-call")
            assert await asyncio.to_thread(started.wait, timeout=15.0)
            assert host.screen.query_one("#debug-invoke-call", Button).disabled

            await pilot.click("#debug-invoke-mode")
            await pilot.pause()
            assert trace_controls.display
            assert not invoke_controls.display
            assert source_input.value == "celune.audio"
            invocation_finished.clear()
            release.set()
            await wait_for_invocation()

            await pilot.click(invoke_toggle)
            inspector._refresh_live_calls(force=True)
            await pilot.pause()
            detail = host.screen.query_one("#debug-call-detail-body", Static)
            assert "invoke complete" in _static_text(detail)

            async def invoke_and_read(expression: str) -> str:
                invoke_input.value = expression
                await pilot.pause()
                previous_generation = inspector._invoke_generation
                invocation_finished.clear()
                inspector._start_invocation()
                assert inspector._invoke_generation == previous_generation + 1
                await wait_for_invocation()
                return _static_text(detail)

            parse_error = await invoke_and_read("abs(")
            assert "Parse error" in parse_error
            resolution_error = await invoke_and_read("math.missing_attribute()")
            assert "Resolution error" in resolution_error
            call_error = await invoke_and_read("engine.fail()")
            assert "Call raised builtins.ValueError: call failed" in call_error

    try:
        asyncio.run(inspect_invoke_mode())
    finally:
        release.set()


def test_glow_effects_component_validates_inputs_and_runs_actions() -> None:
    """Render custom glow controls and validate each button action."""

    class FakeGlow:
        """Record the public glow actions invoked by the inspector."""

        def __init__(self) -> None:
            self.set_color = mock.Mock()
            self.activate_special_effect = mock.Mock()
            self.reset_special_effects = mock.Mock()

    glow = FakeGlow()

    class FakeEngine:
        """Expose glow through a property, as runtime adapters may."""

        @property
        def glow(self) -> FakeGlow:
            """Return the property-backed glow controller."""
            return glow

    engine = FakeEngine()
    ui = type("DebugUI", (), {})()
    ui.celune = engine
    ui._startup_log_level = "debug"
    trace = DebugCallTrace(ui)
    trace.set_enabled(True)
    trace.set_paused(True)
    host = _InspectorHost(ui, trace)

    async def inspect_glow() -> None:
        async with host.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = cast(DebugInspectorScreen, host.screen)
            roots = screen._build_component_roots()
            engine_component = next(root for root in roots if root.path == "celune")
            glow_component = next(
                child
                for child in engine_component.children
                if child.path == "celune.glow_effects"
            )
            assert glow_component.label == "Glow Effects"

            screen._selected_component = glow_component
            screen._render_component()
            await pilot.pause()

            assert screen.query_one("#debug-glow-effects").display
            assert not screen.query_one("#debug-state-table").display
            assert not screen.query_one("#debug-attributes-table").display

            color_input = screen.query_one("#debug-glow-color", Input)
            duration_input = screen.query_one("#debug-glow-duration", Input)
            validation = screen.query_one("#debug-glow-effects-validation", Static)
            for row_id, input_widget in (
                ("debug-glow-color-row", color_input),
                ("debug-glow-duration-row", duration_input),
            ):
                label = screen.query_one(f"#{row_id} Static", Static)
                assert label.region.y == input_widget.region.y
                assert label.region.height == input_widget.region.height
            for button_id in (
                "debug-glow-set",
                "debug-glow-reset-special-effects",
                "debug-glow-effect-halloween",
                "debug-glow-effect-christmas",
                "debug-glow-effect-june",
            ):
                button = screen.query_one(f"#{button_id}", Button)
                label = button.label
                assert isinstance(label, Content)
                assert button.content_region.width == cell_len(label.plain) + 2

            color_input.value = "#12"
            duration_input.value = "2.06 s"
            await pilot.pause()
            await pilot.click("#debug-glow-set")
            await pilot.pause()
            assert "Invalid color" in _static_text(validation)
            glow.set_color.assert_not_called()

            color_input.value = "#abcdef"
            duration_input.value = "0 s"
            await pilot.pause()
            await pilot.click("#debug-glow-set")
            await pilot.pause()
            assert "Invalid duration" in _static_text(validation)
            glow.set_color.assert_not_called()

            await pilot.pause(0.25)
            color_input.value = "#baceff"
            duration_input.value = "2.06 s"
            await pilot.pause()
            await pilot.click("#debug-glow-set")
            await pilot.pause()
            glow.set_color.assert_called_once_with("#baceff", 2.06)
            assert not validation.display

            screen.on_input_changed(Input.Changed(color_input, "#12"))
            assert not validation.display
            assert _static_text(validation) == ""

            await pilot.click("#debug-glow-effect-halloween")
            await pilot.click("#debug-glow-effect-christmas")
            await pilot.click("#debug-glow-effect-june")
            await pilot.click("#debug-glow-reset-special-effects")
            assert [
                call.args[0] for call in glow.activate_special_effect.call_args_list
            ] == [
                "halloween",
                "christmas",
                "june",
            ]
            glow.reset_special_effects.assert_called_once_with()

            with (
                mock.patch.object(
                    DebugInspectorScreen, "_GLOW_VALIDATION_VISIBLE_SECONDS", 0.02
                ),
                mock.patch.object(
                    DebugInspectorScreen, "_GLOW_VALIDATION_FADE_SECONDS", 0.02
                ),
            ):
                screen._show_glow_validation_message(
                    "Invalid color. Must be a hex color."
                )
                await pilot.pause(0.12)
            assert not validation.display
            assert _static_text(validation) == ""

    asyncio.run(inspect_glow())
    assert not trace.available


def first_callback(_message: str) -> None:
    """Serve as a module-level callback for the live inspector test."""


def second_callback(_message: str) -> None:
    """Serve as a second module-level callback for the live inspector test."""


def replacement_callback(_message: str) -> None:
    """Serve as a replacement module-level callback for the live inspector test."""


def test_callback_usage_follows_outer_callback_trace_targets() -> None:
    """Use explicit inner-wrapper counts for nested runtime callbacks."""
    invoked: list[str] = []
    trace = DebugCallTrace(SimpleNamespace())
    trace.set_inspector_open(True)

    def traced_callback(message: str) -> None:
        invoked.append(message)

    def outer_callback(message: str) -> None:
        trace.record_callback_invocation(traced_callback)
        traced_callback(message)

    outer_callback._celune_callback_trace_target = traced_callback  # type: ignore[attr-defined]
    try:
        outer_callback("message")

        call_count, last_called_ns = trace.callback_usage(outer_callback)

        assert invoked == ["message"]
        assert call_count == 1
        assert last_called_ns is not None
    finally:
        trace.set_inspector_open(False)


def test_engine_callbacks_render_as_a_live_callback_viewer() -> None:
    """Show current callback handlers and update their observed call counts."""

    callback_state = SimpleNamespace(
        log_callback=first_callback,
        toast_callback=second_callback,
    )
    engine = SimpleNamespace(_callbacks=callback_state, log_level="debug")
    ui = SimpleNamespace(celune=engine, _startup_log_level="debug")
    trace = DebugCallTrace(ui)
    trace.set_enabled(True)
    trace.set_paused(True)
    host = _InspectorHost(ui, trace)

    async def inspect_callbacks() -> None:
        async with host.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = cast(DebugInspectorScreen, host.screen)
            engine_component = next(
                component
                for component in screen._build_component_roots()
                if component.path == "celune"
            )
            callback_component = next(
                component
                for component in engine_component.children
                if component.path == "celune._callbacks"
            )
            screen._selected_component = callback_component
            screen._render_component()
            await pilot.pause()

            table = screen.query_one("#debug-callback-table", DataTable)
            assert screen.query_one("#debug-callback-viewer").display
            assert not screen.query_one("#debug-state-table").display
            assert not screen.query_one("#debug-attributes-table").display
            assert table.row_count == 2
            assert screen._selected_callback_name == "log_callback"
            assert "first_callback" in (screen._shown_callback_detail or "")

            trace.set_paused(False)
            callback_state.log_callback("first message")
            callback_state.log_callback("second message")
            for _ in range(40):
                await pilot.pause(0.05)
                if screen._callback_entries["log_callback"].call_count == 2:
                    break

            callback_record = screen._callback_entries["log_callback"]
            assert callback_record.call_count == 2
            assert callback_record.last_called_ns is not None
            assert screen._callback_row_values["log_callback"] == (
                "first_callback",
                "2",
            )

            trace.set_paused(True)
            callback_state.log_callback = replacement_callback
            screen._render_component()
            await pilot.pause()

            assert table.row_count == 2
            assert "replacement_callback" in (screen._shown_callback_detail or "")
            assert screen._callback_entries["log_callback"].call_count == 0

            trace.set_paused(False)
            callback_state.log_callback("replacement message")
            for _ in range(40):
                await pilot.pause(0.05)
                if screen._callback_entries["log_callback"].call_count == 1:
                    break

            callback_record = screen._callback_entries["log_callback"]
            assert callback_record.call_count == 1
            assert callback_record.last_called_ns is not None
            assert screen._callback_row_values["log_callback"] == (
                "replacement_callback",
                "1",
            )

    asyncio.run(inspect_callbacks())
    assert not trace.available
