# SPDX-License-Identifier: Apache-2.0
"""Tests for the Audition Textual workspace and preview processing."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, cast
from collections.abc import Callable, Mapping

import pytest
import numpy as np
from rich.text import Text as RichText
from textual.content import Content
from textual.widgets import Input, Label, Static, TextArea, Tooltip

from celune.celune import Celune
from celune.cedts.middle import MiddleSlot
from celune.i18n import string
from celune.cedts.vpipe import VBackendPipe
from celune.ui.app import Button as CeluneStandardButton
from celune.ui.app import CeluneUI
from celune.audition.types import (
    VoiceDesignBatch,
    VoiceDesignProgress,
    VoiceDesignRequest,
    VoiceDesignTake,
)
from celune.ui.buttons import CeluneButton
from celune.typing.aliases import LogCallback
from celune.typing.common import JSONSerializable
from celune.ui.audition import AuditionScreen, level_matched_preview
from .fixtures import reset_ui_singletons


def _rendered_text(widget: Static) -> str:
    """Return a Textual widget's stored content as plain text."""
    content = widget.content
    if isinstance(content, str):
        return content
    if isinstance(content, (Content, RichText)):
        return content.plain
    raise AssertionError(f"Expected plain text content, found {type(content).__name__}")


def _engine() -> Celune:
    """Return a small engine-shaped object without starting runtime services."""
    engine = SimpleNamespace(
        mode="agent",
        config={"vram": "high"},
        tts_backend="qwen3",
        current_voice="celeste",
        locked=False,
        playback_done=threading.Event(),
        backend_pipe=VBackendPipe(),
    )
    engine.playback_done.set()
    return cast(Celune, engine)


def _fake_batch(request: VoiceDesignRequest) -> VoiceDesignBatch:
    """Build three short, normalized take records for UI-only verification."""
    audio = np.full(24_000, 0.05, dtype=np.float32)
    takes = (
        VoiceDesignTake("A", 501, audio.copy(), 24_000),
        VoiceDesignTake("B", 502, audio.copy(), 24_000),
        VoiceDesignTake("C", 503, audio.copy(), 24_000),
    )
    return VoiceDesignBatch(
        request=request,
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        model_revision="a" * 40,
        license_id="apache-2.0",
        generated_at="2026-12-18T12:00:00+00:00",
        takes=takes,
    )


def test_level_matched_preview_uses_a_bounded_float32_copy() -> None:
    """Match quiet preview audio without mutating the saved take."""
    source = np.asarray([0.01, -0.02, 0.015], dtype=np.float32)
    original = source.copy()

    preview = level_matched_preview(source)

    assert preview.dtype == np.float32
    assert not np.shares_memory(preview, source)
    assert np.array_equal(source, original)
    assert float(np.max(np.abs(preview))) <= 0.95
    assert np.isclose(np.sqrt(np.mean(np.square(preview))), 0.1, atol=1e-6)


@pytest.mark.parametrize("size", ((95, 28), (110, 32), (128, 40), (145, 50)))
def test_audition_screen_returns_to_speech_without_changing_voice(
    size: tuple[int, int],
) -> None:
    """Expose the active delivery read-only and preserve the engine on Escape."""
    ui = CeluneUI()
    cleanup_order: list[str] = []

    async def run() -> None:
        async with ui.run_test(size=size) as pilot:
            ui.celune = _engine()
            ui.celune_ready = True
            await pilot.press("f4")
            await pilot.pause()

            screen = cast(AuditionScreen, ui.screen)
            header = screen.query_one("#audition-header", Label)
            assert _rendered_text(header) == "Voice Design Audition"
            intro = screen.query_one("#audition-intro", Static)
            assert _rendered_text(intro) == (
                "Describe a voice and sample, then generate three takes."
            )
            assert not screen.query("#audition-delivery")
            status = screen.query_one("#audition-status", Static)
            footer = screen.query_one("#audition-footer")
            back_hint = screen.query_one("#audition-back", Static)
            assert _rendered_text(status) == "Ready to generate."
            assert _rendered_text(back_hint) == "ESC back"
            assert status.region.height == 1
            assert status.region.y == back_hint.region.y
            assert status.region.x < back_hint.region.x
            frame = screen.query_one("#audition-frame")
            results_panel = screen.query_one("#audition-results-panel")
            assert footer.region.bottom <= size[1]
            assert status.region.x == footer.region.x
            assert back_hint.region.right == footer.region.right
            assert results_panel.region.right - back_hint.region.right == 2
            assert not screen.query("#audition-progress")
            assert not screen.query("#audition-progress-bar")
            assert not screen.query("#audition-help")
            assert len(screen.BINDINGS) == 1
            binding = screen.BINDINGS[0]
            assert not isinstance(binding, tuple)
            assert binding.key == "escape"
            screen._show_generation_progress(
                VoiceDesignProgress("A", 1, 3, 24_000, 24_000)
            )
            assert _rendered_text(status) == "Take A, 1/3: 1.0s generated"
            take_buttons = [
                screen.query_one(f"#audition-take-{label}", CeluneStandardButton)
                for label in ("a", "b", "c")
            ]
            assert all(button.disabled for button in take_buttons)
            assert all(
                button.styles.border.top[0] == "round" for button in take_buttons
            )
            assert all(button.styles.text_opacity == 0.6 for button in take_buttons)
            results_panel = screen.query_one("#audition-results-panel")
            assert frame.content_region.right == size[0] - 2
            assert results_panel.region.right == frame.content_region.right
            assert all(
                button.region.x == results_panel.content_region.x
                and button.region.right <= results_panel.content_region.right
                for button in take_buttons
            )
            take_actions = screen.query_one("#audition-take-actions")
            takes_heading = screen.query_one("#audition-takes-heading", Static)
            takes_header = screen.query_one("#audition-takes-header")
            if takes_header.has_class("compact"):
                assert take_actions.region.y >= takes_heading.region.bottom
            else:
                assert take_actions.region.y == takes_heading.region.y
            assert take_actions.region.bottom <= results_panel.region.bottom
            assert all(
                button.region.height == 3
                and button.region.y >= take_actions.region.bottom
                for button in take_buttons
            )
            brief_label = screen.query_one("#audition-brief-label", Static)
            input_panel = screen.query_one("#audition-input-panel")
            assert input_panel.region.x - frame.region.x == 2
            assert frame.region.right - results_panel.region.right == 2
            assert status.region.x == input_panel.region.x + 2
            assert results_panel.region.right - back_hint.region.right == 2
            assert input_panel.region.bottom == footer.region.y
            assert results_panel.region.bottom == footer.region.y
            assert input_panel.region.y <= brief_label.region.y
            assert brief_label.region.bottom <= input_panel.region.bottom
            assert screen.query_one("#audition-brief", TextArea)
            assert screen.query_one("#audition-script", TextArea)
            assert screen.query_one("#audition-language")
            assert screen.query_one("#audition-draft-name", Input)
            for widget_id, key in (
                ("audition-brief", "audition.brief_tooltip"),
                ("audition-script", "audition.script_tooltip"),
                ("audition-draft-name", "audition.draft_name_tooltip"),
                ("audition-language", "audition.language_tooltip"),
                ("audition-generate", "audition.generate_tooltip"),
                ("audition-preview", "audition.preview_tooltip"),
                ("audition-details-button", "audition.details_tooltip"),
                ("audition-save-draft", "audition.save_draft_tooltip"),
                ("audition-save-pack", "audition.save_pack_tooltip"),
                ("audition-take-a", "audition.take_tooltip"),
                ("audition-take-b", "audition.take_tooltip"),
                ("audition-take-c", "audition.take_tooltip"),
            ):
                assert screen.query_one(f"#{widget_id}").tooltip == string(key)
            for button_id, label in (
                ("audition-generate", "Generate"),
                ("audition-preview", "Preview"),
                ("audition-details-button", "Details"),
                ("audition-save-draft", "Save Draft"),
                ("audition-save-pack", "Save CECHAR"),
            ):
                button = screen.query_one(f"#{button_id}", CeluneButton)
                assert str(button.label) == label
            generate_button = screen.query_one("#audition-generate", CeluneButton)
            preview_button = screen.query_one("#audition-preview", CeluneButton)
            details_button = screen.query_one("#audition-details-button", CeluneButton)
            save_button = screen.query_one("#audition-save-draft", CeluneButton)
            pack_button = screen.query_one("#audition-save-pack", CeluneButton)
            input_panel = screen.query_one("#audition-input-panel")
            takes_header = screen.query_one("#audition-takes-header")
            assert takes_header.has_class("compact") is (size[0] < 140)
            assert generate_button.parent is input_panel
            assert generate_button.region.right <= input_panel.region.right
            action_rows = {
                button.region.y
                for button in (
                    preview_button,
                    details_button,
                    save_button,
                    pack_button,
                )
            }
            expected_rows = 2 if take_actions.has_class("narrow") else 1
            assert len(action_rows) == expected_rows
            assert all(
                button.region.x >= take_actions.region.x
                and button.region.right <= take_actions.region.right
                for button in (
                    preview_button,
                    details_button,
                    save_button,
                    pack_button,
                )
            )
            assert not screen.query("#audition-return")
            assert not screen.query("#audition-actions")
            assert preview_button.disabled
            assert save_button.disabled
            assert pack_button.disabled

            ui.set_audition_cleanup(
                stop_preview=lambda: cleanup_order.append("preview"),
                cancel_generation=lambda: cleanup_order.append("generation"),
            )
            await pilot.press("tab")
            assert screen.focused is screen.query_one("#audition-script", TextArea)
            await pilot.press("tab")
            assert screen.focused is screen.query_one("#audition-draft-name", Input)
            await pilot.press("tab")
            assert screen.focused is screen.query_one("#audition-language", Input)
            generate_button = screen.query_one("#audition-generate", CeluneButton)
            await pilot.press("tab")
            assert screen.focused is generate_button
            await pilot.press("tab")
            assert screen.focused is screen.query_one(
                "#audition-details-button", CeluneButton
            )
            details_panel = screen.query_one("#audition-details-panel", Static)
            await pilot.press("f2")
            assert not details_panel.display
            await pilot.click("#audition-details-button")
            assert details_panel.display
            await pilot.press("escape")
            await pilot.pause()

            assert ui.active_workspace == "speech"
            assert cleanup_order == ["preview", "generation"]
            assert ui.celune.mode == "agent"
            assert ui.celune.current_voice == "celeste"
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()


def test_audition_fields_share_focus_and_actions_reset_after_pointer_leaves() -> None:
    """Use consistent field focus borders and clear action emphasis on blur."""
    ui = CeluneUI()

    async def run() -> None:
        async with ui.run_test(size=(145, 40)) as pilot:
            ui.celune = _engine()
            ui.celune_ready = True
            await pilot.press("f4")
            await pilot.pause()
            screen = cast(AuditionScreen, ui.screen)
            fields = (
                screen.query_one("#audition-brief", TextArea),
                screen.query_one("#audition-script", TextArea),
                screen.query_one("#audition-draft-name", Input),
                screen.query_one("#audition-language", Input),
            )
            screen.set_focus(None)
            await pilot.pause()
            base_border = fields[0].styles.border.top
            assert all(field.styles.border.top == base_border for field in fields)

            focused_borders = []
            for field in fields:
                screen.set_focus(field)
                await pilot.pause()
                focused_borders.append(field.styles.border.top)
            assert all(border == focused_borders[0] for border in focused_borders)
            assert focused_borders[0] != base_border

            for field in fields[:2]:
                await pilot.click(field)
                await pilot.pause()
                await pilot.click(fields[2])
                await pilot.pause()
                cursor_line = field.get_component_rich_style(
                    "text-area--cursor-line", partial=True
                )
                assert cursor_line.bgcolor is None

            action_buttons = tuple(
                screen.query_one(f"#{button_id}", CeluneButton)
                for button_id in (
                    "audition-preview",
                    "audition-details-button",
                    "audition-save-draft",
                    "audition-save-pack",
                )
            )
            for button in action_buttons:
                button.disabled = False
            details_button = action_buttons[1]
            action_border = details_button.styles.border.top
            focused_action_borders = []
            for button in action_buttons:
                screen.set_focus(button)
                await pilot.pause()
                focused_action_borders.append(button.styles.border.top)
            assert all(
                border == focused_action_borders[0] for border in focused_action_borders
            )
            assert focused_action_borders[0] != action_border

            await pilot.hover(details_button)
            await pilot.pause()
            assert details_button.styles.border.top != action_border
            await pilot.click(details_button)
            assert screen.focused is None
            await pilot.hover(fields[0])
            await pilot.pause(0.3)
            assert details_button.styles.border.top == action_border
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()


def test_audition_tooltip_matches_toast_visual_style() -> None:
    """Keep Textual tooltips visually consistent with Celune's toasts."""
    ui = CeluneUI()

    async def run() -> None:
        async with ui.run_test(size=(110, 32), tooltips=True) as pilot:
            await pilot.pause()

            tooltip = ui.screen.query_one("#textual-tooltip", Tooltip)
            toast = ui.query_one("#celune-toast")
            assert tooltip.styles.height == toast.styles.height
            assert tooltip.styles.padding == toast.styles.padding
            assert tooltip.styles.border.top == toast.styles.border.top
            assert tooltip.styles.background == toast.styles.background
            assert tooltip.styles.color == toast.styles.color
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()


def test_audition_text_areas_expand_from_a_single_line() -> None:
    """Keep empty editors compact and grow them as the user adds lines."""
    ui = CeluneUI()

    async def run() -> None:
        async with ui.run_test(size=(110, 32)) as pilot:
            ui.celune = _engine()
            ui.celune_ready = True
            await pilot.press("f4")
            await pilot.pause()
            screen = cast(AuditionScreen, ui.screen)
            brief = screen.query_one("#audition-brief", TextArea)
            script = screen.query_one("#audition-script", TextArea)

            assert brief.region.height == 3
            assert script.region.height == 3
            brief.insert(
                "A voice with clear diction\nand a relaxed pace\nwith a warm finish"
            )
            await pilot.pause()
            assert brief.region.height > 3
            assert brief.region.height <= 8
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()


def test_audition_layout_remains_usable_at_narrow_terminal_width() -> None:
    """Keep both panes, contextual actions, and footer usable on narrow terminals."""
    ui = CeluneUI()

    async def run() -> None:
        async with ui.run_test(size=(80, 24)) as pilot:
            ui.celune = _engine()
            ui.celune_ready = True
            await pilot.press("f4")
            await pilot.pause()
            screen = cast(AuditionScreen, ui.screen)

            input_panel = screen.query_one("#audition-input-panel")
            results_panel = screen.query_one("#audition-results-panel")
            assert input_panel.region.width > 0
            assert results_panel.region.width > 0
            assert input_panel.region.right <= results_panel.region.x

            generate_button = screen.query_one("#audition-generate", CeluneButton)
            take_actions = screen.query_one("#audition-take-actions")
            preview_button = screen.query_one("#audition-preview", CeluneButton)
            details_button = screen.query_one("#audition-details-button", CeluneButton)
            save_button = screen.query_one("#audition-save-draft", CeluneButton)
            pack_button = screen.query_one("#audition-save-pack", CeluneButton)
            assert generate_button.parent is input_panel
            assert generate_button.region.right <= input_panel.region.right
            assert take_actions.has_class("narrow")
            assert take_actions.region.bottom <= results_panel.region.bottom
            action_buttons = (
                preview_button,
                details_button,
                save_button,
                pack_button,
            )
            assert len({button.region.y for button in action_buttons}) == 2
            assert all(
                button.region.x >= take_actions.region.x
                and button.region.right <= take_actions.region.right
                for button in action_buttons
            )
            assert not screen.query("#audition-return")
            assert not screen.query("#audition-actions")
            status = screen.query_one("#audition-status", Static)
            back_hint = screen.query_one("#audition-back", Static)
            footer = screen.query_one("#audition-footer")
            assert _rendered_text(status) == "Ready to generate."
            assert _rendered_text(back_hint) == "ESC back"
            assert status.region.height == 1
            assert status.region.bottom <= 24
            assert back_hint.region.bottom <= 24
            assert status.region.x == footer.region.x
            results_panel = screen.query_one("#audition-results-panel")
            frame = screen.query_one("#audition-frame")
            input_panel = screen.query_one("#audition-input-panel")
            assert input_panel.region.x - frame.region.x == 2
            assert frame.region.right - results_panel.region.right == 2
            assert status.region.x == input_panel.region.x + 2
            assert back_hint.region.right == footer.region.right
            assert results_panel.region.right - back_hint.region.right == 2

            input_panel.scroll_to_widget(
                generate_button, animate=False, force=True, immediate=True
            )
            await pilot.pause()
            assert generate_button.region.bottom <= input_panel.region.bottom
            await pilot.click("#audition-generate")
            assert screen.focused is generate_button
            assert not generate_button.disabled
            assert preview_button.disabled
            assert save_button.disabled
            assert pack_button.disabled
            assert ui.celune.current_voice == "celeste"
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()


def test_generation_button_runs_the_service_off_the_textual_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collect inputs and update the take cards from a background result."""
    generated_request: Optional[VoiceDesignRequest] = None
    received_middle_slots: list[Optional[MiddleSlot]] = []
    generated = threading.Event()
    saved_drafts: list[tuple[VoiceDesignBatch, int, str]] = []
    saved_packs: list[tuple[VoiceDesignBatch, int, str]] = []

    class FakeGenerator:
        """Stand in for the already-tested VoiceDesign service."""

        def __init__(
            self,
            config: Mapping[str, JSONSerializable],
            log: LogCallback,
            *,
            startup_progress_callback: Optional[Callable[[str], None]] = None,
            middle_slot: Optional[MiddleSlot] = None,
        ) -> None:
            self.config = config
            self.log = log
            self.startup_progress_callback = startup_progress_callback
            self.middle_slot = middle_slot
            received_middle_slots.append(middle_slot)

        @staticmethod
        def generate(
            request: VoiceDesignRequest,
            *,
            progress_callback: Optional[Callable[[VoiceDesignProgress], None]] = None,
        ) -> VoiceDesignBatch:
            """Capture the request and return a fake three-take result."""
            nonlocal generated_request
            generated_request = request
            if progress_callback is not None:
                progress_callback(VoiceDesignProgress("A", 1, 3, 24_000, 24_000))
            result = _fake_batch(request)
            generated.set()
            return result

        def cancel(self) -> None:
            """Accept cancellation during the UI test."""

    monkeypatch.setattr(
        "celune.audition.generation.VoiceDesignGenerator",
        FakeGenerator,
    )
    ui = CeluneUI()

    async def run() -> None:
        async with ui.run_test(size=(110, 32)) as pilot:
            ui.celune = _engine()
            ui.celune_ready = True
            await pilot.press("f4")
            await pilot.pause()
            screen = cast(AuditionScreen, ui.screen)
            screen.query_one("#audition-brief", TextArea).load_text(
                "A clear, calm voice with measured pacing."
            )
            screen.query_one("#audition-script", TextArea).load_text(
                "A shared sample for each take."
            )
            screen.query_one("#audition-language", Input).value = "en"
            input_panel = screen.query_one("#audition-input-panel")
            input_panel.scroll_to(y=input_panel.max_scroll_y, animate=False, force=True)
            await pilot.pause()

            await pilot.click("#audition-generate")
            for _ in range(20):
                await pilot.pause(0.05)
                if not screen.query_one(
                    "#audition-take-a", CeluneStandardButton
                ).disabled:
                    break

            assert generated.is_set()
            assert generated_request is not None
            assert received_middle_slots == [ui.celune.backend_pipe.middle_batch]
            assert (
                generated_request.brief == "A clear, calm voice with measured pacing."
            )
            assert generated_request.script == "A shared sample for each take."
            assert generated_request.language == "en"
            for label in ("a", "b", "c"):
                button = screen.query_one(
                    f"#audition-take-{label}", CeluneStandardButton
                )
                assert not button.disabled
                assert f"Take {label.upper()}" in str(button.label)

            queued_chunks: list[np.ndarray] = []
            finished_sources: list[Optional[int]] = []

            def queue_audio(
                engine: Celune,
                audio: np.ndarray,
                sample_rate: int,
                label_val: str,
                *,
                source_id: Optional[int] = None,
                generation: Optional[int] = None,
                low_latency: bool = False,
                reset_ready_announcement: bool = False,
            ) -> Optional[int]:
                """Record one preview chunk without touching audio hardware."""
                del engine
                del sample_rate
                del label_val
                del source_id
                del generation
                del low_latency
                del reset_ready_announcement
                queued_chunks.append(audio)
                return 42

            def finish_audio(engine: Celune, source_id: Optional[int]) -> None:
                """Record the playback source completion request."""
                del engine
                finished_sources.append(source_id)

            monkeypatch.setattr(
                "celune.pipeline.submission.queue_streaming_sfx_audio",
                queue_audio,
            )
            monkeypatch.setattr(
                "celune.pipeline.submission.finish_streaming_sfx_audio",
                finish_audio,
            )
            screen.action_preview()
            for _ in range(20):
                await pilot.pause(0.05)
                if queued_chunks:
                    screen.stop_preview()
                if finished_sources:
                    break
            await pilot.pause()
            assert queued_chunks
            assert finished_sources == [42]
            assert "Preview" in str(
                screen.query_one("#audition-preview", CeluneButton).label
            )

            def save_draft(
                batch: VoiceDesignBatch,
                take_index: int,
                name: str,
            ) -> Path:
                """Record the selected result without writing a real draft."""
                saved_drafts.append((batch, take_index, name))
                return Path("saved-drafts") / "draft"

            monkeypatch.setattr(
                "celune.audition.drafts.save_voice_design_draft",
                save_draft,
            )
            take_b = screen.query_one("#audition-take-b", CeluneStandardButton)
            await pilot.click("#audition-take-b")
            await pilot.pause()
            assert screen.focused is None
            assert take_b.has_class("selected")
            await pilot.hover("#audition-brief")
            await pilot.pause()
            selected_border = take_b.styles.border.top[1]
            screen.set_focus(take_b)
            await pilot.pause()
            assert screen.focused is take_b
            assert take_b.has_class("selected")
            assert take_b.styles.border.top[1] == selected_border
            screen.set_focus(None)
            await pilot.hover(take_b)
            await pilot.pause()
            assert take_b.is_mouse_over
            assert take_b.has_class("selected")
            screen.query_one("#audition-draft-name", Input).value = "Celeste warm"
            await pilot.click("#audition-save-draft")
            for _ in range(20):
                await pilot.pause(0.05)
                if (
                    saved_drafts
                    and not screen.query_one(
                        "#audition-save-draft", CeluneButton
                    ).disabled
                ):
                    break

            assert saved_drafts[0][1:] == (1, "Celeste warm")
            assert saved_drafts[0][0].takes[1].seed == 502
            assert "Draft saved: Celeste warm" in _rendered_text(
                screen.query_one("#audition-status", Static)
            )

            def save_pack(
                batch: VoiceDesignBatch,
                take_index: int,
                name: str,
            ) -> Path:
                """Record the selected result without writing a real pack."""
                saved_packs.append((batch, take_index, name))
                return Path("saved-packs") / "rook.cechar"

            monkeypatch.setattr(
                "celune.audition.pack.save_voice_design_pack",
                save_pack,
            )
            screen.query_one("#audition-draft-name", Input).value = "Rook pack"
            await pilot.click("#audition-save-pack")
            for _ in range(20):
                await pilot.pause(0.05)
                if (
                    saved_packs
                    and not screen.query_one(
                        "#audition-save-pack", CeluneButton
                    ).disabled
                ):
                    break
            assert saved_packs[0][1:] == (1, "Rook pack")
            assert "CECHAR v5 saved: Rook pack" in _rendered_text(
                screen.query_one("#audition-status", Static)
            )

            def fail_save(
                batch: VoiceDesignBatch,
                take_index: int,
                name: str,
            ) -> Path:
                """Simulate a local filesystem failure for the status path."""
                del batch
                del take_index
                del name
                raise OSError("read-only storage")

            monkeypatch.setattr(
                "celune.audition.drafts.save_voice_design_draft",
                fail_save,
            )
            screen.action_save_draft()
            for _ in range(20):
                await pilot.pause(0.05)
                if not screen.query_one("#audition-save-draft", CeluneButton).disabled:
                    break
            assert "Draft could not be saved" in _rendered_text(
                screen.query_one("#audition-status", Static)
            )
            assert ui.celune.mode == "agent"
            assert ui.celune.current_voice == "celeste"
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()
