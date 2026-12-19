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
from textual.widgets import Input, Label, Static, TextArea

from celune.celune import Celune
from celune.ui.app import CeluneUI
from celune.cedts.vpipe import VBackendPipe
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


def _engine() -> Celune:
    """Return a small engine-shaped object without starting runtime services."""
    engine = SimpleNamespace(
        mode="agent",
        config={"vram": "high"},
        tts_backend="qwen3",
        backend_pipe=VBackendPipe(),
        current_voice="celeste",
        locked=False,
        playback_done=threading.Event(),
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


def test_audition_screen_returns_to_speech_without_changing_voice() -> None:
    """Expose the active delivery read-only and preserve the engine on Escape."""
    ui = CeluneUI()
    cleanup_order: list[str] = []

    async def run() -> None:
        async with ui.run_test(size=(110, 32)) as pilot:
            ui.celune = _engine()
            ui.celune_ready = True
            await pilot.press("f4")
            await pilot.pause()

            screen = cast(AuditionScreen, ui.screen)
            header = screen.query_one("#audition-header", Label)
            assert str(header.render()) == "Voice Design Audition"
            intro = screen.query_one("#audition-intro", Static)
            assert str(intro.render()) == (
                "Describe a voice and sample, then generate three takes."
            )
            assert not screen.query("#audition-delivery")
            assert str(screen.query_one("#audition-status", Static).render()) == ""
            take_buttons = [
                screen.query_one(f"#audition-take-{label}", CeluneButton)
                for label in ("a", "b", "c")
            ]
            assert all(button.disabled for button in take_buttons)
            assert all(button.styles.text_opacity == 0.6 for button in take_buttons)
            assert all(
                button.styles.border.top[0] == "round" for button in take_buttons
            )
            results_panel = screen.query_one("#audition-results-panel")
            take_actions = screen.query_one("#audition-take-actions")
            assert (
                take_actions.region.y
                > screen.query_one("#audition-takes-heading", Static).region.y
            )
            assert take_actions.region.bottom <= results_panel.region.bottom
            assert all(
                button.region.height == 3
                and button.region.y >= take_actions.region.bottom
                for button in take_buttons
            )
            brief_label = screen.query_one("#audition-brief-label", Static)
            input_panel = screen.query_one("#audition-input-panel")
            assert input_panel.region.y <= brief_label.region.y
            assert brief_label.region.bottom <= input_panel.region.bottom
            assert screen.query_one("#audition-brief", TextArea)
            assert screen.query_one("#audition-script", TextArea)
            assert screen.query_one("#audition-language")
            assert screen.query_one("#audition-draft-name", Input)
            for button_id, label in (
                ("audition-generate", "Generate"),
                ("audition-preview", "Preview"),
                ("audition-details-button", "Details"),
                ("audition-save-draft", "Save Draft"),
                ("audition-return", "Return"),
            ):
                button = screen.query_one(f"#{button_id}", CeluneButton)
                assert str(button.label) == label
            generate_button = screen.query_one("#audition-generate", CeluneButton)
            preview_button = screen.query_one("#audition-preview", CeluneButton)
            details_button = screen.query_one("#audition-details-button", CeluneButton)
            save_button = screen.query_one("#audition-save-draft", CeluneButton)
            return_button = screen.query_one("#audition-return", CeluneButton)
            input_panel = screen.query_one("#audition-input-panel")
            header_container = screen.query_one("#audition-header-container")
            assert generate_button.parent is input_panel
            assert generate_button.region.right <= input_panel.region.right
            assert preview_button.region.y == details_button.region.y
            assert preview_button.region.y == save_button.region.y
            assert all(
                button.region.x >= take_actions.region.x
                and button.region.right <= take_actions.region.right
                for button in (preview_button, details_button, save_button)
            )
            assert return_button.region.y == header_container.region.y
            assert return_button.region.right <= header_container.region.right
            assert not screen.query("#audition-actions")
            help_line = screen.query_one("#audition-help", Static)
            assert str(help_line.render()) == (
                "F5 Generate ・Space Preview ・F2 Details ・F6 Save Draft ・Esc Return"
            )
            assert help_line.region.right == 109
            assert help_line.region.bottom == 31
            assert screen.query_one("#audition-preview", CeluneButton).disabled
            assert screen.query_one("#audition-save-draft", CeluneButton).disabled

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
            await pilot.press("tab")
            assert screen.focused is screen.query_one("#audition-return", CeluneButton)
            await pilot.press("f2")
            assert screen.query_one("#audition-details-panel", Static).display
            await pilot.press("escape")
            await pilot.pause()

            assert ui.active_workspace == "speech"
            assert cleanup_order == ["preview", "generation"]
            assert ui.celune is not None
            assert ui.celune.mode == "agent"
            assert ui.celune.current_voice == "celeste"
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
            return_button = screen.query_one("#audition-return", CeluneButton)
            header_container = screen.query_one("#audition-header-container")
            assert generate_button.parent is input_panel
            assert generate_button.region.right <= input_panel.region.right
            assert preview_button.region.y == details_button.region.y
            assert preview_button.region.y == save_button.region.y
            assert take_actions.region.bottom <= results_panel.region.bottom
            assert return_button.region.y == header_container.region.y
            assert return_button.region.right <= header_container.region.right
            assert not screen.query("#audition-actions")
            help_line = screen.query_one("#audition-help", Static)
            assert help_line.region.right == 79
            assert help_line.region.bottom == 23

            input_panel.scroll_to(y=input_panel.max_scroll_y, animate=False, force=True)
            await pilot.pause()
            assert generate_button.region.bottom <= input_panel.region.bottom
            await pilot.click("#audition-generate")
            assert screen.focused is generate_button
            assert not generate_button.disabled
            assert preview_button.disabled
            assert save_button.disabled
            assert ui.celune is not None
            assert ui.celune.current_voice == "celeste"
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()


@pytest.mark.parametrize(
    "size",
    ((110, 32), (90, 28), (80, 24), (120, 40)),
)
def test_audition_uses_rightmost_cell_and_insets_footer(
    size: tuple[int, int],
) -> None:
    """Keep the takes pane and footer aligned in terminal-cell coordinates."""
    ui = CeluneUI()

    async def run() -> None:
        async with ui.run_test(size=size) as pilot:
            ui.celune = _engine()
            ui.celune_ready = True
            await pilot.press("f4")
            await pilot.pause()
            screen = cast(AuditionScreen, ui.screen)
            input_panel = screen.query_one("#audition-input-panel")
            results_panel = screen.query_one("#audition-results-panel")
            help_line = screen.query_one("#audition-help")
            take_buttons = [
                screen.query_one(f"#audition-take-{label}", CeluneButton)
                for label in ("a", "b", "c")
            ]

            assert input_panel.region.width > 0
            assert results_panel.region.width > 0
            assert input_panel.region.right <= results_panel.region.x
            assert results_panel.region.right == size[0] - 1
            assert help_line.content_region.right == results_panel.region.right - 1
            assert all(
                button.region.x == results_panel.content_region.x
                and button.region.right <= results_panel.content_region.right
                and button.region.height == 3
                for button in take_buttons
            )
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
    received_backend_pipe: Optional[VBackendPipe] = None
    generated = threading.Event()
    saved_drafts: list[tuple[VoiceDesignBatch, int, str]] = []

    class FakeGenerator:
        """Stand in for the already-tested VoiceDesign service."""

        def __init__(
            self,
            config: Mapping[str, JSONSerializable],
            log: LogCallback,
            *,
            startup_progress_callback: Optional[Callable[[str], None]] = None,
            backend_pipe: Optional[VBackendPipe] = None,
        ) -> None:
            nonlocal received_backend_pipe
            self.config = config
            self.log = log
            self.startup_progress_callback = startup_progress_callback
            self.backend_pipe = backend_pipe
            received_backend_pipe = backend_pipe

        def generate(
            self,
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

            await pilot.press("f5")
            for _ in range(20):
                await pilot.pause(0.05)
                if not screen.query_one("#audition-take-a", CeluneButton).disabled:
                    break

            assert generated.is_set()
            assert generated_request is not None
            assert ui.celune is not None
            assert received_backend_pipe is ui.celune.backend_pipe
            assert (
                generated_request.brief == "A clear, calm voice with measured pacing."
            )
            assert generated_request.script == "A shared sample for each take."
            assert generated_request.language == "en"
            for label in ("a", "b", "c"):
                button = screen.query_one(f"#audition-take-{label}", CeluneButton)
                assert not button.disabled
                assert f"Take {label.upper()}" in str(button.label)

            queued_chunks: list[np.ndarray] = []
            finished_sources: list[Optional[int]] = []

            def queue_audio(
                engine: Celune,
                audio: np.ndarray,
                sample_rate: int,
                label: str,
                *,
                source_id: Optional[int] = None,
                generation: Optional[int] = None,
                low_latency: bool = False,
                reset_ready_announcement: bool = False,
            ) -> Optional[int]:
                """Record one preview chunk without touching audio hardware."""
                del engine
                del sample_rate
                del label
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
            take_b = screen.query_one("#audition-take-b", CeluneButton)
            normal_color = take_b.styles.color
            normal_border = take_b.styles.border.top[1]
            assert not take_b.disabled
            await pilot.click("#audition-take-b")
            assert screen.focused is None
            assert take_b.styles.color != normal_color
            assert take_b.styles.border.top[1] != normal_border
            assert take_b.has_class("selected")

            await pilot.hover("#audition-brief")
            await pilot.pause()
            selected_border = take_b.styles.border.top[1]
            screen.set_focus(take_b)
            await pilot.pause()
            assert screen.focused is take_b
            assert take_b.styles.border.top[1] != selected_border
            screen.set_focus(None)
            await pilot.hover(take_b)
            await pilot.pause()
            assert take_b.is_mouse_over
            assert take_b.styles.border.top[1] != selected_border
            screen.query_one("#audition-draft-name", Input).value = "Celeste warm"
            await pilot.press("f6")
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
            assert "Saved take B" in str(
                screen.query_one("#audition-status", Static).render()
            )

            screen.query_one("#audition-draft-name", Input).value = "Celeste alt"
            await pilot.click("#audition-save-draft")
            for _ in range(20):
                await pilot.pause(0.05)
                if (
                    len(saved_drafts) == 2
                    and not screen.query_one(
                        "#audition-save-draft", CeluneButton
                    ).disabled
                ):
                    break
            assert saved_drafts[1][1:] == (1, "Celeste alt")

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
            await pilot.press("f6")
            for _ in range(20):
                await pilot.pause(0.05)
                if not screen.query_one("#audition-save-draft", CeluneButton).disabled:
                    break
            assert "Draft could not be saved" in str(
                screen.query_one("#audition-status", Static).render()
            )
            assert ui.celune is not None
            assert ui.celune.mode == "agent"
            assert ui.celune.current_voice == "celeste"
            ui.celune = None

    try:
        asyncio.run(run())
    finally:
        reset_ui_singletons()
