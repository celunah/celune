# SPDX-License-Identifier: Apache-2.0
"""Textual workspace for isolated Audition voice design."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Optional

from textual import events
from textual.app import ComposeResult
from textual.screen import ModalScreen
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, Label, Static, TextArea

from ..i18n import string
from .app import Button as CeluneStandardButton
from .buttons import CeluneButton

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from .app import CeluneUI
    from ..celune import Celune
    from ..audition.types import (
        VoiceDesignBatch,
        VoiceDesignProgress,
        VoiceDesignRequest,
        VoiceDesignTake,
    )
    from ..audition.generation import VoiceDesignGenerator

__all__ = ["AuditionScreen", "level_matched_preview"]

_LABELS = ("A", "B", "C")
_PREVIEW_TARGET_RMS = 0.1
_PREVIEW_PEAK_CEILING = 0.95
_PREVIEW_MAX_GAIN = 8.0
_PREVIEW_CHUNK_SECONDS = 0.25


class AuditionScreen(ModalScreen[None]):
    """Edit one voice brief and preview three isolated model takes."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding(
            "escape",
            "return_to_speech",
            string("audition.return"),
            priority=True,
        ),
    ]
    DEFAULT_CSS = """
    AuditionScreen {
        align: center middle;
        background: $background;
        color: $foreground;
    }
    #audition-frame {
        width: 100%;
        height: 100%;
        padding: 0 2 0 2;
        background: $background;
    }
    #audition-header-container {
        height: 3;
        width: 1fr;
        layout: horizontal;
        align: center middle;
        margin-left: 2;
        margin-right: 2;
        margin-top: 1;
    }
    #audition-header {
        width: auto;
        content-align: center middle;
        color: $primary;
        text-style: bold;
        padding: 0 2;
    }
    #audition-intro {
        height: 1;
        color: $foreground;
    }
    #audition-content {
        width: 100%;
        min-width: 0;
        height: 1fr;
        min-height: 10;
        max-height: 1fr;
    }
    #audition-input-panel,
    #audition-results-panel {
        height: 1fr;
        min-height: 10;
        max-height: 1fr;
        border: round $secondary;
        padding: 1;
        overflow-y: auto;
    }
    .audition-spacer {
        width: 1fr;
        height: 1fr;
        min-height: 0;
    }
    #audition-input-panel {
        width: 42%;
        min-width: 28;
        margin-right: 1;
    }
    #audition-results-panel {
        width: 1fr;
        min-width: 0;
        margin-right: 0;
    }
    #audition-brief-label,
    #audition-script-label {
        height: 1;
        color: $primary;
        text-style: bold;
    }
    #audition-takes-header {
        height: 3;
        layout: horizontal;
        align: center middle;
    }
    #audition-takes-header.compact {
        height: auto;
        layout: vertical;
        align: left top;
    }
    #audition-takes-heading {
        width: auto;
        height: 1;
        margin-right: 1;
        color: $primary;
        text-style: bold;
    }
    #audition-brief,
    #audition-script {
        width: 1fr;
        height: auto;
        min-height: 3;
        max-height: 8;
    }
    #audition-draft-name,
    #audition-language {
        height: 3;
    }
    #audition-brief,
    #audition-script,
    #audition-draft-name,
    #audition-language {
        border: round $secondary;
        background: $background;
    }
    #audition-brief:hover,
    #audition-script:hover,
    #audition-draft-name:hover,
    #audition-language:hover,
    #audition-brief:focus,
    #audition-script:focus,
    #audition-draft-name:focus,
    #audition-language:focus {
        border: round $foreground;
        background: $background;
        background-tint: transparent;
        tint: transparent;
    }
    #audition-brief .text-area--cursor-line,
    #audition-script .text-area--cursor-line {
        background: transparent;
    }
    #audition-brief .text-area--placeholder,
    #audition-script .text-area--placeholder,
    #audition-draft-name .input--placeholder,
    #audition-language .input--placeholder {
        color: $secondary;
    }
    .audition-take {
        width: 1fr;
        height: 3;
        margin-left: 0;
        margin-bottom: 1;
        border: round $secondary;
        background: $surface;
        color: $foreground;
    }
    .audition-take.selected {
        border: round $primary;
        color: $primary;
    }
    .audition-take-summary {
        height: 1;
        margin-left: 1;
        color: $secondary;
    }
    #audition-details-panel {
        display: none;
        height: auto;
        max-height: 8;
        margin-top: 1;
        padding: 1;
        border: round $primary;
        color: $foreground;
        overflow-y: auto;
    }
    #audition-draft-name-label,
    #audition-language-label {
        height: 1;
        color: $primary;
        text-style: bold;
    }
    #audition-footer {
        width: 1fr;
        height: 1;
        margin: 0 2 1 2;
        layout: horizontal;
    }
    #audition-status {
        width: 1fr;
        min-width: 0;
        height: 1;
        color: $primary;
        content-align: left middle;
        overflow-x: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #audition-back {
        width: 8;
        min-width: 8;
        height: 1;
        margin-left: 2;
        color: $secondary;
        content-align: right middle;
        text-wrap: nowrap;
    }
    #audition-generate {
        width: 1fr;
        height: 3;
        border: round $primary;
        margin-top: 1;
        text-align: center;
        background: $background;
    }
    #audition-take-actions {
        width: 1fr;
        height: 3;
        layout: horizontal;
        align: right middle;
    }
    #audition-take-actions.narrow {
        height: 6;
        layout: grid;
        grid-size: 2 2;
        grid-columns: 1fr 1fr;
        grid-rows: 3 3;
    }
    #audition-take-actions Button {
        width: auto;
        min-width: 0;
        height: 3;
        border: round $primary;
        margin-left: 1;
        text-align: center;
        background: $background;
    }
    #audition-take-actions.narrow Button {
        width: 1fr;
        margin-left: 0;
    }
    .audition-action-row Button:disabled,
    .audition-take:disabled {
        text-opacity: 0.6;
        pointer: not-allowed;
    }
    Button.audition-take:disabled {
        border: round $secondary;
        background: $surface;
        color: $foreground;
    }
    Button.audition-take:disabled.selected {
        border: round $primary;
        color: $primary;
    }
    Button.audition-take:focus {
        border: round $foreground;
        background: $surface;
        background-tint: transparent;
        tint: transparent;
    }
    """

    def __init__(self, ui: CeluneUI) -> None:
        """Store the owner UI and initialize transient workspace state."""
        super().__init__()
        self._ui = ui
        self._batch: Optional[VoiceDesignBatch] = None
        self._generator: Optional[VoiceDesignGenerator] = None
        self._generation_thread: Optional[threading.Thread] = None
        self._generation_cancelled = threading.Event()
        self._saving = False
        self._draft_thread: Optional[threading.Thread] = None
        self._pack_thread: Optional[threading.Thread] = None
        self._preview_stop = threading.Event()
        self._preview_thread: Optional[threading.Thread] = None
        self._preview_active = False
        self._selected_index = 0
        self._details_visible = False

    def compose(self) -> ComposeResult:
        """Build the voice brief, shared script, takes, and visible controls."""
        with Vertical(id="audition-frame"):
            with Horizontal(id="audition-header-container"):
                yield Label("", classes="line")
                yield Label(string("audition.title"), id="audition-header")
                yield Label("", classes="line")
            yield Static(string("audition.status_ready"), id="audition-intro")
            with Horizontal(id="audition-content"):
                with Vertical(id="audition-input-panel"):
                    yield Static("", classes="audition-spacer")
                    yield Static(
                        string("audition.brief_label"), id="audition-brief-label"
                    )
                    yield TextArea(
                        id="audition-brief",
                        placeholder=string("audition.brief_placeholder"),
                        tooltip=string("audition.brief_tooltip"),
                    )
                    yield Static(
                        string("audition.script_label"), id="audition-script-label"
                    )
                    yield TextArea(
                        id="audition-script",
                        placeholder=string("audition.script_placeholder"),
                        tooltip=string("audition.script_tooltip"),
                    )
                    yield Static(
                        string("audition.draft_name_label"),
                        id="audition-draft-name-label",
                    )
                    yield Input(
                        value=string("audition.draft_name_default"),
                        id="audition-draft-name",
                        placeholder=string("audition.draft_name_placeholder"),
                        tooltip=string("audition.draft_name_tooltip"),
                    )
                    yield Static(
                        string("audition.language_label"),
                        id="audition-language-label",
                    )
                    yield Input(
                        value=string("audition.language_default"),
                        id="audition-language",
                        placeholder=string("audition.language_placeholder"),
                        tooltip=string("audition.language_tooltip"),
                    )
                    yield CeluneButton(
                        string("audition.generate"),
                        id="audition-generate",
                        tooltip=string("audition.generate_tooltip"),
                    )
                    yield Static("", classes="audition-spacer")
                with Vertical(id="audition-results-panel"):
                    with Horizontal(id="audition-takes-header"):
                        yield Static(
                            string("audition.takes_heading"),
                            id="audition-takes-heading",
                        )
                        with Horizontal(
                            id="audition-take-actions", classes="audition-action-row"
                        ):
                            yield CeluneButton(
                                string("audition.preview"),
                                id="audition-preview",
                                tooltip=string("audition.preview_tooltip"),
                            )
                            yield CeluneButton(
                                string("audition.details"),
                                id="audition-details-button",
                                tooltip=string("audition.details_tooltip"),
                            )
                            yield CeluneButton(
                                string("audition.save_draft"),
                                id="audition-save-draft",
                                tooltip=string("audition.save_draft_tooltip"),
                            )
                            yield CeluneButton(
                                string("audition.save_pack"),
                                id="audition-save-pack",
                                tooltip=string("audition.save_pack_tooltip"),
                            )
                    yield Static("", classes="audition-spacer")
                    for label in _LABELS:
                        yield CeluneStandardButton(
                            string("audition.take_waiting", label=label),
                            id=f"audition-take-{label.lower()}",
                            classes="audition-take",
                            tooltip=string("audition.take_tooltip"),
                        )
                        yield Static(
                            string("audition.take_pending"),
                            id=f"audition-take-summary-{label.lower()}",
                            classes="audition-take-summary",
                        )
                        yield Static("", classes="audition-spacer")
                    yield Static("", id="audition-details-panel", markup=False)
            with Horizontal(id="audition-footer"):
                yield Static(
                    string("audition.status_idle"), id="audition-status", markup=False
                )
                yield Static(
                    string("audition.back_hint"), id="audition-back", markup=False
                )

    def on_mount(self) -> None:
        """Register Escape cleanup and initialize the available take controls."""
        self._fit_content_height(self.size.height)
        self._fit_action_layout(self.size.width)
        self._ui.set_audition_cleanup(
            stop_preview=self.stop_preview,
            cancel_generation=self.cancel_generation,
        )
        self._refresh_takes()
        self.query_one("#audition-preview", CeluneButton).disabled = True
        self.query_one("#audition-save-draft", CeluneButton).disabled = True
        self.query_one("#audition-save-pack", CeluneButton).disabled = True
        self.set_focus(self.query_one("#audition-brief", TextArea))

    def on_resize(self, event: events.Resize) -> None:
        """Keep panels and take actions fitted to the current terminal."""
        self._fit_content_height(event.size.height)
        self._fit_action_layout(event.size.width)

    def _fit_content_height(self, screen_height: int) -> None:
        """Leave room for the header, instructions, and one-line status."""
        content = self.query_one("#audition-content", Horizontal)
        max_height = max(1, screen_height - 7)
        content.styles.max_height = max_height
        content.styles.min_height = min(10, max_height)

    def _fit_action_layout(self, screen_width: int) -> None:
        """Stack take actions when the title and controls cannot share a row."""
        header = self.query_one("#audition-takes-header", Horizontal)
        actions = self.query_one("#audition-take-actions", Horizontal)
        header.set_class(screen_width < 140, "compact")
        actions.set_class(screen_width < 111, "narrow")

    def on_unmount(self) -> None:
        """Stop the transient preview and cancel any generation still in flight."""
        self.stop_preview()
        self.cancel_generation()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle take selection and the visible workspace controls."""
        button_id = event.button.id
        if button_id is None:
            return
        event.stop()
        if button_id.startswith("audition-take-"):
            label = button_id.rsplit("-", maxsplit=1)[-1].upper()
            if label in _LABELS:
                self._select_take(_LABELS.index(label))
            return
        actions = {
            "audition-generate": self.action_generate,
            "audition-preview": self.action_preview,
            "audition-details-button": self.action_toggle_details,
            "audition-save-draft": self.action_save_draft,
            "audition-save-pack": self.action_save_pack,
        }
        action = actions.get(button_id)
        if action is not None:
            if button_id != "audition-generate" and event.button.is_mouse_over:
                event.button.remove_class("-active")
                self.set_focus(None)
            action()

    def action_generate(self) -> None:
        """Start a seeded three-take generation on a daemon worker thread."""
        if self._saving:
            return
        if self._generation_thread is not None and self._generation_thread.is_alive():
            return
        engine = self._ui.celune
        if engine is None or not self._ui.celune_ready:
            self._set_status(string("audition.runtime_not_ready"))
            return

        if self._preview_active:
            self.stop_preview()
        brief = self.query_one("#audition-brief", TextArea).text.strip()
        script = self.query_one("#audition-script", TextArea).text.strip()
        language = self.query_one("#audition-language", Input).value.strip()
        if not brief or not script or not language:
            self._set_status(string("audition.input_required"))
            return

        from ..audition.generation import VoiceDesignGenerator
        from ..audition.types import VoiceDesignRequest, VoiceDesignSettings

        request = VoiceDesignRequest(
            brief=brief,
            script=script,
            language=language,
            settings=VoiceDesignSettings(max_new_tokens=512),
        )
        self._batch = None
        self._generation_cancelled.clear()
        self._generator = VoiceDesignGenerator(
            engine.config,
            self._ui.safe_log,
            startup_progress_callback=self._startup_progress,
            middle_slot=engine.backend_pipe.middle_batch,
        )
        self._set_generation_running(True)
        self._set_status(string("audition.status_starting"))
        self._refresh_takes()
        self._generation_thread = threading.Thread(
            target=self._generate_in_worker,
            args=(request,),
            name="celune-audition-generation",
            daemon=True,
        )
        self._generation_thread.start()

    def action_save_draft(self) -> None:
        """Persist the selected take with full model and request provenance."""
        if self._saving:
            return
        batch = self._batch
        if batch is None:
            self._set_status(string("audition.no_take"))
            return
        name = self.query_one("#audition-draft-name", Input).value.strip()
        if not name or len(name) > 80:
            self._set_status(string("audition.draft_name_required"))
            return

        self._set_saving(True)
        self._set_status(string("audition.draft_saving"))
        self._draft_thread = threading.Thread(
            target=self._save_draft_in_worker,
            args=(batch, self._selected_index, name),
            name="celune-audition-draft-save",
            daemon=True,
        )
        self._draft_thread.start()

    def action_save_pack(self) -> None:
        """Save the selected take as a speech-only CECHAR v5 voice pack."""
        if self._saving:
            return
        batch = self._batch
        if batch is None:
            self._set_status(string("audition.no_take"))
            return
        name = self.query_one("#audition-draft-name", Input).value.strip()
        if not name or len(name) > 80:
            self._set_status(string("audition.draft_name_required"))
            return

        self._set_saving(True)
        self._set_status(string("audition.pack_saving"))
        self._pack_thread = threading.Thread(
            target=self._save_pack_in_worker,
            args=(batch, self._selected_index, name),
            name="celune-audition-pack-save",
            daemon=True,
        )
        self._pack_thread.start()

    def action_preview(self) -> None:
        """Preview the selected take or request the active preview to stop."""
        if self._preview_active:
            self.stop_preview()
            self._set_status(string("audition.preview_stopping"))
            return
        if self._batch is None:
            self._set_status(string("audition.no_take"))
            return
        engine = self._ui.celune
        if engine is None:
            self._set_status(string("audition.runtime_not_ready"))
            return
        if engine.locked or not engine.playback_done.is_set():
            self._set_status(string("audition.playback_busy"))
            return

        take = self._batch.takes[self._selected_index]
        self._preview_stop.clear()
        self._preview_active = True
        self._set_preview_button(True)
        self._set_status(string("audition.preview_starting", label=take.label))
        self._preview_thread = threading.Thread(
            target=self._preview_in_worker,
            args=(engine, take),
            name="celune-audition-preview",
            daemon=True,
        )
        self._preview_thread.start()

    def action_toggle_details(self) -> None:
        """Show or hide reproducibility metadata for the selected take."""
        panel = self.query_one("#audition-details-panel", Static)
        self._details_visible = not self._details_visible
        panel.display = self._details_visible
        self._refresh_details()

    def action_return_to_speech(self) -> None:
        """Return to the existing speech UI without changing its voice or mode."""
        self._ui.action_toggle_audition_workspace()

    def stop_preview(self) -> None:
        """Signal the preview producer to finish its shared playback source."""
        self._preview_stop.set()

    def cancel_generation(self) -> None:
        """Request cancellation from the isolated generation service."""
        if self._generation_cancelled.is_set():
            return
        self._generation_cancelled.set()
        generator = self._generator
        if generator is not None:
            try:
                generator.cancel()
            except Exception as error:
                self._ui.safe_log(f"Audition cancellation failed: {error}", "warning")

    def _generate_in_worker(self, request: VoiceDesignRequest) -> None:
        """Run model setup and A/B/C inference away from Textual's event loop."""
        generator = self._generator
        if generator is None or self._generation_cancelled.is_set():
            self._dispatch(self._generation_finished, None, None)
            return
        try:
            batch = generator.generate(
                request,
                progress_callback=self._generation_progress,
            )
        except InterruptedError:
            self._dispatch(self._generation_finished, None, None)
        except Exception as error:
            self._ui.safe_log(f"Audition generation failed: {error}", "error")
            self._dispatch(self._generation_finished, None, error)
        else:
            self._dispatch(self._generation_finished, batch, None)

    def _save_draft_in_worker(
        self,
        batch: VoiceDesignBatch,
        take_index: int,
        name: str,
    ) -> None:
        """Persist a selected take away from Textual's event loop."""
        from ..audition.drafts import save_voice_design_draft

        label = batch.takes[take_index].label
        try:
            directory = save_voice_design_draft(batch, take_index, name)
        except Exception as error:
            self._ui.safe_log(f"Audition draft save failed: {error}", "error")
            self._dispatch(self._draft_finished, name, label, None, error)
        else:
            self._ui.safe_log(string("audition.draft_path_saved", path=directory))
            self._dispatch(self._draft_finished, name, label, str(directory), None)

    def _save_pack_in_worker(
        self,
        batch: VoiceDesignBatch,
        take_index: int,
        name: str,
    ) -> None:
        """Write and validate the selected CECHAR pack away from the UI thread."""
        from ..audition.pack import save_voice_design_pack

        label = batch.takes[take_index].label
        try:
            path = save_voice_design_pack(batch, take_index, name)
        except Exception as error:
            self._ui.safe_log(f"Audition CECHAR save failed: {error}", "error")
            self._dispatch(self._pack_finished, name, label, None, error)
        else:
            self._ui.safe_log(f"Audition CECHAR pack saved: {path}")
            self._dispatch(self._pack_finished, name, label, str(path), None)

    def _preview_in_worker(self, engine: Celune, take: VoiceDesignTake) -> None:
        """Queue the take in real-time chunks through Celune's shared SFX pipeline."""
        from ..pipeline.submission import (
            finish_streaming_sfx_audio,
            queue_streaming_sfx_audio,
        )

        audio = level_matched_preview(take.audio)
        frames_per_chunk = max(1, int(take.sample_rate * _PREVIEW_CHUNK_SECONDS))
        source_id: Optional[int] = None
        generation = getattr(engine, "_playback_generation", 0)
        error: Optional[Exception] = None
        try:
            for start in range(0, audio.size, frames_per_chunk):
                if self._preview_stop.is_set():
                    break
                end = min(start + frames_per_chunk, audio.size)
                source_id = queue_streaming_sfx_audio(
                    engine,
                    audio[start:end],
                    take.sample_rate,
                    string("audition.preview_label", label=take.label),
                    source_id=source_id,
                    generation=generation,
                    low_latency=True,
                    reset_ready_announcement=False,
                )
                if source_id is None:
                    raise RuntimeError("Celune could not queue the Audition preview")
                if self._preview_stop.wait((end - start) / take.sample_rate):
                    break
        except Exception as preview_error:
            error = preview_error
            self._ui.safe_log(f"Audition preview failed: {preview_error}", "error")
        finally:
            try:
                finish_streaming_sfx_audio(engine, source_id)
            except Exception as finish_error:
                error = error or finish_error
                self._ui.safe_log(
                    f"Audition preview cleanup failed: {finish_error}", "warning"
                )
            self._dispatch(self._preview_finished, error)

    def _generation_progress(self, progress: VoiceDesignProgress) -> None:
        """Marshal one streamed-take update onto Textual's event loop."""
        self._dispatch(self._show_generation_progress, progress)

    def _startup_progress(self, message: str) -> None:
        """Log environment setup while keeping the workspace status localized."""
        self._ui.safe_log(message)
        self._dispatch(
            self._set_status,
            string("audition.status_preparing"),
        )

    def _dispatch(self, callback: Callable[..., None], *args: object) -> None:
        """Schedule a worker result on the owning Textual event loop."""
        if not self.is_mounted:
            return
        try:
            self._ui.call_from_thread(callback, *args)
        except RuntimeError:
            return

    def _generation_finished(
        self,
        batch: Optional[VoiceDesignBatch],
        error: Optional[Exception],
    ) -> None:
        """Store a completed batch and restore interactive controls."""
        if not self.is_mounted:
            return
        self._generation_thread = None
        self._generator = None
        self._set_generation_running(False)
        if self._generation_cancelled.is_set():
            self._set_status(string("audition.status_cancelled"))
            return
        if error is not None:
            self._set_status(string("audition.status_failed"))
            return
        if batch is None:
            self._set_status(string("audition.status_cancelled"))
            return
        self._batch = batch
        self._selected_index = 0
        self._refresh_takes()
        self.query_one("#audition-preview", CeluneButton).disabled = False
        self._set_status(string("audition.status_complete"))

    def _draft_finished(
        self,
        name: str,
        label: str,
        directory: Optional[str],
        error: Optional[Exception],
    ) -> None:
        """Report the saved draft and restore the workspace controls."""
        if not self.is_mounted:
            return
        self._draft_thread = None
        self._set_saving(False)
        if error is not None or directory is None:
            self._set_status(string("audition.draft_save_failed"))
            return
        self._set_status(string("audition.draft_saved", label=label, name=name))

    def _pack_finished(
        self,
        name: str,
        label: str,
        path: Optional[str],
        error: Optional[Exception],
    ) -> None:
        """Report the CECHAR save and restore the workspace controls."""
        if not self.is_mounted:
            return
        self._pack_thread = None
        self._set_saving(False)
        if error is not None or path is None:
            self._set_status(string("audition.pack_save_failed"))
            return
        self._set_status(string("audition.pack_saved", label=label, name=name))

    def _show_generation_progress(self, progress: VoiceDesignProgress) -> None:
        """Show the current take and its elapsed audio duration."""
        seconds = progress.generated_samples / progress.sample_rate
        status = string(
            "audition.status_progress",
            label=progress.label,
            index=progress.take_index,
            count=progress.take_count,
            seconds=f"{seconds:.1f}",
        )
        if not self.is_mounted:
            return
        self._set_status(status)

    def _preview_finished(self, error: Optional[Exception]) -> None:
        """Restore the preview control after its source finishes or stops."""
        if not self.is_mounted:
            return
        self._preview_active = False
        self._preview_thread = None
        self._set_preview_button(False)
        if error is not None:
            self._set_status(string("audition.preview_failed"))
        elif self._preview_stop.is_set():
            self._set_status(string("audition.preview_stopped"))
        else:
            self._set_status(string("audition.preview_complete"))

    def _select_take(self, index: int) -> None:
        """Select one generated take and refresh its read-only metadata."""
        if self._batch is None or not 0 <= index < len(self._batch.takes):
            return
        self._selected_index = index
        self._refresh_takes()
        self._refresh_details()
        take = self._batch.takes[index]
        self._set_status(string("audition.take_selected", label=take.label))

    def _refresh_takes(self) -> None:
        """Refresh take labels, sample summaries, and selection styling."""
        for index, label in enumerate(_LABELS):
            button = self.query_one(
                f"#audition-take-{label.lower()}", CeluneStandardButton
            )
            summary = self.query_one(f"#audition-take-summary-{label.lower()}", Static)
            if self._batch is None:
                button.label = string("audition.take_waiting", label=label)
                summary.update(string("audition.take_pending"))
                button.disabled = True
            else:
                take = self._batch.takes[index]
                duration = take.audio.size / take.sample_rate
                button.label = string(
                    "audition.take_ready",
                    label=label,
                    duration=f"{duration:.2f}",
                )
                summary.update(
                    string(
                        "audition.take_summary",
                        seed=take.seed,
                        sample_rate=take.sample_rate,
                    )
                )
                button.disabled = False
            button.set_class(index == self._selected_index, "selected")
        for button_id in ("audition-save-draft", "audition-save-pack"):
            self.query_one(f"#{button_id}", CeluneButton).disabled = (
                self._batch is None or self._saving
            )
        self._refresh_details()

    def _refresh_details(self) -> None:
        """Render reproducibility metadata when the details pane is open."""
        if not self._details_visible:
            return
        panel = self.query_one("#audition-details-panel", Static)
        if self._batch is None:
            panel.update(string("audition.details_waiting"))
            return
        take = self._batch.takes[self._selected_index]
        panel.update(
            "\n".join(
                (
                    string(
                        "audition.details_take",
                        label=take.label,
                        seed=take.seed,
                        sample_rate=take.sample_rate,
                        duration=f"{take.audio.size / take.sample_rate:.2f}",
                    ),
                    string("audition.details_model", model=self._batch.model_id),
                    string(
                        "audition.details_revision",
                        revision=self._batch.model_revision,
                    ),
                    string(
                        "audition.details_license",
                        license=self._batch.license_id or string("audition.unknown"),
                    ),
                    string("audition.details_brief", brief=self._batch.request.brief),
                    string(
                        "audition.details_script", script=self._batch.request.script
                    ),
                )
            )
        )

    def _set_generation_running(self, running: bool) -> None:
        """Disable form mutation and update generation progress state."""
        self.query_one("#audition-generate", CeluneButton).disabled = (
            running or self._saving
        )
        self.query_one("#audition-brief", TextArea).disabled = running
        self.query_one("#audition-script", TextArea).disabled = running
        self.query_one("#audition-language", Input).disabled = running
        self.query_one("#audition-preview", CeluneButton).disabled = (
            running or self._batch is None
        )
        for button_id in ("audition-save-draft", "audition-save-pack"):
            self.query_one(f"#{button_id}", CeluneButton).disabled = (
                running or self._saving or self._batch is None
            )

    def _set_saving(self, saving: bool) -> None:
        """Disable generation and pack writes while an audition save is active."""
        self._saving = saving
        self.query_one("#audition-generate", CeluneButton).disabled = saving
        for button_id in ("audition-save-draft", "audition-save-pack"):
            self.query_one(f"#{button_id}", CeluneButton).disabled = (
                saving or self._batch is None
            )

    def _set_preview_button(self, previewing: bool) -> None:
        """Update the visible preview action and its enabled state."""
        button = self.query_one("#audition-preview", CeluneButton)
        button.label = string(
            "audition.stop_preview" if previewing else "audition.preview"
        )
        button.disabled = self._batch is None

    def _set_status(self, message: str) -> None:
        """Update the workspace status line when its screen is mounted."""
        if self.is_mounted:
            self.query_one("#audition-status", Static).update(message)


def level_matched_preview(
    audio: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Return a preview-only RMS-matched float32 copy with a safe peak ceiling."""
    import numpy as np

    preview = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
    if preview.size == 0 or not np.isfinite(preview).all():
        return preview
    rms = math.sqrt(float(np.mean(np.square(preview, dtype=np.float64))))
    peak = float(np.max(np.abs(preview)))
    if rms <= 0.0 or peak <= 0.0:
        return preview
    gain = min(_PREVIEW_TARGET_RMS / rms, _PREVIEW_MAX_GAIN)
    gain = min(gain, _PREVIEW_PEAK_CEILING / peak)
    return np.clip(
        preview * np.float32(gain),
        np.float32(-_PREVIEW_PEAK_CEILING),
        np.float32(_PREVIEW_PEAK_CEILING),
    ).astype(np.float32, copy=False)
