# SPDX-License-Identifier: Apache-2.0
"""Textual theme assets."""

from textual.color import Color

# this CSS draws its palette from the currently loaded CEVOICE/CECHAR pack
CELUNE_CSS = """
    Screen {
        layout: vertical;
        layers: base menu loading toast;
        background: $background;
    }

    ModelConsentScreen {
        background: transparent;
    }

    SelectMenuOverlay {
        align: center middle;
        background: transparent;
    }

    SelectMenuWidget {
        position: relative;
        width: auto;
        max-width: 1fr;
        height: auto;
        max-height: 1fr;
        padding: 1 2;
        border: round $primary;
        background: $background;
        color: $foreground;
        overflow-y: auto;
    }

    CeluneLoadingScreen {
        layer: loading;
        position: absolute;
        width: 1fr;
        height: 1fr;
        offset: 0 0;
        align: center middle;
        background: $background;
    }

    #celune-toast,
    Tooltip {
        width: auto;
        max-width: 1fr;
        height: 3;
        padding: 0 2;
        border: round $primary;
        background: $background;
        color: $foreground;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        text-align: center;
        content-align: center middle;
    }

    #celune-toast {
        layer: toast;
        dock: bottom;
        margin-bottom: 1;
        opacity: 0;
        offset: 0 0;
        constrain: inside;
    }

    #celune-toast.severity-warning {
        border: round $warning;
        color: $warning;
    }

    #celune-toast.severity-error {
        border: round $error;
        color: $error;
    }

    #loading-center {
        width: 1fr;
        height: 1fr;
        align: center middle;
    }

    #loading-content {
        width: 1fr;
        height: auto;
        max-width: 90;
        padding: 1;
        align: center middle;
    }

    #loading-brand {
        width: 1fr;
        height: 1;
        color: $foreground;
        text-align: center;
        text-style: bold;
    }

    #loading-state-label {
        width: 1fr;
        height: 1;
        color: $primary;
        text-align: center;
        margin-top: 2;
    }

    #loading-spinner {
        width: 1fr;
        height: 1;
        color: $primary;
        text-align: center;
        margin-top: 2;
    }

    #loading-log {
        width: 1fr;
        min-width: 0;
        height: auto;
        border-top: solid $secondary;
        border-bottom: solid $secondary;
        margin-top: 2;
        padding: 1 2;
    }

    #loading-diagnostics {
        width: 1fr;
        min-width: 0;
        height: auto;
        color: $secondary;
        margin-bottom: 1;
        display: none;
    }

    #loading-log-message {
        width: 1fr;
        min-width: 0;
        height: auto;
        color: $foreground;
    }

    #loading-wait {
        width: 1fr;
        height: 1;
        color: $secondary;
        text-align: center;
        margin-top: 2;
    }

    #loading-help {
        width: 1fr;
        height: auto;
        color: $secondary;
        text-align: center;
        margin-top: 1;
        display: none;
    }

    #loading-footer {
        dock: bottom;
        width: auto;
        height: 1;
        margin: 0 0 1 0;
        color: $secondary;
        align: center middle;
    }

    #loading-footer-starting {
        width: 1fr;
        min-width: 0;
        height: 1;
        margin-left: 2;
        content-align: left middle;
    }

    #loading-footer-quit {
        width: auto;
        min-width: 14;
        height: 1;
        margin-right: 2;
        content-align: right middle;
    }

    #logs {
        height: 1fr;
        border: round $primary;
        color: $primary;
        overflow-y: auto;
        overflow-x: hidden;
        padding: 1;
    }

    /* give scrollbar colors only to the elements that will have a scrollbar */
    #logs, #input {
        scrollbar-color: $accent;
        scrollbar-color-hover: $secondary;
        scrollbar-color-active: $primary;
        scrollbar-background: $surface;
        scrollbar-background-hover: $surface;
        scrollbar-background-active: $surface;
        background: $background;
    }

    #logs:focus {
        border: round $primary;
        background: transparent;
    }

    #input {
        min-height: 3;
        height: 3;
        width: 1fr;
        border: round $primary;
    }

    Button {
        min-width: 0;
    }

    #style, #vc-mode, #audition-button, #model-consent-actions Button {
        width: 14;
        height: 3;
        border: round $primary;
        margin-left: 1;
        text-align: center;
        background: $background;
    }

    .audition-take {
        border: round $primary;
        text-align: center;
        background: $background;
    }

    #input:focus {
        border: round $foreground;
        background: $background;
        background-tint: transparent;
    }

    #input .text-area--cursor-line {
        background: transparent;
    }

    #input .text-area--placeholder {
        color: $secondary;
    }

    #style:focus, #style:hover, #style.-active,
    #vc-mode:focus, #vc-mode:hover, #vc-mode.-active,
    #audition-button:focus, #audition-button:hover, #audition-button.-active,
    .audition-take:focus, .audition-take:hover, .audition-take.-active,
    .audition-action-row Button:focus,
    .audition-action-row Button:hover,
    .audition-action-row Button.-active,
    #model-consent-actions Button:focus,
    #model-consent-actions Button:hover,
    #model-consent-actions Button.-active,
    #input:hover {
        border: round $foreground;
        background: $background;
        background-tint: transparent;
        tint: transparent;
    }

    Button.-actions-disabled, Button.audition-take:disabled {
        text-opacity: 0.6;
        pointer: not-allowed;
    }

    Button.audition-take.selected {
        border: round $primary;
        color: $primary;
    }

    #logs, #controls, #bottom, #header-container, #caption, #progress-container {
        margin-left: 2;
        margin-right: 2;
    }

    #caption {
        display: none;
        height: 1;
        width: 1fr;
        color: $primary;
        text-align: center;
        content-align: center middle;
        overflow-x: hidden;
    }

    #bottom {
        height: 1;
        background: $background;
        margin-bottom: 1;
        color: $primary;
    }

    #status {
        height: 1;
        width: 1fr;
        text-align: left;
        color: $primary;
    }

    #resources {
        height: 1;
        width: 1fr;
        text-align: right;
        color: $primary;
    }

    #header-container {
        height: 1;
        width: 1fr;
        layout: horizontal;
        align: center middle;
        margin-bottom: 1;
        margin-top: 1;
    }

    #header {
        width: auto;
        content-align: center middle;
        color: $primary;
        text-style: bold;
        padding: 0 2;
    }

    .line {
        width: 1fr;
        height: 1;
        border-top: solid $primary;
        margin: 0 2;  /* when zero two works, Arno would be proud */
    }

    #controls {
        height: auto;
    }

    #progress-container {
        height: 1;
        layout: horizontal;
    }

    #progress {
        width: 1fr;
        padding-right: 1;
    }

    #progress-label {
        width: 5;
        height: 1;
        color: $primary;
        text-align: right;
        content-align: right middle;
    }

    #progress > Bar {
        width: 1fr;
        margin-left: 1;
        margin-right: 1;
    }

    #progress > Bar > .bar--bar {
        color: $primary;
        background: $accent;
    }

    #progress > Bar > .bar--indeterminate {
        color: $accent;
        background: $accent;
    }

    #progress > Bar > .bar--complete {
        color: $primary;
        background: $accent;
    }
"""


def severity_color(theme_name: str, severity: str = "info") -> str:
    """Return the configured color for a UI severity.

    Args:
        theme_name: The theme name to get colors from.
        severity: The UI severity to get colors for.

    Returns:
        str: The configured UI severity color for this theme.
    """
    from ..theme.colors import SEVERITY_COLORS

    palette = SEVERITY_COLORS.get(theme_name, SEVERITY_COLORS["celune"])
    return palette.get(severity, palette["info"])


def with_brightness(color: Color, brightness: float) -> Color:
    """Return ``color`` blended toward the requested brightness."""
    brightness = max(0.0, min(1.0, brightness))
    current = color.brightness
    if abs(current - brightness) < 0.01:
        return color

    destination = Color(255, 255, 255) if current < brightness else Color(0, 0, 0)
    destination_brightness = destination.brightness
    factor = (brightness - current) / (destination_brightness - current)
    return color.blend(destination, max(0.0, min(1.0, factor)))
