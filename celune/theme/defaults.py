# SPDX-License-Identifier: Apache-2.0
"""Lightweight default themes used before the full runtime is loaded."""

from textual.theme import Theme


def default_theme_family() -> tuple[Theme, Theme]:
    """Return Celune's default dark and light themes.

    The UI uses these themes for its first loading frame. The full color
    module later replaces them with pack-derived themes when runtime
    dependencies are available.

    Returns:
        tuple[Theme, Theme]: The default dark and light Celune themes.
    """
    return (
        Theme(
            name="celune",
            primary="#cebaff",
            secondary="#a595ce",
            accent="#7c7099",
            foreground="#deceff",
            background="#1d1826",
            surface="#1d1826",
            warning="#f0e68c",
            error="#f07178",
            dark=True,
        ),
        Theme(
            name="celune_light",
            primary="#3a304c",
            secondary="#2c2439",
            accent="#1d1826",
            foreground="#574872",
            background="#deceff",
            surface="#deceff",
            warning="#6b5e00",
            error="#7a1f24",
            dark=False,
        ),
    )


def default_degraded_theme_family() -> tuple[Theme, Theme]:
    """Return yellow dark and light themes for recoverable backend loss.

    Returns:
        tuple[Theme, Theme]: The degraded dark and light Celune themes.
    """
    return (
        Theme(
            name="celune_degraded",
            primary="#f0e68c",
            secondary="#d5cb75",
            accent="#9b914f",
            foreground="#fff8d0",
            background="#1d1826",
            surface="#1d1826",
            warning="#f0e68c",
            error="#f07178",
            dark=True,
        ),
        Theme(
            name="celune_light_degraded",
            primary="#5c5000",
            secondary="#776b1e",
            accent="#382f00",
            foreground="#302900",
            background="#fff9d6",
            surface="#fff9d6",
            warning="#645800",
            error="#7a1f24",
            dark=False,
        ),
    )


def default_error_theme_family() -> tuple[Theme, Theme]:
    """Return lightweight dark and light themes for startup failures.

    Returns:
        tuple[Theme, Theme]: The default dark and light error themes.
    """
    return (
        Theme(
            name="celune_error",
            primary="#d46169",
            secondary="#d46169",
            accent="#f07178",
            foreground="#ff999e",
            background="#26181a",
            surface="#26181a",
            warning="#f0e68c",
            error="#f07178",
            dark=True,
        ),
        Theme(
            name="celune_light_error",
            primary="#d46169",
            secondary="#d46169",
            accent="#7a1f24",
            foreground="#26181a",
            background="#ffe8e8",
            surface="#ffe8e8",
            warning="#6b5e00",
            error="#7a1f24",
            dark=False,
        ),
    )
