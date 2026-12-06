# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for independently collected Textual UI test classes."""

from celune.ui.app import CeluneUI
from celune.ui.headless import CeluneHeadlessUI


def reset_ui_singletons() -> None:
    """Reset UI application singletons and consent state between frontend tests."""
    from celune.registry.consent import set_model_consent_handler

    CeluneUI._instance = None
    CeluneHeadlessUI._instance = None
    set_model_consent_handler(None)
