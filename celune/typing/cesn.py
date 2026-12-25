# SPDX-License-Identifier: Apache-2.0
"""Celune Singing Notation event aliases."""

from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from ..cesn import CESNNoteEvent, CESNRestEvent, _CESNJoinMarker


type CESNEvent = Union["CESNNoteEvent", "CESNRestEvent", "_CESNJoinMarker"]
