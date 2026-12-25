# SPDX-License-Identifier: Apache-2.0
"""Tests for score-guided F0 melody conditioning."""

import numpy as np
import pytest

from celune.cesn import CESNVibrato

# noinspection PyProtectedMember
from celune.backends.tts.soulx.singer import _ScoreEvent, _natural_f0_contour


def test_natural_f0_contour_recenters_each_note_and_keeps_expression() -> None:
    """Preserve within-note pitch movement while centering notes on CESN pitches."""
    events = (
        _ScoreEvent("c4", 1, 1, False),
        _ScoreEvent("d4", 1, 1, False),
        _ScoreEvent(None, 1, 1, True),
    )
    observed_f0 = np.array(
        [250.0, 260.0, 270.0, 0.0, 300.0, 310.0, 320.0, 0.0, 440.0, 440.0, 0.0, 0.0]
    )

    contour = np.array(
        [
            float(value)
            for value in _natural_f0_contour(
                events,
                ["0.04", "0.04", "0.04"],
                ["60", "62", "0"],
                observed_f0,
                sample_rate=100,
                hop_size=1,
            ).split()
        ]
    )

    assert len(contour) == 12
    assert np.median(contour[:3]) == pytest.approx(440.0 * 2 ** ((60 - 69) / 12))
    assert np.median(contour[4:7]) == pytest.approx(440.0 * 2 ** ((62 - 69) / 12))
    assert contour[0] < contour[1] < contour[2]
    assert contour[3] == 0.0
    assert np.all(contour[8:] == 0.0)


def test_natural_f0_contour_falls_back_for_unvoiced_notes() -> None:
    """Keep a written note pitched when the teacher extractor misses it entirely."""
    event = (_ScoreEvent("g3", 1, 1, False),)

    contour = _natural_f0_contour(
        event,
        ["0.04"],
        ["55"],
        np.zeros(4, dtype=np.float32),
        sample_rate=100,
        hop_size=1,
    )

    expected_frequency = 440.0 * 2 ** ((55 - 69) / 12)
    assert [float(value) for value in contour.split()] == pytest.approx(
        [expected_frequency] * 4
    )


def test_natural_f0_contour_applies_delayed_quantized_vibrato_to_one_note() -> None:
    """Apply the vibrato only after its delay and only within its target event."""
    events = (
        _ScoreEvent("c4", 3, 2, False, vibrato=CESNVibrato(8, 1.0, 20)),
        _ScoreEvent("c4", 3, 2, False),
    )
    note_frequency = 440.0 * 2 ** ((60 - 69) / 12)
    extracted_f0 = np.full(300, note_frequency, dtype=np.float32)

    contour = np.array(
        [
            float(value)
            for value in _natural_f0_contour(
                events,
                ["1.5", "1.5"],
                ["60", "60"],
                extracted_f0,
                sample_rate=100,
                hop_size=1,
                bpm=120,
            ).split()
        ]
    )

    assert contour[:25] == pytest.approx(np.full(25, note_frequency))
    assert contour[50] == pytest.approx(note_frequency * 2 ** (20 / 1200))
    assert contour[100] == pytest.approx(note_frequency * 2 ** (-20 / 1200))
    assert contour[150:] == pytest.approx(np.full(150, note_frequency))


def test_natural_f0_contour_applies_zero_delay_vibrato_from_note_onset() -> None:
    """Start vibrato at the first pitched frame when its delay is zero."""
    events = (
        _ScoreEvent("c4", 3, 2, False, vibrato=CESNVibrato(0, 1.0, 20)),
        _ScoreEvent("c4", 3, 2, False),
    )
    note_frequency = 440.0 * 2 ** ((60 - 69) / 12)
    extracted_f0 = np.full(300, note_frequency, dtype=np.float32)

    contour = np.array(
        [
            float(value)
            for value in _natural_f0_contour(
                events,
                ["1.5", "1.5"],
                ["60", "60"],
                extracted_f0,
                sample_rate=100,
                hop_size=1,
                bpm=120,
            ).split()
        ]
    )

    assert contour[0] == pytest.approx(note_frequency)
    assert contour[25] == pytest.approx(note_frequency * 2 ** (20 / 1200))
    assert contour[150:] == pytest.approx(np.full(150, note_frequency))


def test_natural_f0_contour_bridges_short_interior_extractor_dropouts() -> None:
    """Interpolate brief RMVPE misses inside a note while retaining its pitch."""
    event = (_ScoreEvent("g3", 1, 1, False),)
    observed_f0 = np.full(12, 200.0, dtype=np.float32)
    observed_f0[4:6] = 0.0

    contour = np.array(
        [
            float(value)
            for value in _natural_f0_contour(
                event,
                ["0.12"],
                ["55"],
                observed_f0,
                sample_rate=100,
                hop_size=1,
            ).split()
        ]
    )

    assert len(contour) == 12
    assert np.all(contour > 0)
    assert np.allclose(contour, contour[0])


def test_natural_f0_contour_repairs_long_dropouts_inside_vowel_only_notes() -> None:
    """Restore an extractor-missed span inside a sustained vowel."""
    event = (_ScoreEvent("g3", 4, 1, False, ipa="u"),)
    observed_f0 = np.full(100, 200.0, dtype=np.float32)
    observed_f0[:10] = 0.0
    observed_f0[15:50] = 0.0
    observed_f0[-10:] = 0.0

    contour = np.array(
        [
            float(value)
            for value in _natural_f0_contour(
                event,
                ["2.0"],
                ["55"],
                observed_f0,
                sample_rate=1000,
                hop_size=20,
            ).split()
        ]
    )

    assert np.all(contour[:15] > 0.0)
    assert np.all(contour[15:50] > 0.0)
    assert np.all(contour[50:-10] > 0.0)
    assert np.all(contour[-10:] > 0.0)


def test_natural_f0_contour_keeps_long_gaps_in_consonant_bearing_notes() -> None:
    """Do not interpolate a long span that may belong to a consonant."""
    event = (_ScoreEvent("g3", 4, 1, False, ipa="mɑ"),)
    observed_f0 = np.full(100, 200.0, dtype=np.float32)
    observed_f0[:4] = 0.0
    observed_f0[25:50] = 0.0
    observed_f0[-4:] = 0.0

    contour = np.array(
        [
            float(value)
            for value in _natural_f0_contour(
                event,
                ["2.0"],
                ["55"],
                observed_f0,
                sample_rate=1000,
                hop_size=20,
            ).split()
        ]
    )

    assert np.all(contour[:4] == 0.0)
    assert np.all(contour[25:50] == 0.0)
    assert np.all(contour[-4:] == 0.0)
    assert np.all(contour[4:25] > 0.0)
    assert np.all(contour[50:-4] > 0.0)


def test_natural_f0_contour_preserves_long_and_note_edge_unvoiced_regions() -> None:
    """Do not turn long missed spans or note-edge consonants into voiced F0."""
    event = (_ScoreEvent("g3", 1, 1, False),)
    observed_f0 = np.full(20, 200.0, dtype=np.float32)
    observed_f0[:2] = 0.0
    observed_f0[5:13] = 0.0
    observed_f0[-2:] = 0.0

    contour = np.array(
        [
            float(value)
            for value in _natural_f0_contour(
                event,
                ["0.2"],
                ["55"],
                observed_f0,
                sample_rate=100,
                hop_size=1,
            ).split()
        ]
    )

    assert np.all(contour[:2] == 0.0)
    assert np.all(contour[5:13] == 0.0)
    assert np.all(contour[-2:] == 0.0)
    assert np.all(contour[2:5] > 0)
    assert np.all(contour[13:-2] > 0)
