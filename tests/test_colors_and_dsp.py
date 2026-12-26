# SPDX-License-Identifier: Apache-2.0
"""Tests for color and DSP helpers."""

from typing import cast
from unittest import mock
from collections.abc import Iterator

import pytest
import numpy as np

from celune.audio import dsp
from celune.audio.resampling import StreamingResampler, resample_audio
from celune.theme import colors
from celune.constants import UtteranceLoudnessTier
from celune.exceptions import BadAudioError, AudioMismatchError


class TestColor:
    """Tests for generated Celune theme palettes."""

    @pytest.fixture(autouse=True)
    def _pytest_setup_and_teardown(self) -> Iterator[None]:
        yield
        colors.configure_theme()

    def test_default_and_custom_theme_palettes_are_configured(self) -> None:
        """Verify default palettes and contrast-adjusted custom palettes.

        Raises:
            AssertionError: Theme behavior changes unexpectedly.
        """
        colors.configure_theme()
        assert colors.THEME.primary == "#cebaff"
        assert colors.THEME_LIGHT.background == "#deceff"

        colors.configure_theme("#101010", "#222222")
        assert colors.THEME.background == "#101010"
        assert (
            colors.contrast_ratio(
                colors.THEME.primary,
                cast(str, colors.THEME.background),
            )
            >= 4.5
        )
        assert colors.SEVERITY_COLORS["celune"]["info"] == colors.THEME.primary
        assert colors.SEVERITY_COLORS["celune"]["sleeping"] == "#9c88ce"
        assert colors.SEVERITY_COLORS["celune_light"]["sleeping"] == "#6d5f90"

        colors.configure_theme("#101010", "#222222", "#8866cc")
        assert colors.SEVERITY_COLORS["celune"]["sleeping"] == "#8866cc"
        assert colors.SEVERITY_COLORS["celune_light"]["sleeping"] == "#7558af"


class TestDsp:
    """Tests for lightweight DSP helpers."""

    @pytest.fixture(autouse=True)
    def _pytest_setup_and_teardown(self) -> Iterator[None]:
        yield
        dsp._SIGNAL_CACHE.clear()

    def test_make_stereo_and_resampling_validate_audio(self) -> None:
        """Verify stereo conversion and sample-rate validation paths.

        Raises:
            AssertionError: DSP behavior changes unexpectedly.
        """
        mono = np.array([0.0, 1.0], dtype=np.float32)
        stereo = dsp.make_stereo(mono)
        assert stereo.shape == (2, 2)
        assert np.array_equal(stereo[:, 0], mono)

        hot_mono = np.array([1.2, -1.2], dtype=np.float32)
        assert np.max(np.abs(dsp.make_stereo(hot_mono))) == 1.0
        np.testing.assert_array_equal(
            dsp.make_stereo(hot_mono, clip=False),
            np.array([[1.2, 1.2], [-1.2, -1.2]], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            dsp.to_48khz(hot_mono, 48000), dsp.make_stereo(hot_mono, clip=False)
        )

        with pytest.raises(AudioMismatchError):
            dsp.make_stereo(np.zeros((2, 3), dtype=np.float32))
        with pytest.raises(BadAudioError):
            dsp.resample_audio(stereo, 0)
        assert dsp.resample_audio(stereo, 48000).shape == (2, 2)

    def test_soft_limit_stereo_preserves_headroom_and_caps_hot_peaks(self) -> None:
        """Keep sub-threshold audio unchanged and softly cap overloaded mixes."""
        audio = np.array([[0.5, -0.25], [1.2, -0.6]], dtype=np.float32)

        limited = dsp.soft_limit_stereo(audio)

        np.testing.assert_array_equal(limited[0], audio[0])
        assert 0.95 < float(np.max(np.abs(limited))) <= 0.99
        assert limited[1, 1] / limited[1, 0] == pytest.approx(-0.5)

    @pytest.mark.parametrize(
        ("source_rate", "frame_samples"),
        ((22050, 1764), (24000, 1920), (44100, 4410)),
    )
    def test_streaming_resampling_matches_one_shot_across_short_frames(
        self,
        source_rate: int,
        frame_samples: int,
    ) -> None:
        """Keep polyphase output continuous across backend-sized input frames."""
        time = np.arange(source_rate, dtype=np.float32) / source_rate
        source = np.sin(2.0 * np.pi * 440.0 * time).astype(np.float32)
        resampler = StreamingResampler(source_rate, 48000)
        output_chunks = [
            resampler.process(source[start : start + frame_samples])
            for start in range(0, len(source), frame_samples)
        ]
        output_chunks.append(resampler.finalize())

        streamed = np.concatenate(output_chunks)
        expected = resample_audio(source, source_rate, 48000)

        np.testing.assert_array_equal(streamed, expected)
        assert len(streamed) == 48000

    def test_streaming_resampler_finalizes_once(self) -> None:
        """Return the edge tail once and reject input after finalization."""
        resampler = StreamingResampler(24000, 48000)
        first = resampler.process(np.ones(1920, dtype=np.float32))
        tail = resampler.finalize()

        assert len(first) + len(tail) == 3840
        assert len(resampler.finalize()) == 0
        with pytest.raises(RuntimeError, match="already finalized"):
            resampler.process(np.ones(1, dtype=np.float32))

    def test_soften_split_and_silence_detection(self) -> None:
        """Verify softening, chunk splitting, and loudness tiers.

        Raises:
            AssertionError: DSP output changes unexpectedly.
        """
        audio = np.ones((10, 2), dtype=np.float32)
        softened = dsp.soften(audio.copy(), sr=10, duration=0.2, start_gain=0.5)
        assert float(softened[0, 0]) == pytest.approx(0.5)
        chunks = list(dsp.split(np.zeros((20, 2), dtype=np.float32), 10, 5))
        assert [len(chunk) for chunk in chunks] == [4, 4, 4, 4, 4]

        silent = np.zeros((4, 2), dtype=np.float32)
        suspicious = np.full((4, 2), 0.005, dtype=np.float32)
        normal = np.full((4, 2), 0.1, dtype=np.float32)
        assert dsp.is_silent_utterance(silent) == (True, UtteranceLoudnessTier.SILENT)
        assert dsp.is_silent_utterance(suspicious) == (
            True,
            UtteranceLoudnessTier.SUSPICIOUS,
        )
        assert dsp.is_silent_utterance(normal) == (False, UtteranceLoudnessTier.NORMAL)

    def test_pad_generates_rms_normalized_stereo_with_silence(self) -> None:
        """Verify soft pad synthesis, RMS normalization, and silence padding."""
        sample_rate = 1000
        leading_samples = 10
        trailing_samples = 20
        target_dbfs = -36.0

        audio = dsp.pad_note(
            (261.63, 329.63),
            duration=0.25,
            sample_rate=sample_rate,
            target_rms_dbfs=target_dbfs,
            attack_seconds=0.05,
            release_seconds=0.05,
            leading_silence_seconds=leading_samples / sample_rate,
            trailing_silence_seconds=trailing_samples / sample_rate,
            warble_hz=0.0,
        )

        assert audio.shape == (280, 2)
        assert audio.dtype == np.float32
        assert np.all(audio[:leading_samples] == 0)
        assert np.all(audio[-trailing_samples:] == 0)

        audible = audio[leading_samples:-trailing_samples]
        rms = np.sqrt(np.mean(np.square(audible), dtype=np.float64))
        expected_rms = 10 ** (target_dbfs / 20)
        assert float(rms) == pytest.approx(expected_rms)
        assert float(np.max(np.abs(audio))) <= 0.95

        with pytest.raises(ValueError):
            dsp.pad_note((), duration=0.25, sample_rate=sample_rate)

    def test_test_tone_preserves_very_low_frequency(self) -> None:
        """Generate an unfiltered low tone for the subwoofer channel check."""
        sample_rate = 48000
        audio = dsp.generate_test_tone(20.0, duration=1.0, sample_rate=sample_rate)

        assert audio.shape == (sample_rate, 2)
        assert audio.dtype == np.float32
        frequencies = np.fft.rfftfreq(sample_rate, 1 / sample_rate)
        spectrum = np.abs(np.fft.rfft(audio[:, 0]))
        dominant_frequency = frequencies[1 + np.argmax(spectrum[1:])]
        assert dominant_frequency == pytest.approx(20.0)
        assert float(np.max(np.abs(audio))) > 0.2

    def test_transpose_frequencies_uses_equal_tempered_intervals(self) -> None:
        """Verify semitone transposition without waveform pitch shifting."""
        assert dsp._transpose_frequencies((440.0,), 0) == (440.0,)
        assert dsp._transpose_frequencies((440.0,), 12)[0] == pytest.approx(880.0)
        assert dsp._transpose_frequencies((440.0,), -12)[0] == pytest.approx(220.0)

    def test_ui_signal_helpers_reuse_cached_audio(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify UI signal helpers reuse immutable cached buffers."""
        monkeypatch.setattr(dsp, "_SIGNAL_CACHE", {})
        base = np.ones((4, 2), dtype=np.float32)

        with (
            mock.patch(
                "celune.audio.dsp._load_readiness_signal", return_value=base
            ) as load,
            mock.patch(
                "celune.audio.dsp.pad_note",
                return_value=base,
            ) as generate,
        ):
            readiness_first = dsp.readiness_signal()
            readiness_second = dsp.readiness_signal()
            sleeping_first = dsp.sleeping_signal()
            sleeping_second = dsp.sleeping_signal()
            working_first = dsp.working_signal()
            working_second = dsp.working_signal()
            error_first = dsp.error_signal()
            error_second = dsp.error_signal()

        assert readiness_first is readiness_second
        assert sleeping_first is sleeping_second
        assert working_first is working_second
        assert error_first is error_second
        assert not readiness_first.flags.writeable
        assert error_first.shape == (4, 2)
        assert float(np.max(np.abs(error_first))) == pytest.approx(1.0)
        assert load.call_count == 1
        assert generate.call_count == 3

    def test_reverb_strength_reduces_dry_level_to_preserve_headroom(self) -> None:
        """Verify stronger reverb keeps the combined dry/wet gain under control."""
        reverb = dsp.StreamingPedalboardReverb()

        reverb.strength = 0.0
        reverb.update_params()
        assert reverb.reverb.wet_level == pytest.approx(0.0)
        assert reverb.reverb.dry_level == pytest.approx(1.0)

        reverb.strength = 1.0
        reverb.update_params()
        assert reverb.reverb.wet_level == pytest.approx(0.16)
        assert reverb.reverb.dry_level == pytest.approx(0.84)
        assert reverb.reverb.wet_level + reverb.reverb.dry_level <= 1.0
