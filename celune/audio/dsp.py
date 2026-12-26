# SPDX-License-Identifier: Apache-2.0
"""Celune audio processing functions."""

from typing import Optional
from collections.abc import Callable, Iterable

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.ndimage import uniform_filter1d
from pedalboard import Reverb, Pedalboard, PitchShift

from ..typing.aliases import AudioChunk
from ..constants import BASE_SR, UtteranceLoudnessTier
from .resampling import resample_audio as _resample_array
from ..exceptions import BadAudioError, AudioMismatchError

_SIGNAL_CACHE: dict[str, AudioChunk] = {}
_READINESS_FREQUENCIES = (261.63, 329.63, 369.99, 440.0, 493.88, 739.99)


def _resample_audio(
    audio: AudioChunk,
    source_sr: int,
    target_sr: int = BASE_SR,
    *,
    clip_input: bool = True,
) -> AudioChunk:
    """Resample the given audio to the target rate, optionally preserving headroom."""
    if source_sr == 0:
        raise BadAudioError("cannot resample from zero sample rate")
    if target_sr == 0:
        raise BadAudioError("cannot resample to zero sample rate")
    if source_sr < 0:
        raise BadAudioError("cannot resample from negative sample rate")
    if target_sr < 0:
        raise BadAudioError("cannot resample to negative sample rate")

    audio = _make_stereo(audio, clip=clip_input)

    if source_sr == target_sr:
        return audio

    return _resample_array(audio, source_sr, target_sr)


def _make_stereo(audio: AudioChunk, *, clip: bool = True) -> AudioChunk:
    """Convert mono input to stereo, optionally clamping normalized PCM."""
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 1:
        audio = np.column_stack((audio, audio))
    elif audio.ndim == 2:
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] != 2:
            raise AudioMismatchError(
                f"expected mono or stereo time-first audio, got {audio.shape}"
            )
    else:
        raise AudioMismatchError(f"expected 1D or 2D audio, got {audio.shape}")

    if clip:
        audio = np.clip(audio, -1.0, 1.0)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _to_48khz(audio: AudioChunk, source_sr: int) -> AudioChunk:
    """Convert a backend speech chunk while preserving headroom for the mixer."""
    return _resample_audio(audio, source_sr, BASE_SR, clip_input=False)


def _soft_limit_stereo(audio: AudioChunk) -> AudioChunk:
    """Soft-limit a stereo mix while preserving stereo balance and sub-threshold audio."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise AudioMismatchError(
            f"expected frame-major stereo audio, got {samples.shape}"
        )

    threshold = np.float32(0.95)
    ceiling = np.float32(0.99)
    peaks = np.max(np.abs(samples), axis=1, keepdims=True)
    over_threshold = peaks > threshold
    if not np.any(over_threshold):
        return np.ascontiguousarray(samples)

    compressed_peaks = threshold + (ceiling - threshold) * np.tanh(
        (peaks - threshold) / (ceiling - threshold)
    )
    gain = np.ones_like(peaks)
    np.divide(compressed_peaks, peaks, out=gain, where=over_threshold)
    return np.ascontiguousarray(samples * gain, dtype=np.float32)


def pitch_shift_audio(
    audio: AudioChunk,
    sample_rate: int,
    n_steps: float,
) -> AudioChunk:
    """Shift audio pitch while preserving tempo at the given sample rate.

    Args:
        audio: Input waveform to shift, provided as a float32 NumPy array.
        sample_rate: Sample rate associated with ``audio``.
        n_steps: Number of semitones to shift the signal up or down.

    Returns:
        AudioChunk: A contiguous float32 waveform with pitch shifted and tempo preserved.
    """
    if n_steps == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)

    shifted = Pedalboard([PitchShift(semitones=n_steps)])(
        np.asarray(audio, dtype=np.float32),
        sample_rate,
    )
    return np.ascontiguousarray(shifted, dtype=np.float32)


def _freeze_signal(audio: AudioChunk) -> AudioChunk:
    """Return one shared read-only buffer for a cached UI signal."""
    frozen = np.ascontiguousarray(audio, dtype=np.float32)
    frozen.setflags(write=False)
    return frozen


def _cached_signal(name: str, factory: Callable[[], AudioChunk]) -> AudioChunk:
    """Return a cached signal waveform."""
    if name not in _SIGNAL_CACHE:
        _SIGNAL_CACHE[name] = _freeze_signal(factory())

    return _SIGNAL_CACHE[name]


def _transpose_frequencies(
    frequencies: Iterable[float], semitones: float
) -> tuple[float, ...]:
    """Transpose frequencies by an equal-tempered semitone interval."""
    multiplier = 2 ** (semitones / 12)
    return tuple(frequency * multiplier for frequency in frequencies)


def pad_note(
    frequencies: Iterable[float],
    duration: float = 3.0,
    sample_rate: int = 48000,
    target_rms_dbfs: float = -36.0,
    attack_seconds: float = 1.0,
    release_seconds: float = 1.0,
    detune_cents: float = 1.0,
    leading_silence_seconds: float = 1.0,
    trailing_silence_seconds: float = 1.0,
    warble_hz: float = 0.5,
    warble_depth: float = 0.4,
) -> AudioChunk:
    """Generate a stereo pad with a leveled sustain and volume tremolo.

    Args:
        frequencies: Frequencies in hertz for the simultaneously played notes.
        duration: Duration of the pad in seconds, excluding silence.
        sample_rate: Output sample rate in hertz.
        target_rms_dbfs: RMS level in dBFS before tremolo and peak limiting.
        attack_seconds: Fade-in duration in seconds.
        release_seconds: Fade-out duration in seconds.
        detune_cents: Maximum detuning of the quiet unison voices in cents.
        leading_silence_seconds: Silence added before the pad.
        trailing_silence_seconds: Silence added after the pad.
        warble_hz: Volume modulation cycles per second. Zero disables tremolo.
        warble_depth: Fractional gain drop at the trough, from 0 to 1.

    Returns:
        AudioChunk: Stereo float32 audio with shape ``(samples, 2)``.

    Raises:
        ValueError: If the frequencies, duration, sample rate, timing,
            or tremolo settings are invalid.
    """
    note_frequencies = tuple(frequencies)

    if not note_frequencies or any(
        not np.isfinite(frequency) or frequency <= 0 for frequency in note_frequencies
    ):
        raise ValueError("all notes must have finite positive frequencies")
    if duration <= 0:
        raise ValueError("duration must be positive")
    if sample_rate <= 412:
        raise ValueError("sample rate must exceed twice the 206 Hz cutoff")
    if (
        min(
            attack_seconds,
            release_seconds,
            leading_silence_seconds,
            trailing_silence_seconds,
        )
        < 0
    ):
        raise ValueError("timing values must be nonnegative")
    if not np.isfinite(warble_hz) or warble_hz < 0:
        raise ValueError("warble rate must be finite and nonnegative")
    if not 0.0 <= warble_depth <= 1.0:
        raise ValueError("warble depth must be between 0 and 1")

    sample_count = max(1, int(duration * sample_rate))
    time = np.arange(sample_count, dtype=np.float64) / sample_rate
    signal = np.zeros(sample_count, dtype=np.float64)

    for frequency in note_frequencies:
        for cents, gain in (
            (-detune_cents, 0.1),
            (0.0, 0.6),
            (detune_cents, 0.1),
        ):
            detuned_frequency = frequency * 2 ** (cents / 1200)
            signal += gain * np.sin(2 * np.pi * detuned_frequency * time)

    signal /= len(note_frequencies)

    sos = butter(
        3,
        206.0,
        btype="lowpass",
        fs=sample_rate,
        output="sos",
    )
    filtered = np.asarray(sosfilt(sos, signal), dtype=np.float64)

    power = np.square(filtered)
    reference_rms = np.sqrt(np.mean(power))
    if reference_rms > 0.0:
        window_samples = 2 * int(0.075 * sample_rate) + 1
        local_power = uniform_filter1d(power, size=window_samples, mode="reflect")
        local_power = uniform_filter1d(local_power, size=window_samples, mode="reflect")
        local_rms = np.sqrt(np.maximum(local_power, 0.0))
        filtered *= reference_rms / np.maximum(local_rms, 0.5 * reference_rms)

    attack_samples = min(int(attack_seconds * sample_rate), sample_count)
    release_samples = min(int(release_seconds * sample_rate), sample_count)

    if attack_samples:
        filtered[:attack_samples] *= (
            np.sin(np.linspace(0, np.pi / 2, attack_samples)) ** 2
        )
    if release_samples:
        filtered[-release_samples:] *= (
            np.sin(np.linspace(np.pi / 2, 0, release_samples)) ** 2
        )
        filtered[-1] = 0.0

    stereo = np.column_stack((filtered * 0.96, filtered * 1.04))
    target_rms = 10 ** (target_rms_dbfs / 20)
    rms = np.sqrt(np.mean(np.square(stereo), dtype=np.float64))

    if rms > 0.0:
        stereo *= target_rms / rms

    if warble_hz > 0.0 and warble_depth > 0.0:
        lfo = 0.5 * (1.0 - np.cos(2 * np.pi * warble_hz * time))
        stereo *= (1.0 - warble_depth * lfo)[:, None]

    peak = np.max(np.abs(stereo))
    if peak > 0.95:
        stereo *= 0.95 / peak

    leading_silence = np.zeros(
        (int(leading_silence_seconds * sample_rate), 2), dtype=np.float64
    )
    trailing_silence = np.zeros(
        (int(trailing_silence_seconds * sample_rate), 2), dtype=np.float64
    )

    return np.ascontiguousarray(
        np.vstack((leading_silence, stereo, trailing_silence)),
        dtype=np.float32,
    )


def generate_test_tone(
    frequency: float,
    duration: float,
    sample_rate: int = BASE_SR,
) -> AudioChunk:
    """Generate an unfiltered sine tone with short fades for speaker testing.

    Args:
        frequency: Positive tone frequency in hertz, below the Nyquist rate.
        duration: Tone duration in seconds.
        sample_rate: Output sample rate in hertz.

    Returns:
        AudioChunk: Contiguous stereo float32 audio with short fades.

    Raises:
        BadAudioError: The frequency, duration, or sample rate is invalid.
    """
    if frequency <= 0 or frequency >= sample_rate / 2:
        raise BadAudioError("tone frequency must be between zero and the Nyquist rate")
    if duration <= 0:
        raise BadAudioError("tone duration must be positive")
    if sample_rate <= 0:
        raise BadAudioError("sample rate must be positive")

    sample_count = max(1, int(duration * sample_rate))
    time = np.arange(sample_count, dtype=np.float32) / np.float32(sample_rate)
    mono = np.sin(np.float32(2 * np.pi * frequency) * time) * np.float32(0.22)
    fade_samples = min(int(0.02 * sample_rate), sample_count // 2)
    if fade_samples:
        fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        mono[:fade_samples] *= fade_in
        mono[-fade_samples:] *= fade_in[::-1]

    stereo = np.column_stack((mono, mono))
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _load_readiness_signal() -> AudioChunk:
    """Generate Celune's startup readiness sound."""
    return pad_note(_READINESS_FREQUENCIES)


def readiness_signal() -> AudioChunk:
    """Dynamically generate Celune's readiness sound.

    Returns:
        AudioChunk: The readiness sound formatted as a NumPy array, or silent array if not found.
    """

    return _cached_signal("readiness", _load_readiness_signal)


def sleeping_signal() -> AudioChunk:
    """Dynamically generate Celune's sleeping sound.

    Returns:
        AudioChunk: The sleeping sound formatted as a NumPy array, or a silent array if the readiness sound wasn't
        found.
    """

    return _cached_signal(
        "sleeping",
        lambda: pad_note(
            _transpose_frequencies(_READINESS_FREQUENCIES, -1),
        ),
    )


def working_signal() -> AudioChunk:
    """Dynamically generate Celune's working sound.

    Returns:
        AudioChunk: The working sound formatted as a NumPy array, or a silent array if the readiness sound wasn't found.
    """

    return _cached_signal(
        "working",
        lambda: pad_note(
            _transpose_frequencies(_READINESS_FREQUENCIES, 4),
        ),
    )


def error_signal() -> AudioChunk:
    """Dynamically generate Celune's error sound.

    Returns:
        AudioChunk: The error sound formatted as a NumPy array, or a silent array if the readiness sound wasn't found.
    """

    def factory() -> AudioChunk:
        stacked_frequencies = _READINESS_FREQUENCIES + _transpose_frequencies(
            _READINESS_FREQUENCIES,
            6,
        )
        return pad_note(stacked_frequencies)

    return _cached_signal("error", factory)


def _soften(
    audio: AudioChunk,
    sr: int,
    duration: float = 0.2,
    start_gain: float = 0.5,
    end: bool = False,
) -> AudioChunk:
    """Soften the leading or trailing audio."""
    samples = int(sr * duration)
    samples = min(samples, len(audio))

    ramp = np.linspace(start_gain, 1.0, samples, dtype=np.float32)

    if not end:
        audio[:samples, 0] *= ramp
        audio[:samples, 1] *= ramp
    else:
        audio[-samples:, 0] *= ramp
        audio[-samples:, 1] *= ramp

    return audio


def _split(audio: AudioChunk, sr: int, chunk_size: float) -> Iterable[AudioChunk]:
    """Chop up input audio into chunks."""
    duration = chunk_size * 0.08
    frames = max(1, int(sr * duration))

    for i in range(0, len(audio), frames):
        yield audio[i : i + frames]


resample_audio = _resample_audio
make_stereo = _make_stereo
to_48khz = _to_48khz
soft_limit_stereo = _soft_limit_stereo
soften = _soften
split = _split


def is_silent_utterance(audio: AudioChunk) -> tuple[bool, int]:
    """Validate if this utterance is silent or not.

    Args:
        audio: NumPy array containing target audio.

    Returns:
        tuple[bool, int]: Whether this utterance is silent and how silent it is.
    """
    rms = np.sqrt(np.mean(np.square(audio)))

    if rms <= 0.001:  # likely only contains surface noise
        return True, UtteranceLoudnessTier.SILENT
    if rms <= 0.01:  # some speech occurred, but it is suspicious
        return True, UtteranceLoudnessTier.SUSPICIOUS

    # Celune spoke normally
    return False, UtteranceLoudnessTier.NORMAL


class StreamingPedalboardReverb:
    """Stateful reverb based on `pedalboard`."""

    def __init__(self) -> None:
        self.strength = 0.0
        self._first_chunk = True
        self._last_strength: Optional[float] = None

        # default Celune reverb, with strength control
        self.reverb = Reverb(
            room_size=0.5,
            damping=0.75,
            width=0.85,
            wet_level=0.0,
            dry_level=1.0,
        )

        self.board = Pedalboard([self.reverb])

    def _update_params(self) -> None:
        """Update reverb strength."""
        s = float(np.clip(self.strength, 0.0, 1.0))
        if self._last_strength == s:
            return

        self._last_strength = s

        wet = 0.16 * (s**2)
        dry = 1.0 - wet

        self.reverb.wet_level = wet
        self.reverb.dry_level = dry

    def process(self, audio: AudioChunk, sr: int = BASE_SR) -> AudioChunk:
        """Apply reverb effect.

        Args:
            audio: Stereo audio shaped ``(samples, 2)``.
            sr: The sample rate of the input audio.

        Returns:
            AudioChunk: The processed stereo audio chunk.

        Raises:
            AudioMismatchError: ``audio`` is not stereo audio shaped ``(samples, 2)``.
        """
        if audio.ndim != 2 or audio.shape[1] != 2:
            raise AudioMismatchError(
                f"expected stereo audio shaped (samples, 2), got {audio.shape}"
            )

        self._update_params()

        chunk = audio.transpose().astype(np.float32, copy=False)

        out = self.board.process(
            chunk,
            sample_rate=sr,
            reset=self._first_chunk,
        )

        self._first_chunk = False
        return np.ascontiguousarray(out.transpose().astype(np.float32, copy=False))

    def flush(
        self, sr: int = BASE_SR, threshold: float = 1e-4, max_secs: float = 3.0
    ) -> AudioChunk:
        """Extract the remaining reverb by pushing silence.

        Args:
            sr: The sample rate used for the generated silence.
            threshold: The RMS threshold below which the tail is considered done.
            max_secs: The maximum amount of tail audio to extract.

        Returns:
            AudioChunk: The remaining reverb tail as stereo audio.
        """
        chunk_size = int(0.1 * sr)
        max_chunks = int(max_secs / 0.1)

        outputs = []

        silence = np.zeros((chunk_size, 2), dtype=np.float32)

        for _ in range(max_chunks):
            out = self.process(silence, sr)

            rms = np.sqrt(np.mean(out**2))

            if rms < threshold:
                break

            outputs.append(out)

        if outputs:
            return np.concatenate(outputs, axis=0)
        return np.zeros((0, 2), dtype=np.float32)

    def reset(self) -> None:
        """Reset reverb state."""
        self._first_chunk = True

    update_params = _update_params
