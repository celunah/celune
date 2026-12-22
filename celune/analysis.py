# SPDX-License-Identifier: Apache-2.0
"""Analyze a WAV file and generate a radar chart plus a text report."""

import pathlib
import sqlite3
import warnings
import threading
import contextlib
from typing import Optional, TextIO, cast
from collections.abc import Callable

import numpy as np
import torch
import librosa
import matplotlib
from numpy import typing as npt
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt
from matplotlib import rcParams, font_manager
from matplotlib.projections import PolarAxes

from .cvs import (
    language_key,
    calculate_cvs,
    word_error_counts,
    record_cvs_utterance,
    supports_word_error_rate,
)
from .i18n import string
from .paths import runtime_root, huggingface_progress
from .utils import run_async
from .compat import torchao_compatibility
from .cevoice import ManifestValue, default_loader
from .constants import N_A_NUMERIC
from .registry.other import VOICE_EMBEDDING_MODEL
from .typing.aliases import AudioChunk
from .typing.analysis import (
    TextConfig,
    VoiceMatch,
    EmbeddingModel,
    TextConfigValue,
    EmbeddingPayload,
    EmbeddingProcessor,
)
from .registry.consent import (
    is_pinned_model_revision,
    require_model_consent,
)

matplotlib.use("Agg")

# this font is included within Celune
# check resources/fonts to find the font files
font_path = runtime_root() / "resources" / "fonts"
if font_path.exists():
    for font in font_path.iterdir():
        if font.suffix.lower() in {".ttf", ".otf"}:
            font_manager.fontManager.addfont(font)

rcParams["font.family"] = "Outfit Thin"

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

_EMBEDDING_MODEL: Optional[EmbeddingModel] = None
_EMBEDDING_PROCESSOR: Optional[EmbeddingProcessor] = None

TEXT_CONFIG: TextConfig = {
    "trait_labels": {
        "Calmness": "Calmness",
        "Energy": "Energy",
        "Softness": "Softness",
        "Clarity": "Clarity",
        "Expressiveness": "Expressiveness",
        "Presence": "Presence",
        "Playfulness": "Playfulness",
    },
    "graph": {
        "title": "Your Character's Voice Report",
        "status_ok": "Your character is performing normally.",
        "status_na": "Your character did not say anything.",
        "status_underperforming_single": "Your character's {traits} is underperforming.",
        "status_watch_single": "Your character's {traits} is driving their tone.",
        "status_watch_multi": "Your character's {traits} are driving their tone.",
        "status_high_single": "Your character's {traits} is overpowering.",
        "status_high_multi": "Your character's {traits} are overpowering.",
    },
    "report": {
        "title": "CHARACTER VOICE REPORT",
        "file_label": "File",
        "raw_metrics_header": "[ RAW METRICS ]",
        "traits_header": "[ DERIVED TRAIT SCORES  (0.0 = min, 1.0 = max) ]",
        "assessment_header": "[ ASSESSMENT ]",
        "note_line_1": "NOTE: Trait scores are heuristic estimates derived from",
        "note_line_2": "signal-level features. They are not ground-truth labels.",
        "duration_label": "Duration (s)",
        "sample_rate_label": "Sample rate (Hz)",
        "rms_mean_label": "RMS mean",
        "rms_std_label": "RMS std",
        "dynamic_range_label": "Dynamic range (dB)",
        "mean_pitch_label": "Mean pitch / F0 (Hz)",
        "median_pitch_label": "Median pitch / F0 (Hz)",
        "pitch_std_label": "Pitch std (Hz)",
        "peak_pitch_label": "Peak pitch / F0 (Hz)",
        "pitch_variance_label": "Pitch variance (Hz^2)",
        "pitch_na": "N/A",
        "voiced_ratio_label": "Voiced ratio",
        "pause_ratio_label": "Pause ratio",
        "speaking_pace_label": "Speaking pace proxy",
        "spectral_centroid_label": "Spectral centroid (Hz)",
        "zcr_label": "Zero-crossing rate",
        "hf_energy_label": "HF energy ratio (>=4kHz)",
    },
    "assessment": {
        "warning_short_audio": (
            "This report may not be comprehensive enough to determine how "
            "your character is actually performing. Please provide a longer clip."
        ),
        "warning_pitch_failed": (
            "No voicings found. Are you sure your character said anything? "
            "Will use default values, this may be incorrect."
        ),
        "duration": "Audio duration is {duration:.2f} seconds.",
        "pitch_mean": "Mean pitch is {hz:.1f} Hz, it {description}.",
        "pitch_unknown": "Mean pitch could not be determined from this sample.",
        "pitch_desc_very_deep": "is a very low voice",
        "pitch_desc_low_male": "is a low male voice",
        "pitch_desc_mid_male_low_female": "is a low female or mid male voice",
        "pitch_desc_mid_female": "is a mid female voice",
        "pitch_desc_high_female": "is a high female voice",
        "pitch_desc_very_high": "is a very high voice",
        "trait_level": "{trait} is {level} ({score:.2f}).",
        "level_low": "low",
        "level_moderate_low": "moderate-low",
        "level_moderate_high": "moderate-high",
        "level_high": "high",
        "overall_calm": "Overall, this sample sounds calm and controlled.",
        "overall_energetic": "Overall, this sample is energetic and expressive.",
        "overall_steady": "Overall, this sample sounds steady and measured.",
        "overall_playful": "Overall, this voice has a noticeably playful character.",
        "overall_presence": "Overall, this voice has strong presence and authority.",
        "overall_balanced": "Overall, the voice shows a balanced mix of traits.",
        "high_pause_ratio": (
            "A high pause ratio suggests deliberate pacing or significant silence."
        ),
    },
}


def _text(*keys: str) -> str:
    """Fetch a configurable text value from ``TEXT_CONFIG``."""
    value: TextConfigValue = TEXT_CONFIG
    for key in keys:
        if not isinstance(value, dict):
            raise KeyError(key)
        value = value[key]
    return cast(str, value)


def _trait_label(trait_name: str) -> str:
    """Return the display label for a trait."""
    return _text("trait_labels", trait_name)


def _join_trait_names(trait_names: list[str]) -> str:
    """Join display trait names in a readable way."""
    display_names = [_trait_label(name) for name in trait_names]
    if len(display_names) == 1:
        return display_names[0]
    if len(display_names) == 2:
        return f"{display_names[0]} and {display_names[1]}"
    return ", ".join(display_names[:-1]) + f", and {display_names[-1]}"


def load_audio(voice: pathlib.Path) -> tuple[AudioChunk, int]:
    """Load a WAV file while preserving the native sample rate.

    Args:
        voice: Path to the voice sample to load.

    Returns:
        tuple[AudioChunk, int]: The mono waveform and native sample rate.
    """
    y, sr = librosa.load(str(voice), sr=None, mono=True)
    return y, int(sr)


def compute_raw_metrics(y: npt.NDArray[np.float32], sr: int) -> dict:
    """Compute low-level audio descriptors from a mono signal.

    Args:
        y: The mono audio waveform.
        sr: The waveform sample rate.

    Returns:
        dict: Raw signal metrics used by the voice report.
    """
    metrics = {
        "duration_s": librosa.get_duration(y=y, sr=sr),
        "sample_rate": sr,
    }

    rms_frames = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    metrics["rms_mean"] = float(np.mean(rms_frames))
    metrics["rms_std"] = float(np.std(rms_frames))

    rms_db = librosa.amplitude_to_db(rms_frames + 1e-9)
    metrics["dynamic_range_db"] = float(np.max(rms_db) - np.min(rms_db))

    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
        frame_length=2048,
        hop_length=512,
    )
    voiced_f0 = f0[voiced_flag]

    if len(voiced_f0) > 0:
        metrics["pitch_mean_hz"] = float(np.nanmean(voiced_f0))
        metrics["pitch_median_hz"] = float(np.nanmedian(voiced_f0))
        metrics["pitch_std_hz"] = float(np.nanstd(voiced_f0))
        metrics["pitch_peak_hz"] = float(np.nanmax(voiced_f0))
        metrics["pitch_variance"] = float(np.nanvar(voiced_f0))
        metrics["pitch_extraction_ok"] = True
    else:
        metrics["pitch_mean_hz"] = N_A_NUMERIC
        metrics["pitch_median_hz"] = N_A_NUMERIC
        metrics["pitch_std_hz"] = N_A_NUMERIC
        metrics["pitch_peak_hz"] = N_A_NUMERIC
        metrics["pitch_variance"] = N_A_NUMERIC
        metrics["pitch_extraction_ok"] = False

    metrics["voiced_ratio"] = float(np.mean(voiced_flag))
    metrics["pause_ratio"] = 1.0 - metrics["voiced_ratio"]

    hop_duration_s = 512 / sr
    num_voiced_frames = int(np.sum(voiced_flag))
    metrics["voice_extraction_ok"] = num_voiced_frames > 0
    metrics["speaking_pace_proxy"] = (
        num_voiced_frames * hop_duration_s / max(metrics["duration_s"], 1e-6)
    )

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=512)[0]
    metrics["spectral_centroid_mean"] = float(np.mean(centroid))

    zcr = librosa.feature.zero_crossing_rate(y, hop_length=512)[0]
    metrics["zcr_mean"] = float(np.mean(zcr))

    stft = np.abs(librosa.stft(y, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr)
    hf_mask = freqs >= 4000
    hf_energy = float(np.sum(stft[hf_mask, :] ** 2))
    total_energy = float(np.sum(stft**2)) + 1e-9
    metrics["hf_energy_ratio"] = hf_energy / total_energy

    return metrics


def _embedding_tensor_to_numpy(value: EmbeddingPayload) -> npt.NDArray[np.float32]:
    """Convert a supported embedding object to a normalized 1D NumPy array."""
    if isinstance(value, dict):
        if "speaker_embedding" in value:
            value = value["speaker_embedding"]
        elif len(value) == 1:
            value = next(iter(value.values()))
        else:
            raise ValueError("reference embedding dict has no speaker_embedding key")

    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().float().numpy()
    else:
        array = np.asarray(value, dtype=np.float32)

    array = np.squeeze(array).astype(np.float32, copy=False)
    if array.ndim != 1:
        raise ValueError(f"expected a 1D embedding, got shape {array.shape}")
    if array.shape[0] != 2048:
        raise ValueError(f"expected a 2048-size embedding, got {array.shape[0]}")
    return array


def _load_reference_embedding(voice: str) -> npt.NDArray[np.float32]:
    """Load a packaged Qwen3 reference embedding for your character's voice."""
    loader = default_loader()
    if loader is None:
        raise FileNotFoundError(
            "no compatible CEVOICE/CECHAR package with reference embeddings is loaded"
        )
    try:
        ref_path = loader.materialize(voice, "pt")
    except KeyError as error:
        raise FileNotFoundError(f"{voice}.pt not found") from error
    try:
        value = torch.load(ref_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"invalid reference embedding for {voice}") from error

    if isinstance(value, dict):
        if set(value) != {"speaker_embedding"}:
            raise ValueError(f"invalid reference embedding for {voice}")
        value = value["speaker_embedding"]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"invalid reference embedding for {voice}")
    if value.dtype != torch.float32 or value.ndim not in {1, 2}:
        raise ValueError(f"invalid reference embedding for {voice}")
    if value.shape not in {(2048,), (1, 2048)}:
        raise ValueError(f"invalid reference embedding for {voice}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"invalid reference embedding for {voice}")
    return _embedding_tensor_to_numpy(value)


def _available_reference_voices() -> list[str]:
    """Return available packaged reference embedding names."""
    loader = default_loader()
    if loader is None:
        return []
    return sorted(
        voice
        for voice in loader.bundle.voices
        if "pt"
        in cast(
            dict[str, ManifestValue],
            loader.bundle.voices[voice].get("assets", {}),
        )
    )


def _load_embedding_model(
    progress_callback: Optional[
        Callable[[Optional[float], Optional[float]], None]
    ] = None,
) -> tuple[EmbeddingProcessor, EmbeddingModel]:
    """Load and cache the Qwen3 speaker embedding processor/model."""
    global _EMBEDDING_MODEL, _EMBEDDING_PROCESSOR

    if _EMBEDDING_MODEL is None or _EMBEDDING_PROCESSOR is None:
        metadata = require_model_consent(VOICE_EMBEDDING_MODEL)
        revision = metadata.revision
        trust_remote_code = is_pinned_model_revision(
            VOICE_EMBEDDING_MODEL,
            revision,
        )
        with torchao_compatibility():
            from transformers import AutoModel, AutoProcessor

            with huggingface_progress(progress_callback):
                _EMBEDDING_PROCESSOR = cast(
                    EmbeddingProcessor,
                    AutoProcessor.from_pretrained(
                        VOICE_EMBEDDING_MODEL,
                        trust_remote_code=trust_remote_code,
                        revision=revision,
                    ),
                )
                _EMBEDDING_MODEL = cast(
                    EmbeddingModel,
                    AutoModel.from_pretrained(
                        VOICE_EMBEDDING_MODEL,
                        trust_remote_code=trust_remote_code,
                        revision=revision,
                    ),
                )
        _EMBEDDING_MODEL.eval()
        with contextlib.suppress(AttributeError):
            _EMBEDDING_MODEL.to(torch.device("cpu"))

    return _EMBEDDING_PROCESSOR, _EMBEDDING_MODEL


def _compute_qwen3_embedding(
    y: npt.NDArray[np.float32],
    sr: int,
    progress_callback: Optional[
        Callable[[Optional[float], Optional[float]], None]
    ] = None,
) -> npt.NDArray[np.float32]:
    """Compute a Qwen3 ECAPA-TDNN speaker embedding for a mono waveform."""
    with torchao_compatibility():
        processor, model = _load_embedding_model(progress_callback)
        inputs = processor(y, sampling_rate=sr)
        inputs = {
            key: value.to("cpu") if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }

        with torch.no_grad():
            output = model(**inputs).last_hidden_state

    return _embedding_tensor_to_numpy(output)


def _cosine_similarity_percent(
    embedding: npt.NDArray[np.float32],
    reference: npt.NDArray[np.float32],
) -> tuple[float, float]:
    """Return cosine similarity and a clipped percentage-style score."""
    denom = float(np.linalg.norm(embedding) * np.linalg.norm(reference))
    if denom <= 1e-9:
        raise ValueError("embedding norm is zero")

    cosine = float(np.dot(embedding, reference) / denom)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    percent = float(np.clip(cosine, 0.0, 1.0) * 100.0)
    return cosine, percent


def _voice_drift_level(drift_percent: float) -> str:
    """Return a readable drift level for a reference similarity gap."""
    if drift_percent <= 3.0:
        return "stable"
    if drift_percent <= 6.0:
        return "expressive"
    if drift_percent <= 10.0:
        return "weak"
    return "wrong"


embedding_tensor_to_numpy = _embedding_tensor_to_numpy
load_reference_embedding = _load_reference_embedding
available_reference_voices = _available_reference_voices
cosine_similarity_percent = _cosine_similarity_percent
voice_drift_level = _voice_drift_level


def add_reference_similarity_metrics(
    metrics: dict,
    y: npt.NDArray[np.float32],
    sr: int,
    reference_voice: Optional[str],
    progress_callback: Optional[
        Callable[[Optional[float], Optional[float]], None]
    ] = None,
) -> None:
    """Add Qwen3 speaker embedding similarity metrics when possible.

    Args:
        metrics: The reference similarity metrics.
        y: The NumPy array of the voice.
        sr: The sample rete of the voice.
        reference_voice: The reference voice to check against.
        progress_callback: Callback receiving Hugging Face transfer progress.
    """
    if not reference_voice:
        return

    metrics["reference_voice"] = reference_voice
    try:
        generated_embedding = _compute_qwen3_embedding(y, sr, progress_callback)
        reference_embedding = _load_reference_embedding(reference_voice)
        cosine, percent = _cosine_similarity_percent(
            generated_embedding,
            reference_embedding,
        )
        matches: list[VoiceMatch] = []
        for voice in _available_reference_voices():
            ref_embedding = _load_reference_embedding(voice)
            ref_cosine, ref_percent = _cosine_similarity_percent(
                generated_embedding,
                ref_embedding,
            )
            matches.append(
                {
                    "voice": voice,
                    "cosine": ref_cosine,
                    "percent": ref_percent,
                }
            )
    except Exception as exc:
        metrics["voice_similarity_ok"] = False
        metrics["voice_similarity_error"] = string(
            "analysis.reference_similarity_error",
            reason=str(exc),
        )
        return

    matches.sort(key=lambda smatch: smatch["percent"], reverse=True)
    metrics["voice_similarity_ok"] = True
    metrics["voice_similarity_cosine"] = cosine
    metrics["voice_similarity_percent"] = percent
    metrics["voice_drift_percent"] = 100.0 - percent
    metrics["voice_drift_level"] = _voice_drift_level(metrics["voice_drift_percent"])
    metrics["voice_similarity_matches"] = matches

    # predicted voice match from CEVOICE doesn't match currently selected voice
    metrics["voice_similarity_status"] = "MISMATCH"
    if matches:
        best_match = matches[0]
        metrics["voice_similarity_best_match"] = best_match
        if best_match.get("voice") == reference_voice:
            # predicted voice match from CEVOICE matches currently selected voice
            metrics["voice_similarity_status"] = "OK"

    if len(matches) > 1:
        best_match = matches[0]
        next_match = matches[1]
        metrics["voice_similarity_next_closest"] = next_match
        metrics["voice_similarity_margin"] = best_match.get(
            "percent", 0.0
        ) - next_match.get("percent", 0.0)


def _add_word_error_metrics(
    metrics: dict,
    y: npt.NDArray[np.float32],
    sr: int,
    reference_text: Optional[str],
    language: Optional[str],
) -> None:
    """Transcribe generated speech with the reviewed small TTS ASR model."""
    if not reference_text or not reference_text.strip():
        metrics["wer_ok"] = False
        return
    if not supports_word_error_rate(reference_text):
        metrics["wer_ok"] = False
        return

    transcriber = None
    try:
        from .persona.asr import WhisperTranscriber
        from .registry.asr import WHISPER_TINY_MODEL_ID

        resolved_language = language_key(language)
        transcriber = WhisperTranscriber(
            WHISPER_TINY_MODEL_ID,
            language=None if resolved_language == "unknown" else resolved_language,
            allow_cpu=True,
        )
        hypothesis = transcriber.transcribe(y, sr)
        wer_counts = word_error_counts(reference_text, hypothesis)
        if wer_counts is None:
            metrics["wer_ok"] = False
            return
        wer_errors, wer_reference_words = wer_counts
        wer_percent = 100.0 * wer_errors / wer_reference_words
        metrics["wer_percent"] = wer_percent
        metrics["wer_errors"] = wer_errors
        metrics["wer_reference_words"] = wer_reference_words
        metrics["wer_ok"] = True
    except Exception as error:
        metrics["wer_ok"] = False
        metrics["wer_error"] = str(error)
    finally:
        if transcriber is not None:
            with contextlib.suppress(Exception):
                transcriber.unload()


def _clip_norm(value: float, low: float, high: float) -> float:
    """Map ``value`` from ``[low, high]`` to ``[0.0, 1.0]`` and clip."""
    return float(np.clip((value - low) / (high - low + 1e-9), 0.0, 1.0))


def _blend_colors(color_a: str, color_b: str, mix: float) -> str:
    """Blend two colors and return the result as a hex string."""
    color_a_rgb = np.array(mcolors.to_rgb(color_a))
    color_b_rgb = np.array(mcolors.to_rgb(color_b))
    blended = (1.0 - mix) * color_a_rgb + mix * color_b_rgb
    rgb = tuple(float(channel) for channel in blended)
    return mcolors.to_hex(cast(tuple[float, float, float], rgb))


def _summarize_trait_status(traits: dict) -> tuple[str, str]:
    """Return a short bottom status message and its associated color."""
    base_color = "#CEBAFF"
    warn_color = "#F0E68C"
    high_color = "#F07178"

    trait_weights = {
        "presence": 1.5,
        "clarity": 1.4,
        "energy": 1.3,
        "expressiveness": 1.0,
        "softness": 0.9,
        "calmness": 0.7,
        "playfulness": 0.6,
    }

    high_traits = {name: score for name, score in traits.items() if score >= 0.8}
    warning_traits = {
        name: score for name, score in traits.items() if 0.6 <= score < 0.8
    }
    low_traits = {name: score for name, score in traits.items() if score < 0.3}

    if all(not trait for trait in traits.values()):
        return _text("graph", "status_na"), high_color

    if high_traits:
        joined = _join_trait_names(list(high_traits.keys())).lower()
        template_key = (
            "status_high_single" if len(high_traits) == 1 else "status_high_multi"
        )
        message = _text("graph", template_key).format(traits=joined)
        return message, high_color

    if warning_traits:
        joined = _join_trait_names(list(warning_traits.keys())).lower()
        template_key = (
            "status_watch_single" if len(warning_traits) == 1 else "status_watch_multi"
        )
        message = _text("graph", template_key).format(traits=joined)
        return message, warn_color

    if len(low_traits) >= 4:
        worst_trait = max(
            low_traits,
            key=lambda name: (0.5 - low_traits[name]) * trait_weights.get(name, 1.0),
        )
        message = _text("graph", "status_underperforming_single").format(
            traits=worst_trait.lower()
        )
        return message, warn_color

    return _text("graph", "status_ok"), base_color


def compute_traits(m: dict) -> dict:
    """Derive heuristic voice trait scores in the ``0.0`` to ``1.0`` range.

    Args:
        m: Raw metrics returned by ``compute_raw_metrics``.

    Returns:
        dict: Derived trait scores keyed by trait name.
    """
    traits = {}

    pitch_hz = m["pitch_mean_hz"] if m["pitch_extraction_ok"] else 200.0
    pitch_var = m["pitch_variance"] if m["pitch_extraction_ok"] else 0.0

    pitch_stability = 1.0 - _clip_norm(pitch_var, 0, 8000)
    range_stability = 1.0 - _clip_norm(m["dynamic_range_db"], 5, 30)
    pace_calm = 1.0 - abs(m["speaking_pace_proxy"] - 0.45) / 0.45
    traits["Calmness"] = float(
        np.clip(
            0.4 * pitch_stability + 0.35 * range_stability + 0.25 * max(pace_calm, 0),
            0.0,
            1.0,
        )
    )

    loudness_score = _clip_norm(m["rms_mean"], 0.005, 0.15)
    voiced_score = _clip_norm(m["voiced_ratio"], 0.3, 0.9)
    pace_score = _clip_norm(m["speaking_pace_proxy"], 0.2, 0.8)
    traits["Energy"] = float(
        np.clip(
            0.4 * loudness_score + 0.35 * voiced_score + 0.25 * pace_score,
            0.0,
            1.0,
        )
    )

    quietness = 1.0 - _clip_norm(m["rms_mean"], 0.005, 0.15)
    warmth = 1.0 - _clip_norm(m["spectral_centroid_mean"], 1000, 4000)
    traits["Softness"] = float(np.clip(0.55 * quietness + 0.45 * warmth, 0.0, 1.0))

    hf_score = _clip_norm(m["hf_energy_ratio"], 0.02, 0.15)
    noise_penalty = 1.0 - _clip_norm(m["zcr_mean"], 0.05, 0.25)
    traits["Clarity"] = float(np.clip(0.6 * hf_score + 0.4 * noise_penalty, 0.0, 1.0))

    pitch_exp = _clip_norm(pitch_var, 0, 8000)
    range_exp = _clip_norm(m["dynamic_range_db"], 5, 30)
    traits["Expressiveness"] = float(
        np.clip(0.6 * pitch_exp + 0.4 * range_exp, 0.0, 1.0)
    )

    pause_penalty = 1.0 - _clip_norm(m["pause_ratio"], 0.1, 0.6)
    traits["Presence"] = float(
        np.clip(0.5 * loudness_score + 0.5 * pause_penalty, 0.0, 1.0)
    )

    pitch_height = _clip_norm(pitch_hz, 100, 350)
    traits["Playfulness"] = float(
        np.clip(0.35 * pitch_height + 0.35 * pitch_exp + 0.30 * pace_score, 0.0, 1.0)
    )

    if m["voice_extraction_ok"]:
        return traits
    return {
        "Calmness": 0.0,
        "Energy": 0.0,
        "Softness": 0.0,
        "Clarity": 0.0,
        "Expressiveness": 0.0,
        "Presence": 0.0,
        "Playfulness": 0.0,
    }


def generate_assessment(m: dict, traits: dict) -> list[str]:
    """Generate human-readable assessment lines for the voice sample.

    Args:
        m: Raw metrics returned by ``compute_raw_metrics``.
        traits: Derived trait scores returned by ``compute_traits``.

    Returns:
        list[str]: Human-readable assessment lines.
    """
    lines = []

    if m["duration_s"] < 2.0:
        lines.append(_text("assessment", "warning_short_audio"))
    if not m["pitch_extraction_ok"]:
        lines.append(_text("assessment", "warning_pitch_failed"))

    lines.append(_text("assessment", "duration").format(duration=m["duration_s"]))

    if m["pitch_extraction_ok"]:
        hz = m["pitch_mean_hz"]
        if hz < 100:
            pitch_desc = _text("assessment", "pitch_desc_very_deep")
        elif hz < 165:
            pitch_desc = _text("assessment", "pitch_desc_low_male")
        elif hz < 210:
            pitch_desc = _text("assessment", "pitch_desc_mid_male_low_female")
        elif hz < 280:
            pitch_desc = _text("assessment", "pitch_desc_mid_female")
        elif hz < 360:
            pitch_desc = _text("assessment", "pitch_desc_high_female")
        else:
            pitch_desc = _text("assessment", "pitch_desc_very_high")
        lines.append(
            _text("assessment", "pitch_mean").format(hz=hz, description=pitch_desc)
        )
    else:
        lines.append(_text("assessment", "pitch_unknown"))

    def level(trait_score: float) -> str:
        if trait_score < 0.25:
            return _text("assessment", "level_low")
        if trait_score < 0.50:
            return _text("assessment", "level_moderate_low")
        if trait_score < 0.75:
            return _text("assessment", "level_moderate_high")
        return _text("assessment", "level_high")

    for trait, score in traits.items():
        lines.append(
            _text("assessment", "trait_level").format(
                trait=_trait_label(trait),
                level=level(score),
                score=score,
            )
        )

    calm = traits["Calmness"]
    energy = traits["Energy"]
    expr = traits["Expressiveness"]
    presence = traits["Presence"]
    play = traits["Playfulness"]

    if calm > 0.65 and energy < 0.45:
        lines.append(_text("assessment", "overall_calm"))
    elif energy > 0.65 and expr > 0.55:
        lines.append(_text("assessment", "overall_energetic"))
    elif calm > 0.55 and expr < 0.4:
        lines.append(_text("assessment", "overall_steady"))
    elif play > 0.6:
        lines.append(_text("assessment", "overall_playful"))
    elif presence > 0.7:
        lines.append(_text("assessment", "overall_presence"))
    else:
        lines.append(_text("assessment", "overall_balanced"))

    if m["pause_ratio"] > 0.5:
        lines.append(_text("assessment", "high_pause_ratio"))

    return lines


def plot_radar(
    traits: dict,
    title: str,
    output_path: pathlib.Path,
    metrics: Optional[dict] = None,
) -> None:
    """Draw a filled radar chart of trait scores and save it as a PNG.

    Args:
        traits: Derived trait scores keyed by trait name.
        title: Subtitle to include in the chart.
        output_path: Path where the PNG chart should be written.
        metrics: Optional raw metrics used to add contextual graph annotations.
    """
    base_color = "#CEBAFF"
    warn_color = "#F0E68C"
    high_color = "#F07178"
    grid_color = "#CEBAFF"
    inner_band_color = _blend_colors(base_color, "#1d1824", 0.55)

    trait_names = list(traits.keys())
    labels = [_trait_label(name) for name in trait_names]
    values = list(traits.values())
    num_labels = len(labels)
    max_value = max(values) if values else 0.0
    status_text, status_color = _summarize_trait_status(traits)

    angles = [index / float(num_labels) * 2 * np.pi for index in range(num_labels)]
    angles += angles[:1]
    values_plot = values + values[:1]

    if max_value <= 0.6:
        shape_color = base_color
    elif max_value <= 0.8:
        mix = _clip_norm(max_value, 0.6, 0.8)
        shape_color = _blend_colors(base_color, warn_color, mix)
    else:
        mix = _clip_norm(max_value, 0.8, 1.0)
        shape_color = _blend_colors(warn_color, high_color, mix)

    fig, ax = plt.subplots(figsize=(7.4, 8.8), subplot_kw={"polar": True})
    ax = cast(PolarAxes, ax)

    fig.patch.set_facecolor("#1d1824")
    ax.set_facecolor("#1d1824")

    band_specs = [
        (0.0, 0.3, inner_band_color, 0.18),
        (0.3, 0.3, base_color, 0.14),
        (0.6, 0.2, warn_color, 0.14),
        (0.8, 0.2, high_color, 0.16),
    ]
    for start, height, color, alpha in band_specs:
        ax.bar(
            x=0.0,
            height=height,
            width=2 * np.pi,
            bottom=start,
            align="edge",
            color=color,
            edgecolor="none",
            alpha=alpha,
            zorder=0,
        )

    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], color=grid_color, size=8)
    ax.tick_params(colors=grid_color)
    ax.spines["polar"].set_color(grid_color)
    ax.spines["polar"].set_linewidth(1.2)
    ax.grid(color=grid_color, alpha=0.18, linewidth=0.9)
    ax.tick_params(axis="x", pad=6)
    ax.set_rlabel_position(22)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=11, fontweight="bold", color=grid_color)

    ax.plot(angles, values_plot, color=shape_color, linewidth=2.8, linestyle="solid")
    ax.fill(angles, values_plot, color=shape_color, alpha=0.24)

    ax.set_title(
        f"{_text('graph', 'title')}\n{title}",
        size=13,
        fontweight="bold",
        pad=34,
        color=grid_color,
    )

    fig.text(
        0.5,
        0.055 if metrics and metrics.get("voice_similarity_ok") else 0.04,
        status_text,
        ha="center",
        va="center",
        color=status_color,
        fontsize=11,
        fontweight="bold",
    )

    if metrics and metrics.get("cvs_score") is not None:
        fig.text(
            0.5,
            0.025,
            f"CVS[{metrics.get('cvs_language', 'unknown')}]: "
            f"{metrics['cvs_score']:.1f} / 100",
            ha="center",
            va="center",
            color=grid_color,
            fontsize=10,
            fontweight="bold",
        )

    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.05, right=0.95)
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(
    m: dict,
    traits: dict,
    assessment: list[str],
    voice: pathlib.Path,
    output_path: pathlib.Path,
) -> None:
    """Write a plain-text report with metrics, traits, and assessment.

    Args:
        m: Raw metrics returned by ``compute_raw_metrics``.
        traits: Derived trait scores returned by ``compute_traits``.
        assessment: Human-readable assessment lines.
        voice: Path to the analyzed voice sample.
        output_path: Path where the text report should be written.
    """
    sep = "=" * 60

    with output_path.open("w", encoding="utf-8") as file_handle:
        file_handle.write(f"{sep}\n")
        file_handle.write(f"  {_text('report', 'title')}\n")
        file_handle.write(f"  {_text('report', 'file_label')} : {voice.name}\n")
        file_handle.write(f"{sep}\n\n")

        file_handle.write(f"{_text('report', 'raw_metrics_header')}\n")
        file_handle.write(
            f"  {_text('report', 'duration_label'):<22}: {m['duration_s']:.4f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'sample_rate_label'):<22}: {m['sample_rate']}\n"
        )
        file_handle.write(
            f"  {_text('report', 'rms_mean_label'):<22}: {m['rms_mean']:.6f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'rms_std_label'):<22}: {m['rms_std']:.6f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'dynamic_range_label'):<22}: {m['dynamic_range_db']:.2f}\n"
        )

        if m["pitch_extraction_ok"]:
            file_handle.write(
                f"  {_text('report', 'mean_pitch_label'):<22}: {m['pitch_mean_hz']:.2f}\n"
            )
            file_handle.write(
                f"  {_text('report', 'median_pitch_label'):<22}: {m['pitch_median_hz']:.2f}\n"
            )
            file_handle.write(
                f"  {_text('report', 'pitch_std_label'):<22}: {m['pitch_std_hz']:.2f}\n"
            )
            file_handle.write(
                f"  {_text('report', 'peak_pitch_label'):<22}: {m['pitch_peak_hz']:.2f}\n"
            )
            file_handle.write(
                f"  {_text('report', 'pitch_variance_label'):<22}: {m['pitch_variance']:.2f}\n"
            )
        else:
            file_handle.write(
                f"  {_text('report', 'mean_pitch_label'):<22}: {_text('report', 'pitch_na')}\n"
            )
            file_handle.write(f"  {_text('report', 'median_pitch_label'):<22}: N/A\n")
            file_handle.write(f"  {_text('report', 'pitch_std_label'):<22}: N/A\n")
            file_handle.write(f"  {_text('report', 'peak_pitch_label'):<22}: N/A\n")
            file_handle.write(f"  {_text('report', 'pitch_variance_label'):<22}: N/A\n")

        file_handle.write(
            f"  {_text('report', 'voiced_ratio_label'):<22}: {m['voiced_ratio']:.4f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'pause_ratio_label'):<22}: {m['pause_ratio']:.4f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'speaking_pace_label'):<22}: {m['speaking_pace_proxy']:.4f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'spectral_centroid_label'):<22}: {m['spectral_centroid_mean']:.2f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'zcr_label'):<22}: {m['zcr_mean']:.6f}\n"
        )
        file_handle.write(
            f"  {_text('report', 'hf_energy_label'):<22}: {m['hf_energy_ratio']:.6f}\n"
        )
        _write_cvs_report(file_handle, m)
        file_handle.write("\n")

        file_handle.write(f"{_text('report', 'traits_header')}\n")
        for trait, score in traits.items():
            bar_len = int(score * 20)
            gauge = "#" * bar_len + "-" * (20 - bar_len)
            file_handle.write(f"  {_trait_label(trait):<16} : {score:.4f}  [{gauge}]\n")
        file_handle.write("\n")

        file_handle.write(f"{_text('report', 'assessment_header')}\n")
        for line in assessment:
            file_handle.write(f"  {line}\n")
        file_handle.write("\n")

        file_handle.write(f"{sep}\n")
        file_handle.write(f"  {_text('report', 'note_line_1')}\n")
        file_handle.write(f"  {_text('report', 'note_line_2')}\n")
        file_handle.write(f"{sep}\n")


def _write_cvs_report(file_handle: TextIO, metrics: dict) -> None:
    """Write the per-utterance CVS, backend aggregate, and component inputs."""
    language = metrics.get("cvs_language", "unknown")
    score = metrics.get("cvs_score")
    aggregate = metrics.get("cvs_aggregate")
    aggregate_count = metrics.get("cvs_aggregate_count", 0)
    unavailable = string("analysis.cvs_unavailable")
    file_handle.write(f"{string('analysis.cvs_header')}\n")
    score_text = unavailable if score is None else f"{score:.1f} / 100"
    file_handle.write(f"  CVS[{language}]: {score_text}\n")
    if aggregate is None or aggregate_count == 0:
        aggregate_text = unavailable
    else:
        aggregate_text = (
            f"{aggregate:.1f} / 100 "
            f"({string('analysis.cvs_sample_count', count=aggregate_count)})"
        )
    file_handle.write(f"  CVS[all]: {aggregate_text}\n")

    component_rows = (
        (
            "analysis.cvs_voice_match",
            "cvs_voice_match_score",
            "voice_similarity_percent",
            "%",
        ),
        ("analysis.cvs_wer", "cvs_wer_score", "wer_percent", "%"),
        ("analysis.cvs_latency", "cvs_latency_score", "latency_ms", " ms"),
        (
            "analysis.cvs_realtime",
            "cvs_realtime_speed_score",
            "realtime_speed",
            "x",
        ),
    )
    for label_key, score_key, raw_key, unit in component_rows:
        component_score = metrics.get(score_key)
        raw_value = metrics.get(raw_key)
        if component_score is None or raw_value is None:
            value_text = unavailable
        else:
            value_text = f"{component_score:.1f} / 100 ({raw_value:.2f}{unit})"
            if label_key == "analysis.cvs_wer":
                wer_errors = metrics.get("wer_errors")
                wer_reference_words = metrics.get("wer_reference_words")
                if wer_errors is not None and wer_reference_words is not None:
                    value_text += (
                        " ("
                        + string(
                            "analysis.wer_edit_count",
                            errors=wer_errors,
                            words=wer_reference_words,
                        )
                        + ")"
                    )
        file_handle.write(f"  {string(label_key):<22}: {value_text}\n")


def _analyze_voice_data(
    y: npt.NDArray[np.float32],
    sr: int,
    voice: pathlib.Path,
    out_dir: pathlib.Path,
    stem: str,
    reference_voice: Optional[str] = None,
    progress_callback: Optional[
        Callable[[Optional[float], Optional[float]], None]
    ] = None,
    reference_text: Optional[str] = None,
    language: Optional[str] = None,
    backend_id: Optional[str] = None,
    latency_ms: Optional[float] = None,
    realtime_speed: Optional[float] = None,
) -> None:
    """Analyze voice audio and write report artifacts."""
    radar_path = out_dir / f"{stem}_radar.png"
    report_path = out_dir / f"{stem}_report.txt"

    metrics = compute_raw_metrics(y, sr)
    add_reference_similarity_metrics(
        metrics,
        y,
        sr,
        reference_voice,
        progress_callback,
    )
    _add_word_error_metrics(metrics, y, sr, reference_text, language)
    score = calculate_cvs(
        metrics.get("voice_similarity_percent")
        if metrics.get("voice_similarity_ok")
        else None,
        metrics.get("wer_percent") if metrics.get("wer_ok") else None,
        latency_ms,
        realtime_speed,
    )
    metrics["cvs_score"] = score.score
    metrics["cvs_voice_match_score"] = score.voice_match
    metrics["cvs_wer_score"] = score.wer
    metrics["cvs_latency_score"] = score.latency
    metrics["cvs_realtime_speed_score"] = score.realtime_speed
    metrics["cvs_language"] = language_key(language)
    metrics["latency_ms"] = latency_ms
    metrics["realtime_speed"] = realtime_speed
    if backend_id:
        try:
            aggregate, count = record_cvs_utterance(
                str(voice.resolve()),
                backend_id,
                metrics["cvs_language"],
                score,
                similarity_percent=metrics.get("voice_similarity_percent"),
                wer_percent=metrics.get("wer_percent"),
                latency_ms=latency_ms,
                realtime_speed=realtime_speed,
            )
            metrics["cvs_aggregate"] = aggregate
            metrics["cvs_aggregate_count"] = count
        except (OSError, RuntimeError, sqlite3.Error):
            metrics["cvs_aggregate"] = None
            metrics["cvs_aggregate_count"] = 0
    traits = compute_traits(metrics)
    assessment = generate_assessment(metrics, traits)
    plot_radar(traits, voice.name, radar_path, metrics)
    write_report(metrics, traits, assessment, voice, report_path)


def analyze_voice_audio(
    audio: npt.NDArray[np.float32],
    sr: int,
    display_name: str,
    out_dir: pathlib.Path,
    stem: str,
    reference_voice: Optional[str] = None,
    progress_callback: Optional[
        Callable[[Optional[float], Optional[float]], None]
    ] = None,
    *,
    reference_text: Optional[str] = None,
    language: Optional[str] = None,
    backend_id: Optional[str] = None,
    latency_ms: Optional[float] = None,
    realtime_speed: Optional[float] = None,
) -> None:
    """Analyze in-memory voice audio without any saved SFX prefix.

    Args:
        audio: Voice-only waveform. Stereo audio is mixed to mono.
        sr: Waveform sample rate.
        display_name: File name to show in generated reports.
        out_dir: Directory where report artifacts should be written.
        stem: File stem to use for report artifacts.
        reference_voice: Optional voice whose reference embedding should be compared with the analyzed audio.
        progress_callback: Callback receiving Hugging Face transfer progress.
        reference_text: Text Celune asked the TTS backend to speak.
        language: Language code used for this utterance.
        backend_id: Stable backend identifier used for aggregation.
        latency_ms: Request-to-first-audio latency in milliseconds.
        realtime_speed: Generated audio duration divided by generation time.
    """
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=1)

    _analyze_voice_data(
        y,
        sr,
        pathlib.Path(display_name),
        out_dir,
        stem,
        reference_voice,
        progress_callback,
        reference_text,
        language,
        backend_id,
        latency_ms,
        realtime_speed,
    )


def schedule_voice_analysis(
    audio: npt.NDArray[np.float32],
    sr: int,
    display_name: str,
    out_dir: pathlib.Path,
    stem: str,
    reference_voice: Optional[str],
    on_error: Callable[[Exception], None],
    *,
    reference_text: Optional[str] = None,
    language: Optional[str] = None,
    backend_id: Optional[str] = None,
    latency_ms: Optional[float] = None,
    realtime_speed: Optional[float] = None,
) -> threading.Thread:
    """Start voice analysis without blocking the caller on process startup.

    Args:
        audio: Voice-only waveform to analyze.
        sr: Waveform sample rate.
        display_name: File name to show in generated reports.
        out_dir: Directory where report artifacts are written.
        stem: File stem to use for report artifacts.
        reference_voice: Optional reference voice for similarity metrics.
        on_error: Callback for failures to start the analysis process.
        reference_text: Text Celune asked the TTS backend to speak.
        language: Language code used for this utterance.
        backend_id: Stable backend identifier used for aggregation.
        latency_ms: Request-to-first-audio latency in milliseconds.
        realtime_speed: Generated audio duration divided by generation time.

    Returns:
        threading.Thread: Daemon thread that starts the detached analysis process.
    """

    def start_process() -> None:
        try:
            run_async(
                analyze_voice_audio,
                audio,
                sr,
                display_name,
                out_dir,
                stem,
                reference_voice,
                reference_text=reference_text,
                language=language,
                backend_id=backend_id,
                latency_ms=latency_ms,
                realtime_speed=realtime_speed,
            )
        except Exception as error:
            on_error(error)

    launcher = threading.Thread(
        target=start_process,
        name="celune-voice-analysis-launcher",
        daemon=True,
    )
    launcher.start()
    return launcher


def _reference_embedding_names() -> set[str]:
    """Return available voice embedding names."""
    return set(_available_reference_voices())


def _has_reference_embedding(voice: str) -> bool:
    """Does this voice have an embedding?"""
    return voice in _reference_embedding_names()
