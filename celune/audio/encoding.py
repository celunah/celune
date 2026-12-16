# SPDX-License-Identifier: Apache-2.0
"""Encode normalized Celune audio for files and server responses."""

import io
import queue
import time
import contextlib
from collections.abc import Callable, Iterator
from typing import Literal, Optional

import numpy as np
import pyrubberband as rb
import soundfile as sf

from ..constants import BASE_SR
from ..typing.aliases import AudioChunks
from ..typing.pipeline import SpeechStreamQueue

npt = np.typing


def normalized_audio(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Return stereo audio in frame-major form for file encoding."""
    normalized = np.asarray(audio, dtype=np.float32)
    if normalized.ndim == 2 and normalized.shape[0] == 2 and normalized.shape[1] != 2:
        return normalized.transpose()
    return normalized


def flac_bytes(audio: npt.NDArray[np.float32], sample_rate: int = BASE_SR) -> bytes:
    """Encode audio as PCM24 FLAC bytes."""
    buffer = io.BytesIO()
    sf.write(
        buffer,
        normalized_audio(audio),
        sample_rate,
        format="FLAC",
        subtype="PCM_24",
    )
    return buffer.getvalue()


def wav_bytes(audio: npt.NDArray[np.float32], sample_rate: int = BASE_SR) -> bytes:
    """Encode audio as PCM24 WAV bytes."""
    buffer = io.BytesIO()
    sf.write(
        buffer,
        normalized_audio(audio),
        sample_rate,
        format="WAV",
        subtype="PCM_24",
    )
    return buffer.getvalue()


def mp3_bytes(audio: npt.NDArray[np.float32], sample_rate: int = BASE_SR) -> bytes:
    """Encode audio as MPEG Layer III bytes."""
    buffer = io.BytesIO()
    sf.write(
        buffer,
        normalized_audio(audio),
        sample_rate,
        format="MP3",
        subtype="MPEG_LAYER_III",
    )
    return buffer.getvalue()


def audio_payload(
    audio: npt.NDArray[np.float32],
    output_format: Literal["flac", "wav", "mp3"] = "flac",
    sample_rate: int = BASE_SR,
) -> bytes:
    """Encode audio in one of Celune's supported client response formats."""
    if output_format == "wav":
        return wav_bytes(audio, sample_rate)
    if output_format == "mp3":
        return mp3_bytes(audio, sample_rate)
    return flac_bytes(audio, sample_rate)


def audio_media_type(output_format: Literal["flac", "wav", "mp3"]) -> str:
    """Return the correct media type for one supported audio format."""
    if output_format == "mp3":
        return "audio/mpeg"
    return f"audio/{output_format}"


def audio_bytes(
    chunks: SpeechStreamQueue,
    on_chunk: Optional[Callable[[int], None]] = None,
    output_format: Literal["flac", "wav", "mp3"] = "flac",
    speed: float = 1.0,
) -> Iterator[bytes]:
    """Yield one encoded payload from queued 48 kHz stereo float32 chunks.

    Args:
        chunks: A queue of audio chunks.
        on_chunk: Optional callback invoked after each audio chunk is received.
        output_format: Container to use for the completed audio payload.
        speed: Rubber Band speed for the completed waveform, applied in one pass.

    Returns:
        Iterator[bytes]: The audio chunk from the queue as raw bytes.

    Raises:
        item: An exception class was raised, causing the stream to be interrupted.
        Exception: The stream was interrupted by Celune.
    """
    audio_chunks: AudioChunks = []
    chunk_count = 0
    while True:
        item = chunks.get()
        if item is None:
            break
        if isinstance(item, Exception):
            raise item

        audio_chunks.append(normalized_audio(item))
        chunk_count += 1
        if on_chunk is not None:
            on_chunk(chunk_count)

    if audio_chunks:
        audio = np.concatenate(audio_chunks)
        if speed != 1.0:
            audio = rb.time_stretch(audio, BASE_SR, speed)
            audio = np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)
        yield audio_payload(audio, output_format)
    else:
        yield audio_payload(np.empty((0, 2), dtype=np.float32), output_format)


def flac_stream_parts(
    chunks: SpeechStreamQueue,
    boundary: str,
    on_disconnect: Callable[[], bool],
    output_format: Literal["flac", "wav"] = "flac",
) -> Iterator[bytes]:
    """Yield generated audio chunks as independent PCM24 multipart parts.

    Args:
        chunks: A queue of generated 48 kHz stereo float32 audio chunks.
        boundary: The multipart boundary used to frame each audio part.
        on_disconnect: Callback used to stop speech if delivery ends early.
        output_format: Container to use for each audio part.

    Returns:
        Iterator[bytes]: Multipart framing and one payload per generated chunk.

    Raises:
        Exception: If the speech pipeline places an error in the audio queue.
    """
    completed = False
    try:
        while True:
            item = chunks.get()
            if item is None:
                yield f"--{boundary}--\r\n".encode("ascii")
                completed = True
                return
            if isinstance(item, Exception):
                raise item

            payload = audio_payload(normalized_audio(item), output_format)
            part_header = (
                f"--{boundary}\r\n"
                f"Content-Type: audio/{output_format}\r\n"
                f"Content-Length: {len(payload)}\r\n\r\n"
            ).encode("ascii")
            yield part_header + payload + b"\r\n"
    finally:
        if not completed:
            stop_requested = False
            with contextlib.suppress(Exception):
                stop_requested = on_disconnect()
            drain_started = time.monotonic()
            while True:
                try:
                    item = chunks.get(timeout=0.25)
                except queue.Empty:
                    if not stop_requested or time.monotonic() - drain_started >= 5.0:
                        break
                    continue
                if item is None:
                    break


def stream_headers(
    sample_rate: int = BASE_SR,
    output_format: Literal["flac", "wav", "mp3"] = "flac",
) -> dict[str, str]:
    """Return headers describing the encoded audio response.

    Args:
        sample_rate: Sample rate advertised in the response headers.
        output_format: Container used for the response payload.

    Returns:
        dict[str, str]: Headers describing the audio response.
    """
    return {
        "X-Audio-Format": (
            "mp3" if output_format == "mp3" else f"{output_format}-pcm24"
        ),
        "X-Sample-Rate": str(sample_rate),
        "X-Channels": "2",
    }
