"""Regression tests for streamed SoulX score continuity."""

from types import SimpleNamespace
from typing import cast
from pathlib import Path
from unittest import mock
from itertools import pairwise

import numpy as np
import pytest

from celune import cesn
from celune.cesn import CESNSinger
from celune.typing.common import JSON

# noinspection PyProtectedMember
from celune.backends.tts.soulx.singer import (
    SoulXSinger,
    _ScoreEvent,
    decode_score,
    _ScoreSection,
    _SoulXRuntime,
    _score_beat_frame_index,
    _streaming_inference_chunks,
)

_NOCTURNE_SCORE = (
    Path(__file__).parent
    / "fixtures"
    / "soulxsinger"
    / "while_the_lights_were_still_on.cesn"
)


def test_nocturne_score_adds_context_only_at_continuous_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the submitted long-form score intact across all streamed splits."""
    singer = CESNSinger("Celune", Path("poc2.cevoice"), (54, 77))
    monkeypatch.setattr(cesn, "resolve_active_singer", lambda: singer)
    backend = object.__new__(SoulXSinger)
    backend.name = "soulxsinger"

    payload = backend.cesn_to_model(_NOCTURNE_SCORE.read_text(encoding="utf-8"))
    sections = decode_score(payload)

    assert len(sections) == 1
    section = sections[0]
    assert len(section.events) == 170
    assert sum(
        event.duration_numerator / event.duration_denominator * 60 / section.bpm
        for event in section.events
    ) == pytest.approx(116.5714285714)

    chunks = _streaming_inference_chunks(section)

    assert len(chunks) == 34
    assert chunks[-1].section_final
    assert all(not chunk.section_final for chunk in chunks[:-1])
    assert any(chunk.context_event is not None for chunk in chunks)
    total_frames = sum(
        _score_beat_frame_index(chunk.target_end_beats, section.bpm, 24000, 480)
        - _score_beat_frame_index(chunk.target_start_beats, section.bpm, 24000, 480)
        for chunk in chunks
    )
    assert total_frames == 5828
    for previous, current in pairwise(chunks):
        previous_event = previous.section.events[-1]
        current_event = current.section.events[
            1 if current.context_event is not None else 0
        ]
        if not previous_event.rest and not current_event.rest:
            assert current.context_event is not None
        else:
            assert current.context_event is None


@pytest.mark.parametrize("high_precision", (False, True))
@pytest.mark.parametrize("meanflow", (False, True))
def test_streamed_inference_crossfades_shared_note_context(
    high_precision: bool,
    meanflow: bool,
) -> None:
    """Trim the duplicated note and blend its tail without changing score time."""
    backend = object.__new__(SoulXSinger)
    backend.name = "soulxsinger"
    backend.high_precision = high_precision
    backend.streaming = True
    backend.meanflow = meanflow
    singer = CESNSinger("Test Singer", Path("singer.cevoice"))
    inference_call_count = 0

    def infer(data: JSON, **_kwargs: object) -> np.ndarray:
        nonlocal inference_call_count
        target = data["target"]
        assert isinstance(target, dict)
        duration = target["duration"]
        assert isinstance(duration, str)
        sample_count = round(sum(float(item) for item in duration.split()) * 1000)
        passes_per_chunk = 2 if high_precision else 1
        value = 0.1 if inference_call_count // passes_per_chunk == 0 else 0.9
        inference_call_count += 1
        return np.full(sample_count - 1, value, dtype=np.float32)

    inference_model = SimpleNamespace(infer=mock.Mock(side_effect=infer))
    processor = SimpleNamespace(
        phone2idx={"en_AA0": 0},
        process=mock.Mock(side_effect=lambda metadata: metadata),
        hop_size=10,
    )
    runtime = SimpleNamespace(
        model=inference_model,
        processor=processor,
        f0_extractor=object() if high_precision else None,
        sample_rate=1000,
        inference_steps=8 if meanflow else 4,
        cfg=0.0 if meanflow else 1.5,
    )
    singer_loader = SimpleNamespace(
        bundle=SimpleNamespace(
            path=Path("singer.cevoice"),
            singing_pitch_range=(0, 127),
        )
    )
    notation = "[lang:en][c4:1,d4:1][ɑ.ɑ]Nocturne"

    with (
        mock.patch(
            "celune.backends.tts.soulx.singer.resolve_active_singer",
            return_value=singer,
        ),
        mock.patch(
            "celune.backends.tts.soulx.singer.bundle_character_name",
            return_value="Test Singer",
        ),
        mock.patch.object(backend, "_apply_seed"),
        mock.patch.object(SoulXSinger, "_singer_loader", return_value=singer_loader),
        mock.patch.object(
            SoulXSinger,
            "_validate_singing_voice",
            return_value=("[lang:en][c4:4][ɑ]Ah", Path("sing.wav")),
        ),
        mock.patch.object(SoulXSinger, "_prompt_data", return_value={}),
        mock.patch.object(
            SoulXSinger,
            "_extract_performance_f0",
            side_effect=lambda _runtime, audio: np.full(
                np.asarray(audio).size // 10,
                200.0,
                dtype=np.float32,
            ),
        ),
        mock.patch(
            "celune.backends.tts.soulx.singer.to_numpy_audio",
            side_effect=lambda audio: audio,
        ),
    ):
        chunks = list(
            backend.generate_stream(cast(_SoulXRuntime, runtime), text=notation)
        )

    assert [chunk[0].size for chunk in chunks] == [1920, 2080]
    assert all(
        call.kwargs["n_steps"] == (8 if meanflow else 4)
        and call.kwargs["cfg"] == (0.0 if meanflow else 1.5)
        for call in inference_model.infer.call_args_list
    )
    assert all(chunk[1] == 1000 for chunk in chunks)
    assert chunks[0][0] == pytest.approx(np.full(1920, 0.1))
    assert chunks[1][0][0] == pytest.approx(0.1)
    assert chunks[1][0][40] == pytest.approx(0.1 + 0.8 * 40 / 79)
    assert chunks[1][0][79] == pytest.approx(0.9)
    final_metadata = processor.process.call_args_list[-1].args[0]
    assert final_metadata["note_type"] == "1 2 3"
    if high_precision:
        assert processor.process.call_count == 4
        final_metadata = processor.process.call_args_list[-1].args[0]
        final_f0 = [float(value) for value in final_metadata["f0"].split()]
        assert len(final_f0) == 600
        assert final_f0[:200] == [0.0] * 200
        assert all(value > 0.0 for value in final_f0[200:])
    else:
        assert processor.process.call_count == 2
    complete_audio = np.concatenate([chunk[0] for chunk in chunks])
    assert complete_audio.size == 4000
    assert np.max(np.abs(np.diff(complete_audio))) < 0.02
    assert chunks[0][2] is not None and not chunks[0][2]["section_final"]
    assert chunks[1][2] is not None and chunks[1][2]["section_final"]


def test_streaming_chunks_preserve_rests_without_voiced_context() -> None:
    """Do not overlap audio across an intentional rest at a chunk boundary."""
    section = _ScoreSection(
        bpm=120,
        key="c",
        scale="major",
        language="en",
        singer_path="singer.cevoice",
        events=(
            _ScoreEvent("c4", 4, 1, False, ipa="ɑ"),
            _ScoreEvent(None, 4, 1, True),
            _ScoreEvent("d4", 4, 1, False, ipa="ɑ"),
        ),
    )

    chunks = _streaming_inference_chunks(section)

    assert len(chunks) == 2
    assert chunks[1].context_event is None
    assert chunks[1].section.events[0].rest
