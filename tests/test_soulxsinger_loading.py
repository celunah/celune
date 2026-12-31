# SPDX-License-Identifier: Apache-2.0
"""Tests for SoulX-Singer model loading progress and preparation."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, cast
from unittest import mock

import pytest

from celune.backends.tts.base import CeluneBackend
from celune.backends.tts.soulx import singer as soulxsinger
from celune.cesn import CESNSinger
from celune.exceptions import BackendError, InvalidCharacterError


def test_soulxsinger_preload_prepares_only_the_pinned_source() -> None:
    """Prepare the pinned source without downloading G2P resources."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.log = mock.Mock()
    backend._progress_callback = mock.Mock()
    backend.effective_inference_mode = "native"
    backend.high_precision = False

    with (
        mock.patch.object(soulxsinger, "require_model_consent"),
        mock.patch.object(
            backend,
            "model_is_available_locally",
            return_value=(True, "cached"),
        ),
        mock.patch.object(soulxsinger, "load_upstream_source") as load_source,
        mock.patch.object(backend, "_ensure_f0_checkpoint") as load_f0,
    ):
        backend.preload_models()

    load_source.assert_called_once_with()
    load_f0.assert_not_called()
    backend.log.assert_not_called()


def test_soulxsinger_preload_downloads_f0_checkpoint_only_in_melody_mode() -> None:
    """Fetch the separate RMVPE checkpoint only when high precision is enabled."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.log = mock.Mock()
    backend._progress_callback = mock.Mock()
    backend.effective_inference_mode = "native"
    backend.high_precision = True

    with (
        mock.patch.object(soulxsinger, "require_model_consent"),
        mock.patch.object(
            backend,
            "model_is_available_locally",
            return_value=(True, "cached"),
        ),
        mock.patch.object(soulxsinger, "load_upstream_source"),
        mock.patch.object(backend, "_ensure_f0_checkpoint") as load_f0,
    ):
        backend.preload_models()

    load_f0.assert_called_once_with()


def test_soulxsinger_validation_dispatches_to_its_backend_override() -> None:
    """Reject a missing singing reference while speaking references remain valid."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    loader = SimpleNamespace(
        bundle=SimpleNamespace(
            path=Path("speech-only.cevoice"),
            metadata={"version": soulxsinger.V5_VERSION, "name": "Speech only"},
            singing_voice=soulxsinger.SINGING_VOICE_NAME,
            voice_order=("balanced", soulxsinger.SINGING_VOICE_NAME),
            voices={
                "balanced": {
                    "reference_text": "Hello there.",
                    "assets": {"wav": "balanced.wav"},
                },
                soulxsinger.SINGING_VOICE_NAME: {"cesn": "", "assets": {}},
            },
        ),
        materialize=mock.Mock(return_value=Path("reference.wav")),
    )

    with mock.patch.object(
        soulxsinger.SoulXSinger,
        "_get_default_loader",
        return_value=loader,
    ):
        CeluneBackend._validate_refs(backend)
        with pytest.raises(InvalidCharacterError):
            backend.validate_refs()

    loader.materialize.assert_has_calls(
        [
            mock.call("balanced", "wav"),
            mock.call(soulxsinger.SINGING_VOICE_NAME, "wav"),
        ]
    )


def test_soulxsinger_errors_use_english_diagnostics() -> None:
    """Keep backend exception text independent of the active locale."""
    backend = object.__new__(soulxsinger.SoulXSinger)

    with pytest.raises(BackendError) as error:
        backend.load_model("unsupported")

    assert error.value.error_code == "soulx_unsupported_model"
    assert str(error.value) == "SoulX-Singer does not support model 'unsupported'"


def test_soulxsinger_reference_wav_loader_uses_soundfile_and_resamples() -> None:
    """Decode WAV prompts with soundfile and preserve upstream audio shape."""
    audio = soulxsinger.np.array(
        [[0.25, 0.75], [-0.25, -0.75]],
        dtype=soulxsinger.np.float32,
    )
    soundfile = SimpleNamespace(read=mock.Mock(return_value=(audio, 16000)))
    resample = mock.Mock(side_effect=lambda _waveform, *_rates: _waveform)
    torchaudio = SimpleNamespace(functional=SimpleNamespace(resample=resample))

    with mock.patch.dict(
        soulxsinger.sys.modules,
        {"soundfile": soundfile, "torchaudio": torchaudio},
    ):
        waveform = soulxsinger._load_soulx_reference_wav("reference.wav", 24000)

    soundfile.read.assert_called_once_with(
        "reference.wav",
        dtype="float32",
        always_2d=True,
    )
    resample.assert_called_once()
    resampled_waveform, source_rate, target_rate = resample.call_args.args
    assert soulxsinger.torch.equal(
        resampled_waveform,
        soulxsinger.torch.tensor([[0.25, -0.25], [0.75, -0.75]]),
    )
    assert (source_rate, target_rate) == (16000, 24000)
    assert soulxsinger.torch.equal(
        waveform,
        soulxsinger.torch.tensor([[0.5, -0.5]]),
    )


@pytest.mark.parametrize("high_precision", (False, True))
@pytest.mark.parametrize("meanflow", (False, True))
def test_soulxsinger_load_model_reports_progress_without_stage_logs(
    tmp_path: Path,
    high_precision: bool,
    meanflow: bool,
) -> None:
    """Report numeric loading progress without logging internal setup steps."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.log = mock.Mock()
    backend._progress_callback = mock.Mock()
    backend.effective_inference_mode = "native"
    backend.quantization_requested = False
    backend.high_precision = high_precision
    backend.meanflow = meanflow
    backend.meanflow_steps = 6
    model = mock.Mock()
    estimator = mock.Mock()
    model.get_submodule.return_value = estimator
    estimator.get_submodule.return_value = SimpleNamespace(dim=4)
    state_dict = (
        {soulxsinger._MEANFLOW_INTERVAL_KEY: soulxsinger.torch.zeros((4, 4))}
        if meanflow
        else {}
    )
    processor = mock.Mock()
    model_module = SimpleNamespace(SoulXSinger=mock.Mock(return_value=model))
    processor_module = SimpleNamespace(
        DataProcessor=mock.Mock(return_value=processor),
        load_wav=mock.Mock(),
    )
    f0_extractor = mock.Mock()
    f0_module = SimpleNamespace(
        F0Extractor=mock.Mock(return_value=f0_extractor),
    )
    modules = {
        "soulxsinger.models.soulxsinger": model_module,
        "soulxsinger.utils.data_processor": processor_module,
        "preprocess.tools.f0_extraction": f0_module,
    }
    omega_conf = SimpleNamespace(
        load=mock.Mock(
            return_value={
                "audio": {"hop_size": 256, "sample_rate": 24000},
                "infer": {"n_steps": 4, "cfg": 1.5},
            }
        )
    )
    omega_module = mock.Mock(OmegaConf=omega_conf)
    modules["omegaconf"] = omega_module

    with (
        mock.patch.object(soulxsinger, "require_model_consent"),
        mock.patch.object(soulxsinger.torch.cuda, "is_available", return_value=True),
        mock.patch.object(soulxsinger, "load_upstream_source", return_value=tmp_path),
        mock.patch.object(
            soulxsinger.importlib,
            "import_module",
            side_effect=modules.__getitem__,
        ) as import_module,
        mock.patch.object(
            backend,
            "model_is_available_locally",
            return_value=(True, str(tmp_path)),
        ),
        mock.patch.object(
            backend,
            "_ensure_f0_checkpoint",
            return_value=tmp_path / "rmvpe.pt",
        ) as ensure_f0,
        mock.patch.object(
            soulxsinger.torch,
            "load",
            return_value={"state_dict": state_dict},
        ) as load_checkpoint,
        mock.patch.object(soulxsinger.sys, "path", [*soulxsinger.sys.path]),
        mock.patch.dict(soulxsinger.sys.modules, {"omegaconf": omega_module}),
    ):
        backend.prepare_model_loading()
        runtime = cast(
            soulxsinger._SoulXRuntime,
            backend.load_model(soulxsinger.SOULX_SINGER_MODEL_ID),
        )

    expected_imports = [
        mock.call("soulxsinger.models.soulxsinger"),
        mock.call("soulxsinger.utils.data_processor"),
    ]
    if high_precision:
        expected_imports.append(mock.call("preprocess.tools.f0_extraction"))
    expected_imports.append(mock.call("omegaconf"))
    assert import_module.call_args_list == expected_imports
    assert load_checkpoint.call_args.kwargs["weights_only"] is True
    assert load_checkpoint.call_args.args[0] == tmp_path / (
        "model-mf.pt" if meanflow else "model.pt"
    )
    model.load_state_dict.assert_called_once_with(state_dict, strict=True)
    if meanflow:
        assert runtime.inference_steps == 6
        assert runtime.cfg == 0.0
        assert model.meanflow is True
        model.float.assert_called_once_with()
        model.half.assert_not_called()
        assert isinstance(
            estimator.add_module.call_args.args[1], soulxsinger.torch.nn.Linear
        )
    else:
        assert runtime.inference_steps == 4
        assert runtime.cfg == 1.5
        model.half.assert_called_once_with()
        model.float.assert_not_called()
    assert backend._progress_callback.call_args_list == [
        mock.call(step, 8) for step in range(9)
    ]
    assert processor_module.load_wav is soulxsinger._load_soulx_reference_wav
    if high_precision:
        ensure_f0.assert_called_once_with()
        f0_module.F0Extractor.assert_called_once_with(
            str(tmp_path / "rmvpe.pt"),
            device="cuda",
            is_half=True,
            target_sr=24000,
            hop_size=256,
            verbose=False,
        )
        assert runtime.f0_extractor is f0_extractor
    else:
        ensure_f0.assert_not_called()
        assert runtime.f0_extractor is None
    backend.log.assert_not_called()


@pytest.mark.parametrize(
    ("meanflow", "shape"),
    ((True, None), (False, (4, 4)), (True, (3, 4))),
)
def test_meanflow_checkpoint_rejects_mismatched_variant(
    meanflow: bool, shape: Optional[tuple[int, int]]
) -> None:
    """Reject missing, unexpected, or incompatible interval weights."""
    model = mock.Mock()
    model.get_submodule.return_value.get_submodule.return_value = SimpleNamespace(dim=4)
    state_dict = (
        {soulxsinger._MEANFLOW_INTERVAL_KEY: soulxsinger.torch.zeros(shape)}
        if shape is not None
        else {}
    )

    with pytest.raises(BackendError, match="checkpoint|interval projection"):
        soulxsinger._configure_meanflow_checkpoint(model, state_dict, meanflow)
    model.load_state_dict.assert_not_called()


def test_meanflow_preload_selects_only_the_distilled_weights(tmp_path: Path) -> None:
    """Download only the respective model files and matching pinned source."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.effective_inference_mode = "native"
    backend.high_precision = False
    backend.meanflow = True
    backend._progress_callback = mock.Mock()
    metadata = SimpleNamespace(revision=soulxsinger.SOULX_SINGER_MEANFLOW_REVISION)

    with (
        mock.patch.object(
            soulxsinger,
            "require_model_consent",
            return_value=metadata,
        ) as consent,
        mock.patch.object(
            backend, "model_is_available_locally", return_value=(False, None)
        ),
        mock.patch.object(soulxsinger, "snapshot_download") as download,
        mock.patch.object(soulxsinger, "huggingface_progress"),
        mock.patch.object(
            soulxsinger, "huggingface_hub_cache_dir", return_value=tmp_path
        ),
        mock.patch.object(soulxsinger, "load_upstream_source") as load_source,
    ):
        backend.preload_models()

    consent.assert_called_once_with(
        soulxsinger.SOULX_SINGER_MODEL_ID,
        soulxsinger.SOULX_SINGER_MEANFLOW_REVISION,
    )
    assert download.call_args.kwargs["allow_patterns"] == ["config.yaml", "model-mf.pt"]
    assert (
        download.call_args.kwargs["revision"]
        == soulxsinger.SOULX_SINGER_MEANFLOW_REVISION
    )
    load_source.assert_called_once_with(meanflow=True)


@pytest.mark.parametrize("steps", (1, 3, 4, 6, 8, 13, 32))
def test_meanflow_option_preserves_explicit_step_count(steps: int) -> None:
    """The optional checkpoint accepts any positive integer step count."""
    with (
        mock.patch.object(CeluneBackend, "__init__"),
        mock.patch.object(soulxsinger.SoulXSinger, "_validate_refs"),
    ):
        backend = soulxsinger.SoulXSinger(
            mock.Mock(), meanflow=True, meanflow_steps=steps
        )
    assert backend.meanflow
    assert backend.meanflow_steps == steps


@pytest.mark.parametrize("steps", (-1, 0, False, True))
def test_meanflow_rejects_unsupported_step_counts(steps: int) -> None:
    """Reject invalid or boolean step values rather than silently clamping."""
    with pytest.raises((TypeError, ValueError), match="meanflow_steps"):
        soulxsinger.SoulXSinger(mock.Mock(), meanflow=True, meanflow_steps=steps)


def test_meanflow_loads_tiny_interval_projection_strictly() -> None:
    """Exercise the actual torch Module with the extra MeanFlow checkpoint tensor."""
    torch = soulxsinger.torch
    estimator = torch.nn.Module()

    class Embedding(torch.nn.Identity):
        """Minimal upstream diffusion-step embedding interface."""

        dim = 4

    embedding = Embedding()
    estimator.add_module("diff_step_embedding", embedding)
    flow = torch.nn.Module()
    flow.add_module("diff_estimator", estimator)
    decoder = torch.nn.Module()
    decoder.add_module("model", flow)
    model = torch.nn.Module()
    model.add_module("cfm_decoder", decoder)
    interval = torch.ones((4, 4))
    state_dict = {soulxsinger._MEANFLOW_INTERVAL_KEY: interval}

    soulxsinger._configure_meanflow_checkpoint(model, state_dict, True)
    model.load_state_dict(state_dict, strict=True)
    assert getattr(model, "meanflow", False) is True
    assert torch.equal(model.state_dict()[soulxsinger._MEANFLOW_INTERVAL_KEY], interval)
    projection = estimator.get_submodule("interval")
    assert isinstance(projection, torch.nn.Linear)
    assert projection.bias is None


@pytest.mark.parametrize("meanflow", (False, True))
def test_soulxsinger_cache_lookup_selects_the_requested_weights(meanflow: bool) -> None:
    """A cached original model does not satisfy the MeanFlow file requirement."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.high_precision = False
    backend.meanflow = meanflow
    with mock.patch.object(
        soulxsinger, "cached_hf_snapshot_path", return_value=(False, None)
    ) as cached:
        assert backend.model_is_available_locally(
            soulxsinger.SOULX_SINGER_MODEL_ID
        ) == (
            False,
            None,
        )
    cached.assert_called_once_with(
        soulxsinger.SOULX_SINGER_MODEL_ID,
        ["config.yaml", "model-mf.pt" if meanflow else "model.pt"],
        soulxsinger.SOULX_SINGER_MEANFLOW_REVISION
        if meanflow
        else soulxsinger.SOULX_SINGER_REVISION,
    )


def test_meanflow_cache_lookup_finds_the_reviewed_variant_revision(
    tmp_path: Path,
) -> None:
    """Find the distilled checkpoint under its additional registry pin."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.high_precision = False
    backend.meanflow = True
    snapshot = (
        tmp_path
        / "models--Soul-AILab--SoulX-Singer"
        / "snapshots"
        / soulxsinger.SOULX_SINGER_MEANFLOW_REVISION
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.yaml").write_text("{}\n", encoding="utf-8")
    (snapshot / "model-mf.pt").write_bytes(b"checkpoint")

    with mock.patch(
        "celune.backends.tts.base.huggingface_hub_cache_dir",
        return_value=tmp_path,
    ):
        available, cached_path = backend.model_is_available_locally(
            soulxsinger.SOULX_SINGER_MODEL_ID
        )

    assert available
    assert cached_path == str(snapshot)


def test_meanflow_cache_lookup_rejects_an_unreviewed_registry_revision(
    tmp_path: Path,
) -> None:
    """Keep the built-in cache lookup restricted to reviewed revisions."""
    with (
        mock.patch(
            "celune.backends.tts.base.huggingface_hub_cache_dir",
            return_value=tmp_path,
        ),
        pytest.raises(ValueError, match="reviewed registry revision"),
    ):
        soulxsinger.cached_hf_snapshot_path(
            soulxsinger.SOULX_SINGER_MODEL_ID,
            ["config.yaml", "model-mf.pt"],
            "0" * 40,
        )


def test_soulxsinger_audio_cpp_preload_skips_native_source() -> None:
    """Prepare the audio.cpp server without downloading native checkpoints."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.effective_inference_mode = "audio_cpp"
    backend.high_precision = False
    backend.streaming = False
    backend.meanflow = False
    backend.log = mock.Mock()
    backend._progress_callback = mock.Mock()

    with (
        mock.patch.object(soulxsinger, "require_model_consent"),
        mock.patch.object(soulxsinger.torch.cuda, "is_available", return_value=True),
        mock.patch.object(soulxsinger, "ensure_audio_cpp_server") as ensure_server,
        mock.patch.object(soulxsinger, "load_upstream_source") as load_source,
    ):
        backend.preload_models()

    ensure_server.assert_called_once()
    load_source.assert_not_called()


def test_soulxsinger_audio_cpp_loads_pinned_offline_package() -> None:
    """Load the Q8_0 SVS artifact through the shared audio.cpp runtime."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.effective_inference_mode = "audio_cpp"
    backend.quantization_requested = True
    backend.high_precision = False
    backend.streaming = False
    backend.meanflow = False
    backend.log = mock.Mock()
    backend._progress_callback = mock.Mock()
    runtime = soulxsinger.AudioCppRuntime(
        process=None,
        base_url="http://127.0.0.1:8080",
        log_path=Path("audio-cpp.log"),
        model_path=Path("soulx.gguf"),
        precision="Q8_0",
    )

    with (
        mock.patch.object(soulxsinger, "require_model_consent"),
        mock.patch.object(soulxsinger.torch.cuda, "is_available", return_value=True),
        mock.patch.object(soulxsinger.torch.cuda, "current_device", return_value=0),
        mock.patch.object(
            soulxsinger,
            "load_audio_cpp_tts_model",
            return_value=runtime,
        ) as load_model,
    ):
        loaded = backend.load_model(soulxsinger.SOULX_SINGER_MODEL_ID)

    assert loaded is runtime
    assert backend.quantization_attempted
    assert backend.quantization_active
    artifact = load_model.call_args.args[0]
    assert artifact.quantization == "Q8_0"
    assert load_model.call_args.kwargs["task"] == "gen"
    assert load_model.call_args.kwargs["mode"] == "offline"


def test_soulxsinger_audio_cpp_emits_complete_score_sections(
    tmp_path: Path,
) -> None:
    """Send aligned reference and target metadata through the offline task path."""
    backend = object.__new__(soulxsinger.SoulXSinger)
    backend.high_precision = False
    backend.streaming = False
    backend.meanflow = False
    backend.current_seed = 41
    backend.random_seed = False
    notation = "[lang:en][slur:2][c4:4,d4:4][ˈtʃɛl.oʊ]hello."
    singer = CESNSinger("Test Singer", Path("singer.cevoice"))
    with mock.patch.object(
        soulxsinger,
        "resolve_active_singer",
        return_value=singer,
    ):
        score_text = backend.cesn_to_model(notation)
    reference_wav = tmp_path / "reference.wav"
    loader = SimpleNamespace(
        bundle=SimpleNamespace(
            path=tmp_path / "singer.cevoice",
            singing_pitch_range=(0, 127),
        )
    )
    runtime = soulxsinger.AudioCppRuntime(
        process=None,
        base_url="http://127.0.0.1:8080",
        log_path=tmp_path / "audio-cpp.log",
        model_path=tmp_path / "soulx.gguf",
        precision="Q8_0",
    )

    def run_offline_task(
        _runtime: soulxsinger.AudioCppRuntime,
        request_body: dict[str, object],
        *,
        maximum_audio_seconds: float,
    ) -> tuple[soulxsinger.np.ndarray, int]:
        """Inspect temporary task files while the request is in flight."""
        options = cast(dict[str, object], request_body["options"])
        reference_metadata = json.loads(
            Path(cast(str, options["reference_metadata_file"])).read_text(
                encoding="utf-8"
            )
        )
        target_metadata = json.loads(
            Path(cast(str, options["target_metadata_file"])).read_text(encoding="utf-8")
        )
        assert request_body["voice_ref"] == reference_wav.resolve().as_posix()
        assert options["control"] == "score"
        assert options["seed"] == 41
        assert reference_metadata[0]["phoneme"]
        assert target_metadata[0]["phoneme"]
        assert reference_metadata[0]["time"][1] > 0
        assert target_metadata[0]["time"][1] > 0
        assert maximum_audio_seconds >= 10.0
        return soulxsinger.np.full(4_800, 0.25, dtype=soulxsinger.np.float32), 24_000

    with (
        mock.patch.object(
            soulxsinger.SoulXSinger,
            "_singer_loader",
            return_value=loader,
        ),
        mock.patch.object(
            soulxsinger.SoulXSinger,
            "_validate_singing_voice",
            return_value=(notation, reference_wav),
        ),
        mock.patch.object(
            soulxsinger,
            "bundle_character_name",
            return_value="Test Singer",
        ),
        mock.patch.object(backend, "_apply_seed"),
        mock.patch.object(
            soulxsinger.AudioCppRuntime,
            "run_offline_task",
            autospec=True,
            side_effect=run_offline_task,
        ),
    ):
        chunks = list(backend.generate_stream(runtime, text=score_text))

    assert len(chunks) == 1
    audio, sample_rate, metadata = chunks[0]
    assert sample_rate == 24_000
    assert audio.dtype == soulxsinger.np.float32
    assert audio.shape == (4_800,)
    assert metadata is not None
    assert metadata["is_final"] is True
