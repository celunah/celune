# SPDX-License-Identifier: Apache-2.0
"""Reviewed metadata for automatic speech recognition models."""

from ..typing.registry import ModelMetadata

DEFAULT_PERSONA_SPEECH_MODEL_ID = "openai/whisper-large-v3-turbo"
DEFAULT_PERSONA_SPEECH_MODEL_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
WHISPER_TINY_MODEL_ID = "openai/whisper-tiny"
WHISPER_TINY_MODEL_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
WHISPER_BASE_MODEL_ID = "openai/whisper-base"
WHISPER_BASE_MODEL_REVISION = "e37978b90ca9030d5170a5c07aadb050351a65bb"
WHISPER_CPP_MODEL_ID = "ggerganov/whisper.cpp"
WHISPER_CPP_MODEL_REVISION = "5359861c739e955e79d9a303bcbc70fb988958b1"
WHISPER_CPP_MODEL_FILENAME = "ggml-large-v3-turbo-q5_0.bin"
WHISPER_CPP_MODEL_SIZE = 574_041_195
WHISPER_CPP_MODEL_SHA256 = (
    "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"
)
KWS_WAKE_MODEL_ID = "k2-fsa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
KWS_WAKE_MODEL_REVISION = (
    "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a"
)
KWS_WAKE_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
)

_APACHE_2_LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"
_MIT_LICENSE_URL = "https://opensource.org/license/mit"
_HUGGING_FACE_ROOT = "https://huggingface.co/"

ASR_MODELS: tuple[ModelMetadata, ...] = (
    ModelMetadata(
        model_id=DEFAULT_PERSONA_SPEECH_MODEL_ID,
        display_name="Whisper large-v3 Turbo",
        category="asr",
        revision=DEFAULT_PERSONA_SPEECH_MODEL_REVISION,
        license_id="mit",
        license_url=_MIT_LICENSE_URL,
        non_commercial=False,
        research_only=False,
        repository_url=f"{_HUGGING_FACE_ROOT}{DEFAULT_PERSONA_SPEECH_MODEL_ID}",
        roles=("persona_speech_input",),
    ),
    ModelMetadata(
        model_id=WHISPER_CPP_MODEL_ID,
        display_name="Whisper.cpp large-v3 Turbo Q5_0",
        category="asr",
        revision=WHISPER_CPP_MODEL_REVISION,
        license_id="mit",
        license_url=_MIT_LICENSE_URL,
        non_commercial=False,
        research_only=False,
        repository_url=f"{_HUGGING_FACE_ROOT}{WHISPER_CPP_MODEL_ID}",
        roles=("persona_speech_input",),
    ),
    ModelMetadata(
        model_id=WHISPER_TINY_MODEL_ID,
        display_name="Whisper Tiny",
        category="asr",
        revision=WHISPER_TINY_MODEL_REVISION,
        license_id="apache-2.0",
        license_url=_APACHE_2_LICENSE_URL,
        non_commercial=False,
        research_only=False,
        repository_url=f"{_HUGGING_FACE_ROOT}{WHISPER_TINY_MODEL_ID}",
        roles=("tts_transcription",),
    ),
    ModelMetadata(
        model_id=WHISPER_BASE_MODEL_ID,
        display_name="Whisper Base",
        category="asr",
        revision=WHISPER_BASE_MODEL_REVISION,
        license_id="apache-2.0",
        license_url=_APACHE_2_LICENSE_URL,
        non_commercial=False,
        research_only=False,
        repository_url=f"{_HUGGING_FACE_ROOT}{WHISPER_BASE_MODEL_ID}",
        roles=("tts_transcription",),
    ),
    # The GigaSpeech-derived model's artifact and training-data terms still need review.
    ModelMetadata(
        model_id=KWS_WAKE_MODEL_ID,
        display_name="Sherpa-ONNX English wake-word model",
        category="asr",
        revision=KWS_WAKE_MODEL_REVISION,
        license_id=None,
        license_url=None,
        non_commercial=None,
        research_only=None,
        repository_url=KWS_WAKE_MODEL_URL,
        roles=("wake_word",),
        terms_review_required=True,
        user_acknowledgement_required=True,
    ),
)
