# SPDX-License-Identifier: Apache-2.0
"""Worker entrypoint for running one backend in its private environment."""

import os
import sys
import json
import math
import time
import errno
import queue
import argparse
import threading
import traceback
import contextlib
from collections import OrderedDict, abc
from typing import IO, Never, Optional, cast

from ..constants import APP_NAME
from ..typing.aliases import LogLevel
from ..paths import configure_numba_cache
from ..cevoice import select_voice_bundle
from ..typing.common import JSONSerializable
from ..dataclasses.pipeline import VoiceConversionRequest
from ..vram import is_cuda_out_of_memory, release_cuda_after_oom
from ..backends.environment import BackendManifest, backend_manifest
from .protocol import (
    CEDTS_VERSION,
    SUPPORTED_CEDTS_VERSIONS,
    WORKER_CAPABILITIES,
    DEFAULT_CEDTS_LIMITS,
    HEARTBEAT_CHECK_INTERVAL_SECONDS,
    HEARTBEAT_TIMEOUT_SECONDS,
    SUPPORTED_OPERATIONS,
    CALL_ARGUMENT_SCHEMAS,
    WORKER_TRACEBACK_MARKER,
    CEDTSLimits,
    build_packet,
    send_message,
    send_payloads,
    decode_message,
    encode_message,
    receive_message,
    receive_payloads,
    limits_from_capabilities,
)
from ..exceptions import (
    CESNError,
    CEDTSError,
    CEDTSEOFError,
    CEDTSStreamError,
    CEDTSPayloadError,
    CEDTSProtocolError,
    CESNValidationError,
    CEDTSBadInvocationError,
    CESNUnsupportedFeatureError,
)
from ..typing.worker import (
    WorkerValue,
    WorkerMessage,
    WorkerRequest,
    WorkerResponse,
    WorkerPayloadDescriptor,
)
from ..typing.backends import (
    BackendModel,
    BackendRuntime,
    BackendArguments,
    BackendDescription,
)

_WORKER_STDERR = sys.stderr
_MESSAGE_ID_REPLAY_WINDOW = 4096
_CANCELLABLE_OPERATIONS = frozenset({"generate_stream"})
_REQUEST_FIELDS = frozenset({"operation", "arguments"})
_MAX_BACKEND_ARGUMENT_FIELDS = 128
_MAX_ARGUMENT_NAME_LENGTH = 128
_SHUTDOWN_FINISH_TIMEOUT_SECONDS = 5.0
_SHUTDOWN_CANCEL_TIMEOUT_SECONDS = 5.0
_INITIAL_HANDSHAKE_TIMEOUT_SECONDS = 10.0


class _HandshakeInputStream:
    """Track worker handshake bytes without sharing Python's stdin buffer lock."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = os.fdopen(os.dup(stream.fileno()), "rb", buffering=0)
        self.received_data = threading.Event()

    def read(self, size: int = -1) -> bytes:
        """Read raw handshake bytes and remember whether any client data arrived."""
        data = self._stream.read(size)
        if data:
            self.received_data.set()
        return data

    def close(self) -> None:
        """Close the duplicated control input after a completed handshake read."""
        self._stream.close()


def _worker_protocol_error(key: str, **kwargs: str) -> CEDTSError:
    """Create a typed worker CEDTS error with internal diagnostics."""
    details = ", ".join(f"{name}={value!r}" for name, value in kwargs.items())
    message = f"CEDTS worker error: {key}"
    if details:
        message = f"{message} ({details})"
    if key == "worker_payload_descriptors_are_invalid":
        return CEDTSPayloadError(message)
    return CEDTSProtocolError(message)


def _remember_message_id(
    received_message_ids: OrderedDict[str, None], message_id: str
) -> bool:
    """Remember one packet ID and return whether it is outside the replay window."""
    if message_id in received_message_ids:
        return False
    received_message_ids[message_id] = None
    received_message_ids.move_to_end(message_id)
    if len(received_message_ids) > _MESSAGE_ID_REPLAY_WINDOW:
        received_message_ids.popitem(last=False)
    return True


def _mini_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved Mini backend constructor on demand."""
    from ..backends.tts.mini import Mini

    return cast(abc.Callable[..., BackendRuntime], Mini)


def _qwen3_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved Qwen3 backend constructor on demand."""
    from ..backends.tts.qwen3 import Qwen3

    return cast(abc.Callable[..., BackendRuntime], Qwen3)


def _fireredtts3_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved FireRedTTS3 backend constructor on demand."""
    from ..backends.tts.firered import FireRedTTS3

    return cast(abc.Callable[..., BackendRuntime], FireRedTTS3)


def _dotstts_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved DotsTTS backend constructor on demand."""
    from ..backends.tts.dots.tts import DotsTtsMF

    return cast(abc.Callable[..., BackendRuntime], DotsTtsMF)


def _voxcpm2_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved VoxCPM2 backend constructor on demand."""
    from ..backends.tts.voxcpm2 import VoxCPM2

    return cast(abc.Callable[..., BackendRuntime], VoxCPM2)


def _ming3_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved Ming3 backend constructor on demand."""
    from ..backends.tts.ming3 import Ming3

    return cast(abc.Callable[..., BackendRuntime], Ming3)


def _zonos3_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved ZONOS3-Mini backend constructor on demand."""
    from ..backends.tts.zonos3 import Zonos3

    return cast(abc.Callable[..., BackendRuntime], Zonos3)


def _soulxsinger_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved SoulX-Singer backend constructor on demand."""
    from ..backends.tts.soulx.singer import SoulXSinger

    return cast(abc.Callable[..., BackendRuntime], SoulXSinger)


def _seed_vc_constructor() -> abc.Callable[..., BackendRuntime]:
    """Load the approved Seed-VC backend constructor on demand."""
    from ..backends.vc.seedvc import CeluneSeedVCBackend

    return cast(abc.Callable[..., BackendRuntime], CeluneSeedVCBackend)


_BACKEND_REGISTRY: abc.Mapping[
    str, tuple[str, abc.Callable[[], abc.Callable[..., BackendRuntime]]]
] = {
    "mini": ("tts", _mini_constructor),
    "qwen3": ("tts", _qwen3_constructor),
    "fireredtts3": ("tts", _fireredtts3_constructor),
    "dotstts": ("tts", _dotstts_constructor),
    "voxcpm2": ("tts", _voxcpm2_constructor),
    "ming3": ("tts", _ming3_constructor),
    "zonos3": ("tts", _zonos3_constructor),
    "soulxsinger": ("tts", _soulxsinger_constructor),
    "seed-vc": ("vc", _seed_vc_constructor),
}


class RaisingArgumentParser(argparse.ArgumentParser):
    """An implementation of ``argparse.ArgumentParser()`` that raises instead of displaying a usage notice."""

    def error(self, message: str) -> Never:
        raise CEDTSBadInvocationError(message)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse the private worker command line."""
    parser = RaisingArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--backend-kwargs", default="{}")
    parser.add_argument("--binary-input-fd", type=int)
    parser.add_argument("--binary-output-fd", type=int)
    parser.add_argument("--binary-input-handle", type=int)
    parser.add_argument("--binary-output-handle", type=int)
    args = parser.parse_args(argv)
    fd_mode = args.binary_input_fd is not None and args.binary_output_fd is not None
    handle_mode = (
        args.binary_input_handle is not None and args.binary_output_handle is not None
    )
    if fd_mode == handle_mode:
        parser.error("exactly one complete binary channel descriptor pair is required")
    return args


def _open_binary_streams(args: argparse.Namespace) -> tuple[IO[bytes], IO[bytes]]:
    """Open the worker's binary channels from file descriptors or Windows handles."""
    binary_input_fd: Optional[int] = None
    binary_output_fd: Optional[int] = None
    binary_input: Optional[IO[bytes]] = None
    binary_output: Optional[IO[bytes]] = None
    try:
        if args.binary_input_handle is not None:
            import msvcrt  # pylint: disable=E0401

            binary_flags = getattr(os, "O_BINARY", 0)
            open_osfhandle = cast(
                abc.Callable[[int, int], int],
                msvcrt.open_osfhandle,  # type: ignore[missing-attribute]
            )
            binary_input_fd = open_osfhandle(
                args.binary_input_handle,
                os.O_RDONLY | binary_flags,
            )
            binary_output_fd = open_osfhandle(
                args.binary_output_handle,
                os.O_WRONLY | binary_flags,
            )
        else:
            binary_input_fd = args.binary_input_fd
            binary_output_fd = args.binary_output_fd
        if binary_input_fd is None or binary_output_fd is None:
            raise CEDTSStreamError("Error: binary channel descriptors are incomplete")
        binary_input = os.fdopen(binary_input_fd, "rb", buffering=0)
        binary_input_fd = None
        binary_output = os.fdopen(binary_output_fd, "wb", buffering=0)
        binary_output_fd = None
    except Exception as error:
        for stream in (binary_input, binary_output):
            if stream is not None:
                with contextlib.suppress(OSError, ValueError):
                    stream.close()
        for descriptor in (binary_input_fd, binary_output_fd):
            if descriptor is not None:
                with contextlib.suppress(OSError):
                    os.close(descriptor)
        if isinstance(error, OSError) and getattr(error, "errno", None) == errno.EBADF:
            raise CEDTSStreamError(f"not connected to {APP_NAME}") from error
        raise
    assert binary_input is not None
    assert binary_output is not None
    return binary_input, binary_output


def _detach_protocol_stream() -> IO[bytes]:
    """Reserve stdout for CEDTS packets and redirect backend output to stderr."""
    stdout = sys.stdout
    stdout.flush()
    stdout_fd = stdout.fileno()
    protocol_fd = os.dup(stdout_fd)
    try:
        os.dup2(sys.stderr.fileno(), stdout_fd)
        reconfigure = getattr(stdout, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(line_buffering=True, write_through=True)
    except Exception:
        os.close(protocol_fd)
        raise
    return os.fdopen(protocol_fd, "wb", buffering=0)


def _load_backend(
    manifest: BackendManifest,
    log: abc.Callable[[str, str], None],
    fatal: abc.Callable[[], None],
    kwargs: BackendArguments,
) -> BackendRuntime:
    """Construct one backend from the worker's approved static registry."""
    try:
        expected_kind, constructor_loader = _BACKEND_REGISTRY[manifest.backend_id]
    except KeyError as error:
        raise CEDTSProtocolError(
            "unknown backend "
            f"{manifest.backend_id!r} (available: {', '.join(_BACKEND_REGISTRY)})"
        ) from error
    if manifest.kind != expected_kind:
        raise _worker_protocol_error("backend_worker_backend_kind_is_invalid")

    constructor = constructor_loader()
    if expected_kind == "vc":
        return constructor(log=log)
    backend_options = dict(kwargs)
    inference_mode = backend_options.pop(
        "inference_mode",
        os.environ.get("CELUNE_TTS_INFERENCE_MODE", "native"),
    )
    effective_runtime = backend_options.pop(
        "effective_inference_mode",
        os.environ.get("CELUNE_TTS_EFFECTIVE_RUNTIME", ""),
    )
    shared_server_error = backend_options.pop("audio_cpp_shared_server_error", None)
    if not isinstance(inference_mode, str) or not isinstance(effective_runtime, str):
        raise TypeError("backend worker inference runtime metadata is invalid")
    if shared_server_error is not None and not isinstance(shared_server_error, str):
        raise TypeError("backend worker shared audio.cpp diagnostics are invalid")
    backend = constructor(log=log, fatal=fatal, **backend_options)
    configure_inference_mode = getattr(backend, "configure_inference_mode", None)
    if callable(configure_inference_mode):
        configure_inference_mode(inference_mode, log=False)
        if shared_server_error:
            fallback_audio_cpp_to_native = getattr(
                backend, "fallback_audio_cpp_to_native", None
            )
            if not callable(fallback_audio_cpp_to_native):
                raise RuntimeError(
                    "the shared audio.cpp server failed but this backend "
                    "cannot select a fallback runtime"
                )
            fallback_audio_cpp_to_native(RuntimeError(shared_server_error))
        if (
            effective_runtime
            and getattr(backend, "effective_inference_mode", None) != effective_runtime
        ):
            raise RuntimeError(
                "backend worker inference runtime does not match its environment"
            )
    return backend


def _describe(backend: BackendRuntime) -> BackendDescription:
    """Return the backend metadata required by the core proxy."""
    return cast(
        BackendDescription,
        {
            "name": getattr(backend, "name", "unknown"),
            "chunk_rate": getattr(backend, "chunk_rate", 0.0),
            "supported_languages": list(getattr(backend, "supported_languages", ())),
            "voice_models": getattr(backend, "voice_models", None),
            "default_voice": getattr(backend, "default_voice", None),
            "model_name": getattr(backend, "model_name", None),
            "voices": getattr(backend, "voices", []),
            "clone_model_id": getattr(backend, "clone_model_id", None),
            "uses_voice_bundles": getattr(backend, "uses_voice_bundles", False),
            "max_new_tokens": getattr(backend, "max_new_tokens", 512),
            "is_fake": getattr(backend, "is_fake", False),
            "singing": getattr(backend, "singing", False),
        },
    )


def _packet_log_value(value: WorkerValue, depth: int = 0) -> WorkerValue:
    """Return a bounded, JSON-safe packet value for diagnostic logging."""
    if depth >= 4:
        return "..."
    if isinstance(value, dict):
        return {
            key: _packet_log_value(cast(WorkerValue, item), depth + 1)
            for key, item in list(value.items())[:32]
        }
    if isinstance(value, (list, tuple)):
        return [_packet_log_value(item, depth + 1) for item in value[:32]]
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, str) and len(value) > 512:
            return f"{value[:512]}..."
        return value
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None or dtype is not None:
        return f"<{type(value).__name__} shape={shape} dtype={dtype}>"
    return f"<{type(value).__name__}>"


def _log_packet(message: WorkerMessage, direction: str) -> None:
    """Write one bounded CEDTS packet summary to the worker diagnostic stream."""
    kind = message.get("kind", "packet")
    operation = message.get("operation")
    packet_name = str(operation or kind).upper()
    version = message.get("cedts_version")
    packet_id = message.get("message_id", message.get("reply_to", "-"))
    data = message.get("data", {})
    args = data.get("arguments") if isinstance(data, dict) else None
    fields = [
        packet_name,
        f"version={json.dumps(version, separators=(',', ':'))}",
        f"client={'core' if direction == 'in' else 'worker'}",
        f"server={'worker' if direction == 'in' else 'core'}",
        f"id={packet_id}",
    ]
    if args is not None:
        fields.append(
            f"args={json.dumps(_packet_log_value(cast(WorkerValue, args)), separators=(',', ':'))}"
        )
    if kind in {"response", "error"} and isinstance(data, dict):
        response_error = data.get("error")
        if kind == "response" and data.get("ok") is not False:
            response_field = "response=ok"
        elif isinstance(response_error, str):
            failure = response_error.splitlines()[0][:160]
            response_field = f"response={json.dumps(failure, ensure_ascii=False)}"
        else:
            response_field = "response=failed"
    else:
        response_field = None
    rendered_fields = ", ".join(fields)
    if response_field is not None:
        rendered_fields = f"{rendered_fields} {response_field}"
    _worker_log(f"[CEDTS] {rendered_fields}", loglevel="verbose")


def _worker_log(
    message: str,
    severity: str = "info",
    *,
    loglevel: LogLevel = "info",
) -> None:
    """Write backend logs away from the binary protocol stream."""
    prefix = f"[{severity}]" if loglevel == "info" else f"[{loglevel}][{severity}]"
    print(f"{prefix} {message}", file=_WORKER_STDERR, flush=True)


def _report_initial_handshake_error(message: str) -> None:
    """Write a typed startup stream failure for the core-side proxy to restore."""
    error = CEDTSStreamError(message)
    print(f"{type(error).__name__}: {error}", file=_WORKER_STDERR, flush=True)


def _is_cesn_input_error(error: Exception) -> bool:
    """Return whether a worker error belongs to a notation parse diagnostic."""
    return isinstance(error, (CESNValidationError, CESNUnsupportedFeatureError))


def _error_response(
    error: Exception,
    *,
    limits: CEDTSLimits = DEFAULT_CEDTS_LIMITS,
    cedts_version: tuple[int, int] = CEDTS_VERSION,
) -> WorkerResponse:
    """Build an error response, retaining traces for non-input failures."""
    is_cesn_input_error = _is_cesn_input_error(error)
    if not is_cesn_input_error:
        traceback.print_exc(file=_WORKER_STDERR)
    error_type = type(error)
    message = str(error)
    if not is_cesn_input_error and error.__traceback__ is not None:
        worker_traceback = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        available_length = max(
            0,
            limits.max_string_length - len(message) - len(WORKER_TRACEBACK_MARKER),
        )
        if available_length:
            message = (
                f"{message}{WORKER_TRACEBACK_MARKER}"
                f"{worker_traceback[:available_length]}"
            )
    message = message[: limits.max_string_length]
    response: WorkerResponse = {
        "ok": False,
        "error": message,
        "error_type": f"{error_type.__module__}.{error_type.__qualname__}",
    }
    if (
        cedts_version >= (1, 2)
        and isinstance(error, CESNError)
        and error.source_start is not None
        and error.source_end is not None
    ):
        response["source_start"] = error.source_start
        response["source_end"] = error.source_end
    return response


def _release_worker_models(models: dict[int, BackendModel]) -> None:
    """Best-effort close every runtime held by the worker model table."""
    for model in tuple(models.values()):
        # noinspection PyBroadException
        try:
            close = getattr(model, "close", None)
        except Exception:
            close = None
        if callable(close):
            with contextlib.suppress(Exception):
                close()
            continue

        # noinspection PyBroadException
        try:
            unload = getattr(model, "unload", None)
        except Exception:
            unload = None
        if callable(unload):
            with contextlib.suppress(Exception):
                unload()
    models.clear()


def _stream_value_summary(value: WorkerValue) -> str:
    """Summarize one streamed audio value without importing backend packages."""
    audio = value[0] if isinstance(value, tuple) and value else value
    audio_type = f"{type(audio).__module__}.{type(audio).__name__}"
    shape = getattr(audio, "shape", None)
    size = getattr(audio, "size", None)
    numel = getattr(audio, "numel", None)
    if callable(numel):
        sample_count = cast(int, numel())
    elif isinstance(size, int):
        sample_count = size
    else:
        try:
            sample_count = len(audio)  # type: ignore[arg-type]
        except TypeError:
            sample_count = -1

    nonzero: Optional[bool] = None
    any_method = getattr(audio, "any", None)
    if callable(any_method):
        with contextlib.suppress(RuntimeError, TypeError, ValueError):
            nonzero = bool(any_method())
    return (
        f"type={audio_type} shape={shape!s} dtype={getattr(audio, 'dtype', None)!s} "
        f"samples={sample_count} nonzero={nonzero!s}"
    )


def _backend_method_map(
    backend: BackendRuntime,
) -> dict[str, abc.Callable[..., WorkerValue]]:
    """Return only the explicitly supported backend callback methods."""
    method_map: dict[str, abc.Callable[..., WorkerValue]] = {}
    for method_name in CALL_ARGUMENT_SCHEMAS:
        method = getattr(backend, method_name, None)
        if callable(method):
            method_map[method_name] = cast(abc.Callable[..., WorkerValue], method)
    return method_map


def _validate_request_arguments(
    operation: WorkerValue,
    arguments: WorkerValue,
    backend: Optional[BackendRuntime] = None,
) -> dict[str, WorkerValue]:
    """Validate one request's operation, argument object, and method allowlist."""
    if not isinstance(operation, str) or operation not in SUPPORTED_OPERATIONS:
        raise _worker_protocol_error("backend_worker_operation_is_unknown")
    if not isinstance(arguments, dict):
        raise _worker_protocol_error(
            "backend_worker_request_arguments_are_not_an_object"
        )
    if not all(isinstance(key, str) for key in arguments):
        raise _worker_protocol_error("backend_worker_request_argument_name_is_invalid")
    checked = cast(dict[str, WorkerValue], dict(arguments))

    def require_fields(
        required_keys: frozenset[str],
        optional_keys: frozenset[str] = frozenset(),
    ) -> None:
        allowed_keys = required_keys | optional_keys
        if not required_keys.issubset(checked) or not set(checked).issubset(
            allowed_keys
        ):
            raise _worker_protocol_error("backend_worker_request_arguments_are_invalid")

    if operation in {"describe", "preload_models"}:
        require_fields(frozenset())
    elif operation == "model_is_available_locally":
        require_fields(frozenset({"model"}), frozenset({"lang"}))
        if not isinstance(checked["model"], str) or (
            "lang" in checked
            and checked["lang"] is not None
            and not isinstance(checked["lang"], str)
        ):
            raise _worker_protocol_error("backend_worker_model_arguments_are_invalid")
    elif operation == "load_model":
        if "model_id" not in checked or not isinstance(checked["model_id"], str):
            raise _worker_protocol_error("backend_worker_model_id_is_invalid")
        _validate_backend_arguments(checked, {"model_id"})
    elif operation == "unload_model":
        require_fields(frozenset(), frozenset({"release_cuda_cache"}))
        if "release_cuda_cache" in checked and not isinstance(
            checked["release_cuda_cache"], bool
        ):
            raise _worker_protocol_error("backend_worker_unload_arguments_are_invalid")
    elif operation == "convert":
        require_fields(frozenset({"request"}))
        if not isinstance(checked["request"], VoiceConversionRequest):
            raise _worker_protocol_error("backend_worker_conversion_request_is_invalid")
    elif operation == "generate_stream":
        if not isinstance(checked.get("model_id"), int) or isinstance(
            checked.get("model_id"), bool
        ):
            raise _worker_protocol_error("backend_worker_model_handle_is_invalid")
        _validate_backend_arguments(checked, {"model_id"})
    elif operation == "call":
        method_name = checked.get("method")
        if not isinstance(method_name, str) or method_name not in CALL_ARGUMENT_SCHEMAS:
            raise _worker_protocol_error("backend_worker_method_is_not_allowed")
        required, optional = CALL_ARGUMENT_SCHEMAS[method_name]
        allowed = required | optional
        if not set(checked).issubset(allowed):
            raise _worker_protocol_error("backend_worker_method_arguments_are_invalid")
        if not required.issubset(checked):
            raise _worker_protocol_error("backend_worker_method_arguments_are_invalid")
        if (
            method_name != "stop_live"
            and "lang" in checked
            and checked["lang"] is not None
            and not isinstance(checked["lang"], str)
        ):
            raise _worker_protocol_error("backend_worker_language_argument_is_invalid")
        if method_name == "cesn_to_model" and not isinstance(checked.get("text"), str):
            raise _worker_protocol_error("backend_worker_cesn_text_is_invalid")
        if (
            method_name == "cesn_to_model"
            and "voice_bundle" in checked
            and checked["voice_bundle"] is not None
            and not isinstance(checked["voice_bundle"], str)
        ):
            raise _worker_protocol_error(
                "backend_worker_voice_bundle_argument_is_invalid"
            )
        if method_name == "convert_live" and not isinstance(
            checked.get("request"), VoiceConversionRequest
        ):
            raise _worker_protocol_error(
                "backend_worker_live_conversion_request_is_invalid"
            )
        if backend is not None and method_name not in _backend_method_map(backend):
            raise _worker_protocol_error("backend_worker_method_is_unavailable")
    for name, value in checked.items():
        if name == "request" and (
            operation == "convert"
            or (operation == "call" and checked.get("method") == "convert_live")
        ):
            continue
        _validate_json_argument(value)
    return checked


def _validate_json_argument(value: object, depth: int = 0) -> None:
    """Reject non-JSON values in operation arguments after payload decoding."""
    if depth > 64:
        raise _worker_protocol_error(
            "backend_worker_request_arguments_are_nested_too_deeply"
        )
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_argument(item, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise _worker_protocol_error(
                    "backend_worker_request_argument_name_is_invalid"
                )
            _validate_json_argument(item, depth + 1)
        return
    raise _worker_protocol_error("backend_worker_request_argument_type_is_invalid")


def _validate_backend_arguments(
    arguments: dict[str, WorkerValue],
    reserved: set[str],
) -> None:
    """Validate bounded backend-specific keyword arguments after decoding."""
    if len(arguments) - len(reserved) > _MAX_BACKEND_ARGUMENT_FIELDS:
        raise _worker_protocol_error(
            "backend_worker_backend_arguments_contain_too_many_fields"
        )
    for name, value in arguments.items():
        if name in reserved:
            continue
        if not name or len(name) > _MAX_ARGUMENT_NAME_LENGTH:
            raise _worker_protocol_error("backend_worker_argument_name_is_invalid")
        _validate_json_argument(value)


def _run_request(
    backend: BackendRuntime,
    request: WorkerRequest,
    models: dict[int, BackendModel],
    next_model_id: int,
    protocol_stream: IO[bytes],
    binary_stream: Optional[IO[bytes]] = None,
    reply_to: Optional[str] = None,
    cancellation_event: Optional[threading.Event] = None,
    send_lock: Optional[threading.Lock] = None,
    limits: CEDTSLimits = DEFAULT_CEDTS_LIMITS,
    cedts_version: tuple[int, int] = CEDTS_VERSION,
) -> tuple[WorkerResponse, int]:
    """Run one backend request and return its response and next model ID."""
    if not isinstance(request, dict) or not set(request).issubset(_REQUEST_FIELDS):
        raise _worker_protocol_error("backend_worker_request_object_is_invalid")
    operation = request.get("operation")
    arguments = _validate_request_arguments(
        operation,
        request.get("arguments", {}),
        backend,
    )
    _worker_log(
        f"[IPC] request operation={operation} arguments={tuple(arguments)}",
        loglevel="debug",
    )
    if operation == "describe":
        return {"ok": True, "value": _describe(backend)}, next_model_id
    if operation == "model_is_available_locally":
        value = backend.model_is_available_locally(**cast(BackendArguments, arguments))
        return {"ok": True, "value": value}, next_model_id
    if operation == "preload_models":
        backend.preload_models()
        return {"ok": True, "value": None}, next_model_id
    if operation == "load_model":
        try:
            model = backend.load_model(**cast(BackendArguments, arguments))
        except Exception as error:
            if is_cuda_out_of_memory(error):
                with contextlib.suppress(Exception):
                    backend.unload_model()
                _release_worker_models(models)
                release_cuda_after_oom()
                raise
            if not bool(getattr(backend, "quantization_requested", False)):
                raise
            if not bool(getattr(backend, "allow_quantization_fallback", True)):
                raise
            disable_quantization = getattr(
                backend, "disable_runtime_quantization", None
            )
            if not callable(disable_quantization):
                raise
            disable_quantization()
            backend.unload_model()
            model = backend.load_model(**cast(BackendArguments, arguments))
        backend.model = model
        metadata_provider = getattr(backend, "inference_metadata", None)
        if callable(metadata_provider):
            candidate_metadata = metadata_provider(model)
            if not isinstance(candidate_metadata, dict):
                raise TypeError("backend inference metadata must be a dictionary")
            metadata_model = candidate_metadata.get("model")
            metadata_type = candidate_metadata.get("type")
            metadata_quant = candidate_metadata.get("quant")
            if (
                not isinstance(metadata_model, str)
                or not isinstance(metadata_type, str)
                or metadata_type not in {"native", "gguf"}
                or not isinstance(metadata_quant, str)
            ):
                raise TypeError("backend inference metadata is invalid")
            metadata: dict[str, WorkerValue] = {
                "model": metadata_model,
                "type": metadata_type,
                "quant": metadata_quant,
            }
            if cedts_version >= (1, 3):
                _send_message(
                    protocol_stream,
                    binary_stream,
                    build_packet("event", "metadata", metadata),
                    send_lock or threading.Lock(),
                    limits=limits,
                    cedts_version=cedts_version,
                )
        model_id = next_model_id
        models[model_id] = model
        return {"ok": True, "value": model_id}, next_model_id + 1
    if operation == "unload_model":
        try:
            backend.unload_model(
                release_cuda_cache=bool(arguments.get("release_cuda_cache", True))
            )
        finally:
            _release_worker_models(models)
        return {"ok": True, "value": None}, next_model_id
    if operation == "convert":
        return {
            "ok": True,
            "value": backend.convert(
                cast(VoiceConversionRequest, arguments["request"])
            ),
        }, next_model_id
    if operation == "call":
        method_name = cast(str, arguments["method"])
        method = _backend_method_map(backend).get(method_name)
        if method is None:
            raise _worker_protocol_error("backend_worker_method_is_unavailable")
        call_arguments = dict(arguments)
        del call_arguments["method"]
        voice_bundle = call_arguments.pop("voice_bundle", None)
        if voice_bundle is not None:
            select_voice_bundle(cast(str, voice_bundle))
        return {
            "ok": True,
            "value": method(**call_arguments),
        }, next_model_id
    if operation == "generate_stream":
        model_id = cast(int, arguments["model_id"])
        model = models.get(model_id)
        if model is None:
            raise ValueError(f"backend worker has no loaded model ID: {model_id}")
        stream_arguments = dict(arguments)
        del stream_arguments["model_id"]
        voice_bundle = stream_arguments.pop("voice_bundle", None)
        if voice_bundle is not None:
            if not isinstance(voice_bundle, str):
                raise _worker_protocol_error(
                    "backend_worker_voice_bundle_argument_is_invalid"
                )
            select_voice_bundle(voice_bundle)
        if cancellation_event is not None and cancellation_event.is_set():
            return {"ok": False, "cancelled": True, "done": True}, next_model_id
        generator = backend.generate_stream(
            model,
            **cast(BackendArguments, stream_arguments),
        )
        stream_frame_count = 0
        for chunk in generator:
            if cancellation_event is not None and cancellation_event.is_set():
                close = getattr(generator, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
                return {"ok": False, "cancelled": True, "done": True}, next_model_id
            stream_frame_count += 1
            if stream_frame_count <= 3:
                _worker_log(
                    "[STREAM] worker emitted "
                    f"frame={stream_frame_count} {_stream_value_summary(chunk)}",
                    loglevel="debug",
                )
            _send_message(
                protocol_stream,
                binary_stream,
                build_packet(
                    "response",
                    cast(str, operation),
                    {"ok": True, "stream": True, "value": chunk},
                    reply_to=reply_to,
                ),
                send_lock,
                limits=limits,
                cedts_version=cedts_version,
            )
        if cancellation_event is not None and cancellation_event.is_set():
            return {"ok": False, "cancelled": True, "done": True}, next_model_id
        _worker_log(
            f"[STREAM] worker completed frames={stream_frame_count}",
            loglevel="debug",
        )
        return {"ok": True, "done": True}, next_model_id
    raise ValueError(f"unknown backend worker operation: {operation}")


def _send_message(
    protocol_stream: IO[bytes],
    binary_stream: Optional[IO[bytes]],
    message: WorkerMessage,
    send_lock: Optional[threading.Lock] = None,
    *,
    limits: CEDTSLimits = DEFAULT_CEDTS_LIMITS,
    cedts_version: tuple[int, int] = CEDTS_VERSION,
) -> None:
    """Encode and send one worker control message and its binary payloads."""

    def send() -> None:
        """Write one complete control-and-binary message."""
        versioned_message = dict(message)
        versioned_message["cedts_version"] = cast(
            WorkerValue,
            list(cedts_version),
        )
        control, payloads = encode_message(versioned_message, limits=limits)
        send_message(protocol_stream, control, limits=limits)
        if binary_stream is None:
            if payloads:
                raise RuntimeError("backend worker binary output stream is unavailable")
            _log_packet(message, "out")
            return
        send_payloads(binary_stream, payloads, limits=limits)
        _log_packet(message, "out")

    if send_lock is None:
        send()
    else:
        with send_lock:
            send()


def _send_request_response(
    protocol_stream: IO[bytes],
    binary_stream: Optional[IO[bytes]],
    kind: str,
    operation: str,
    response: WorkerResponse,
    reply_to: str,
    send_lock: threading.Lock,
    limits: CEDTSLimits,
    cedts_version: tuple[int, int] = CEDTS_VERSION,
) -> None:
    """Send a request result, converting invalid JSON responses into errors."""
    packet = build_packet(
        kind,
        operation,
        cast(dict[str, WorkerValue], response),
        reply_to=reply_to,
    )
    try:
        _send_message(
            protocol_stream,
            binary_stream,
            packet,
            send_lock,
            limits=limits,
            cedts_version=cedts_version,
        )
    except CEDTSProtocolError as error:
        if kind != "response":
            raise
        error_packet = build_packet(
            "error",
            operation,
            cast(
                dict[str, WorkerValue],
                _error_response(
                    error,
                    limits=limits,
                    cedts_version=cedts_version,
                ),
            ),
            reply_to=reply_to,
        )
        _send_message(
            protocol_stream,
            binary_stream,
            error_packet,
            send_lock,
            limits=limits,
            cedts_version=cedts_version,
        )


def _send_error(
    protocol_stream: IO[bytes],
    binary_stream: IO[bytes],
    operation: str,
    error: Exception,
    *,
    reply_to: Optional[str] = None,
    send_lock: Optional[threading.Lock] = None,
    limits: CEDTSLimits = DEFAULT_CEDTS_LIMITS,
    cedts_version: tuple[int, int] = CEDTS_VERSION,
) -> None:
    """Send one structured CEDTS error packet."""
    _send_message(
        protocol_stream,
        binary_stream,
        build_packet(
            "error",
            operation,
            cast(
                dict[str, WorkerValue],
                _error_response(error, limits=limits, cedts_version=cedts_version),
            ),
            reply_to=reply_to,
        ),
        send_lock,
        limits=limits,
        cedts_version=cedts_version,
    )


def _negotiate_hello(
    control: WorkerMessage,
) -> tuple[tuple[int, int], dict[str, JSONSerializable]]:
    """Validate a core hello and return its selected version and capabilities."""
    envelope_version = control.get("cedts_version")
    if (
        not isinstance(envelope_version, list)
        or len(envelope_version) != 2
        or any(
            not isinstance(part, int) or isinstance(part, bool)
            for part in envelope_version
        )
        or tuple(envelope_version) not in SUPPORTED_CEDTS_VERSIONS
    ):
        raise _worker_protocol_error("unsupported_cedts_packet_version")
    if control.get("kind") != "hello" or control.get("operation") != "handshake":
        raise _worker_protocol_error("worker_expected_a_cedts_hello_packet")
    data = control.get("data")
    if not isinstance(data, dict):
        raise _worker_protocol_error("cedts_hello_data_is_invalid")
    versions = data.get("versions")
    if not isinstance(versions, list) or any(
        not isinstance(version, list)
        or len(version) != 2
        or any(not isinstance(part, int) or isinstance(part, bool) for part in version)
        for version in versions
    ):
        raise _worker_protocol_error("no_compatible_cedts_version_was_offered")
    selected_version = next(
        (version for version in SUPPORTED_CEDTS_VERSIONS if list(version) in versions),
        None,
    )
    if selected_version is None:
        raise _worker_protocol_error("no_compatible_cedts_version_was_offered")
    offered = data.get("capabilities")
    if not isinstance(offered, dict):
        raise _worker_protocol_error("cedts_capabilities_are_invalid")
    negotiated: dict[str, JSONSerializable] = {}
    for name in ("supported_operations", "supported_media_types"):
        offered_values = offered.get(name)
        worker_values = WORKER_CAPABILITIES[name]
        if not isinstance(offered_values, list) or not isinstance(worker_values, list):
            raise _worker_protocol_error("cedts_capability_is_invalid", name=name)
        negotiated[name] = [value for value in worker_values if value in offered_values]
    if "describe" not in cast(list[str], negotiated["supported_operations"]):
        raise _worker_protocol_error("no_compatible_backend_description_capability")
    for name in (
        "max_control_frame_size",
        "max_binary_frame_size",
        "max_aggregate_payload_size",
        "max_payload_descriptors",
        "max_json_depth",
        "max_string_length",
        "max_collection_entries",
    ):
        offered_limit = offered.get(name, getattr(DEFAULT_CEDTS_LIMITS, name))
        worker_limit = WORKER_CAPABILITIES[name]
        if (
            not isinstance(offered_limit, int)
            or isinstance(offered_limit, bool)
            or not isinstance(worker_limit, int)
            or isinstance(worker_limit, bool)
        ):
            raise _worker_protocol_error("cedts_capability_is_invalid", name=name)
        negotiated[name] = min(offered_limit, worker_limit)
    for name in ("streaming", "cancellation", "callback"):
        offered_value = offered.get(name)
        worker_value = WORKER_CAPABILITIES[name]
        if not isinstance(offered_value, bool) or not isinstance(worker_value, bool):
            raise _worker_protocol_error("cedts_capability_is_invalid", name=name)
        negotiated[name] = offered_value and worker_value
    required = data.get("required_capabilities", {})
    if not isinstance(required, dict):
        raise _worker_protocol_error("cedts_required_capabilities_are_invalid")
    for name, value in required.items():
        if negotiated.get(name) != value:
            raise _worker_protocol_error("incompatible_cedts_capability", name=name)
    return selected_version, negotiated


def _heartbeat_timeout_elapsed(
    last_heartbeat_at: float,
    current_time: float,
    request_active: bool,
) -> bool:
    """Return whether an idle worker exceeded its heartbeat deadline."""
    return (
        not request_active
        and current_time - last_heartbeat_at >= HEARTBEAT_TIMEOUT_SECONDS
    )


def main(argv: Optional[list[str]] = None) -> int:
    """Run the backend request loop until the core closes the pipe.

    Args:
        argv: Worker arguments, or ``None`` to read them from ``sys.argv``.

    Returns:
        int: Zero after a clean shutdown, or a nonzero worker exit code.
    """
    try:
        args = _parse_args(argv)
    except CEDTSBadInvocationError as message:
        print("error: you are running the CEDTS worker in the wrong way")
        print(f"error: {message}")
        print(f"hint: did you mean to have {APP_NAME} run it instead?")
        print("hint: run `python main.py` or `celune` instead")
        return 1

    protocol_stream = _detach_protocol_stream()
    try:
        manifest = backend_manifest(args.backend)
    except KeyError as backend_key:
        raise CEDTSBadInvocationError(
            f"CEDTS worker names an invalid backend: {args.backend}"
        ) from backend_key

    binary_input, binary_output = _open_binary_streams(args)
    backend_kwargs = cast(BackendArguments, json.loads(args.backend_kwargs))
    send_lock = threading.Lock()
    effective_limits = DEFAULT_CEDTS_LIMITS
    negotiated_version = CEDTS_VERSION

    def _worker_fatal() -> None:
        """Notify the proxy that the backend entered its fatal state."""
        _send_message(
            protocol_stream,
            binary_output,
            build_packet(
                "event",
                "fatal",
                {"fatal": True},
            ),
            send_lock,
            limits=effective_limits,
            cedts_version=negotiated_version,
        )

    def _receive_packet(
        control_stream: Optional[IO[bytes]] = None,
        *,
        reject_payloads: bool = False,
    ) -> tuple[WorkerMessage, dict[str, WorkerValue]]:
        """Receive one CEDTS packet and its validated binary payloads."""
        input_stream = sys.stdin.buffer if control_stream is None else control_stream
        control_message = receive_message(input_stream, limits=effective_limits)
        descriptors = control_message.get("payloads", [])
        if not isinstance(descriptors, list):
            raise _worker_protocol_error("worker_payload_descriptors_are_invalid")
        if reject_payloads and descriptors:
            raise _worker_protocol_error("worker_handshake_payloads_are_invalid")
        typed_descriptors = cast(list[WorkerPayloadDescriptor], descriptors)
        payloads = receive_payloads(
            binary_input,
            typed_descriptors,
            limits=effective_limits,
        )
        decoded_message = decode_message(
            control_message,
            payloads,
            limits=effective_limits,
        )
        _log_packet(decoded_message, "in")
        return control_message, decoded_message

    handshake_input = _HandshakeInputStream(sys.stdin.buffer)
    handshake_results: queue.Queue[
        tuple[
            Optional[tuple[str, tuple[int, int], dict[str, JSONSerializable]]],
            Optional[Exception],
        ]
    ] = queue.Queue(maxsize=1)

    def _receive_initial_handshake() -> None:
        """Read and negotiate the first hello on a bounded daemon thread."""
        try:
            hello, _ = _receive_packet(
                cast(IO[bytes], handshake_input),
                reject_payloads=True,
            )
            initial_hello_id = hello.get("message_id")
            if not isinstance(initial_hello_id, str):
                raise CEDTSStreamError("invalid client")
            negotiated_cedts_version, negotiated = _negotiate_hello(hello)
        except Exception as handshake_exception:
            handshake_results.put((None, handshake_exception))
        else:
            handshake_results.put(
                ((initial_hello_id, negotiated_cedts_version, negotiated), None)
            )
        finally:
            with contextlib.suppress(OSError, ValueError):
                handshake_input.close()

    threading.Thread(
        target=_receive_initial_handshake,
        name="CEDTSInitialHandshake",
        daemon=True,
    ).start()
    try:
        initial_handshake, handshake_error = handshake_results.get(
            timeout=_INITIAL_HANDSHAKE_TIMEOUT_SECONDS
        )
    except queue.Empty:
        message = (
            "invalid client"
            if handshake_input.received_data.is_set()
            else "timed out waiting for handshake"
        )
        _report_initial_handshake_error(message)
        return 1

    if handshake_error is not None:
        message = (
            "invalid client"
            if handshake_input.received_data.is_set()
            else "timed out waiting for handshake"
        )
        _report_initial_handshake_error(message)
        return 1
    if initial_handshake is None:
        _report_initial_handshake_error("invalid client")
        return 1
    hello_id, negotiated_version, negotiated_capabilities = initial_handshake
    effective_limits = limits_from_capabilities(negotiated_capabilities)

    _send_message(
        protocol_stream,
        binary_output,
        build_packet(
            "hello_ack",
            "handshake",
            {
                "cedts_version": cast(WorkerValue, list(negotiated_version)),
                "capabilities": negotiated_capabilities,
            },
            reply_to=hello_id,
        ),
        send_lock,
        limits=effective_limits,
        cedts_version=negotiated_version,
    )
    try:
        configure_numba_cache()
        backend = _load_backend(manifest, _worker_log, _worker_fatal, backend_kwargs)
        prepare_model_loading = getattr(backend, "prepare_model_loading", None)
        if callable(prepare_model_loading):
            prepare_model_loading()
    except Exception as error:
        _send_error(
            protocol_stream,
            binary_output,
            "handshake",
            error,
            reply_to=hello_id,
            send_lock=send_lock,
            limits=effective_limits,
            cedts_version=negotiated_version,
        )
        return 1
    _send_message(
        protocol_stream,
        binary_output,
        build_packet(
            "ready",
            "ready",
            {"capabilities": negotiated_capabilities},
            reply_to=hello_id,
        ),
        send_lock,
        limits=effective_limits,
        cedts_version=negotiated_version,
    )
    models: dict[int, BackendModel] = {}
    next_model_id = 1
    received_message_ids: OrderedDict[str, None] = OrderedDict()
    active_request_lock = threading.Lock()
    active_request_id: Optional[str] = None
    active_request_operation: Optional[str] = None
    active_cancel_event: Optional[threading.Event] = None
    active_request_terminal = False
    active_thread: Optional[threading.Thread] = None
    shutting_down = False
    last_progress_at = 0.0
    heartbeat_stop = threading.Event()
    heartbeat_lock = threading.Lock()
    last_heartbeat_at = time.monotonic()

    def _watch_heartbeat() -> None:
        """Exit the worker when Celune stops sending heartbeats."""
        while not heartbeat_stop.wait(HEARTBEAT_CHECK_INTERVAL_SECONDS):
            with heartbeat_lock:
                heartbeat_time = last_heartbeat_at
            with active_request_lock:
                request_is_active = active_request_id is not None
            if _heartbeat_timeout_elapsed(
                heartbeat_time,
                time.monotonic(),
                request_is_active,
            ):
                _worker_log(
                    "[IPC] Celune heartbeat timed out, exiting worker",
                    "error",
                    loglevel="verbose",
                )
                os._exit(1)

    if negotiated_version >= (1, 4):
        threading.Thread(
            target=_watch_heartbeat,
            name="CEDTSHeartbeatWatchdog",
            daemon=True,
        ).start()

    def _backend_progress(
        progress: Optional[float], total: Optional[float] = None
    ) -> None:
        """Forward throttled backend progress through the active CEDTS request."""
        nonlocal last_progress_at
        with active_request_lock:
            request_id = active_request_id
            operation = active_request_operation
        if request_id is None or operation is None:
            return

        if progress is None:
            step = 0
        elif isinstance(progress, (int, float)) and not isinstance(progress, bool):
            if not math.isfinite(float(progress)):
                return
            step = max(0, int(progress))
        else:
            return

        total_value: Optional[int]
        if total is None:
            total_value = None
        elif isinstance(total, (int, float)) and not isinstance(total, bool):
            if not math.isfinite(float(total)) or total <= 0:
                total_value = None
            else:
                total_value = max(1, int(total))
                step = min(step, total_value)
        else:
            return

        now = time.monotonic()
        complete = total_value is not None and step >= total_value
        if not complete and now - last_progress_at < 0.1:
            return
        last_progress_at = now
        progress_data: dict[str, WorkerValue] = {"step": step}
        if total_value is not None:
            progress_data["total"] = total_value
        with contextlib.suppress(BrokenPipeError, CEDTSError, OSError):
            _send_message(
                protocol_stream,
                binary_output,
                build_packet(
                    "progress",
                    operation,
                    progress_data,
                    reply_to=request_id,
                ),
                send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )

    bind_progress = getattr(backend, "bind_progress", None)
    if callable(bind_progress):
        bind_progress(_backend_progress)

    def _close_worker_streams() -> None:
        """Close both CEDTS channels after the worker has sent its final packet."""
        for stream in (
            protocol_stream,
            binary_input,
            binary_output,
            sys.stdin.buffer,
        ):
            with contextlib.suppress(OSError, ValueError):
                stream.close()

    def _run_active_request(
        active_request: WorkerRequest,
        request_id: str,
        request_cancel_event: threading.Event,
    ) -> None:
        """Run one backend operation while the control loop handles packets."""
        nonlocal active_request_id, active_request_operation
        nonlocal active_cancel_event, active_request_terminal
        nonlocal active_thread, next_model_id, last_heartbeat_at
        response_kind = "response"
        try:
            response, updated_model_id = _run_request(
                backend,
                active_request,
                models,
                next_model_id,
                protocol_stream,
                binary_output,
                reply_to=request_id,
                cancellation_event=request_cancel_event,
                send_lock=send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            next_model_id = updated_model_id
        except Exception as request_error:
            if is_cuda_out_of_memory(request_error):
                release_cuda_after_oom()
            response = _error_response(
                request_error,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            response_kind = "error"
            if not _is_cesn_input_error(request_error):
                _worker_log(
                    "[IPC] response operation="
                    f"{active_request.get('operation')} ok=False error={request_error}",
                    "error",
                    loglevel="verbose",
                )
        else:
            _worker_log(
                "[IPC] response operation="
                f"{request.get('operation')} ok={response.get('ok', False)}",
                loglevel="debug",
            )
        with active_request_lock:
            cancellation_accepted = (
                active_request_id == request_id and cancel_event.is_set()
            )
            if active_request_id == request_id:
                active_request_terminal = True
        if (
            cancellation_accepted
            and request.get("operation") == "generate_stream"
            and response_kind == "response"
            and response.get("ok") is True
            and response.get("done") is True
        ):
            response = {"ok": False, "cancelled": True, "done": True}

        try:
            _send_request_response(
                protocol_stream,
                binary_output,
                response_kind,
                cast(str, request.get("operation")),
                cast(WorkerResponse, response),
                request_id,
                send_lock,
                effective_limits,
                cedts_version=negotiated_version,
            )
        finally:
            with heartbeat_lock:
                last_heartbeat_at = time.monotonic()
            with active_request_lock:
                if active_request_id == request_id:
                    active_request_id = None
                    active_request_operation = None
                    active_cancel_event = None
                    active_request_terminal = False
                    active_thread = None

    while True:
        try:
            control, decoded = _receive_packet()
        except (CEDTSEOFError, CEDTSStreamError, BrokenPipeError):
            heartbeat_stop.set()
            return 0
        except Exception as error:
            print(str(error), file=_WORKER_STDERR)
            return 1
        packet_kind = control.get("kind")
        packet_operation = control.get("operation")
        packet_id = control.get("message_id")
        if control.get("cedts_version") != list(negotiated_version):
            _send_error(
                protocol_stream,
                binary_output,
                "protocol",
                _worker_protocol_error("unsupported_cedts_packet_version"),
                reply_to=cast(Optional[str], packet_id),
                send_lock=send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            continue
        if not isinstance(packet_id, str) or not _remember_message_id(
            received_message_ids, packet_id
        ):
            _send_error(
                protocol_stream,
                binary_output,
                "protocol",
                _worker_protocol_error("duplicate_or_invalid_request_message_id"),
                reply_to=cast(Optional[str], packet_id),
                send_lock=send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            continue
        if packet_kind == "ping":
            with heartbeat_lock:
                last_heartbeat_at = time.monotonic()
            heartbeat_operation = (
                "protocol" if negotiated_version == (1, 4) else "heartbeat"
            )
            _send_message(
                protocol_stream,
                binary_output,
                build_packet("pong", heartbeat_operation, reply_to=packet_id),
                send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            continue
        if packet_kind == "cancel":
            data = decoded.get("data")
            cancel_data = (
                cast(dict[str, WorkerValue], data) if isinstance(data, dict) else {}
            )
            target_value = cancel_data.get("target_message_id")
            target_request_id = target_value if isinstance(target_value, str) else None
            with active_request_lock:
                accepted = (
                    isinstance(target_request_id, str)
                    and target_request_id == active_request_id
                    and active_request_operation in _CANCELLABLE_OPERATIONS
                    and not active_request_terminal
                    and active_cancel_event is not None
                )
                if accepted and active_cancel_event is not None:
                    active_cancel_event.set()
            _send_message(
                protocol_stream,
                binary_output,
                build_packet(
                    "cancel_ack",
                    "cancel",
                    {
                        "ok": accepted,
                        "cancelled": accepted,
                        "target_message_id": target_request_id,
                    },
                    reply_to=packet_id,
                ),
                send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            continue
        if packet_kind == "shutdown" or packet_operation == "shutdown":
            shutdown_data = decoded.get("data")
            shutdown_policy = (
                shutdown_data.get("active_job_policy")
                if isinstance(shutdown_data, dict)
                else None
            )
            if shutdown_policy not in {"cancel", "finish"}:
                _send_error(
                    protocol_stream,
                    binary_output,
                    "shutdown",
                    _worker_protocol_error("shutdown_active_job_policy_is_invalid"),
                    reply_to=cast(Optional[str], packet_id),
                    send_lock=send_lock,
                    limits=effective_limits,
                    cedts_version=negotiated_version,
                )
                continue
            heartbeat_stop.set()
            with active_request_lock:
                active_job = active_request_id is not None
                running_thread = active_thread
                shutdown_cancel_event = active_cancel_event
                shutdown_can_cancel = (
                    active_request_operation in _CANCELLABLE_OPERATIONS
                )
                if (
                    shutdown_policy == "cancel"
                    and shutdown_can_cancel
                    and shutdown_cancel_event is not None
                ):
                    shutdown_cancel_event.set()
            if running_thread is not None and active_job:
                if shutdown_policy == "finish":
                    running_thread.join(timeout=_SHUTDOWN_FINISH_TIMEOUT_SECONDS)
                    if (
                        running_thread.is_alive()
                        and shutdown_can_cancel
                        and shutdown_cancel_event is not None
                    ):
                        shutdown_cancel_event.set()
                        running_thread.join(timeout=_SHUTDOWN_FINISH_TIMEOUT_SECONDS)
                else:
                    running_thread.join(timeout=_SHUTDOWN_CANCEL_TIMEOUT_SECONDS)
            active_job_completed = (
                not active_job
                or running_thread is None
                or not running_thread.is_alive()
            )
            active_job_cancelled = (
                active_job
                and shutdown_can_cancel
                and shutdown_cancel_event is not None
                and shutdown_cancel_event.is_set()
            )
            if not active_job:
                active_job_result = "none"
            elif not active_job_completed:
                active_job_result = "timed_out"
            elif active_job_cancelled:
                active_job_result = "cancelled"
            else:
                active_job_result = "finished"
            shutdown_error: Optional[Exception] = None
            if active_job_completed:
                try:
                    backend.unload_model()
                except Exception as error:
                    shutdown_error = error
                    _worker_log(
                        f"[IPC] shutdown cleanup failed error={error}",
                        "error",
                        loglevel="verbose",
                    )
                _release_worker_models(models)
            try:
                _send_message(
                    protocol_stream,
                    binary_output,
                    build_packet(
                        "shutdown_ack",
                        "shutdown",
                        {
                            "ok": shutdown_error is None and active_job_completed,
                            "value": cast(
                                dict[str, WorkerValue],
                                {
                                    "active_job_policy": shutdown_policy,
                                    "active_job_result": active_job_result,
                                    "active_job_cancelled": active_job_cancelled,
                                    "active_job_completed": active_job_completed,
                                },
                            ),
                        },
                        reply_to=packet_id,
                    ),
                    send_lock,
                    limits=effective_limits,
                    cedts_version=negotiated_version,
                )
            finally:
                received_message_ids.clear()
                _close_worker_streams()
            return 0
        if packet_kind != "request" or not isinstance(packet_id, str):
            _send_error(
                protocol_stream,
                binary_output,
                "protocol",
                _worker_protocol_error("worker_expected_a_request_packet"),
                reply_to=cast(Optional[str], packet_id),
                send_lock=send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            continue
        data = decoded.get("data")
        request_data = cast(dict[str, WorkerValue], data)
        if (
            not isinstance(data, dict)
            or set(data) != {"arguments"}
            or not isinstance(request_data.get("arguments"), dict)
        ):
            _send_error(
                protocol_stream,
                binary_output,
                "protocol",
                _worker_protocol_error("worker_request_data_is_invalid"),
                reply_to=packet_id,
                send_lock=send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            continue
        request = cast(
            WorkerRequest,
            {
                "operation": packet_operation,
                "arguments": request_data["arguments"],
            },
        )
        with active_request_lock:
            request_is_active = active_request_id is not None
        if shutting_down or request_is_active:
            _send_error(
                protocol_stream,
                binary_output,
                cast(str, packet_operation),
                _worker_protocol_error("worker_already_has_an_active_request"),
                reply_to=packet_id,
                send_lock=send_lock,
                limits=effective_limits,
                cedts_version=negotiated_version,
            )
            continue
        cancel_event = threading.Event()
        request_thread = threading.Thread(
            target=_run_active_request,
            args=(request, packet_id, cancel_event),
            daemon=True,
        )
        with active_request_lock:
            active_request_id = packet_id
            active_request_operation = cast(str, packet_operation)
            active_cancel_event = cancel_event
            active_request_terminal = False
            active_thread = request_thread
            last_progress_at = 0.0
        request_thread.start()
        continue


if __name__ == "__main__":
    raise SystemExit(main())
