# SPDX-License-Identifier: Apache-2.0
"""Configuration helpers for Celune."""

import os
from copy import deepcopy
from typing import Optional, cast
from pathlib import Path
from collections.abc import Mapping, Callable, Sequence

from .i18n import string
from .paths import api_key_path
from .constants import APP_NAME
from .typing.common import Config, JSONSerializable
from .typing.config import (
    AudioHostApi,
    AudioDeviceConfig,
    AudioDeviceDirection,
    AudioDeviceInfoValue,
    AudioDeviceQueryResult,
)
from .typing.aliases import LogLevel

ENABLED_ENV_VALUES = {"1", "true", "on", "yes", "enabled"}
LOG_LEVELS: tuple[LogLevel, ...] = ("info", "verbose", "debug")
INFERENCE_MODES = ("native", "gguf")
PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK = "push_to_talk"
PERSONA_VOICE_INPUT_MODE_WAKE_SESSION = "wake_session"
PERSONA_VOICE_INPUT_MODES = (
    PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK,
    PERSONA_VOICE_INPUT_MODE_WAKE_SESSION,
)


def inference_mode(config: Optional[Mapping[str, JSONSerializable]]) -> str:
    """Return the configured inference mode, defaulting old configs to native."""
    value = config_value(config, "inference_mode", "native")
    if isinstance(value, str):
        mode = value.strip().casefold()
        if mode in INFERENCE_MODES:
            return mode
    raise ValueError(string("celune.inference_mode_invalid"))


def normalize_log_level(value: object, default: LogLevel = "info") -> LogLevel:
    """Return one supported log level, falling back when the value is invalid."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in LOG_LEVELS:
            return normalized  # type: ignore[return-value]
    return default


WINDOWS_AUDIO_HOSTAPIS: dict[str, str] = {
    "wasapi": "Windows WASAPI",
    "directsound": "Windows DirectSound",
}


def env_bool(name: str, fallback: bool = False) -> bool:
    """Read a boolean environment variable with strict enabled values.

    Args:
        name: Environment variable name.
        fallback: Value to use when the variable is unset.

    Returns:
        bool: ``True`` only for known enabled strings. Other set values are treated as disabled. When the variable is
        unset, ``fallback`` is returned.
    """
    value = os.getenv(name)
    if value is None:
        return fallback
    return value.strip().lower() in ENABLED_ENV_VALUES


def config_value(
    config: Optional[Mapping[str, JSONSerializable]],
    key: str,
    default: JSONSerializable = None,
) -> JSONSerializable:
    """Safely read a value from the loaded YAML configuration.

    Args:
        config: Loaded configuration dictionary, or ``None``.
        key: Configuration key to read.
        default: Value returned when config or key is missing.

    Returns:
        JSONSerializable: The configured value or ``default``.
    """
    if not config:
        return default
    return config.get(key, default)


def persona_voice_input_mode(config: Mapping[str, JSONSerializable]) -> str:
    """Return a supported Persona voice-input mode, defaulting to push-to-talk.

    Args:
        config: Celune's current configuration.

    Returns:
        str: ``push_to_talk`` or ``wake_session``.
    """
    raw_persona = config.get("persona", config.get("pyop", {}))
    if isinstance(raw_persona, dict):
        configured = raw_persona.get("voice_input_mode")
        if isinstance(configured, str) and configured in PERSONA_VOICE_INPUT_MODES:
            return configured
    return PERSONA_VOICE_INPUT_MODE_PUSH_TO_TALK


def config_int(value: JSONSerializable, default: int) -> int:
    """Return a config value as an integer when it is scalar-like."""
    if isinstance(value, bool):
        raise TypeError("boolean is not an integer config value")
    if isinstance(value, (int, float, str)):
        return int(value)
    if value is None:
        return default
    raise TypeError("config value cannot be converted to int")


def config_backend_options(
    config: Optional[Mapping[str, JSONSerializable]],
    backend_name: Optional[str],
) -> dict[str, JSONSerializable]:
    """Return constructor options configured for one backend.

    Args:
        config: Loaded YAML configuration, or ``None``.
        backend_name: Registered name of the selected backend.

    Returns:
        dict[str, JSONSerializable]: Options configured for that backend.
    """
    if backend_name is None:
        return {}

    options_by_backend = config_value(config, "backend_options")
    if not isinstance(options_by_backend, dict):
        return {}

    options = options_by_backend.get(backend_name.strip().lower())
    if not isinstance(options, dict):
        return {}

    return cast(dict[str, JSONSerializable], options)


def config_api_settings(
    config: Optional[Mapping[str, JSONSerializable]],
    log: Callable[[str, str], None],
    path_factory: Callable[[bool], Path] = api_key_path,
) -> tuple[bool, str, int, Optional[str], int, str]:
    """Resolve API access, authentication, port, and rate-limit settings.

    Args:
        config: Loaded YAML configuration, or ``None``.
        log: Callback for user-visible API configuration warnings.
        path_factory: Callback that creates the local API key path.

    Returns:
        tuple[bool, str, int, Optional[str], int, str]: Enabled state, bind host,
            port, token, request limit, and access level.
    """
    api_config = config_value(config, "api", {})

    if isinstance(api_config, bool):
        enabled = api_config
        options: Mapping[str, JSONSerializable] = {}
    elif api_config is None:
        enabled = False
        options = {}
    elif isinstance(api_config, dict):
        enabled = bool(api_config.get("enabled", True))
        options = api_config
    else:
        enabled = bool(api_config)
        options = {}

    configured_access = options.get("access")
    if configured_access is None:
        legacy_host = str(options.get("host", "127.0.0.1")).strip().casefold()
        access_level = (
            "same_machine"
            if legacy_host in {"localhost", "127.0.0.1", "::1"}
            else "same_network"
        )
    elif isinstance(configured_access, str) and configured_access in {
        "same_machine",
        "same_network",
        "everyone",
    }:
        access_level = str(configured_access)
    else:
        log(
            string(
                "celune.api_access_invalid",
                app_name=APP_NAME,
                access=configured_access,
            ),
            "warning",
        )
        access_level = "same_machine"

    host = "0.0.0.0" if access_level == "same_network" else "127.0.0.1"
    token_value = options.get("token")
    token = str(token_value).strip() if token_value is not None else None
    explicitly_disabled_auth = isinstance(token_value, str) and not token_value.strip()
    if enabled and not explicitly_disabled_auth:
        key_file = path_factory(True)
        env_token = os.getenv("CELUNE_API_TOKEN", "").strip()
        uses_generated_key = not token and not env_token
        try:
            from .api import get_or_create_api_key
        except ModuleNotFoundError:
            token = token or env_token or None
        else:
            token = get_or_create_api_key(token, path=key_file)
            if uses_generated_key:
                log(
                    string(
                        "celune.api_key_file",
                        app_name=APP_NAME,
                        path=str(key_file),
                    ),
                    "info",
                )
    elif explicitly_disabled_auth:
        token = ""

    try:
        port = config_int(options.get("port", 2060), 2060)
    except (TypeError, ValueError):
        invalid_port = options.get("port", 2060)
        log(
            string("celune.api_port_invalid", app_name=APP_NAME, port=invalid_port),
            "warning",
        )
        port = 2060

    if not 1 <= port <= 65535:
        log(
            string("celune.api_port_out_of_range", app_name=APP_NAME, port=port),
            "warning",
        )
        port = 2060

    try:
        requests_per_minute = config_int(
            options.get("rate_limit_per_minute", 60),
            60,
        )
    except (TypeError, ValueError):
        invalid_ratelimit = options.get("rate_limit_per_minute", 60)
        log(
            string(
                "celune.api_rate_limit_invalid",
                app_name=APP_NAME,
                rate=invalid_ratelimit,
            ),
            "warning",
        )
        requests_per_minute = 60

    return (
        enabled,
        host,
        port,
        token,
        max(0, requests_per_minute),
        access_level,
    )


def config_bool(
    config: Optional[Mapping[str, JSONSerializable]],
    env_name: str,
    config_key: str,
    default: bool = False,
) -> bool:
    """Read a boolean setting where env vars take precedence over config.

    Args:
        config: Loaded configuration dictionary, or ``None``.
        env_name: Environment variable name to check first.
        config_key: Configuration key used when the environment variable is unset.
        default: Fallback value when no setting is present.

    Returns:
        bool: The resolved boolean setting.
    """
    configured = config_value(config, config_key, default)
    if isinstance(configured, bool):
        config_default = configured
    elif isinstance(configured, str):
        normalized = configured.strip().casefold()
        if normalized in ENABLED_ENV_VALUES:
            config_default = True
        elif normalized in {"0", "false", "off", "no", "disabled"}:
            config_default = False
        else:
            config_default = default
    elif isinstance(configured, int) and configured in {0, 1}:
        config_default = bool(configured)
    else:
        config_default = default
    return env_bool(env_name, config_default)


def config_log_level(
    config: Optional[Mapping[str, JSONSerializable]],
    env_name: str = "CELUNE_LOG_LEVEL",
    config_key: str = "log_level",
    default: LogLevel = "info",
) -> LogLevel:
    """Resolve one configured Celune log level."""
    raw_value = os.getenv(env_name)
    if raw_value is None:
        configured = config_value(config, config_key, default)
        raw_value = configured if isinstance(configured, str) else default

    return normalize_log_level(raw_value, default)


def config_audio_device(
    config: Optional[Mapping[str, JSONSerializable]],
    key: str,
) -> AudioDeviceConfig:
    """Resolve one nullable audio-device selection from configuration.

    Args:
        config: Loaded configuration dictionary, or ``None``.
        key: Configuration key containing the device name or index.

    Returns:
        AudioDeviceConfig: ``None`` for the system default device, or the configured device name/index.
    """
    value = config_value(config, key)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if os.name != "nt":
            return stripped

        configured_hostapi = config_audio_api(config)
        if configured_hostapi is None:
            return stripped

        normalized_name, parsed_hostapi = _parse_audio_device_selector(
            stripped,
            configured_hostapi,
        )

        hostapi_key = (
            parsed_hostapi if parsed_hostapi is not None else configured_hostapi
        ) or "wasapi"

        return f"{normalized_name}, {WINDOWS_AUDIO_HOSTAPIS[hostapi_key]}"
    return None


def config_audio_api(
    config: Optional[Mapping[str, JSONSerializable]],
) -> AudioHostApi:
    """Resolve the optional Windows audio host API selector from config.

    Args:
        config: Loaded configuration dictionary, or ``None``.

    Returns:
        AudioHostApi: One supported Windows host API key, or ``None`` when unset or invalid.
    """
    value = config_value(config, "audio_api")
    if not isinstance(value, str):
        return None

    normalized = value.strip().casefold()
    if normalized in WINDOWS_AUDIO_HOSTAPIS:
        return cast(AudioHostApi, normalized)
    return None


def format_audio_device_name(
    info: Mapping[str, AudioDeviceInfoValue],
    hostapis: Optional[list[Mapping[str, AudioDeviceInfoValue]]] = None,
) -> str:
    """Format one runtime-facing audio device label.

    Args:
        info: Sounddevice information for the resolved device.
        hostapis: Optional host API list used to append the host API label on Windows.

    Returns:
        str: The formatted device label.
    """
    name = str(info.get("name", ""))
    hostapi_name = _hostapi_name(info, hostapis)
    if os.name == "nt" and hostapi_name:
        return f"{name}, {hostapi_name}"
    return name


def _hostapi_name(
    info: Mapping[str, AudioDeviceInfoValue],
    hostapis: Optional[list[Mapping[str, AudioDeviceInfoValue]]] = None,
) -> Optional[str]:
    """Resolve one host API display name from sounddevice info."""
    if hostapis is None:
        # noinspection PyBroadException
        try:
            import sounddevice as sd

            queried = sd.query_hostapis()
        except Exception:
            return None
        if not isinstance(queried, Sequence) or isinstance(queried, (str, bytes)):
            return None
        hostapis = list(queried)

    hostapi_index = info.get("hostapi")
    if not isinstance(hostapi_index, int):
        return None
    if hostapi_index < 0 or hostapi_index >= len(hostapis):
        return None
    return str(hostapis[hostapi_index].get("name", ""))


def _parse_audio_device_selector(
    configured: str,
    configured_hostapi: AudioHostApi,
) -> tuple[str, AudioHostApi]:
    """Split a configured device selector into name and optional host API."""
    if "," not in configured:
        return configured, configured_hostapi

    device_name, suffix = configured.rsplit(",", 1)
    normalized_suffix = suffix.strip().casefold()
    for hostapi_key, hostapi_name in WINDOWS_AUDIO_HOSTAPIS.items():
        if normalized_suffix in {hostapi_key, hostapi_name.casefold()}:
            return device_name.strip(), cast(AudioHostApi, hostapi_key)
    return configured, configured_hostapi


def _find_matching_device_index(
    all_devices: AudioDeviceQueryResult,
    configured_name: str,
    channel_key: str,
    configured_hostapi: AudioHostApi,
    hostapis: Optional[list[Mapping[str, AudioDeviceInfoValue]]] = None,
) -> Optional[int]:
    """Return one exact device index when the configured selector identifies a single device."""
    if isinstance(all_devices, Mapping):
        if (
            configured_name.casefold()
            not in str(all_devices.get("name", "")).casefold()
        ):
            return None
        if int(all_devices.get(channel_key, 0)) <= 0:
            return None
        hostapi_name = _hostapi_name(all_devices, hostapis)
        if (
            configured_hostapi is not None
            and hostapi_name != WINDOWS_AUDIO_HOSTAPIS[configured_hostapi]
        ):
            return None
        return 0

    if not isinstance(all_devices, Sequence) or isinstance(all_devices, (str, bytes)):
        return None

    matches: list[int] = []
    for index, info in enumerate(all_devices):
        if configured_name.casefold() not in str(info.get("name", "")).casefold():
            continue
        if int(info.get(channel_key, 0)) <= 0:
            continue
        hostapi_name = _hostapi_name(info, hostapis)
        if (
            configured_hostapi is not None
            and hostapi_name != WINDOWS_AUDIO_HOSTAPIS[configured_hostapi]
        ):
            continue
        matches.append(index)

    if len(matches) == 1:
        return matches[0]
    return None


def resolve_audio_device(
    config: Optional[Mapping[str, JSONSerializable]],
    key: str,
    direction: AudioDeviceDirection,
) -> AudioDeviceConfig:
    """Resolve one configured audio device into an exact PortAudio selector.

    Args:
        config: Configuration mapping that may declare one device selector.
        key: Config key to resolve from the mapping.
        direction: Whether the selector is for input or output audio.

    Returns:
        AudioDeviceConfig: Exact selector data suitable for PortAudio lookup.
    """
    resolved, _device_info = resolve_audio_device_with_info(config, key, direction)
    return resolved


def resolve_audio_device_with_info(
    config: Optional[Mapping[str, JSONSerializable]],
    key: str,
    direction: AudioDeviceDirection,
) -> tuple[AudioDeviceConfig, Optional[Mapping[str, AudioDeviceInfoValue]]]:
    """Resolve one configured audio device into an exact PortAudio selector.

    Args:
        config: Loaded configuration dictionary, or ``None``.
        key: Configuration key containing the device name or index.
        direction: Whether the device must support ``"input"`` or ``"output"``.

    Returns:
        tuple[AudioDeviceConfig, Optional[Mapping[str, AudioDeviceInfoValue]]]: The resolved selector and optional
        direct device info.

    Raises:
        ValueError: The configured device name matches multiple devices.
    """
    configured = config_audio_device(config, key)
    if configured is None or isinstance(configured, int):
        return configured, None

    configured_hostapi = config_audio_api(config) if os.name == "nt" else None
    configured_name, configured_hostapi = _parse_audio_device_selector(
        configured,
        configured_hostapi,
    )

    channel_key = (
        "max_input_channels" if direction == "input" else "max_output_channels"
    )
    query_kind = "input" if direction == "input" else "output"
    sd = None
    try:
        import sounddevice as sd

        direct_info = sd.query_devices(device=configured_name, kind=query_kind)
    except ValueError:
        # noinspection PyUnusedLocal
        direct_info = None
    except ImportError:
        sd = None
    else:
        if (
            isinstance(direct_info, Mapping)
            and int(direct_info.get(channel_key, 0)) > 0
            and (
                configured_hostapi is None
                or _hostapi_name(direct_info)
                == WINDOWS_AUDIO_HOSTAPIS[configured_hostapi]
            )
        ):
            all_devices = sd.query_devices()
            resolved_index = _find_matching_device_index(
                all_devices,
                configured_name,
                channel_key,
                configured_hostapi,
                hostapis=(
                    sd.query_hostapis() if configured_hostapi is not None else None
                ),
            )
            if resolved_index is not None:
                return resolved_index, direct_info

            # already got device
            return configured_name, direct_info

    if sd is None:
        return configured_name, None

    hostapis = sd.query_hostapis()
    matches: list[tuple[int, str]] = []
    all_devices = sd.query_devices()

    if isinstance(all_devices, Mapping):
        name = str(all_devices.get("name", ""))
        if (
            configured_name.casefold() in name.casefold()
            and int(all_devices.get(channel_key, 0)) > 0
        ):
            hostapi_name = _hostapi_name(
                all_devices,
                list(hostapis)
                if isinstance(hostapis, Sequence)
                and not isinstance(hostapis, (str, bytes))
                else None,
            )
            if (
                configured_hostapi is None
                or hostapi_name == WINDOWS_AUDIO_HOSTAPIS[configured_hostapi]
            ):
                return configured_name, all_devices
        return configured_name, None

    for index, info in enumerate(all_devices):
        if configured_name.casefold() not in str(info["name"]).casefold():
            continue
        if int(info.get(channel_key, 0)) <= 0:
            continue
        hostapi_name = _hostapi_name(
            info,
            list(hostapis)
            if isinstance(hostapis, Sequence) and not isinstance(hostapis, (str, bytes))
            else None,
        )
        if hostapi_name is None:
            continue
        if (
            configured_hostapi is not None
            and hostapi_name != WINDOWS_AUDIO_HOSTAPIS[configured_hostapi]
        ):
            continue
        matches.append((index, f"[{index}] {info['name']}, {hostapi_name}"))

    if len(matches) == 1:
        return matches[0][0], None

    if len(matches) > 1:
        matches_text = "\n".join(f"- {label}" for _, label in matches)
        raise ValueError(
            "\n".join(
                (
                    f"the specified {query_kind} device name has multiple matches for '{configured_name}':",
                    matches_text,
                    f"please specify one of the above devices, then restart {APP_NAME}",
                )
            )
        )

    return configured_name, None


def merge_missing_defaults(
    config: Optional[Mapping[str, JSONSerializable]],
    defaults: Mapping[str, JSONSerializable],
) -> tuple[Config, bool]:
    """Synchronize a user configuration with the current default schema.

    Args:
        config: Loaded user configuration, or ``None`` for an empty config.
        defaults: Default configuration fields to merge into ``config``.

    Returns:
        tuple[Config, bool]: The merged configuration and whether it changed.
    """
    source_config = config
    migrated_discord_presence = False
    migrated_qwen3_option = False
    default_rpc = defaults.get("rpc")
    if (
        config is not None
        and "discord_presence" in config
        and isinstance(default_rpc, dict)
    ):
        source_values = dict(config)
        legacy_value = source_values.pop("discord_presence")
        raw_rpc_options = source_values.get("rpc")
        rpc_options = dict(raw_rpc_options) if isinstance(raw_rpc_options, dict) else {}
        rpc_options.setdefault("enabled", legacy_value)
        source_values["rpc"] = rpc_options
        source_config = source_values
        migrated_discord_presence = True

    default_backend_options = defaults.get("backend_options")
    default_qwen3_options = (
        default_backend_options.get("qwen3")
        if isinstance(default_backend_options, dict)
        else None
    )
    if (
        source_config is not None
        and "qwen3_x_vector_only" in source_config
        and isinstance(default_qwen3_options, dict)
        and "x_vector_only" in default_qwen3_options
    ):
        source_values = dict(source_config)
        legacy_value = source_values.pop("qwen3_x_vector_only")
        raw_backend_options = source_values.get("backend_options")
        backend_options = (
            dict(raw_backend_options) if isinstance(raw_backend_options, dict) else {}
        )
        raw_qwen3_options = backend_options.get("qwen3")
        qwen3_options = (
            dict(raw_qwen3_options) if isinstance(raw_qwen3_options, dict) else {}
        )
        qwen3_options.setdefault("x_vector_only", legacy_value)
        backend_options["qwen3"] = qwen3_options
        source_values["backend_options"] = backend_options
        source_config = source_values
        migrated_qwen3_option = True

    merged: Config = {}
    changed = migrated_discord_presence or migrated_qwen3_option

    if source_config is not None:
        for key, current_value in source_config.items():
            if key not in defaults:
                changed = True
                continue

            migrated_api_access = False
            default_value = defaults[key]
            if (
                key == "api"
                and isinstance(current_value, dict)
                and isinstance(default_value, dict)
                and "access" in default_value
                and "access" not in current_value
                and "host" in current_value
            ):
                current_api = deepcopy(current_value)
                legacy_host = str(current_api.pop("host")).strip().casefold()
                current_api["access"] = (
                    "same_machine"
                    if legacy_host in {"", "localhost", "127.0.0.1", "::1"}
                    else "same_network"
                )
                current_value = current_api
                migrated_api_access = True

            merged[key] = deepcopy(current_value)
            if migrated_api_access:
                changed = True

    ordered: Config = {}
    for key, default_value in defaults.items():
        if key not in merged:
            ordered[key] = deepcopy(default_value)
            changed = True
            continue

        current_value = merged[key]
        if isinstance(current_value, dict) and isinstance(default_value, dict):
            nested, nested_changed = merge_missing_defaults(
                current_value,
                default_value,
            )
            if nested_changed:
                changed = True
            ordered[key] = nested
        else:
            ordered[key] = current_value

    if list(merged) != list(ordered):
        changed = True

    return ordered, changed
