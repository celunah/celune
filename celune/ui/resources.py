# SPDX-License-Identifier: Apache-2.0
"""Resource footer data for the Textual UI."""

from __future__ import annotations

import time
import shutil
import asyncio
import datetime
import tempfile
import contextlib
import subprocess
from typing import TYPE_CHECKING, Optional

import torch
import psutil

from ..i18n import string
from ..config import PERSONA_VOICE_INPUT_MODE_WAKE_SESSION, persona_voice_input_mode
from ..persona.impl import persona_talkback_enabled
from ..utils import lunar_info, lunar_phase, celune_day_status

if TYPE_CHECKING:
    from ..celune import Celune

_NVIDIA_SMI: Optional[str] = shutil.which("nvidia-smi")
_NVIDIA_SMI_TASKS: dict[
    asyncio.AbstractEventLoop,
    asyncio.Task[None],
] = {}
_NVIDIA_SMI_USAGE: Optional[int] = None
NVIDIA_SMI_TIMEOUT_SECONDS = 2.0
NVIDIA_SMI_POLL_INTERVAL_SECONDS = 1.0
FOOTER_ROTATE_SECONDS = 2.06
RESOURCE_PAGE_CACHE_SECONDS = 0.25
_RESOURCE_PAGE_CACHE: Optional[
    tuple[
        tuple[
            int,
            Optional[str],
            Optional[int],
            str,
            bool,
            bool,
            str,
            bool,
            Optional[str],
            str,
        ],
        float,
        tuple[str, ...],
    ]
] = None


def format_vram() -> str:
    """Return available CUDA memory in a compact display format.

    Returns:
        str: The formatted CUDA memory usage.
    """
    if not torch.cuda.is_available():
        return string("ui.footer_vram_unavailable")

    try:
        device = torch.cuda.current_device()
        avail, total = torch.cuda.mem_get_info(device)
    except (AssertionError, RuntimeError, ValueError):
        return string("ui.footer_vram_error")

    return string(
        "ui.footer_vram_available",
        available=f"{avail / 1024**3:.2f}",
        total=f"{total / 1024**3:.2f}",
    )


async def _query_gpu_usage() -> Optional[int]:
    """Read one GPU sample without blocking or creating asyncio pipe transports."""
    if not _NVIDIA_SMI:
        return None

    process: Optional[asyncio.subprocess.Process] = None
    try:
        with tempfile.TemporaryFile(mode="w+b") as output:
            process = await asyncio.create_subprocess_exec(
                _NVIDIA_SMI,
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                stdout=output,
                stderr=subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(
                    process.wait(),
                    timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
                return None
            if process.returncode != 0:
                return None
            output.seek(0)
            first_line = output.read().decode(errors="replace").strip().splitlines()[:1]
    except asyncio.CancelledError:
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
        raise
    except (OSError, ValueError, subprocess.SubprocessError):
        return None

    if not first_line:
        return None
    try:
        return int(first_line[0].strip())
    except ValueError:
        return None


async def _update_gpu_usage() -> None:
    """Update the cached GPU utilization from the current event loop."""
    global _NVIDIA_SMI_USAGE
    _NVIDIA_SMI_USAGE = await _query_gpu_usage()


async def _gpu_usage_worker() -> None:
    """Continuously sample GPU utilization without blocking the event loop."""
    while True:
        await _update_gpu_usage()
        await asyncio.sleep(NVIDIA_SMI_POLL_INTERVAL_SECONDS)


def start_gpu_usage_worker() -> None:
    """Start one native async GPU sampler on the current event loop."""
    if not _NVIDIA_SMI:
        return

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return

    current = _NVIDIA_SMI_TASKS.get(loop)
    if current is not None and not current.done():
        return

    task = loop.create_task(_gpu_usage_worker(), name="celune-nvidia-smi")
    _NVIDIA_SMI_TASKS[loop] = task

    def clear_task(completed: asyncio.Task[None]) -> None:
        """Forget one completed sampler and consume unexpected task errors."""
        if _NVIDIA_SMI_TASKS.get(loop) is completed:
            _NVIDIA_SMI_TASKS.pop(loop, None)
        with contextlib.suppress(asyncio.CancelledError):
            completed.exception()

    task.add_done_callback(clear_task)


async def stop_gpu_usage_worker() -> None:
    """Cancel and await the native async GPU sampler on the current event loop."""
    loop = asyncio.get_running_loop()
    task = _NVIDIA_SMI_TASKS.pop(loop, None)
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def gpu_usage() -> Optional[int]:
    """Return the latest cached GPU utilization sample.

    The owning UI or API event loop starts the native async sampler with
    :func:`start_gpu_usage_worker`.

    Returns:
        Optional[int]: The GPU utilization, or ``None`` if unavailable.
    """
    if not _NVIDIA_SMI:
        return None
    return _NVIDIA_SMI_USAGE


def format_usage() -> str:
    """Return CPU/GPU utilization in a compact display format.

    Returns:
        str: The formatted CPU/GPU utilization.
    """
    cpu = psutil.cpu_percent(interval=None)
    gpu = gpu_usage()
    gpu_text = f"{gpu}%" if gpu is not None else "N/A"
    return string("ui.footer_usage", cpu=f"{cpu:.0f}", gpu=gpu_text)


def prime_usage() -> None:
    """Prime psutil CPU sampling for later footer updates."""
    psutil.cpu_percent(interval=None)


def format_seed(celune: Celune) -> str:
    """Return the current backend seed when Celune exposes one.

    Args:
        celune: The instance of Celune to get the generation seed from.

    Returns:
        str: The formatted seed for UI displays.
    """
    seed = getattr(celune.backend or celune.right_backend, "current_seed", None)
    if seed is None:
        return string("ui.footer_seed_unavailable")
    return string("ui.footer_seed", seed=seed)


def _localized_lunar_phase(phase: float) -> str:
    """Return the localized display label for a lunar phase."""
    labels = {
        "new moon": string("ui.footer_lunar_phase_new_moon"),
        "waxing crescent": string("ui.footer_lunar_phase_waxing_crescent"),
        "first quarter": string("ui.footer_lunar_phase_first_quarter"),
        "waxing gibbous": string("ui.footer_lunar_phase_waxing_gibbous"),
        "full moon": string("ui.footer_lunar_phase_full_moon"),
        "waning gibbous": string("ui.footer_lunar_phase_waning_gibbous"),
        "last quarter": string("ui.footer_lunar_phase_last_quarter"),
        "waning crescent": string("ui.footer_lunar_phase_waning_crescent"),
    }
    return labels[lunar_phase(phase)]


def resource_pages(celune: Celune, theme_name: Optional[str] = None) -> tuple[str, ...]:
    """Return resource footer pages in their display order.

    Args:
        celune: The instance of Celune to get relevant data from.
        theme_name: The current theme name.

    Returns:
        tuple[str, ...]: A variable amount of resource pages formatted as text.
    """
    global _RESOURCE_PAGE_CACHE

    backend = celune.backend or celune.right_backend
    raw_current_seed = getattr(backend, "current_seed", None)
    current_seed = raw_current_seed if isinstance(raw_current_seed, int) else None
    raw_input_mode = getattr(celune, "input_mode", "text_to_speech")
    input_mode = raw_input_mode if isinstance(raw_input_mode, str) else "text_to_speech"
    persona_ready = getattr(
        celune,
        "persona_ready",
        getattr(celune, "vision", None) is not None,
    )
    tutorial = getattr(celune, "is_in_tutorial", False)
    voice_input_mode = persona_voice_input_mode(celune.config)
    voice_session_active = getattr(celune, "voice_session_active", False)
    raw_current_character = getattr(celune, "current_character", None)
    current_character = (
        raw_current_character if isinstance(raw_current_character, str) else None
    )
    raw_configured_theme = celune.config.get("theme", "dark")
    configured_theme = (
        raw_configured_theme if isinstance(raw_configured_theme, str) else "dark"
    )
    now_monotonic = time.monotonic()
    cache_key = (
        id(celune),
        theme_name,
        current_seed,
        input_mode,
        persona_ready,
        tutorial,
        voice_input_mode,
        voice_session_active,
        current_character,
        configured_theme,
    )
    cached = _RESOURCE_PAGE_CACHE
    if (
        cached is not None
        and cached[0] == cache_key
        and now_monotonic - cached[1] < RESOURCE_PAGE_CACHE_SECONDS
    ):
        return cached[2]

    pages = [format_vram(), format_usage()]

    if current_seed is not None:
        pages.append(format_seed(celune))

    now = datetime.datetime.now(datetime.UTC)
    phase, _, days = lunar_info(now)

    pages.append(now.strftime(string("ui.footer_date_format")))
    pages.append(celune_day_status(now))
    phase_name = lunar_phase(phase)
    pages.append(_localized_lunar_phase(phase))
    if phase_name != "full moon":
        countdown_key = (
            "ui.full_moon_countdown_one"
            if int(days) == 1
            else "ui.full_moon_countdown_other"
        )
        pages.append(string(countdown_key, days=int(days)))

    pages.append(string("ui.footer_help_command"))
    if current_character is not None:
        pages.append(string("ui.footer_active_character", character=current_character))

    if voice_session_active:
        pages.append(string("ui.footer_voice_session_stop"))
    elif input_mode == "voice_conversion":
        pages.append(string("ui.footer_toggle_recording"))
    elif (
        getattr(celune, "persona_ready", getattr(celune, "vision", None) is not None)
        and persona_ready
        and persona_talkback_enabled(celune.config)
    ):
        if voice_input_mode == PERSONA_VOICE_INPUT_MODE_WAKE_SESSION:
            pages.append(string("ui.footer_voice_session_start"))
        else:
            pages.append(string("ui.footer_voice_input"))

    active_theme = theme_name
    enter_action = "skip" if tutorial else "say"

    if active_theme is None:
        active_theme = "celune_light" if configured_theme == "light" else "celune"

    if active_theme == "celune_april_fools":
        pages.append(string("ui.footer_shortcuts_no_theme", enter_action=enter_action))
    else:
        other_theme_key = (
            "ui.footer_theme_light"
            if active_theme == "celune"
            else "ui.footer_theme_dark"
        )
        pages.append(
            string(
                "ui.footer_shortcuts",
                theme=string(other_theme_key),
                enter_action=enter_action,
            )
        )

    result = tuple(pages)
    _RESOURCE_PAGE_CACHE = (cache_key, now_monotonic, result)
    return result
