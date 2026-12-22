# SPDX-License-Identifier: Apache-2.0
"""Speech job state and event subscriptions shared by API transports."""

from __future__ import annotations

import time
import asyncio
import contextlib
from typing import Optional, Literal

from pydantic import BaseModel

from ..audio.encoding import audio_bytes
from ..utils import format_error_message
from ..typing.pipeline import SpeechStreamQueue
from .session import ServerSession, server_session
from ..events.bus import runtime_event_bus
from .constants import (
    MAX_RETAINED_SPEECH_JOBS,
    MAX_RETAINED_SPEECH_JOB_AUDIO_BYTES,
    MAX_TASK_SUBSCRIPTIONS_PER_JOB,
)

from ..i18n import string
from ..constants import APP_NAME
from ..exceptions import TaskSubscriptionLimitExceeded
from ..dataclasses.server import SpeechJob, TaskSubscription
from ..typing.api import TaskStatus, TaskEventName
from ..typing.common import JSONSerializable

__all__ = (
    "SpeechJob",
    "TaskEvent",
    "TaskSubscription",
    "TaskSubscriptionLimitExceeded",
    "collect_speech_job",
    "delete_expired_speech_jobs",
    "forget_speech_job",
    "publish_active_task_log",
    "publish_active_task_progress",
    "publish_runtime_task_event",
    "publish_task_event",
    "publish_task_progress",
    "set_active_speech_task",
    "speech_job_snapshot",
    "subscribe_to_speech_job",
    "task_event_status",
    "task_status",
    "unsubscribe_from_speech_job",
    "update_speech_job",
)


class TaskEvent(BaseModel):
    """Typed event mirrored to clients watching one API task."""

    task_id: str
    event: TaskEventName
    status: TaskStatus
    message: Optional[str] = None
    severity: Optional[str] = None
    current: Optional[float] = None
    total: Optional[float] = None
    location: Optional[str] = None
    error: Optional[str] = None


def delete_expired_speech_jobs(
    now: float,
    session: ServerSession = server_session,
) -> None:
    """Expire old jobs and evict terminal history beyond its memory bounds."""
    terminal_statuses = {"completed", "failed", "cancelled"}
    expired_ids = [
        job_id
        for job_id, job in session.speech_jobs.items()
        if (
            job.status in terminal_statuses
            and now - (job.updated_at if job.updated_at is not None else job.created_at)
            > session.speech_job_ttl_seconds
        )
    ]
    for job_id in expired_ids:
        job = session.speech_jobs.pop(job_id, None)
        if job is not None:
            for subscription in job.subscriptions:
                subscription.close()
            job.subscriptions.clear()

    terminal_jobs = sorted(
        (
            job.updated_at if job.updated_at is not None else job.created_at,
            job_id,
        )
        for job_id, job in session.speech_jobs.items()
        if job.status in terminal_statuses
    )
    retained_audio_bytes = sum(
        len(job.audio)
        for job in session.speech_jobs.values()
        if job.status in terminal_statuses and job.audio is not None
    )
    for _, job_id in terminal_jobs:
        if (
            len(session.speech_jobs) <= MAX_RETAINED_SPEECH_JOBS
            and retained_audio_bytes <= MAX_RETAINED_SPEECH_JOB_AUDIO_BYTES
        ):
            break
        job = session.speech_jobs.pop(job_id, None)
        if job is not None:
            retained_audio_bytes -= len(job.audio) if job.audio is not None else 0
            for subscription in job.subscriptions:
                subscription.close()
            job.subscriptions.clear()


def forget_speech_job(
    job_id: str,
    session: ServerSession = server_session,
) -> None:
    """Remove one speech job that was rejected before it could be observed."""
    with session.speech_jobs_lock:
        job = session.speech_jobs.pop(job_id, None)
        if job is not None:
            for subscription in job.subscriptions:
                subscription.close()
            job.subscriptions.clear()


def update_speech_job(
    job_id: str,
    *,
    status: TaskStatus,
    audio: Optional[bytes] = None,
    error: Optional[str] = None,
    session: ServerSession = server_session,
) -> None:
    """Update one speech job if it still exists."""
    with session.speech_jobs_lock:
        job = session.speech_jobs.get(job_id)
        if job is None:
            return
        job.status = status
        job.updated_at = time.time()
        job.audio = audio
        job.error = error


def publish_runtime_task_event(event: TaskEvent) -> None:
    """Publish one speech-task transition to the unified runtime event bus."""
    data: dict[str, JSONSerializable] = {
        "task_id": event.task_id,
        "event": event.event,
        "status": event.status,
    }
    for key in ("message", "severity", "location", "error"):
        value = getattr(event, key)
        if value is not None:
            data[key] = value
    for key in ("current", "total"):
        value = getattr(event, key)
        if value is not None:
            data[key] = value
    runtime_event_bus.publish("task_event", data, source="api")


def publish_task_event(
    job_id: str,
    event: TaskEvent,
    session: ServerSession = server_session,
) -> None:
    """Append one task event and fan it out to current subscriptions."""
    with session.speech_jobs_lock:
        job = session.speech_jobs.get(job_id)
        if job is None:
            return
        job.events.append(event)
        subscriptions = tuple(job.subscriptions)

    publish_runtime_task_event(event)
    for subscription in subscriptions:
        subscription.put(event)


def task_status(
    job_id: str,
    session: ServerSession = server_session,
) -> Optional[TaskStatus]:
    """Return the current task status for API event association."""
    with session.speech_jobs_lock:
        job = session.speech_jobs.get(job_id)
        return None if job is None else job.status


def task_event_status(
    job_id: str,
    session: ServerSession = server_session,
) -> Optional[TaskStatus]:
    """Return a non-terminal task status suitable for callback events."""
    status = task_status(job_id, session)
    if status in {"completed", "failed", "cancelled"}:
        return None
    return status


def publish_task_progress(
    job_id: str,
    *,
    current: Optional[float] = None,
    total: Optional[float] = None,
    message: Optional[str] = None,
    session: ServerSession = server_session,
) -> None:
    """Publish a safe progress or status update for one task."""
    status = task_event_status(job_id, session)
    if status is None:
        return
    publish_task_event(
        job_id,
        TaskEvent(
            task_id=job_id,
            event="progress",
            status=status,
            current=current,
            total=total,
            message=message,
        ),
        session,
    )


def publish_active_task_log(
    message: str,
    severity: str = "info",
    session: ServerSession = server_session,
) -> None:
    """Mirror one safe Core status callback into the active speech task."""
    task_id = session.active_speech_task_id
    if task_id is None or (severity != "error" and message.startswith("[")):
        return
    status = task_event_status(task_id, session)
    if status is None:
        return
    safe_message = (
        string("status.could_not_continue", app_name=APP_NAME)
        if severity == "error"
        else message
    )
    publish_task_event(
        task_id,
        TaskEvent(
            task_id=task_id,
            event="log",
            status=status,
            message=safe_message,
            severity=severity,
        ),
        session,
    )


def set_active_speech_task(
    task_id: Optional[str],
    session: ServerSession = server_session,
) -> None:
    """Set the API task receiving Core speech callbacks."""
    session.active_speech_task_id = task_id


def publish_active_task_progress(
    current: Optional[float],
    total: Optional[float],
    session: ServerSession = server_session,
) -> None:
    """Mirror one Core progress callback into the active speech task."""
    task_id = session.active_speech_task_id
    if task_id is not None:
        publish_task_progress(
            task_id,
            current=current,
            total=total,
            session=session,
        )


def collect_speech_job(
    job_id: str,
    chunks: SpeechStreamQueue,
    session: ServerSession = server_session,
    output_format: Literal["flac", "wav"] = "flac",
    speed: float = 1.0,
) -> None:
    """Consume a speech stream queue and store its final audio payload.

    Args:
        job_id: Identifier for the stored speech job.
        chunks: Generated audio chunks ending with a ``None`` sentinel.
        session: Server state that owns the job.
        output_format: Audio container used for the stored response.
        speed: Optional one-pass speed applied after all chunks are collected.
    """
    try:
        audio = b"".join(
            audio_bytes(
                chunks,
                on_chunk=lambda count: publish_task_progress(
                    job_id,
                    current=float(count),
                    session=session,
                ),
                output_format=output_format,
                speed=speed,
            )
        )
    except Exception as error:
        if task_status(job_id, session) == "cancelled":
            set_active_speech_task(None, session)
            return
        update_speech_job(
            job_id,
            status="failed",
            error=format_error_message(
                string("pipeline.gen_error"),
                error,
                getattr(session.bound_celune, "log_level", "info"),
            ),
            session=session,
        )
        publish_task_event(
            job_id,
            TaskEvent(
                task_id=job_id,
                event="failed",
                status="failed",
                error="generation_failed",
            ),
            session,
        )
        set_active_speech_task(None, session)
        return

    if task_status(job_id, session) == "cancelled":
        set_active_speech_task(None, session)
        return

    update_speech_job(job_id, status="completed", audio=audio, session=session)
    publish_task_event(
        job_id,
        TaskEvent(
            task_id=job_id,
            event="completed",
            status="completed",
            location=f"/v1/speak/jobs/{job_id}",
        ),
        session,
    )
    set_active_speech_task(None, session)


def subscribe_to_speech_job(
    job_id: str,
    session: ServerSession = server_session,
) -> Optional[TaskSubscription]:
    """Subscribe to one speech job and replay its retained event history."""
    subscription = TaskSubscription(loop=asyncio.get_running_loop())
    with session.speech_jobs_lock:
        job = session.speech_jobs.get(job_id)
        if job is None:
            return None
        if len(job.subscriptions) >= MAX_TASK_SUBSCRIPTIONS_PER_JOB:
            raise TaskSubscriptionLimitExceeded
        for event in job.events:
            subscription.put(event)
        job.subscriptions.append(subscription)
    return subscription


def unsubscribe_from_speech_job(
    job_id: str,
    subscription: TaskSubscription,
    session: ServerSession = server_session,
) -> None:
    """Detach one WebSocket subscription without changing task execution."""
    with session.speech_jobs_lock:
        job = session.speech_jobs.get(job_id)
        if job is not None:
            with contextlib.suppress(ValueError):
                job.subscriptions.remove(subscription)
    subscription.close()


def speech_job_snapshot(
    job_id: str,
    session: ServerSession = server_session,
) -> Optional[SpeechJob]:
    """Return a copy of one speech job for response handling."""
    with session.speech_jobs_lock:
        delete_expired_speech_jobs(time.time(), session)
        job = session.speech_jobs.get(job_id)
        if job is None:
            return None
        return SpeechJob(
            status=job.status,
            created_at=job.created_at,
            updated_at=job.updated_at,
            audio=job.audio,
            audio_format=job.audio_format,
            error=job.error,
        )
