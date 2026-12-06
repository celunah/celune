# SPDX-License-Identifier: Apache-2.0
"""Tests for API task event streaming and cancellation."""

import asyncio
import threading
import time
from unittest import mock
from types import SimpleNamespace
from collections.abc import Iterator
from typing import Literal, Optional, cast

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from celune import api
from celune.server import jobs
from celune.celune import Celune
from celune.typing.api import TaskStatus, TaskEventName


class TestApiTaskWebSocket:
    """Verify task event history, live subscriptions, and cancellation routing."""

    @pytest.fixture(autouse=True)
    def _pytest_setup_and_teardown(self) -> Iterator[None]:
        """Reset the in-memory API task registry before each test."""
        api.server_session.speech_jobs.clear()
        api.server_session.active_speech_task_id = None
        api.server_session.auth_token = None
        yield
        api.server_session.speech_jobs.clear()
        api.server_session.active_speech_task_id = None

    @staticmethod
    def _job(job_id: str = "task-1") -> str:
        """Expire old jobs and register one running speech task fixture."""
        session = api.server_session
        with session.speech_jobs_lock:
            jobs.delete_expired_speech_jobs(time.time(), session)
            session.speech_jobs[job_id] = api.SpeechJob(
                status="running",
                created_at=0.0,
            )
        return job_id

    @staticmethod
    def _publish(
        job_id: str,
        event: TaskEventName,
        status: TaskStatus,
        *,
        message: Optional[str] = None,
        current: Optional[float] = None,
        total: Optional[float] = None,
    ) -> None:
        """Publish one typed task event fixture."""
        jobs.publish_task_event(
            job_id,
            api.TaskEvent(
                task_id=job_id,
                event=event,
                status=status,
                message=message,
                current=current,
                total=total,
            ),
        )

    def test_websocket_replays_events_in_order_and_closes_after_completion(
        self,
    ) -> None:
        """Verify retained task events arrive in order through one WebSocket."""
        job_id = self._job()
        self._publish(job_id, "started", "running")
        self._publish(job_id, "progress", "running", current=1.0, total=2.0)
        self._publish(job_id, "log", "running", message="Generating")
        jobs.update_speech_job(job_id, status="completed")
        self._publish(job_id, "completed", "completed")

        with (
            TestClient(api.api) as client,
            client.websocket_connect(f"/v1/ws/tasks/{job_id}") as websocket,
        ):
            events = [websocket.receive_json() for _ in range(4)]
            assert [event["event"] for event in events] == [
                "started",
                "progress",
                "log",
                "completed",
            ]
            assert all(event["task_id"] == job_id for event in events)
            with pytest.raises(WebSocketDisconnect):
                websocket.receive_json()

    def test_subscription_receives_thread_published_events_without_to_thread(
        self,
    ) -> None:
        """Verify cross-thread event publication wakes a native async waiter."""

        async def receive_event() -> None:
            subscription = api.TaskSubscription(asyncio.get_running_loop())
            event = api.TaskEvent(
                task_id="task-1",
                event="progress",
                status="running",
            )
            waiter = asyncio.create_task(subscription.next_event())
            await asyncio.sleep(0)

            publisher = threading.Thread(
                target=subscription.put,
                args=(event,),
            )
            publisher.start()
            publisher.join()

            with mock.patch(
                "celune.api.asyncio.to_thread",
                side_effect=AssertionError("subscription must use asyncio.Queue"),
            ):
                assert await asyncio.wait_for(waiter, timeout=1.0) == event

        asyncio.run(receive_event())

    def test_subscription_queue_drops_old_events_at_its_capacity(self) -> None:
        """Bound slow-client event memory while retaining the newest task state."""

        async def verify_queue_bound() -> None:
            with mock.patch(
                "celune.dataclasses.server.MAX_TASK_SUBSCRIPTION_EVENTS", 2
            ):
                subscription = api.TaskSubscription(asyncio.get_running_loop())
                for index in range(3):
                    subscription.put(
                        api.TaskEvent(
                            task_id="task-1",
                            event="progress",
                            status="running",
                            current=float(index),
                        )
                    )
                await asyncio.sleep(0)

                assert subscription.events.qsize() == 2
                assert (await subscription.next_event()).current == 1.0
                assert (await subscription.next_event()).current == 2.0

        asyncio.run(verify_queue_bound())

    def test_cross_thread_publication_bounds_pending_loop_callbacks(self) -> None:
        """Bound worker-thread bursts before they enter the event-loop queue."""

        async def verify_pending_bound() -> None:
            with mock.patch(
                "celune.dataclasses.server.MAX_TASK_SUBSCRIPTION_EVENTS", 2
            ):
                subscription = api.TaskSubscription(asyncio.get_running_loop())

                def publish_events() -> None:
                    for index in range(1000):
                        subscription.put(
                            api.TaskEvent(
                                task_id="task-1",
                                event="progress",
                                status="running",
                                current=float(index),
                            )
                        )

                worker = threading.Thread(target=publish_events)
                worker.start()
                worker.join()
                assert len(subscription.pending_events) == 2
                assert subscription.drain_scheduled

                await asyncio.sleep(0)

                assert subscription.events.qsize() == 2
                assert (await subscription.next_event()).current == 998.0
                assert (await subscription.next_event()).current == 999.0

        asyncio.run(verify_pending_bound())

    def test_subscription_count_is_bounded_per_job(self) -> None:
        """Reject additional subscriptions once a task reaches its listener limit."""

        async def verify_subscription_bound() -> None:
            job_id = self._job()
            with mock.patch("celune.server.jobs.MAX_TASK_SUBSCRIPTIONS_PER_JOB", 1):
                first = jobs.subscribe_to_speech_job(job_id)
                with pytest.raises(api.TaskSubscriptionLimitExceeded):
                    jobs.subscribe_to_speech_job(job_id)

            assert first is not None
            jobs.unsubscribe_from_speech_job(job_id, first)

        asyncio.run(verify_subscription_bound())

    def test_subscription_close_wakes_native_async_waiter(self) -> None:
        """Verify closing a subscription releases a pending async event wait."""

        async def wait_for_close() -> None:
            subscription = api.TaskSubscription(asyncio.get_running_loop())
            waiter = asyncio.create_task(subscription.next_event())
            await asyncio.sleep(0)

            subscription.close()

            with pytest.raises(api.TaskSubscriptionClosed):
                await asyncio.wait_for(waiter, timeout=1.0)

        asyncio.run(wait_for_close())

    def test_client_can_connect_after_task_started(self) -> None:
        """Verify late subscribers receive the retained start event before live events."""
        job_id = self._job()
        self._publish(job_id, "started", "running")

        with (
            TestClient(api.api) as client,
            client.websocket_connect(f"/v1/ws/tasks/{job_id}") as websocket,
        ):
            assert websocket.receive_json()["event"] == "started"
            jobs.update_speech_job(job_id, status="failed", error="hidden")
            jobs.publish_task_event(
                job_id,
                api.TaskEvent(
                    task_id=job_id,
                    event="failed",
                    status="failed",
                    error="generation_failed",
                ),
            )
            failed = websocket.receive_json()

        assert failed["event"] == "failed"
        assert "hidden" not in failed.values()

    def test_client_disconnect_does_not_cancel_underlying_task(self) -> None:
        """Verify closing a subscription leaves Core task state untouched."""
        job_id = self._job()
        self._publish(job_id, "started", "running")

        with (
            TestClient(api.api) as client,
            client.websocket_connect(f"/v1/ws/tasks/{job_id}") as websocket,
        ):
            websocket.receive_json()

        assert api.server_session.speech_jobs[job_id].status == "running"
        assert api.server_session.speech_jobs[job_id].subscriptions == []

    def test_websocket_streams_failure_and_cancellation_terminal_events(self) -> None:
        """Verify failed and canceled tasks use typed terminal event names."""
        terminals: tuple[Literal["failed", "cancelled"], ...] = (
            "failed",
            "cancelled",
        )
        for index, terminal in enumerate(terminals, start=1):
            job_id = self._job(f"task-{index}")
            self._publish(job_id, "started", "running")
            jobs.update_speech_job(job_id, status=terminal)
            self._publish(job_id, terminal, terminal)

            with (
                TestClient(api.api) as client,
                client.websocket_connect(f"/v1/ws/tasks/{job_id}") as websocket,
            ):
                assert websocket.receive_json()["event"] == "started"
                assert websocket.receive_json()["event"] == terminal

    def test_http_cancellation_calls_core_and_publishes_cancelled(self) -> None:
        """Verify explicit HTTP cancellation delegates to the Core cancellation method."""
        job_id = self._job()
        self._publish(job_id, "started", "running")
        api.server_session.active_speech_task_id = job_id
        calls: list[str] = []

        async def force_stop_speech_request_async(request_id: str) -> bool:
            calls.append(request_id)
            return True

        previous_celune = api.server_session.bound_celune
        api.server_session.bound_celune = cast(
            Celune,
            SimpleNamespace(
                force_stop_speech_request_async=force_stop_speech_request_async,
            ),
        )
        try:
            response = asyncio.run(api.cancel_speech_job(job_id))
        finally:
            api.server_session.bound_celune = previous_celune

        assert calls == [job_id]
        assert isinstance(response, api.TaskCancelResponse)
        assert api.server_session.speech_jobs[job_id].status == "cancelled"
        assert api.server_session.speech_jobs[job_id].events[-1].event == "cancelled"
