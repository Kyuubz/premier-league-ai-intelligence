from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from azure.servicebus import NEXT_AVAILABLE_SESSION, ServiceBusMessage
from azure.servicebus.aio import AutoLockRenewer, ServiceBusClient
from azure.servicebus.exceptions import OperationTimeoutError
from dotenv import load_dotenv

from src.db.session import AsyncSessionLocal
from src.messaging.consumer import BrokerMessage, MatchSessionWorker

load_dotenv()

logger = logging.getLogger("tactical.worker")


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON for Azure Container Apps / Log Analytics."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("session_id", "message_id", "outcome", "queue_name", "completed", "dead_lettered", "abandoned"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_structured_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(StructuredJsonFormatter())
    root.handlers = [handler]


class AzureServiceBusSessionAdapter:
    """Bridges azure.servicebus.aio.ServiceBusReceiver to SessionReceiverProtocol."""

    def __init__(self, sdk_receiver: Any, lock_renewer: Any | None = None) -> None:
        self._rx = sdk_receiver
        self._lock_renewer = lock_renewer
        self._raw_by_id: dict[str, Any] = {}

    async def receive_messages(self, max_message_count: int, max_wait_time: float) -> list[BrokerMessage]:
        raw_msgs = await self._rx.receive_messages(
            max_message_count=max_message_count, max_wait_time=max_wait_time
        )
        wrapped: list[BrokerMessage] = []
        for raw in raw_msgs:
            if self._lock_renewer is not None:
                self._lock_renewer.register(self._rx, raw, max_lock_renewal_duration=300)
            msg_id = str(raw.message_id)
            self._raw_by_id[msg_id] = raw
            wrapped.append(
                BrokerMessage(
                    message_id=msg_id,
                    session_id=str(raw.session_id),
                    body="".join(chunk.decode("utf-8") for chunk in raw.body),
                    delivery_count=int(raw.delivery_count or 1),
                    application_properties=dict(getattr(raw, "application_properties", None) or {}),
                )
            )
        return wrapped

    async def complete_message(self, message: BrokerMessage) -> None:
        raw = self._raw_by_id[message.message_id]
        await self._rx.complete_message(raw)
        self._raw_by_id.pop(message.message_id, None)

    async def dead_letter_message(
        self, message: BrokerMessage, reason: str, error_description: str
    ) -> None:
        raw = self._raw_by_id[message.message_id]
        await self._rx.dead_letter_message(
            raw,
            reason=reason,
            error_description=error_description,
        )
        self._raw_by_id.pop(message.message_id, None)

    async def abandon_message(self, message: BrokerMessage) -> None:
        raw = self._raw_by_id[message.message_id]
        await self._rx.abandon_message(raw)
        self._raw_by_id.pop(message.message_id, None)


async def run_live_session_worker(
    session_id: str | Any = NEXT_AVAILABLE_SESSION,
    *,
    client: Any | None = None,
    session_factory: Any = AsyncSessionLocal,
    queue_name: str | None = None,
    max_wait_time: float = 5.0,
    lock_renewer_factory: Callable[[], Any] = AutoLockRenewer,
    summary_timeout_sec: float = 10.0,
) -> dict[str, int]:
    """Accepts a session (defaulting to NEXT_AVAILABLE_SESSION), renews locks, and drains available messages."""
    resolved_queue = queue_name or os.getenv("AZURE_SERVICEBUS_QUEUE_NAME", "match-events-fifo")
    worker = MatchSessionWorker(session_factory)

    async def _consume(sb_client: Any) -> dict[str, int]:
        try:
            async with (
                lock_renewer_factory() as renewer,
                sb_client.get_queue_receiver(
                    queue_name=resolved_queue,
                    session_id=session_id,
                    max_wait_time=max_wait_time,
                ) as receiver,
            ):
                session_obj = getattr(receiver, "session", None)
                if session_obj is not None:
                    renewer.register(receiver, session_obj, max_lock_renewal_duration=300)

                adapter = AzureServiceBusSessionAdapter(receiver, lock_renewer=renewer)
                counts = await worker.drain_session(adapter, batch_size=25, wait_time=1.0)
                active_session = getattr(session_obj, "session_id", str(session_id))
                logger.info(
                    "Drained Service Bus session",
                    extra={"session_id": active_session, "queue_name": resolved_queue, **counts},
                )
                return counts
        finally:
            try:
                await asyncio.wait_for(
                    worker.drain_summary_tasks(),
                    timeout=summary_timeout_sec,
                )
            except TimeoutError:
                logger.warning(
                    "Timed out draining best-effort summary tasks",
                    extra={"session_id": str(session_id), "queue_name": resolved_queue},
                )

    if client is not None:
        return await _consume(client)

    conn_str = os.environ["AZURE_SERVICEBUS_CONNECTION_STRING"]
    async with ServiceBusClient.from_connection_string(conn_str) as managed_client:
        return await _consume(managed_client)


async def run_worker_loop(
    stop_event: asyncio.Event | None = None,
    *,
    client: Any | None = None,
    session_factory: Any = AsyncSessionLocal,
    queue_name: str | None = None,
    max_wait_time: float = 5.0,
    lock_renewer_factory: Callable[[], Any] = AutoLockRenewer,
    summary_timeout_sec: float = 10.0,
) -> None:
    """Continuously accepts NEXT_AVAILABLE_SESSION until stop_event is triggered (SIGTERM/SIGINT)."""
    shutdown = stop_event or asyncio.Event()
    resolved_queue = queue_name or os.getenv("AZURE_SERVICEBUS_QUEUE_NAME", "match-events-fifo")
    logger.info("Starting Service Bus FIFO session worker loop", extra={"queue_name": resolved_queue})

    async def _loop(sb_client: Any) -> None:
        while not shutdown.is_set():
            try:
                await run_live_session_worker(
                    NEXT_AVAILABLE_SESSION,
                    client=sb_client,
                    session_factory=session_factory,
                    queue_name=resolved_queue,
                    max_wait_time=max_wait_time,
                    lock_renewer_factory=lock_renewer_factory,
                    summary_timeout_sec=summary_timeout_sec,
                )
            except OperationTimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Unexpected error in session worker loop; backing off 1s")
                await asyncio.sleep(1.0)

    if client is not None:
        await _loop(client)
    else:
        conn_str = os.environ["AZURE_SERVICEBUS_CONNECTION_STRING"]
        async with ServiceBusClient.from_connection_string(conn_str) as managed_client:
            await _loop(managed_client)

    logger.info("Service Bus FIFO session worker stopped cleanly", extra={"queue_name": resolved_queue})


async def publish_match_event(
    event_json: str,
    match_id: str,
    event_id: str,
    application_properties: dict[str, Any] | None = None,
) -> None:
    conn_str = os.environ["AZURE_SERVICEBUS_CONNECTION_STRING"]
    queue_name = os.getenv("AZURE_SERVICEBUS_QUEUE_NAME", "match-events-fifo")
    async with (
        ServiceBusClient.from_connection_string(conn_str) as client,
        client.get_queue_sender(queue_name=queue_name) as sender,
    ):
        msg = ServiceBusMessage(
            body=event_json,
            session_id=match_id,
            message_id=event_id,
            content_type="application/json",
            application_properties=application_properties,
        )
        await sender.send_messages(msg)


def main() -> None:
    configure_structured_logging()
    stop_event = asyncio.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received shutdown signal %s; draining current batch and exiting...", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    asyncio.run(run_worker_loop(stop_event))


if __name__ == "__main__":
    main()