import os
from typing import Any

from azure.servicebus import ServiceBusMessage
from azure.servicebus.aio import ServiceBusClient
from dotenv import load_dotenv

from src.db.session import AsyncSessionLocal
from src.messaging.consumer import BrokerMessage, MatchSessionWorker

load_dotenv()


class AzureServiceBusSessionAdapter:
    """Bridges azure.servicebus.aio.ServiceBusReceiver to SessionReceiverProtocol."""

    def __init__(self, sdk_receiver: Any) -> None:
        self._rx = sdk_receiver
        self._raw_by_id: dict[str, Any] = {}

    async def receive_messages(self, max_message_count: int, max_wait_time: float) -> list[BrokerMessage]:
        raw_msgs = await self._rx.receive_messages(
            max_message_count=max_message_count, max_wait_time=max_wait_time
        )
        wrapped: list[BrokerMessage] = []
        for raw in raw_msgs:
            msg_id = str(raw.message_id)
            self._raw_by_id[msg_id] = raw
            wrapped.append(
                BrokerMessage(
                    message_id=msg_id,
                    session_id=str(raw.session_id),
                    body="".join(chunk.decode("utf-8") for chunk in raw.body),
                    delivery_count=int(raw.delivery_count or 1),
                )
            )
        return wrapped

    async def complete_message(self, message: BrokerMessage) -> None:
        await self._rx.complete_message(self._raw_by_id.pop(message.message_id))

    async def dead_letter_message(
        self, message: BrokerMessage, reason: str, error_description: str
    ) -> None:
        await self._rx.dead_letter_message(
            self._raw_by_id.pop(message.message_id),
            reason=reason,
            error_description=error_description,
        )

    async def abandon_message(self, message: BrokerMessage) -> None:
        await self._rx.abandon_message(self._raw_by_id.pop(message.message_id))


async def run_live_session_worker(session_id: str) -> dict[str, int]:
    conn_str = os.environ["AZURE_SERVICEBUS_CONNECTION_STRING"]
    queue_name = os.getenv("AZURE_SERVICEBUS_QUEUE_NAME", "match-events-fifo")
    worker = MatchSessionWorker(AsyncSessionLocal)

    async with (
        ServiceBusClient.from_connection_string(conn_str) as client,
        client.get_queue_receiver(
            queue_name=queue_name, session_id=session_id, max_wait_time=5
        ) as receiver,
    ):
        adapter = AzureServiceBusSessionAdapter(receiver)
        return await worker.drain_session(adapter)


async def publish_match_event(event_json: str, match_id: str, event_id: str) -> None:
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
        )
        await sender.send_messages(msg)
