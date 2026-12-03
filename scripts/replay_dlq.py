import argparse
import asyncio
import os
from collections.abc import Awaitable, Callable

from azure.servicebus import ServiceBusMessage, ServiceBusSubQueue
from azure.servicebus.aio import ServiceBusClient
from dotenv import load_dotenv

from src.messaging.consumer import BrokerMessage

load_dotenv()


async def replay_dead_letters(
    dlq_messages: list[BrokerMessage],
    republish_fn: Callable[[BrokerMessage], Awaitable[None]],
    complete_dlq_fn: Callable[[BrokerMessage], Awaitable[None]],
    reason_filter: str | None = None,
    dry_run: bool = False,
) -> int:
    replayed = 0
    for msg in dlq_messages:
        if reason_filter and msg.dead_letter_reason != reason_filter:
            continue
        if not dry_run:
            await republish_fn(msg)
            await complete_dlq_fn(msg)
        replayed += 1
    return replayed


async def _run_azure_dlq_replay(queue_name: str, reason: str | None, dry_run: bool, limit: int) -> None:
    conn_str = os.getenv("AZURE_SERVICEBUS_CONNECTION_STRING", "")
    if not conn_str or "your-namespace" in conn_str:
        print("[DRY-RUN] AZURE_SERVICEBUS_CONNECTION_STRING not configured; skipping live Azure connection.")
        return
    async with (
        ServiceBusClient.from_connection_string(conn_str) as client,
        client.get_queue_receiver(
            queue_name=queue_name, sub_queue=ServiceBusSubQueue.DEAD_LETTER, max_wait_time=5
        ) as dlq_rx,
        client.get_queue_sender(queue_name=queue_name) as sender,
    ):
        raw_msgs = await dlq_rx.receive_messages(max_message_count=limit, max_wait_time=5)
        replayed = 0
        for raw in raw_msgs:
            if reason and raw.dead_letter_reason != reason:
                await dlq_rx.abandon_message(raw)
                continue
            body_str = "".join(b.decode("utf-8") for b in raw.body)
            if not dry_run:
                restored = ServiceBusMessage(
                    body=body_str,
                    session_id=raw.session_id,
                    message_id=raw.message_id,
                    content_type="application/json",
                )
                await sender.send_messages(restored)
                await dlq_rx.complete_message(raw)
            replayed += 1
        print(f"{'[DRY RUN] ' if dry_run else ''}Replayed {replayed} DLQ message(s) to {queue_name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Azure Service Bus Dead-Letter Queue messages.")
    parser.add_argument("--queue", default=os.getenv("AZURE_SERVICEBUS_QUEUE_NAME", "match-events-fifo"))
    parser.add_argument("--reason", default=None, help="Filter by dead_letter_reason")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    asyncio.run(_run_azure_dlq_replay(args.queue, args.reason, args.dry_run, args.limit))


if __name__ == "__main__":
    main()
