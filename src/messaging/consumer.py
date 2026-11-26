import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.db.repository import ingest_event_idempotent

logger = logging.getLogger(__name__)

REQUIRED_EVENT_FIELDS = {"event_id", "match_id", "event_type", "team_name"}


class BrokerMessage:
    def __init__(
        self,
        message_id: str,
        session_id: str,
        body: str,
        delivery_count: int = 1,
        dead_letter_reason: str | None = None,
        dead_letter_description: str | None = None,
        application_properties: dict[str, Any] | None = None,
    ) -> None:
        self.message_id = message_id
        self.session_id = session_id
        self.body = body
        self.delivery_count = delivery_count
        self.dead_letter_reason = dead_letter_reason
        self.dead_letter_description = dead_letter_description
        self.application_properties = application_properties or {}


class SessionReceiverProtocol:
    async def receive_messages(self, max_message_count: int, max_wait_time: float) -> list[BrokerMessage]: ...
    async def complete_message(self, message: BrokerMessage) -> None: ...
    async def dead_letter_message(
        self, message: BrokerMessage, reason: str, error_description: str
    ) -> None: ...
    async def abandon_message(self, message: BrokerMessage) -> None: ...


class MatchSessionWorker:
    """Consumes ordered FIFO messages for a single match session_id and settles explicitly."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        home_team: str = "Home",
        away_team: str = "Away",
    ) -> None:
        self.session_factory = session_factory
        self.home_team = home_team
        self.away_team = away_team

    def _parse_and_validate(self, raw_body: str) -> dict[str, Any]:
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON payload: {exc}") from exc

        if not isinstance(payload, dict):
            raise TypeError("Event payload must be a JSON object")

        missing = REQUIRED_EVENT_FIELDS - payload.keys()
        if missing:
            raise ValueError(f"Missing required event fields: {sorted(missing)}")

        return payload

    async def process_message(
        self, receiver: SessionReceiverProtocol | Any, message: BrokerMessage
    ) -> str:
        """Returns 'completed', 'dead_lettered', or 'abandoned'."""
        try:
            payload = self._parse_and_validate(message.body)
            if str(payload["match_id"]) != message.session_id:
                raise ValueError(
                    f"Session mismatch: session_id={message.session_id} != match_id={payload['match_id']}"
                )
        except (TypeError, ValueError) as exc:
            logger.warning("Dead-lettering poison-pill message %s: %s", message.message_id, exc)
            await receiver.dead_letter_message(
                message,
                reason="PoisonPillValidationError",
                error_description=str(exc),
            )
            return "dead_lettered"

        try:
            async with self.session_factory() as db_session:
                await ingest_event_idempotent(
                    db_session,
                    payload,
                    home_team=str(payload.get("home_team", self.home_team)),
                    away_team=str(payload.get("away_team", self.away_team)),
                )
            await receiver.complete_message(message)
            return "completed"
        except Exception:
            logger.exception("Transient failure processing message %s; abandoning for retry", message.message_id)
            await receiver.abandon_message(message)
            return "abandoned"

    async def drain_session(
        self,
        receiver: SessionReceiverProtocol | Any,
        batch_size: int = 10,
        wait_time: float = 1.0,
    ) -> dict[str, int]:
        counts = {"completed": 0, "dead_lettered": 0, "abandoned": 0}
        messages = await receiver.receive_messages(
            max_message_count=batch_size, max_wait_time=wait_time
        )
        for msg in messages:
            outcome = await self.process_message(receiver, msg)
            counts[outcome] += 1
        return counts


RepublishHook = Callable[[BrokerMessage], Awaitable[None]]
