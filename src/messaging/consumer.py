import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.foundry_client import get_tactical_llm
from src.agent.llm_seam import TacticalLLM
from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.db.repository import ingest_event_idempotent
from src.schemas.events import MatchEvent

logger = logging.getLogger(__name__)

HIGH_IMPACT_EVENTS = frozenset({"GOAL", "PENALTY", "RED_CARD"})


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
        home_team: str | None = None,
        away_team: str | None = None,
        llm: TacticalLLM | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.home_team = home_team
        self.away_team = away_team
        self._llm = llm
        self._summary_tasks: set[asyncio.Task[None]] = set()
        self._match_brief_locks: dict[str, asyncio.Lock] = {}

    def _parse_and_validate(self, raw_body: str) -> MatchEvent:
        return MatchEvent.model_validate_json(raw_body)

    async def _summarize_high_impact_event(self, match_id: str, event_type: str) -> None:
        lock = self._match_brief_locks.setdefault(match_id, asyncio.Lock())
        active_llm = self._llm or get_tactical_llm()
        question = f"Analyze tactical impact of latest {event_type} in match {match_id}."
        try:
            async with lock, self.session_factory() as fresh_session:
                await generate_and_persist_tactical_brief(
                    fresh_session,
                    match_id=match_id,
                    question=question,
                    llm=active_llm,
                )
        except Exception:
            logger.exception(
                "Background tactical summary failed for match %s (%s)", match_id, event_type
            )

    async def drain_summary_tasks(self) -> None:
        if self._summary_tasks:
            await asyncio.gather(*list(self._summary_tasks), return_exceptions=True)

    async def process_message(
        self, receiver: SessionReceiverProtocol | Any, message: BrokerMessage
    ) -> str:
        """Returns 'completed', 'dead_lettered', or 'abandoned'."""
        try:
            event = self._parse_and_validate(message.body)
            if event.match_id != message.session_id:
                raise ValueError(
                    f"Session mismatch: session_id={message.session_id} != match_id={event.match_id}"
                )
            home = event.home_team or self.home_team
            away = event.away_team or self.away_team
            if not home or not away:
                raise ValueError("home_team and away_team are required to open a match session")
            home = event.home_team or self.home_team
            away = event.away_team or self.away_team
            if not home or not away:
                raise ValueError("home_team and away_team are required to open a match session")
        except (ValidationError, TypeError, ValueError) as exc:
            logger.warning("Dead-lettering poison-pill message %s: %s", message.message_id, exc)
            await receiver.dead_letter_message(
                message,
                reason="PoisonPillValidationError",
                error_description=str(exc),
            )
            return "dead_lettered"

        payload = event.model_dump(mode="json")
        try:
            async with self.session_factory() as db_session:
                inserted = await ingest_event_idempotent(
                    db_session,
                    payload,
                    home_team=home,
                    away_team=away,
                )
        except Exception:
            logger.exception("Transient failure processing message %s; abandoning", message.message_id)
            await receiver.abandon_message(message)
            return "abandoned"

        if inserted and event.event_type.upper() in HIGH_IMPACT_EVENTS:
            task = asyncio.create_task(
                self._summarize_high_impact_event(event.match_id, event.event_type.upper())
            )
            self._summary_tasks.add(task)
            task.add_done_callback(self._summary_tasks.discard)

        try:
            await receiver.complete_message(message)
        except Exception:
            logger.exception("Settle failed after commit; redelivery will be a no-op")
            return "abandoned"

        return "completed"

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
            if outcome == "abandoned":
                # Halt batch immediately to preserve strict FIFO ordering within the session
                break
        return counts


RepublishHook = Callable[[BrokerMessage], Awaitable[None]]