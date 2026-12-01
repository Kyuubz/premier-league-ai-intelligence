import json

import pytest

from src.messaging.consumer import BrokerMessage, MatchSessionWorker
from tests.test_service_bus_fifo_dlq import InMemorySessionBroker


class _UnreachableSessionFactory:
    def __call__(self):
        raise AssertionError("DB should never be touched for schema-invalid payloads")


@pytest.mark.asyncio
async def test_bad_float_payload_goes_straight_to_dlq_without_retry():
    broker = InMemorySessionBroker()
    broker.send(
        BrokerMessage(
            message_id="msg_bad_float",
            session_id="SYNTH-8650",
            body=json.dumps(
                {
                    "event_id": "evt_bad_1",
                    "match_id": "SYNTH-8650",
                    "event_type": "PASS",
                    "team_name": "Croatia",
                    "player_name": "Luka Modrić",
                    "start_x": "not-a-valid-float",
                    "start_y": 40.0,
                }
            ),
        )
    )

    worker = MatchSessionWorker(_UnreachableSessionFactory())
    summary = await worker.drain_session(broker, batch_size=5)

    assert summary == {"completed": 0, "dead_lettered": 1, "abandoned": 0}
    assert len(broker.dlq) == 1
    assert broker.dlq[0].message_id == "msg_bad_float"
    assert broker.dlq[0].dead_letter_reason == "PoisonPillValidationError"