import argparse
import json
import os
import time

from azure.eventhub import EventData, EventHubProducerClient
from dotenv import load_dotenv

try:
    from scripts.generator import generate_synthetic_stream
except ImportError:
    from generator import generate_synthetic_stream

load_dotenv(override=True)
CONNECTION_STR = os.getenv("EVENT_HUB_CONNECTION_STR")
EVENT_HUB_NAME = os.getenv("EVENT_HUB_NAME")

DEFAULT_SPEED_MULTIPLIER = 4.0
MAX_SLEEP_SECONDS = 1.2  # Prevent pauses from stalling the live feed


def format_match_clock(clock_sec: float) -> str:
    mins, secs = divmod(int(clock_sec), 60)
    return f"{mins:02d}:{secs:02d}"


def start_streaming(
    match_id: int = 8650,
    num_events: int = 100,
    speed_multiplier: float = DEFAULT_SPEED_MULTIPLIER,
) -> None:
    if not CONNECTION_STR or not EVENT_HUB_NAME:
        raise ValueError("Missing EVENT_HUB_CONNECTION_STR or EVENT_HUB_NAME in .env")

    events = generate_synthetic_stream(
        num_events=num_events,
        match_id=match_id,
        save_json=True,
    )

    producer = EventHubProducerClient.from_connection_string(
        conn_str=CONNECTION_STR,
        eventhub_name=EVENT_HUB_NAME,
    )

    with producer:
        print(f"Broadcasting {len(events)} synthetic events for match {match_id} to Azure Event Hub...")
        for event in events:
            delta_sec = float(event.get("time_delta_sec", 0.0))
            if delta_sec > 0 and speed_multiplier > 0:
                sleep_time = min(delta_sec / speed_multiplier, MAX_SLEEP_SECONDS)
                time.sleep(sleep_time)

            # Pin all events for this match to one partition so clock order stays intact
            event_batch = producer.create_batch(partition_key=str(event.get("match_id", match_id)))
            event_batch.add(EventData(json.dumps(event)))
            producer.send_batch(event_batch)

            clock_str = format_match_clock(float(event.get("match_clock_sec", 0.0)))
            print(
                f"[{clock_str}] Broadcasted {event['event_type']} by {event['player_id']} "
                f"({event['team_id']}) at ({event['start_x']}, {event['start_y']})"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream synthetic football events to Azure Event Hub.")
    parser.add_argument("--match-id", type=int, default=8650, help="StatsBomb open-data match ID")
    parser.add_argument("--num-events", type=int, default=100, help="Number of events to stream")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED_MULTIPLIER, help="Playback speed multiplier")
    args = parser.parse_args()
    start_streaming(match_id=args.match_id, num_events=args.num_events, speed_multiplier=args.speed)