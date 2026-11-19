import json
import os
import time

from azure.eventhub import EventData, EventHubProducerClient
from dotenv import load_dotenv
from kloppy import statsbomb

load_dotenv(override=True)
CONNECTION_STR = os.getenv("EVENT_HUB_CONNECTION_STR")
EVENT_HUB_NAME = os.getenv("EVENT_HUB_NAME")

CORE_EVENTS = ["PASS", "CARRY", "SHOT", "FOUL", "FREE_KICK", "PENALTY", "CORNER", "SAVE", "GOAL", "DUEL"]

# Jump directly into the buildup for Perišić's 28th-minute goal
START_MINUTE = 26.8  
SPEED_MULTIPLIER = 4.0 
MAX_SLEEP_SECONDS = 1.2  # CLOUD-NATIVE CLAMP: Never allow dead-ball pauses to freeze the feed

def start_streaming():
    producer = EventHubProducerClient.from_connection_string(
        conn_str=CONNECTION_STR,
        eventhub_name=EVENT_HUB_NAME
    )
    
    print("Loading Match 8658 via Kloppy...")
    dataset = statsbomb.load_open_data(match_id="8658") 
    start_seconds_target = START_MINUTE * 60
    
    with producer:
        print(f"Broadcasting live match stream from {int(START_MINUTE)}:{int((START_MINUTE%1)*60):02d}...")
        previous_time = None
        
        for event in dataset.events:
            if not event.player:
                continue
                
            event_type = event.event_name.upper().replace(" ", "_")
            if not any(core in event_type for core in CORE_EVENTS):
                continue
                
            period = event.period.id
            period_offset = (period - 1) * 45 * 60 
            absolute_seconds = period_offset + event.timestamp.total_seconds()
            
            if absolute_seconds < start_seconds_target:
                continue
            
            if previous_time is not None:
                actual_delay = absolute_seconds - previous_time
                if actual_delay > 0:
                    # Apply speed multiplier AND clamp to avoid 15-second dead-ball freezes
                    sleep_time = min(actual_delay / SPEED_MULTIPLIER, MAX_SLEEP_SECONDS)
                    time.sleep(sleep_time)
            
            previous_time = absolute_seconds
            
            minute = int(absolute_seconds // 60)
            second = int(absolute_seconds % 60)
            time_str = f"{minute:02d}:{second:02d}"
            
            event_data = {
                "match_time": time_str,
                "event_type": event_type,
                "player_id": event.player.name,
                "team_id": event.team.name,
                "x": round(event.coordinates.x, 2) if event.coordinates else 0.0,
                "y": round(event.coordinates.y, 2) if event.coordinates else 0.0
            }
            
            event_batch = producer.create_batch()
            event_batch.add(EventData(json.dumps(event_data)))
            producer.send_batch(event_batch)
            
            print(f"[{time_str}] Broadcasted: {event_data['event_type']} by {event_data['player_id']} (X:{event_data['x']}, Y:{event_data['y']})")

if __name__ == "__main__":
    start_streaming()