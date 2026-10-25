import os
import json
import time
import itertools
import random
from dotenv import load_dotenv
from azure.eventhub import EventHubProducerClient, EventData

load_dotenv()
CONNECTION_STR = os.getenv("EVENT_HUB_CONNECTION_STR")
EVENT_HUB_NAME = os.getenv("EVENT_HUB_NAME")

def stream_to_azure():
    producer = EventHubProducerClient.from_connection_string(
        conn_str=CONNECTION_STR,
        eventhub_name=EVENT_HUB_NAME
    )

    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "output", "live_synthetic_stream.json")

    with open(data_path, "r") as file:
        match_events = json.load(file)

    simulated_match_seconds = 0
    half_time_reached = False

    with producer:
        print(f"Starting live broadcast to Azure Event Hub: {EVENT_HUB_NAME}...")
        
        for event in itertools.cycle(match_events):
            if simulated_match_seconds >= 5400:
                print("--- FULL TIME (90:00) REACHED ---")
                break

            if simulated_match_seconds >= 2700 and not half_time_reached:
                print("--- HALF TIME (45:00) REACHED (Pausing simulation for 5 seconds) ---")
                time.sleep(5)
                half_time_reached = True

            minutes = simulated_match_seconds // 60
            seconds = simulated_match_seconds % 60
            
            event_payload = event.copy()
            event_payload['match_time'] = f"{minutes:02d}:{seconds:02d}"
            
            # coordinate & player data
            event_type = event_payload.get('event_type')
            event_payload['team_id'] = random.choice(["Home_Team", "Away_Team"])
            event_payload['player_id'] = f"Player_{random.randint(1, 11)}"
            event_payload['start_x'] = round(random.uniform(0, 120), 1)
            event_payload['start_y'] = round(random.uniform(0, 80), 1)

            # Add end coordinates and outcomes for events in a match
            if event_type in ['PASS', 'CARRY', 'SHOT']:
                event_payload['end_x'] = round(random.uniform(0, 120), 1)
                event_payload['end_y'] = round(random.uniform(0, 80), 1)
            
            if event_type == 'PASS':
                event_payload['outcome'] = random.choices(['Successful', 'Incomplete', 'Intercepted'], weights=[0.8, 0.1, 0.1])[0]
            elif event_type == 'SHOT':
                event_payload['outcome'] = random.choices(['Goal', 'Saved', 'Off Target'], weights=[0.1, 0.6, 0.3])[0]
            
            event_batch = producer.create_batch()
            payload = json.dumps(event_payload)
            event_batch.add(EventData(payload))
            
            producer.send_batch(event_batch)
            print(f"Broadcasted: {event_type} at {event_payload['match_time']} by {event_payload['player_id']} (X:{event_payload['start_x']}, Y:{event_payload['start_y']})")
            
            simulated_match_seconds += 25
            time.sleep(1)

if __name__ == "__main__":
    stream_to_azure()