import os
import json
from dotenv import load_dotenv
from azure.eventhub import EventHubConsumerClient

load_dotenv()
LISTEN_STR = os.getenv("EVENT_HUB_LISTEN_STR")
EVENT_HUB_NAME = os.getenv("EVENT_HUB_NAME")
CONSUMER_GROUP = "$Default"

# memory state for the AI agents to query
match_state = {
    "current_minute": "00:00",
    "last_event": None,
    "active_player": None,
    "team_in_possession": None
}

def on_event(partition_context, event):
    data = json.loads(event.body_as_str())
    
    # Update the live state tracker
    match_state["current_minute"] = data.get("match_time")
    match_state["last_event"] = data.get("event_type")
    match_state["active_player"] = data.get("player_id")
    match_state["team_in_possession"] = data.get("team_id")
    
    print(f"[{match_state['current_minute']}] STATE UPDATE: {match_state['active_player']} ({match_state['team_in_possession']}) executed {match_state['last_event']}")
    
    # Tell Azure this message was successfully processed
    partition_context.update_checkpoint(event)

def start_consuming():
    client = EventHubConsumerClient.from_connection_string(
        conn_str=LISTEN_STR,
        consumer_group=CONSUMER_GROUP,
        eventhub_name=EVENT_HUB_NAME
    )
    with client:
        print("Listening to Azure Event Hub for live match updates...")
        # starting_position="-1" reads from the end of the stream (latest events)
        client.receive(on_event=on_event, starting_position="-1")

if __name__ == "__main__":
    start_consuming()