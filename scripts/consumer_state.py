import json
import os

from azure.eventhub import EventHubConsumerClient
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
LISTEN_STR = os.getenv("EVENT_HUB_LISTEN_STR")
EVENT_HUB_NAME = os.getenv("EVENT_HUB_NAME")
CONSUMER_GROUP = "$Default"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

match_state = {
    "current_minute": "00:00",
    "last_event": None,
    "active_player": None,
    "team_in_possession": None
}

def run_tactical_debate(state):
    try:
        # Agent 1: Attacking Tactician
        atk_res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {"role": "system", "content": "You are an attacking tactician. Analyze this match state and argue for offensive opportunities in 1 short sentence."},
                {"role": "user", "content": json.dumps(state)}
            ],
            timeout=3.0
        )
        atk_arg = atk_res.choices[0].message.content

        # Agent 2: Defensive Anchor
        def_res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {"role": "system", "content": "You are a defensive anchor. Analyze this state and argue for defensive vulnerabilities in 1 short sentence."},
                {"role": "user", "content": json.dumps(state)}
            ],
            timeout=3.0
        )
        def_arg = def_res.choices[0].message.content

        # Agent 3: Host Synthesizer
        syn_res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {"role": "system", "content": "Synthesize the attack and defense arguments into a single, conclusive tactical verdict. Keep it under 2 sentences."},
                {"role": "user", "content": f"Attack says: {atk_arg}\nDefense says: {def_arg}"}
            ],
            timeout=3.0
        )
        return syn_res.choices[0].message.content
        
    except Exception: # noqa: BLE001
        # Fallback for Concept 1 criteria
        return f"SYSTEM FALLBACK: Live analysis delayed. {state.get('team_in_possession')} currently operating near {state.get('last_event')}."

def on_event(partition_context, event):
    data = json.loads(event.body_as_str())
    
    match_state["current_minute"] = data.get("match_time")
    match_state["last_event"] = data.get("event_type")
    match_state["active_player"] = data.get("player_id")
    match_state["team_in_possession"] = data.get("team_id")
    
    # This replaces your old 'STATE UPDATE:' print statement
    print(f"\n[{match_state['current_minute']}] {match_state['active_player']} executed {match_state['last_event']}")
    
    # Trigger debate only on high-impact events
    if match_state["last_event"] in ["SHOT", "CORNER", "PENALTY","GOAL","FREE_KICK","SAVE"]:
        print(">> Triggering Multi-Agent Tactical Debate...")
        verdict = run_tactical_debate(match_state)
        print(f">> TACTICAL VERDICT: {verdict}")
        
    partition_context.update_checkpoint(event)

def start_consuming():
    consumer = EventHubConsumerClient.from_connection_string(
        conn_str=LISTEN_STR,
        consumer_group=CONSUMER_GROUP,
        eventhub_name=EVENT_HUB_NAME
    )
    with consumer:
        print("Listening for new live match events...")
        # Changing to "@latest" fixes the old data issue
        consumer.receive(on_event=on_event, starting_position="@latest")

if __name__ == "__main__":
    start_consuming()