import json
import os

from azure.eventhub import EventHubConsumerClient
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
LISTEN_STR = os.getenv("EVENT_HUB_LISTEN_STR")
EVENT_HUB_NAME = os.getenv("EVENT_HUB_NAME")
CONSUMER_GROUP = "$Default"

HIGH_IMPACT_EVENTS = {"SHOT", "CORNER", "PENALTY", "GOAL", "FREE_KICK", "SAVE"}

match_state: dict = {
    "match_id": None,
    "current_minute": "00:00",
    "last_event": None,
    "outcome": None,
    "active_player": None,
    "team_in_possession": None,
    "pitch_coords": None,
    "pressure_index": None,
}


def update_match_state(data: dict) -> dict:
    if "match_clock_sec" in data and data["match_clock_sec"] is not None:
        mins, secs = divmod(int(float(data["match_clock_sec"])), 60)
        clock_str = f"{mins:02d}:{secs:02d}"
    else:
        clock_str = data.get("match_time") or "00:00"

    x_coord = data.get("start_x", data.get("x"))
    y_coord = data.get("start_y", data.get("y"))

    match_state["match_id"] = data.get("match_id")
    match_state["current_minute"] = clock_str
    match_state["last_event"] = data.get("event_type")
    match_state["outcome"] = data.get("outcome")
    match_state["active_player"] = data.get("player_id")
    match_state["team_in_possession"] = data.get("team_id")
    match_state["pitch_coords"] = (x_coord, y_coord)
    match_state["pressure_index"] = data.get("pressure_index")
    return match_state


def run_tactical_debate(state: dict) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            f"SYSTEM FALLBACK: Live analysis delayed. "
            f"{state.get('team_in_possession')} currently operating near {state.get('last_event')}."
        )

    try:
        client = OpenAI(api_key=api_key)

        # Agent 1: Attacking Tactician
        atk_res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": "You are an attacking tactician. Analyze this match state and argue for offensive opportunities in 1 short sentence.",
                },
                {"role": "user", "content": json.dumps(state)},
            ],
            timeout=3.0,
        )
        atk_arg = atk_res.choices[0].message.content

        # Agent 2: Defensive Anchor
        def_res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": "You are a defensive anchor. Analyze this state and argue for defensive vulnerabilities in 1 short sentence.",
                },
                {"role": "user", "content": json.dumps(state)},
            ],
            timeout=3.0,
        )
        def_arg = def_res.choices[0].message.content

        # Agent 3: Host Synthesizer
        syn_res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": "Synthesize the attack and defense arguments into a single, conclusive tactical verdict. Keep it under 2 sentences.",
                },
                {"role": "user", "content": f"Attack says: {atk_arg}\nDefense says: {def_arg}"},
            ],
            timeout=3.0,
        )
        return syn_res.choices[0].message.content or "No tactical verdict generated."

    except Exception:  # noqa: BLE001
        return (
            f"SYSTEM FALLBACK: Live analysis delayed. "
            f"{state.get('team_in_possession')} currently operating near {state.get('last_event')}."
        )


def on_event(partition_context, event) -> None:
    data = json.loads(event.body_as_str())
    state = update_match_state(data)

    print(
        f"\n[{state['current_minute']}] {state['active_player']} ({state['team_in_possession']}) "
        f"executed {state['last_event']} at {state['pitch_coords']}"
    )

    if state["last_event"] in HIGH_IMPACT_EVENTS:
        print(">> Triggering Multi-Agent Tactical Debate...")
        verdict = run_tactical_debate(state)
        print(f">> TACTICAL VERDICT: {verdict}")

    partition_context.update_checkpoint(event)


def start_consuming() -> None:
    consumer = EventHubConsumerClient.from_connection_string(
        conn_str=LISTEN_STR,
        consumer_group=CONSUMER_GROUP,
        eventhub_name=EVENT_HUB_NAME,
    )
    with consumer:
        print("Listening for new live match events...")
        consumer.receive(on_event=on_event, starting_position="@latest")


if __name__ == "__main__":
    start_consuming()