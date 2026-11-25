import json
import os
from concurrent.futures import ThreadPoolExecutor

from azure.eventhub import EventHubConsumerClient
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
LISTEN_STR = os.getenv("EVENT_HUB_LISTEN_STR")
EVENT_HUB_NAME = os.getenv("EVENT_HUB_NAME")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CONSUMER_GROUP = "$Default"

HIGH_IMPACT_EVENTS = {"SHOT", "CORNER", "PENALTY", "GOAL", "FREE_KICK", "SAVE"}


def _fresh_match_state(match_id: str | None = None) -> dict:
    return {
        "match_id": match_id,
        "current_minute": "00:00",
        "last_event": None,
        "outcome": None,
        "active_player": None,
        "team_in_possession": None,
        "pitch_coords": None,
        "pressure_index": None,
        "score": {},
        "possession_pct": {},
        "stats": {},
        "recent_events": [],
        "latest_debate": None,
        "latest_verdict": None,
        "end_coords": None,
    }


match_state: dict = _fresh_match_state()


def update_match_state(data: dict) -> dict:
    incoming_match_id = data.get("match_id")
    # Reset running totals whenever a new match or fresh kick-off begins
    if incoming_match_id != match_state.get("match_id") or data.get("event_id") == 1:
        match_state.clear()
        match_state.update(_fresh_match_state(incoming_match_id))

    if "match_clock_sec" in data and data["match_clock_sec"] is not None:
        mins, secs = divmod(int(float(data["match_clock_sec"])), 60)
        clock_str = f"{mins:02d}:{secs:02d}"
    else:
        clock_str = data.get("match_time") or "00:00"

    x_coord = data.get("start_x", data.get("x"))
    y_coord = data.get("start_y", data.get("y"))
    team = data.get("team_id")
    event_type = data.get("event_type")
    outcome = data.get("outcome")

    match_state["match_id"] = incoming_match_id
    match_state["current_minute"] = clock_str
    match_state["last_event"] = event_type
    match_state["outcome"] = outcome
    match_state["active_player"] = data.get("player_id")
    match_state["team_in_possession"] = team
    match_state["pitch_coords"] = (x_coord, y_coord)
    end_x = data.get("end_x")
    end_y = data.get("end_y")
    match_state["end_coords"] = (end_x, end_y) if end_x is not None and end_y is not None else None
    
    match_state["pressure_index"] = data.get("pressure_index")

    if team:
        match_state["score"].setdefault(team, 0)
        team_stats = match_state["stats"].setdefault(
            team,
            {
                "events": 0,
                "passes": 0,
                "shots": 0,
                "shots_on_target": 0,
                "fouls": 0,
                "corners": 0,
                "saves": 0,
            },
        )
        team_stats["events"] += 1
        if event_type == "PASS":
            team_stats["passes"] += 1
        elif event_type in {"SHOT", "PENALTY"}:
            team_stats["shots"] += 1
            if outcome in {"Goal", "Saved"}:
                team_stats["shots_on_target"] += 1
        elif event_type == "GOAL":
            match_state["score"][team] += 1
        elif event_type == "FOUL":
            team_stats["fouls"] += 1
        elif event_type == "CORNER":
            team_stats["corners"] += 1
        elif event_type == "SAVE":
            team_stats["saves"] += 1

        total_events = sum(s["events"] for s in match_state["stats"].values())
        if total_events > 0:
            match_state["possession_pct"] = {
                t: round((s["events"] / total_events) * 100, 1)
                for t, s in match_state["stats"].items()
            }

    match_state["recent_events"].append(
        f"[{clock_str}] {team} - {data.get('player_id')} ({event_type}) at ({x_coord}, {y_coord})"
    )
    match_state["recent_events"] = match_state["recent_events"][-5:]
    return match_state


def run_tactical_debate(state: dict) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    fallback = (
        f"SYSTEM FALLBACK: Live analysis delayed. "
        f"{state.get('team_in_possession')} currently operating near {state.get('last_event')}."
    )
    if not api_key:
        state["latest_verdict"] = fallback
        return fallback

    prompt_payload = json.dumps(
        {
            "minute": state.get("current_minute"),
            "event": state.get("last_event"),
            "outcome": state.get("outcome"),
            "player": state.get("active_player"),
            "team": state.get("team_in_possession"),
            "coords": state.get("pitch_coords"),
            "pressure_index": state.get("pressure_index"),
            "score": state.get("score"),
            "possession_pct": state.get("possession_pct"),
            "stats": state.get("stats"),
            "recent_events": state.get("recent_events"),
        }
    )

    try:
        client = OpenAI(api_key=api_key)

        def _ask_agent(system_prompt: str) -> str | None:
            res = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_payload},
                ],
                timeout=12.0,
            )
            return res.choices[0].message.content

        # Run Agent 1 (Attacking Tactician) & Agent 2 (Defensive Anchor) 
        with ThreadPoolExecutor(max_workers=2) as pool:
            atk_future = pool.submit(
                _ask_agent,
                "You are an attacking tactician. Use the computed match stats and recent buildup "
                "to argue for offensive opportunities in 1 short sentence.",
            )
            def_future = pool.submit(
                _ask_agent,
                "You are a defensive anchor. Use the computed match stats and recent buildup "
                "to point out defensive vulnerabilities in 1 short sentence.",
            )
            atk_arg = atk_future.result()
            def_arg = def_future.result()

        # Agent 3: Host Synthesizer
        syn_res = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Synthesize the attack and defense arguments into a single, conclusive tactical verdict "
                        "grounded in the computed stats. Keep it under 2 sentences."
                    ),
                },
                {"role": "user", "content": f"Attack says: {atk_arg}\nDefense says: {def_arg}"},
            ],
            timeout=12.0,
        )
        verdict = syn_res.choices[0].message.content or "No tactical verdict generated."
        state["latest_debate"] = {"attack": atk_arg, "defense": def_arg, "verdict": verdict}
        state["latest_verdict"] = verdict
        return verdict

    except Exception:  # noqa: BLE001
        state["latest_verdict"] = fallback
        return fallback


def on_event(partition_context, event) -> None:
    data = json.loads(event.body_as_str())
    state = update_match_state(data)

    print(
        f"\n[{state['current_minute']}] {state['active_player']} ({state['team_in_possession']}) "
        f"executed {state['last_event']} at {state['pitch_coords']} | "
        f"Score: {state['score']} | Poss: {state['possession_pct']}"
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