import json
import os
import random
import pandas as pd
from datetime import datetime, timezone
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "data", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Expanded strict schema to include spatial and player data
class SyntheticMatchEvent(BaseModel):
    match_id: str = "SYNTH-HACK-001"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    event_id: int
    event_type: str
    team_id: str
    player_id: str
    start_x: float
    start_y: float
    end_x: float = None
    end_y: float = None
    outcome: str = None
    pressure_index: float
    is_synthetic: bool = True  # Crucial for hackathon IP compliance

def generate_synthetic_stream(num_events=100):
    print("Loading historical Kloppy data to seed synthetic engine...")
    
    # Ingest the real data from unify_kloppy.py
    kloppy_path = os.path.join(OUTPUT_DIR, "kloppy_normalized_8650.parquet")
    if not os.path.exists(kloppy_path):
        raise FileNotFoundError("Kloppy data missing. Please run unify_kloppy.py first.")
        
    df = pd.read_parquet(kloppy_path)
    real_teams = df['team'].dropna().unique().tolist()
    real_players = df['player'].dropna().unique().tolist()

    transitions = {
        "KICK_OFF": ["PASS", "CARRY"],
        "PASS": ["CARRY", "PRESSURE", "PASS", "SHOT", "FOUL", "OUT_OF_BOUNDS"],
        "CARRY": ["PASS", "DUEL", "PRESSURE", "FOUL"],
        "PRESSURE": ["PASS", "DUEL", "FOUL"],
        "DUEL": ["PASS", "CARRY", "FOUL"],
        "FOUL": ["FREE_KICK", "PENALTY"],
        "FREE_KICK": ["PASS", "SHOT", "CARRY"],
        "PENALTY": ["GOAL", "SAVE"],
        "SHOT": ["GOAL", "SAVE", "OUT_OF_BOUNDS"],
        "SAVE": ["PASS", "CARRY"],
        "GOAL": ["KICK_OFF"],
        "OUT_OF_BOUNDS": ["THROW_IN", "CORNER", "GOAL_KICK"],
        "THROW_IN": ["PASS", "CARRY"],
        "CORNER": ["SHOT", "PASS"],
        "GOAL_KICK": ["PASS"]
    }
    
    current_state = "KICK_OFF"    
    current_x, current_y = 0.5, 0.5  # Normalized center pitch
    
    stream = []
    for i in range(1, num_events + 1):
        # Walk logic bound between 0.0 and 1.0
        current_x = max(0.0, min(1.0, current_x + random.uniform(-0.15, 0.2)))
        current_y = max(0.0, min(1.0, current_y + random.uniform(-0.1, 0.1)))
        
        # Scale to standard 120x80 pitch
        pitch_x = round(current_x * 120, 1)
        pitch_y = round(current_y * 80, 1)
        
        event = SyntheticMatchEvent(
            event_id=i,
            event_type=current_state,
            team_id=random.choice(real_teams),
            player_id=random.choice(real_players),
            start_x=pitch_x,
            start_y=pitch_y,
            pressure_index=round(random.uniform(0, 100), 2)
        )
        
        # Append end coordinates for movement events
        if current_state in ['PASS', 'CARRY', 'SHOT']:
            event.end_x = max(0.0, min(120.0, round(pitch_x + random.uniform(-20, 30), 1)))
            event.end_y = max(0.0, min(80.0, round(pitch_y + random.uniform(-15, 15), 1)))
            
        if current_state == 'PASS':
            event.outcome = random.choices(['Successful', 'Incomplete', 'Intercepted'], weights=[0.8, 0.1, 0.1])[0]
        elif current_state == 'SHOT':
            event.outcome = random.choices(['Goal', 'Saved', 'Off Target'], weights=[0.1, 0.6, 0.3])[0]

        stream.append(event.model_dump())
        current_state = random.choice(transitions[current_state])
        
    output_path = os.path.join(OUTPUT_DIR, "live_synthetic_stream.json")
    with open(output_path, "w") as f:
        json.dump(stream, f, indent=4)
        
    print(f"Generated {num_events} data-driven synthetic events.")

if __name__ == "__main__":
    generate_synthetic_stream()