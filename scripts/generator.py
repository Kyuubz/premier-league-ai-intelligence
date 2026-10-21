import json
import os
import random
from datetime import datetime, timezone
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "data", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define the strict schema required for Azure ingestion
class SyntheticMatchEvent(BaseModel):
    match_id: str = "SYNTH-HACK-001"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    event_id: int
    event_type: str
    x: float
    y: float
    pressure_index: float
    is_synthetic: bool = True  # Crucial for hackathon IP compliance

def generate_synthetic_stream(num_events=100):
    print("Initializing synthetic match intelligence engine...")
    
    # Define our transitions based on realistic match flow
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
    current_x, current_y = 0.5, 0.5  # Start kickoff at midfield
    
    stream = []
    for i in range(1, num_events + 1):
        # Simulate realistic player movement (random walk bound between 0 and 1)
        current_x = max(0.0, min(1.0, current_x + random.uniform(-0.15, 0.2)))
        current_y = max(0.0, min(1.0, current_y + random.uniform(-0.1, 0.1)))
        
        # Generate the validated event payload
        event = SyntheticMatchEvent(
            event_id=i,
            event_type=current_state,
            x=round(current_x, 4),
            y=round(current_y, 4),
            pressure_index=round(random.uniform(0, 100), 2)
        )
        stream.append(event.model_dump())
        
        # Transition to the next logical match state
        current_state = random.choice(transitions[current_state])
        
    output_path = os.path.join(OUTPUT_DIR, "live_synthetic_stream.json")
    with open(output_path, "w") as f:
        json.dump(stream, f, indent=4)
        
    print(f"Successfully generated {num_events} strictly typed synthetic events.")
    print(f"Data stream ready for Azure at: {output_path}")

if __name__ == "__main__":
    generate_synthetic_stream()