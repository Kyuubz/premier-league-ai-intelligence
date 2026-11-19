import os

import pandas as pd
from kloppy import statsbomb

# Setup paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "data", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def standardize_coordinates():
    print("Loading and standardizing match 8650 via kloppy...")
    # Kloppy automatically normalizes coordinates to a 0.0 - 1.0 pitch scale
    dataset = statsbomb.load_open_data(match_id=8650)
    
    # Extract the core event data with the new normalized coordinates
    records = []
    for event in dataset.events:
        # Only grab events that happen at a specific location on the pitch
        if event.coordinates:
            records.append({
                "event_id": event.event_id,
                "event_type": event.event_type.name,
                "team": event.team.name,
                "player": event.player.name if event.player else "Unknown",
                "x_norm": event.coordinates.x,
                "y_norm": event.coordinates.y,
                "timestamp": event.timestamp
            })
    
    df = pd.DataFrame(records)
    
    # Save the standardized data to the output folder
    output_path = os.path.join(OUTPUT_DIR, "kloppy_normalized_8650.parquet")
    df.to_parquet(output_path, index=False)
    
    print(f"Successfully normalized {len(df)} events with coordinates.")
    print(f"Saved to: {output_path}")
    print("\nPreview of normalized X, Y coordinates (scaled 0 to 1):")
    print(df[['event_type', 'player', 'x_norm', 'y_norm']].head())

if __name__ == "__main__":
    standardize_coordinates()