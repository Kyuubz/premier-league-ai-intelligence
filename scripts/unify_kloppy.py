import argparse
import os

import pandas as pd
from kloppy import statsbomb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "data", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def standardize_coordinates(match_id: int = 8650) -> str:
    print(f"Loading and standardizing match {match_id} via kloppy...")
    dataset = statsbomb.load_open_data(match_id=match_id)

    records = []
    for event in dataset.events:
        if event.coordinates:
            records.append(
                {
                    "event_id": event.event_id,
                    "event_type": event.event_type.name,
                    "team": event.team.name,
                    "player": event.player.name if event.player else "Unknown",
                    "x_norm": event.coordinates.x,
                    "y_norm": event.coordinates.y,
                    "timestamp": event.timestamp,
                }
            )

    df = pd.DataFrame(records)
    output_path = os.path.join(OUTPUT_DIR, f"kloppy_normalized_{match_id}.parquet")
    df.to_parquet(output_path, index=False)

    print(f"Successfully normalized {len(df)} events for match {match_id}.")
    print(f"Saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize StatsBomb match coordinates via Kloppy.")
    parser.add_argument("--match-id", type=int, default=8650, help="StatsBomb open-data match ID")
    args = parser.parse_args()
    standardize_coordinates(match_id=args.match_id)