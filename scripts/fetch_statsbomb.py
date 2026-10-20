import json
import os
import pyarrow
from statsbombpy import sb
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def inspect_and_download():
    print("Fetching available open competitions from StatsBomb...")
    competitions = sb.competitions()
    
    # Save list of competitions for reference
    comp_path = os.path.join(OUTPUT_DIR, "competitions.csv")
    competitions.to_csv(comp_path, index=False)
    print(f"Saved competitions list to {comp_path}")

    # Pick a high-quality free tournament (e.g., FIFA World Cup 2018 or Euro 2020)
    # Competition ID 43 = FIFA World Cup, Season ID 3 = 2018
    target_comp_id = 43
    target_season_id = 3

    print(f"Fetching matches for competition_id={target_comp_id}, season_id={target_season_id}...")
    matches = sb.matches(competition_id=target_comp_id, season_id=target_season_id)
    
    if matches.empty:
        print("No matches found for specified parameters.")
        return

    sample_match_id = int(matches.iloc[0]["match_id"])
    print(f"Downloading events for sample match_id: {sample_match_id} ({matches.iloc[0]['home_team']} vs {matches.iloc[0]['away_team']})...")
    
    events = sb.events(match_id=sample_match_id)
    
    # Filter key event types needed for match intelligence
    core_events = ["Pass", "Shot", "Ball Receipt*", "Pressure", "Duel", "Interception", "Dispossessed"]
    filtered_events = events[events["type"].isin(core_events)].copy()

    output_path = os.path.join(OUTPUT_DIR, f"statsbomb_events_{sample_match_id}.parquet")
    filtered_events.to_parquet(output_path, index=False)
    print(f"Successfully saved {len(filtered_events)} core events to {output_path}")

if __name__ == "__main__":
    inspect_and_download()