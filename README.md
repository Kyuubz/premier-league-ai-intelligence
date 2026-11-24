# Synthetic Football Event Generator & Live Streamer

Data-driven synthetic football match event generator seeded from StatsBomb open data via Kloppy, streamed in real time through Azure Event Hubs to a multi-agent tactical consumer.

## Pipeline Overview

1. **Data Normalization (`scripts/unify_kloppy.py`)**: Downloads StatsBomb open-data events via Kloppy and normalizes pitch coordinates to Parquet.
2. **Synthetic Engine (`scripts/generator.py`)**: Simulates realistic match sequences (passes, carries, duels, fouls, shots, set pieces) using real team rosters, turnover coordinate mirroring, and log-normal inter-event timing.
3. **Cloud Producer (`scripts/stream_azure.py`)**: Streams generated `SyntheticMatchEvent` payloads to Azure Event Hubs paced by match clock deltas.
4. **Live Consumer (`scripts/consumer_state.py`)**: Tracks live match state from Event Hubs and triggers a multi-agent tactical debate on high-impact events (`SHOT`, `GOAL`, `PENALTY`, `SAVE`, `FREE_KICK`, `CORNER`) with automatic fallback handling.

## Setup

1. Activate your virtual environment and install dependencies:
   ```powershell
   pip install -r requirements.txt