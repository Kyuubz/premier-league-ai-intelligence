import os
import threading

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    from scripts.consumer_state import match_state, start_consuming
except ImportError:
    from consumer_state import match_state, start_consuming

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "..", "static")
os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(title="Inside the Game - Live Tactical Radar")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def launch_consumer_thread() -> None:
    worker = threading.Thread(target=start_consuming, daemon=True)
    worker.start()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/state")
def get_state() -> dict:
    return match_state


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)