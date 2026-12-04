"""Start the FastAPI backend from the Streamlit app if it isn't already running.

Streamlit Community Cloud runs a single app process, so the UI starts the API
itself on 127.0.0.1:8000 (the address app/utils/api.py already calls).
If the API is already running (for example you started uvicorn yourself), this
does nothing.
"""
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
MODEL_URL = os.getenv(
    "MODEL_URL",
    "https://github.com/SanviShan25/RoadWatch/releases/download/v1.0/roadwatch_v1_v8s_640_e100.pt",
)
REPO_ROOT = Path(__file__).resolve().parents[2]  # .../RoadWatch


def _api_is_up() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).ok
    except requests.RequestException:
        return False


@st.cache_resource(show_spinner="Starting the detection backend (first load can take a minute)...")
def ensure_backend() -> bool:
    """Download the model if needed, start uvicorn once, and wait until /health answers."""
    if _api_is_up():
        return True

    model_path = Path(os.getenv("MODEL_PATH", Path(tempfile.gettempdir()) / "roadwatch_v1_v8s_640_e100.pt"))
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model_path)

    env = {**os.environ, "MODEL_PATH": str(model_path)}
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=REPO_ROOT,
        env=env,
    )

    for _ in range(90):  # wait up to 90 seconds
        if _api_is_up():
            return True
        time.sleep(1)
    return False
