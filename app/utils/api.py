import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"


def check_api_health():
    """Check whether the FastAPI backend is running."""

    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:
        return None


def detect_image(image_file):
    """Send an image to the FastAPI detection endpoint."""

    try:
        image_file.seek(0)

        files = {
            "file": (
                image_file.name,
                image_file.getvalue(),
                image_file.type
            )
        }

        response = requests.post(
            f"{API_BASE_URL}/detect",
            files=files,
            timeout=120
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Image detection API error: {error}")

        return None


def detect_video(video_file):
    """Send a video to the FastAPI detection endpoint."""

    try:
        video_file.seek(0)

        files = {
            "file": (
                video_file.name,
                video_file.getvalue(),
                video_file.type
            )
        }

        response = requests.post(
            f"{API_BASE_URL}/detect",
            files=files,
            timeout=300
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Video detection API error: {error}")

        return None