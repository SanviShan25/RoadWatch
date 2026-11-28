from fastapi.testclient import TestClient
import numpy as np
import cv2

from RoadWatch.api import main

client = TestClient(main.app)


def _png_bytes():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_detect_rejects_unsupported_extension():
    response = client.post(
        "/detect",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_detect_image_returns_detection_schema(monkeypatch):
    monkeypatch.setattr(
        main,
        "run_inference",
        lambda image: [{
            "class": "D40",
            "class_name": "Pothole",
            "confidence": 0.82,
            "box": [1.0, 2.0, 30.0, 40.0],
        }],
    )
    response = client.post(
        "/detect",
        files={"file": ("road.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["detections"][0]["class"] == "D40"
    assert body["counts"]["D40"] == 1


def test_report_returns_annotated_image_and_counts(monkeypatch):
    monkeypatch.setattr(main, "run_inference", lambda image: [])
    response = client.post(
        "/report",
        files=[("files", ("road.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_images"] == 1
    assert body["total_counts"]["D00"] == 0
    assert body["images"][0]["annotated_image"].startswith("data:image/jpeg;base64,")
