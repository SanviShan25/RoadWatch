from __future__ import annotations

import base64
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="RoadWatch API",
    description="Road damage detection API powered by a YOLO model.",
    version="1.0.0",
)

# The UI may run on a different local port during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_REPORT_IMAGES = 10
MAX_VIDEO_SECONDS = 60
IMAGE_SIZE = 640

CLASS_INFO = {
    0: ("D00", "Longitudinal crack"),
    1: ("D10", "Transverse crack"),
    2: ("D20", "Alligator crack"),
    3: ("D40", "Pothole"),
}

_model = None


def get_model():
    """Load the trained YOLO model once, using MODEL_PATH from the environment."""
    global _model
    if _model is None:
        model_path = os.getenv("MODEL_PATH")
        if not model_path:
            raise HTTPException(
                status_code=503,
                detail="The detection model is not configured. Set MODEL_PATH to the .pt file.",
            )
        if not Path(model_path).is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Model file not found at MODEL_PATH: {model_path}",
            )
        try:
            from ultralytics import YOLO
            _model = YOLO(model_path)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not load YOLO model: {exc}") from exc
    return _model


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    data = await upload.read(max_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File is too large. Maximum allowed size is {max_bytes // (1024 * 1024)} MB.",
        )
    return data


def _decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    return image


def run_inference(image: np.ndarray) -> list[dict[str, Any]]:
    """Run YOLO and return normalized detections for one OpenCV image."""
    model = get_model()
    try:
        results = model.predict(
            source=image,
            conf=float(os.getenv("CONFIDENCE_THRESHOLD", "0.25")),
            imgsz=IMAGE_SIZE,
            verbose=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc

    detections: list[dict[str, Any]] = []
    if not results:
        return detections

    boxes = results[0].boxes
    if boxes is None:
        return detections

    coordinates = boxes.xyxy.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    class_ids = boxes.cls.cpu().tolist()

    for coords, confidence, class_id in zip(coordinates, confidences, class_ids):
        class_index = int(class_id)
        code, label = CLASS_INFO.get(class_index, (f"CLASS_{class_index}", f"Class {class_index}"))
        detections.append({
            "class": code,
            "class_name": label,
            "confidence": round(float(confidence), 4),
            "box": [round(float(value), 2) for value in coords],
        })
    return detections


def _annotate(image: np.ndarray, detections: list[dict[str, Any]]) -> bytes:
    output = image.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in item["box"]]
        caption = f'{item["class"]} {item["confidence"]:.2f}'
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(output, caption, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
    ok, encoded = cv2.imencode(".jpg", output)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode annotated image.")
    return encoded.tobytes()


def _image_data_url(image_bytes: bytes) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _counts(detections: list[dict[str, Any]]) -> dict[str, int]:
    counts = {code: 0 for code, _ in CLASS_INFO.values()}
    for item in detections:
        code = item["class"]
        counts[code] = counts.get(code, 0) + 1
    return counts


@app.get("/health")
def health():
    """Lightweight health check; does not force-load the model."""
    return {"status": "ok", "model_configured": bool(os.getenv("MODEL_PATH"))}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """Detect damage in one image or sample a short video at up to 2 FPS."""
    extension = Path(file.filename or "").suffix.lower()

    if extension in IMAGE_EXTENSIONS:
        data = await _read_upload(file, MAX_IMAGE_BYTES)
        image = _decode_image(data)
        detections = run_inference(image)
        return {
            "filename": file.filename,
            "timestamp": _timestamp(),
            "detections": detections,
            "counts": _counts(detections),
        }

    if extension in VIDEO_EXTENSIONS:
        data = await _read_upload(file, MAX_VIDEO_BYTES)
        suffix = extension
        temp_path = None
        sampled_detections: list[dict[str, Any]] = []
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                temp.write(data)
                temp_path = temp.name

            capture = cv2.VideoCapture(temp_path)
            if not capture.isOpened():
                raise HTTPException(status_code=400, detail="The uploaded file is not a readable video.")

            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 0 else 1.0
            frame_interval = max(1, int(round(fps / 2.0)))  # at most about 2 frames/second
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                elapsed = frame_index / fps
                if elapsed > MAX_VIDEO_SECONDS:
                    break
                if frame_index % frame_interval == 0:
                    detections = run_inference(frame)
                    for item in detections:
                        item["timestamp_seconds"] = round(elapsed, 2)
                    sampled_detections.extend(detections)
                frame_index += 1
            capture.release()
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        return {
            "filename": file.filename,
            "sampled_frames_per_second": 2,
            "detections": sampled_detections,
            "counts": _counts(sampled_detections),
        }

    raise HTTPException(
        status_code=415,
        detail="Unsupported file type. Upload an image (JPG, PNG, WEBP, BMP) or video (MP4, AVI, MOV, MKV).",
    )


@app.post("/report")
async def report(files: list[UploadFile] = File(...)):
    """Create an image report with per-image detections, counts and annotated images."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one image.")
    if len(files) > MAX_REPORT_IMAGES:
        raise HTTPException(status_code=400, detail=f"Upload at most {MAX_REPORT_IMAGES} images per report.")

    total_counts = {code: 0 for code, _ in CLASS_INFO.values()}
    image_reports = []

    for upload in files:
        extension = Path(upload.filename or "").suffix.lower()
        if extension not in IMAGE_EXTENSIONS:
            raise HTTPException(status_code=415, detail=f"{upload.filename}: only image files are accepted by /report.")
        data = await _read_upload(upload, MAX_IMAGE_BYTES)
        image = _decode_image(data)
        detections = run_inference(image)
        counts = _counts(detections)
        for code, count in counts.items():
            total_counts[code] += count

        annotated = _annotate(image, detections)
        image_reports.append({
            "filename": upload.filename,
            "timestamp": _timestamp(),
            "detections": detections,
            "counts": counts,
            "annotated_image": _image_data_url(annotated),
        })

    return {
        "total_images": len(image_reports),
        "generated_at": _timestamp(),
        "total_counts": total_counts,
        "images": image_reports,
    }
