# RoadWatch API (Arnav's backend)

FastAPI backend for RoadWatch road-damage detection. It provides a health check, image/video detection, and image-based reports with counts and annotated images.

## Folder structure

```text
api/
├── __init__.py
├── main.py
├── requirements.txt
├── README.md
└── tests/
    └── test_api.py
```

## 1. Install

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r api/requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r api/requirements.txt
```

## 2. Configure the trained model

Download `roadwatch_v1_v8s_640_e100.pt` from the team's GitHub release:
https://github.com/SanviShan25/RoadWatch/releases/tag/v1.0

Keep the weights outside Git tracking (the `.gitignore` excludes common model-weight files). Set `MODEL_PATH` to the full local path.

Windows PowerShell example:

```powershell
$env:MODEL_PATH="C:\models\roadwatch_v1_v8s_640_e100.pt"
$env:CONFIDENCE_THRESHOLD="0.25"
```

macOS/Linux example:

```bash
export MODEL_PATH="/path/to/roadwatch_v1_v8s_640_e100.pt"
export CONFIDENCE_THRESHOLD="0.25"
```

The API starts without loading the model; `/health` remains available. Detection endpoints return HTTP 503 with a clear message if the model path is missing or invalid.

## 3. Run the API

Run from the repository root:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- Health: http://localhost:8000/health
- Interactive API docs: http://localhost:8000/docs

## 4. Endpoints

### `GET /health`

Example response:

```json
{"status":"ok","model_configured":true}
```

### `POST /detect`

Send one image or a short video as multipart form data using the field name `file`.

Image example with curl:

```bash
curl -X POST "http://localhost:8000/detect" -F "file=@road.jpg"
```

Example response:

```json
{
  "filename": "road.jpg",
  "timestamp": "2026-11-28T12:00:00+00:00",
  "detections": [
    {
      "class": "D40",
      "class_name": "Pothole",
      "confidence": 0.82,
      "box": [120.5, 80.0, 340.2, 260.7]
    }
  ],
  "counts": {"D00": 0, "D10": 0, "D20": 0, "D40": 1}
}
```

Video example:

```bash
curl -X POST "http://localhost:8000/detect" -F "file=@road_clip.mp4"
```

Videos are limited to 50 MB and 60 seconds. The API samples up to approximately 2 frames per second. Each video detection includes `timestamp_seconds`.

### `POST /report`

Send one or more images (maximum 10) as multipart form data. Use the repeated field name `files`.

```bash
curl -X POST "http://localhost:8000/report" \
  -F "files=@road1.jpg" \
  -F "files=@road2.jpg"
```

The response includes per-image detections, per-image counts, UTC timestamps, total counts, and an annotated JPEG encoded as a `data:image/jpeg;base64,...` URL for each image.

## 5. Detection classes

The class indices must match the trained model's class order:

| Model class index | Code | Name |
|---:|---|---|
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole |

Default confidence threshold: `0.25`. Set `CONFIDENCE_THRESHOLD=0.15` or `0.20` to return more candidate detections.

## 6. Limits and errors

- `/detect`: JPG, JPEG, PNG, BMP, WEBP images (maximum 10 MB); MP4, AVI, MOV, MKV videos (maximum 50 MB, up to 60 seconds).
- `/report`: up to 10 images, maximum 10 MB each.
- Unsupported file types return HTTP 415.
- Invalid/empty uploads return HTTP 400.
- Oversized uploads return HTTP 413.
- Missing model configuration returns HTTP 503.
- Model inference errors return HTTP 500.

## 7. Run tests

Install test dependencies:

```bash
pip install pytest httpx
```

Run:

```bash
pytest -q
```

Tests mock model inference, so they do not require downloading the `.pt` weights.

## Integration note for the UI

`/detect` accepts the multipart field `file`. `/report` accepts repeated multipart fields named `files`. Detection boxes use `[x1, y1, x2, y2]` pixel coordinates. The `class` field contains the dataset code (`D00`, `D10`, `D20`, `D40`); `class_name` contains its readable label.
