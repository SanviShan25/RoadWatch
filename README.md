# RoadWatch — AI-Powered Road Damage Detection

RoadWatch is a computer-vision application that detects and classifies road-surface damage in uploaded images and videos. It combines a **Streamlit frontend**, a **FastAPI backend**, and a trained **YOLOv8s** object-detection model.

The application provides image and video analysis, annotated image previews, detection confidence scores, damage summaries, session-based reports, and CSV/PNG exports.

> **Project status:** The Streamlit frontend, FastAPI integration, and local inference workflow have been implemented. Model performance figures below are the team's reported test results; detections on new media can vary.

---

## Contents

- [Features](#features)
- [Damage classes](#damage-classes)
- [System architecture](#system-architecture)
- [Model and evaluation](#model-and-evaluation)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation and setup](#installation-and-setup)
- [Run RoadWatch](#run-roadwatch)
- [Using the application](#using-the-application)
- [API overview](#api-overview)
- [Dataset preparation](#dataset-preparation)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Contributors and responsibilities](#contributors-and-responsibilities)

---

## Features

### Streamlit frontend

- **Home:** Project introduction, navigation shortcuts, damage-class overview, and workflow summary.
- **Dashboard:** Session metrics, damage distribution, damage-class chart, and backend/model status.
- **Image Detection:** Upload JPG, JPEG, PNG, or WEBP images; view original and annotated images; inspect damage classes, bounding boxes, and confidence scores; download annotated images as PNG.
- **Video Detection:** Upload and preview supported videos; run sampled-frame detection; review returned summary metrics, damage distribution, timeline/details where detections are available, and download detection data where provided by the UI.
- **Reports:** Review current-session image-analysis statistics, category totals, analysis history, and export the history as CSV.
- **About & Model:** Review the model configuration, damage classes, reported test metrics, and application workflow.

### Backend and inference

- FastAPI health endpoint for checking API/model configuration.
- Image and video inference through the configured YOLOv8 model.
- Structured detection results containing class, confidence, and bounding-box coordinates.
- Video detections include timestamps for detected frames.
- Configurable confidence threshold.

---

## Damage classes

RoadWatch uses four selected classes from the RDD2022 India dataset.

| Model class index | Code | Damage class |
|---:|---|---|
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole |

The class-index order must remain consistent between the dataset YAML files, trained model, backend, and frontend.

---

## System architecture

```text
User
 │
 ▼
Streamlit UI
(Home, Dashboard, Image Detection, Video Detection, Reports)
 │
 │ HTTP requests
 ▼
FastAPI backend
 │
 │ Loads configured model weights
 ▼
YOLOv8s inference
 │
 │ Detection results: class, confidence, bounding box,
 │ and video timestamp when applicable
 ▼
FastAPI response
 │
 ▼
Streamlit results, visualisations and exports
```

The Streamlit frontend communicates with the FastAPI service. The backend is responsible for model inference; the frontend displays and summarises the returned results.

---

## Model and evaluation

| Item | Project configuration |
|---|---|
| Model | YOLOv8s |
| Model weights | `roadwatch_v1_v8s_640_e100.pt` |
| Input size | 640 × 640 |
| Training run | 100 epochs |
| Default confidence threshold | 0.25 |

### Reported test-set metrics

| Metric | Result |
|---|---:|
| mAP50 | 38.07% |
| Precision | 56.41% |
| Recall | 36.55% |

These are the team's reported test results. They are not a guarantee of performance on every image or video. In particular, a result containing zero detections does **not** prove that the road is free of damage.

### Model weights

The trained `.pt` file is not stored in the Git repository. Download `roadwatch_v1_v8s_640_e100.pt` from the team's GitHub release:

- [RoadWatch v1.0 model release](https://github.com/SanviShan25/RoadWatch/releases/tag/v1.0)

Keep the downloaded weights in a local `weights/` directory (or another location of your choice), and configure `MODEL_PATH` to its absolute path.

---

## Repository structure

The application and API are organised as follows. Dataset files and model weights are kept outside Git tracking.

```text
RoadWatch/
├── api/
│   ├── __init__.py
│   ├── main.py
│   ├── requirements.txt
│   ├── README.md
│   └── tests/
├── app/
│   ├── app.py
│   ├── requirements.txt
│   └── utils/
│       └── api.py
├── dataset_pipeline/
│   ├── data.yaml
│   ├── data_grouped.yaml
│   └── scripts/
├── weights/                 # local only; not committed
│   └── roadwatch_v1_v8s_640_e100.pt
├── data/                    # local datasets; not committed
├── .gitignore
└── README.md
```

Some folders, such as `weights/` and `data/`, may need to be created locally after cloning. The exact repository may contain additional dataset-pipeline scripts and supporting files.

---

## Requirements

- Python 3.10 or newer (the project has been run locally with Python 3.14; compatibility can depend on installed package versions).
- Git.
- Internet connection for initial package installation and model-weight download.
- A local copy of `roadwatch_v1_v8s_640_e100.pt`.
- Packages listed in:
  - `api/requirements.txt`
  - `app/requirements.txt`

The API dependencies include FastAPI, Uvicorn, Ultralytics, and the supporting inference/image-processing libraries. The frontend dependencies include Streamlit, Requests, Pillow, Pandas, and Plotly.

---

## Installation and setup

Run the following commands from the repository root.

### 1. Clone the repository

```powershell
git clone <YOUR-ROADWATCH-REPOSITORY-URL>
cd RoadWatch
```

If you already have the repository locally, open PowerShell in the existing `RoadWatch` folder instead.

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for the current terminal session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 3. Install API dependencies

```powershell
pip install -r api/requirements.txt
```

### 4. Install frontend dependencies

```powershell
pip install -r app/requirements.txt
```

If your repository does not contain `app/requirements.txt`, install the frontend packages directly:

```powershell
pip install streamlit requests pillow pandas plotly
```

### 5. Download and configure the model weights

Download `roadwatch_v1_v8s_640_e100.pt` from the [v1.0 release](https://github.com/SanviShan25/RoadWatch/releases/tag/v1.0).

For example, if the file is saved to `C:\Projects\RoadWatch\weights\roadwatch_v1_v8s_640_e100.pt`, configure the environment variables in the API terminal:

```powershell
$env:MODEL_PATH = "C:\Projects\RoadWatch\weights\roadwatch_v1_v8s_640_e100.pt"
$env:CONFIDENCE_THRESHOLD = "0.25"
```

Set `MODEL_PATH` to the actual full path on your computer. These environment variables apply to the current PowerShell terminal session; set them again whenever you open a new API terminal.

---

## Run RoadWatch

RoadWatch uses two services. Start them in **two separate PowerShell terminals**, with the virtual environment activated in each.

### Terminal 1 — FastAPI backend

From the repository root:

```powershell
$env:MODEL_PATH = "C:\Projects\RoadWatch\weights\roadwatch_v1_v8s_640_e100.pt"
$env:CONFIDENCE_THRESHOLD = "0.25"
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Replace the model path with your actual local path.

Check the API:

- Health check: http://127.0.0.1:8000/health
- Interactive API documentation: http://127.0.0.1:8000/docs

A healthy response with the model configured should look similar to:

```json
{
  "status": "ok",
  "model_configured": true
}
```

### Terminal 2 — Streamlit frontend

From the repository root:

```powershell
streamlit run app/app.py
```

Open the local Streamlit URL printed in the terminal (usually http://localhost:8501).

**Keep both terminals running** while using the application. The frontend needs the FastAPI backend to perform detection.

---

## Using the application

1. Open the Streamlit URL in your browser.
2. Check the sidebar status indicators to confirm that the backend and model are available.
3. Choose **Image Detection** to upload a road image, run analysis, and inspect the annotated result.
4. Choose **Video Detection** to upload a supported video and review detections returned from sampled frames.
5. Open **Dashboard** or **Reports** to review current-session image-analysis statistics.
6. Use the available download controls to export annotated images or report data.

### Important note about reports

The current Reports page uses Streamlit session state for image-analysis history. It is intended for the current running session and is not permanent database-backed storage. Restarting the app or starting a fresh session can reset these statistics. Video results are presented on the Video Detection page and are not included in the image-session totals.

---

## API overview

The API base URL for local development is `http://127.0.0.1:8000`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API and model configuration |
| POST | `/detect` | Detect road damage in an uploaded image or video |
| POST | `/report` | Generate image-based detection reports for uploaded images |

### `GET /health`

Checks whether the API is running and whether a model is configured.

### `POST /detect`

Accepts one uploaded file using the multipart form field `file`.

Example image request:

```bash
curl -X POST "http://127.0.0.1:8000/detect" -F "file=@road.jpg"
```

Example video request:

```bash
curl -X POST "http://127.0.0.1:8000/detect" -F "file=@road_clip.mp4"
```

Video processing is limited to 50 MB and 60 seconds, with approximately 2 frames sampled per second. Video detection entries include `timestamp_seconds`.

### `POST /report`

Accepts up to 10 images using repeated multipart form fields named `files`.

```bash
curl -X POST "http://127.0.0.1:8000/report" \
  -F "files=@road1.jpg" \
  -F "files=@road2.jpg"
```

See [`api/README.md`](api/README.md) for the detailed API contract, request/response examples, file limits, error codes, and test instructions.

---

## Dataset preparation

The project dataset was derived from the **RDD2022 (Road Damage Dataset 2022) — India subset**.

The dataset pipeline includes:

- Inspection and validation of the original images and XML annotations.
- Selection of D00, D10, D20, and D40.
- Conversion from Pascal VOC XML annotations to YOLO format.
- Inclusion of negative images with empty YOLO label files.
- Creation of train, validation, and test subsets.
- Duplicate and near-duplicate investigation.
- A separate group-aware split that keeps the four visually reviewed candidate groups together.

### Grouped dataset summary

| Subset | Images | Positive images | Negative images |
|---|---:|---:|---:|
| Training | 5,001 | 2,256 | 2,745 |
| Validation | 1,429 | 645 | 784 |
| Testing | 714 | 322 | 392 |
| **Total** | **7,144** | **3,223** | **3,921** |

The group-aware dataset configuration is `dataset_pipeline/data_grouped.yaml`. The original dataset configuration is `dataset_pipeline/data.yaml`.

**Dataset caveat:** The near-duplicate review documented in the dataset pipeline covered four high-priority candidate pairs. It does not establish that all related-scene or near-duplicate leakage has been eliminated. The test subset was created from the labelled training data used in this pipeline; it is not the official unlabelled RDD2022 test set.

For the detailed preparation methodology, validation results, class distributions, scripts, and dataset limitations, see the dataset-pipeline documentation and configuration files in `dataset_pipeline/`.

---

## Limitations

- Model detections depend on image quality, camera angle, lighting, road conditions, and the confidence threshold.
- A zero-detection result is not proof that the road is undamaged.
- The reported test metrics indicate that model predictions are imperfect; results should be reviewed rather than treated as ground truth.
- Video processing samples frames at approximately 2 FPS, so damage appearing briefly between sampled frames may not be detected.
- Video upload limits are 50 MB and 60 seconds in the API.
- Reports and image history are session-based and are not persisted to a database.
- The current frontend does not provide permanent user accounts or long-term report storage.

---

## Troubleshooting

### Backend status is disconnected

- Confirm that the FastAPI terminal is still running.
- Open http://127.0.0.1:8000/health.
- Confirm that the frontend API configuration points to the local API address.

### `model_configured` is `false`

- Confirm that the `.pt` file has been downloaded.
- Check that `MODEL_PATH` points to the correct full file path.
- Set the environment variable in the same terminal used to start Uvicorn.
- Restart the API after changing the environment variable.

### Detection endpoint returns HTTP 503

The model may not be configured or the configured weights may not be available. Check the API terminal and `/health` response.

### Video upload is rejected

Check that the file uses a supported video format and is within the API limits of 50 MB and 60 seconds.

### Streamlit cannot import a package

Activate the project virtual environment and install both dependency files:

```powershell
pip install -r api/requirements.txt
pip install -r app/requirements.txt
```

---

## Contributors and responsibilities

RoadWatch is a collaborative project with separate workstreams for dataset preparation, model development, backend/API integration, and frontend/UI development.

The frontend work includes the Streamlit application, page navigation, image/video result presentation, session-based reports, and UI documentation. Dataset, model, and backend components are maintained by their respective team contributors.

---

## License

Add the license selected by the project team before distributing or reusing this repository. Dataset and model-weight redistribution may be subject to their respective source and release terms.
