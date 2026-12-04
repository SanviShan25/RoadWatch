# RoadWatch: Streamlit UI + FastAPI backend + YOLOv8s model in one CPU container.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# System libraries OpenCV needs
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first (much smaller than the default CUDA build)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Python dependencies for UI + API
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# Model weights from the v1.0 GitHub release (not stored in the repo)
RUN mkdir -p /models && python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/SanviShan25/RoadWatch/releases/download/v1.0/roadwatch_v1_v8s_640_e100.pt', '/models/roadwatch_v1_v8s_640_e100.pt')"
ENV MODEL_PATH=/models/roadwatch_v1_v8s_640_e100.pt \
    CONFIDENCE_THRESHOLD=0.25

# Application code
COPY api/ api/
COPY app/ app/

EXPOSE 8501
# The Streamlit app starts the FastAPI backend on 127.0.0.1:8000 by itself (app/utils/backend.py)
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
