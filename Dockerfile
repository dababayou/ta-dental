# Server prototipe web (Render free atau host Docker lain).
# Render free: 512 MB RAM dan 0,1 CPU, jadi torch dibatasi 1 thread.
FROM python:3.13-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    YOLO_OFFLINE=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# pustaka sistem yang dibutuhkan opencv-python (libGL dan glib)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/ta-dental
COPY requirements-server.txt .
RUN pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-server.txt

COPY app ./app
COPY static ./static
COPY model ./model

EXPOSE 8000
# Render memberi port lewat variabel PORT
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
