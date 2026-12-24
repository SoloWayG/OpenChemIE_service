ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.1.1-runtime-ubuntu22.04
FROM ${CUDA_RUNTIME_IMAGE}

ARG APP_DIR=/app
WORKDIR "$APP_DIR"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    git \
    libpoppler-cpp-dev \
    libsm6 \
    libxext6 \
    libxrender1 \
    pkg-config \
    poppler-utils \
    python3-dev \
    python3-pip && \
    ln -sf /usr/bin/python3 /usr/bin/python && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

ENV PYTHONPATH="$APP_DIR"
ENV CUDA_VISIBLE_DEVICES=0

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]
