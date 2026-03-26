# Multi-stage Dockerfile for the CiteXtral ML inference service
# Base image with CUDA 12.1 + cuDNN 8 for GPU-accelerated inference
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install Python 3.10 and system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    python3.10-venv \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Make python3.10 the default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# ---- builder stage: install dependencies ----
FROM base AS builder

WORKDIR /app

# Copy dependency specification first for better layer caching
COPY pyproject.toml ./

# Install all Python dependencies
RUN pip install --no-cache-dir \
    torch>=2.1.0 \
    --extra-index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir \
    transformers>=4.37.0 \
    tokenizers>=0.15.0 \
    accelerate>=0.27.0 \
    peft>=0.8.0 \
    datasets>=2.17.0 \
    evaluate>=0.4.0 \
    rouge-score>=0.1.2 \
    bitsandbytes>=0.42.0 \
    safetensors>=0.4.0 \
    wandb>=0.16.0 \
    boto3>=1.34.0 \
    pandas>=2.0.0 \
    numpy>=1.26.0 \
    PyYAML>=6.0 \
    tqdm>=4.66.0 \
    rapidfuzz>=3.0.0 \
    scipy>=1.12.0 \
    scikit-learn>=1.4.0 \
    fastapi>=0.109.0 \
    uvicorn[standard]>=0.27.0 \
    pydantic>=2.5.0

# ---- final stage ----
FROM builder AS final

WORKDIR /app

# Copy application source code
COPY factsumm/ ./factsumm/
COPY configs/ ./configs/

# Create non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser appuser
RUN chown -R appuser:appuser /app
USER appuser

# Expose FastAPI port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start the FastAPI inference server
CMD ["uvicorn", "factsumm.serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
