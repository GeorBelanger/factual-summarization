#!/usr/bin/env bash
# train.sh — Run CiteXtral training locally using Docker with GPU support.
#
# Usage:
#   bash scripts/train.sh [config_file] [model_name] [dataset_name]
#
# Examples:
#   bash scripts/train.sh                              # defaults
#   bash scripts/train.sh configs/default.yaml citeXtral tweetsumm
#   bash scripts/train.sh configs/default.yaml mixtralsumm tweetsumm

set -euo pipefail

CONFIG_FILE="${1:-configs/default.yaml}"
MODEL_NAME="${2:-citeXtral}"
DATASET_NAME="${3:-tweetsumm}"

IMAGE_NAME="factual-summarization-ml"
CONTAINER_NAME="factsumm-train-$(date +%Y%m%d-%H%M%S)"

echo "========================================"
echo "  Factual Summarization Training"
echo "========================================"
echo "  Config:   $CONFIG_FILE"
echo "  Model:    $MODEL_NAME"
echo "  Dataset:  $DATASET_NAME"
echo "========================================"

# Check Docker is available
if ! command -v docker &>/dev/null; then
  echo "ERROR: Docker is not installed or not in PATH." >&2
  exit 1
fi

# Check config file exists
if [ ! -f "$CONFIG_FILE" ]; then
  echo "ERROR: Config file not found: $CONFIG_FILE" >&2
  exit 1
fi

# Build the Docker image
echo ""
echo "Building Docker image: $IMAGE_NAME..."
docker build -t "$IMAGE_NAME" .

# Check for GPU availability
GPU_ARGS=""
if docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi &>/dev/null; then
  echo "GPU detected — enabling NVIDIA runtime."
  GPU_ARGS="--gpus all"
else
  echo "WARNING: No GPU detected. Training will run on CPU (very slow for Mixtral)."
fi

# Prepare environment variables
ENV_ARGS=()
[ -n "${HUGGINGFACE_TOKEN:-}" ] && ENV_ARGS+=(-e "HUGGINGFACE_TOKEN=$HUGGINGFACE_TOKEN")
[ -n "${WANDB_API_KEY:-}" ] && ENV_ARGS+=(-e "WANDB_API_KEY=$WANDB_API_KEY")
[ -n "${OPENAI_API_KEY:-}" ] && ENV_ARGS+=(-e "OPENAI_API_KEY=$OPENAI_API_KEY")

echo ""
echo "Starting training container: $CONTAINER_NAME"
echo ""

docker run \
  --rm \
  --name "$CONTAINER_NAME" \
  $GPU_ARGS \
  "${ENV_ARGS[@]}" \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "$(pwd)/configs:/app/configs:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  "$IMAGE_NAME" \
  python -m factsumm.summarizer \
    --model_name "$MODEL_NAME" \
    --dataset_name "$DATASET_NAME" \
    --config_file "$CONFIG_FILE"

echo ""
echo "Training complete. Results saved to outputs/."
