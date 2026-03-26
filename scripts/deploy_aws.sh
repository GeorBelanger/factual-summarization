#!/usr/bin/env bash
# deploy_aws.sh — Deploy CiteXtral to AWS SageMaker.
#
# Prerequisites:
#   - AWS CLI configured (aws configure) or IAM instance role
#   - SAGEMAKER_ROLE_ARN set (or passed as --role argument)
#   - S3 bucket created
#   - Python env with sagemaker SDK installed (pip install sagemaker)
#
# Usage:
#   bash scripts/deploy_aws.sh \
#     --bucket your-s3-bucket \
#     --endpoint factual-summarization-v1 \
#     [--model-artifact s3://bucket/path/model.tar.gz] \
#     [--role arn:aws:iam::123:role/SageMakerRole] \
#     [--region us-east-1] \
#     [--instance-type ml.g4dn.xlarge]

set -euo pipefail

# ---- Defaults ----
S3_BUCKET="${S3_BUCKET:-}"
ENDPOINT_NAME="factual-summarization-v1"
MODEL_ARTIFACT="${MODEL_ARTIFACT:-}"
ROLE_ARN="${SAGEMAKER_ROLE_ARN:-}"
REGION="${AWS_DEFAULT_REGION:-us-east-1}"
INSTANCE_TYPE="ml.g4dn.xlarge"
CONFIG_FILE="configs/default.yaml"

# ---- Parse arguments ----
while [[ $# -gt 0 ]]; do
  case $1 in
    --bucket)        S3_BUCKET="$2"; shift 2 ;;
    --endpoint)      ENDPOINT_NAME="$2"; shift 2 ;;
    --model-artifact) MODEL_ARTIFACT="$2"; shift 2 ;;
    --role)          ROLE_ARN="$2"; shift 2 ;;
    --region)        REGION="$2"; shift 2 ;;
    --instance-type) INSTANCE_TYPE="$2"; shift 2 ;;
    --config)        CONFIG_FILE="$2"; shift 2 ;;
    *)               echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# ---- Validate required args ----
if [ -z "$S3_BUCKET" ]; then
  echo "ERROR: --bucket is required (or set S3_BUCKET env var)." >&2
  exit 1
fi
if [ -z "$ROLE_ARN" ]; then
  echo "ERROR: --role is required (or set SAGEMAKER_ROLE_ARN env var)." >&2
  exit 1
fi

echo "========================================"
echo "  CiteXtral AWS SageMaker Deployment"
echo "========================================"
echo "  S3 bucket:     $S3_BUCKET"
echo "  Endpoint:      $ENDPOINT_NAME"
echo "  Role:          $ROLE_ARN"
echo "  Region:        $REGION"
echo "  Instance type: $INSTANCE_TYPE"
echo "========================================"

# ---- Activate Python environment ----
if [ -d ".venv" ]; then
  source .venv/bin/activate
  echo "Activated Python environment: .venv"
elif [ -d "venv" ]; then
  source venv/bin/activate
  echo "Activated Python environment: venv"
else
  echo "No Python virtual environment found. Using system Python."
fi

# ---- Step 1: Launch training job (if no model artifact provided) ----
if [ -z "$MODEL_ARTIFACT" ]; then
  echo ""
  echo "No model artifact specified. Launching SageMaker training job..."
  JOB_NAME=$(python infra/aws/sagemaker_train.py \
    --config "$CONFIG_FILE" \
    --s3-bucket "$S3_BUCKET" \
    --role "$ROLE_ARN" \
    --region "$REGION" \
    2>&1 | grep "Training job" | awk '{print $NF}')

  if [ -z "$JOB_NAME" ]; then
    echo "ERROR: Could not determine training job name." >&2
    exit 1
  fi

  echo "Training job launched: $JOB_NAME"
  echo "Waiting for job to complete..."

  aws sagemaker wait training-job-completed-or-stopped \
    --training-job-name "$JOB_NAME" \
    --region "$REGION"

  JOB_STATUS=$(aws sagemaker describe-training-job \
    --training-job-name "$JOB_NAME" \
    --query "TrainingJobStatus" \
    --output text \
    --region "$REGION")

  if [ "$JOB_STATUS" != "Completed" ]; then
    echo "ERROR: Training job finished with status: $JOB_STATUS" >&2
    exit 1
  fi

  MODEL_ARTIFACT=$(aws sagemaker describe-training-job \
    --training-job-name "$JOB_NAME" \
    --query "ModelArtifacts.S3ModelArtifacts" \
    --output text \
    --region "$REGION")

  echo "Training complete. Model artifact: $MODEL_ARTIFACT"
fi

# ---- Step 2: Deploy to SageMaker endpoint ----
echo ""
echo "Deploying model to endpoint: $ENDPOINT_NAME"

python infra/aws/sagemaker_deploy.py \
  --model-artifact "$MODEL_ARTIFACT" \
  --endpoint-name "$ENDPOINT_NAME" \
  --role "$ROLE_ARN" \
  --instance-type "$INSTANCE_TYPE" \
  --region "$REGION" \
  --test

echo ""
echo "========================================"
echo "  Deployment complete!"
echo "  Endpoint: $ENDPOINT_NAME"
echo "  Region:   $REGION"
echo "========================================"
echo ""
echo "Test with:"
echo "  python infra/aws/sagemaker_deploy.py --endpoint-name $ENDPOINT_NAME --test"
echo ""
echo "To avoid ongoing costs, delete the endpoint when done:"
echo "  aws sagemaker delete-endpoint --endpoint-name $ENDPOINT_NAME --region $REGION"
