"""
AWS SageMaker training job launcher for CiteXtral fine-tuning.

Uploads training data to S3, launches a PyTorch SageMaker estimator on a
GPU instance, and sets up CloudWatch metric logging. Model artifacts are
automatically saved to S3 by SageMaker upon job completion.

Usage:
    python infra/aws/sagemaker_train.py \
        --config configs/default.yaml \
        --s3-bucket your-bucket-name \
        --role arn:aws:iam::123456789:role/SageMakerRole \
        [--instance-type ml.p3.2xlarge] \
        [--job-name factual-summ-train]
"""

import argparse
import logging
import os
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

import boto3
import yaml
from sagemaker.pytorch import PyTorch
from sagemaker.session import Session

from infra.aws.cloudwatch_logger import CloudWatchLogger

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def upload_data_to_s3(
    local_data_dir: str,
    s3_bucket: str,
    s3_prefix: str,
    session: Session,
) -> str:
    """
    Upload a local data directory to S3 and return the S3 URI.

    Parameters
    ----------
    local_data_dir : str
        Path to local directory containing training data.
    s3_bucket : str
        Target S3 bucket name.
    s3_prefix : str
        S3 key prefix under which to upload data.
    session : sagemaker.Session
        Active SageMaker session.

    Returns
    -------
    str
        S3 URI of the uploaded data (e.g., s3://bucket/prefix/data).
    """
    s3_uri = session.upload_data(
        path=local_data_dir,
        bucket=s3_bucket,
        key_prefix=s3_prefix,
    )
    logger.info(f"Training data uploaded to: {s3_uri}")
    return s3_uri


def upload_source_code_to_s3(
    s3_bucket: str,
    s3_prefix: str,
    boto_session,
) -> str:
    """
    Package the factsumm source code and upload it to S3 for use as a
    SageMaker source_dir.

    Parameters
    ----------
    s3_bucket : str
        Target S3 bucket name.
    s3_prefix : str
        S3 key prefix for the source tarball.
    boto_session : boto3.Session
        Active boto3 session.

    Returns
    -------
    str
        S3 URI of the uploaded source tarball.
    """
    s3_client = boto_session.client("s3")
    with tempfile.TemporaryDirectory() as tmpdir:
        tarball_path = os.path.join(tmpdir, "source.tar.gz")
        with tarfile.open(tarball_path, "w:gz") as tar:
            tar.add("factsumm", arcname="factsumm")
            tar.add("pyproject.toml", arcname="pyproject.toml")

        s3_key = f"{s3_prefix}/source/source.tar.gz"
        s3_client.upload_file(tarball_path, s3_bucket, s3_key)
        s3_uri = f"s3://{s3_bucket}/{s3_key}"

    logger.info(f"Source code uploaded to: {s3_uri}")
    return s3_uri


def launch_training_job(
    config_path: str,
    s3_bucket: str,
    role_arn: str,
    instance_type: str = "ml.p3.2xlarge",
    job_name: str = None,
    region: str = "us-east-1",
) -> str:
    """
    Launch a SageMaker PyTorch training job for CiteXtral fine-tuning.

    Parameters
    ----------
    config_path : str
        Path to the YAML config file.
    s3_bucket : str
        S3 bucket for data, artifacts, and code.
    role_arn : str
        IAM role ARN with SageMaker and S3 permissions.
    instance_type : str
        SageMaker instance type (default: ml.p3.2xlarge).
    job_name : str, optional
        Custom job name. Auto-generated from timestamp if not provided.
    region : str
        AWS region.

    Returns
    -------
    str
        SageMaker training job name.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    boto_session = boto3.Session(region_name=region)
    sagemaker_session = Session(boto_session=boto_session)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if job_name is None:
        job_name = f"factual-summ-{timestamp}"

    s3_prefix = f"factual-summarization/{timestamp}"

    # Upload training data
    data_dir = config.get("local_data_path", "data/")
    if os.path.exists(data_dir):
        data_s3_uri = upload_data_to_s3(
            data_dir, s3_bucket, f"{s3_prefix}/data", sagemaker_session
        )
    else:
        data_s3_uri = f"s3://{s3_bucket}/{s3_prefix}/data"
        logger.warning(f"Local data dir '{data_dir}' not found. Using S3 URI: {data_s3_uri}")

    # Map config values to SageMaker hyperparameters (all must be str/int/float)
    hyperparameters = {
        "model_name": config.get("model_name", "citeXtral"),
        "dataset_name": config.get("dataset_name", "tweetsumm"),
        "num_examples_to_train": config.get("num_examples_to_train", 301),
        "num_examples_to_evaluate": config.get("num_examples_to_evaluate", 110),
        "max_new_tokens": config.get("max_new_tokens", 450),
        "learning_rate": config.get("learning_rate", 2e-5),
        "max_steps": config.get("max_steps", 1000),
        "logging_steps": config.get("logging_steps", 10),
        "save_steps": config.get("save_steps", 100),
        "eval_steps": config.get("eval_steps", 100),
        "per_device_train_batch_size": config.get("per_device_train_batch_size", 1),
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps", 4),
        "num_cycles": config.get("num_cycles", 2),
        "unlabeled_examples_to_consider": config.get("unlabeled_examples_to_consider", 100),
        "confidence_threshold": config.get("confidence_threshold", 0.8),
        "early_stopping_patience": config.get("early_stopping_patience", 3),
        "model_max_length": config.get("model_max_length", 2000),
        "assessment_model": config.get("assessment_model", "gpt"),
    }

    # Configure metric definitions for CloudWatch
    metric_definitions = [
        {"Name": "train:loss", "Regex": r"'loss': ([0-9\.]+)"},
        {"Name": "eval:loss", "Regex": r"'eval_loss': ([0-9\.]+)"},
        {"Name": "eval:rouge1", "Regex": r"'eval_rouge1': ([0-9\.]+)"},
        {"Name": "eval:rouge2", "Regex": r"'eval_rouge2': ([0-9\.]+)"},
        {"Name": "eval:rougeL", "Regex": r"'eval_rougeL': ([0-9\.]+)"},
    ]

    # Create the SageMaker PyTorch estimator
    estimator = PyTorch(
        entry_point="factsumm/summarizer.py",
        source_dir=".",
        role=role_arn,
        instance_type=instance_type,
        instance_count=1,
        framework_version="2.1.0",
        py_version="py310",
        hyperparameters=hyperparameters,
        metric_definitions=metric_definitions,
        output_path=f"s3://{s3_bucket}/{s3_prefix}/model",
        checkpoint_s3_uri=f"s3://{s3_bucket}/{s3_prefix}/checkpoints",
        enable_sagemaker_metrics=True,
        sagemaker_session=sagemaker_session,
        environment={
            "WANDB_PROJECT": "factual-summarization-sagemaker",
            "TRANSFORMERS_CACHE": "/tmp/hf_cache",
        },
        volume_size=100,  # GB
        max_run=86400,    # 24 hours max
    )

    logger.info(f"Launching SageMaker training job: {job_name}")
    logger.info(f"Instance type: {instance_type}")
    logger.info(f"Data URI: {data_s3_uri}")

    estimator.fit(
        inputs={"training": data_s3_uri},
        job_name=job_name,
        wait=False,  # Return immediately; monitor via CloudWatch or SageMaker console
    )

    model_artifact_uri = f"s3://{s3_bucket}/{s3_prefix}/model/{job_name}/output/model.tar.gz"
    logger.info(f"Training job launched. Job name: {job_name}")
    logger.info(f"Model artifacts will be saved to: {model_artifact_uri}")
    logger.info(
        f"Monitor at: https://console.aws.amazon.com/sagemaker/home?region={region}"
        f"#/jobs/{job_name}"
    )

    # Log launch event to CloudWatch
    cw_logger = CloudWatchLogger(
        log_group="factual-summarization",
        log_stream=f"sagemaker-jobs/{job_name}",
        region=region,
    )
    cw_logger.log_metric("job_launched", 1.0, step=0)

    return job_name


def main():
    parser = argparse.ArgumentParser(description="Launch a SageMaker training job.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--s3-bucket",
        type=str,
        required=True,
        help="S3 bucket for data and model artifacts.",
    )
    parser.add_argument(
        "--role",
        type=str,
        default=os.environ.get("SAGEMAKER_ROLE_ARN"),
        help="SageMaker IAM role ARN.",
    )
    parser.add_argument(
        "--instance-type",
        type=str,
        default="ml.p3.2xlarge",
        help="SageMaker instance type (default: ml.p3.2xlarge).",
    )
    parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        help="Custom SageMaker job name.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        help="AWS region.",
    )

    args = parser.parse_args()

    if not args.role:
        parser.error(
            "No IAM role provided. Set --role or the SAGEMAKER_ROLE_ARN env variable."
        )

    job_name = launch_training_job(
        config_path=args.config,
        s3_bucket=args.s3_bucket,
        role_arn=args.role,
        instance_type=args.instance_type,
        job_name=args.job_name,
        region=args.region,
    )
    print(f"Training job '{job_name}' launched successfully.")


if __name__ == "__main__":
    main()
