"""
AWS SageMaker model deployment for real-time inference.

Loads a fine-tuned CiteXtral model artifact from S3, creates a SageMaker
model and endpoint, and provides a predictor for real-time summarization.

Usage:
    python infra/aws/sagemaker_deploy.py \
        --model-artifact s3://your-bucket/factual-summ/model.tar.gz \
        --endpoint-name factual-summarization-v1 \
        [--instance-type ml.g4dn.xlarge] \
        [--role arn:aws:iam::123456789:role/SageMakerRole]
"""

import argparse
import json
import logging
import os
from datetime import datetime

import boto3
from sagemaker.pytorch import PyTorchModel
from sagemaker.predictor import Predictor
from sagemaker.serializers import JSONSerializer
from sagemaker.deserializers import JSONDeserializer
from sagemaker.session import Session

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FactualSummarizationPredictor:
    """
    Wrapper around a SageMaker endpoint predictor for factual summarization.

    Provides a clean interface for sending dialogue strings to the endpoint
    and receiving structured extractive+abstractive summaries.
    """

    def __init__(self, endpoint_name: str, region: str = "us-east-1") -> None:
        self.endpoint_name = endpoint_name
        self.region = region
        boto_session = boto3.Session(region_name=region)
        self.runtime_client = boto_session.client("sagemaker-runtime")

    def predict(self, dialogue: str, max_new_tokens: int = 450) -> dict:
        """
        Send a dialogue to the SageMaker endpoint for summarization.

        Parameters
        ----------
        dialogue : str
            Customer support dialogue text.
        max_new_tokens : int
            Maximum number of tokens to generate.

        Returns
        -------
        dict
            Response with 'extractive_summary' and 'abstractive_summary' keys.
        """
        payload = json.dumps(
            {"dialogue": dialogue, "max_new_tokens": max_new_tokens}
        )

        response = self.runtime_client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Body=payload,
        )

        result = json.loads(response["Body"].read().decode())
        return result

    def delete_endpoint(self) -> None:
        """Delete the SageMaker endpoint to stop incurring costs."""
        boto3.Session(region_name=self.region).client("sagemaker").delete_endpoint(
            EndpointName=self.endpoint_name
        )
        logger.info(f"Endpoint '{self.endpoint_name}' deleted.")


def deploy_model(
    model_artifact_uri: str,
    endpoint_name: str,
    role_arn: str,
    instance_type: str = "ml.g4dn.xlarge",
    initial_instance_count: int = 1,
    region: str = "us-east-1",
) -> FactualSummarizationPredictor:
    """
    Create a SageMaker model from an S3 artifact and deploy it to an endpoint.

    Parameters
    ----------
    model_artifact_uri : str
        S3 URI to the model.tar.gz artifact (e.g., output of a training job).
    endpoint_name : str
        Name for the SageMaker endpoint.
    role_arn : str
        IAM role ARN with SageMaker and S3 permissions.
    instance_type : str
        Instance type for the endpoint (default: ml.g4dn.xlarge for GPU inference).
    initial_instance_count : int
        Number of instances behind the endpoint.
    region : str
        AWS region.

    Returns
    -------
    FactualSummarizationPredictor
        A predictor instance configured for the deployed endpoint.
    """
    boto_session = boto3.Session(region_name=region)
    sagemaker_session = Session(boto_session=boto_session)

    logger.info(f"Creating SageMaker model from artifact: {model_artifact_uri}")

    model = PyTorchModel(
        model_data=model_artifact_uri,
        role=role_arn,
        framework_version="2.1.0",
        py_version="py310",
        entry_point="factsumm/serve.py",
        source_dir=".",
        sagemaker_session=sagemaker_session,
        env={
            "TRANSFORMERS_CACHE": "/tmp/hf_cache",
            "SAGEMAKER_MODEL_SERVER_WORKERS": "1",
        },
    )

    logger.info(f"Deploying to endpoint '{endpoint_name}' on {instance_type}...")

    predictor = model.deploy(
        initial_instance_count=initial_instance_count,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        serializer=JSONSerializer(),
        deserializer=JSONDeserializer(),
        wait=True,
    )

    logger.info(f"Endpoint '{endpoint_name}' is live.")

    # Return our custom predictor wrapper
    return FactualSummarizationPredictor(endpoint_name=endpoint_name, region=region)


def describe_endpoint(endpoint_name: str, region: str = "us-east-1") -> dict:
    """
    Retrieve the current status and configuration of a SageMaker endpoint.

    Parameters
    ----------
    endpoint_name : str
        Name of the SageMaker endpoint.
    region : str
        AWS region.

    Returns
    -------
    dict
        Endpoint description from the SageMaker API.
    """
    client = boto3.Session(region_name=region).client("sagemaker")
    return client.describe_endpoint(EndpointName=endpoint_name)


def main():
    parser = argparse.ArgumentParser(
        description="Deploy a CiteXtral model to a SageMaker endpoint."
    )
    parser.add_argument(
        "--model-artifact",
        type=str,
        required=True,
        help="S3 URI of the model.tar.gz artifact.",
    )
    parser.add_argument(
        "--endpoint-name",
        type=str,
        default="factual-summarization-v1",
        help="Name for the SageMaker endpoint.",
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
        default="ml.g4dn.xlarge",
        help="Inference instance type (default: ml.g4dn.xlarge).",
    )
    parser.add_argument(
        "--instance-count",
        type=int,
        default=1,
        help="Number of instances behind the endpoint.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        help="AWS region.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a test inference after deployment.",
    )

    args = parser.parse_args()

    if not args.role:
        parser.error(
            "No IAM role provided. Set --role or the SAGEMAKER_ROLE_ARN env variable."
        )

    predictor = deploy_model(
        model_artifact_uri=args.model_artifact,
        endpoint_name=args.endpoint_name,
        role_arn=args.role,
        instance_type=args.instance_type,
        initial_instance_count=args.instance_count,
        region=args.region,
    )

    print(f"Endpoint '{args.endpoint_name}' deployed successfully.")

    if args.test:
        test_dialogue = (
            "Agent: Thank you for contacting support. How can I assist you?\n"
            "Customer: My internet has been down for two days.\n"
            "Agent: I apologize for the inconvenience. I'll escalate this to our network team."
        )
        print("\nRunning test inference...")
        result = predictor.predict(test_dialogue)
        print(f"Extractive summary: {result.get('extractive_summary', '')}")
        print(f"Abstractive summary: {result.get('abstractive_summary', '')}")


if __name__ == "__main__":
    main()
