"""
CloudWatch logging utility for training metrics and inference events.

Provides a `CloudWatchLogger` class that wraps the boto3 CloudWatch client
to push custom metrics and structured log events from training and inference.
"""

import logging
import time
from datetime import datetime
from typing import Dict, Optional

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)


class CloudWatchLogger:
    """
    Utility class for emitting custom metrics and log events to AWS CloudWatch.

    Metrics are published to a configurable namespace. Log events are written
    to a log group and stream, which are created automatically if they do not exist.

    Parameters
    ----------
    log_group : str
        CloudWatch log group name (e.g., 'factual-summarization').
    log_stream : str
        CloudWatch log stream name (e.g., 'training/run-20250325').
    namespace : str
        CloudWatch metrics namespace (default: 'FactualSummarization').
    region : str
        AWS region (default: 'us-east-1').
    """

    def __init__(
        self,
        log_group: str = "factual-summarization",
        log_stream: str = "default",
        namespace: str = "FactualSummarization",
        region: str = "us-east-1",
    ) -> None:
        self.log_group = log_group
        self.log_stream = log_stream
        self.namespace = namespace
        self.region = region

        session = boto3.Session(region_name=region)
        self.cw_client = session.client("cloudwatch")
        self.logs_client = session.client("logs")

        self._ensure_log_group_and_stream()
        self._sequence_token: Optional[str] = None

    def _ensure_log_group_and_stream(self) -> None:
        """Create the CloudWatch log group and stream if they do not exist."""
        try:
            self.logs_client.create_log_group(logGroupName=self.log_group)
            logger.info(f"Created log group: {self.log_group}")
        except self.logs_client.exceptions.ResourceAlreadyExistsException:
            pass
        except ClientError as e:
            logger.warning(f"Could not create log group '{self.log_group}': {e}")

        try:
            self.logs_client.create_log_stream(
                logGroupName=self.log_group,
                logStreamName=self.log_stream,
            )
            logger.info(f"Created log stream: {self.log_stream}")
        except self.logs_client.exceptions.ResourceAlreadyExistsException:
            pass
        except ClientError as e:
            logger.warning(f"Could not create log stream '{self.log_stream}': {e}")

    def log_metric(
        self,
        name: str,
        value: float,
        step: int,
        unit: str = "None",
        dimensions: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Publish a single custom metric to CloudWatch.

        Parameters
        ----------
        name : str
            Metric name (e.g., 'TrainingLoss', 'ROUGE1').
        value : float
            Metric value.
        step : int
            Training step or epoch number (used as a dimension).
        unit : str
            CloudWatch unit (e.g., 'None', 'Percent', 'Count').
        dimensions : dict, optional
            Additional CloudWatch dimensions for the metric.
        """
        metric_dimensions = [{"Name": "Step", "Value": str(step)}]
        if dimensions:
            for k, v in dimensions.items():
                metric_dimensions.append({"Name": k, "Value": str(v)})

        try:
            self.cw_client.put_metric_data(
                Namespace=self.namespace,
                MetricData=[
                    {
                        "MetricName": name,
                        "Value": value,
                        "Unit": unit,
                        "Timestamp": datetime.utcnow(),
                        "Dimensions": metric_dimensions,
                    }
                ],
            )
        except ClientError as e:
            logger.error(f"Failed to publish CloudWatch metric '{name}': {e}")

    def log_training_loss(self, loss: float, step: int) -> None:
        """
        Publish training loss to CloudWatch.

        Parameters
        ----------
        loss : float
            Current training loss value.
        step : int
            Current training step.
        """
        self.log_metric(
            name="TrainingLoss",
            value=loss,
            step=step,
            unit="None",
            dimensions={"Phase": "training"},
        )
        self._put_log_event(f"step={step} training_loss={loss:.6f}")

    def log_rouge_scores(
        self,
        scores: Dict[str, float],
        step: int = 0,
        phase: str = "eval",
    ) -> None:
        """
        Publish ROUGE-1, ROUGE-2, and ROUGE-L F1 scores to CloudWatch.

        Parameters
        ----------
        scores : dict
            Dictionary with keys like 'rouge1', 'rouge2', 'rougeL' mapping to
            F1 score floats, or nested (precision, recall, f1) tuples.
        step : int
            Current training step or evaluation epoch.
        phase : str
            Phase label ('eval' or 'test').
        """
        metric_map = {
            "rouge1": "ROUGE1",
            "rouge2": "ROUGE2",
            "rougeL": "ROUGEL",
        }
        log_parts = [f"step={step}"]

        for score_key, metric_name in metric_map.items():
            if score_key in scores:
                value = scores[score_key]
                # Support both flat float and (precision, recall, f1) tuple
                if isinstance(value, (tuple, list)):
                    value = value[2]  # F1 measure
                self.log_metric(
                    name=metric_name,
                    value=float(value),
                    step=step,
                    unit="None",
                    dimensions={"Phase": phase},
                )
                log_parts.append(f"{score_key}={value:.4f}")

        self._put_log_event(" ".join(log_parts))

    def log_cycle_event(
        self,
        cycle_number: int,
        accepted_count: int,
        total_count: int,
        confidence_threshold: float,
    ) -> None:
        """
        Log a self-labeling cycle summary event.

        Parameters
        ----------
        cycle_number : int
            The current self-labeling cycle index.
        accepted_count : int
            Number of pseudo-labels accepted above the confidence threshold.
        total_count : int
            Total number of pseudo-labels generated.
        confidence_threshold : float
            The confidence threshold used for filtering.
        """
        self.log_metric(
            name="AcceptedPseudoLabels",
            value=float(accepted_count),
            step=cycle_number,
            dimensions={"Cycle": str(cycle_number)},
        )
        self.log_metric(
            name="PseudoLabelAcceptanceRate",
            value=float(accepted_count) / max(total_count, 1),
            step=cycle_number,
            unit="None",
            dimensions={"Cycle": str(cycle_number)},
        )
        self._put_log_event(
            f"cycle={cycle_number} accepted={accepted_count}/{total_count} "
            f"threshold={confidence_threshold}"
        )

    def _put_log_event(self, message: str) -> None:
        """
        Write a single log event to the CloudWatch log stream.

        Parameters
        ----------
        message : str
            Log message string.
        """
        event = {
            "timestamp": int(time.time() * 1000),
            "message": message,
        }
        kwargs = {
            "logGroupName": self.log_group,
            "logStreamName": self.log_stream,
            "logEvents": [event],
        }
        if self._sequence_token:
            kwargs["sequenceToken"] = self._sequence_token

        try:
            response = self.logs_client.put_log_events(**kwargs)
            self._sequence_token = response.get("nextSequenceToken")
        except self.logs_client.exceptions.InvalidSequenceTokenException as e:
            # Recover sequence token from the exception
            self._sequence_token = str(e).split("sequenceToken is: ")[-1].strip()
            kwargs["sequenceToken"] = self._sequence_token
            response = self.logs_client.put_log_events(**kwargs)
            self._sequence_token = response.get("nextSequenceToken")
        except ClientError as e:
            logger.error(f"Failed to write CloudWatch log event: {e}")
