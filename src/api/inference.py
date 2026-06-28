"""
SageMaker real-time inference endpoint management.

Wraps model deployment, endpoint updates (blue/green), and
synchronous inference calls for streaming transaction scoring.
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

import boto3
import mlflow.sagemaker
import numpy as np
import pandas as pd

from src.data.schema import FEATURE_COLUMNS
from src.utils.config import cfg
from src.utils.logger import logger

SAGEMAKER_IMAGE = "763104351884.dkr.ecr.us-east-1.amazonaws.com/xgboost:1.7-1"


class SageMakerInferenceClient:
    """
    Manages SageMaker endpoint lifecycle and synchronous inference.
    Supports multi-model endpoints (one endpoint, 6 variants).
    """

    def __init__(self, endpoint_name: Optional[str] = None):
        self.endpoint_name = endpoint_name or cfg.sagemaker_endpoint
        self._sm_client = boto3.client("sagemaker", region_name=cfg.aws_region)
        self._runtime_client = boto3.client(
            "sagemaker-runtime", region_name=cfg.aws_region
        )

    # ── Deployment ─────────────────────────────────────────────────────────

    def deploy(
        self,
        mlflow_run_id: str,
        model_name: str,
        instance_type: Optional[str] = None,
        wait: bool = True,
    ) -> str:
        """
        Deploy (or update) a model from MLflow to SageMaker.

        Uses mlflow.sagemaker.deploy which handles model artefact packaging
        and endpoint creation/update atomically.

        Returns:
            Endpoint name.
        """
        instance_type = instance_type or cfg.raw["sagemaker"]["instance_type"]
        model_uri = f"runs:/{mlflow_run_id}/model"

        logger.info(
            f"Deploying {model_uri} → endpoint '{self.endpoint_name}' "
            f"({instance_type})"
        )

        mlflow.sagemaker.deploy(
            app_name=self.endpoint_name,
            model_uri=model_uri,
            region_name=cfg.aws_region,
            mode=mlflow.sagemaker.DEPLOYMENT_MODE_REPLACE,  # blue/green swap
            instance_type=instance_type,
            instance_count=cfg.raw["sagemaker"]["min_capacity"],
            execution_role_arn=cfg.raw["aws"]["sagemaker_role"],
            image_url=SAGEMAKER_IMAGE,
            timeout_seconds=1200,
        )

        if wait:
            self._wait_for_endpoint()

        logger.info(f"Endpoint '{self.endpoint_name}' is InService ✓")
        return self.endpoint_name

    # ── Inference ──────────────────────────────────────────────────────────

    def predict(
        self,
        features: pd.DataFrame,
        target_model: Optional[str] = None,
    ) -> np.ndarray:
        """
        Score a batch of transactions against the endpoint.

        Args:
            features: DataFrame with FEATURE_COLUMNS columns.
            target_model: For multi-model endpoints, the model filename.

        Returns:
            Array of fraud probabilities.
        """
        missing = set(FEATURE_COLUMNS) - set(features.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        payload = features[FEATURE_COLUMNS].to_csv(index=False, header=False)

        kwargs: dict[str, Any] = {
            "EndpointName": self.endpoint_name,
            "ContentType": "text/csv",
            "Body": payload,
        }
        if target_model:
            kwargs["TargetModel"] = target_model

        start = time.perf_counter()
        response = self._runtime_client.invoke_endpoint(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        result = json.loads(response["Body"].read().decode())
        probabilities = np.array(result["predictions"])

        logger.debug(
            f"Inference latency: {latency_ms:.1f}ms for {len(features)} records"
        )
        return probabilities

    def predict_single(self, feature_dict: dict[str, Any]) -> float:
        """Score a single transaction dict. Returns fraud probability."""
        df = pd.DataFrame([feature_dict])
        probas = self.predict(df)
        return float(probas[0])

    # ── Endpoint management ────────────────────────────────────────────────

    def endpoint_status(self) -> str:
        resp = self._sm_client.describe_endpoint(EndpointName=self.endpoint_name)
        return resp["EndpointStatus"]

    def delete_endpoint(self) -> None:
        self._sm_client.delete_endpoint(EndpointName=self.endpoint_name)
        logger.info(f"Endpoint '{self.endpoint_name}' deleted")

    def _wait_for_endpoint(
        self, poll_seconds: int = 30, max_wait_seconds: int = 1200
    ) -> None:
        elapsed = 0
        while elapsed < max_wait_seconds:
            status = self.endpoint_status()
            if status == "InService":
                return
            if status in ("Failed", "RollingBack"):
                raise RuntimeError(
                    f"Endpoint entered status '{status}'. Deployment failed."
                )
            logger.info(f"Endpoint status: {status} — waiting {poll_seconds}s …")
            time.sleep(poll_seconds)
            elapsed += poll_seconds
        raise TimeoutError(f"Endpoint did not become InService within {max_wait_seconds}s")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import click

    @click.group()
    def cli():
        pass

    @cli.command()
    @click.option("--mlflow-run-id", required=True)
    @click.option("--model-name", required=True)
    @click.option("--instance-type", default=None)
    def deploy(mlflow_run_id, model_name, instance_type):
        client = SageMakerInferenceClient()
        client.deploy(mlflow_run_id, model_name, instance_type)

    @cli.command()
    def status():
        client = SageMakerInferenceClient()
        print(f"Status: {client.endpoint_status()}")

    cli()
