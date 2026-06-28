"""Centralized configuration management."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parents[2] / "config.yaml"


@dataclass
class Config:
    """Typed configuration container loaded from config.yaml + env overrides."""

    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path = _CONFIG_PATH) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(raw=data)

    # ── Convenience accessors ──────────────────────────────────────────────

    @property
    def aws_region(self) -> str:
        return os.getenv("AWS_REGION", self.raw["aws"]["region"])

    @property
    def s3_bucket(self) -> str:
        return os.getenv("S3_BUCKET", self.raw["aws"]["s3_bucket"])

    @property
    def mlflow_tracking_uri(self) -> str:
        return os.getenv("MLFLOW_TRACKING_URI", self.raw["mlflow"]["tracking_uri"])

    @property
    def mlflow_experiment_name(self) -> str:
        return self.raw["mlflow"]["experiment_name"]

    @property
    def model_variants(self) -> list[str]:
        return self.raw["models"]["variants"]

    @property
    def xgb_params(self) -> dict[str, Any]:
        return self.raw["models"]["xgboost"]

    @property
    def decision_threshold(self) -> float:
        return float(self.raw["models"].get("threshold", 0.5))

    @property
    def sagemaker_endpoint(self) -> str:
        return os.getenv(
            "SAGEMAKER_ENDPOINT", self.raw["sagemaker"]["endpoint_name"]
        )

    @property
    def spark_config(self) -> dict[str, Any]:
        return self.raw["spark"]

    @property
    def feature_config(self) -> dict[str, Any]:
        return self.raw["features"]

    def get(self, *keys: str, default: Any = None) -> Any:
        """Dot-path accessor: config.get('aws', 's3_bucket')."""
        node: Any = self.raw
        for k in keys:
            if not isinstance(node, dict):
                return default
            node = node.get(k, default)
        return node


# Module-level singleton
cfg = Config.from_yaml()
