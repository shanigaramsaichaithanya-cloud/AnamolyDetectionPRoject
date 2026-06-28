"""
End-to-end batch pipeline:
  S3 raw transactions → PySpark ingestion → feature engineering
  → XGBoost inference → anomaly scores written back to S3.

Designed to process 50M+ daily records within a 4-hour SLA.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.data.ingestion import get_spark_session, ingest_daily_transactions, write_processed
from src.data.preprocessing import build_features
from src.data.schema import FEATURE_COLUMNS
from src.models.registry import ModelRegistryManager
from src.utils.config import cfg
from src.utils.logger import logger

SCORE_OUTPUT_PATH = f"s3a://{cfg.s3_bucket}/{cfg.raw['aws']['s3_prefix']}/scores/"
BATCH_SIZE = 500_000   # rows per pandas batch for XGBoost inference


class BatchAnomalyPipeline:
    """Orchestrates the full daily batch anomaly scoring run."""

    def __init__(self, run_date: date, spark: Optional[SparkSession] = None):
        self.run_date = run_date
        self.spark = spark or get_spark_session("BatchAnomalyPipeline")
        self.registry = ModelRegistryManager()

    def run(self) -> dict[str, int]:
        """
        Execute the full pipeline for run_date.

        Returns:
            Summary dict with record counts and anomaly counts per variant.
        """
        logger.info(f"Starting batch pipeline for {self.run_date}")

        # 1. Ingest
        raw_df = ingest_daily_transactions(self.spark, self.run_date)

        # 2. Feature engineering
        feature_df = build_features(raw_df)

        # 3. Persist processed features (enables retraining without re-running pipeline)
        write_processed(feature_df, self.run_date)

        # 4. Inference across all model variants
        summary: dict[str, int] = {}
        for variant in cfg.model_variants:
            logger.info(f"Running inference for variant: {variant}")
            scored_df = self._score_variant(feature_df, variant)
            anomaly_count = self._write_scores(scored_df, variant)
            summary[variant] = anomaly_count
            logger.info(f"[{variant}] {anomaly_count:,} anomalies flagged")

        total = sum(summary.values())
        logger.info(f"Batch pipeline complete — {total:,} total alerts generated")
        return summary

    # ── Private ────────────────────────────────────────────────────────────

    def _score_variant(self, feature_df: DataFrame, variant: str) -> DataFrame:
        """
        Load production model for variant and score via pandas UDF.
        pandas UDFs avoid serialising the entire SparkContext to workers.
        """
        model = self.registry.get_production_model(variant)
        threshold = cfg.decision_threshold

        @F.pandas_udf("double")
        def predict_proba_udf(*cols: pd.Series) -> pd.Series:
            X = pd.concat(cols, axis=1)
            X.columns = FEATURE_COLUMNS
            return pd.Series(model.predict_proba(X)[:, 1])

        scored = feature_df.withColumn(
            f"score_{variant}",
            predict_proba_udf(*[F.col(c) for c in FEATURE_COLUMNS]),
        ).withColumn(
            f"is_anomaly_{variant}",
            (F.col(f"score_{variant}") >= threshold).cast("integer"),
        )
        return scored

    def _write_scores(self, scored_df: DataFrame, variant: str) -> int:
        """Write scored records to S3 and return anomaly count."""
        output_path = (
            f"{SCORE_OUTPUT_PATH}{variant}/"
            f"date={self.run_date.isoformat()}/"
        )
        anomaly_df = scored_df.filter(F.col(f"is_anomaly_{variant}") == 1)
        anomaly_count = anomaly_df.count()

        (
            anomaly_df.select(
                "transaction_id",
                "account_id",
                "amount_usd",
                "transaction_ts",
                f"score_{variant}",
                f"is_anomaly_{variant}",
            )
            .coalesce(10)
            .write.mode("overwrite")
            .option("compression", "snappy")
            .parquet(output_path)
        )
        return anomaly_count
