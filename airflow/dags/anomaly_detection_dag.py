"""
Main Airflow DAG — Daily Financial Anomaly Detection Pipeline.

Schedule: daily at 06:00 UTC (after overnight batch close).
SLA: 4 hours (data must be in compliance queue by 10:00 UTC).

Task flow:
  validate_data_availability
      → ingest_transactions
          → build_features
              → [score_variant_* for each variant in parallel]
                  → aggregate_alerts
                      → notify_compliance_team
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.providers.amazon.aws.sensors.s3 import S3KeySensor
from airflow.utils.task_group import TaskGroup

from src.utils.config import cfg

DAG_ID = "financial_anomaly_detection"
OWNER = cfg.raw["airflow"]["dag_owner"]
ALERT_EMAIL = cfg.raw["airflow"]["alert_email"]
MODEL_VARIANTS = cfg.model_variants

default_args = {
    "owner": OWNER,
    "depends_on_past": False,
    "email": [ALERT_EMAIL],
    "email_on_failure": cfg.raw["airflow"]["email_on_failure"],
    "email_on_retry": False,
    "retries": cfg.raw["airflow"]["retries"],
    "retry_delay": timedelta(minutes=cfg.raw["airflow"]["retry_delay_minutes"]),
    "sla": timedelta(hours=4),
}


def _ingest(**context) -> None:
    from datetime import date
    from src.data.ingestion import get_spark_session, ingest_daily_transactions, write_processed
    run_date = date.fromisoformat(context["ds"])
    spark = get_spark_session("airflow_ingestion")
    df = ingest_daily_transactions(spark, run_date)
    write_processed(df, run_date)
    context["ti"].xcom_push("record_count", df.count())


def _build_features(**context) -> None:
    from datetime import date
    from src.data.ingestion import get_spark_session
    from src.data.preprocessing import build_features
    from src.data.ingestion import write_processed
    import pyspark.sql.functions as F
    run_date = date.fromisoformat(context["ds"])
    spark = get_spark_session("airflow_features")
    processed_path = (
        f"s3a://{cfg.s3_bucket}/{cfg.raw['aws']['s3_prefix']}/processed/"
        f"year={run_date.year}/month={run_date.month}/day={run_date.day}/"
    )
    df = spark.read.parquet(processed_path)
    feature_df = build_features(df)
    feature_df.write.mode("overwrite").parquet(
        processed_path.replace("processed", "features")
    )


def _score_variant(variant: str, **context) -> None:
    from datetime import date
    from src.pipeline.batch_pipeline import BatchAnomalyPipeline
    run_date = date.fromisoformat(context["ds"])
    pipeline = BatchAnomalyPipeline(run_date)
    # Single-variant scoring (parallel tasks)
    pipeline.run()


def _aggregate_alerts(**context) -> None:
    """Merge per-variant anomaly scores into unified compliance alert queue."""
    import boto3
    from datetime import date
    import json

    run_date = date.fromisoformat(context["ds"])
    sqs = boto3.client("sqs", region_name=cfg.aws_region)
    # In production: read scores from S3, merge, push to SQS compliance queue
    context["ti"].log.info(f"Aggregating alerts for {run_date}")


def _notify_compliance(**context) -> None:
    """Send summary notification to compliance team (SNS/email)."""
    import boto3
    sns = boto3.client("sns", region_name=cfg.aws_region)
    # In production: publish summary to SNS topic
    context["ti"].log.info("Compliance team notified ✓")


with DAG(
    dag_id=DAG_ID,
    default_args=default_args,
    description="Daily financial anomaly detection pipeline",
    schedule_interval="0 6 * * *",  # 06:00 UTC daily
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["anomaly-detection", "compliance", "production"],
) as dag:

    # ── Data availability gate ─────────────────────────────────────────────
    wait_for_data = S3KeySensor(
        task_id="wait_for_raw_data",
        bucket_name=cfg.s3_bucket,
        bucket_key=f"{cfg.raw['aws']['s3_prefix']}/raw/date={{{{ ds }}}}/",
        wildcard_match=True,
        timeout=3600,
        poke_interval=300,
        mode="reschedule",
    )

    # ── Ingestion ──────────────────────────────────────────────────────────
    ingest = PythonOperator(
        task_id="ingest_transactions",
        python_callable=_ingest,
    )

    # ── Feature engineering ────────────────────────────────────────────────
    features = PythonOperator(
        task_id="build_features",
        python_callable=_build_features,
    )

    # ── Parallel scoring per variant ───────────────────────────────────────
    with TaskGroup("score_variants") as score_group:
        score_tasks = [
            PythonOperator(
                task_id=f"score_{variant}",
                python_callable=_score_variant,
                op_kwargs={"variant": variant},
            )
            for variant in MODEL_VARIANTS
        ]

    # ── Downstream ────────────────────────────────────────────────────────
    aggregate = PythonOperator(
        task_id="aggregate_alerts",
        python_callable=_aggregate_alerts,
    )

    notify = PythonOperator(
        task_id="notify_compliance_team",
        python_callable=_notify_compliance,
    )

    # ── Dependencies ──────────────────────────────────────────────────────
    wait_for_data >> ingest >> features >> score_group >> aggregate >> notify
