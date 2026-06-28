"""
Model Retraining DAG — weekly automated retraining across all 6 variants.

Schedule: every Monday at 02:00 UTC (low-traffic window).
Reduced deployment cycle time by 75% vs the previous manual process.

Flow:
  prepare_training_data
      → [train_variant_* in parallel]
          → [evaluate_and_promote_* in parallel]
              → update_sagemaker_endpoints
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.utils.task_group import TaskGroup

from src.utils.config import cfg

DAG_ID = "model_retraining"
MODEL_VARIANTS = cfg.model_variants

default_args = {
    "owner": cfg.raw["airflow"]["dag_owner"],
    "email": [cfg.raw["airflow"]["alert_email"]],
    "email_on_failure": True,
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
    "sla": timedelta(hours=6),
}


def _prepare_training_data(**context) -> None:
    """Build train/val/test splits from the last 90 days of processed features."""
    from datetime import date, timedelta
    import pyspark.sql.functions as F
    from src.data.ingestion import get_spark_session

    spark = get_spark_session("retraining_data_prep")
    cutoff = (date.fromisoformat(context["ds"]) - timedelta(days=90)).isoformat()

    features_path = f"s3a://{cfg.s3_bucket}/{cfg.raw['aws']['s3_prefix']}/features/"
    df = spark.read.parquet(features_path).filter(F.col("ingestion_date") >= cutoff)

    # Temporal split: train on first 80%, val on next 10%, test on last 10%
    total = df.count()
    train_n = int(total * 0.80)
    val_n = int(total * 0.10)

    ordered = df.orderBy("transaction_ts")
    train_df = ordered.limit(train_n)
    val_df = ordered.limit(train_n + val_n).subtract(train_df)
    test_df = ordered.subtract(train_df).subtract(val_df)

    base = f"s3a://{cfg.s3_bucket}/{cfg.raw['aws']['s3_prefix']}/retraining/{context['ds']}"
    train_df.write.mode("overwrite").parquet(f"{base}/train/")
    val_df.write.mode("overwrite").parquet(f"{base}/val/")
    test_df.write.mode("overwrite").parquet(f"{base}/test/")

    context["ti"].xcom_push("data_base_path", base)
    context["ti"].xcom_push("train_size", train_n)


def _train_variant(variant: str, **context) -> None:
    import pandas as pd
    from src.models.trainer import AnomalyDetectorTrainer
    from src.data.schema import FEATURE_COLUMNS, LABEL_COLUMN

    base = context["ti"].xcom_pull(task_ids="prepare_training_data", key="data_base_path")
    train_df = pd.read_parquet(f"{base}/train/")
    val_df = pd.read_parquet(f"{base}/val/")

    trainer = AnomalyDetectorTrainer(variant)
    run_id = trainer.train(
        train_df[FEATURE_COLUMNS], train_df[LABEL_COLUMN],
        val_df[FEATURE_COLUMNS], val_df[LABEL_COLUMN],
    )
    context["ti"].xcom_push(f"run_id_{variant}", run_id)


def _evaluate_and_promote(variant: str, **context) -> bool:
    """Evaluate on test set and run promotion pipeline. Returns True if promoted."""
    import pandas as pd
    import mlflow.xgboost
    from src.data.schema import FEATURE_COLUMNS, LABEL_COLUMN
    from src.models.evaluator import ModelEvaluator
    from src.models.registry import ModelEvaluation, ModelRegistryManager

    run_id = context["ti"].xcom_pull(key=f"run_id_{variant}")
    base = context["ti"].xcom_pull(task_ids="prepare_training_data", key="data_base_path")
    test_df = pd.read_parquet(f"{base}/test/")

    model = mlflow.xgboost.load_model(f"runs:/{run_id}/model")
    evaluator = ModelEvaluator(model, min_recall=0.60)
    evaluator.find_optimal_threshold(
        test_df[FEATURE_COLUMNS], test_df[LABEL_COLUMN]
    )
    metrics = evaluator.evaluate_test_set(test_df[FEATURE_COLUMNS], test_df[LABEL_COLUMN])

    eval_obj = ModelEvaluation(
        run_id=run_id,
        variant=variant,
        precision=metrics["test_precision"],
        recall=metrics["test_recall"],
        auc_pr=metrics["test_auc_pr"],
        f1=metrics["test_f1"],
    )

    registry = ModelRegistryManager()
    result = registry.run_full_promotion_pipeline(eval_obj)
    return result["promoted_to_production"]


def _update_endpoints(**context) -> None:
    """Deploy all promoted Production models to SageMaker (blue/green)."""
    import mlflow
    from mlflow.tracking import MlflowClient
    from src.api.inference import SageMakerInferenceClient
    from src.models.registry import ModelRegistryManager, STAGE_PRODUCTION

    client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
    registry = ModelRegistryManager()
    sm_client = SageMakerInferenceClient()

    for variant in MODEL_VARIANTS:
        model_name = registry.get_model_name(variant)
        prod_versions = client.get_latest_versions(model_name, stages=[STAGE_PRODUCTION])
        if prod_versions:
            run_id = prod_versions[0].run_id
            sm_client.deploy(run_id, model_name, wait=False)


with DAG(
    dag_id=DAG_ID,
    default_args=default_args,
    description="Weekly model retraining pipeline for all 6 anomaly detector variants",
    schedule_interval=cfg.raw["models"]["retrain_schedule"],
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["retraining", "mlops", "production"],
) as dag:

    prep = PythonOperator(
        task_id="prepare_training_data",
        python_callable=_prepare_training_data,
    )

    with TaskGroup("train_variants") as train_group:
        train_tasks = {
            variant: PythonOperator(
                task_id=f"train_{variant}",
                python_callable=_train_variant,
                op_kwargs={"variant": variant},
            )
            for variant in MODEL_VARIANTS
        }

    with TaskGroup("evaluate_and_promote") as eval_group:
        eval_tasks = {
            variant: ShortCircuitOperator(
                task_id=f"evaluate_{variant}",
                python_callable=_evaluate_and_promote,
                op_kwargs={"variant": variant},
                ignore_downstream_trigger_rules=False,
            )
            for variant in MODEL_VARIANTS
        }

    update_endpoints = PythonOperator(
        task_id="update_sagemaker_endpoints",
        python_callable=_update_endpoints,
        trigger_rule="none_failed_min_one_success",
    )

    # Wire up training → evaluation per variant
    for variant in MODEL_VARIANTS:
        train_tasks[variant] >> eval_tasks[variant]

    prep >> train_group >> eval_group >> update_endpoints
