"""
PySpark ingestion layer — reads raw transaction files from S3,
validates schema, deduplicates, and writes partitioned Parquet to the
processed zone. Handles 50M+ daily records across distributed executors.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.utils import AnalysisException

from src.data.schema import TRANSACTION_SPARK_SCHEMA
from src.utils.config import cfg
from src.utils.logger import logger


def get_spark_session(app_name: Optional[str] = None) -> SparkSession:
    """Create or retrieve the active SparkSession with tuned configs."""
    sc = cfg.spark_config
    return (
        SparkSession.builder.appName(app_name or sc["app_name"])
        .config("spark.executor.memory", sc["executor_memory"])
        .config("spark.executor.cores", str(sc["executor_cores"]))
        .config("spark.executor.instances", str(sc["num_executors"]))
        .config("spark.driver.memory", sc["driver_memory"])
        # Adaptive query execution — essential at 50M+ rows
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.shuffle.partitions", "400")
        # S3 optimizations
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.fast.upload", "true")
        .config("spark.hadoop.fs.s3a.multipart.size", "104857600")  # 100MB parts
        .getOrCreate()
    )


def ingest_daily_transactions(
    spark: SparkSession,
    run_date: date,
    raw_path: Optional[str] = None,
) -> DataFrame:
    """
    Read raw transaction files for a specific date partition.

    Args:
        spark: Active SparkSession.
        run_date: The business date to ingest (used as partition key).
        raw_path: Override S3 path; defaults to config.

    Returns:
        Validated, deduplicated DataFrame.
    """
    path = raw_path or cfg.raw["data"]["raw_path"]
    partition_path = f"{path}date={run_date.isoformat()}/"

    logger.info(f"Ingesting transactions from: {partition_path}")

    try:
        df = (
            spark.read.schema(TRANSACTION_SPARK_SCHEMA)
            .option("mergeSchema", "false")
            .parquet(partition_path)
        )
    except AnalysisException as exc:
        logger.error(f"Failed to read partition {partition_path}: {exc}")
        raise

    record_count = df.count()
    logger.info(f"Raw records loaded: {record_count:,}")

    df = _validate_nulls(df)
    df = _deduplicate(df)
    df = _add_ingestion_metadata(df, run_date)

    final_count = df.count()
    logger.info(
        f"Ingestion complete — {final_count:,} records "
        f"({record_count - final_count:,} dropped as duplicates/invalid)"
    )
    return df


def write_processed(
    df: DataFrame,
    run_date: date,
    output_path: Optional[str] = None,
) -> None:
    """
    Write validated DataFrame to the processed zone as partitioned Parquet.

    Partition strategy: year= / month= / day= enables efficient
    predicate pushdown for downstream batch and ad-hoc queries.
    """
    path = output_path or cfg.raw["data"]["processed_path"]

    (
        df.withColumn("year", F.year("transaction_ts"))
        .withColumn("month", F.month("transaction_ts"))
        .withColumn("day", F.dayofmonth("transaction_ts"))
        .write.mode("overwrite")
        .partitionBy("year", "month", "day")
        .option("compression", "snappy")
        .parquet(path)
    )
    logger.info(f"Wrote processed data to {path}")


# ── Private helpers ────────────────────────────────────────────────────────

def _validate_nulls(df: DataFrame) -> DataFrame:
    """Drop rows missing required fields; log volume removed."""
    required = ["transaction_id", "account_id", "amount_usd", "transaction_ts"]
    before = df.count()
    df = df.dropna(subset=required)
    dropped = before - df.count()
    if dropped:
        logger.warning(f"Dropped {dropped:,} rows with null required fields")
    return df


def _deduplicate(df: DataFrame) -> DataFrame:
    """
    Remove duplicate transaction_ids, keeping the latest record.
    Window function approach avoids a full shuffle-based distinct().
    """
    from pyspark.sql.window import Window

    w = Window.partitionBy("transaction_id").orderBy(F.desc("transaction_ts"))
    return (
        df.withColumn("_rank", F.row_number().over(w))
        .filter(F.col("_rank") == 1)
        .drop("_rank")
    )


def _add_ingestion_metadata(df: DataFrame, run_date: date) -> DataFrame:
    """Tag each row with pipeline metadata for lineage tracking."""
    return (
        df.withColumn("ingestion_date", F.lit(run_date.isoformat()))
        .withColumn("pipeline_version", F.lit("2.0"))
        .withColumn("ingested_at", F.current_timestamp())
    )
