"""
Feature engineering pipeline for anomaly detection.

Produces velocity, geographic, and behavioral features from raw
transaction records. All window functions are scoped to account_id
to prevent data leakage across customers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.data.schema import FEATURE_COLUMNS, LABEL_COLUMN
from src.utils.config import cfg
from src.utils.logger import logger

# MCC risk tiers (higher = riskier)
MCC_RISK_MAP = {
    "6011": 0.9,   # ATM withdrawals
    "7995": 0.85,  # Gambling
    "5912": 0.3,   # Drug stores
    "5411": 0.1,   # Grocery
    "5812": 0.15,  # Restaurants
}
DEFAULT_MCC_RISK = 0.5

# Country risk scores (simplified — production uses FATF + sanctions lists)
HIGH_RISK_COUNTRIES = {"IR", "KP", "CU", "SY", "VE"}
MEDIUM_RISK_COUNTRIES = {"RU", "CN", "NG", "PK"}


def build_features(df: DataFrame) -> DataFrame:
    """
    Full feature engineering pipeline applied to a validated transaction DataFrame.

    Args:
        df: Validated raw transaction DataFrame from ingestion.

    Returns:
        DataFrame with FEATURE_COLUMNS + LABEL_COLUMN (if present).
    """
    logger.info("Starting feature engineering pipeline")

    df = _compute_velocity_features(df)
    df = _compute_geo_features(df)
    df = _compute_behavioral_features(df)
    df = _encode_categoricals(df)
    df = _add_temporal_features(df)

    logger.info("Feature engineering complete")
    return df.select(
        FEATURE_COLUMNS + (["transaction_id", LABEL_COLUMN] if LABEL_COLUMN in df.columns else ["transaction_id"])
    )


# ── Velocity features ──────────────────────────────────────────────────────

def _compute_velocity_features(df: DataFrame) -> DataFrame:
    """
    Rolling window counts and sums within 1h / 6h / 24h per account.
    Uses rangeBetween on Unix timestamp for efficient time-based windows.
    """
    ts = F.col("transaction_ts").cast("long")  # epoch seconds

    windows = {
        "1h": 3_600,
        "6h": 21_600,
        "24h": 86_400,
    }

    for label, seconds in windows.items():
        w = (
            Window.partitionBy("account_id")
            .orderBy(ts)
            .rangeBetween(-seconds, -1)  # exclude current row
        )
        df = (
            df.withColumn(f"txn_count_{label}", F.count("transaction_id").over(w))
            .withColumn(f"txn_amount_sum_{label}", F.sum("amount_usd").over(w))
        )

    # Unique merchants and countries in 24h
    w_24h = (
        Window.partitionBy("account_id")
        .orderBy(ts)
        .rangeBetween(-86_400, -1)
    )
    df = (
        df.withColumn(
            "unique_merchants_24h",
            F.approx_count_distinct("merchant_id").over(w_24h),
        ).withColumn(
            "unique_countries_24h",
            F.approx_count_distinct("merchant_country").over(w_24h),
        )
    )
    return df


# ── Geographic features ────────────────────────────────────────────────────

_EARTH_RADIUS_KM = 6371.0


def _compute_geo_features(df: DataFrame) -> DataFrame:
    """
    Compute distance from last transaction and implied travel speed.
    Flags physically impossible travel as geo anomalies.
    """
    w = Window.partitionBy("account_id").orderBy("transaction_ts")

    df = (
        df.withColumn("prev_lat", F.lag("latitude").over(w))
        .withColumn("prev_lon", F.lag("longitude").over(w))
        .withColumn(
            "prev_ts", F.lag("transaction_ts").cast("long").over(w)
        )
    )

    # Haversine formula in Spark SQL expressions
    df = df.withColumn(
        "distance_from_last_txn_km",
        F.when(
            F.col("prev_lat").isNotNull() & F.col("latitude").isNotNull(),
            _haversine_expr(),
        ).otherwise(0.0),
    )

    # Implied speed: km / hours between transactions
    df = df.withColumn(
        "elapsed_hours",
        (F.col("transaction_ts").cast("long") - F.col("prev_ts")) / 3600.0,
    ).withColumn(
        "speed_km_per_h",
        F.when(
            F.col("elapsed_hours") > 0,
            F.col("distance_from_last_txn_km") / F.col("elapsed_hours"),
        ).otherwise(0.0),
    )

    geo_threshold = cfg.feature_config.get("geo_radius_km", 500)
    df = df.withColumn(
        "is_geo_anomaly",
        (F.col("distance_from_last_txn_km") > geo_threshold).cast("integer"),
    )

    return df.drop("prev_lat", "prev_lon", "prev_ts", "elapsed_hours")


def _haversine_expr():
    """Haversine distance as a Spark column expression (returns km)."""
    lat1 = F.radians(F.col("prev_lat"))
    lat2 = F.radians(F.col("latitude"))
    lon1 = F.radians(F.col("prev_lon"))
    lon2 = F.radians(F.col("longitude"))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        F.pow(F.sin(dlat / 2), 2)
        + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(dlon / 2), 2)
    )
    c = 2 * F.asin(F.sqrt(a))
    return c * _EARTH_RADIUS_KM


# ── Behavioral features ────────────────────────────────────────────────────

def _compute_behavioral_features(df: DataFrame) -> DataFrame:
    """
    30-day rolling mean/std and z-score of transaction amounts.
    Captures deviation from established spending patterns.
    """
    ts = F.col("transaction_ts").cast("long")
    w_30d = (
        Window.partitionBy("account_id")
        .orderBy(ts)
        .rangeBetween(-86_400 * 30, -1)
    )

    df = (
        df.withColumn("avg_txn_amount_30d", F.avg("amount_usd").over(w_30d))
        .withColumn("std_txn_amount_30d", F.stddev("amount_usd").over(w_30d))
        .withColumn(
            "amount_zscore_30d",
            F.when(
                F.col("std_txn_amount_30d") > 0,
                (F.col("amount_usd") - F.col("avg_txn_amount_30d"))
                / F.col("std_txn_amount_30d"),
            ).otherwise(0.0),
        )
    )

    # Account age and recency
    w_account = Window.partitionBy("account_id").orderBy("transaction_ts")
    df = (
        df.withColumn(
            "first_txn_ts",
            F.first("transaction_ts").over(
                w_account.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
            ),
        )
        .withColumn(
            "account_age_days",
            F.datediff("transaction_ts", "first_txn_ts"),
        )
        .withColumn(
            "days_since_last_txn",
            F.when(
                F.lag("transaction_ts").over(w_account).isNotNull(),
                F.datediff(
                    "transaction_ts",
                    F.lag("transaction_ts").over(w_account),
                ),
            ).otherwise(0),
        )
    )

    # Failed transaction count in last 24h
    ts_col = F.col("transaction_ts").cast("long")
    w_fail = (
        Window.partitionBy("account_id")
        .orderBy(ts_col)
        .rangeBetween(-86_400, -1)
    )
    df = df.withColumn(
        "failed_txn_count_24h",
        F.sum(
            F.when(F.col("response_code") != "00", 1).otherwise(0)
        ).over(w_fail),
    )

    return df.drop("first_txn_ts")


# ── Categorical encoding ───────────────────────────────────────────────────

def _encode_categoricals(df: DataFrame) -> DataFrame:
    """Encode channel and risk-score MCC / country fields."""
    channel_map = {"online": 0, "pos": 1, "atm": 2, "mobile": 3}
    channel_expr = F.create_map(
        *[F.lit(k) for pair in channel_map.items() for k in pair]
    )
    df = df.withColumn(
        "channel_encoded",
        F.coalesce(channel_expr[F.col("channel")], F.lit(0)),
    )

    # MCC risk score via broadcast lookup
    mcc_map_expr = F.create_map(
        *[F.lit(k) for pair in MCC_RISK_MAP.items() for k in pair]
    )
    df = df.withColumn(
        "mcc_risk_score",
        F.coalesce(mcc_map_expr[F.col("merchant_category_code")], F.lit(DEFAULT_MCC_RISK)),
    )

    # Country risk
    df = df.withColumn(
        "merchant_country_risk",
        F.when(F.col("merchant_country").isin(list(HIGH_RISK_COUNTRIES)), 1.0)
        .when(F.col("merchant_country").isin(list(MEDIUM_RISK_COUNTRIES)), 0.5)
        .otherwise(0.1),
    )

    return df


def _add_temporal_features(df: DataFrame) -> DataFrame:
    """Extract hour-of-day, day-of-week, weekend, and nighttime flags."""
    return (
        df.withColumn("hour_of_day", F.hour("transaction_ts"))
        .withColumn("day_of_week", F.dayofweek("transaction_ts"))  # 1=Sun
        .withColumn("is_weekend", (F.dayofweek("transaction_ts").isin([1, 7])).cast("integer"))
        .withColumn(
            "is_nighttime",
            (
                (F.hour("transaction_ts") >= 22) | (F.hour("transaction_ts") <= 5)
            ).cast("integer"),
        )
    )
