"""
Transaction schema definitions using PySpark StructType + Pandera for validation.
Single source of truth referenced by ingestion, preprocessing, and tests.
"""
from __future__ import annotations

import pandera as pa
from pandera import Column, DataFrameSchema
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# ── PySpark schema (used during ingestion) ─────────────────────────────────

TRANSACTION_SPARK_SCHEMA = StructType(
    [
        StructField("transaction_id", StringType(), nullable=False),
        StructField("account_id", StringType(), nullable=False),
        StructField("merchant_id", StringType(), nullable=True),
        StructField("amount_usd", DoubleType(), nullable=False),
        StructField("currency_code", StringType(), nullable=False),
        StructField("transaction_ts", TimestampType(), nullable=False),
        StructField("merchant_category_code", StringType(), nullable=True),
        StructField("merchant_country", StringType(), nullable=True),
        StructField("card_present", BooleanType(), nullable=False),
        StructField("ip_address", StringType(), nullable=True),
        StructField("device_fingerprint", StringType(), nullable=True),
        StructField("latitude", DoubleType(), nullable=True),
        StructField("longitude", DoubleType(), nullable=True),
        StructField("is_international", BooleanType(), nullable=False),
        StructField("channel", StringType(), nullable=False),  # online/atm/pos
        StructField("response_code", StringType(), nullable=True),
        StructField("label", IntegerType(), nullable=True),  # 1=fraud, 0=legit
    ]
)

# ── Feature schema (post-engineering, input to XGBoost) ───────────────────

FEATURE_COLUMNS = [
    # Raw numerics
    "amount_usd",
    "is_international",
    "card_present",
    # Velocity features (1h, 6h, 24h)
    "txn_count_1h",
    "txn_count_6h",
    "txn_count_24h",
    "txn_amount_sum_1h",
    "txn_amount_sum_6h",
    "txn_amount_sum_24h",
    "unique_merchants_24h",
    "unique_countries_24h",
    # Geographic features
    "distance_from_last_txn_km",
    "speed_km_per_h",  # distance/time from last txn
    "is_geo_anomaly",
    # Behavioral features
    "avg_txn_amount_30d",
    "std_txn_amount_30d",
    "amount_zscore_30d",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_nighttime",
    # Account-level aggregates
    "account_age_days",
    "days_since_last_txn",
    "failed_txn_count_24h",
    # Encoded categoricals
    "channel_encoded",
    "mcc_risk_score",
    "merchant_country_risk",
]

LABEL_COLUMN = "label"

# ── Pandera validation schema (used in tests + GE checkpoints) ────────────

TRANSACTION_PANDERA_SCHEMA = DataFrameSchema(
    {
        "transaction_id": Column(str, nullable=False, unique=True),
        "account_id": Column(str, nullable=False),
        "amount_usd": Column(
            float,
            checks=[pa.Check.greater_than(0), pa.Check.less_than(1_000_000)],
            nullable=False,
        ),
        "currency_code": Column(
            str, checks=pa.Check.str_length(3, 3), nullable=False
        ),
        "is_international": Column(bool, nullable=False),
        "card_present": Column(bool, nullable=False),
        "channel": Column(
            str,
            checks=pa.Check.isin(["online", "atm", "pos", "mobile"]),
            nullable=False,
        ),
    },
    coerce=True,
)
