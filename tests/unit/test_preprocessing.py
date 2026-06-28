"""
Unit tests for the feature engineering pipeline.
Uses a local SparkSession (no cluster required).
"""
from __future__ import annotations

import pytest
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker

fake = Faker()


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def spark():
    """Local SparkSession for unit tests (in-memory, no YARN)."""
    from pyspark.sql import SparkSession
    return (
        SparkSession.builder.master("local[2]")
        .appName("unit_tests")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


@pytest.fixture
def sample_transactions(spark):
    """10 synthetic transactions for a single account."""
    now = datetime(2024, 6, 1, 12, 0, 0)
    rows = []
    for i in range(10):
        rows.append(
            {
                "transaction_id": f"TXN_{i:04d}",
                "account_id": "ACC_001",
                "merchant_id": f"MERCH_{i % 3}",
                "amount_usd": float(50 + i * 25),
                "currency_code": "USD",
                "transaction_ts": now + timedelta(hours=i),
                "merchant_category_code": "5411",
                "merchant_country": "US",
                "card_present": True,
                "ip_address": "192.168.1.1",
                "device_fingerprint": "fp_001",
                "latitude": 37.7749 + i * 0.001,
                "longitude": -122.4194 + i * 0.001,
                "is_international": False,
                "channel": "pos",
                "response_code": "00",
                "label": 0,
            }
        )
    return spark.createDataFrame(rows)


# ── Tests ──────────────────────────────────────────────────────────────────

class TestTemporalFeatures:
    def test_hour_of_day_range(self, spark, sample_transactions):
        from src.data.preprocessing import _add_temporal_features
        from pyspark.sql import functions as F

        result = _add_temporal_features(sample_transactions)
        hours = result.select("hour_of_day").toPandas()["hour_of_day"]
        assert hours.between(0, 23).all(), "hour_of_day must be in [0, 23]"

    def test_day_of_week_range(self, spark, sample_transactions):
        from src.data.preprocessing import _add_temporal_features

        result = _add_temporal_features(sample_transactions)
        days = result.select("day_of_week").toPandas()["day_of_week"]
        assert days.between(1, 7).all(), "day_of_week must be in [1, 7]"

    def test_is_weekend_binary(self, spark, sample_transactions):
        from src.data.preprocessing import _add_temporal_features

        result = _add_temporal_features(sample_transactions)
        vals = result.select("is_weekend").toPandas()["is_weekend"]
        assert set(vals.unique()).issubset({0, 1}), "is_weekend must be binary"


class TestCategoricalEncoding:
    def test_channel_encoding_valid_channels(self, spark, sample_transactions):
        from src.data.preprocessing import _encode_categoricals

        result = _encode_categoricals(sample_transactions)
        encoded = result.select("channel_encoded").toPandas()["channel_encoded"]
        assert (encoded >= 0).all() and (encoded <= 3).all()

    def test_mcc_risk_score_range(self, spark, sample_transactions):
        from src.data.preprocessing import _encode_categoricals

        result = _encode_categoricals(sample_transactions)
        scores = result.select("mcc_risk_score").toPandas()["mcc_risk_score"]
        assert scores.between(0.0, 1.0).all(), "MCC risk scores must be in [0, 1]"

    def test_high_risk_country_score(self, spark):
        from pyspark.sql import SparkSession
        from src.data.preprocessing import _encode_categoricals, HIGH_RISK_COUNTRIES
        from pyspark.sql.types import StructType, StructField, StringType, DoubleType, BooleanType

        schema = StructType([
            StructField("transaction_id", StringType()),
            StructField("account_id", StringType()),
            StructField("merchant_category_code", StringType()),
            StructField("merchant_country", StringType()),
            StructField("channel", StringType()),
            StructField("amount_usd", DoubleType()),
            StructField("is_international", BooleanType()),
            StructField("card_present", BooleanType()),
        ])
        rows = [("T1", "A1", "5411", "IR", "online", 100.0, True, False)]
        df = spark.createDataFrame(rows, schema)

        result = _encode_categoricals(df)
        risk = result.select("merchant_country_risk").collect()[0][0]
        assert risk == 1.0, "Iran should have risk score 1.0"


class TestDeduplication:
    def test_duplicate_transactions_removed(self, spark):
        from src.data.ingestion import _deduplicate
        from datetime import datetime
        from pyspark.sql.types import (
            StructType, StructField, StringType, TimestampType, DoubleType
        )

        schema = StructType([
            StructField("transaction_id", StringType()),
            StructField("account_id", StringType()),
            StructField("transaction_ts", TimestampType()),
            StructField("amount_usd", DoubleType()),
        ])
        t1 = datetime(2024, 1, 1, 10, 0, 0)
        t2 = datetime(2024, 1, 1, 10, 0, 1)
        rows = [
            ("TXN_001", "A1", t1, 100.0),
            ("TXN_001", "A1", t2, 100.0),  # duplicate — later timestamp wins
            ("TXN_002", "A1", t1, 200.0),
        ]
        df = spark.createDataFrame(rows, schema)
        result = _deduplicate(df)

        assert result.count() == 2, "Should keep 2 unique transaction_ids"
        dup_row = result.filter("transaction_id = 'TXN_001'").collect()[0]
        assert dup_row["transaction_ts"] == t2, "Should keep latest timestamp"


class TestSchemaValidation:
    def test_pandera_schema_valid_data(self):
        import pandas as pd
        from src.data.schema import TRANSACTION_PANDERA_SCHEMA

        valid_df = pd.DataFrame(
            [
                {
                    "transaction_id": "T001",
                    "account_id": "A001",
                    "amount_usd": 150.0,
                    "currency_code": "USD",
                    "is_international": False,
                    "card_present": True,
                    "channel": "online",
                }
            ]
        )
        TRANSACTION_PANDERA_SCHEMA.validate(valid_df)  # should not raise

    def test_pandera_schema_rejects_invalid_channel(self):
        import pandas as pd
        import pandera as pa
        from src.data.schema import TRANSACTION_PANDERA_SCHEMA

        invalid_df = pd.DataFrame(
            [
                {
                    "transaction_id": "T002",
                    "account_id": "A001",
                    "amount_usd": 50.0,
                    "currency_code": "USD",
                    "is_international": False,
                    "card_present": True,
                    "channel": "INVALID_CHANNEL",
                }
            ]
        )
        with pytest.raises(pa.errors.SchemaError):
            TRANSACTION_PANDERA_SCHEMA.validate(invalid_df)
