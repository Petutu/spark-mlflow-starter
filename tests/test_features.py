"""Rolling-feature tests on a local SparkSession."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pyspark.sql import DataFrame, SparkSession

from src.common.features import ROLLING_FEATURES, add_rolling_features

SCHEMA = (
    "emp_id string, event_timestamp timestamp, daily_hours double, "
    "is_weekend_work int, billable_ratio double"
)


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("test-features")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def daily_rows(emp_id: str, hours: list[float]) -> list[tuple]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [(emp_id, start + timedelta(days=day), value, 0, 0.5) for day, value in enumerate(hours)]


def features_for(frame: DataFrame, emp_id: str):
    return (
        add_rolling_features(frame)
        .where(f"emp_id = '{emp_id}'")
        .orderBy("event_timestamp")
        .toPandas()
    )


def test_windows_only_look_back(spark) -> None:
    frame = spark.createDataFrame(daily_rows("EMP_0001", [8.0] * 10 + [12.0] * 10), SCHEMA)

    out = features_for(frame, "EMP_0001")

    # Day 10 is followed by ten 12-hour days; none of them may leak into it.
    assert out["avg_daily_hours_7d"].iloc[9] == 8.0
    assert out["overtime_days_7d"].iloc[9] == 0
    assert out["avg_daily_hours_7d"].iloc[10] == pytest.approx((6 * 8.0 + 12.0) / 7)
    assert out["overtime_days_7d"].iloc[19] == 7
    assert out["avg_daily_hours_30d"].iloc[19] == pytest.approx(10.0)


def test_windows_stay_within_one_employee(spark) -> None:
    rows = daily_rows("EMP_0001", [4.0] * 10) + daily_rows("EMP_0002", [10.0] * 10)
    frame = spark.createDataFrame(rows, SCHEMA)

    assert (features_for(frame, "EMP_0001")["avg_daily_hours_30d"] == 4.0).all()
    assert (features_for(frame, "EMP_0002")["overtime_days_7d"].iloc[6:] == 7).all()


def test_all_rolling_features_are_added_without_nulls(spark) -> None:
    frame = spark.createDataFrame(daily_rows("EMP_0001", [7.5] * 5), SCHEMA)

    out = features_for(frame, "EMP_0001")

    assert set(ROLLING_FEATURES) <= set(out.columns)
    assert not out[ROLLING_FEATURES].isna().any().any()
