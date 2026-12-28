"""Rolling behavioural features shared by the feature build and batch inference."""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

OVERTIME_HOURS = 9.0

ROLLING_FEATURES = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Add trailing 7- and 30-day aggregates per employee.

    The input has one row per employee and day, so a frame of N rows covers N days.
    Every frame ends at the current row, which keeps later days out of the features.
    """
    per_employee = Window.partitionBy("emp_id").orderBy("event_timestamp")
    last_7 = per_employee.rowsBetween(-6, Window.currentRow)
    last_30 = per_employee.rowsBetween(-29, Window.currentRow)
    is_overtime = (F.col("daily_hours") > OVERTIME_HOURS).cast("int")

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(last_7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(last_30))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(last_7))
        .withColumn("weekend_work_days_30d", F.sum("is_weekend_work").over(last_30))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(last_30))
    )
