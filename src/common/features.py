"""Shared PySpark rolling feature engineering used by Milestones 1 and 3."""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def compute_rolling_features(df: DataFrame) -> DataFrame:
    """Compute leak-free 7d and 30d rolling behavioral features per employee."""
    w7 = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-6, 0)
    w30 = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-29, 0)

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7).cast("double"))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30).cast("double"))
        .withColumn(
            "overtime_days_7d",
            F.sum(F.when(F.col("daily_hours") > 9.0, 1).otherwise(0)).over(w7).cast("long"),
        )
        .withColumn(
            "weekend_work_days_30d",
            F.sum(F.col("is_weekend_work")).over(w30).cast("long"),
        )
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30).cast("double"))
        .withColumn("created_timestamp", F.current_timestamp())
    )
