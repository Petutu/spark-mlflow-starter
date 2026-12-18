"""Milestone 1: PySpark feature engineering & Feast offline/online materialization."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore

from feature_repo.features import (
    OFFLINE_FEATURES_URI,
    employee_churn_fv,
    employee_entity,
)
from src.common.features import compute_rolling_features
from src.common.spark_session import get_spark_session


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    spark = get_spark_session("build-features")
    try:
        raw_df = spark.read.parquet(str(input_path))
        features_df = compute_rolling_features(raw_df)

        # Drop target column from the offline feature table to prevent leakage
        if "churned_within_30d" in features_df.columns:
            features_df = features_df.drop("churned_within_30d")

        s3a_uri = output_uri.replace("s3://", "s3a://", 1)
        features_df.coalesce(1).write.mode("overwrite").parquet(s3a_uri)
        print(f"Wrote engineered features to {s3a_uri} ({features_df.count():,} rows)")
    finally:
        spark.stop()

    if skip_materialize:
        return

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee_entity, employee_churn_fv])
    print("Applied Feast definitions to S3 registry.")

    # Materialize T0 date window into Redis online store
    spine = pd.read_parquet(input_path, columns=["emp_id", "event_timestamp"])
    start_date = spine["event_timestamp"].min().to_pydatetime() - timedelta(days=1)
    end_date = spine["event_timestamp"].max().to_pydatetime() + timedelta(days=1)

    store.materialize(start_date=start_date, end_date=end_date)
    print(f"Materialized features to Redis for window {start_date.date()} -> {end_date.date()}.")

    # Sanity check 1: Point-in-time historical join
    sample_spine = spine.head(5)
    hist_df = store.get_historical_features(
        entity_df=sample_spine,
        features=[
            "employee_churn_features:avg_daily_hours_7d",
            "employee_churn_features:avg_daily_hours_30d",
            "employee_churn_features:enps_score",
        ],
    ).to_df()
    nulls = hist_df.isna().sum().to_dict()
    print(f"Historical join sanity check OK: {len(hist_df)} rows, nulls={nulls}")

    # Sanity check 2: Redis online lookup
    online = store.get_online_features(
        features=[
            "employee_churn_features:avg_daily_hours_7d",
            "employee_churn_features:avg_daily_hours_30d",
            "employee_churn_features:enps_score",
        ],
        entity_rows=[{"emp_id": "EMP_0001"}],
    ).to_dict()
    print(f"Online Redis lookup sanity check (EMP_0001): {online}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
