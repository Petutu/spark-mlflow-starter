"""Milestone 1: build rolling features with PySpark and publish them to Feast."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from pyspark.sql import functions as F

from feature_repo.features import OFFLINE_FEATURES_URI, employee_churn_fv, employee_entity
from src.common.features import ROLLING_FEATURES, add_rolling_features
from src.common.spark_session import get_spark_session

KEYS = ["emp_id", "event_timestamp"]
TARGET = "churned_within_30d"
CHECK_FEATURES = [f"{employee_churn_fv.name}:{name}" for name in ROLLING_FEATURES]


def write_offline_features(input_path: Path, output_uri: str) -> None:
    spark = get_spark_session("build-features")
    try:
        features = (
            add_rolling_features(spark.read.parquet(str(input_path)))
            # The label is not a feature; training joins it back from the entity spine.
            .drop(TARGET)
            .withColumn("created_timestamp", F.current_timestamp())
        )
        # Feast addresses the bucket as s3://, Spark writes through the s3a:// connector.
        s3a_uri = output_uri.replace("s3://", "s3a://", 1)
        features.coalesce(1).write.mode("overwrite").parquet(s3a_uri)
    finally:
        spark.stop()


def verify_point_in_time(store: FeatureStore, spine: pd.DataFrame) -> None:
    """A request made at noon must return that morning's snapshot, never the next day's."""
    sample = spine.sample(n=min(500, len(spine)), random_state=0)
    at_noon = sample.assign(event_timestamp=sample["event_timestamp"] + pd.Timedelta(hours=12))

    exact = store.get_historical_features(entity_df=sample, features=CHECK_FEATURES).to_df()
    as_of = store.get_historical_features(entity_df=at_noon, features=CHECK_FEATURES).to_df()
    as_of["event_timestamp"] -= pd.Timedelta(hours=12)

    joined = exact.merge(as_of, on=KEYS, suffixes=("", "_as_of"))
    if len(joined) != len(sample) or joined[ROLLING_FEATURES].isna().any().any():
        raise RuntimeError("Feast historical join lost rows or returned empty features.")
    for name in ROLLING_FEATURES:
        if not (joined[name] == joined[f"{name}_as_of"]).all():
            raise RuntimeError(f"Point-in-time join returned a different snapshot for {name}.")


def publish_to_feast(input_path: Path, feast_repo: Path) -> None:
    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee_entity, employee_churn_fv])

    spine = pd.read_parquet(input_path, columns=KEYS)
    first, last = spine["event_timestamp"].min(), spine["event_timestamp"].max()
    store.materialize(
        start_date=first.to_pydatetime() - timedelta(days=1),
        end_date=last.to_pydatetime() + timedelta(days=1),
    )

    verify_point_in_time(store, spine)
    online = store.get_online_features(
        features=CHECK_FEATURES, entity_rows=[{"emp_id": spine["emp_id"].iloc[0]}]
    ).to_dict()
    print(f"Feast historical join verified; online lookup: {online}")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    write_offline_features(input_path, output_uri)
    print(f"Wrote offline features to {output_uri}")
    if not skip_materialize:
        publish_to_feast(input_path, feast_repo)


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
