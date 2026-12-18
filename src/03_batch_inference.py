"""Milestone 3: Decoupled batch inference using MLflow Registry."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import get_model_info
from pyspark.sql import functions as F

from src.common.config import Settings
from src.common.features import compute_rolling_features
from src.common.spark_session import get_spark_session


# ==================================================
# 1. FEATURE ENGINEERING
# ==================================================
def resolve_history_paths(input_path: Path) -> list[Path]:
    """Resolve historical datasets for known production batches."""

    data_dir = input_path.parent

    history_map = {
        "raw_T1_prod_normal.parquet": [
            "raw_T0_train.parquet",
        ],
        "raw_T2_prod_drift.parquet": [
            "raw_T0_train.parquet",
            "raw_T1_prod_normal.parquet",
        ],
    }

    return [data_dir / name for name in history_map.get(input_path.name, [])]


def prepare_features(
    input_path: Path,
    history_paths: list[Path] | None = None,
) -> pd.DataFrame:
    """Compute rolling features with available historical context."""

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if history_paths is None:
        history_paths = resolve_history_paths(input_path)

    spark = get_spark_session("batch-inference")

    try:
        # Load the batch that will actually be scored.
        raw_df = spark.read.parquet(str(input_path))

        expected_rows = raw_df.count()

        if expected_rows == 0:
            raise ValueError("Production batch is empty.")

        keys = ["emp_id", "event_timestamp"]

        if raw_df.select(*keys).distinct().count() != expected_rows:
            raise ValueError("Duplicate employee timestamps.")

        batch_start = raw_df.agg(F.min("event_timestamp")).first()[0]

        print(f"Batch starts: {batch_start}")
        print(f"Production rows: {expected_rows:,}")

        # The target must never be used as an input feature.
        raw_df = raw_df.drop("churned_within_30d")

        # Mark production rows so history can be removed later.
        combined_df = raw_df.withColumn(
            "_is_current_batch",
            F.lit(True),
        )

        # Load historical context.
        for history_path in history_paths:
            if not history_path.exists():
                raise FileNotFoundError(f"History file not found: {history_path}")

            history_df = spark.read.parquet(str(history_path))

            history_df = history_df.drop("churned_within_30d")

            # Never include observations from the current
            # batch or from the future.
            history_df = history_df.filter(F.col("event_timestamp") < F.lit(batch_start))

            # Match the production schema.
            history_df = history_df.select(*raw_df.columns)

            history_df = history_df.withColumn(
                "_is_current_batch",
                F.lit(False),
            )

            print(f"History: {history_path.name} ({history_df.count():,} rows)")

            combined_df = combined_df.unionByName(history_df)

        # Reject overlapping historical records.
        duplicates = combined_df.groupBy(*keys).count().filter(F.col("count") > 1).limit(1).count()

        if duplicates:
            raise ValueError("Duplicate records in combined history and batch.")

        # Use the same feature engineering as Milestone 1.
        features_df = compute_rolling_features(combined_df)

        # Keep only records from the current production batch.
        features_df = features_df.filter(F.col("_is_current_batch")).drop("_is_current_batch")

        result = features_df.toPandas()

    finally:
        spark.stop()

    result["event_timestamp"] = pd.to_datetime(
        result["event_timestamp"],
        utc=True,
    )

    if len(result) != expected_rows:
        raise ValueError("Feature engineering changed the input row count.")

    if result.duplicated(keys).any():
        raise ValueError("Duplicate employee timestamps.")

    return result


# ==================================================
# 2. MODEL SIGNATURE
# ==================================================


def get_model_features(model_uri: str) -> list[str]:
    """Read required input columns from MLflow signature."""

    model_info = get_model_info(model_uri)

    if model_info.signature is None:
        raise ValueError(f"Model {model_uri} has no signature.")

    if model_info.signature.inputs is None:
        raise ValueError("Model has no input schema.")

    feature_names = model_info.signature.inputs.input_names()

    if not feature_names or any(name is None for name in feature_names):
        raise ValueError("Model signature has no named input features.")

    return list(feature_names)


def align_features(
    df: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """Select and order features according to model signature."""

    missing_columns = [name for name in feature_names if name not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required features: {missing_columns}")

    return df[feature_names].copy()


# ==================================================
# 3. MODEL PREDICTIONS
# ==================================================


def generate_predictions(
    model,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate labels and positive-class probabilities."""

    if not hasattr(model, "predict_proba"):
        raise TypeError("Registered model must support predict_proba().")

    classes = list(model.classes_)

    if set(classes) != {0, 1}:
        raise ValueError(f"Expected binary classes 0 and 1, got {classes}")

    positive_class_index = classes.index(1)

    predictions = np.asarray(model.predict(X))

    probabilities = np.asarray(
        model.predict_proba(X)[:, positive_class_index],
        dtype=float,
    )

    if predictions.shape != (len(X),):
        raise ValueError("Invalid prediction shape.")

    if probabilities.shape != (len(X),):
        raise ValueError("Invalid probability shape.")

    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must be binary.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities contain NaN or infinity.")

    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Predicted probabilities must be between 0 and 1.")

    return predictions.astype("int32"), probabilities


# ==================================================
# 4. OUTPUT VALIDATION
# ==================================================


def validate_output(
    df: pd.DataFrame,
    expected_rows: int,
) -> None:
    """Validate scored batch before saving."""

    required_columns = [
        "emp_id",
        "event_timestamp",
        "prediction",
        "prediction_proba",
        "batch_name",
        "model_uri",
    ]

    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(f"Missing output columns: {missing}")

    if len(df) != expected_rows:
        raise ValueError("Inference changed the input row count.")

    if df[["prediction", "prediction_proba"]].isna().any().any():
        raise ValueError("Missing values in model predictions.")

    if df.duplicated(["emp_id", "event_timestamp"]).any():
        raise ValueError("Duplicate scored rows.")


# ==================================================
# 5. MAIN INFERENCE PIPELINE
# ==================================================


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
    history_paths: list[Path] | None = None,
) -> None:
    """Score a batch using a registered MLflow model."""

    settings = Settings.from_env()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    if not model_uri.startswith("models:/"):
        raise ValueError("Use an MLflow Model Registry URI.")

    print(f"\nBatch: {batch_name}")
    print(f"Input: {input_path}")
    print(f"Model: {model_uri}")

    # Prepare the production features.
    print("\nComputing rolling features...")

    df = prepare_features(
        input_path,
        history_paths=history_paths,
    )

    expected_rows = len(df)

    print(f"Input rows: {expected_rows:,}")

    # Read expected input columns from model metadata.
    feature_names = get_model_features(model_uri)

    print("\nRequired model features:")

    for name in feature_names:
        print(f"  - {name}")

    X = align_features(df, feature_names)

    print(f"\nModel input shape: {X.shape}")

    print("Missing input values:")

    missing_values = X.isna().sum()

    print(missing_values[missing_values > 0])

    # Load production model, including preprocessing.
    print("\nLoading registered model...")

    model = mlflow.sklearn.load_model(model_uri)

    # Generate predictions.
    print("Generating predictions...")

    predictions, probabilities = generate_predictions(
        model,
        X,
    )

    # Preserve all original and engineered features.
    scored = df.copy()

    scored["prediction"] = predictions
    scored["prediction_proba"] = probabilities

    scored["batch_name"] = batch_name
    scored["model_uri"] = model_uri

    # Validate and persist output.
    validate_output(scored, expected_rows)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    scored.to_parquet(
        output_path,
        index=False,
    )

    # Print batch summary.
    print("\n" + "=" * 50)
    print("BATCH INFERENCE COMPLETE")
    print("=" * 50)

    print(f"Batch: {batch_name}")
    print(f"Scored rows: {len(scored):,}")

    print(f"Predicted churners: {scored['prediction'].sum():,}")

    print(f"Predicted churn rate: {scored['prediction'].mean():.2%}")

    print(f"Mean predicted probability: {scored['prediction_proba'].mean():.4f}")

    if "daily_hours" in scored.columns:
        print(f"Mean daily hours: {scored['daily_hours'].mean():.4f}")

    if "enps_score" in scored.columns:
        print(f"eNPS missing ratio: {scored['enps_score'].isna().mean():.2%}")

    print(f"Output: {output_path}")


# ==================================================
# 6. COMMAND LINE ARGUMENTS
# ==================================================


def parse_args() -> argparse.Namespace:

    settings = Settings.from_env()

    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"

    parser = argparse.ArgumentParser(description="Run batch inference via MLflow Registry.")

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet.",
    )

    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier.",
    )

    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help="MLflow Model Registry URI.",
    )

    parser.add_argument(
        "--history",
        type=Path,
        nargs="*",
        default=None,
        help="Historical Parquet datasets for rolling features.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
        history_paths=args.history,
    )
