"""Milestone 3: score a production batch with the model behind a registry URI."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import get_model_info

from src.common.config import Settings
from src.common.features import add_rolling_features
from src.common.spark_session import get_spark_session


def build_features(input_path: Path) -> pd.DataFrame:
    """Raw batch plus the rolling features, computed by the same code as in training."""
    spark = get_spark_session("batch-inference")
    try:
        frame = add_rolling_features(spark.read.parquet(str(input_path))).toPandas()
    finally:
        spark.stop()
    # Spark hands back naive timestamps in the session time zone, which is UTC.
    frame["event_timestamp"] = frame["event_timestamp"].dt.tz_localize("UTC")
    return frame


def resolve_version(model_uri: str) -> str:
    """Version behind the URI right now, so the output records what actually scored it."""
    name, _, alias = model_uri.removeprefix("models:/").partition("@")
    if alias:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    return name.rpartition("/")[2]


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    model = mlflow.sklearn.load_model(model_uri)
    # The signature is the contract: it names the columns the model was trained on.
    inputs = get_model_info(model_uri).signature.inputs.input_names()

    scored = build_features(input_path)
    features = scored[inputs]
    scored["prediction"] = model.predict(features).astype("int32")
    scored["prediction_proba"] = model.predict_proba(features)[:, 1]
    scored["batch_name"] = batch_name
    scored["model_uri"] = model_uri
    scored["model_version"] = resolve_version(model_uri)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)
    print(
        f"{batch_name}: scored {len(scored):,} rows with version {scored['model_version'].iat[0]}, "
        f"flagged {scored['prediction'].mean():.2%}, "
        f"mean probability {scored['prediction_proba'].mean():.4f} -> {output_path}"
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
