"""Milestone 2: train on Feast features, track in MLflow and promote @champion."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.common.config import Settings
from src.common.training import (
    CLASSIFIERS,
    FEATURES,
    TARGET,
    business_profit,
    fit_candidate,
    load_training_frame,
    log_run,
    temporal_split,
)

GATE_METRIC = "business_profit_eur"


def champion_profit(model_name: str, alias: str, validation: pd.DataFrame) -> float | None:
    """Profit of the current champion on these validation rows; None if there is none."""
    try:
        version = MlflowClient().get_registered_model(model_name).aliases.get(alias)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None
    if version is None:
        return None
    champion = mlflow.sklearn.load_model(f"models:/{model_name}/{version}")
    return business_profit(validation[TARGET], champion.predict(validation[FEATURES]))


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    frame = load_training_frame(entity_input, feast_repo)
    train, validation = temporal_split(frame, cutoff_date)
    for name, part in (("train", train), ("validation", validation)):
        print(f"{name}: {len(part):,} rows, {int(part[TARGET].sum()):,} positives")

    candidates = {}
    for family in CLASSIFIERS:
        model = fit_candidate(family, train)
        candidates[family] = log_run(family, model, train, validation, cutoff_date)
        print(f"{family}: {candidates[family][1]}")

    best = max(candidates, key=lambda family: candidates[family][1][GATE_METRIC])
    model_uri, metrics = candidates[best]

    # The champion is rescored on the same rows, so both numbers are comparable
    # even if it was trained with another cutoff.
    incumbent = champion_profit(model_name, champion_alias, validation)
    if incumbent is not None and metrics[GATE_METRIC] <= incumbent:
        print(f"Kept @{champion_alias} (EUR {incumbent:,.0f}); {best} did not beat it.")
        return

    version = mlflow.register_model(model_uri, model_name).version
    MlflowClient().set_registered_model_alias(model_name, champion_alias, version)
    print(f"Promoted {best} to models:/{model_name}@{champion_alias} (version {version})")


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )
