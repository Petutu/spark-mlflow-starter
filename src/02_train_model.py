"""Milestone 2: train on Feast history and promote the best MLflow challenger."""

from __future__ import annotations

import argparse
from itertools import count
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.common.config import Settings
from src.common.training import Result, Split, candidates, evaluate, experiment, load_split


def activate_training_experiment(experiment_name: str) -> None:
    """Reuse an active experiment or open a fresh one without restoring deleted runs."""
    client = MlflowClient()
    for generation in count(1):
        name = experiment_name if generation == 1 else f"{experiment_name}-{generation}"
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            try:
                experiment_id = client.create_experiment(name)
            except MlflowException as exc:
                if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                # Another training process may have created this experiment first.
                experiment = client.get_experiment_by_name(name)
                if experiment is None:
                    raise
            else:
                mlflow.set_experiment(experiment_id=experiment_id)
                break
        if experiment.lifecycle_stage == "active":
            mlflow.set_experiment(experiment_id=experiment.experiment_id)
            break
    if name != experiment_name:
        print(f"Using MLflow experiment {name!r} in place of deleted {experiment_name!r}.")


def promote(best: Result, split: Split, model_name: str, champion_alias: str) -> None:
    """Compare on identical validation rows, never against a stale run metric."""
    client = MlflowClient()
    try:
        version = client.get_registered_model(model_name).aliases.get(champion_alias)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        version = None

    if version is not None:
        # Pin the resolved version so we know exactly which model was evaluated.
        uri = f"models:/{model_name}/{version}"
        champion = mlflow.sklearn.load_model(uri)
        incumbent = Result(champion_alias, uri, evaluate(champion, split.validation))
        print(f"Current {uri}: {incumbent.metrics}")
        if best.score <= incumbent.score:
            print(f"Keeping @{champion_alias} version {version}.")
            return

    registered = mlflow.register_model(best.model_uri, model_name)
    client.set_registered_model_alias(model_name, champion_alias, registered.version)
    print(f"Promoted {best.name} to models:/{model_name}@{champion_alias} v{registered.version}.")


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    optuna_trials: int = 0,
    mlp_optuna_trials: int = 0,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    if optuna_trials < 0:
        raise ValueError("--optuna-trials must be non-negative.")
    if mlp_optuna_trials < 0:
        raise ValueError("--mlp-optuna-trials must be non-negative.")
    split = load_split(entity_input, feast_repo, cutoff_date)
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    activate_training_experiment(experiment_name)
    results = []
    trial_budgets = {"lightgbm": optuna_trials, "neural_network": mlp_optuna_trials}
    for name, model in candidates().items():
        trials = trial_budgets.get(name, 0)
        result = experiment(
            f"{name}_optuna" if trials else name, model, split, optuna_trials=trials
        )
        print(f"{result.name}: {result.metrics}")
        results.append(result)
    promote(max(results, key=lambda result: result.score), split, model_name, champion_alias)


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
    parser.add_argument(
        "--optuna-trials",
        type=int,
        default=0,
        help="LightGBM trials for average precision; 0 skips only the hyperparameter search.",
    )
    parser.add_argument(
        "--mlp-optuna-trials",
        type=int,
        default=0,
        help="Neural network trials for average precision; 0 skips the search (default).",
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
        optuna_trials=args.optuna_trials,
        mlp_optuna_trials=args.mlp_optuna_trials,
    )
