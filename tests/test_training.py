"""Tests for the training helpers and the champion gate (no Feast or MLflow server needed)."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST

from src.common import training

train_job = importlib.import_module("src.02_train_model")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    """120 days for 40 employees; churn follows overtime so there is a signal to learn."""
    rng = np.random.default_rng(0)
    days, employees = 120, 40
    data = pd.DataFrame(
        {
            "emp_id": np.repeat([f"EMP_{i:04d}" for i in range(employees)], days),
            "event_timestamp": np.tile(
                pd.date_range("2026-01-01", periods=days, tz="UTC"), employees
            ),
        }
    )
    for name in training.NUMERIC:
        data[name] = rng.normal(size=len(data))
    data["department"] = rng.choice(["Data", "Sales"], len(data))
    data["seniority_level"] = rng.choice(["Junior", "Senior"], len(data))
    data["work_mode"] = rng.choice(["Remote", "Onsite"], len(data))
    risk = 1 / (1 + np.exp(3 - 2 * data["overtime_days_7d"]))
    data[training.TARGET] = (rng.random(len(data)) < risk).astype(int)
    return data


def test_temporal_split_is_chronological(frame: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2026-04-01", tz="UTC")
    train, validation = training.temporal_split(frame, "2026-04-01")

    assert train["event_timestamp"].max() < cutoff <= validation["event_timestamp"].min()
    assert len(train) + len(validation) == len(frame)


def test_temporal_split_gap_only_shortens_training(frame: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2026-04-01", tz="UTC")
    _, validation = training.temporal_split(frame, "2026-04-01")
    gapped_train, gapped_validation = training.temporal_split(frame, "2026-04-01", gap_days=30)

    assert gapped_train["event_timestamp"].max() < cutoff - pd.Timedelta(days=30)
    assert len(gapped_validation) == len(validation)


def test_business_profit_rewards_hits_and_charges_false_alarms() -> None:
    labels = [1, 1, 0, 0, 0]
    flags = [1, 0, 1, 1, 0]

    assert training.business_profit(labels, flags) == 13_000 - 2 * 2_000


def test_best_threshold_finds_the_most_profitable_cutoff() -> None:
    labels = np.array([1, 1, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.3, 0.2, 0.1])

    threshold = training.best_threshold(labels, proba)

    assert training.business_profit(labels, proba >= threshold) == 2 * 13_000


@pytest.mark.parametrize("family", list(training.CLASSIFIERS))
def test_pipeline_scores_nulls_and_unseen_categories(frame: pd.DataFrame, family: str) -> None:
    model = training.build_pipeline(family).fit(frame[training.FEATURES], frame[training.TARGET])
    batch = frame[training.FEATURES].head(200).copy()
    batch.loc[batch.index[:30], "enps_score"] = np.nan
    batch["department"] = "Legal"

    proba = model.predict_proba(batch)[:, 1]

    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()


@pytest.mark.parametrize("family", list(training.CLASSIFIERS))
def test_fit_candidate_builds_the_threshold_into_predict(frame: pd.DataFrame, family: str) -> None:
    model = training.fit_candidate(family, frame)
    threshold = model["classifier"].threshold
    proba = model.predict_proba(frame[training.FEATURES])[:, 1]

    assert 0 < threshold < 1
    assert (model.predict(frame[training.FEATURES]) == (proba >= threshold)).all()


def test_evaluate_reports_the_assignment_metrics(frame: pd.DataFrame) -> None:
    model = training.fit_candidate("logistic_regression", frame)

    metrics = training.evaluate(model, frame)

    assert {"roc_auc", "f1", "business_profit_eur"} <= set(metrics)
    assert metrics["roc_auc"] > 0.6
    assert metrics["business_profit_eur"] == (
        13_000 * metrics["true_positives"] - 2_000 * metrics["false_positives"]
    )


def test_champion_profit_is_none_before_the_first_registration(monkeypatch) -> None:
    client = Mock()
    client.get_registered_model.side_effect = MlflowException(
        "not found", error_code=RESOURCE_DOES_NOT_EXIST
    )
    monkeypatch.setattr(train_job, "MlflowClient", lambda: client)

    assert train_job.champion_profit("churn", "champion", pd.DataFrame()) is None


def test_champion_profit_does_not_hide_registry_failures(monkeypatch) -> None:
    client = Mock()
    client.get_registered_model.side_effect = MlflowException("down", error_code=INTERNAL_ERROR)
    monkeypatch.setattr(train_job, "MlflowClient", lambda: client)

    with pytest.raises(MlflowException):
        train_job.champion_profit("churn", "champion", pd.DataFrame())


@pytest.mark.parametrize(
    ("incumbent", "promoted"),
    [(None, True), (100.0, True), (200.0, False), (300.0, False)],
)
def test_gate_promotes_only_a_strictly_better_challenger(
    monkeypatch, frame: pd.DataFrame, incumbent: float | None, promoted: bool
) -> None:
    profits = {"logistic_regression": 50.0, "lightgbm": 200.0}
    mlflow_mock, client = Mock(), Mock()
    mlflow_mock.register_model.return_value.version = "7"
    monkeypatch.setattr(train_job, "mlflow", mlflow_mock)
    monkeypatch.setattr(train_job, "MlflowClient", lambda: client)
    monkeypatch.setattr(train_job, "load_training_frame", lambda *_: frame)
    monkeypatch.setattr(train_job, "fit_candidate", lambda family, _train: family)
    monkeypatch.setattr(
        train_job,
        "log_run",
        lambda family, *_: (f"runs:/{family}", {"business_profit_eur": profits[family]}),
    )
    monkeypatch.setattr(train_job, "champion_profit", lambda *_: incumbent)

    train_job.run(Path("unused"), Path("unused"), "experiment", "churn", "champion", "2026-04-01")

    if promoted:
        mlflow_mock.register_model.assert_called_once_with("runs:/lightgbm", "churn")
        client.set_registered_model_alias.assert_called_once_with("churn", "champion", "7")
    else:
        mlflow_mock.register_model.assert_not_called()
        client.set_registered_model_alias.assert_not_called()
