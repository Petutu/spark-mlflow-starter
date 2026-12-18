"""Milestone 2 tests without external services."""

from importlib import import_module
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS, RESOURCE_DOES_NOT_EXIST

from src.common import training

cli = import_module("src.02_train_model")


def test_deleted_experiment_uses_and_reuses_replacement(monkeypatch):
    client = Mock()
    tracking = Mock()
    monkeypatch.setattr(cli, "MlflowClient", lambda: client)
    monkeypatch.setattr(cli, "mlflow", tracking)
    deleted = Mock(lifecycle_stage="deleted")
    replacement = Mock(lifecycle_stage="active", experiment_id="42")
    client.get_experiment_by_name.side_effect = [
        deleted,
        deleted,
        None,
        deleted,
        deleted,
        replacement,
    ]
    client.create_experiment.return_value = "42"
    cli.activate_training_experiment("churn")
    cli.activate_training_experiment("churn")
    client.create_experiment.assert_called_once_with("churn-3")
    assert [call.kwargs for call in tracking.set_experiment.call_args_list] == [
        {"experiment_id": "42"},
        {"experiment_id": "42"},
    ]
    client.restore_experiment.assert_not_called()
    client.delete_experiment.assert_not_called()


def test_experiment_creation_race_activates_existing_experiment(monkeypatch):
    client = Mock()
    tracking = Mock()
    monkeypatch.setattr(cli, "MlflowClient", lambda: client)
    monkeypatch.setattr(cli, "mlflow", tracking)
    client.get_experiment_by_name.side_effect = [
        None,
        Mock(lifecycle_stage="active", experiment_id="42"),
    ]
    client.create_experiment.side_effect = MlflowException("exists", RESOURCE_ALREADY_EXISTS)
    cli.activate_training_experiment("churn")
    tracking.set_experiment.assert_called_once_with(experiment_id="42")


def test_historical_split_keeps_labels_and_excludes_unfinished_windows(tmp_path, monkeypatch):
    spine = pd.DataFrame(
        {
            "emp_id": list("abcde"),
            "event_timestamp": pd.to_datetime(
                ["2026-04-14", "2026-04-15", "2026-05-15", "2026-01-01", "2026-06-01"]
            ),
            training.TARGET: [1, 0, 0, 0, 1],
            "daily_hours": 999,
        }
    )
    path = tmp_path / "input.parquet"
    spine.to_parquet(path)

    def historical(entity_df, features):
        assert list(entity_df) == ["emp_id", "event_timestamp", training.TARGET]
        assert len(features) == 18
        assert f"employee_churn_features:{training.TARGET}" not in features
        data = entity_df.iloc[::-1].assign(**dict.fromkeys(training.FEATURES, 7))
        return Mock(to_df=lambda: data)

    store = Mock(get_historical_features=historical)
    monkeypatch.setattr(training, "FeatureStore", Mock(return_value=store))
    monkeypatch.setattr(training, "JOIN_BATCH_SIZE", 2)
    split = training.load_split(path, tmp_path, "2026-05-15")
    assert split.train.set_index("emp_id")[training.TARGET].to_dict() == {"a": 1, "d": 0}
    assert split.validation.set_index("emp_id")[training.TARGET].to_dict() == {"c": 0, "e": 1}
    assert split.train.daily_hours.eq(7).all()
    with pytest.raises(ValueError, match="validation"):
        training.load_split(path, tmp_path, "2027-01-01")


@pytest.mark.parametrize(
    "name", ["logistic_regression", "lightgbm", "neural_network", "gaussian_nb"]
)
def test_pipeline_handles_drift_and_starts_at_break_even(name):
    features = pd.DataFrame(1.0, index=range(1000), columns=training.NUMERIC)
    features[training.CATEGORICAL] = "known"
    features["daily_hours"] = np.repeat([6.0, 10.0], [800, 200])
    labels = (features["daily_hours"] > 8).astype(int)
    # Keep the signal informative but not perfectly separable.
    labels.iloc[::10] = 1 - labels.iloc[::10]
    model = training.candidates()[name].fit(features[training.FEATURES], labels)
    incoming = features[training.FEATURES].iloc[[0, -1]].copy()
    incoming["enps_score"] = np.nan
    incoming["department"] = "unseen"
    probabilities = model.predict_proba(incoming)[:, 1]
    assert np.isfinite(probabilities).all()
    np.testing.assert_array_equal(model.predict(incoming), probabilities >= 2_000 / 15_000)
    validation = features.assign(**{training.TARGET: labels})
    plot = training.importance_plot(model, validation)
    assert len(plot.axes[0].patches) == 15
    if name in {"neural_network", "gaussian_nb"}:
        assert plot.axes[0].get_yticklabels()[-1].get_text() == "daily_hours"


def test_metrics_use_decisions_for_profit_and_probabilities_for_auc():
    data = pd.DataFrame(1, index=range(4), columns=training.FEATURES)
    data[training.TARGET] = [1, 0, 1, 0]
    model = Mock()
    model.predict.return_value = [1, 1, 0, 0]
    model.predict_proba.return_value = np.array([[0.2, 0.8], [0.7, 0.3], [0.9, 0.1], [0.95, 0.05]])
    metrics = training.evaluate(model, data)
    assert metrics["business_profit_eur"] == 11_000
    assert metrics["break_even_profit_eur"] == 11_000
    assert metrics["roc_auc"] == 0.75
    assert metrics["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert metrics["f1"] == 0.5


@pytest.mark.parametrize(
    "labels,scores,expected_threshold,expected_profit",
    [
        ([0, 1, 0, 1], [0.2, 0.9, 0.8, 0.7], 0.7, 24_000),
        ([1, 0, 0], [0.1, 0.1, 0.01], 0.1, 11_000),
        ([0] * 7 + [1], [0.9] * 7 + [0.2], 1.0, 0),
        ([1] + [0] * 13 + [1, 1], [0.9] + [0.6] * 15, 0.9, 13_000),
        ([1, 0], [1.0, 0.5], 1.0, 13_000),
    ],
)
def test_profit_search_groups_equal_scores_and_prefers_fewer_flags(
    labels, scores, expected_threshold, expected_profit
):
    threshold, profit = training.best_profit_threshold(pd.Series(labels), np.array(scores))
    assert threshold == expected_threshold
    assert profit == expected_profit


def test_optuna_uses_purged_training_history_and_includes_baseline(monkeypatch):
    train = pd.DataFrame(1.0, index=range(200), columns=training.NUMERIC)
    train[training.CATEGORICAL] = "known"
    train["event_timestamp"] = pd.date_range("2026-01-01", periods=100, tz="UTC").repeat(2)
    train[training.TARGET] = np.arange(len(train)) % 2
    train["daily_hours"] = 7 + train[training.TARGET]
    model = training.candidates()["lightgbm"]
    original_fit = training.LGBMClassifier.fit
    fit_indices = []

    def capture_fit(estimator, x, y):
        fit_indices.append(x.index.tolist())
        return original_fit(estimator, x, y)

    monkeypatch.setattr(training.LGBMClassifier, "fit", capture_fit)
    inner = training.tuning_split(train.sample(frac=1, random_state=10))
    study = training.tune_lightgbm(model, inner, 2)
    # 80 pre-holdout dates minus 30 days of overlapping labels, two rows per date.
    assert len(fit_indices) == 2
    assert all(sorted(indices) == list(range(100)) for indices in fit_indices)
    assert study.trials[0].params["num_leaves"] == 15
    assert study.trials[0].params != study.trials[1].params
    assert study.best_value == 1.0
    assert all("threshold" not in trial.user_attrs for trial in study.trials)
    assert model["decision"].threshold == training.BREAK_EVEN_THRESHOLD
    assert not hasattr(model["preprocess"], "transformers_")


@pytest.mark.parametrize(
    "name,trials",
    [("logistic_regression", 0), ("lightgbm", 0), ("lightgbm", 2), ("neural_network", 2)],
)
def test_experiment_selects_profit_threshold_before_refit(monkeypatch, name, trials):
    model = training.candidates()[name]
    if name == "neural_network":
        # Pin scores in this orchestration test; the real MLP can produce different
        # probabilities after refitting, even on constant inputs.
        def predict_proba(self, x):
            return np.full((len(x), 2), 0.5)

        monkeypatch.setattr(training.MLPClassifier, "predict_proba", predict_proba)
    data = pd.DataFrame(1.0, index=range(200), columns=training.NUMERIC)
    data[training.CATEGORICAL] = "known"
    data["event_timestamp"] = pd.date_range("2026-01-01", periods=100, tz="UTC").repeat(2)
    data[training.TARGET] = np.arange(len(data)) % 2
    # Inner holdout: all scores are 0.5 and flagging everyone is profitable.
    # Outer holdout: flagging anyone loses money. Its labels must not affect selection.
    validation = data.copy()
    validation["event_timestamp"] += pd.Timedelta(days=140)
    validation[training.TARGET] = 0
    validation.loc[0, training.TARGET] = 1
    split = training.Split(data, validation, pd.Timestamp("2026-05-15", tz="UTC"))
    study = Mock(
        best_params={"alpha": 0.02} if name == "neural_network" else {"num_leaves": 8},
        best_trial=Mock(number=1),
        best_value=0.4,
    )
    tracking = MagicMock()
    monkeypatch.setattr(training, "mlflow", tracking)
    tree_tuner = Mock(return_value=study)
    network_tuner = Mock(return_value=study)
    monkeypatch.setattr(training, "tune_lightgbm", tree_tuner)
    monkeypatch.setattr(training, "tune_neural_network", network_tuner)
    result = training.experiment(name, model, split, optuna_trials=trials)
    tracking.log_metric.assert_any_call("inner_business_profit_eur", 220_000)
    assert tracking.log_params.call_args.args[0]["threshold"] == pytest.approx(0.5)
    logged = tracking.sklearn.log_model.call_args.args[0]
    if trials:
        tracking.log_metric.assert_any_call("inner_average_precision", 0.4)
        if name == "neural_network":
            network_tuner.assert_called_once()
            tree_tuner.assert_not_called()
            assert logged["decision"].estimator_.alpha == 0.02
        else:
            tree_tuner.assert_called_once()
            network_tuner.assert_not_called()
            assert logged["decision"].estimator_.num_leaves == 8
    assert logged["decision"].threshold == pytest.approx(0.5)
    assert logged.predict(data[training.FEATURES]).all()
    assert result.metrics["business_profit_eur"] == -385_000


def test_negative_trials_rejected_before_fetching_features():
    with pytest.raises(ValueError, match="non-negative"):
        cli.run(None, None, "test", "test", "test", "2026-05-15", optuna_trials=-1)


@pytest.mark.parametrize("trials,mlp_trials", [(0, 0), (30, 0), (0, 12), (30, 12)])
def test_training_routes_each_trial_budget(monkeypatch, tmp_path, trials, mlp_trials):
    split = Mock()
    monkeypatch.setattr(cli, "load_split", Mock(return_value=split))
    monkeypatch.setattr(cli, "mlflow", Mock())
    monkeypatch.setattr(cli, "activate_training_experiment", Mock())
    baseline = Mock(score=(100, 0.7))
    challenger = Mock(score=(90, 0.9))
    network = Mock(score=(120, 0.8))
    bayes = Mock(score=(80, 0.6))
    experiments = Mock(side_effect=[baseline, challenger, network, bayes])
    monkeypatch.setattr(cli, "experiment", experiments)
    gate = Mock()
    monkeypatch.setattr(cli, "promote", gate)
    cli.run(
        tmp_path,
        tmp_path,
        "test",
        "churn",
        "live",
        "2026-05-15",
        optuna_trials=trials,
        mlp_optuna_trials=mlp_trials,
    )
    assert [
        (call.args[0], call.kwargs["optuna_trials"]) for call in experiments.call_args_list
    ] == [
        ("logistic_regression", 0),
        ("lightgbm_optuna" if trials else "lightgbm", trials),
        ("neural_network_optuna" if mlp_trials else "neural_network", mlp_trials),
        ("gaussian_nb", 0),
    ]
    gate.assert_called_once_with(network, split, "churn", "live")


@pytest.mark.parametrize(
    "profit,auc,expected",
    [(1, 0.6, True), (0, 0.9, True), (0, 0.8, False), (-1, 0.99, False)],
)
def test_promotion_requires_strict_improvement(monkeypatch, profit, auc, expected):
    client = Mock()
    client.get_registered_model.return_value.aliases = {"live": "4"}
    monkeypatch.setattr(cli, "MlflowClient", lambda: client)
    tracking = Mock()
    tracking.register_model.return_value.version = "5"
    monkeypatch.setattr(cli, "mlflow", tracking)
    monkeypatch.setattr(
        cli, "evaluate", Mock(return_value={"business_profit_eur": 0, "roc_auc": 0.8})
    )
    best = training.Result(
        "candidate", "models:/new", {"business_profit_eur": profit, "roc_auc": auc}
    )
    cli.promote(best, Mock(), "churn", "live")
    tracking.sklearn.load_model.assert_called_once_with("models:/churn/4")
    if expected:
        tracking.register_model.assert_called_once_with(best.model_uri, "churn")
        client.set_registered_model_alias.assert_called_once_with("churn", "live", "5")
    else:
        tracking.register_model.assert_not_called()
        client.set_registered_model_alias.assert_not_called()


def test_first_promotion_does_not_mask_registry_errors(monkeypatch):
    client = Mock()
    monkeypatch.setattr(cli, "MlflowClient", lambda: client)
    tracking = Mock()
    monkeypatch.setattr(cli, "mlflow", tracking)
    client.get_registered_model.side_effect = MlflowException("unavailable")
    with pytest.raises(MlflowException, match="unavailable"):
        cli.promote(Mock(), Mock(), "churn", "live")
    tracking.register_model.assert_not_called()
    client.get_registered_model.side_effect = MlflowException("missing", RESOURCE_DOES_NOT_EXIST)
    cli.promote(Mock(), Mock(), "churn", "live")
    client.set_registered_model_alias.assert_called_once()
