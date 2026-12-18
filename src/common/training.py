"""Feast training data and experiments shared by the sandbox and training CLI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
import numpy as np
import pandas as pd
from feast import FeatureStore
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_repo.features import employee_churn_fv

if TYPE_CHECKING:
    import optuna

TARGET = "churned_within_30d"
FEATURES = [field.name for field in employee_churn_fv.features]
CATEGORICAL = ["department", "seniority_level", "work_mode"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]
LABEL_WINDOW = pd.Timedelta(days=30)
JOIN_BATCH_SIZE = 4_000
RETENTION_SAVINGS_EUR = 13_000
INTERVENTION_COST_EUR = 2_000
BREAK_EVEN_THRESHOLD = INTERVENTION_COST_EUR / (RETENTION_SAVINGS_EUR + INTERVENTION_COST_EUR)


@dataclass
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    cutoff: pd.Timestamp


def load_split(entity_input: Path, feast_repo: Path, cutoff_date: str) -> Split:
    """Keep the label on the spine so Feast can reorder rows without misalignment."""
    spine = pd.read_parquet(entity_input, columns=["emp_id", "event_timestamp", TARGET])
    spine["event_timestamp"] = pd.to_datetime(spine["event_timestamp"], utc=True)
    if spine.isna().any().any() or not spine[TARGET].isin([0, 1]).all():
        raise ValueError("Expected complete employee keys, timestamps and binary churn labels.")

    store = FeatureStore(repo_path=str(feast_repo))
    # Feast's file store expands each request against all dates for that employee
    # before filtering by time. Bound this intermediate join on the local stack.
    refs = [f"{employee_churn_fv.name}:{name}" for name in FEATURES]
    batches = []
    for start in range(0, len(spine), JOIN_BATCH_SIZE):
        batch = spine.iloc[start : start + JOIN_BATCH_SIZE].copy()
        batches.append(store.get_historical_features(entity_df=batch, features=refs).to_df())
    if not batches:
        raise ValueError("Empty T0 entity spine.")
    data = pd.concat(batches, ignore_index=True)
    if len(data) != len(spine) or data[FEATURES].isna().all(axis=1).any():
        raise ValueError("Incomplete Feast historical join. Rebuild the T0 feature view.")

    return temporal_split(data, pd.to_datetime(cutoff_date, utc=True))


def temporal_split(data: pd.DataFrame, cutoff: pd.Timestamp) -> Split:
    """Apply the same label-window gap to the outer and inner splits."""
    timestamps = pd.to_datetime(data["event_timestamp"], utc=True)
    # A training label is only known once its entire forward window has elapsed.
    train = data[timestamps + LABEL_WINDOW < cutoff]
    validation = data[timestamps >= cutoff]
    for name, frame in [("training", train), ("validation", validation)]:
        if frame[TARGET].nunique() != 2:
            raise ValueError(f"{name} needs both churn classes; check cutoff and 30-day gap.")
    return Split(train, validation, cutoff)


def candidates() -> dict[str, Pipeline]:
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "lightgbm": LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=15, random_state=42, verbosity=-1
        ),
        "neural_network": MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.1, random_state=42),
        # Smooth near-zero within-class variances of rare one-hot categories.
        "gaussian_nb": GaussianNB(var_smoothing=0.01),
    }
    pipelines = {}
    for name, model in models.items():
        preprocess = ColumnTransformer(
            [
                (
                    "numeric",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    NUMERIC,
                ),
                (
                    "category",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                    CATEGORICAL,
                ),
            ],
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        # The experiment replaces this starting threshold before fitting the final model.
        pipelines[name] = Pipeline(
            [
                ("preprocess", preprocess),
                ("decision", FixedThresholdClassifier(model, threshold=BREAK_EVEN_THRESHOLD)),
            ]
        )
    return pipelines


def tuning_split(train: pd.DataFrame) -> Split:
    """Reserve the last 20% of training dates for model and threshold selection."""
    dates = pd.to_datetime(train["event_timestamp"], utc=True).dt.normalize()
    dates = dates.drop_duplicates().sort_values()
    return temporal_split(train, dates.iloc[len(dates) * 4 // 5])


def intervention_gains(labels: pd.Series) -> np.ndarray:
    """Profit in euros for each employee-day if flagged."""
    return np.where(labels == 1, RETENTION_SAVINGS_EUR, -INTERVENTION_COST_EUR)


def best_profit_threshold(labels: pd.Series, scores: np.ndarray) -> tuple[float, int]:
    """Maximize inner profit for score >= threshold, preferring fewer flags on ties."""
    # Accumulate whole groups of equal scores: a threshold cannot split a tie.
    by_score = pd.Series(intervention_gains(labels), index=scores).groupby(level=0).sum()
    # Include the most conservative valid cutoff, even if no score reaches it.
    by_score.loc[1.0] = by_score.get(1.0, 0)
    profits = by_score.sort_index(ascending=False).cumsum()
    return float(profits.idxmax()), int(profits.max())


def tune_lightgbm(model: Pipeline, inner: Split, n_trials: int) -> optuna.Study:
    """Search tree settings using the shared temporal objective."""

    def suggest(trial: optuna.Trial) -> dict:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 350, step=25),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 48),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 2000, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 30.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }

    return tune_estimator(model, inner, n_trials, suggest)


def tune_neural_network(model: Pipeline, inner: Split, n_trials: int) -> optuna.Study:
    """Tune the MLP's activation, regularization, and Adam learning rate."""

    def suggest(trial: optuna.Trial) -> dict:
        return {
            "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
            "alpha": trial.suggest_float("alpha", 1e-4, 1.0, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 3e-4, 5e-3, log=True),
        }

    return tune_estimator(model, inner, n_trials, suggest)


def tune_estimator(
    model: Pipeline, inner: Split, n_trials: int, suggest: Callable[[optuna.Trial], dict]
) -> optuna.Study:
    """Maximize average precision on the inner holdout without changing the threshold."""
    import optuna

    if n_trials < 1:
        raise ValueError("Optuna needs at least one trial.")
    # Preprocessing is identical across trials. Fit it once, never on the inner holdout.
    preprocess = clone(model["preprocess"])
    x_train = preprocess.fit_transform(inner.train[FEATURES])
    x_eval = preprocess.transform(inner.validation[FEATURES])
    estimator = model["decision"].estimator

    def objective(trial: optuna.Trial) -> float:
        candidate = clone(estimator).set_params(**suggest(trial))
        candidate.fit(x_train, inner.train[TARGET])
        scores = candidate.predict_proba(x_eval)[:, 1]
        return float(average_precision_score(inner.validation[TARGET], scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    # Include the original configuration so the search has a baseline to beat.
    study.enqueue_trial(estimator.get_params())
    study.optimize(objective, n_trials=n_trials)
    return study


def evaluate(model: Pipeline, validation: pd.DataFrame) -> dict[str, float]:
    x, y = validation[FEATURES], validation[TARGET]
    predictions = model.predict(x)
    probabilities = model.predict_proba(x)[:, 1]
    gains = intervention_gains(y)
    _, fp, _, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "business_profit_eur": float(gains[np.asarray(predictions) == 1].sum()),
        "break_even_profit_eur": float(gains[probabilities >= BREAK_EVEN_THRESHOLD].sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
    }


def importance_plot(model: Pipeline, validation: pd.DataFrame) -> Figure:
    estimator = model["decision"].estimator_
    names = model["preprocess"].get_feature_names_out()
    if isinstance(estimator, LogisticRegression):
        values = np.abs(estimator.coef_[0])
        label = "Absolute logistic coefficient"
    elif isinstance(estimator, LGBMClassifier):
        values = estimator.booster_.feature_importance(importance_type="gain")
        label = "LightGBM split gain"
    else:
        # Shuffle original input columns so each categorical feature stays intact.
        names = np.asarray(FEATURES)
        values = permutation_importance(
            model,
            validation[FEATURES],
            validation[TARGET],
            scoring="average_precision",
            n_repeats=3,
            random_state=42,
        ).importances_mean
        label = "Mean drop in validation average precision after shuffling"
    top = np.argsort(values)[-15:]
    figure = Figure(figsize=(9, 6), layout="constrained")
    axis = figure.subplots()
    axis.barh(names[top], values[top])
    axis.set_xlabel(label)
    axis.set_title("Top 15 churn predictors")
    return figure


@dataclass
class Result:
    name: str
    model_uri: str
    metrics: dict[str, float]

    @property
    def score(self) -> tuple[float, float]:
        return self.metrics["business_profit_eur"], self.metrics["roc_auc"]


def experiment(name: str, model: Pipeline, split: Split, *, optuna_trials: int = 0) -> Result:
    """Fit on training rows only; log the full inference pipeline without registering it."""
    with mlflow.start_run(run_name=name):
        inner = tuning_split(split.train)
        if optuna_trials:
            estimator = model["decision"].estimator
            tuner = tune_neural_network if isinstance(estimator, MLPClassifier) else tune_lightgbm
            study = tuner(model, inner, optuna_trials)
            model["decision"].estimator.set_params(**study.best_params)
            mlflow.log_params(
                {
                    "optuna_trials": optuna_trials,
                    "optuna_objective": "average_precision",
                    "optuna_best_trial": study.best_trial.number,
                }
            )
            mlflow.log_metric("inner_average_precision", study.best_value)
            mlflow.log_table(
                study.trials_dataframe(attrs=("number", "value", "params")),
                "optuna_trials.json",
            )
        # Use out-of-time probabilities, never the outer validation labels.
        inner_model = clone(model).fit(inner.train[FEATURES], inner.train[TARGET])
        scores = inner_model.predict_proba(inner.validation[FEATURES])[:, 1]
        threshold, inner_profit = best_profit_threshold(inner.validation[TARGET], scores)
        model.set_params(decision__threshold=threshold)
        mlflow.log_metric("inner_business_profit_eur", inner_profit)
        mlflow.log_params(
            {
                "model": name,
                "inner_cutoff": inner.cutoff.isoformat(),
                "threshold_objective": "business_profit_eur",
                "features": FEATURES,
                "cutoff": split.cutoff.isoformat(),
                "label_window_days": LABEL_WINDOW.days,
                "train_rows": len(split.train),
                "validation_rows": len(split.validation),
                "threshold": model["decision"].threshold,
                **model["decision"].estimator.get_params(),
            }
        )
        x = split.train[FEATURES]
        model.fit(x, split.train[TARGET])
        metrics = evaluate(model, split.validation)
        mlflow.log_metrics(metrics)
        mlflow.log_figure(importance_plot(model, split.validation), "feature_importance.png")
        sample = x.head(10)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict(sample)),
            serialization_format="cloudpickle",
        )
        return Result(name, info.model_uri, metrics)
