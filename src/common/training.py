"""Training helpers shared by the sandbox notebook and the training job."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from feast import FeatureStore
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_repo.features import employee_churn_fv

TARGET = "churned_within_30d"
FEATURES = [field.name for field in employee_churn_fv.features]
CATEGORICAL = ["department", "seniority_level", "work_mode"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]

RETENTION_SAVINGS_EUR = 13_000
INTERVENTION_COST_EUR = 2_000

# Last days of the training window, held out to choose the decision threshold.
THRESHOLD_HOLDOUT_DAYS = 30
# The Feast file store joins on emp_id before it filters by time, so one request
# row fans out to every snapshot of that employee. Chunking bounds that frame.
JOIN_CHUNK_ROWS = 20_000

# MLflow stores scikit-learn models with skops, which only loads allow-listed types.
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "numpy.dtype",
]

# About 1.5% of employee-days are positive, hence the balanced class weights.
# LightGBM is kept shallow: 1,200 employees is little to learn from.
CLASSIFIERS = {
    "logistic_regression": (LogisticRegression, {"class_weight": "balanced", "max_iter": 2000}),
    "lightgbm": (
        LGBMClassifier,
        {
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "class_weight": "balanced",
            "random_state": 42,
            "verbose": -1,
        },
    ),
}


def load_training_frame(entity_input: Path, feast_repo: Path) -> pd.DataFrame:
    """Join the labelled T0 spine to the feature view, point-in-time."""
    spine = pd.read_parquet(entity_input, columns=["emp_id", "event_timestamp", TARGET])
    store = FeatureStore(repo_path=str(feast_repo))
    refs = [f"{employee_churn_fv.name}:{name}" for name in FEATURES]
    chunks = [
        store.get_historical_features(
            entity_df=spine.iloc[start : start + JOIN_CHUNK_ROWS], features=refs
        ).to_df()
        for start in range(0, len(spine), JOIN_CHUNK_ROWS)
    ]
    frame = pd.concat(chunks, ignore_index=True)
    if len(frame) != len(spine):
        raise RuntimeError(f"Feast returned {len(frame):,} rows for {len(spine):,} entities.")
    # Counts arrive as nullable integers; floats keep the schema stable when a batch has gaps.
    frame[NUMERIC] = frame[NUMERIC].astype("float64")
    return frame.sort_values(["event_timestamp", "emp_id"], ignore_index=True)


def temporal_split(
    frame: pd.DataFrame, cutoff_date: str, gap_days: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train strictly before the cutoff, validate from the cutoff on.

    `gap_days` also drops the last days before the cutoff. Their 30-day labels are
    decided by departures that happen inside the validation period.
    """
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    timestamps = frame["event_timestamp"]
    return (
        frame[timestamps < cutoff - pd.Timedelta(days=gap_days)],
        frame[timestamps >= cutoff],
    )


def build_pipeline(family: str, threshold: float = 0.5) -> Pipeline:
    """Imputation, encoding and the classifier, with the decision threshold built in."""
    estimator_class, params = CLASSIFIERS[family]
    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                NUMERIC,
            ),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    classifier = FixedThresholdClassifier(estimator_class(**params), threshold=threshold)
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def business_profit(y_true, y_pred) -> float:
    """EUR 13,000 saved per flagged leaver minus EUR 2,000 per needless intervention."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    true_positives = int(((y_true == 1) & (y_pred == 1)).sum())
    false_positives = int(((y_true == 0) & (y_pred == 1)).sum())
    return float(true_positives * RETENTION_SAVINGS_EUR - false_positives * INTERVENTION_COST_EUR)


def best_threshold(y_true, proba) -> float:
    """Probability cut-off on a 0.01 grid that earns the most."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    profits = [business_profit(y_true, proba >= cutoff) for cutoff in grid]
    return float(grid[int(np.argmax(profits))])


def fit_candidate(family: str, train: pd.DataFrame) -> Pipeline:
    """Choose the threshold on the last training days, then refit on the whole window."""
    holdout_start = train["event_timestamp"].max() - pd.Timedelta(days=THRESHOLD_HOLDOUT_DAYS - 1)
    earlier = train[train["event_timestamp"] < holdout_start]
    holdout = train[train["event_timestamp"] >= holdout_start]

    probe = build_pipeline(family).fit(earlier[FEATURES], earlier[TARGET])
    threshold = best_threshold(holdout[TARGET], probe.predict_proba(holdout[FEATURES])[:, 1])
    return build_pipeline(family, threshold).fit(train[FEATURES], train[TARGET])


def evaluate(model: Pipeline, frame: pd.DataFrame) -> dict[str, float]:
    labels = frame[TARGET]
    predictions = model.predict(frame[FEATURES])
    return {
        "roc_auc": float(roc_auc_score(labels, model.predict_proba(frame[FEATURES])[:, 1])),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "business_profit_eur": business_profit(labels, predictions),
        "true_positives": float(((labels == 1) & (predictions == 1)).sum()),
        "false_positives": float(((labels == 0) & (predictions == 1)).sum()),
    }


def importance_figure(model: Pipeline, top: int = 15) -> Figure:
    estimator = model["classifier"].estimator_
    names = model["preprocess"].get_feature_names_out()
    if isinstance(estimator, LGBMClassifier):
        values = estimator.booster_.feature_importance(importance_type="gain")
        label = "Total split gain"
    else:
        values = np.abs(estimator.coef_[0])
        label = "Absolute coefficient (standardised inputs)"

    order = np.argsort(values)[-top:]
    figure = Figure(figsize=(8, 5), layout="constrained")
    axis = figure.subplots()
    axis.barh(names[order], values[order])
    axis.set_xlabel(label)
    axis.set_title(f"Top {top} features: {type(estimator).__name__}")
    return figure


def log_run(
    family: str,
    model: Pipeline,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    cutoff_date: str,
) -> tuple[str, dict[str, float]]:
    """Log one candidate to the active experiment; return its model URI and metrics."""
    metrics = evaluate(model, validation)
    sample = validation[FEATURES].head(100)
    with mlflow.start_run(run_name=family):
        mlflow.log_params(
            {
                "model_family": family,
                "cutoff_date": cutoff_date,
                "threshold": model["classifier"].threshold,
                "train_rows": len(train),
                "validation_rows": len(validation),
                "features": ",".join(FEATURES),
                **CLASSIFIERS[family][1],
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_figure(importance_figure(model), "feature_importance.png")
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample.head(5),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    return info.model_uri, metrics
