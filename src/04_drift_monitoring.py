"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

Compares a reference dataset (T0) against a scored production batch (T1/T2) with
Evidently 0.7 PSI drift + missing-value checks, then publishes the summary to:

- Prometheus Pushgateway (gauges consumed by the Grafana dashboard & alert rules)
- Postgres `mlops_monitoring.drift_runs` (audit history table shown in Grafana)
- an optional interactive HTML report (e.g. `reports/drift_T2_drift.html`)

`prediction_proba` is monitored only when both frames contain it, so the script also
runs on raw (unscored) batches before Milestone 3 predictions exist.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

# Raw input features shared by T0/T1/T2 (identifiers, timestamps and the target excluded).
MONITORED_FEATURES: tuple[str, ...] = (
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
)
PREDICTION_COLUMN = "prediction_proba"
MISSING_VALUE_COLUMN = "enps_score"

# Batch-level alert thresholds (see docs/STUDENT_ASSIGNMENT.md, Milestone 4).
DRIFT_SHARE_THRESHOLD = 0.3
PREDICTION_PSI_THRESHOLD = 0.2


@dataclass(frozen=True)
class DriftSummary:
    """Batch-level drift metrics extracted from an Evidently snapshot."""

    batch_name: str
    drifted_features_share: float
    feature_psi: dict[str, float]
    prediction_drift_score: float
    missing_value_ratio: dict[str, float]
    daily_hours_mean: float
    mean_predicted_prob: float | None
    dataset_drift_detected: bool
    model_name: str
    model_version: str | None = None
    report_path: str | None = None
    monitored_columns: list[str] = field(default_factory=list)

    @property
    def max_feature_psi(self) -> float:
        return max(self.feature_psi.values(), default=0.0)

    @property
    def enps_missing_ratio(self) -> float:
        return self.missing_value_ratio.get(MISSING_VALUE_COLUMN, 0.0)


def select_monitored_columns(ref_df: pd.DataFrame, curr_df: pd.DataFrame) -> list[str]:
    """Return monitored features present in both frames, plus `prediction_proba` if shared."""
    candidates = [*MONITORED_FEATURES, PREDICTION_COLUMN]
    columns = [c for c in candidates if c in ref_df.columns and c in curr_df.columns]
    if not columns:
        raise ValueError("Reference and current datasets share no monitored columns.")
    return columns


def build_report(columns: list[str]) -> Any:
    """Assemble the Evidently 0.7 report: PSI drift preset + prediction drift + eNPS nulls."""
    from evidently import Report
    from evidently.metrics import MissingValueCount, ValueDrift
    from evidently.presets import DataDriftPreset

    metrics: list[Any] = [DataDriftPreset(method="psi")]
    if PREDICTION_COLUMN in columns:
        metrics.append(ValueDrift(column=PREDICTION_COLUMN, method="psi"))
    if MISSING_VALUE_COLUMN in columns:
        metrics.append(MissingValueCount(column=MISSING_VALUE_COLUMN))
    return Report(metrics, include_tests=True)


def extract_summary(
    result: dict[str, Any],
    curr_df: pd.DataFrame,
    batch_name: str,
    model_name: str,
    model_version: str | None = None,
    report_path: str | None = None,
    monitored_columns: list[str] | None = None,
) -> DriftSummary:
    """Turn `snapshot.dict()` into a `DriftSummary` with batch-level decisions."""
    drifted_share = 0.0
    feature_psi: dict[str, float] = {}
    for metric in result.get("metrics", []):
        config = metric.get("config", {})
        metric_type = config.get("type", "")
        if metric_type.endswith("DriftedColumnsCount"):
            drifted_share = float(metric["value"]["share"])
        elif metric_type.endswith("ValueDrift"):
            # DataDriftPreset and the explicit prediction ValueDrift may repeat a column.
            feature_psi.setdefault(config["column"], float(metric["value"]))

    prediction_psi = feature_psi.pop(PREDICTION_COLUMN, 0.0)
    has_predictions = PREDICTION_COLUMN in curr_df.columns
    mean_prob = float(curr_df[PREDICTION_COLUMN].mean()) if has_predictions else None

    missing = {
        col: float(curr_df[col].isna().mean()) for col in MONITORED_FEATURES if col in curr_df
    }
    if has_predictions:
        missing[PREDICTION_COLUMN] = float(curr_df[PREDICTION_COLUMN].isna().mean())

    drift_detected = (
        drifted_share >= DRIFT_SHARE_THRESHOLD or prediction_psi >= PREDICTION_PSI_THRESHOLD
    )
    return DriftSummary(
        batch_name=batch_name,
        drifted_features_share=drifted_share,
        feature_psi=feature_psi,
        prediction_drift_score=prediction_psi,
        missing_value_ratio=missing,
        daily_hours_mean=float(curr_df["daily_hours"].mean()),
        mean_predicted_prob=mean_prob,
        dataset_drift_detected=drift_detected,
        model_name=model_name,
        model_version=model_version,
        report_path=report_path,
        monitored_columns=list(monitored_columns or []),
    )


def push_metrics(summary: DriftSummary, pushgateway_url: str, push_fn: Any = None) -> None:
    """Publish the summary as Prometheus gauges grouped by `batch`."""
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    registry = CollectorRegistry()
    Gauge(
        METRIC_DATASET_DRIFT_DETECTED,
        "1.0 when dataset or prediction drift exceeds threshold",
        registry=registry,
    ).set(1.0 if summary.dataset_drift_detected else 0.0)
    Gauge(
        METRIC_DATASET_DRIFT_SHARE,
        "Share of monitored columns with detected drift",
        registry=registry,
    ).set(summary.drifted_features_share)
    Gauge(
        METRIC_PREDICTION_DRIFT_SCORE,
        "PSI score on prediction_proba",
        registry=registry,
    ).set(summary.prediction_drift_score)

    psi_gauge = Gauge(
        METRIC_DATA_DRIFT_PSI, "Per-feature PSI score", ["feature"], registry=registry
    )
    for feature, psi in summary.feature_psi.items():
        psi_gauge.labels(feature=feature).set(psi)

    missing_gauge = Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Per-feature missing-value share",
        ["feature"],
        registry=registry,
    )
    for feature, ratio in summary.missing_value_ratio.items():
        missing_gauge.labels(feature=feature).set(ratio)

    if summary.mean_predicted_prob is not None:
        Gauge(
            METRIC_MEAN_PREDICTED_PROB,
            "Mean predicted churn probability for the batch",
            registry=registry,
        ).set(summary.mean_predicted_prob)

    (push_fn or push_to_gateway)(
        pushgateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        registry=registry,
        grouping_key={"batch": summary.batch_name},
    )


def persist_run(summary: DriftSummary, dsn: str, connect_fn: Any = None) -> None:
    """Insert one audit row into Postgres `drift_runs`."""
    if connect_fn is None:
        import psycopg2

        connect_fn = psycopg2.connect

    row = (
        summary.batch_name,
        summary.model_name,
        summary.model_version,
        summary.dataset_drift_detected,
        summary.drifted_features_share,
        summary.max_feature_psi,
        summary.prediction_drift_score,
        summary.enps_missing_ratio,
        summary.daily_hours_mean,
        summary.mean_predicted_prob if summary.mean_predicted_prob is not None else 0.0,
        summary.report_path,
    )
    conn = connect_fn(dsn)
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drift_runs (
                    batch_name, model_name, model_version, dataset_drift_detected,
                    drifted_features_share, max_feature_psi, prediction_drift_score,
                    enps_missing_ratio, daily_hours_mean, mean_predicted_prob, report_path
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                row,
            )
    finally:
        conn.close()


def check_batch_schema(ref_df: pd.DataFrame, curr_df: pd.DataFrame) -> list[str]:
    """Fail on unusable batches; return warnings for silently reduced monitoring coverage."""
    if "daily_hours" not in curr_df.columns:
        raise ValueError("Current batch has no 'daily_hours' column; cannot summarise it.")

    warnings = []
    lost = [c for c in MONITORED_FEATURES if c in ref_df.columns and c not in curr_df.columns]
    if lost:
        warnings.append(
            "current batch is missing monitored input columns (were they dropped "
            f"during scoring?): {', '.join(lost)}"
        )
    if PREDICTION_COLUMN in curr_df.columns and PREDICTION_COLUMN not in ref_df.columns:
        warnings.append(
            f"reference has no '{PREDICTION_COLUMN}', so prediction drift is skipped; "
            "pass a scored T0 reference (e.g. data/predictions_T0_reference.parquet)"
        )
    return warnings


def parse_model_uri(model_uri: str) -> tuple[str, str | None, str | None]:
    """Split `models:/name@alias` or `models:/name/version` into (name, version, alias)."""
    path = model_uri.removeprefix("models:/").strip("/")
    if "@" in path:
        name, alias = path.split("@", 1)
        return name, None, alias
    if "/" in path:
        name, version = path.rsplit("/", 1)
        return name, version, None
    return path, None, None


def resolve_model(curr_df: pd.DataFrame, settings: Settings) -> tuple[str, str | None]:
    """Model name & version that scored the batch, from its metadata columns if present."""
    name, version, alias = settings.mlflow_model_name, None, settings.mlflow_champion_alias
    if "model_uri" in curr_df.columns and curr_df["model_uri"].notna().any():
        name, version, alias = parse_model_uri(str(curr_df["model_uri"].dropna().iloc[0]))
    if "model_version" in curr_df.columns and curr_df["model_version"].notna().any():
        version = str(curr_df["model_version"].dropna().iloc[0])
    if version is not None or alias is None or PREDICTION_COLUMN not in curr_df.columns:
        return name, version  # Unscored batches involve no model version.

    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        return name, str(client.get_model_version_by_alias(name, alias).version)
    except Exception as exc:  # noqa: BLE001 - monitoring must not fail on registry lookup
        print(f"WARNING: could not resolve {name}@{alias} version: {exc}")
        return name, None


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> DriftSummary:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    settings = Settings.from_env()
    ref_df = pd.read_parquet(reference_path)
    curr_df = pd.read_parquet(current_path)

    for warning in check_batch_schema(ref_df, curr_df):
        print(f"WARNING: {warning}")
    columns = select_monitored_columns(ref_df, curr_df)
    model_name, model_version = resolve_model(curr_df, settings)

    report = build_report(columns)
    snapshot = report.run(reference_data=ref_df[columns], current_data=curr_df[columns])

    report_path: str | None = None
    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))
        report_path = str(html_report_path)

    summary = extract_summary(
        snapshot.dict(),
        curr_df,
        batch_name=batch_name,
        model_name=model_name,
        model_version=model_version,
        report_path=report_path,
        monitored_columns=columns,
    )

    push_metrics(summary, settings.pushgateway_url)
    persist_run(summary, settings.monitoring_postgres_dsn)
    print_summary(summary)
    return summary


def print_summary(summary: DriftSummary) -> None:
    status = "DRIFT DETECTED" if summary.dataset_drift_detected else "STABLE"
    drifted = sorted(
        (f for f, psi in summary.feature_psi.items() if psi >= 0.1),
        key=lambda f: -summary.feature_psi[f],
    )
    mean_prob = summary.mean_predicted_prob
    print(f"[{summary.batch_name}] {status}")
    print(
        f"  drifted share={summary.drifted_features_share:.3f} | "
        f"max PSI={summary.max_feature_psi:.4f} | "
        f"prediction PSI={summary.prediction_drift_score:.4f}"
    )
    print(
        f"  daily_hours PSI={summary.feature_psi.get('daily_hours', math.nan):.4f} | "
        f"enps_score missing={summary.enps_missing_ratio:.3f} | "
        f"daily_hours mean={summary.daily_hours_mean:.2f} | "
        f"mean prob={'n/a' if mean_prob is None else f'{mean_prob:.4f}'}"
    )
    print(f"  drifted features (PSI >= 0.1): {', '.join(drifted) or 'none'}")
    if summary.report_path:
        print(f"  HTML report: {summary.report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
    )
