"""Tests for Milestone 4 drift monitoring (Evidently -> Pushgateway & Postgres)."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
)

drift = importlib.import_module("src.04_drift_monitoring")


def _batch(n: int, seed: int, hours_scale: float = 1.0, enps_null_share: float = 0.0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "emp_id": [f"EMP_{i % 50:04d}" for i in range(n)],
            "event_timestamp": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
            "department": rng.choice(["Engineering", "Data", "Sales"], n),
            "daily_hours": rng.normal(7.5, 1.0, n) * hours_scale,
            "enps_score": rng.integers(0, 11, n).astype(float),
            "compa_ratio": rng.normal(1.0, 0.1, n),
        }
    )
    if enps_null_share:
        df.loc[df.sample(frac=enps_null_share, random_state=seed).index, "enps_score"] = np.nan
    return df


def _summary(**overrides):
    values = {
        "batch_name": "T2_drift",
        "drifted_features_share": 0.25,
        "feature_psi": {"daily_hours": 4.4, "enps_score": 0.01},
        "prediction_drift_score": 0.5,
        "missing_value_ratio": {"daily_hours": 0.0, "enps_score": 0.15},
        "daily_hours_mean": 7.4,
        "mean_predicted_prob": 0.12,
        "dataset_drift_detected": True,
        "model_name": "corptech_employee_churn",
        "model_version": "3",
        "report_path": "reports/drift_T2_drift.html",
    }
    values.update(overrides)
    return drift.DriftSummary(**values)


def test_select_monitored_columns_skips_ids_target_and_unshared_predictions() -> None:
    ref = _batch(10, 0).assign(churned_within_30d=0)
    curr = _batch(10, 1).assign(prediction_proba=0.1)

    columns = drift.select_monitored_columns(ref, curr)

    assert columns == ["department", "compa_ratio", "daily_hours", "enps_score"]
    assert "prediction_proba" in drift.select_monitored_columns(
        ref.assign(prediction_proba=0.1), curr
    )


def test_select_monitored_columns_rejects_disjoint_frames() -> None:
    with pytest.raises(ValueError, match="no monitored columns"):
        drift.select_monitored_columns(pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]}))


@pytest.mark.parametrize(
    ("share", "prediction_psi", "expected"),
    [(0.1, 0.0, False), (0.3, 0.0, True), (0.1, 0.2, True)],
)
def test_extract_summary_applies_batch_drift_thresholds(share, prediction_psi, expected) -> None:
    result = {
        "metrics": [
            {
                "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
                "value": {"count": 1.0, "share": share},
            },
            {
                "config": {"type": "evidently:metric_v2:ValueDrift", "column": "daily_hours"},
                "value": 0.05,
            },
            {
                "config": {"type": "evidently:metric_v2:ValueDrift", "column": "prediction_proba"},
                "value": prediction_psi,
            },
        ]
    }
    curr = _batch(20, 2).assign(prediction_proba=0.25)

    summary = drift.extract_summary(result, curr, batch_name="T1_normal", model_name="m")

    assert summary.dataset_drift_detected is expected
    assert summary.prediction_drift_score == prediction_psi
    assert "prediction_proba" not in summary.feature_psi
    assert summary.mean_predicted_prob == pytest.approx(0.25)


def test_evidently_report_flags_daily_hours_shift_and_enps_nulls() -> None:
    ref = _batch(2000, 10)
    curr = _batch(1000, 11, hours_scale=1.4, enps_null_share=0.15)
    columns = drift.select_monitored_columns(ref, curr)

    snapshot = drift.build_report(columns).run(
        reference_data=ref[columns], current_data=curr[columns]
    )
    summary = drift.extract_summary(snapshot.dict(), curr, batch_name="T2_drift", model_name="m")

    assert summary.feature_psi["daily_hours"] > 1.0
    assert summary.feature_psi["compa_ratio"] < 0.1
    assert summary.enps_missing_ratio == pytest.approx(0.15)
    assert summary.mean_predicted_prob is None
    assert summary.prediction_drift_score == 0.0


def test_push_metrics_uses_grafana_metric_names_and_batch_grouping() -> None:
    calls = []

    def fake_push(url, job, registry, grouping_key):
        calls.append((url, job, grouping_key, registry))

    drift.push_metrics(_summary(), "http://pushgateway:9091", push_fn=fake_push)

    url, job, grouping_key, registry = calls[0]
    assert (url, job, grouping_key) == (
        "http://pushgateway:9091",
        PUSHGATEWAY_JOB_NAME,
        {"batch": "T2_drift"},
    )
    assert registry.get_sample_value(METRIC_DATASET_DRIFT_DETECTED) == 1.0
    assert registry.get_sample_value(METRIC_DATASET_DRIFT_SHARE) == 0.25
    assert registry.get_sample_value(METRIC_PREDICTION_DRIFT_SCORE) == 0.5
    assert registry.get_sample_value(METRIC_MEAN_PREDICTED_PROB) == 0.12
    assert registry.get_sample_value(METRIC_DATA_DRIFT_PSI, {"feature": "daily_hours"}) == 4.4
    assert registry.get_sample_value(METRIC_MISSING_VALUE_RATIO, {"feature": "enps_score"}) == 0.15


def test_push_metrics_omits_mean_probability_for_unscored_batches() -> None:
    registries = []
    drift.push_metrics(
        _summary(mean_predicted_prob=None),
        "http://pushgateway:9091",
        push_fn=lambda url, job, registry, grouping_key: registries.append(registry),
    )
    assert registries[0].get_sample_value(METRIC_MEAN_PREDICTED_PROB) is None


class _FakeCursor:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self.sink.append((sql, params))


class _FakeConnection:
    def __init__(self):
        self.executed = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self.executed)

    def close(self):
        self.closed = True


def test_persist_run_inserts_drift_runs_row() -> None:
    conn = _FakeConnection()

    drift.persist_run(
        _summary(mean_predicted_prob=None), "postgresql://x", connect_fn=lambda d: conn
    )

    sql, params = conn.executed[0]
    assert "INSERT INTO drift_runs" in sql
    assert params == (
        "T2_drift",
        "corptech_employee_churn",
        "3",
        True,
        0.25,
        4.4,
        0.5,
        0.15,
        7.4,
        0.0,
        "reports/drift_T2_drift.html",
    )
    assert conn.closed


def test_check_batch_schema_warns_on_dropped_inputs_and_unscored_reference() -> None:
    ref = _batch(10, 0)
    curr = _batch(10, 1).drop(columns=["enps_score"]).assign(prediction_proba=0.2)

    warnings = drift.check_batch_schema(ref, curr)

    assert any("enps_score" in w for w in warnings)
    assert any("prediction drift is skipped" in w for w in warnings)
    assert drift.check_batch_schema(ref, _batch(10, 2)) == []


def test_check_batch_schema_rejects_batch_without_daily_hours() -> None:
    with pytest.raises(ValueError, match="daily_hours"):
        drift.check_batch_schema(_batch(5, 0), _batch(5, 1).drop(columns=["daily_hours"]))


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("models:/corptech_employee_churn@champion", ("corptech_employee_churn", None, "champion")),
        ("models:/corptech_employee_churn/7", ("corptech_employee_churn", "7", None)),
        ("models:/corptech_employee_churn", ("corptech_employee_churn", None, None)),
    ],
)
def test_parse_model_uri(uri, expected) -> None:
    assert drift.parse_model_uri(uri) == expected


def test_resolve_model_prefers_batch_metadata_without_registry_calls() -> None:
    settings = drift.Settings.from_env()
    scored = _batch(5, 0).assign(
        prediction_proba=0.1, model_uri="models:/other_model/4", model_version=None
    )

    assert drift.resolve_model(scored, settings) == ("other_model", "4")
    assert drift.resolve_model(_batch(5, 0), settings) == (settings.mlflow_model_name, None)
