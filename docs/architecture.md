# MLOps Architecture Design Document

All numbers below come from the real 200-day R2 dataset (`make seed-data`), a run of
`make build-features train infer monitor` and the executed `notebooks/sandbox.ipynb`.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

**Rolling features** ([`src/common/features.py`](../src/common/features.py)). `T0` has one row
per employee and day, so a window of N rows covers N days. Both windows are partitioned by
`emp_id`, ordered by `event_timestamp` and end at the current row:

| Feature | Window | Definition |
| :--- | :--- | :--- |
| `avg_daily_hours_7d` | `rowsBetween(-6, 0)` | mean `daily_hours` |
| `avg_daily_hours_30d` | `rowsBetween(-29, 0)` | mean `daily_hours` |
| `overtime_days_7d` | `rowsBetween(-6, 0)` | days with `daily_hours > 9.0` |
| `weekend_work_days_30d` | `rowsBetween(-29, 0)` | sum of `is_weekend_work` |
| `avg_billable_ratio_30d` | `rowsBetween(-29, 0)` | mean `billable_ratio` |

A frame that stops at the current row cannot read a later day, which is what keeps the features
leak-free. The first days of an employee simply have shorter windows. The same function builds
the features for training (Milestone 1) and for scoring (Milestone 3), so the two cannot diverge.

**Feast definitions** ([`feature_repo/features.py`](../feature_repo/features.py)). The entity is
`emp_id`. The `FileSource` reads the Parquet table in MinIO with `timestamp_field="event_timestamp"`
(when the values became true) and `created_timestamp_column="created_timestamp"` (when the row was
written, used to pick the newest version if a day is rebuilt). The feature view exposes the five
rolling features plus 13 profile and survey attributes, with a 365-day TTL. The label
`churned_within_30d` is dropped before the table is written; training joins it from the entity
spine instead.

**Point-in-time join.** `store.get_historical_features()` receives `(emp_id, event_timestamp)`
pairs and returns, for each pair, the newest feature row of that employee whose
`event_timestamp` is not later than the requested one. `src/01_build_features.py` checks this on
every run: it requests 500 sampled keys once at their snapshot time and once 12 hours later, and
fails unless both requests return the same snapshot (the noon request must not pick up the next
day). It also reads one employee back from Redis.

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`), materialized for the `T0` date range
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`,
  `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d`

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

**Setup** ([`src/common/training.py`](../src/common/training.py), shared by the notebook and
`src/02_train_model.py`). The labelled spine of `T0` is joined to the 18 features of the Feast
feature view. The split is by date:

| Split | Rows | Positives | Leavers |
| :--- | ---: | ---: | ---: |
| Train (`event_timestamp < 2026-05-15`) | 158,434 | 2,246 (1.42%) | 84 |
| Validation (`event_timestamp >= 2026-05-15`) | 52,617 | 1,016 (1.93%) | 50 |

Both candidates share one scikit-learn pipeline: median imputation and scaling for numeric
columns, most-frequent imputation and one-hot encoding for the three categorical ones, then the
classifier with `class_weight="balanced"`. The decision threshold is chosen for business profit
on the last 30 days of the training window and stored in the pipeline
(`FixedThresholdClassifier`), so `predict()` returns the business decision and inference needs
no knowledge of it. The validation period is never used to pick the threshold.

| Model | Temporal Split Cutoff | Threshold | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | 0.82 | 0.858 | 0.218 | 684,000 | No |
| LightGBM (Challenger) | `2026-05-15` | 0.52 | 0.817 | 0.290 | 2,464,000 | Yes (version 1) |

LightGBM ranks slightly worse overall (ROC-AUC) but is much more precise above its threshold:
360 true positives for 1,108 false positives, against 404 for 2,284. Profit only depends on
that part of the ranking, which is why it is the gate metric.

- **Promotion Gate Logic:** the run with the higher `business_profit_eur` is the challenger.
  The current `@champion` is loaded from the registry and rescored on the same validation rows,
  so the comparison holds even if the champion was trained with another cutoff. If the
  registered model or the alias does not exist yet, the challenger is registered and gets the
  alias. Otherwise it is promoted only on a strict improvement; a tie keeps the champion, so
  repeating the job on unchanged data creates no new version. Registry errors other than
  "model not found" are raised instead of being read as "no champion".

**Caveat: label overlap at the cutoff.** A row is positive when the employee leaves within the
next 30 days, so rows from the last 30 days before the cutoff are labelled by departures that
happen during validation. 21 leavers have positive rows on both sides of the split, and a
flexible model can score them by recognising the person. Refitting without those 30 days
(`temporal_split(..., gap_days=30)`, 123,943 training rows) and scoring the same validation
rows gives:

| Model | ROC-AUC | F1 | Business Profit (EUR) |
| :--- | :---: | :---: | ---: |
| Logistic Regression | 0.856 | 0.071 | 321,000 |
| LightGBM | 0.758 | 0.102 | -1,037,000 |

The training job keeps the assignment split, and that matches how the model is used here: `T1`
follows `T0` directly and `T0` already contains the labels of people who leave in July. In a
deployment where labels arrive 30 days late, the gap is the honest estimate and the linear
model is the safer choice. The comparison is reproduced in `notebooks/sandbox.ipynb`.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

### 4.1 Scoring and monitoring

`src/03_batch_inference.py` loads `models:/corptech_employee_churn@champion`, reads the input
columns from the model signature, computes the rolling features on the batch with the same
function as Milestone 1 and writes the batch with `prediction`, `prediction_proba` and the
resolved `model_version`. It imports nothing from the training code. `make infer` also scores
`T0`; that file is the monitoring reference, because prediction drift needs scores on both
sides.

`src/04_drift_monitoring.py` compares the reference with a scored batch using Evidently 0.7:

1. **Monitored columns (17):** the 16 raw input features shared by `T0`/`T1`/`T2` plus
   `prediction_proba`. Identifiers, timestamps and the target are excluded.
2. **Report:** `DataDriftPreset(method="psi")` (a column drifts at PSI ≥ 0.1),
   `ValueDrift(prediction_proba, psi)` and `MissingValueCount(enps_score)`, saved to
   `reports/drift_<batch>.html`.
3. **Batch decision:** `dataset_drift_detected = 1` when the share of drifted columns is ≥ 0.3
   or the prediction PSI is ≥ 0.2.
4. **Sinks:** gauges to the Pushgateway (`job="corptech_churn_drift"`, grouped by `batch`) under
   the metric names in `src/common/config.py`, and one row per run in Postgres
   `mlops_monitoring.drift_runs`.

### 4.2 Results against the scored `T0` reference

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | No (**STABLE**) | 0.118 (2 / 17) | 0.098 | 0.000 | 5.28 | 0.063 |
| `T2_drift` | **Yes** | 0.235 (4 / 17) | 0.342 | 0.150 (3,117 rows) | 7.40 | 0.051 |

| Column | PSI `T1_normal` | PSI `T2_drift` | Reading |
| :--- | ---: | ---: | :--- |
| `daily_hours` | 0.0043 | **4.4115** | +40% covariate shift |
| `months_since_promotion` | **0.7051** | **0.7051** | grows with the calendar, expected |
| `tenure_years` | **0.2331** | **0.2331** | grows with the calendar, expected |
| `enps_score` | 0.0099 | 0.0109 | PSI skips nulls, so the missing values do not show here |
| `prediction_proba` | 0.0979 | **0.3421** | model output shifts on `T2` |
| the other 12 features | ≤ 0.012 | ≤ 0.012 | stable |

Grafana after `T1_normal` alone: status **STABLE**, both alert rules *Normal*. After
`T2_drift`: **Dataset Drift Detected** and **Upstream eNPS Missing Values Spike** are *Firing*.

### 4.3 Diagnosis

- **`T1_normal` is healthy.** The only drifted inputs are `tenure_years` and
  `months_since_promotion`. Both increase with the date, so every batch after the reference
  period drifts on them; this says nothing about data quality.
- **`T2_drift` carries two separate incidents.**
  1. *Covariate shift in workload.* Mean `daily_hours` rises from 5.28 to 7.40. A typical
     7.5-hour day becomes 10.5 hours and crosses the 9-hour overtime line, so the model inputs
     move with it: `overtime_days_7d` 1.31 → 3.39, `avg_daily_hours_7d` 5.81 → 8.13.
  2. *Upstream data-quality bug.* 15% of `enps_score` is `NULL` (none in `T0` and `T1`). PSI is
     computed on non-null values and stays at 0.011, which is why the dedicated missing-value
     metric and alert exist.
- **Why inference does not fail on `T2`.** The pipeline imputes missing numeric values with the
  training median, so 3,117 rows are scored with an average eNPS instead of their own. The job
  exits cleanly and the output looks valid.
- **What it does to the predictions.** `T2` is `T1` moved forward 31 days with the two faults
  injected, so the batches can be compared row by row. A fifth of the rows change their score by
  more than 0.05, and the number of flagged employee-days drops from 348 to 239, although
  nothing about those employees changed. Rows with imputed eNPS lose the most (mean score 0.062
  → 0.043). The model was never trained on this workload range, so these scores cannot be
  trusted in either direction. Ground truth would only reveal that 30 days later.

### 4.4 Limits of this setup

- **The `T1` margin is thin.** Its prediction PSI is 0.098 against a threshold of 0.2. Two
  things inflate it. The reference is the scored `T0`, three quarters of which the model was
  trained on, so reference scores are sharper than on any new batch (99th percentile 0.90 in
  `T0`, 0.61 in `T1`). And the rolling windows restart with every batch: the first days of `T1`
  have short windows (`weekend_work_days_30d` averages 0.17 against 0.47 in `T0`). In an offline
  replay with other LightGBM seeds the `T1` value ranged from 0.09 to 0.32, so a retrain could
  raise a false alarm. Scoring the reference on out-of-time rows only and computing the windows
  over the preceding history would remove both effects.
- **A single-column shift does not set the batch flag.** `daily_hours` at PSI 4.4 moves the
  drifted share to only 0.235. The alert fires because the predictions shift; with a model that
  ignores workload it would stay silent. The per-feature panel should be read on every run.

### 4.5 Remediation

1. **Fix upstream before anything else.** Block a batch at ingestion when the `enps_score`
   missing share exceeds 5%, and trace the survey load that dropped the responses. Do not
   retrain on the broken batch.
2. **Find out whether the workload jump is real.** If it is a logging or unit error, repair the
   timesheet pipeline and rescore. If it is real and lasts, retrain once labels for the period
   have matured.
3. **Take the calendar features out of the drift share,** or compare them against a rolling
   reference. They drift in every batch and dilute the signal.
4. **Run the monitor after every scoring run.** `drift_runs` keeps the history that shows when
   an incident started.

### Grafana Dashboard Screenshots

Dashboard *CorpTech Churn MLOps — Drift & Data Quality Monitor*, champion version 1.

- **Healthy Batch (`T1_normal`):** status **STABLE**, drifted share 11.8%, prediction PSI 0.098,
  no missing eNPS, both alert rules *Normal*.

  ![Dashboard after T1_normal](images/grafana_t1_normal_dashboard.png)

  ![Alert rules after T1_normal: both normal](images/grafana_t1_normal_alerts.png)

- **Drift & DQ Alert (`T2_drift`):** status **DRIFT ALERT**, prediction PSI 0.342, 15% missing
  eNPS, both alert rules *Firing*.

  ![Dashboard after T2_drift](images/grafana_t2_drift_dashboard.png)

  ![Alert rules after T2_drift: both firing](images/grafana_t2_drift_alerts.png)

  ![Per-feature PSI for both batches](images/grafana_t2_drift_feature_psi.png)
