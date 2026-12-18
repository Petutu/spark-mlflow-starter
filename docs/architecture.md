# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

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

<!-- TODO: Document:
1. Rolling window definitions (`7d` and `30d` window boundaries in PySpark) and why `rowsBetween` / `rangeBetween` avoids future leakage.
2. Entity key (`emp_id`), `timestamp_field` (`event_timestamp`), and `created_timestamp_column` configuration in `feature_repo/features.py`.
3. How `store.get_historical_features()` performs point-in-time joins when training on `T0`.
-->

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** <!-- TODO -->

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

The [sandbox](../notebooks/sandbox.ipynb) and [training job](../src/02_train_model.py)
use the same 18 Feast features and train-only preprocessing. On the landing-data T0
snapshot, 123,943 employee-days had complete 30-day label windows before the UTC
cutoff. We excluded 34,491 overlapping windows and validated on all 52,617 rows
from May 15 through June 30.

| Model | Selected threshold | Validation ROC-AUC | Average precision | Validation F1 | Profit at selected threshold (EUR) | Profit at 13.33% (EUR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 15.0264% | 0.8487 | 0.1363 | 0.0912 | 329,000 | 566,000 |
| LightGBM (original) | 100% | 0.7969 | 0.0655 | 0.0000 | 0 | -352,000 |
| LightGBM (30 Optuna trials) | 3.4637% | 0.8099 | 0.0806 | 0.1582 | -1,373,000 | -56,000 |
| Neural network (MLP) | 4.7921% | 0.7229 | 0.0603 | 0.1389 | -10,000 | -67,000 |
| Neural network (12 Optuna trials) | 0.3465% | 0.8415 | 0.1499 | 0.0563 | -52,225,000 | 248,000 |
| Gaussian Naive Bayes | 98.3295% | 0.8084 | 0.1091 | 0.0597 | 317,000 | -2,874,000 |

The neural network uses two hidden layers of 32 and 16 ReLU units. Gaussian
Naive Bayes uses variance smoothing of 0.01 to limit the influence of rare
one-hot categories. For both, MLflow plots the mean drop in validation average
precision over three permutations of each original feature.

Optuna maximizes average precision on the last 20% of training dates (March 25 to
April 14), with a second 30-day label gap. Trial 6 improved inner average precision
from 0.0403 to 0.0812. Its parameters were refitted on all eligible training rows
before evaluating the May 15 holdout.

For each model, the training job chooses the cutoff that maximizes
13,000 × TP − 2,000 × FP on the inner holdout. It evaluates all distinct
probabilities and 1.0, keeping equal scores together and preferring fewer flags
on ties. The cutoff stays fixed when the pipeline is refitted on all training rows.

The original LightGBM made no profitable interventions on the inner holdout,
so its cutoff was 100%. Tuned LightGBM earned €325,000 on that holdout but
flagged 331 true positives and 2,838 false positives in May–June. The existing
logistic regression champion (v1, 13.33%) still outperformed all six sandbox
candidates. Profit is simulated per employee-day, not per unique employee.

The tuned MLP improved validation ranking, but its selected threshold did not
transfer after refitting: it flagged 967 positives and 32,398 negatives on the
outer holdout. The fixed 13.33% comparator was profitable on the same scores.

**Promotion gate:** Rank by business profit, then ROC-AUC. If the registered model
or alias does not exist, register the winner and assign the alias. Otherwise, load
the aliased version and rescore it on the same validation rows. Only a strictly
better result creates a version and moves the alias. Registry errors other than
a missing model propagate rather than triggering promotion.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

> **Run:** real 200-day dataset, champion `models:/corptech_employee_churn@champion` **v1**
> (logistic regression), `make infer && make monitor`. The reference is the scored T0
> (`data/predictions_T0_reference.parquet`, 211,051 rows, mean churn probability 0.0117).

### 4.1 How the monitor works (`src/04_drift_monitoring.py`)

1. **Monitored columns (17):** the 16 raw input features shared by `T0`/`T1`/`T2`
   (3 categorical: `department`, `seniority_level`, `work_mode`; 13 numeric) plus
   `prediction_proba` (monitored only when *both* reference and current batch contain it). Identifiers,
   timestamps and the `churned_within_30d` target are never monitored.
2. **Evidently 0.7.23 report:** `DataDriftPreset(method="psi")` (per-column PSI, column drifts at
   PSI ≥ 0.1), `ValueDrift(prediction_proba, psi)` and `MissingValueCount(enps_score)`, saved as
   `reports/drift_<batch>.html`.
3. **Batch decision:** `dataset_drift_detected = 1` when the drifted-column share ≥ **0.3** or the
   prediction PSI ≥ **0.2**.
4. **Sinks:** gauges pushed to Pushgateway (`job="corptech_churn_drift"`, `grouping_key={"batch": …}`)
   using the metric names in `src/common/config.py`, and one audit row per run in
   Postgres `mlops_monitoring.drift_runs` (model name/version parsed from the batch's `model_uri`).
5. **Reference choice:** `make monitor` uses `data/predictions_T0_reference.parquet` when it exists
   (scored T0, needed for prediction drift), otherwise `data/raw_T0_train.parquet`.
6. **Guards:** the run fails if the batch has no `daily_hours`, and warns when scoring dropped a
   monitored input column or when the reference cannot support prediction drift.

### 4.2 Results: `T0` vs `T1_normal` and `T2_drift`

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | No (**STABLE**) | 0.118 (2 / 17) | 0.0090 | 0.000 | 5.28 | 0.0099 |
| `T2_drift` | No (see 4.3) | 0.176 (3 / 17) | 0.0033 | 0.150 (3,117 rows) | 7.40 | 0.0118 |

Grafana alert state after the run: **Upstream eNPS Missing Values Spike** is *firing* for
`T2_drift` and inactive for `T1_normal`; **Dataset Drift Detected** stays inactive for both.

Per-feature PSI against `T0` (values ≥ 0.1 count as drifted):

| Feature | `T1_normal` | `T2_drift` | Interpretation |
| :--- | ---: | ---: | :--- |
| `daily_hours` | 0.0043 | **4.4115** | +40 % covariate shift (mean 5.28 → 7.40 h) |
| `months_since_promotion` | **0.7051** | **0.7051** | calendar growth, expected |
| `tenure_years` | **0.2331** | **0.2331** | calendar growth, expected |
| `enps_score` | 0.0099 | 0.0109 | PSI ignores nulls, so the 15 % NULL spike is invisible to drift |
| `prediction_proba` | 0.0090 | 0.0033 | model output barely moves (see 4.3) |
| all other features (incl. 3 categorical) | ≤ 0.012 | ≤ 0.012 | stable |

### 4.3 Diagnosis

- **`T1_normal` is healthy.** Only `tenure_years` and `months_since_promotion` drift, and they do so in
  every batch: both grow with the calendar date, so a July batch is always "older" than a
  January–June reference. This is benign drift; it should be excluded from alerting or compared
  against a rolling reference rather than triggering retraining.
- **`T2_drift` has two independent incidents:**
  1. **Covariate shift in `daily_hours`** (PSI 4.41, mean +40 %). Workload rose sharply and
     employees now sit in a region the model rarely saw during training.
  2. **Upstream data-quality bug:** 15 % of `enps_score` values are `NULL` (0 % in `T0`/`T1`). PSI
     cannot see it (nulls are dropped before binning), which is why the dedicated
     `MissingValueCount` check and the *Upstream eNPS Missing Values Spike* alert (> 5 %) exist.
- **Why `03_batch_inference.py` does not crash on `T2`:** the registered scikit-learn pipeline
  contains a median `SimpleImputer`, so `NULL` eNPS values are silently replaced by the training
  median. The job succeeds and the output looks valid, but 15 % of employees are scored with a
  fabricated "average" satisfaction. That is exactly the *silent degradation* monitoring must
  catch, since churn labels arrive only 30 days later.
- **Why *Dataset Drift Detected* does not fire on `T2` (intended behaviour of our rule).** The
  batch flag follows the assignment rule: drifted share ≥ 0.3 **or** prediction PSI ≥ 0.2. On
  `T2` only 3 of 17 columns drift (0.176) and the prediction PSI is 0.0033, so neither condition
  holds. The reason is the champion itself: the logistic regression is driven mostly by
  `work_mode`, `department`, `compa_ratio` and `seniority_level` (largest coefficients after
  one-hot encoding and scaling: −1.39 … −0.87), none of which drift. Its workload coefficients are small and
  partly cancel out (`avg_daily_hours_7d` −0.26, `avg_daily_hours_30d` +0.36,
  `daily_hours` −0.02), so a uniform +40 % in hours leaves the score distribution almost
  unchanged (mean probability 0.0117 in T0 → 0.0118 in T2). We keep the rule as specified: the
  monitor correctly reports that *this* model is robust to the workload shift, and a batch-level
  drift alarm without any change in model output would be a false positive for the business.
  The severe input shift is still visible on the dashboard (per-feature PSI 4.41 for
  `daily_hours`), and the real incident in `T2`, the eNPS null spike, is caught by its own alert.
- **Risk:** robustness here is partly luck. A champion that relies more on workload (e.g. a
  tree model) would react to the same batch, and the 15 % imputed eNPS values are hidden behind
  a stable-looking prediction distribution. Stable predictions therefore do not mean the batch
  is safe to use.

### 4.4 Remediation

1. **Fix upstream first, do not retrain on broken data:** block the batch at ingestion when
   `enps_score` missing share > 5 % (data-quality gate before Milestone 3), and trace the survey
   ingestion job that dropped responses.
2. **Investigate the `daily_hours` shift with the business:** if the higher workload is real and
   persistent, retrain on recent labelled data once churn labels for the period mature (30 days);
   if it is a logging/unit error, fix the timesheet pipeline and re-score.
3. **Reduce false alarms from calendar features:** monitor `tenure_years` /
   `months_since_promotion` against a rolling reference or exclude them from the drift share.
4. **Watch single-feature shifts as well as the batch flag:** review the per-feature PSI panel
   (`daily_hours` 4.41) on every run, and consider also monitoring the engineered rolling features
   (`avg_daily_hours_7d/30d`) that the model consumes.
5. **Keep the monitor on every batch:** `make infer && make monitor` after each scoring run; Grafana
   history (`drift_runs`) documents when the incident began.

### Grafana Dashboard Screenshots

Dashboard *CorpTech Churn MLOps — Drift & Data Quality Monitor* after `make infer && make monitor`
(champion v1).

**Healthy batch (`T1_normal`):** status **STABLE**, drifted share 11.8 % (only the calendar
features `months_since_promotion` and `tenure_years`), prediction PSI 0.009, 0 % missing eNPS,
no alert firing for this batch.

![Batch status, drifted share and prediction PSI](images/grafana_status_share_prediction_psi.png)

**Drift & data-quality alert (`T2_drift`):** *Upstream eNPS Missing Values Spike* is **Firing**
(15 % `NULL` `enps_score`, threshold 5 %), `daily_hours` PSI 4.41, while *Dataset Drift Detected*
stays **Normal** because the champion's predictions do not move (prediction PSI 0.003, see 4.3).

![Alert rules: eNPS missing-values alert firing, dataset drift normal](images/grafana_alert_rules_t2_firing.png)

![Prediction PSI and enps_score missing ratio per batch](images/grafana_prediction_psi_enps_missing.png)

![Per-feature PSI for T2: daily_hours 4.41](images/grafana_feature_psi_t2_daily_hours.png)

![Per-feature PSI for T2: calendar features](images/grafana_feature_psi_t2_calendar.png)

**Trend & audit history:** mean predicted churn probability stays near 0.01 for both batches while
the drift share of `T2` remains above `T1`; Postgres `drift_runs` records one row per batch with
model version 1.

![Mean predicted churn probability and drift share over time](images/grafana_mean_prob_drift_share.png)

![Postgres drift run history](images/grafana_postgres_drift_run_history.png)
