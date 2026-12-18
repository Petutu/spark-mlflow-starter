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

<!-- TODO: Document your findings when comparing T0 vs T1_normal and T0 vs T2_drift:
1. Observed PSI values, drifted feature share, and missing-value ratios for T1 vs T2.
2. Why `03_batch_inference.py` still succeeds without throwing an exception on T2, yet produces shifted predictions.
3. Recommended remediation steps (upstream DQ gate, retraining vs fixing upstream pipeline).
-->

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| `T2_drift` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

### Grafana Dashboard Screenshots

<!-- TODO: Save compressed PNG screenshots under `docs/images/` and link them below. -->
- **Healthy Batch (`T1_normal`):** `<!-- TODO: add screenshot link -->`
- **Drift & DQ Alert (`T2_drift`):** `<!-- TODO: add screenshot link -->`
