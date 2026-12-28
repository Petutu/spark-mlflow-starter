# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

### Checking the training run (Milestone 2)

`make train` fits a logistic regression and a LightGBM pipeline on `T0` rows before
`--cutoff-date` (default `2026-05-15`) and validates both on the rows from that date on. The
Feast historical join is requested in chunks of 20,000 rows to bound memory; it takes about five
minutes for the full `T0`.

In [MLflow](http://localhost:5000), experiment `corptech-employee-churn`, each run carries the
hyperparameters, the feature list, `roc_auc`, `f1`, `business_profit_eur`,
`feature_importance.png` and the model with its signature. The `threshold` parameter is the
probability cut-off chosen on the last 30 training days; it is stored inside the pipeline, so
`predict()` already applies it.

The more profitable run is compared with the current `@champion`, rescored on the same
validation rows. It is registered and takes the alias only if it earns strictly more, so running
the command twice on the same data leaves the registry unchanged.

```bash
# Another cutoff:
docker compose exec -T spark-jupyter python src/02_train_model.py --cutoff-date 2026-05-01
```

[`notebooks/sandbox.ipynb`](../notebooks/sandbox.ipynb) runs the same comparison interactively,
logs to `corptech-employee-churn-sandbox` and registers nothing.

### Scoring batches (Milestone 3)

`make infer` scores `T0` (as the monitoring reference), `T1` and `T2` with
`models:/corptech_employee_churn@champion` and writes `data/predictions_*.parquet`. Each file
keeps the input columns and adds `prediction`, `prediction_proba`, `batch_name`, `model_uri` and
the resolved `model_version`. Rolling features are computed on the batch itself, so the first
days of a batch have shorter windows than in training.

### Running drift monitoring (Milestone 4)

`make monitor` compares the reference against both scored batches, writes
`reports/drift_T1_normal.html` and `reports/drift_T2_drift.html`, pushes gauges to
Pushgateway and appends one row per batch to Postgres `drift_runs`.

- **Reference:** `data/predictions_T0_reference.parquet` (scored T0) is used when present,
  otherwise `data/raw_T0_train.parquet`. Without a scored reference the prediction drift PSI
  is `0` and the script prints a warning. Override with
  `make monitor MONITOR_REFERENCE=path/to/reference.parquet`.
- **Before predictions exist** you can monitor the raw batches directly:
  ```bash
  docker compose exec -T spark-jupyter python src/04_drift_monitoring.py \
    --reference data/raw_T0_train.parquet --current data/raw_T2_prod_drift.parquet \
    --batch-name T2_drift --html-report reports/drift_T2_drift.html
  ```
- **Verify the sinks:**
  ```bash
  curl -fsS http://localhost:9091/metrics | grep '^mlops_'
  docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c \
    "SELECT batch_name, model_version, dataset_drift_detected, round(max_feature_psi::numeric, 3) AS max_psi, round(enps_missing_ratio::numeric, 3) AS enps_null, evaluated_at FROM drift_runs ORDER BY id;"
  ```
- **Grafana:** dashboard *CorpTech Churn MLOps — Drift & Data Quality Monitor*
  (folder *MLOps Monitoring*). Alerts evaluate every 10 s; on `T2_drift` expect
  *Upstream eNPS Missing Values Spike* (> 5 % nulls) and, with prediction drift,
  *Dataset Drift Detected*.
- **Reset monitoring state** (for clean screenshots): Pushgateway keeps the last push per batch
  until deleted, and `drift_runs` keeps every run. The alert rules take the maximum over all
  batches, so to show `T1_normal` on its own, reset first and run the monitor for that batch only.
  ```bash
  curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T1_normal
  curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift
  docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c "TRUNCATE drift_runs;"
  ```

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Known issues

- **macOS: port 5000 is taken by AirPlay Receiver.** Set `MLFLOW_PORT=5001` in `.env` and use
  `http://localhost:5001`. Containers keep using `http://mlflow:5000` internally.
- **MLflow UI returns 403 "Invalid Host header".** MLflow only accepts the hosts listed in
  `MLFLOW_SERVER_ALLOWED_HOSTS` (`docker-compose.yml`); the host port from `MLFLOW_PORT` must be
  included, then run `docker compose up -d mlflow`.
- **Container exits with code 137 (out of memory).** The Feast point-in-time join is the heaviest
  step. Lower `JOIN_CHUNK_ROWS` in `src/common/training.py` or raise Docker Desktop memory
  (Settings → Resources → Memory).
- **`UntrustedTypesFoundException` when logging a model.** MLflow stores scikit-learn models with
  skops, which only accepts allow-listed types. Add the reported type to `SKOPS_TRUSTED_TYPES` in
  `src/common/training.py`.
- **`No such file or directory: /opt/workspace/pyproject.toml` after `git pull`:** `pyproject.toml`,
  `uv.lock` and `Makefile` are bind-mounted as single files, and git replaces them with new files,
  leaving the container on the stale copy. Recreate it: `docker compose up -d --force-recreate spark-jupyter`.
- **R2 download returns `AccessDenied`:** the student key authenticates but lacks bucket
  permissions; ask the instructor for new credentials, or copy a verified `data/landing/`
  from a teammate and run `./scripts/download_data.sh --verify-only` then `make seed-data`.
