"""Temporary MLflow model for Milestone 3 integration testing."""

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import Settings
from src.common.features import compute_rolling_features
from src.common.spark_session import get_spark_session


def main():
    settings = Settings.from_env()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("batch-inference-testing")

    model_name = "corptech_employee_churn_test"

    spark = get_spark_session("test-model")

    try:
        raw = spark.read.parquet("data/raw_T0_train.parquet")

        df = compute_rolling_features(raw).toPandas()

    finally:
        spark.stop()

    features = [
        "daily_hours",
        "enps_score",
        "compa_ratio",
        "work_life_balance",
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
    ]

    df = df.sort_values("event_timestamp")

    train = df[df["event_timestamp"].dt.strftime("%Y-%m-%d") < "2026-05-15"]

    X = train[features]
    y = train["churned_within_30d"]

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X, y)

    example = X.head(5)

    signature = infer_signature(
        example,
        model.predict(example),
    )

    with mlflow.start_run(run_name="temporary-test-model"):
        mlflow.set_tag("purpose", "integration_testing")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=example,
            skops_trusted_types=["numpy.dtype"],
        )

        registered = mlflow.register_model(
            model_info.model_uri,
            model_name,
        )

    client = MlflowClient()

    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=registered.version,
    )

    print("Test model successfully registered.")
    print(f"models:/{model_name}@champion")


if __name__ == "__main__":
    main()
