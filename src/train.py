"""Stage 2: Model training, baseline comparison, MLflow logging, and quality gate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.preprocess import FEATURE_COLUMNS, PROCESSED_DIR, TARGET_COLUMN

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def train_and_evaluate(
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    n_estimators: int = 150,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    min_r2: float = 0.80,
    enable_mlflow: bool = True,
) -> dict:
    """Train GradientBoostingRegressor, compare against baselines, and log to MLflow."""
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    # Baselines: naive mean prediction and CA1 LinearRegression benchmark
    naive_pred = np.full(len(y_test), float(y_train.mean()))
    baseline_mae = float(mean_absolute_error(y_test, naive_pred))

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    linear_r2 = float(r2_score(y_test, linear_model.predict(X_test)))

    hyperparameters = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "random_state": 42,
    }
    model = GradientBoostingRegressor(**hyperparameters)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "rmse": round(float(root_mean_squared_error(y_test, preds)), 2),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "baseline_mae": round(baseline_mae, 2),
        "ca1_linear_r2": round(linear_r2, 4),
    }

    git_sha = os.getenv("GITHUB_SHA", "local-dev")[:12]
    github_run_id = os.getenv("GITHUB_RUN_ID", "local")
    mlflow_run_id = "local-no-mlflow"

    if enable_mlflow:
        try:
            import mlflow
            import mlflow.sklearn

            tracking_uri = os.getenv(
                "MLFLOW_TRACKING_URI", f"file://{(BASE_DIR / 'mlruns').resolve()}"
            )
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment("insurance-charges-mlops")

            with mlflow.start_run(run_name=f"gbr-{git_sha}") as run:
                mlflow.set_tags(
                    {
                        "git_sha": git_sha,
                        "github_run_id": github_run_id,
                        "model_type": "GradientBoostingRegressor",
                    }
                )
                mlflow.log_params(hyperparameters)
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(model, artifact_path="model")
                mlflow_run_id = run.info.run_id
        except ImportError:
            print("MLflow not installed; skipping MLflow logging.")

    if metrics["r2"] < min_r2:
        raise ValueError(
            f"Quality gate failed: test R2 ({metrics['r2']}) < minimum ({min_r2})."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "model.joblib"
    metadata_path = models_dir / "model_metadata.json"

    joblib.dump(model, model_path)

    metadata = {
        "model_type": "GradientBoostingRegressor",
        "features": FEATURE_COLUMNS,
        "git_sha": git_sha,
        "github_run_id": github_run_id,
        "mlflow_run_id": mlflow_run_id,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "hyperparameters": hyperparameters,
        "metrics": metrics,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Training complete — quality gate PASSED.")
    print(f"Metrics: {json.dumps(metrics)}")
    print(f"MLflow Run ID: {mlflow_run_id} | Git SHA: {git_sha}")
    print(f"Saved model -> {model_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train insurance prediction model.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--n-estimators", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--min-r2", type=float, default=0.80)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    train_and_evaluate(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_r2=args.min_r2,
        enable_mlflow=not args.no_mlflow,
    )


if __name__ == "__main__":
    main()
