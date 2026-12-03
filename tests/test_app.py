"""Smoke tests for model training and Flask serving endpoints."""

from __future__ import annotations

from app.app import create_app
from src.preprocess import run_preprocessing
from src.train import train_and_evaluate
from tests.test_preprocess import make_synthetic_raw_df


def test_end_to_end_train_and_flask_endpoints(tmp_path) -> None:
    raw_csv = tmp_path / "synthetic.csv"
    make_synthetic_raw_df(150).to_csv(raw_csv, index=False)

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"

    run_preprocessing(input_path=raw_csv, output_dir=processed_dir)
    metadata = train_and_evaluate(
        processed_dir=processed_dir,
        models_dir=models_dir,
        n_estimators=25,
        min_r2=0.80,
        enable_mlflow=False,
    )
    assert metadata["metrics"]["r2"] >= 0.80

    flask_app = create_app(
        model_path=models_dir / "model.joblib",
        metadata_path=models_dir / "model_metadata.json",
    )
    client = flask_app.test_client()

    # 1. Health probe
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "ok"

    # 2. HTML form renders
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"Medical Insurance Charges Predictor" in home_resp.data

    # 3. Valid JSON prediction
    pred_resp = client.post(
        "/predict",
        json={
            "age": 35,
            "sex": "female",
            "bmi": 28.5,
            "children": 1,
            "smoker": "no",
            "region": "southwest",
        },
    )
    assert pred_resp.status_code == 200
    assert pred_resp.get_json()["predicted_charges_usd"] > 0

    # 4. Invalid JSON input rejected with 400
    bad_resp = client.post(
        "/predict",
        json={
            "age": -5,
            "sex": "female",
            "bmi": 28.5,
            "children": 1,
            "smoker": "no",
            "region": "southwest",
        },
    )
    assert bad_resp.status_code == 400
