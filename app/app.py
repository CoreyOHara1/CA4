"""Stage 3: Flask web UI and JSON prediction API with Kubernetes /health probe."""

from __future__ import annotations

import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
import joblib
import pandas as pd

from src.preprocess import FEATURE_COLUMNS, encode_single_record

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "model.joblib"))
)
DEFAULT_METADATA_PATH = Path(
    os.getenv("METADATA_PATH", str(BASE_DIR / "models" / "model_metadata.json"))
)


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> Flask:
    flask_app = Flask(__name__, template_folder="templates")

    state: dict = {"model": None, "metadata": {}}

    def load_artifacts() -> None:
        if state["model"] is None and model_path.is_file():
            state["model"] = joblib.load(model_path)
        if not state["metadata"] and metadata_path.is_file():
            state["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))

    load_artifacts()

    def predict_charge(payload: dict) -> float:
        load_artifacts()
        if state["model"] is None:
            raise RuntimeError(
                f"Trained model not found at {model_path}. Run src/train.py first."
            )
        encoded = encode_single_record(
            age=float(payload["age"]),
            sex=str(payload["sex"]),
            bmi=float(payload["bmi"]),
            children=int(payload["children"]),
            smoker=str(payload["smoker"]),
            region=str(payload["region"]),
        )
        frame = pd.DataFrame([encoded], columns=FEATURE_COLUMNS)
        return float(state["model"].predict(frame)[0])

    @flask_app.route("/", methods=["GET"])
    def home():
        load_artifacts()
        return render_template("index.html", metadata=state["metadata"])

    @flask_app.route("/health", methods=["GET"])
    def health():
        load_artifacts()
        if state["model"] is None:
            return jsonify({"status": "unhealthy", "reason": "model_not_loaded"}), 503
        meta = state["metadata"]
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_type": meta.get("model_type", "GradientBoostingRegressor"),
                    "git_sha": meta.get("git_sha", "unknown"),
                    "github_run_id": meta.get("github_run_id", "unknown"),
                    "mlflow_run_id": meta.get("mlflow_run_id", "unknown"),
                    "trained_at_utc": meta.get("trained_at_utc", "unknown"),
                    "metrics": meta.get("metrics", {}),
                }
            ),
            200,
        )

    @flask_app.route("/predict", methods=["POST"])
    def predict_json():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400
        try:
            amount = predict_charge(data)
            return (
                jsonify(
                    {
                        "predicted_charges_usd": round(amount, 2),
                        "formatted": f"${amount:,.2f}",
                        "git_sha": state["metadata"].get("git_sha", "unknown"),
                        "mlflow_run_id": state["metadata"].get(
                            "mlflow_run_id", "unknown"
                        ),
                    }
                ),
                200,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503

    @flask_app.route("/predict-form", methods=["POST"])
    def predict_form():
        try:
            amount = predict_charge(request.form)
            return render_template(
                "result.html",
                prediction=f"${amount:,.2f}",
                error=None,
                metadata=state["metadata"],
            )
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            return (
                render_template(
                    "result.html",
                    prediction=None,
                    error=str(exc),
                    metadata=state["metadata"],
                ),
                400,
            )

    return flask_app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
