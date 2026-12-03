"""Unit tests for Stage 1 preprocessing and Stage 6 drift detection."""

from __future__ import annotations

import pandas as pd
import pytest

from src.drift_check import run_drift_check
from src.preprocess import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_and_engineer,
    compute_reference_stats,
    encode_single_record,
    run_preprocessing,
)


def make_synthetic_raw_df(rows: int = 100) -> pd.DataFrame:
    data = []
    regions = ["southwest", "southeast", "northeast", "northwest"]
    for i in range(rows):
        age = 20 + (i % 45)
        sex = '“female”' if i % 2 == 0 else "male"
        bmi = 22.0 + (i % 18)
        children = i % 4
        smoker = "yes" if i % 5 == 0 else "no"
        region = regions[i % 4]
        charges = 2500.0 + age * 210.0 + (18000.0 if smoker == "yes" else 0.0) + bmi * 90.0
        data.append(
            {
                "index": i,
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "smoker": smoker,
                "region": region,
                "charges": charges,
            }
        )
    return pd.DataFrame(data)


def test_clean_and_engineer_strips_quotes_and_builds_features() -> None:
    raw = make_synthetic_raw_df(40)
    cleaned = clean_and_engineer(raw)

    assert list(cleaned.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert len(cleaned) == 40
    assert set(cleaned["sex"].unique()).issubset({0, 1})
    assert set(cleaned["is_obese"].unique()).issubset({0, 1})
    # Verify smoker_obese interaction equals smoker * is_obese
    assert ((cleaned["smoker"] * cleaned["is_obese"]) == cleaned["smoker_obese"]).all()


def test_clean_and_engineer_raises_on_missing_columns() -> None:
    bad_df = pd.DataFrame({"age": [25], "bmi": [24.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_and_engineer(bad_df)


def test_encode_single_record_validates_inputs() -> None:
    record = encode_single_record(
        age=40, sex="Female", bmi=32.5, children=2, smoker="yes", region="northwest"
    )
    assert record["is_obese"] == 1
    assert record["smoker_obese"] == 1
    assert record["region"] == 3

    with pytest.raises(ValueError, match="Invalid sex"):
        encode_single_record(40, "other", 25.0, 0, "no", "southwest")


def test_drift_check_detects_simulated_shift(tmp_path) -> None:
    raw_csv = tmp_path / "synthetic.csv"
    make_synthetic_raw_df(120).to_csv(raw_csv, index=False)

    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    run_preprocessing(input_path=raw_csv, output_dir=processed_dir)

    stable = run_drift_check(
        reference_stats_path=processed_dir / "reference_stats.json",
        simulate_drift=False,
        reports_dir=reports_dir,
    )
    assert stable["drift_detected"] is False

    drifted = run_drift_check(
        reference_stats_path=processed_dir / "reference_stats.json",
        simulate_drift=True,
        reports_dir=reports_dir,
    )
    assert drifted["drift_detected"] is True
    assert (reports_dir / "drift_report.html").is_file()
