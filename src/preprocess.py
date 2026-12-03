"""Stage 1: Data acquisition, validation, cleaning, and feature engineering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/pplonski/datasets-for-start/"
    "refs/heads/master/insurance/insurance.csv"
)
RAW_PATH = BASE_DIR / "data" / "raw" / "insurance.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
FEATURE_COLUMNS = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "is_obese",
    "smoker_obese",
]
TARGET_COLUMN = "charges"

SEX_MAP = {"female": 0, "male": 1}
SMOKER_MAP = {"no": 0, "yes": 1}
REGION_MAP = {"southwest": 0, "southeast": 1, "northeast": 2, "northwest": 3}


def acquire_dataset(url: str, destination: Path) -> Path:
    """Download the full 1,338-row insurance dataset at pipeline runtime."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, destination)
    return destination


def encode_single_record(
    age: float,
    sex: str,
    bmi: float,
    children: int,
    smoker: str,
    region: str,
) -> dict[str, float | int]:
    """Validate and engineer features for a single inference request."""
    sex_clean = str(sex).strip().lower()
    smoker_clean = str(smoker).strip().lower()
    region_clean = str(region).strip().lower()

    if sex_clean not in SEX_MAP:
        raise ValueError(f"Invalid sex '{sex}'. Expected 'female' or 'male'.")
    if smoker_clean not in SMOKER_MAP:
        raise ValueError(f"Invalid smoker '{smoker}'. Expected 'yes' or 'no'.")
    if region_clean not in REGION_MAP:
        raise ValueError(
            f"Invalid region '{region}'. Expected one of {list(REGION_MAP)}."
        )
    if age <= 0 or age > 120:
        raise ValueError("Age must be between 1 and 120.")
    if bmi <= 10 or bmi > 80:
        raise ValueError("BMI must be between 10 and 80.")
    if children < 0 or children > 20:
        raise ValueError("Children must be between 0 and 20.")

    smoker_code = SMOKER_MAP[smoker_clean]
    is_obese = 1 if float(bmi) >= 30.0 else 0
    return {
        "age": float(age),
        "sex": SEX_MAP[sex_clean],
        "bmi": float(bmi),
        "children": int(children),
        "smoker": smoker_code,
        "region": REGION_MAP[region_clean],
        "is_obese": is_obese,
        "smoker_obese": smoker_code * is_obese,
    }


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, clean raw categories, filter invalid rows, and add features."""
    df = df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]

    if df.columns[0] in ("index", "unnamed: 0"):
        df = df.drop(columns=[df.columns[0]])

    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[RAW_COLUMNS].dropna().drop_duplicates()

    for col in ("sex", "smoker", "region"):
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(r'[“”"‘’\']', "", regex=True)
            .str.strip()
            .str.lower()
        )

    df["sex"] = df["sex"].map(SEX_MAP)
    df["smoker"] = df["smoker"].map(SMOKER_MAP)
    df["region"] = df["region"].map(REGION_MAP)

    for col in ("age", "bmi", "children", "charges"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    df = df[
        (df["age"] > 0)
        & (df["bmi"] > 10)
        & (df["children"] >= 0)
        & (df["charges"] > 0)
    ]

    df["sex"] = df["sex"].astype(int)
    df["smoker"] = df["smoker"].astype(int)
    df["region"] = df["region"].astype(int)
    df["children"] = df["children"].astype(int)
    df["is_obese"] = (df["bmi"] >= 30.0).astype(int)
    df["smoker_obese"] = df["smoker"] * df["is_obese"]

    return df[FEATURE_COLUMNS + [TARGET_COLUMN]].reset_index(drop=True)


def compute_reference_stats(train_df: pd.DataFrame) -> dict:
    """Capture baseline distributions on the training split for drift monitoring."""
    monitored = ["age", "bmi", "children", "smoker"]
    stats: dict[str, dict] = {"row_count": int(len(train_df)), "features": {}}
    for col in monitored:
        values = train_df[col].to_numpy(dtype=float)
        edges = np.quantile(values, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([float(values.min()), float(values.max()) + 1.0])
        counts, bin_edges = np.histogram(values, bins=edges)
        proportions = (counts / max(len(values), 1)).tolist()
        stats["features"][col] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)) or 1e-6,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "bin_edges": [float(x) for x in bin_edges],
            "expected_proportions": [float(p) for p in proportions],
        }
    return stats


def run_preprocessing(
    input_path: Path | None = None,
    output_dir: Path = PROCESSED_DIR,
    data_url: str = DEFAULT_DATA_URL,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute end-to-end acquisition, cleaning, splitting, and stats export."""
    if input_path is not None:
        source_path = input_path
    else:
        source_path = acquire_dataset(data_url, RAW_PATH)

    raw_df = pd.read_csv(source_path)
    clean_df = clean_and_engineer(raw_df)

    train_df, test_df = train_test_split(
        clean_df, test_size=test_size, random_state=random_state
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    stats_path = output_dir / "reference_stats.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    ref_stats = compute_reference_stats(train_df)
    stats_path.write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")

    print(f"Raw rows loaded: {len(raw_df)} | Clean rows kept: {len(clean_df)}")
    print(f"Train split: {len(train_df)} rows -> {train_path}")
    print(f"Test split:  {len(test_df)} rows -> {test_path}")
    print(f"Reference drift baseline saved -> {stats_path}")
    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and preprocess insurance data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional local CSV path. If omitted, downloads full dataset from GitHub.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Directory for processed train/test splits and reference stats.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_DATA_URL,
        help="Remote URL for raw insurance CSV acquisition.",
    )
    args = parser.parse_args()
    run_preprocessing(
        input_path=args.input, output_dir=args.output_dir, data_url=args.url
    )


if __name__ == "__main__":
    main()
