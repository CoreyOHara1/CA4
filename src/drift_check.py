"""Stage 6: Data drift monitoring using Population Stability Index (PSI)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import PROCESSED_DIR, clean_and_engineer

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
PSI_THRESHOLD = 0.20


def calculate_psi(expected_props: list[float], actual_counts: np.ndarray) -> float:
    """Compute Population Stability Index between training and current bins."""
    eps = 1e-6
    expected = np.clip(np.asarray(expected_props, dtype=float), eps, None)
    total = max(int(actual_counts.sum()), 1)
    actual = np.clip(actual_counts / total, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def simulate_production_batch(train_df: pd.DataFrame, drifted: bool) -> pd.DataFrame:
    """Generate a realistic incoming batch (stable or shifted) for monitoring demos."""
    rng = np.random.default_rng(42)
    sample = train_df.sample(n=min(300, len(train_df)), random_state=42).copy()
    if drifted:
        sample["age"] = np.clip(sample["age"] + rng.normal(12.0, 3.0, len(sample)), 18, 90)
        sample["bmi"] = np.clip(sample["bmi"] + rng.normal(5.5, 1.5, len(sample)), 15, 60)
        sample["smoker"] = rng.binomial(1, 0.45, len(sample))
    return sample


def run_drift_check(
    reference_stats_path: Path = PROCESSED_DIR / "reference_stats.json",
    current_data_path: Path | None = None,
    simulate_drift: bool = False,
    psi_threshold: float = PSI_THRESHOLD,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Compare incoming feature distributions against training baseline and write HTML report."""
    ref_stats = json.loads(reference_stats_path.read_text(encoding="utf-8"))

    if current_data_path is not None and current_data_path.is_file():
        current_raw = pd.read_csv(current_data_path)
        if "is_obese" not in current_raw.columns:
            current_df = clean_and_engineer(current_raw)
        else:
            current_df = current_raw
    else:
        train_df = pd.read_csv(reference_stats_path.parent / "train.csv")
        current_df = simulate_production_batch(train_df, drifted=simulate_drift)

    feature_results = {}
    drifted_features = []

    for col, baseline in ref_stats["features"].items():
        values = current_df[col].to_numpy(dtype=float)
        edges = np.asarray(baseline["bin_edges"], dtype=float)
        edges[0] = min(edges[0], float(values.min()) - 1e-6)
        edges[-1] = max(edges[-1], float(values.max()) + 1e-6)
        counts, _ = np.histogram(values, bins=edges)

        psi = round(calculate_psi(baseline["expected_proportions"], counts), 4)
        current_mean = round(float(np.mean(values)), 3)
        ref_mean = round(float(baseline["mean"]), 3)
        z_shift = round(abs(current_mean - ref_mean) / float(baseline["std"]), 3)
        is_drifted = psi >= psi_threshold

        if is_drifted:
            drifted_features.append(col)

        feature_results[col] = {
            "reference_mean": ref_mean,
            "current_mean": current_mean,
            "mean_z_shift": z_shift,
            "psi": psi,
            "drifted": is_drifted,
        }

    summary = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_rows": int(len(current_df)),
        "psi_threshold": psi_threshold,
        "drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "features": feature_results,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "drift_summary.json"
    html_path = reports_dir / "drift_report.html"

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_path.write_text(render_html_report(summary), encoding="utf-8")

    print(f"Drift detected: {summary['drift_detected']} | Features: {drifted_features}")
    print(f"Saved JSON summary -> {json_path}")
    print(f"Saved HTML report  -> {html_path}")
    return summary


def render_html_report(summary: dict) -> str:
    status = "DRIFT DETECTED — RETRAIN RECOMMENDED" if summary["drift_detected"] else "STABLE — NO RETRAIN REQUIRED"
    badge_color = "#b91c1c" if summary["drift_detected"] else "#0f766e"
    rows = []
    for name, info in summary["features"].items():
        state = "DRIFTED" if info["drifted"] else "OK"
        row_color = "#fee2e2" if info["drifted"] else "#f8fafc"
        rows.append(
            f"<tr style='background:{row_color}'>"
            f"<td><strong>{name}</strong></td>"
            f"<td>{info['reference_mean']}</td>"
            f"<td>{info['current_mean']}</td>"
            f"<td>{info['mean_z_shift']}</td>"
            f"<td><strong>{info['psi']}</strong></td>"
            f"<td>{state}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Insurance MLOps Drift Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; color: #1e293b; }}
    h1 {{ color: #143a56; margin-bottom: 6px; }}
    .badge {{ display:inline-block; padding:8px 14px; color:#fff; background:{badge_color}; border-radius:4px; font-weight:bold; margin:12px 0 24px 0; }}
    table {{ border-collapse: collapse; width: 100%; max-width: 820px; }}
    th {{ background: #143a56; color: #fff; text-align: left; padding: 10px 12px; }}
    td {{ padding: 10px 12px; border-bottom: 1px solid #cbd5e1; }}
  </style>
</head>
<body>
  <h1>Medical Insurance MLOps — Data Drift Monitoring Report</h1>
  <p>Checked at: {summary['checked_at_utc']} | Batch rows: {summary['batch_rows']} | PSI Threshold: {summary['psi_threshold']}</p>
  <div class="badge">{status}</div>
  <table>
    <thead>
      <tr><th>Feature</th><th>Training Mean</th><th>Current Mean</th><th>Mean Z-Shift</th><th>PSI</th><th>Status</th></tr>
    </thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Check incoming data for feature drift.")
    parser.add_argument(
        "--reference-stats", type=Path, default=PROCESSED_DIR / "reference_stats.json"
    )
    parser.add_argument("--current-data", type=Path, default=None)
    parser.add_argument("--simulate-drift", action="store_true")
    parser.add_argument("--psi-threshold", type=float, default=PSI_THRESHOLD)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()

    run_drift_check(
        reference_stats_path=args.reference_stats,
        current_data_path=args.current_data,
        simulate_drift=args.simulate_drift,
        psi_threshold=args.psi_threshold,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
