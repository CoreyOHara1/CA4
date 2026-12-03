# Medical Insurance Charges — End-to-End MLOps Pipeline (CA4)

**Student:** Corey Whyte (`L00204932`)  
**Module:** Big Data Architecture (ATU Donegal)

This repository operationalises the Medical Insurance Charges prediction use case (originally built as a manual Linear Regression Flask app in CA1) into an automated **6-stage MLOps pipeline** powered by **GitHub Actions, MLflow, Docker Hub, Kind Kubernetes, and Argo CD (GitOps)**.

---

## Architecture Overview

```text
feature/*  ──►  develop  ──►  PR to main (ci.yml: pytest smoke tests)
                                  │
                                  ▼ merge to main
                     ml-pipeline.yml (GitHub Actions)
                     1. preprocess  ──► GitHub Artifact (processed-data-<run_id>)
                     2. train       ──► GradientBoostingRegressor + MLflow + R2 >= 0.80 gate
                                    ──► GitHub Artifact (model-bundle-<run_id>, mlflow-runs)
                     3. build-push  ──► Bakes model into Docker image (coreyohara1/insurance-mlops:<sha>)
                                    ──► Updates k8s/deployment.yaml tag in Git [skip ci]
                                  │
                                  ▼ pull-based GitOps
                     Argo CD (Kind 3-Node Kubernetes Cluster)
                     ├── testing namespace    (Auto-Sync: prune + selfHeal ON, dynamic NodePort)
                     └── production namespace (Manual Approval Gate, dynamic NodePort)

retrain.yml (schedule / manual / webhook) ──► PSI drift check (HTML report) ──► calls ml-pipeline.yml
rollback.yml (manual target_sha)          ──► restores previous Docker tag & updates k8s/deployment.yaml
```

### Model Strategy: Baked Into Immutable Images
The trained `GradientBoostingRegressor` (`models/model.joblib`) and its lineage metadata (`models/model_metadata.json`) are **baked directly into the Docker image** at CI build time and tagged with the 12-character `git_sha`. Every running Kubernetes Pod is byte-for-byte reproducible and exposes its exact `git_sha`, `mlflow_run_id`, and test metrics (`MAE`, `RMSE`, `R²`) at `GET /health`.

---

## Branching Strategy (Simplified GitFlow)

- `feature/*` — Individual development work (e.g. `feature/pipeline-setup`). Every push triggers `ci.yml`.
- `develop` — Integration branch where completed features are merged and tested together.
- `main` — Production branch protected by Pull Request + `ci.yml` check. Merging into `main` triggers `ml-pipeline.yml` to retrain, publish to Docker Hub, and update `k8s/deployment.yaml` for Argo CD.

---

## Repository Structure

- `src/preprocess.py` — Stage 1: Acquires the 1,338-row dataset, validates schema, cleans strings, engineers `is_obese` and `smoker_obese` features, splits 80/20, and exports `reference_stats.json`.
- `src/train.py` — Stage 2: Trains `GradientBoostingRegressor`, benchmarks against naive mean and CA1 `LinearRegression`, logs params/metrics/`git_sha` to MLflow, enforces an `R² >= 0.80` quality gate, and saves `models/model.joblib`.
- `src/drift_check.py` — Stage 6: Computes Population Stability Index (PSI) against `reference_stats.json` and generates `reports/drift_report.html` and `reports/drift_summary.json`.
- `app/app.py` — Stage 3: Flask web form (`/`, `/predict-form`), JSON API (`POST /predict`), and Kubernetes probe endpoint (`GET /health`), served via `gunicorn`.
- `tests/` — Stage 4: Fast `pytest` unit and Flask API smoke tests run by `ci.yml` on synthetic data.
- `.github/workflows/` — `ci.yml`, `ml-pipeline.yml`, `retrain.yml`, and `rollback.yml`.
- `k8s/` — Kubernetes `Deployment` (with readiness/liveness probes on `/health`) and dynamic `NodePort` `Service`.
- `argocd/multi-app.yaml` — Two Argo CD Applications (`testing` auto-sync, `production` manual sync gate).
- `cluster/kind-config.yaml` & `scripts/setup_kind_argocd.sh` — 3-node Kind cluster config and automated VM setup script.

---

## Setup Checklist (GitHub + Rocky Linux VM)

1. **Publish Repository (Public until 21st December 2026):**
   Push to `https://github.com/CoreyOHara1/CA4` via GitHub Desktop (and create the `develop` branch).
2. **Add GitHub Repository Secrets (`Settings → Secrets and variables → Actions`):**
   - `DOCKER_HUB_USERNAME` = `coreyohara1`
   - `DOCKER_HUB_ACCESS_TOKEN` = your Docker Hub Personal Access Token
3. **Configure Branch Ruleset on `main` (Week 6 Tutorial):**
   Require Pull Request + `ci-test-gate` status check before merging to `main` (and add Repository Admin to bypass list so GitHub Actions GitOps tag updates can push `[skip ci]`).
4. **Replicate & Deploy on Rocky Linux VM (`l00204932-node1`):**
   ```bash
   git clone https://github.com/CoreyOHara1/CA4.git /opt/ca4-mlops
   cd /opt/ca4-mlops
   bash scripts/setup_kind_argocd.sh
   ```
