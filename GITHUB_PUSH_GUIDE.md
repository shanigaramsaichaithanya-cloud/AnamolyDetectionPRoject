# GitHub Push Guide

## Step 1 — Create the GitHub repository

Go to https://github.com/new and create a repo named `financial-anomaly-detection` (private recommended for a production ML project).

## Step 2 — Initialize git locally

```bash
cd financial-anomaly-detection
git init
git add .
git commit -m "feat: initial commit — financial anomaly detection pipeline

- PySpark ingestion layer (50M+ daily records)
- XGBoost feature engineering (velocity, geo, behavioral)
- 6 model variants with MLflow experiment tracking
- Airflow DAGs for daily scoring + weekly retraining
- MLflow Model Registry with automated promotion gates
- SageMaker deployment with blue/green endpoint updates
- GitHub Actions CI/CD pipeline
- Unit tests with 75%+ coverage gate"
```

## Step 3 — Add the remote and push

```bash
git remote add origin https://github.com/<YOUR_USERNAME>/financial-anomaly-detection.git
git branch -M main
git push -u origin main
```

## Step 4 — Add GitHub Secrets (required for CI/CD)

Go to your repo → Settings → Secrets and variables → Actions, and add:

| Secret | Value |
|---|---|
| `AWS_ROLE_ARN` | Your OIDC role ARN e.g. `arn:aws:iam::123456789:role/GitHubActionsRole` |
| `MLFLOW_TRACKING_URI` | e.g. `http://your-mlflow-server:5000` |
| `SAGEMAKER_ENDPOINT` | e.g. `financial-anomaly-detector` |

## Step 5 — Update config.yaml

Before running anything, update these placeholders in `config.yaml`:
- `your-bucket-name` → your actual S3 bucket
- `YOUR_ACCOUNT` → your AWS account ID
- `your-mlflow-server` → your MLflow server hostname
- `your-team@company.com` → your team's alert email

## Step 6 — Verify CI passes

After pushing, go to the **Actions** tab on GitHub. The CI pipeline will:
1. Lint with Ruff
2. Run unit tests with coverage
3. Build Docker images (on `main` only)
4. Trigger SageMaker deploy (on `main` only)
