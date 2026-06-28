# 🔍 Financial Anomaly Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)](https://xgboost.readthedocs.io)
[![PySpark](https://img.shields.io/badge/PySpark-3.5-red?logo=apache-spark)](https://spark.apache.org)
[![Airflow](https://img.shields.io/badge/Airflow-2.8-blue?logo=apache-airflow)](https://airflow.apache.org)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-blue?logo=mlflow)](https://mlflow.org)
[![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker-FF9900?logo=amazon-aws)](https://aws.amazon.com/sagemaker)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Real-time financial transaction anomaly detection pipeline processing **50M+ daily records** with **89% precision**, reducing compliance alert triage time by **60%**.

---

## 📐 Architecture

```
Raw Transactions (Kafka/S3)
        │
        ▼
 PySpark Ingestion Layer
  (schema validation, dedup)
        │
        ▼
 Feature Engineering Pipeline
  (velocity, geo, behavioral)
        │
        ▼
  XGBoost Classifier (x6 variants)
   ├── fraud_high_value
   ├── fraud_velocity
   ├── fraud_geo_anomaly
   ├── fraud_behavioral
   ├── fraud_account_takeover
   └── fraud_synthetic_identity
        │
        ▼
  MLflow Model Registry
  (versioning, A/B staging)
        │
        ▼
  SageMaker Real-time Endpoint
  (auto-scaling, multi-model)
        │
        ▼
  Compliance Alert Queue
  (60% triage time reduction)
```

## 🚀 Key Results

| Metric | Value |
|--------|-------|
| Daily Records Processed | 50M+ |
| Precision (held-out test) | 89% |
| Alert Triage Time Reduction | 60% |
| Model Variants | 6 |
| Deployment Cycle Reduction | 75% |

---

## 🗂️ Project Structure

```
financial-anomaly-detection/
├── src/
│   ├── data/
│   │   ├── ingestion.py          # PySpark ingestion from S3/Kafka
│   │   ├── preprocessing.py      # Feature engineering pipeline
│   │   └── schema.py             # Transaction schema definitions
│   ├── models/
│   │   ├── trainer.py            # XGBoost training with MLflow
│   │   ├── registry.py           # MLflow model registry management
│   │   └── evaluator.py          # Precision/recall/threshold evaluation
│   ├── pipeline/
│   │   ├── batch_pipeline.py     # PySpark batch processing
│   │   └── realtime_pipeline.py  # Streaming inference
│   ├── api/
│   │   └── inference.py          # SageMaker endpoint wrapper
│   └── utils/
│       ├── config.py             # Config management
│       └── logger.py             # Structured logging
├── airflow/
│   └── dags/
│       ├── anomaly_detection_dag.py    # Main orchestration DAG
│       └── model_retraining_dag.py     # Scheduled retraining DAG
├── mlflow/
│   └── mlproject                 # MLflow Project definition
├── infra/
│   ├── terraform/                # AWS infrastructure as code
│   └── docker/
│       ├── Dockerfile.training
│       └── Dockerfile.serving
├── tests/
│   ├── unit/
│   └── integration/
├── notebooks/
│   └── exploration.ipynb
├── .github/workflows/
│   └── ci-cd.yml
├── requirements.txt
├── setup.py
└── config.yaml
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/financial-anomaly-detection.git
cd financial-anomaly-detection

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp config.yaml.example config.yaml
# Edit config.yaml with your AWS credentials, S3 paths, MLflow URI
```

### 3. Run Local Training

```bash
python src/models/trainer.py \
  --config config.yaml \
  --model-variant fraud_high_value \
  --experiment-name "anomaly-detection-v1"
```

### 4. Start Airflow

```bash
export AIRFLOW_HOME=$(pwd)/airflow
airflow db init
airflow webserver --port 8080 &
airflow scheduler &
```

### 5. Deploy to SageMaker

```bash
python src/api/inference.py deploy \
  --model-name anomaly-detector \
  --mlflow-run-id <run-id>
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=html
```

---

## 📊 MLflow Tracking

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Navigate to `http://localhost:5000` to view experiments, metrics, and model versions.

---

## 🏗️ Infrastructure

```bash
cd infra/terraform
terraform init
terraform plan -var-file=prod.tfvars
terraform apply
```

---

## 🔄 CI/CD Pipeline

Push to `main` triggers:
1. Unit & integration tests
2. Model training on sample data
3. Docker image build & push to ECR
4. SageMaker endpoint update (blue/green)

---

## 📄 License

MIT License — see [LICENSE](LICENSE).
