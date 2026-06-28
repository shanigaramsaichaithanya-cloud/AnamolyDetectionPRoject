"""
XGBoost model trainer with full MLflow experiment tracking.

Supports all 6 model variants, handles class imbalance via scale_pos_weight,
and logs parameters, metrics, SHAP values, and the trained model to MLflow.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.data.schema import FEATURE_COLUMNS, LABEL_COLUMN
from src.utils.config import cfg
from src.utils.logger import logger

MODEL_VARIANTS = cfg.model_variants

# Variant-specific overrides layered on top of global xgb_params
VARIANT_OVERRIDES: dict[str, dict] = {
    "fraud_high_value": {"scale_pos_weight": 20, "max_depth": 8},
    "fraud_velocity": {"scale_pos_weight": 15, "learning_rate": 0.03},
    "fraud_geo_anomaly": {"scale_pos_weight": 25},
    "fraud_behavioral": {"n_estimators": 700, "subsample": 0.7},
    "fraud_account_takeover": {"scale_pos_weight": 30, "max_depth": 7},
    "fraud_synthetic_identity": {"n_estimators": 600, "colsample_bytree": 0.7},
}


class AnomalyDetectorTrainer:
    """
    Trains one XGBoost variant, logs everything to MLflow,
    and registers the model to the MLflow Model Registry.
    """

    def __init__(self, variant: str, experiment_name: Optional[str] = None):
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Must be one of {MODEL_VARIANTS}")
        self.variant = variant
        self.experiment_name = experiment_name or cfg.mlflow_experiment_name
        self.model: Optional[xgb.XGBClassifier] = None
        self._run_id: Optional[str] = None

    # ── Public API ─────────────────────────────────────────────────────────

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> str:
        """
        Train the model and log to MLflow.

        Returns:
            MLflow run_id for downstream registration.
        """
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        params = self._build_params()

        with mlflow.start_run(run_name=f"{self.variant}_training") as run:
            self._run_id = run.info.run_id
            logger.info(f"MLflow run started: {self._run_id}")

            mlflow.log_params(params)
            mlflow.log_param("variant", self.variant)
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("val_size", len(X_val))
            mlflow.log_param("positive_rate", float(y_train.mean()))

            self.model = xgb.XGBClassifier(
                **params,
                random_state=42,
                use_label_encoder=False,
                eval_metric="aucpr",
                callbacks=[_mlflow_callback()],
            )

            self.model.fit(
                X_train[FEATURE_COLUMNS],
                y_train,
                eval_set=[(X_val[FEATURE_COLUMNS], y_val)],
                verbose=100,
            )

            metrics = self._evaluate(X_val, y_val)
            mlflow.log_metrics(metrics)
            logger.info(f"Validation metrics: {metrics}")

            self._log_feature_importance()
            self._log_shap_values(X_val)

            mlflow.xgboost.log_model(
                self.model,
                artifact_path="model",
                registered_model_name=f"anomaly-detector-{self.variant}",
                input_example=X_val[FEATURE_COLUMNS].head(5),
            )

        return self._run_id

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
    ) -> dict[str, float]:
        """Stratified k-fold CV — used for hyperparameter selection."""
        params = self._build_params()
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        fold_metrics: dict[str, list[float]] = {
            "precision": [], "recall": [], "f1": [], "auc_pr": []
        }

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_vl = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_vl = y.iloc[train_idx], y.iloc[val_idx]

            model = xgb.XGBClassifier(**params, random_state=fold)
            model.fit(X_tr[FEATURE_COLUMNS], y_tr, verbose=False)

            proba = model.predict_proba(X_vl[FEATURE_COLUMNS])[:, 1]
            preds = (proba >= cfg.decision_threshold).astype(int)

            fold_metrics["precision"].append(precision_score(y_vl, preds, zero_division=0))
            fold_metrics["recall"].append(recall_score(y_vl, preds, zero_division=0))
            fold_metrics["f1"].append(f1_score(y_vl, preds, zero_division=0))
            fold_metrics["auc_pr"].append(average_precision_score(y_vl, proba))

            logger.info(
                f"Fold {fold + 1}/{n_splits} — "
                f"precision={fold_metrics['precision'][-1]:.3f}, "
                f"auc_pr={fold_metrics['auc_pr'][-1]:.3f}"
            )

        return {k: float(np.mean(v)) for k, v in fold_metrics.items()}

    # ── Private helpers ────────────────────────────────────────────────────

    def _build_params(self) -> dict:
        params = dict(cfg.xgb_params)
        params.update(VARIANT_OVERRIDES.get(self.variant, {}))
        return params

    def _evaluate(self, X_val: pd.DataFrame, y_val: pd.Series) -> dict[str, float]:
        proba = self.model.predict_proba(X_val[FEATURE_COLUMNS])[:, 1]
        preds = (proba >= cfg.decision_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
        return {
            "precision": precision_score(y_val, preds, zero_division=0),
            "recall": recall_score(y_val, preds, zero_division=0),
            "f1": f1_score(y_val, preds, zero_division=0),
            "roc_auc": roc_auc_score(y_val, proba),
            "auc_pr": average_precision_score(y_val, proba),
            "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    def _log_feature_importance(self) -> None:
        importance = pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": self.model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        tmp = Path("/tmp/feature_importance.csv")
        importance.to_csv(tmp, index=False)
        mlflow.log_artifact(str(tmp), "diagnostics")
        logger.info(f"Top features: {importance.head(5).to_dict('records')}")

    def _log_shap_values(self, X_val: pd.DataFrame, n_samples: int = 500) -> None:
        """Log SHAP summary as an artifact for model interpretability."""
        sample = X_val[FEATURE_COLUMNS].sample(min(n_samples, len(X_val)), random_state=42)
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(sample)
        shap_df = pd.DataFrame(shap_values, columns=FEATURE_COLUMNS)
        tmp = Path("/tmp/shap_values.csv")
        shap_df.to_csv(tmp, index=False)
        mlflow.log_artifact(str(tmp), "diagnostics")


def _mlflow_callback():
    """XGBoost callback that logs each boosting round to MLflow."""

    class _Callback(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            for dataset, metrics in evals_log.items():
                for metric, values in metrics.items():
                    mlflow.log_metric(
                        f"{dataset}_{metric}", values[-1], step=epoch
                    )
            return False

    return _Callback()


# ── CLI entry point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--variant", required=True, type=click.Choice(MODEL_VARIANTS))
    @click.option("--train-path", required=True)
    @click.option("--val-path", required=True)
    @click.option("--experiment-name", default=None)
    def main(variant, train_path, val_path, experiment_name):
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)

        trainer = AnomalyDetectorTrainer(variant, experiment_name)
        run_id = trainer.train(
            train_df[FEATURE_COLUMNS],
            train_df[LABEL_COLUMN],
            val_df[FEATURE_COLUMNS],
            val_df[LABEL_COLUMN],
        )
        logger.info(f"Training complete. Run ID: {run_id}")

    main()
