"""
Model evaluator — threshold optimization and held-out test evaluation.

Targets the precision-recall tradeoff appropriate for compliance alerting:
high precision reduces false-positive triage burden (the 60% improvement),
while maintaining recall above business-defined minimums.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.data.schema import FEATURE_COLUMNS, LABEL_COLUMN
from src.utils.logger import logger


class ModelEvaluator:
    """Evaluates a trained XGBoost model on held-out data."""

    def __init__(self, model, min_recall: float = 0.60):
        """
        Args:
            model: Trained XGBoost classifier.
            min_recall: Minimum acceptable recall. Threshold is chosen
                        to maximise precision subject to recall >= min_recall.
        """
        self.model = model
        self.min_recall = min_recall
        self.optimal_threshold: float = 0.5

    def find_optimal_threshold(
        self, X_val: pd.DataFrame, y_val: pd.Series
    ) -> float:
        """
        Find threshold that maximises precision while keeping recall >= min_recall.

        Returns:
            Optimal classification threshold.
        """
        proba = self.model.predict_proba(X_val[FEATURE_COLUMNS])[:, 1]
        precision_arr, recall_arr, thresholds = precision_recall_curve(y_val, proba)

        # Exclude the last point (recall=0) added by sklearn
        precision_arr = precision_arr[:-1]
        recall_arr = recall_arr[:-1]

        valid = recall_arr >= self.min_recall
        if not valid.any():
            logger.warning(
                f"No threshold achieves recall >= {self.min_recall}. "
                "Using 0.5 as fallback."
            )
            return 0.5

        best_idx = np.argmax(precision_arr[valid])
        self.optimal_threshold = float(thresholds[valid][best_idx])

        logger.info(
            f"Optimal threshold: {self.optimal_threshold:.4f} — "
            f"precision={precision_arr[valid][best_idx]:.3f}, "
            f"recall={recall_arr[valid][best_idx]:.3f}"
        )
        return self.optimal_threshold

    def evaluate_test_set(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, float]:
        """
        Full evaluation on held-out test data using optimal_threshold.

        Returns:
            Dict of precision, recall, f1, auc_pr, roc_auc, and confusion matrix values.
        """
        from sklearn.metrics import (
            average_precision_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        proba = self.model.predict_proba(X_test[FEATURE_COLUMNS])[:, 1]
        preds = (proba >= self.optimal_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

        metrics = {
            "test_precision": float(precision_score(y_test, preds, zero_division=0)),
            "test_recall": float(recall_score(y_test, preds, zero_division=0)),
            "test_f1": float(f1_score(y_test, preds, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, proba)),
            "test_auc_pr": float(average_precision_score(y_test, proba)),
            "test_tp": int(tp),
            "test_fp": int(fp),
            "test_tn": int(tn),
            "test_fn": int(fn),
            "test_fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            "threshold": self.optimal_threshold,
        }

        logger.info("─" * 50)
        logger.info("TEST SET EVALUATION")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v}")
        logger.info("─" * 50)

        return metrics

    def generate_report(
        self, metrics: dict[str, float], output_path: str = "/tmp/eval_report.json"
    ) -> Path:
        """Write evaluation report as JSON for MLflow artifact logging."""
        path = Path(output_path)
        path.write_text(json.dumps(metrics, indent=2))
        logger.info(f"Evaluation report written to {path}")
        return path
