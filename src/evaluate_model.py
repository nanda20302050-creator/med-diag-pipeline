"""Held-out evaluation contract (Document 3, §4) plus threshold & calibration metrics.

    evaluate_pipeline(pipeline, X_test, y_test, model_name)
        -> metrics dict matching reports/model_comparison.csv plus y_pred/y_proba

ROC-AUC and recall (sensitivity) are the primary selection criteria because a
missed high-risk patient is costlier than a false alarm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

REPORT_COLUMNS = [
    "model_name",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
]


def compute_optimal_thresholds(
    y_test: pd.Series | np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """Compute Youden's J and F1-optimal decision thresholds."""

    y_true = np.asarray(y_test, dtype=int)
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
    j_scores = tpr - fpr
    j_idx = int(np.argmax(j_scores))
    youden_threshold = float(roc_thresholds[j_idx])
    if not np.isfinite(youden_threshold):
        youden_threshold = 0.5

    youden_pred = (y_proba >= youden_threshold).astype(int)

    prec, rec, pr_thresholds = precision_recall_curve(y_true, y_proba)
    f1_vals = np.divide(
        2.0 * prec[:-1] * rec[:-1],
        prec[:-1] + rec[:-1],
        out=np.zeros_like(pr_thresholds, dtype=float),
        where=(prec[:-1] + rec[:-1]) > 0,
    )
    if len(pr_thresholds) > 0:
        f1_idx = int(np.argmax(f1_vals))
        f1_threshold = float(pr_thresholds[f1_idx])
        best_f1 = float(f1_vals[f1_idx])
    else:
        f1_threshold = 0.5
        best_f1 = float(f1_score(y_true, (y_proba >= 0.5).astype(int), zero_division=0))

    return {
        "youden_threshold": round(youden_threshold, 4),
        "youden_j": round(float(j_scores[j_idx]), 4),
        "recall_at_youden": round(float(recall_score(y_true, youden_pred, zero_division=0)), 4),
        "precision_at_youden": round(
            float(precision_score(y_true, youden_pred, zero_division=0)), 4
        ),
        "f1_optimal_threshold": round(f1_threshold, 4),
        "f1_at_optimal": round(best_f1, 4),
    }


def evaluate_pipeline(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """Score a fitted pipeline on the held-out test split.

    Returns the five rounded report metrics, the model label, and the raw
    ``y_pred`` / ``y_proba`` arrays needed for confusion-matrix and ROC plots.
    """

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(
            float(precision_score(y_test, y_pred, zero_division=0)), 4
        ),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def evaluate_extended(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """Evaluate core metrics plus PR-AUC, Brier score, and optimal thresholds."""

    base = evaluate_pipeline(pipeline, X_test, y_test, model_name)
    y_proba = base["y_proba"]
    thresholds = compute_optimal_thresholds(y_test, y_proba)

    return {
        "model_name": base["model_name"],
        "accuracy": base["accuracy"],
        "precision": base["precision"],
        "recall": base["recall"],
        "f1_score": base["f1_score"],
        "roc_auc": base["roc_auc"],
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_proba)), 4),
        **thresholds,
    }


if __name__ == "__main__":
    try:
        from .create_model_report import main as build_report
    except ImportError:
        from create_model_report import main as build_report

    build_report()
