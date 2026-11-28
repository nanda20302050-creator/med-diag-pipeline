"""Benchmark all classifiers (incl. StackingEnsemble) and export report tables.

Outputs (Document 3, §3):

    reports/model_comparison.csv   model_name, accuracy, precision, recall,
                                   f1_score, roc_auc   (rounded to 4 dp)
    reports/feature_importance.csv feature, importance (descending, sums to 1.0)
    reports/metrics/evaluation_summary.json  extended threshold & Brier metrics

Run:
    python src/create_model_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier

try:  # package-style import
    from .calibration import build_calibrated_pipeline, compare_calibration
    from .config import load_config
    from .evaluate_model import REPORT_COLUMNS, evaluate_extended, evaluate_pipeline
    from .logger import get_logger
    from .preprocessing import load_and_split_data
    from .train_logistic import train_model as train_logistic_model
    from .train_random_forest import train_model as train_random_forest_model
    from .train_stacking import train_model as train_stacking_model
    from .train_xgboost import train_model as train_xgboost_model
except ImportError:  # direct script execution
    from calibration import build_calibrated_pipeline, compare_calibration
    from config import load_config
    from evaluate_model import REPORT_COLUMNS, evaluate_extended, evaluate_pipeline
    from logger import get_logger
    from preprocessing import load_and_split_data
    from train_logistic import train_model as train_logistic_model
    from train_random_forest import train_model as train_random_forest_model
    from train_stacking import train_model as train_stacking_model
    from train_xgboost import train_model as train_xgboost_model

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
EXTENDED_SUMMARY_PATH = METRICS_DIR / "evaluation_summary.json"

TRAINERS = {
    "LogisticRegression": train_logistic_model,
    "RandomForest": train_random_forest_model,
    "XGBoost": train_xgboost_model,
    "StackingEnsemble": train_stacking_model,
}


def train_all_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Train every benchmark architecture on the identical training split."""

    return {name: trainer(X_train, y_train) for name, trainer in TRAINERS.items()}


def evaluate_all_models(pipelines: dict, X_test, y_test) -> list[dict]:
    """Evaluate every pipeline on the shared held-out split."""

    return [
        evaluate_pipeline(pipeline, X_test, y_test, name)
        for name, pipeline in pipelines.items()
    ]


def select_best_result(results: list[dict]) -> dict:
    """Pick the winner by ROC-AUC, breaking ties on recall then F1."""

    if not results:
        raise ValueError("No model results available for selection.")

    return sorted(
        results,
        key=lambda row: (row["roc_auc"], row["recall"], row["f1_score"]),
        reverse=True,
    )[0]


def _extract_estimator_importance(estimator, n_features: int) -> np.ndarray:
    """Extract raw positive feature importance vector for any supported estimator."""

    if isinstance(estimator, CalibratedClassifierCV):
        fold_vectors = [
            _extract_estimator_importance(cal_clf.estimator, n_features)
            for cal_clf in estimator.calibrated_classifiers_
        ]
        return np.mean(fold_vectors, axis=0)

    if isinstance(estimator, StackingClassifier):
        meta = estimator.final_estimator_
        meta_coefs = getattr(meta, "coef_", None)
        weights = (
            np.abs(meta_coefs.ravel())
            if meta_coefs is not None and meta_coefs.size == len(estimator.estimators_)
            else np.ones(len(estimator.estimators_))
        )
        weight_sum = float(weights.sum()) or 1.0
        weights = weights / weight_sum
        combined = np.zeros(n_features, dtype=float)
        for w, base_est in zip(weights, estimator.estimators_):
            base_vec = _extract_estimator_importance(base_est, n_features)
            base_total = float(base_vec.sum()) or 1.0
            combined += w * (base_vec / base_total)
        return combined

    if hasattr(estimator, "feature_importances_"):
        return estimator.feature_importances_.astype(float)
    if hasattr(estimator, "coef_"):
        return np.abs(estimator.coef_.ravel()).astype(float)

    raise AttributeError(
        f"{estimator.__class__.__name__} exposes neither feature_importances_ nor coef_."
    )


def get_feature_importance(pipeline) -> pd.DataFrame:
    """Extract normalized feature importance from the pipeline's final step."""

    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessing"]
    feature_names = list(preprocessor.get_feature_names_out())

    values = _extract_estimator_importance(model, len(feature_names))
    total = float(values.sum())
    if total <= 0:
        raise ValueError("Feature importance values sum to zero; cannot normalize.")

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": values / total,
        }
    )
    return importance.sort_values("importance", ascending=False, ignore_index=True)


def build_report() -> pd.DataFrame:
    """Run the full benchmark and write CSV and extended JSON reports."""

    cfg = load_config()
    X_train, X_test, y_train, y_test, _ = load_and_split_data()
    pipelines = train_all_models(X_train, y_train)
    results = evaluate_all_models(pipelines, X_test, y_test)
    extended_results = [
        evaluate_extended(pipeline, X_test, y_test, name)
        for name, pipeline in pipelines.items()
    ]

    comparison = pd.DataFrame(results)[REPORT_COLUMNS]
    best = select_best_result(results)
    best_pipeline = pipelines[best["model_name"]]
    importance = get_feature_importance(best_pipeline)

    calibration_summary = {}
    if cfg["models"]["calibration"].get("enabled", True):
        cal_pipe = build_calibrated_pipeline(best_pipeline, X_train, y_train)
        calibration_summary = compare_calibration(best_pipeline, cal_pipe, X_test, y_test)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    summary_payload = {
        "selected_model": best["model_name"],
        "models": extended_results,
        "winner_calibration": calibration_summary,
    }
    with EXTENDED_SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    logger.info(
        "Model report built: winner=%s (ROC-AUC=%.4f, Recall=%.4f)",
        best["model_name"],
        best["roc_auc"],
        best["recall"],
    )

    bar = "=" * 74
    print(bar)
    print("MODEL COMPARISON — HELD-OUT TEST SET (80/20, stratified, seed 42)")
    print(bar)
    print(comparison.to_string(index=False))

    print(f"\nSelected model (highest ROC-AUC): {best['model_name']}")
    print(
        f"  ROC-AUC {best['roc_auc']:.4f} | Recall {best['recall']:.4f} "
        f"| F1 {best['f1_score']:.4f}"
    )

    if calibration_summary:
        cal_method = cfg["models"]["calibration"].get("method", "sigmoid")
        print(
            f"  Calibration ({cal_method}): Brier {calibration_summary['brier_uncalibrated']:.4f} "
            f"-> {calibration_summary['brier_calibrated']:.4f} | "
            f"ROC-AUC {calibration_summary['roc_auc_uncalibrated']:.4f} "
            f"-> {calibration_summary['roc_auc_calibrated']:.4f}"
        )

    print(bar)
    print(f"FEATURE IMPORTANCE — {best['model_name']} (normalized, sums to 1.0)")
    print(bar)
    print(importance.to_string(index=False))
    print(f"  Sum of importances: {importance['importance'].sum():.6f}")

    print(f"\nWritten: {MODEL_COMPARISON_PATH}")
    print(f"Written: {FEATURE_IMPORTANCE_PATH}")
    print(f"Written: {EXTENDED_SUMMARY_PATH}")
    return comparison


def main() -> None:
    build_report()


if __name__ == "__main__":
    main()
