"""Hyperparameter tuning via 5-fold Stratified RandomizedSearchCV.

Optimizes ROC-AUC across LogisticRegression, RandomForest, and XGBoost on
the training split only (zero test leakage) and exports the best parameter
configurations to ``reports/metrics/tuned_hyperparameters.json``.

Run:
    python src/tune_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

try:
    from .config import load_config
    from .evaluate_model import evaluate_pipeline
    from .logger import get_logger
    from .preprocessing import (
        RANDOM_STATE,
        build_preprocessor,
        load_and_split_data,
        split_feature_groups,
    )
except ImportError:
    from config import load_config
    from evaluate_model import evaluate_pipeline
    from logger import get_logger
    from preprocessing import (
        RANDOM_STATE,
        build_preprocessor,
        load_and_split_data,
        split_feature_groups,
    )

logger = get_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
TUNED_JSON_PATH = METRICS_DIR / "tuned_hyperparameters.json"


def tune_all_models(n_iter: int = 12) -> dict:
    """Run RandomizedSearchCV on the training split and return summary dict."""

    cfg = load_config()
    cv_folds = int(cfg["project"]["cv_folds"])
    X_train, X_test, y_train, y_test, _ = load_and_split_data()
    numeric_features, binary_features = split_feature_groups(X_train.columns)

    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    spw = (negatives / positives) if positives > 0 else 1.0

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    search_spaces = {
        "LogisticRegression": (
            Pipeline(
                [
                    ("preprocessing", build_preprocessor(numeric_features, binary_features)),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=1500,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                "model__solver": ["lbfgs", "liblinear"],
            },
        ),
        "RandomForest": (
            Pipeline(
                [
                    ("preprocessing", build_preprocessor(numeric_features, binary_features)),
                    (
                        "model",
                        RandomForestClassifier(
                            class_weight="balanced_subsample",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [150, 250, 300, 450],
                "model__max_depth": [3, 4, 5, 6, None],
                "model__min_samples_leaf": [1, 2, 3, 5],
                "model__max_features": ["sqrt", "log2", 0.7],
            },
        ),
        "XGBoost": (
            Pipeline(
                [
                    ("preprocessing", build_preprocessor(numeric_features, binary_features)),
                    (
                        "model",
                        XGBClassifier(
                            scale_pos_weight=spw,
                            eval_metric="logloss",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                            tree_method="hist",
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [150, 250, 300, 400],
                "model__max_depth": [2, 3, 4, 5],
                "model__learning_rate": [0.02, 0.05, 0.08, 0.1],
                "model__subsample": [0.75, 0.85, 0.9, 1.0],
                "model__colsample_bytree": [0.75, 0.85, 0.9, 1.0],
            },
        ),
    }

    summary: dict[str, dict] = {}

    for name, (pipeline, grid) in search_spaces.items():
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=grid,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        held_out = evaluate_pipeline(search.best_estimator_, X_test, y_test, name)

        clean_params = {
            k.replace("model__", ""): v for k, v in search.best_params_.items()
        }
        summary[name] = {
            "cv_roc_auc": round(float(search.best_score_), 4),
            "test_roc_auc": held_out["roc_auc"],
            "test_recall": held_out["recall"],
            "test_f1_score": held_out["f1_score"],
            "best_params": clean_params,
        }
        logger.info(
            "Tuned %s | CV ROC-AUC=%.4f | Test ROC-AUC=%.4f | params=%s",
            name,
            summary[name]["cv_roc_auc"],
            summary[name]["test_roc_auc"],
            clean_params,
        )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with TUNED_JSON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def main() -> None:
    summary = tune_all_models()
    bar = "=" * 72
    print(bar)
    print("HYPERPARAMETER TUNING SUMMARY (5-Fold Stratified CV, ROC-AUC)")
    print(bar)
    for name, info in summary.items():
        print(
            f"{name:<20} CV AUC {info['cv_roc_auc']:.4f} | "
            f"Test AUC {info['test_roc_auc']:.4f} | "
            f"Test Recall {info['test_recall']:.4f}"
        )
        print(f"  Best params: {info['best_params']}")
    print(f"\nWritten: {TUNED_JSON_PATH}")


if __name__ == "__main__":
    main()
