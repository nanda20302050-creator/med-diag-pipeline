"""Stacked ensemble classifier combining Logistic Regression, Random Forest, and XGBoost.

Module contract (Document 3, §4):
    train_model(X_train, y_train) -> fitted sklearn Pipeline
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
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
MODEL_NAME = "StackingEnsemble"


def _scale_pos_weight(y_train: pd.Series) -> float:
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    return (negatives / positives) if positives > 0 else 1.0


def build_pipeline(
    numeric_features: list[str],
    binary_features: list[str],
    y_train: pd.Series,
) -> Pipeline:
    """Assemble the unfitted preprocessing + stacking ensemble pipeline."""

    cfg = load_config()
    lr_cfg = cfg["models"]["logistic_regression"]
    rf_cfg = cfg["models"]["random_forest"]
    xgb_cfg = cfg["models"]["xgboost"]
    stack_cfg = cfg["models"]["stacking"]

    base_estimators = [
        (
            "lr",
            LogisticRegression(
                max_iter=int(lr_cfg["max_iter"]),
                C=float(lr_cfg.get("C", 1.0)),
                class_weight=lr_cfg["class_weight"],
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=int(rf_cfg["n_estimators"]),
                max_depth=int(rf_cfg["max_depth"]),
                min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
                class_weight=rf_cfg["class_weight"],
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
        (
            "xgb",
            XGBClassifier(
                n_estimators=int(xgb_cfg["n_estimators"]),
                max_depth=int(xgb_cfg["max_depth"]),
                learning_rate=float(xgb_cfg["learning_rate"]),
                subsample=float(xgb_cfg["subsample"]),
                colsample_bytree=float(xgb_cfg["colsample_bytree"]),
                scale_pos_weight=_scale_pos_weight(y_train),
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
                tree_method="hist",
            ),
        ),
    ]

    meta_learner = LogisticRegression(
        max_iter=1000,
        C=float(stack_cfg.get("final_estimator_C", 1.0)),
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    stacking = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=int(stack_cfg.get("cv", 5)),
        stack_method="predict_proba",
        n_jobs=1,
    )

    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(numeric_features, binary_features)),
            ("model", stacking),
        ]
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit and return the complete stacked ensemble pipeline."""

    numeric_features, binary_features = split_feature_groups(X_train.columns)
    pipeline = build_pipeline(numeric_features, binary_features, y_train)
    pipeline.fit(X_train, y_train)
    logger.info("Trained %s on %d samples", MODEL_NAME, len(X_train))
    return pipeline


def main() -> None:
    X_train, X_test, y_train, y_test, feature_names = load_and_split_data()
    pipeline = train_model(X_train, y_train)
    metrics = evaluate_pipeline(pipeline, X_test, y_test, MODEL_NAME)

    bar = "=" * 66
    print(bar)
    print(f"{MODEL_NAME.upper()} — HELD-OUT TEST PERFORMANCE")
    print(bar)
    print(f"Features  : {len(feature_names)}")
    print(f"Train/test: {X_train.shape[0]}/{X_test.shape[0]}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-Score  : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
