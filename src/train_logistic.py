"""Logistic regression benchmark model (Document 3, §4).

    train_model(X_train, y_train) -> fitted sklearn Pipeline

The returned Pipeline bundles the ColumnTransformer with the estimator, so the
artifact can be serialized and served with zero train-serve skew.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:  # package-style import
    from .config import load_config
    from .evaluate_model import evaluate_pipeline
    from .logger import get_logger
    from .preprocessing import (
        RANDOM_STATE,
        build_preprocessor,
        load_and_split_data,
        split_feature_groups,
    )
except ImportError:  # direct script execution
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
MODEL_NAME = "LogisticRegression"


def build_pipeline(numeric_features: list[str], binary_features: list[str]) -> Pipeline:
    """Assemble the unfitted preprocessing + logistic regression pipeline."""

    cfg = load_config()["models"]["logistic_regression"]
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(numeric_features, binary_features)),
            (
                "model",
                LogisticRegression(
                    max_iter=int(cfg["max_iter"]),
                    C=float(cfg.get("C", 1.0)),
                    class_weight=cfg["class_weight"],
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit and return the complete logistic regression pipeline."""

    numeric_features, binary_features = split_feature_groups(X_train.columns)
    pipeline = build_pipeline(numeric_features, binary_features)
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
