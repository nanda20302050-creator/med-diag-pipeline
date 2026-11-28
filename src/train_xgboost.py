"""XGBoost benchmark model (Document 3, §4).

    train_model(X_train, y_train) -> fitted sklearn Pipeline

Class imbalance is handled with ``scale_pos_weight`` derived from the training
labels only, so no test information leaks into the estimator.
"""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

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
MODEL_NAME = "XGBoost"

_XGB_CFG = load_config()["models"]["xgboost"]
N_ESTIMATORS = int(_XGB_CFG["n_estimators"])
MAX_DEPTH = int(_XGB_CFG["max_depth"])
LEARNING_RATE = float(_XGB_CFG["learning_rate"])


def _scale_pos_weight(y_train: pd.Series) -> float:
    """Ratio of negative to positive labels in the training fold."""

    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    if positives == 0:
        return 1.0
    return negatives / positives


def build_pipeline(
    numeric_features: list[str],
    binary_features: list[str],
    y_train: pd.Series,
) -> Pipeline:
    """Assemble the unfitted preprocessing + gradient boosting pipeline."""

    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(numeric_features, binary_features)),
            (
                "model",
                XGBClassifier(
                    n_estimators=N_ESTIMATORS,
                    max_depth=MAX_DEPTH,
                    learning_rate=LEARNING_RATE,
                    subsample=float(_XGB_CFG["subsample"]),
                    colsample_bytree=float(_XGB_CFG["colsample_bytree"]),
                    scale_pos_weight=_scale_pos_weight(y_train),
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    tree_method="hist",
                ),
            ),
        ]
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit and return the complete XGBoost pipeline."""

    numeric_features, binary_features = split_feature_groups(X_train.columns)
    pipeline = build_pipeline(numeric_features, binary_features, y_train)
    pipeline.fit(X_train, y_train)
    logger.info("Trained %s on %d samples", MODEL_NAME, len(X_train))
    return pipeline


def main() -> None:
    X_train, X_test, y_train, y_test, feature_names = load_and_split_data()
    pipeline = train_model(X_train, y_train)
    metrics = evaluate_pipeline(pipeline, X_test, y_test, MODEL_NAME)

    weight = _scale_pos_weight(y_train)

    bar = "=" * 66
    print(bar)
    print(f"{MODEL_NAME.upper()} — HELD-OUT TEST PERFORMANCE")
    print(bar)
    print(
        f"Estimators: {N_ESTIMATORS} "
        f"(max_depth={MAX_DEPTH}, lr={LEARNING_RATE}, scale_pos_weight={weight:.3f})"
    )
    print(f"Features  : {len(feature_names)}")
    print(f"Train/test: {X_train.shape[0]}/{X_test.shape[0]}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-Score  : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
