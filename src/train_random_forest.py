"""Random forest benchmark model (Document 3, §4).

    train_model(X_train, y_train) -> fitted sklearn Pipeline
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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
MODEL_NAME = "RandomForest"

_RF_CFG = load_config()["models"]["random_forest"]
N_ESTIMATORS = int(_RF_CFG["n_estimators"])
MAX_DEPTH = int(_RF_CFG["max_depth"])
MIN_SAMPLES_LEAF = int(_RF_CFG["min_samples_leaf"])


def build_pipeline(numeric_features: list[str], binary_features: list[str]) -> Pipeline:
    """Assemble the unfitted preprocessing + random forest pipeline."""

    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(numeric_features, binary_features)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=N_ESTIMATORS,
                    max_depth=MAX_DEPTH,
                    min_samples_leaf=MIN_SAMPLES_LEAF,
                    class_weight=_RF_CFG["class_weight"],
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit and return the complete random forest pipeline."""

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
    print(f"Estimators: {N_ESTIMATORS} (max_depth={MAX_DEPTH}, balanced_subsample)")
    print(f"Features  : {len(feature_names)}")
    print(f"Train/test: {X_train.shape[0]}/{X_test.shape[0]}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-Score  : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
