"""Probability calibration utilities for clinical risk estimation.

Wraps fitted or unfitted sklearn Pipelines with CalibratedClassifierCV so
predicted probabilities align with observed event frequencies (measured by
Brier score). Exposes helpers to inspect/unwrap calibrated estimators cleanly.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

try:
    from .config import load_config
    from .logger import get_logger
except ImportError:
    from config import load_config
    from logger import get_logger

logger = get_logger(__name__)


def unwrap_estimator(estimator):
    """Return the underlying base estimator when wrapped in CalibratedClassifierCV."""

    if isinstance(estimator, CalibratedClassifierCV):
        if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
            return estimator.calibrated_classifiers_[0].estimator
        if hasattr(estimator, "estimator") and estimator.estimator is not None:
            return estimator.estimator
    return estimator


def get_estimator_display_name(pipeline: Pipeline) -> str:
    """Return a clean human-readable estimator name for UI/reporting."""

    model = pipeline.named_steps["model"]
    if isinstance(model, CalibratedClassifierCV):
        base = unwrap_estimator(model)
        return f"Calibrated {base.__class__.__name__}"
    return model.__class__.__name__


def build_calibrated_pipeline(
    base_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str | None = None,
    cv: int | None = None,
) -> Pipeline:
    """Wrap the pipeline's final estimator in CalibratedClassifierCV and fit.

    Preprocessing remains inside the outer Pipeline so zero train-serve skew
    is preserved.
    """

    cfg = load_config()["models"]["calibration"]
    cal_method = method or str(cfg.get("method", "sigmoid"))
    cal_cv = int(cv or cfg.get("cv", 5))

    preprocessor = clone(base_pipeline.named_steps["preprocessing"])
    base_estimator = clone(unwrap_estimator(base_pipeline.named_steps["model"]))

    calibrated = CalibratedClassifierCV(
        estimator=base_estimator,
        method=cal_method,
        cv=cal_cv,
    )

    calibrated_pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", calibrated),
        ]
    )
    calibrated_pipeline.fit(X_train, y_train)
    logger.info(
        "Fitted calibrated pipeline (%s, method=%s, cv=%d)",
        base_estimator.__class__.__name__,
        cal_method,
        cal_cv,
    )
    return calibrated_pipeline


def compare_calibration(
    uncalibrated_pipeline: Pipeline,
    calibrated_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compare Brier score and ROC-AUC before and after probability calibration."""

    p_raw = uncalibrated_pipeline.predict_proba(X_test)[:, 1]
    p_cal = calibrated_pipeline.predict_proba(X_test)[:, 1]

    return {
        "brier_uncalibrated": round(float(brier_score_loss(y_test, p_raw)), 4),
        "brier_calibrated": round(float(brier_score_loss(y_test, p_cal)), 4),
        "roc_auc_uncalibrated": round(float(roc_auc_score(y_test, p_raw)), 4),
        "roc_auc_calibrated": round(float(roc_auc_score(y_test, p_cal)), 4),
    }
