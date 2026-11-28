"""Per-patient local explainability (SHAP / Tree-Path / Logit Decomposition).

Computes additive per-feature probability contributions for an individual
patient record so ``base_value + sum(contributions) == predicted_probability``
(within floating-point tolerance).

Supports:
  - shap.TreeExplainer (when ``shap`` is installed)
  - XGBoost native exact TreeSHAP via ``pred_contribs=True``
  - RandomForest exact Saabas / tree-path probability decomposition
  - LogisticRegression exact log-odds decomposition mapped to probability delta
  - CalibratedClassifierCV and StackingClassifier (averaged / meta-weighted)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:
    import shap  # type: ignore

    _HAS_SHAP = True
except ImportError:
    shap = None
    _HAS_SHAP = False


def _sigmoid(z: float) -> float:
    z = float(np.clip(z, -40.0, 40.0))
    return float(1.0 / (1.0 + np.exp(-z)))


def _rf_single_row_contributions(
    rf: RandomForestClassifier,
    x_row: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact Saabas tree-path decomposition averaged across all trees in RF."""

    n_features = x_row.shape[0]
    row_2d = x_row.reshape(1, -1)
    base_values: list[float] = []
    tree_contribs = np.zeros((len(rf.estimators_), n_features), dtype=float)

    for idx, estimator in enumerate(rf.estimators_):
        tree = estimator.tree_
        node_indicator = estimator.decision_path(row_2d)
        node_index = node_indicator.indices[
            node_indicator.indptr[0] : node_indicator.indptr[1]
        ]

        # Node value shape: (n_nodes, 1, n_classes)
        values = tree.value[:, 0, :]
        row_sums = values.sum(axis=1, keepdims=True)
        probs = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums != 0)
        pos_probs = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

        base_values.append(float(pos_probs[node_index[0]]))
        for step in range(len(node_index) - 1):
            parent = int(node_index[step])
            child = int(node_index[step + 1])
            feat = int(tree.feature[parent])
            if feat >= 0:
                tree_contribs[idx, feat] += float(pos_probs[child] - pos_probs[parent])

    return float(np.mean(base_values)), tree_contribs.mean(axis=0)


def _logistic_single_row_contributions(
    lr: LogisticRegression,
    x_row: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Decompose logistic regression probability shift proportionally to logit terms."""

    intercept = float(lr.intercept_[0])
    coefs = lr.coef_.ravel().astype(float)
    logit_terms = coefs * x_row
    total_logit = intercept + float(logit_terms.sum())

    base_prob = _sigmoid(intercept)
    pred_prob = _sigmoid(total_logit)
    logit_delta = float(logit_terms.sum())

    if abs(logit_delta) < 1e-12:
        return base_prob, np.zeros_like(x_row, dtype=float)

    prob_delta = pred_prob - base_prob
    contribs = logit_terms * (prob_delta / logit_delta)
    return base_prob, contribs


def _xgb_single_row_contributions(
    xgb_model,
    x_row: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Use XGBoost's native TreeSHAP (`pred_contribs=True`) mapped to probability delta."""

    import xgboost as xgb

    row_2d = x_row.reshape(1, -1)
    dmat = xgb.DMatrix(row_2d)
    booster = xgb_model.get_booster()
    shap_margin = booster.predict(dmat, pred_contribs=True)[0]
    contribs_margin = shap_margin[:-1].astype(float)
    bias_margin = float(shap_margin[-1])

    base_prob = _sigmoid(bias_margin)
    pred_prob = float(xgb_model.predict_proba(row_2d)[0][1])
    total_margin_shift = float(contribs_margin.sum())

    if abs(total_margin_shift) < 1e-12:
        return base_prob, np.zeros_like(contribs_margin)

    contribs = contribs_margin * ((pred_prob - base_prob) / total_margin_shift)
    return base_prob, contribs


def _estimator_single_row_contributions(
    estimator: Any,
    x_row: np.ndarray,
    feature_names: list[str],
) -> tuple[float, np.ndarray, str]:
    """Dispatch local attribution by estimator family."""

    row_2d = x_row.reshape(1, -1)

    if isinstance(estimator, CalibratedClassifierCV):
        fold_bases: list[float] = []
        fold_contribs: list[np.ndarray] = []
        method_label = "TreePath+Calibrated"
        for cal_clf in estimator.calibrated_classifiers_:
            b, c, m = _estimator_single_row_contributions(
                cal_clf.estimator, x_row, feature_names
            )
            fold_bases.append(b)
            fold_contribs.append(c)
            method_label = f"{m} (Calibrated)"

        raw_base = float(np.mean(fold_bases))
        raw_contribs = np.mean(fold_contribs, axis=0)
        cal_prob = float(estimator.predict_proba(row_2d)[0][1])
        raw_prob = raw_base + float(raw_contribs.sum())

        # Keep additive identity exact with calibrated probability output.
        raw_delta = raw_prob - raw_base
        cal_delta = cal_prob - raw_base
        if abs(raw_delta) > 1e-9:
            scaled_contribs = raw_contribs * (cal_delta / raw_delta)
        else:
            scaled_contribs = raw_contribs
        return raw_base, scaled_contribs, method_label

    if isinstance(estimator, StackingClassifier):
        meta = estimator.final_estimator_
        meta_coefs = getattr(meta, "coef_", None)
        base_weights = (
            np.abs(meta_coefs.ravel())
            if meta_coefs is not None and meta_coefs.size == len(estimator.estimators_)
            else np.ones(len(estimator.estimators_))
        )
        weight_sum = float(base_weights.sum()) or 1.0
        base_weights = base_weights / weight_sum

        bases: list[float] = []
        weighted_contribs = np.zeros(len(feature_names), dtype=float)
        for weight, base_est in zip(base_weights, estimator.estimators_):
            b, c, _ = _estimator_single_row_contributions(base_est, x_row, feature_names)
            bases.append(weight * b)
            weighted_contribs += weight * c

        stack_prob = float(estimator.predict_proba(row_2d)[0][1])
        base_val = float(sum(bases))
        raw_delta = float(weighted_contribs.sum())
        if abs(raw_delta) > 1e-9:
            weighted_contribs = weighted_contribs * ((stack_prob - base_val) / raw_delta)
        return base_val, weighted_contribs, "Stacking Decomposition"

    if isinstance(estimator, RandomForestClassifier):
        if _HAS_SHAP and shap is not None:
            explainer = shap.TreeExplainer(estimator)
            sv = explainer.shap_values(row_2d)
            if isinstance(sv, list):
                contribs = np.asarray(sv[1][0], dtype=float)
                ev = explainer.expected_value
                base_val = float(ev[1] if isinstance(ev, (list, np.ndarray)) else ev)
            elif getattr(sv, "ndim", 0) == 3:
                contribs = np.asarray(sv[0, :, 1], dtype=float)
                ev = explainer.expected_value
                base_val = float(ev[1] if isinstance(ev, (list, np.ndarray)) else ev)
            else:
                contribs = np.asarray(sv[0], dtype=float)
                base_val = float(explainer.expected_value)
            return base_val, contribs, "SHAP TreeExplainer"

        base_val, contribs = _rf_single_row_contributions(estimator, x_row)
        return base_val, contribs, "TreePath Attribution"

    if isinstance(estimator, LogisticRegression):
        base_val, contribs = _logistic_single_row_contributions(estimator, x_row)
        return base_val, contribs, "Log-Odds Attribution"

    if estimator.__class__.__name__ == "XGBClassifier":
        base_val, contribs = _xgb_single_row_contributions(estimator, x_row)
        return base_val, contribs, "XGBoost TreeSHAP"

    raise TypeError(f"Unsupported estimator type for local explanation: {type(estimator)}")


def explain_patient(pipeline: Pipeline, input_df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-feature probability contributions for a single patient row.

    Returns
    -------
    dict with keys:
        base_value            : float
        predicted_probability : float
        method                : str
        contributions         : list[dict] sorted by |contribution| descending
    """

    if len(input_df) != 1:
        raise ValueError("explain_patient expects a single-row DataFrame.")

    preprocessor = pipeline.named_steps["preprocessing"]
    estimator = pipeline.named_steps["model"]
    feature_names = list(preprocessor.get_feature_names_out())

    x_transformed = preprocessor.transform(input_df)
    x_row = np.asarray(x_transformed[0], dtype=float)

    base_value, contribs, method = _estimator_single_row_contributions(
        estimator, x_row, feature_names
    )
    predicted_probability = float(pipeline.predict_proba(input_df)[0][1])

    rows = []
    for feat, contrib in zip(feature_names, contribs):
        raw_val = input_df.iloc[0][feat] if feat in input_df.columns else None
        rows.append(
            {
                "feature": feat,
                "raw_value": float(raw_val) if raw_val is not None else 0.0,
                "contribution": float(contrib),
                "abs_contribution": float(abs(contrib)),
            }
        )

    rows.sort(key=lambda item: item["abs_contribution"], reverse=True)
    return {
        "base_value": float(base_value),
        "predicted_probability": predicted_probability,
        "method": method,
        "contributions": rows,
    }
