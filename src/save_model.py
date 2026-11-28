"""Select the winning benchmark model, optionally calibrate, and serialize pipeline.

Winner is selected dynamically on held-out ROC-AUC (tie-break: recall, then F1).
When probability calibration is enabled in config.yaml, the winning estimator is
wrapped in CalibratedClassifierCV so output probabilities align with observed
mortality rates, while keeping all preprocessing inside one sklearn Pipeline.

Outputs:
    models/heart_failure_pipeline.joblib
    models/model_metadata.json

Run:
    python src/save_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

try:  # package-style import
    from .calibration import (
        build_calibrated_pipeline,
        compare_calibration,
        get_estimator_display_name,
    )
    from .config import load_config
    from .create_model_report import TRAINERS, select_best_result, train_all_models
    from .evaluate_model import compute_optimal_thresholds, evaluate_pipeline
    from .logger import get_logger
    from .preprocessing import load_and_split_data, load_dataframe
except ImportError:  # direct script execution
    from calibration import (
        build_calibrated_pipeline,
        compare_calibration,
        get_estimator_display_name,
    )
    from config import load_config
    from create_model_report import TRAINERS, select_best_result, train_all_models
    from evaluate_model import compute_optimal_thresholds, evaluate_pipeline
    from logger import get_logger
    from preprocessing import load_and_split_data, load_dataframe

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "heart_failure_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def main() -> None:
    cfg = load_config()
    cal_enabled = bool(cfg["models"]["calibration"].get("enabled", True))

    X_train, X_test, y_train, y_test, feature_names = load_and_split_data()
    pipelines = train_all_models(X_train, y_train)

    results = [
        evaluate_pipeline(pipeline, X_test, y_test, name)
        for name, pipeline in pipelines.items()
    ]
    best = select_best_result(results)
    best_name = best["model_name"]
    best_split_pipe = pipelines[best_name]

    # Measure calibration & optimal thresholds on the held-out test set before full refit.
    cal_metrics = {}
    if cal_enabled:
        cal_split_pipe = build_calibrated_pipeline(best_split_pipe, X_train, y_train)
        cal_metrics = compare_calibration(best_split_pipe, cal_split_pipe, X_test, y_test)
        y_proba_eval = cal_split_pipe.predict_proba(X_test)[:, 1]
    else:
        y_proba_eval = best["y_proba"]

    thresholds = compute_optimal_thresholds(y_test, y_proba_eval)

    # Refit the winning architecture on the full cohort before serving.
    df = load_dataframe()
    X_full = df[feature_names]
    y_full = df[cfg["project"]["target_column"]].astype(int)
    base_full_pipe = TRAINERS[best_name](X_full, y_full)

    if cal_enabled:
        final_pipeline = build_calibrated_pipeline(base_full_pipe, X_full, y_full)
    else:
        final_pipeline = base_full_pipe

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    metadata = {
        "selected_architecture": best_name,
        "display_name": get_estimator_display_name(final_pipeline),
        "calibrated": cal_enabled,
        "calibration_method": cfg["models"]["calibration"].get("method") if cal_enabled else None,
        "held_out_roc_auc": best["roc_auc"],
        "held_out_recall": best["recall"],
        "held_out_f1": best["f1_score"],
        **cal_metrics,
        **thresholds,
        "cohort_size": int(X_full.shape[0]),
        "feature_names": feature_names,
    }
    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    logger.info(
        "Serialized %s (calibrated=%s) to %s (%.1f KB)",
        best_name,
        cal_enabled,
        MODEL_PATH,
        MODEL_PATH.stat().st_size / 1024,
    )

    bar = "=" * 70
    print(bar)
    print("FINAL MODEL SELECTION & SERIALIZATION")
    print(bar)
    for result in sorted(results, key=lambda row: row["roc_auc"], reverse=True):
        marker = "  <-- selected" if result["model_name"] == best_name else ""
        print(
            f"{result['model_name']:<20} ROC-AUC {result['roc_auc']:.4f} | "
            f"Recall {result['recall']:.4f} | F1 {result['f1_score']:.4f}{marker}"
        )

    print(bar)
    print(f"Selected architecture : {best_name} ({metadata['display_name']})")
    print(f"Held-out ROC-AUC      : {best['roc_auc']:.4f}")
    if cal_metrics:
        print(
            f"Calibration Brier     : {cal_metrics['brier_uncalibrated']:.4f} "
            f"-> {cal_metrics['brier_calibrated']:.4f}"
        )
    print(
        f"Optimal thresholds    : Youden={thresholds['youden_threshold']:.4f} | "
        f"F1={thresholds['f1_optimal_threshold']:.4f}"
    )
    print(f"Refit on              : {X_full.shape[0]} patient records (full cohort)")
    print(f"Pipeline steps        : {list(final_pipeline.named_steps)}")
    print(f"Serialized artifact   : {MODEL_PATH}")
    print(f"Metadata sidecar      : {METADATA_PATH}")
    print(f"Artifact size         : {MODEL_PATH.stat().st_size / 1024:.1f} KB")
    print(bar)


if __name__ == "__main__":
    main()
