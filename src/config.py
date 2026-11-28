"""Centralized YAML configuration loader for the diagnostic pipeline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

_FALLBACK_CONFIG: dict[str, Any] = {
    "project": {
        "name": "Medical Clinical Diagnostic Pipeline",
        "random_state": 42,
        "test_size": 0.20,
        "cv_folds": 5,
        "target_column": "DEATH_EVENT",
        "dataset_relative_path": "data/Heart_failure_clinical_records_dataset.csv",
        "model_artifact_path": "models/heart_failure_pipeline.joblib",
    },
    "features": {
        "ordered": [
            "age",
            "anaemia",
            "creatinine_phosphokinase",
            "diabetes",
            "ejection_fraction",
            "high_blood_pressure",
            "platelets",
            "serum_creatinine",
            "serum_sodium",
            "sex",
            "smoking",
            "time",
        ],
        "numeric": [
            "age",
            "creatinine_phosphokinase",
            "ejection_fraction",
            "platelets",
            "serum_creatinine",
            "serum_sodium",
            "time",
        ],
        "binary": [
            "anaemia",
            "diabetes",
            "high_blood_pressure",
            "sex",
            "smoking",
        ],
    },
    "models": {
        "calibration": {"enabled": True, "method": "sigmoid", "cv": 5},
        "logistic_regression": {"max_iter": 1000, "C": 1.0, "class_weight": "balanced"},
        "random_forest": {
            "n_estimators": 300,
            "max_depth": 4,
            "min_samples_leaf": 3,
            "class_weight": "balanced_subsample",
        },
        "xgboost": {
            "n_estimators": 300,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        },
        "stacking": {"cv": 5, "final_estimator_C": 1.0},
    },
    "risk_thresholds": {"moderate": 0.35, "high": 0.65},
    "clinical_bounds": {
        "age": [18.0, 105.0],
        "anaemia": [0, 1],
        "creatinine_phosphokinase": [10, 8000],
        "diabetes": [0, 1],
        "ejection_fraction": [10, 85],
        "high_blood_pressure": [0, 1],
        "platelets": [20000.0, 900000.0],
        "serum_creatinine": [0.3, 12.0],
        "serum_sodium": [110, 155],
        "sex": [0, 1],
        "smoking": [0, 1],
        "time": [1, 300],
    },
    "clinical_reference_ranges": {},
}


@lru_cache(maxsize=1)
def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml with safe fallback defaults."""

    path = Path(config_path) if config_path is not None else CONFIG_PATH
    if not path.exists():
        return dict(_FALLBACK_CONFIG)

    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}

    merged = dict(_FALLBACK_CONFIG)
    for key, val in loaded.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **val}
        else:
            merged[key] = val
    return merged
