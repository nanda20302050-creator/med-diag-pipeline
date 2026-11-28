"""Single-command orchestrator for the Medical Clinical Diagnostic Pipeline.

Executes every pipeline phase sequentially with gate verification:
  1. Exploratory Data Analysis -> reports/figures/*.png (13 figures)
  2. Preprocessing & Validation -> stratified 80/20 split + schema checks
  3. Time Leakage Analysis -> with vs without `time` ablation
  4. Optional Hyperparameter Tuning (--tune) -> tuned_hyperparameters.json
  5. Model Benchmarking & Report -> model_comparison.csv, feature_importance.csv
  6. Evaluation & Diagnostic Plots -> 6 dark-mode PNGs in reports/
  7. Final Calibration & Serialization -> models/heart_failure_pipeline.joblib

Run:
    python run_pipeline.py
    python run_pipeline.py --tune
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.config import load_config
from src.logger import get_logger

logger = get_logger("run_pipeline")
PROJECT_ROOT = Path(__file__).resolve().parent


def _run_step(label: str, script_rel: str) -> None:
    script_path = PROJECT_ROOT / script_rel
    print(f"\n{'#' * 74}")
    print(f"PHASE: {label} ({script_rel})")
    print(f"{'#' * 74}")
    logger.info("Starting phase %s (%s)", label, script_rel)

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if proc.returncode != 0:
        logger.error("Phase %s failed with exit code %d", label, proc.returncode)
        raise RuntimeError(f"Phase failed: {label} ({script_rel}) exited with {proc.returncode}")
    logger.info("Completed phase %s", label)


def verify_gates() -> None:
    """Assert every required Document 2/3 & Tier 4 artifact exists and is non-empty."""

    cfg = load_config()
    required_paths = [
        PROJECT_ROOT / cfg["project"]["model_artifact_path"],
        PROJECT_ROOT / "models" / "model_metadata.json",
        PROJECT_ROOT / "reports" / "model_comparison.csv",
        PROJECT_ROOT / "reports" / "feature_importance.csv",
        PROJECT_ROOT / "reports" / "metrics" / "evaluation_summary.json",
        PROJECT_ROOT / "reports" / "confusion_matrix.png",
        PROJECT_ROOT / "reports" / "roc_curve.png",
        PROJECT_ROOT / "reports" / "feature_importance.png",
        PROJECT_ROOT / "reports" / "calibration_curve.png",
        PROJECT_ROOT / "reports" / "precision_recall_curve.png",
        PROJECT_ROOT / "reports" / "learning_curve.png",
    ]
    figures = list((PROJECT_ROOT / "reports" / "figures").glob("*.png"))
    if len(figures) < 13:
        raise AssertionError(f"Expected 13 EDA figures in reports/figures, found {len(figures)}")

    missing = [str(p) for p in required_paths if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise AssertionError("Gate check failed; missing/empty artifacts:\n  " + "\n  ".join(missing))

    print("\n" + "=" * 74)
    print("ALL PIPELINE VERIFICATION GATES PASSED")
    print("=" * 74)
    print(f"  EDA figures         : {len(figures)} PNGs")
    print(f"  Model artifact      : {cfg['project']['model_artifact_path']}")
    print("  Launch dashboard    : python -m streamlit run app.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full clinical diagnostic pipeline.")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Include RandomizedSearchCV hyperparameter tuning before benchmarking.",
    )
    args = parser.parse_args()

    _run_step("1. Exploratory Data Analysis", "data/exploratory_analysis.py")
    _run_step("2. Preprocessing & Validation", "src/preprocessing.py")
    _run_step("3. Temporal Leakage Analysis", "src/time_feature_analysis.py")
    if args.tune:
        _run_step("4. Hyperparameter Tuning", "src/tune_model.py")
    _run_step("5. Multi-Model Benchmarking & Report", "src/create_model_report.py")
    _run_step("6. Evaluation & Diagnostic Plots", "src/generate_evaluation_plots.py")
    _run_step("7. Calibration & Model Serialization", "src/save_model.py")

    verify_gates()


if __name__ == "__main__":
    main()
