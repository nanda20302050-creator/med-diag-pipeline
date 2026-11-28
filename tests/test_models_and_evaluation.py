"""Tests for training modules, calibration, evaluation, and thresholds."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import build_calibrated_pipeline, get_estimator_display_name
from src.create_model_report import get_feature_importance
from src.evaluate_model import compute_optimal_thresholds, evaluate_extended, evaluate_pipeline
from src.preprocessing import load_and_split_data
from src.train_logistic import train_model as train_lr
from src.train_random_forest import train_model as train_rf
from src.train_stacking import train_model as train_stack
from src.train_xgboost import train_model as train_xgb


class TestModelsAndEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test, cls.feature_names = load_and_split_data()

    def test_all_trainers_return_working_pipelines(self):
        for name, trainer in [
            ("LogisticRegression", train_lr),
            ("RandomForest", train_rf),
            ("XGBoost", train_xgb),
            ("StackingEnsemble", train_stack),
        ]:
            pipe = trainer(self.X_train, self.y_train)
            proba = pipe.predict_proba(self.X_test)
            self.assertEqual(proba.shape, (len(self.X_test), 2))

            metrics = evaluate_pipeline(pipe, self.X_test, self.y_test, name)
            for key in ("model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "y_pred", "y_proba"):
                self.assertIn(key, metrics)
            self.assertGreater(metrics["roc_auc"], 0.70)

            fi = get_feature_importance(pipe)
            self.assertEqual(len(fi), 12)
            self.assertAlmostEqual(float(fi["importance"].sum()), 1.0, places=5)

    def test_calibration_and_extended_evaluation(self):
        rf = train_rf(self.X_train, self.y_train)
        cal = build_calibrated_pipeline(rf, self.X_train, self.y_train, method="sigmoid", cv=5)
        self.assertIn("Calibrated", get_estimator_display_name(cal))

        fi_cal = get_feature_importance(cal)
        self.assertAlmostEqual(float(fi_cal["importance"].sum()), 1.0, places=5)

        ext = evaluate_extended(cal, self.X_test, self.y_test, "CalibratedRF")
        self.assertIn("brier_score", ext)
        self.assertIn("pr_auc", ext)
        self.assertIn("youden_threshold", ext)
        self.assertIn("f1_optimal_threshold", ext)

        thresholds = compute_optimal_thresholds(self.y_test, cal.predict_proba(self.X_test)[:, 1])
        self.assertGreater(thresholds["youden_j"], 0.2)


if __name__ == "__main__":
    unittest.main()
